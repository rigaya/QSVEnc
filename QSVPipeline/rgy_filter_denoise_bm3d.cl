// -----------------------------------------------------------------------------------------
// QSVEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2014-2026 rigaya
// Copyright (c) 2015 Sampsa Sarjanoja
// Copyright (c) 2015-2016 mawen1250
// Copyright (c) 2021 HuangZhangming
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// -----------------------------------------------------------------------------------------

// BM3Dの2段推定。原画からBasicを作り、その推定画像で再探索して
// Wiener係数を求める。各段は探索、協調フィルタ、正規化の順に実行する。
#ifndef BM3D_BASIC_U8
#define BM3D_BASIC_U8 0
#endif
#ifndef BM3D_HAS_INTEL_REQD_SG
#define BM3D_HAS_INTEL_REQD_SG 0
#endif
#ifndef BM3D_USE_FP16
#define BM3D_USE_FP16 0
#endif
#ifndef BM3D_BASIC_FP16
#define BM3D_BASIC_FP16 0
#endif
#if BM3D_USE_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
typedef half  FType;
typedef half8 FType8;
#define FCONST(x) ((half)(x))
#define FSCALE_IN  ((half)0.125f)
#define FSCALE_OUT 8.0f
#define FSCALE_IN_F 0.125f
#define FSCALE_H2_IN   ((half)0.015625f)
#define FSCALE_H2_IN_F 0.015625f
#else
typedef float  FType;
typedef float8 FType8;
#define FCONST(x) (x)
#define FSCALE_IN  1.0f
#define FSCALE_OUT 1.0f
#define FSCALE_IN_F 1.0f
#endif

// DCTとHaarは常に8点。探索と変換で同じグループ上限を使い、
// 端数のある場合もローカルメモリは8枚単位で確保する。
#define BLOCK_SIZE_SQ 64
#define STACK_SIZE(count) (((count) + 7) / 8 * 8 * BLOCK_SIZE_SQ)

// 2D DCT-8 butterfly constants (Sampas-port, all spec-derived).
// cos(3*PI/16)
#define DCT_C3A 0.83146961230254523707878837761791f
// sin(3*PI/16)
#define DCT_C3B 0.55557023301960222474283081394853f
// cos(PI/16)
#define DCT_C1A 0.98078528040323044912618223613424f
// sin(PI/16)
#define DCT_C1B 0.19509032201612826784828486847702f
// sqrt(2) * cos(3*PI/8)
#define DCT_S2C3A 0.54119610014619698439972320536639f
// sqrt(2) * sin(3*PI/8)
#define DCT_S2C3B 1.3065629648763765278566431734272f
#define DCT_NORM_2D 0.125f
#define DCT_SQRT2 1.4142135623730950488016887242097f

// 1D Haar normalization (1/sqrt(2)).
#define HAAR_INV_SQRT2 0.70710678118654752440084436210485f

// 散布と正規化で同じKaiser窓を使う。2次元窓を別に丸めると均一な画像にも格子状の誤差が出る。
__constant float4 c_kaiser1d = (float4)(0.43863424f, 0.68132224f, 0.87681241f, 0.98579917f);

static inline float read_pixel(const __global uchar *src, int srcPitch, int x, int y, int W, int H) {
    x = clamp(x, 0, W - 1);
    y = clamp(y, 0, H - 1);
    const __global Type *row = (const __global Type *)(src + y * srcPitch);
    return (float)row[x];
}

// ネイティブFP32 global atomic add非対応デバイス（Intel Gen9等）ではCASループの競合が
// 非常に重いため、固定小数点int32のHW atomic_addへ自動的に切り替える。
#ifndef BM3D_INT_ATOMIC
#if __OPENCL_C_VERSION__ >= 200 && defined(__opencl_c_ext_fp32_global_atomic_add)
#define BM3D_INT_ATOMIC 0
#else
#define BM3D_INT_ATOMIC 1
#endif
#endif

// 固定小数点整数atomic用のスケール定数。
// wxからフレーム定数の1/sigma_sqを約分し、重みを最大32に制限する。
#if BM3D_INT_ATOMIC
#define BM3D_ACC_SCALE  (2048.0f / (float)(1 << (bit_depth - 8)))
#define BM3D_WMAP_SCALE 262144.0f
#define BM3D_NORM_SCALE (BM3D_WMAP_SCALE / BM3D_ACC_SCALE)

// 行の前半に符号付き下位32bit、後半に桁上がり回数を置く。
// 下位の加算前後で符号付き範囲を越えたときだけ上位を更新する。
// 集計中は合計を参照せず、後続の正規化カーネルで両方を読み出す。
static inline void bm3d_add_fixed(__global int *p, int pitch, int delta) {
    const uint prev = atomic_add((volatile __global uint *)p, as_uint(delta));
    const uint next = prev + as_uint(delta);
    if (((prev ^ next) & (as_uint(delta) ^ next)) >> 31) {
        atomic_add((volatile __global int *)(p + pitch / 8), delta < 0 ? -1 : 1);
    }
}

static inline float bm3d_read_fixed(const __global int *p, int pitch) {
    return (float)p[0] + (float)p[pitch / 8] * 4294967296.0f;
}

static inline float bm3d_take_fixed(__global int *p, int pitch) {
    const float sum = bm3d_read_fixed(p, pitch);
    p[0] = p[pitch / 8] = 0;
    return sum;
}

#if !BM3D_BLOCK_WEIGHTS
static inline void bm3d_add_weight(__global int *p, int pitch, int delta) {
#if BM3D_COMPACT_WEIGHT
    atomic_add((volatile __global int *)p, delta);
#else
    bm3d_add_fixed(p, pitch, delta);
#endif
}
#endif
#endif

static inline void atomic_add_global_float(volatile __global float *addr, float val) {
#if __OPENCL_C_VERSION__ >= 200 && defined(__opencl_c_ext_fp32_global_atomic_add)
    atomic_fetch_add_explicit((volatile __global atomic_float *)addr, val, memory_order_relaxed, memory_scope_device);
#else
    union { uint u; float f; } prev, next;
    do {
        prev.f = *addr;
        next.f = prev.f + val;
    } while (atomic_cmpxchg((volatile __global uint *)addr, prev.u, next.u) != prev.u);
#endif
}

#if BM3D_USE_FP16
// FP16時は2ブロック/2周波数をhalf2(32bit)にパックしてlocal=(8,4)の32スレッドで並列実行し、
// SLMアクセス命令数を半減(d16u32->d32)しつつWG並列度とFP16 ALU充填率を高める。
static inline void dct8_row_h2(half2 v[8]) {
    half2 s[8], t[2], tmp;
    s[0] = v[0] + v[7]; s[1] = v[1] + v[6]; s[2] = v[2] + v[5]; s[3] = v[3] + v[4];
    s[4] = v[3] - v[4]; s[5] = v[2] - v[5]; s[6] = v[1] - v[6]; s[7] = v[0] - v[7];
    half2 u0 = s[0] + s[3];
    half2 u1 = s[1] + s[2];
    half2 u2 = s[1] - s[2];
    half2 u3 = s[0] - s[3];
    tmp = (half)DCT_C3A * (s[4] + s[7]);
    half2 u4 = tmp + (half)(DCT_C3B - DCT_C3A) * s[7];
    half2 u7 = tmp - (half)(DCT_C3A + DCT_C3B) * s[4];
    tmp = (half)DCT_C1A * (s[5] + s[6]);
    half2 u5 = tmp + (half)(DCT_C1B - DCT_C1A) * s[6];
    half2 u6 = tmp - (half)(DCT_C1A + DCT_C1B) * s[5];
    v[0] = u0 + u1;
    v[4] = u0 - u1;
    tmp = (half)DCT_S2C3A * (u2 + u3);
    v[2] = tmp + (half)(DCT_S2C3B - DCT_S2C3A) * u3;
    v[6] = tmp - (half)(DCT_S2C3A + DCT_S2C3B) * u2;
    t[0] = u4 + u6;
    t[1] = u5 + u7;
    v[3] = (u7 - u5) * (half)DCT_SQRT2;
    v[5] = (u4 - u6) * (half)DCT_SQRT2;
    v[1] = t[0] + t[1];
    v[7] = t[1] - t[0];
}

static inline void idct8_row_h2(half2 v[8]) {
    half2 r[8], s4[2], tmp;
    s4[0] = v[1] - v[7];
    half2 st5 = v[3] * (half)DCT_SQRT2;
    half2 st6 = v[5] * (half)DCT_SQRT2;
    s4[1] = v[1] + v[7];
    r[0] = v[0] + v[4];
    r[1] = v[0] - v[4];
    tmp = (half)DCT_S2C3A * (v[2] + v[6]);
    r[2] = tmp - (half)(DCT_S2C3A + DCT_S2C3B) * v[6];
    r[3] = tmp + (half)(DCT_S2C3B - DCT_S2C3A) * v[2];
    r[4] = s4[0] + st6;
    r[5] = s4[1] - st5;
    r[6] = s4[0] - st6;
    r[7] = st5 + s4[1];
    half2 w[8];
    w[0] = r[0] + r[3];
    w[1] = r[1] + r[2];
    w[2] = r[1] - r[2];
    w[3] = r[0] - r[3];
    tmp = (half)DCT_C3A * (r[4] + r[7]);
    w[4] = tmp - (half)(DCT_C3A + DCT_C3B) * r[7];
    w[7] = tmp + (half)(DCT_C3B - DCT_C3A) * r[4];
    tmp = (half)DCT_C1A * (r[5] + r[6]);
    w[5] = tmp - (half)(DCT_C1A + DCT_C1B) * r[6];
    w[6] = tmp + (half)(DCT_C1B - DCT_C1A) * r[5];
    v[0] = w[0] + w[7];
    v[1] = w[1] + w[6];
    v[2] = w[2] + w[5];
    v[3] = w[3] + w[4];
    v[4] = w[3] - w[4];
    v[5] = w[2] - w[5];
    v[6] = w[1] - w[6];
    v[7] = w[0] - w[7];
}

// 非正規化8点Haar変換(乗算0回)。出力は正規化版比で 2*sqrt(2) 倍。
static inline void haar8_h2_unnorm(half2 x[8], half2 y[8]) {
    int k = 8;
    #pragma unroll
    for (int j = 0; j < 3; j++) {
        int k2 = k;
        k >>= 1;
        #pragma unroll
        for (int i = 0; i < k; i++) {
            int i2 = i << 1;
            y[i]     = x[i2] + x[i2 + 1];
            y[i + k] = x[i2] - x[i2 + 1];
        }
        #pragma unroll
        for (int i = 0; i < k2; i++) x[i] = y[i];
    }
}

// 非正規化8点逆Haar変換(乗算0回)。
// 各解像度帯の正規化係数(1/8, 1/4, 1/2)と逆2D DCT正規化(1/8)はフィルタ段の重みに統合済み。
static inline void ihaar8_h2_unnorm(half2 x[8], half2 y[8]) {
    y[0] = x[0] + x[1];
    y[1] = x[0] - x[1];
    x[0] = y[0] + x[2]; x[1] = y[0] - x[2];
    x[2] = y[1] + x[3]; x[3] = y[1] - x[3];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        y[i * 2]     = x[i] + x[i + 4];
        y[i * 2 + 1] = x[i] - x[i + 4];
    }
}
#endif

// 8-point DCT-II (in-place via temporaries). Normalised at the end.
static inline void dct8_row(FType v[8]) {
    FType s[8], t[2], tmp;
    s[0] = v[0] + v[7]; s[1] = v[1] + v[6]; s[2] = v[2] + v[5]; s[3] = v[3] + v[4];
    s[4] = v[3] - v[4]; s[5] = v[2] - v[5]; s[6] = v[1] - v[6]; s[7] = v[0] - v[7];
    FType u0 = s[0] + s[3];
    FType u1 = s[1] + s[2];
    FType u2 = s[1] - s[2];
    FType u3 = s[0] - s[3];
    tmp = FCONST(DCT_C3A) * (s[4] + s[7]);
    FType u4 = tmp + FCONST(DCT_C3B - DCT_C3A) * s[7];
    FType u7 = tmp - FCONST(DCT_C3A + DCT_C3B) * s[4];
    tmp = FCONST(DCT_C1A) * (s[5] + s[6]);
    FType u5 = tmp + FCONST(DCT_C1B - DCT_C1A) * s[6];
    FType u6 = tmp - FCONST(DCT_C1A + DCT_C1B) * s[5];
    v[0] = u0 + u1;
    v[4] = u0 - u1;
    tmp = FCONST(DCT_S2C3A) * (u2 + u3);
    v[2] = tmp + FCONST(DCT_S2C3B - DCT_S2C3A) * u3;
    v[6] = tmp - FCONST(DCT_S2C3A + DCT_S2C3B) * u2;
    t[0] = u4 + u6;
    t[1] = u5 + u7;
    v[3] = (u7 - u5) * FCONST(DCT_SQRT2);
    v[5] = (u4 - u6) * FCONST(DCT_SQRT2);
    v[1] = t[0] + t[1];
    v[7] = t[1] - t[0];
}

// 8-point IDCT-II (in-place via temporaries). Normalised at the end.
static inline void idct8_row(FType v[8]) {
    FType r[8], s4[2], tmp;
    s4[0] = v[1] - v[7];
    FType st5 = v[3] * FCONST(DCT_SQRT2);
    FType st6 = v[5] * FCONST(DCT_SQRT2);
    s4[1] = v[1] + v[7];
    r[0] = v[0] + v[4];
    r[1] = v[0] - v[4];
    tmp = FCONST(DCT_S2C3A) * (v[2] + v[6]);
    r[2] = tmp - FCONST(DCT_S2C3A + DCT_S2C3B) * v[6];
    r[3] = tmp + FCONST(DCT_S2C3B - DCT_S2C3A) * v[2];
    r[4] = s4[0] + st6;
    r[5] = s4[1] - st5;
    r[6] = s4[0] - st6;
    r[7] = st5 + s4[1];
    FType w[8];
    w[0] = r[0] + r[3];
    w[1] = r[1] + r[2];
    w[2] = r[1] - r[2];
    w[3] = r[0] - r[3];
    tmp = FCONST(DCT_C3A) * (r[4] + r[7]);
    w[4] = tmp - FCONST(DCT_C3A + DCT_C3B) * r[7];
    w[7] = tmp + FCONST(DCT_C3B - DCT_C3A) * r[4];
    tmp = FCONST(DCT_C1A) * (r[5] + r[6]);
    w[5] = tmp - FCONST(DCT_C1A + DCT_C1B) * r[6];
    w[6] = tmp + FCONST(DCT_C1B - DCT_C1A) * r[5];
    v[0] = w[0] + w[7];
    v[1] = w[1] + w[6];
    v[2] = w[2] + w[5];
    v[3] = w[3] + w[4];
    v[4] = w[3] - w[4];
    v[5] = w[2] - w[5];
    v[6] = w[1] - w[6];
    v[7] = w[0] - w[7];
}

// 8-point Haar transform (in/out separate, Sampas-style).
static inline void haar8(FType x[8], FType y[8]) {
    int k = 8;
    for (int j = 0; j < 3; j++) {
        int k2 = k;
        k >>= 1;
        for (int i = 0; i < k; i++) {
            int i2 = i << 1;
            int i21 = i2 + 1;
            y[i]     = (x[i2] + x[i21]) * FCONST(HAAR_INV_SQRT2);
            y[i + k] = (x[i2] - x[i21]) * FCONST(HAAR_INV_SQRT2);
        }
        for (int i = 0; i < k2; i++) x[i] = y[i];
    }
}

static inline void ihaar8(FType x[8], FType y[8]) {
    int k = 1;
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < k; i++) {
            int i2 = i << 1;
            int ik = i + k;
            y[i2]     = (x[i] + x[ik]) * FCONST(HAAR_INV_SQRT2);
            y[i2 + 1] = (x[i] - x[ik]) * FCONST(HAAR_INV_SQRT2);
        }
        k <<= 1;
        for (int i = 0; i < k; i++) x[i] = y[i];
    }
}

// BM3D_BLOCK_WEIGHTS=1時は2D Kaiser窓の分離可能性を使い、WG(32x8)のSLM(tile[15*40]=2.4KB)へ
// 重複ゼロのコアレスド協調ロード(約2.3要素/スレッド)を行ってから水平→垂直8タップ畳み込みを行う。
static inline float bm3d_weight_slm(
    __global float *map, int pitch, int W, int H, int x, int y,
    __local float *tile) {
#if BM3D_BLOCK_WEIGHTS
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int bx0 = get_group_id(0) * 32;
    const int by0 = get_group_id(1) * 8;
    const float4 k1 = c_kaiser1d;
    #pragma unroll
    for (int dy = ly; dy < 15; dy += 8) {
        const int gy = by0 + dy;
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (gy < H + 7) {
#if BM3D_INT_ATOMIC
            const __global int *row = (const __global int *)((const __global uchar *)map + gy * pitch);
            if (bx0 + lx < W + 7) v0 = bm3d_read_fixed(row + bx0 + lx, pitch);
            if (lx < 7 && bx0 + 32 + lx < W + 7) v1 = bm3d_read_fixed(row + bx0 + 32 + lx, pitch);
#else
            const __global float *row = (const __global float *)((const __global uchar *)map + gy * pitch);
            if (bx0 + lx < W + 7) v0 = row[bx0 + lx];
            if (lx < 7 && bx0 + 32 + lx < W + 7) v1 = row[bx0 + 32 + lx];
#endif
        }
        tile[dy * 40 + lx] = v0;
        if (lx < 7) tile[dy * 40 + 32 + lx] = v1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const __local float *r0 = tile + ly * 40 + lx;
    const float h0 = dot(k1, (float4)(r0[0] + r0[7], r0[1] + r0[6], r0[2] + r0[5], r0[3] + r0[4]));
    float h1 = 0.0f;
    if (ly < 7) {
        const __local float *r1 = tile + (ly + 8) * 40 + lx;
        h1 = dot(k1, (float4)(r1[0] + r1[7], r1[1] + r1[6], r1[2] + r1[5], r1[3] + r1[4]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    tile[ly * 32 + lx] = h0;
    if (ly < 7) tile[(ly + 8) * 32 + lx] = h1;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (x >= W || y >= H) return 0.0f;
    const float4 v0 = (float4)(
        tile[(ly + 0) * 32 + lx] + tile[(ly + 7) * 32 + lx],
        tile[(ly + 1) * 32 + lx] + tile[(ly + 6) * 32 + lx],
        tile[(ly + 2) * 32 + lx] + tile[(ly + 5) * 32 + lx],
        tile[(ly + 3) * 32 + lx] + tile[(ly + 4) * 32 + lx]);
    return dot(k1, v0);
#else
    if (x >= W || y >= H) return 0.0f;
#if BM3D_INT_ATOMIC
    __global int *p = (__global int *)((__global uchar *)map + y * pitch) + x;
#if BM3D_COMPACT_WEIGHT
    const float w = (float)*p;
    *p = 0;
    return w;
#else
    return bm3d_take_fixed(p, pitch);
#endif
#else
    __global float *p = (__global float *)((__global uchar *)map + y * pitch) + x;
    const float w = *p;
    *p = 0.0f;
    return w;
#endif
#endif
}

#if BM3D_BLOCK_WEIGHTS
// 前段で使い終えたピンポン用weight_mapを(W+8)x(H+8)全領域ゼロクリアし、FillBufferを削減する。
#if BM3D_INT_ATOMIC
typedef uint2 WmapClearType;
#else
typedef uint WmapClearType;
#endif
static inline void clear_wmap_pad(__global float *wmap_clear, int wmapPitch, int W, int H, int x, int y) {
    ((__global WmapClearType *)((__global uchar *)wmap_clear + y * wmapPitch))[x] = 0u;
    if (x < 8) {
        ((__global WmapClearType *)((__global uchar *)wmap_clear + y * wmapPitch))[W + x] = 0u;
    }
    if (y < 8) {
        ((__global WmapClearType *)((__global uchar *)wmap_clear + (H + y) * wmapPitch))[x] = 0u;
        if (x < 8) {
            ((__global WmapClearType *)((__global uchar *)wmap_clear + (H + y) * wmapPitch))[W + x] = 0u;
        }
    }
}
#endif

// kernel_bm3d_normalize: per output pixel, write sat(acc / w). When
// weight_map is exactly zero (a pixel no reference patch contributed
// to - only possible at extreme image edges with tight bm_range), the
// source pixel passes through.
// 読み終えたaccumulatorとピンポン用weight_map_clearを0クリアし、clEnqueueFillBufferを完全削減する。
__kernel void kernel_bm3d_normalize(
    __global uchar *dst, const int dstPitch,
    const __global uchar *src, const int srcPitch,
    const int W, const int H,
    __global float *accumulator, const int accPitch,
    __global float *weight_map,
#if BM3D_BLOCK_WEIGHTS
    __global float *weight_map_clear,
#endif
    const int wmapPitch,
    const float pixel_max) {

    const int x = get_global_id(0);
    const int y = get_global_id(1);
#if BM3D_BLOCK_WEIGHTS
    __local float tile[15 * 40];
    const float w = bm3d_weight_slm(weight_map, wmapPitch, W, H, x, y, tile);
#else
    const float w = bm3d_weight_slm(weight_map, wmapPitch, W, H, x, y, 0);
#endif
    if (x >= W || y >= H) return;
#if BM3D_BLOCK_WEIGHTS
    clear_wmap_pad(weight_map_clear, wmapPitch, W, H, x, y);
#endif

#if BM3D_INT_ATOMIC
    __global int *acc_row = (__global int *)((__global char *)accumulator + y * accPitch);
    const float acc_val = bm3d_take_fixed(acc_row + x, accPitch);
#else
    __global float *acc_row = (__global float *)((__global char *)accumulator + y * accPitch);
    const float acc_val = acc_row[x];
    acc_row[x] = 0.0f;
#endif

    __global Type *dst_row = (__global Type *)(dst + y * dstPitch);
    if (w <= 0.0f) {
        const __global Type *src_row = (const __global Type *)(src + y * srcPitch);
        dst_row[x] = src_row[x];
    } else {
#if BM3D_INT_ATOMIC
        const float v = ((float)acc_val / w) * BM3D_NORM_SCALE;
#else
        const float v = acc_val / w;
#endif
        const float vc = clamp(v, 0.0f, pixel_max);
        dst_row[x] = (Type)(vc + 0.5f);
    }
}

// kernel_bm3d_normalize_f32: same as kernel_bm3d_normalize but writes
// the basic estimate into a float buffer (no clamp, retains full
// precision so the Wiener step's block-matching and shrinkage have
// the cleanest possible reference).
__kernel void kernel_bm3d_normalize_f32(
#if BM3D_BASIC_FP16
    __global half *dst, const int dstPitch,
#else
    __global float *dst, const int dstPitch,
#endif
#if BM3D_BASIC_U8
    __global uchar *dst_u8, const int dstU8Pitch,
#endif
    const __global uchar *src, const int srcPitch,
    const int W, const int H,
    __global float *accumulator, const int accPitch,
    __global float *weight_map,
#if BM3D_BLOCK_WEIGHTS
    __global float *weight_map_clear,
#endif
    const int wmapPitch) {

    const int x = get_global_id(0);
    const int y = get_global_id(1);
#if BM3D_BLOCK_WEIGHTS
    __local float tile[15 * 40];
    const float w = bm3d_weight_slm(weight_map, wmapPitch, W, H, x, y, tile);
#else
    const float w = bm3d_weight_slm(weight_map, wmapPitch, W, H, x, y, 0);
#endif
    if (x >= W || y >= H) return;
#if BM3D_BLOCK_WEIGHTS
    clear_wmap_pad(weight_map_clear, wmapPitch, W, H, x, y);
#endif

#if BM3D_INT_ATOMIC
    __global int *acc_row = (__global int *)((__global char *)accumulator + y * accPitch);
    const float acc_val = bm3d_take_fixed(acc_row + x, accPitch);
#else
    __global float *acc_row = (__global float *)((__global char *)accumulator + y * accPitch);
    const float acc_val = acc_row[x];
    acc_row[x] = 0.0f;
#endif

    float val;
    if (w <= 0.0f) {
        const __global Type *src_row = (const __global Type *)(src + y * srcPitch);
        val = (float)src_row[x];
    } else {
#if BM3D_INT_ATOMIC
        val = ((float)acc_val / w) * BM3D_NORM_SCALE;
#else
        val = acc_val / w;
#endif
    }
#if BM3D_BASIC_FP16
    __global half *dst_row = (__global half *)((__global char *)dst + y * dstPitch);
    dst_row[x] = (half)(val * FSCALE_H2_IN_F);
#else
    __global float *dst_row = (__global float *)((__global char *)dst + y * dstPitch);
    dst_row[x] = val;
#endif
#if BM3D_BASIC_U8
    dst_u8[y * dstU8Pitch + x] = (uchar)(clamp(val, 0.0f, 255.0f) + 0.5f);
#endif
}

// Helper: read a clamped float pixel from a strided float buffer.
static inline float read_pixel_f32(const __global float *src, int srcPitch, int x, int y, int W, int H) {
    x = clamp(x, 0, W - 1);
    y = clamp(y, 0, H - 1);
    const __global float *row = (const __global float *)((const __global char *)src + y * srcPitch);
    return row[x];
}

// 右シフトで隣接候補の先頭バイトを取り出す内積経路はリトルエンディアン専用。
#ifndef BM3D_USE_PACKED_DOT
#define BM3D_USE_PACKED_DOT 1
#endif
#if bit_depth == 8 && defined(__ENDIAN_LITTLE__) && BM3D_USE_PACKED_DOT && defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
#define BM3D_PACKED_DOT 1
#else
#define BM3D_PACKED_DOT 0
#endif

// 8bit原画の連続する8候補を4バイト境界から読む。内積非対応時は4候補分でよい。
#if bit_depth == 8
static inline uint4 match_words(const __global uchar *row, int pitch, int x, int W) {
    const int bytes = BM3D_PACKED_DOT ? 16 : 12;
    if ((pitch & 3) == 0 && x >= 0 && x + bytes <= W) {
        const __global uint *p = (const __global uint *)(row + x);
        return BM3D_PACKED_DOT ? vload4(0, p) : (uint4)(vload3(0, p), 0u);
    }
    uchar16 p = 0;
    #pragma unroll
    for (int i = 0; i < bytes - 1; i++) p[i] = row[clamp(x + i, 0, W - 1)];
    return as_uint4(p);
}
#endif

#if BM3D_PACKED_DOT
// SSD = 参照の二乗和 + 候補の二乗和 - 2×内積。参照の二乗和は行ごとに使い回す。
static inline uint8 match_ssd_row(uint2 ref, uint ref_sq, uint4 words) {
    uint8 sum;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        const uint3 p = (c == 0) ? words.xyz : (words.xyz >> (8 * c)) | (words.yzw << (32 - 8 * c));
        // 4画素ずれた2候補で中央4画素の二乗和を共有する。
        const uint mid = dot_4x8packed_uu_uint(p.y, p.y);
        const uint sq0 = dot_4x8packed_uu_uint(p.x, p.x) + mid;
        const uint sq1 = mid + dot_4x8packed_uu_uint(p.z, p.z);
        const uint prod0 = dot_4x8packed_uu_uint(ref.x, p.x) + dot_4x8packed_uu_uint(ref.y, p.y);
        const uint prod1 = dot_4x8packed_uu_uint(ref.x, p.y) + dot_4x8packed_uu_uint(ref.y, p.z);
        sum[c] = ref_sq + sq0 - 2u * prod0;
        sum[c + 4] = ref_sq + sq1 - 2u * prod1;
    }
    return sum;
}
#endif

static inline float8 match_reference(const __global uchar *src, int pitch, int x, int y, int W, int H, int guide) {
    if (guide && x + 7 < W) {
        return vload8(0, (const __global float *)(src + min(y, H - 1) * pitch) + x);
    }
    float8 v;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        v[i] = guide ? read_pixel_f32((const __global float *)src, pitch, x + i, y, W, H)
                     : read_pixel(src, pitch, x + i, y, W, H);
    }
    return v;
}

static inline float16 match_pixels(const __global uchar *row, int pitch, int x, int W, int guide) {
    float16 pixels = 0;
    if (guide && x >= 0 && x + 10 < W) {
        const __global float *p = (const __global float *)row + x;
        pixels.lo = vload8(0, p);
        pixels.s89a = vload3(0, p + 8);
#if bit_depth == 8
    } else if (!guide) {
        const uint4 words = match_words(row, pitch, x, W);
        pixels.lo = convert_float8(as_uchar8(words.xy));
        pixels.s89ab = convert_float4(as_uchar4(words.z));
#endif
    } else {
        #pragma unroll
        for (int i = 0; i < 11; i++) {
            const int xx = clamp(x + i, 0, W - 1);
            pixels[i] = guide ? ((const __global float *)row)[xx] : (float)((const __global Type *)row)[xx];
        }
    }
    return pixels;
}

#ifndef BM3D_MATCH_SLM
#define BM3D_MATCH_SLM 0
#endif

// 8行の評価順序を3bit反転(0,4,2,6,1,5,3,7)にすることで、ブロック全域のエッジを
// 最初の2〜4行で早期検出し、厳密同一のSSDのまま早期打ち切り効率を高める。
static inline int match_row_order(int j) {
    return ((j & 1) << 2) | (j & 2) | ((j & 4) >> 2);
}

#if bit_depth == 8 && !BM3D_PACKED_DOT
// DP4A非対応デバイス(Intel Gen9等)向けのFP32 FMAによる4候補同時1行SSD計算。
// uint2参照キャッシュ(16レジスタ)でレジスタ圧迫を抑えつつ、Gen9のフルレートFP32 FMAを使う。
static inline float4 match_ssd_row_f32(uint2 ref_w, uint3 words) {
    const float4 r0 = convert_float4(as_uchar4(ref_w.x));
    const float4 r1 = convert_float4(as_uchar4(ref_w.y));
    const float4 p0 = convert_float4(as_uchar4(words.x));
    const float4 p1 = convert_float4(as_uchar4(words.y));
    const float4 p2 = convert_float4(as_uchar4(words.z));
    float4 sum = (float4)(0.0f);
    float4 d;
    d = r0.x - (float4)(p0.x, p0.y, p0.z, p0.w); sum = fma(d, d, sum);
    d = r0.y - (float4)(p0.y, p0.z, p0.w, p1.x); sum = fma(d, d, sum);
    d = r0.z - (float4)(p0.z, p0.w, p1.x, p1.y); sum = fma(d, d, sum);
    d = r0.w - (float4)(p0.w, p1.x, p1.y, p1.z); sum = fma(d, d, sum);
    d = r1.x - (float4)(p1.x, p1.y, p1.z, p1.w); sum = fma(d, d, sum);
    d = r1.y - (float4)(p1.y, p1.z, p1.w, p2.x); sum = fma(d, d, sum);
    d = r1.z - (float4)(p1.z, p1.w, p2.x, p2.y); sum = fma(d, d, sum);
    d = r1.w - (float4)(p1.w, p2.x, p2.y, p2.z); sum = fma(d, d, sum);
    return sum;
}
#endif

static inline void match_group(
    const __global uchar *src, int srcPitch,
#if TEMPORAL
    const __global uchar *ring, int ring_pitch, int slot_stride,
    int ring_cursor, int ring_radius, int ring_filled, __global uchar *similar_frame_idx,
#endif
    int W, int H, int ref_count_x, int ref_count_y, __global short *similar_coords,
    __global uchar *block_counts, int block_step, int bm_range, int gcap, float threshold, int guide) {

    const int rgx = get_global_id(0);
    const int rgy = get_global_id(1);
    if (rgx >= ref_count_x || rgy >= ref_count_y) return;
    const int rx = rgx * block_step;
    const int ry = rgy * block_step;
    const int ref_id = rgy * ref_count_x + rgx;
    const int packed = bit_depth == 8 && !guide;
    const int candidates = packed && BM3D_PACKED_DOT ? 8 : 4;
    // TEMPORALのfloat経路(gcap=16)では8行保持すると512Bスピルするため4行(0,4,2,6)に抑える。
    const int cache_rows = (packed || gcap <= 8 || (!TEMPORAL && gcap <= 16)) ? 8 : 4;
    float8 ref[8];
#if bit_depth == 8
    uint2 ref_words[8];
#if BM3D_PACKED_DOT
    uint ref_sq[8];
#endif
#endif
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        const int rj = match_row_order(j);
        if (packed) {
#if bit_depth == 8
            const float8 rv = match_reference(src, srcPitch, rx, ry + rj, W, H, 0);
            const uint2 v = as_uint2(convert_uchar8(rv));
            ref_words[j] = v;
#if BM3D_PACKED_DOT
            ref_sq[j] = dot_4x8packed_uu_uint(v.x, v.x) + dot_4x8packed_uu_uint(v.y, v.y);
#endif
#endif
        } else if (j < cache_rows) {
            ref[j] = match_reference(src, srcPitch, rx, ry + rj, W, H, guide);
        }
    }
    uint positions[GROUP_SIZE];
    #pragma unroll
    for (int i = 0; i < GROUP_SIZE; i++) {
        positions[i] = 0xffffffffu;
    }
    const float inv_thresh_scale = (threshold > 0.0f) ? (32766.0f / threshold) : 0.0f;
    const float thresh_step = threshold * (1.0f / 32766.0f);
    int count = 0;
#if !TEMPORAL
    const int ring_filled = 0;
#endif
    const int first = -bm_range - (packed ? ((rx - bm_range) & 3) : 0);
    const int wy_count = 2 * bm_range + 1;
    for (int back = 0; back <= ring_filled; back++) {
        const __global uchar *frame = src;
        int pitch = srcPitch;
#if TEMPORAL
        if (back > 0) {
            const int slot = (ring_cursor + ring_radius - back) % ring_radius;
            frame = ring + slot * slot_stride;
            pitch = ring_pitch;
        }
#endif
        for (int wy_i = 0; wy_i < wy_count; wy_i++) {
            const int wy = (wy_i & 1) ? ((wy_i + 1) >> 1) : -(wy_i >> 1);
            for (int wx = first; wx <= bm_range; wx += candidates) {
                const int x = rx + wx;
                float8 dist = 0.0f;
                const uint worst_q = positions[gcap - 1] >> 17;
#if bit_depth == 8
                if (packed) {
                    const uint limit = min((uint)threshold, worst_q);
#if BM3D_PACKED_DOT
                    uint8 sum = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const int rj = match_row_order(j);
                        const __global uchar *row = frame + clamp(ry + wy + rj, 0, H - 1) * pitch;
                        const uint4 words = match_words(row, pitch, x, W);
                        sum += match_ssd_row(ref_words[j], ref_sq[j], words);
                        if ((j == 0 || j == 1 || j == 3 || j == 5) && all(sum > limit)) break;
                    }
                    if (all(sum > limit)) continue;
                    dist = convert_float8(sum);
#else
                    float4 sum = (float4)(0.0f);
                    const float flimit = (float)limit;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const int rj = match_row_order(j);
                        const __global uchar *row = frame + clamp(ry + wy + rj, 0, H - 1) * pitch;
                        const uint4 words = match_words(row, pitch, x, W);
                        sum += match_ssd_row_f32(ref_words[j], words.xyz);
                        if (fmin(fmin(sum.x, sum.y), fmin(sum.z, sum.w)) > flimit) break;
                    }
                    if (fmin(fmin(sum.x, sum.y), fmin(sum.z, sum.w)) > flimit) continue;
                    dist.lo = sum;
#endif
                } else
#endif
                {
                    const float limit = (worst_q < 32767u) ? ((float)(worst_q + 1u) * thresh_step) : threshold;
                    float nearest = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const int rj = match_row_order(j);
                        const __global uchar *row = frame + clamp(ry + wy + rj, 0, H - 1) * pitch;
                        const float16 pixels = match_pixels(row, pitch, x, W, guide);
                        const float8 r = j < cache_rows ? ref[j] : match_reference(src, srcPitch, rx, ry + rj, W, H, guide);
                        #pragma unroll
                        for (int i = 0; i < 8; i++) {
                            const float4 diff = r[i] - (float4)(pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]);
                            dist.lo = fma(diff, diff, dist.lo);
                        }
                        nearest = fmin(fmin(dist.x, dist.y), fmin(dist.z, dist.w));
                        if (nearest > limit) break;
                    }
                    if (nearest > limit) continue;
                }
                #pragma unroll
                for (int c = 0; c < candidates; c++) {
                    const float d = dist[c];
                    if (wx + c < -bm_range || wx + c > bm_range || d > threshold) continue;
                    const uint pos = (back << 14) | ((wy + 32) << 7) | (wx + c + 32);
                    const uint qd = packed ? (uint)d : min((uint)rint(d * inv_thresh_scale), 32766u);
                    const uint key = (qd << 17) | pos;
                    if (key >= positions[gcap - 1]) continue;
                    #pragma unroll
                    for (int i = gcap - 1; i > 0; i--) {
                        positions[i] = clamp(key, positions[i - 1], positions[i]);
                    }
                    positions[0] = min(positions[0], key);
                    count = min(count + 1, gcap);
                }
            }
        }
    }
    block_counts[ref_id] = (uchar)count;
    #pragma unroll
    for (int i = 0; i < gcap; i++) {
        if (i < count) {
            const uint pos = positions[i];
            const int idx = ref_id * gcap + i;
            vstore2((short2)((int)(pos & 127) - 32, (int)((pos >> 7) & 127) - 32), idx, similar_coords);
#if TEMPORAL
            similar_frame_idx[idx] = (pos >> 14) & 7;
#endif
        }
    }
}

#if BM3D_MATCH_SLM && bit_depth == 8
// 8bitブロック探索(block_step=4/8)向けのSLMタイルキャッシュ版。
// 1フレームにつき1回だけWG共有SLMへ探索タイルを協調ロードし、
// 中心優先順・分散行順(0,4,2,6,1,5,3,7)・早期打ち切り・DP4A/FP32 FMAをすべて境界分岐ゼロで実行する。
#define MG_TILE_W      (((7 * BM3D_BLOCK_STEP + 2 * BM3D_RANGE + 18) + 3) & ~3)
#define MG_TILE_H      (7 * BM3D_BLOCK_STEP + 2 * BM3D_RANGE + 8)

// ox・MG_TILE_Wともに4バイト整列のため、フレーム内部WGはuint4バイト一括ロードで命令数を1/4化する。
static inline void load_slm_tile_u8(
    const __global uchar *frame, int pitch, int W, int H,
    int ox, int oy, int lx, int ly, __local uchar *tile) {
    if ((pitch & 3) == 0 && ox >= 0 && ox + MG_TILE_W <= W && oy >= 0 && oy + MG_TILE_H <= H) {
        const int w_u32 = MG_TILE_W >> 2;
        for (int dy = ly; dy < MG_TILE_H; dy += 8) {
            const __global uint *src_u = (const __global uint *)(frame + (oy + dy) * pitch + ox);
            __local uint *dst_u = (__local uint *)(tile + dy * MG_TILE_W);
            for (int dx = lx; dx < w_u32; dx += 8) {
                dst_u[dx] = src_u[dx];
            }
        }
    } else {
        for (int dy = ly; dy < MG_TILE_H; dy += 8) {
            const int gy = clamp(oy + dy, 0, H - 1);
            const __global uchar *row = frame + gy * pitch;
            __local uchar *dst_row = tile + dy * MG_TILE_W;
            for (int dx = lx; dx < MG_TILE_W; dx += 8) {
                dst_row[dx] = row[clamp(ox + dx, 0, W - 1)];
            }
        }
    }
}

static inline void match_group_slm_u8(
    const __global uchar *src, int srcPitch,
#if TEMPORAL
    const __global uchar *ring, int ring_pitch, int slot_stride,
    int ring_cursor, int ring_radius, int ring_filled, __global uchar *similar_frame_idx,
#endif
    int W, int H, int ref_count_x, int ref_count_y, __global short *similar_coords,
    __global uchar *block_counts, int gcap, int threshold,
    __local uchar *tile) {

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int bx0 = get_group_id(0) * 8;
    const int by0 = get_group_id(1) * 8;
    const int rgx = bx0 + lx;
    const int rgy = by0 + ly;
    const int in_bounds = (rgx < ref_count_x && rgy < ref_count_y);
    const int rx = rgx * BM3D_BLOCK_STEP;
    const int ry = rgy * BM3D_BLOCK_STEP;
    // 左端を4バイト境界へ切り下げて整列させることで、全スレッドの4B境界探索先頭が常にSLM上でも4B整列になる。
    const int ox = (bx0 * BM3D_BLOCK_STEP - BM3D_RANGE) & ~3;
    const int oy = by0 * BM3D_BLOCK_STEP - BM3D_RANGE;

    // 1. 現在フレームのタイルをSLMへ協調ロード
    load_slm_tile_u8(src, srcPitch, W, H, ox, oy, lx, ly, tile);
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. 参照ブロック8行を分散順(0,4,2,6,1,5,3,7)でレジスタへ保存
    uint2 ref_words[8];
#if BM3D_PACKED_DOT
    uint ref_sq[8];
#endif
    if (in_bounds) {
        const int ref_sx = rx - ox;
        const int ref_sy = ry - oy;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            const int rj = match_row_order(j);
            const __local uchar *p = tile + (ref_sy + rj) * MG_TILE_W + ref_sx;
            const uint v0 = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24);
            const uint v1 = (uint)p[4] | ((uint)p[5] << 8) | ((uint)p[6] << 16) | ((uint)p[7] << 24);
            ref_words[j] = (uint2)(v0, v1);
#if BM3D_PACKED_DOT
            ref_sq[j] = dot_4x8packed_uu_uint(v0, v0) + dot_4x8packed_uu_uint(v1, v1);
#endif
        }
    }

    uint positions[GROUP_SIZE];
    #pragma unroll
    for (int i = 0; i < GROUP_SIZE; i++) positions[i] = 0xffffffffu;
    int count = 0;
#if !TEMPORAL
    const int ring_filled = 0;
#endif
    const int candidates = BM3D_PACKED_DOT ? 8 : 4;
    const int first = -BM3D_RANGE - ((rx - BM3D_RANGE) & 3);
    const int n_wx = (BM3D_RANGE - first) / candidates + 1;
    const int c_mid = (0 - first) / candidates;
    const int wx_iters = max(c_mid, n_wx - 1 - c_mid) * 2 + 1;
    const int wy_count = 2 * BM3D_RANGE + 1;
    const uint thresh_u = (uint)threshold;

    for (int back = 0; back <= ring_filled; back++) {
#if TEMPORAL
        if (back > 0) {
            barrier(CLK_LOCAL_MEM_FENCE);
            const int slot = (ring_cursor + ring_radius - back) % ring_radius;
            const __global uchar *frame = ring + slot * slot_stride;
            load_slm_tile_u8(frame, ring_pitch, W, H, ox, oy, lx, ly, tile);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
#endif
        if (!in_bounds) continue;
        for (int wy_i = 0; wy_i < wy_count; wy_i++) {
            const int wy = (wy_i & 1) ? ((wy_i + 1) >> 1) : -(wy_i >> 1);
            const int sy_base = ry + wy - oy;
            const uint pos_base = ((uint)back << 14) | ((uint)(wy + 32) << 7);
            // wxも中心(0)を含むチャンクから外側へ1重ループで交互走査し、序盤から早期打ち切り率を高める。
            for (int wx_i = 0; wx_i < wx_iters; wx_i++) {
                const int ci = c_mid + ((wx_i & 1) ? ((wx_i + 1) >> 1) : -(wx_i >> 1));
                if (ci < 0 || ci >= n_wx) continue;
                const int wx = first + ci * candidates;
                const int sx = rx + wx - ox;
                const uint limit = min(thresh_u, positions[gcap - 1] >> 17);
#if BM3D_PACKED_DOT
                uint8 sum = 0;
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int rj = match_row_order(j);
                    const __local uint *up = (const __local uint *)(tile + (sy_base + rj) * MG_TILE_W + sx);
                    const uint4 words = (uint4)(up[0], up[1], up[2], up[3]);
                    sum += match_ssd_row(ref_words[j], ref_sq[j], words);
                    if ((j == 0 || j == 1 || j == 3 || j == 5) && all(sum > limit)) break;
                }
                if (all(sum > limit)) continue;
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    const int wxc = wx + c;
                    const uint d = sum[c];
                    if (wxc < -BM3D_RANGE || wxc > BM3D_RANGE || d > thresh_u) continue;
                    const uint key = (d << 17) | pos_base | (uint)(wxc + 32);
                    if (key >= positions[gcap - 1]) continue;
                    #pragma unroll
                    for (int i = gcap - 1; i > 0; i--) {
                        positions[i] = clamp(key, positions[i - 1], positions[i]);
                    }
                    positions[0] = min(positions[0], key);
                    count = min(count + 1, gcap);
                }
#else
                float4 sum = (float4)(0.0f);
                const float flimit = (float)limit;
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int rj = match_row_order(j);
                    const __local uint *up = (const __local uint *)(tile + (sy_base + rj) * MG_TILE_W + sx);
                    const uint3 words = (uint3)(up[0], up[1], up[2]);
                    sum += match_ssd_row_f32(ref_words[j], words);
                    if (fmin(fmin(sum.x, sum.y), fmin(sum.z, sum.w)) > flimit) break;
                }
                if (fmin(fmin(sum.x, sum.y), fmin(sum.z, sum.w)) > flimit) continue;
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int wxc = wx + c;
                    const uint d = (uint)sum[c];
                    if (wxc < -BM3D_RANGE || wxc > BM3D_RANGE || d > thresh_u) continue;
                    const uint key = (d << 17) | pos_base | (uint)(wxc + 32);
                    if (key >= positions[gcap - 1]) continue;
                    #pragma unroll
                    for (int i = gcap - 1; i > 0; i--) {
                        positions[i] = clamp(key, positions[i - 1], positions[i]);
                    }
                    positions[0] = min(positions[0], key);
                    count = min(count + 1, gcap);
                }
#endif
            }
        }
    }

    if (!in_bounds) return;
    const int ref_id = rgy * ref_count_x + rgx;
    block_counts[ref_id] = (uchar)count;
    #pragma unroll
    for (int i = 0; i < gcap; i++) {
        if (i < count) {
            const uint pos = positions[i];
            const int idx = ref_id * gcap + i;
            vstore2((short2)((int)(pos & 127) - 32, (int)((pos >> 7) & 127) - 32), idx, similar_coords);
#if TEMPORAL
            similar_frame_idx[idx] = (pos >> 14) & 7;
#endif
        }
    }
}
#endif

#if defined(BM3D_MATCH_SUB4) && BM3D_MATCH_SUB4
// block_step=4専用: 8x8ブロックSSDを隣接4つの4x4サブブロックSSDの2x2和へ分解し、
// WG内8x8参照ブロック(計9x9=81個の4x4サブブロック)で変位(wx,wy)を同期走査することで
// 演算量・メモリアクセスを約1/4へ削減し、SLMキャッシュとTop-K 1ワードパックでスピルを解消する。
#define SUB4_CAND_W      (36 + 2 * BM3D_RANGE + 3)
#define SUB4_CAND_H      (36 + 2 * BM3D_RANGE)
#define SUB4_U8_STRIDE   ((SUB4_CAND_W + 7) & ~3)

#if bit_depth == 8
// 呼び出し元のcxは常に4の倍数(lx*4 + ci*4)であるため、SLMから2ワードのみ直接ロードしシフトを省く。
static inline uint4 sub4_ssd_u8(const uint ref_u[4],
#if BM3D_PACKED_DOT
    const uint ref_sq[4],
#endif
    const __local uchar *cand_tile, int cx, int cy) {
    uint4 sum = (uint4)(0u);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const __local uint *up = (const __local uint *)(cand_tile + (cy + j) * SUB4_U8_STRIDE + cx);
        const uint p0 = up[0];
        const uint p1 = up[1];
#if BM3D_PACKED_DOT
        const uint q0 = p0;
        const uint q1 = (p0 >> 8)  | (p1 << 24);
        const uint q2 = (p0 >> 16) | (p1 << 16);
        const uint q3 = (p0 >> 24) | (p1 << 8);
        const uint r = ref_u[j];
        const uint rsq = ref_sq[j];
        sum.x += rsq + dot_4x8packed_uu_uint(q0, q0) - 2u * dot_4x8packed_uu_uint(r, q0);
        sum.y += rsq + dot_4x8packed_uu_uint(q1, q1) - 2u * dot_4x8packed_uu_uint(r, q1);
        sum.z += rsq + dot_4x8packed_uu_uint(q2, q2) - 2u * dot_4x8packed_uu_uint(r, q2);
        sum.w += rsq + dot_4x8packed_uu_uint(q3, q3) - 2u * dot_4x8packed_uu_uint(r, q3);
#else
        const uchar4 c03 = as_uchar4(p0);
        const uchar4 c47 = as_uchar4(p1);
        const int4 c_03 = (int4)(c03.x, c03.y, c03.z, c03.w);
        const int4 c_14 = (int4)(c03.y, c03.z, c03.w, c47.x);
        const int4 c_25 = (int4)(c03.z, c03.w, c47.x, c47.y);
        const int4 c_36 = (int4)(c03.w, c47.x, c47.y, c47.z);
        const uchar4 rv = as_uchar4(ref_u[j]);
        int4 d;
        d = (int)rv.x - c_03; sum += as_uint4(mad24(d, d, (int4)(0)));
        d = (int)rv.y - c_14; sum += as_uint4(mad24(d, d, (int4)(0)));
        d = (int)rv.z - c_25; sum += as_uint4(mad24(d, d, (int4)(0)));
        d = (int)rv.w - c_36; sum += as_uint4(mad24(d, d, (int4)(0)));
#endif
    }
    return sum;
}

// gcap(16 vs 32)ごとにTop-K配列サイズを厳密に分けることで、
// コンパイラのSIMD16選択に伴うprivate memory退避(priv=2048B)を防ぐ。
#define DEFINE_MATCH_SUB4_U8(FN_NAME, GCAP_N) \
static inline void FN_NAME( \
    const __global uchar *src, int srcPitch, \
    int W, int H, int ref_count_x, int ref_count_y, __global short *similar_coords, \
    __global uchar *block_counts, int threshold, \
    __local uchar *cand_tile, __local uint *ref_extra, __local uint *ref_extra_sq, __local uint *s4) { \
    const int lx = get_local_id(0); \
    const int ly = get_local_id(1); \
    const int tid = ly * 8 + lx; \
    const int bx0 = get_group_id(0) * 8; \
    const int by0 = get_group_id(1) * 8; \
    const int rgx = bx0 + lx; \
    const int rgy = by0 + ly; \
    const int ox = bx0 * 4 - BM3D_RANGE; \
    const int oy = by0 * 4 - BM3D_RANGE; \
    for (int dy = ly; dy < SUB4_CAND_H; dy += 8) { \
        const int gy = clamp(oy + dy, 0, H - 1); \
        const __global uchar *row = src + gy * srcPitch; \
        __local uchar *dst_row = cand_tile + dy * SUB4_U8_STRIDE; \
        for (int dx = lx; dx < SUB4_CAND_W; dx += 8) { \
            dst_row[dx] = row[clamp(ox + dx, 0, W - 1)]; \
        } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    uint ref_main[4]; \
    uint ref_main_sq[4]; \
    { \
        const int rx0 = lx * 4 + BM3D_RANGE; \
        const int ry0 = ly * 4 + BM3D_RANGE; \
        for (int j = 0; j < 4; j++) { \
            const __local uchar *p = cand_tile + (ry0 + j) * SUB4_U8_STRIDE + rx0; \
            const uint v = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24); \
            ref_main[j] = v; \
            ref_main_sq[j] = dot_4x8packed_uu_uint(v, v); \
        } \
    } \
    const int has_extra = (tid < 17); \
    const int ex = (tid < 8) ? 8 : (tid - 8); \
    const int ey = (tid < 8) ? tid : 8; \
    if (has_extra) { \
        const int rx0 = ex * 4 + BM3D_RANGE; \
        const int ry0 = ey * 4 + BM3D_RANGE; \
        for (int j = 0; j < 4; j++) { \
            const __local uchar *p = cand_tile + (ry0 + j) * SUB4_U8_STRIDE + rx0; \
            const uint v = (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24); \
            ref_extra[tid * 4 + j] = v; \
            ref_extra_sq[tid * 4 + j] = dot_4x8packed_uu_uint(v, v); \
        } \
    } \
    uint keys[GCAP_N]; \
    for (int i = 0; i < GCAP_N; i++) keys[i] = 0xffffffffu; \
    int count = 0; \
    int buf = 0; \
    const uint thresh_u = (uint)threshold; \
    const int wy_count = 2 * BM3D_RANGE + 1; \
    const int n_wx = (2 * BM3D_RANGE) / 4 + 1; \
    const int c_mid = BM3D_RANGE / 4; \
    const int wx_iters = max(c_mid, n_wx - 1 - c_mid) * 2 + 1; \
    /* wy・wxともに中心優先順の1重ループで走査し、序盤でkeysを詰めて32段挿入ソートの実行回数を大幅削減する。 */ \
    for (int wy_i = 0; wy_i < wy_count; wy_i++) { \
        const int wy = (wy_i & 1) ? ((wy_i + 1) >> 1) : -(wy_i >> 1); \
        const int cy_main = ly * 4 + (wy + BM3D_RANGE); \
        const int cy_ext  = ey * 4 + (wy + BM3D_RANGE); \
        for (int wx_i = 0; wx_i < wx_iters; wx_i++) { \
            const int ci = c_mid + ((wx_i & 1) ? ((wx_i + 1) >> 1) : -(wx_i >> 1)); \
            if (ci < 0 || ci >= n_wx) continue; \
            const int wx = -BM3D_RANGE + ci * 4; \
            __local uint *s4_cur = s4 + buf * (4 * 81); \
            buf ^= 1; \
            const int cx_main = lx * 4 + ci * 4; \
            const uint4 sm = sub4_ssd_u8(ref_main, ref_main_sq, cand_tile, cx_main, cy_main); \
            const int m_idx = ly * 9 + lx; \
            s4_cur[0 * 81 + m_idx] = sm.x; \
            s4_cur[1 * 81 + m_idx] = sm.y; \
            s4_cur[2 * 81 + m_idx] = sm.z; \
            s4_cur[3 * 81 + m_idx] = sm.w; \
            if (has_extra) { \
                uint re[4], re_sq[4]; \
                for (int j = 0; j < 4; j++) { \
                    re[j] = ref_extra[tid * 4 + j]; \
                    re_sq[j] = ref_extra_sq[tid * 4 + j]; \
                } \
                const int cx_ext = ex * 4 + ci * 4; \
                const uint4 se = sub4_ssd_u8(re, re_sq, cand_tile, cx_ext, cy_ext); \
                const int e_idx = ey * 9 + ex; \
                s4_cur[0 * 81 + e_idx] = se.x; \
                s4_cur[1 * 81 + e_idx] = se.y; \
                s4_cur[2 * 81 + e_idx] = se.z; \
                s4_cur[3 * 81 + e_idx] = se.w; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            const int idx00 = ly * 9 + lx; \
            const uint pos_base = ((uint)(wy + 32) << 7); \
            for (int c = 0; c < 4; c++) { \
                const int wxc = wx + c; \
                if (wxc > BM3D_RANGE) break; \
                const int off = c * 81 + idx00; \
                const uint ssd = s4_cur[off] + s4_cur[off + 1] + s4_cur[off + 9] + s4_cur[off + 10]; \
                if (ssd > thresh_u) continue; \
                const uint key = (ssd << 17) | pos_base | (uint)(wxc + 32); \
                if (key >= keys[GCAP_N - 1]) continue; \
                for (int i = GCAP_N - 1; i > 0; i--) { \
                    keys[i] = clamp(key, keys[i - 1], keys[i]); \
                } \
                keys[0] = min(keys[0], key); \
                count = min(count + 1, GCAP_N); \
            } \
        } \
    } \
    if (rgx >= ref_count_x || rgy >= ref_count_y) return; \
    const int ref_id = rgy * ref_count_x + rgx; \
    block_counts[ref_id] = (uchar)count; \
    for (int i = 0; i < GCAP_N; i++) { \
        if (i < count) { \
            const uint pos = keys[i]; \
            const int idx = ref_id * GCAP_N + i; \
            vstore2((short2)((int)(pos & 127) - 32, (int)((pos >> 7) & 127) - 32), idx, similar_coords); \
        } \
    } \
}

#if BM3D_PACKED_DOT && !TEMPORAL
DEFINE_MATCH_SUB4_U8(match_group_sub4_u8_basic, GROUP_SIZE_BASIC)
DEFINE_MATCH_SUB4_U8(match_group_sub4_u8_wiener, GROUP_SIZE)
#endif
#endif

static inline float4 sub4_ssd_f32(const float4 ref_f[4], const __local float *cand_tile, int cx, int cy) {
    float4 sum = (float4)(0.0f);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const __local float *crow = cand_tile + (cy + j) * SUB4_CAND_W + cx;
        const float c0 = crow[0], c1 = crow[1], c2 = crow[2], c3 = crow[3];
        const float c4 = crow[4], c5 = crow[5], c6 = crow[6];
        const float4 r = ref_f[j];
        float4 d;
        d = r.x - (float4)(c0, c1, c2, c3); sum = fma(d, d, sum);
        d = r.y - (float4)(c1, c2, c3, c4); sum = fma(d, d, sum);
        d = r.z - (float4)(c2, c3, c4, c5); sum = fma(d, d, sum);
        d = r.w - (float4)(c3, c4, c5, c6); sum = fma(d, d, sum);
    }
    return sum;
}

static inline void match_group_sub4_f32(
    const __global uchar *src, int srcPitch,
#if TEMPORAL
    const __global uchar *ring, int ring_pitch, int slot_stride,
    int ring_cursor, int ring_radius, int ring_filled, __global uchar *similar_frame_idx,
#endif
    int W, int H, int ref_count_x, int ref_count_y, __global short *similar_coords,
    __global uchar *block_counts, int gcap, float threshold, int guide,
    __local float *cand_tile, __local float *ref_extra, __local float *s4) {

    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int tid = ly * 8 + lx;
    const int bx0 = get_group_id(0) * 8;
    const int by0 = get_group_id(1) * 8;
    const int rgx = bx0 + lx;
    const int rgy = by0 + ly;
    const int ox = bx0 * 4 - BM3D_RANGE;
    const int oy = by0 * 4 - BM3D_RANGE;

    // 1. 現在フレームの探索タイルをSLMへ協調ロード
    for (int dy = ly; dy < SUB4_CAND_H; dy += 8) {
        const int gy = clamp(oy + dy, 0, H - 1);
        const __global uchar *row = src + gy * srcPitch;
        __local float *dst_row = cand_tile + dy * SUB4_CAND_W;
        for (int dx = lx; dx < SUB4_CAND_W; dx += 8) {
            const int gx = clamp(ox + dx, 0, W - 1);
            dst_row[dx] = guide ? ((const __global float *)row)[gx] : (float)((const __global Type *)row)[gx];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. 各スレッドのメイン4x4と端17個の4x4参照サブブロックを保存
    float4 ref_main[4];
    {
        const int rx0 = lx * 4 + BM3D_RANGE;
        const int ry0 = ly * 4 + BM3D_RANGE;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const __local float *p = cand_tile + (ry0 + j) * SUB4_CAND_W + rx0;
            ref_main[j] = (float4)(p[0], p[1], p[2], p[3]);
        }
    }
    const int has_extra = (tid < 17);
    const int ex = (tid < 8) ? 8 : (tid - 8);
    const int ey = (tid < 8) ? tid : 8;
    if (has_extra) {
        const int rx0 = ex * 4 + BM3D_RANGE;
        const int ry0 = ey * 4 + BM3D_RANGE;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const __local float *p = cand_tile + (ry0 + j) * SUB4_CAND_W + rx0;
            __local float *d = ref_extra + tid * 16 + j * 4;
            d[0] = p[0]; d[1] = p[1]; d[2] = p[2]; d[3] = p[3];
        }
    }

    // 上位15bitに量子化距離(0..32766)、下位17bitに探索順位置をパックして
    // レジスタ消費を半減し、group_size=32でのスピルを完全に解消する。
    uint keys[GROUP_SIZE];
    #pragma unroll
    for (int i = 0; i < GROUP_SIZE; i++) keys[i] = 0xffffffffu;
    int count = 0;
#if !TEMPORAL
    const int ring_filled = 0;
#endif
    int buf = 0;
    const float inv_thresh_scale = (threshold > 0.0f) ? (32766.0f / threshold) : 0.0f;

    for (int back = 0; back <= ring_filled; back++) {
#if TEMPORAL
        if (back > 0) {
            barrier(CLK_LOCAL_MEM_FENCE);
            const int slot = (ring_cursor + ring_radius - back) % ring_radius;
            const __global uchar *frame = ring + slot * slot_stride;
            for (int dy = ly; dy < SUB4_CAND_H; dy += 8) {
                const int gy = clamp(oy + dy, 0, H - 1);
                const __global uchar *row = frame + gy * ring_pitch;
                __local float *dst_row = cand_tile + dy * SUB4_CAND_W;
                for (int dx = lx; dx < SUB4_CAND_W; dx += 8) {
                    const int gx = clamp(ox + dx, 0, W - 1);
                    dst_row[dx] = guide ? ((const __global float *)row)[gx] : (float)((const __global Type *)row)[gx];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
#endif
        for (int wy = -BM3D_RANGE; wy <= BM3D_RANGE; wy++) {
            const int cy_main = ly * 4 + (wy + BM3D_RANGE);
            const int cy_ext  = ey * 4 + (wy + BM3D_RANGE);
            for (int wx = -BM3D_RANGE; wx <= BM3D_RANGE; wx += 4) {
                __local float *s4_cur = s4 + buf * (4 * 81);
                buf ^= 1;
                const int cx_main = lx * 4 + (wx + BM3D_RANGE);
                const float4 sm = sub4_ssd_f32(ref_main, cand_tile, cx_main, cy_main);
                const int m_idx = ly * 9 + lx;
                s4_cur[0 * 81 + m_idx] = sm.x;
                s4_cur[1 * 81 + m_idx] = sm.y;
                s4_cur[2 * 81 + m_idx] = sm.z;
                s4_cur[3 * 81 + m_idx] = sm.w;

                if (has_extra) {
                    float4 re[4];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const __local float *p = ref_extra + tid * 16 + j * 4;
                        re[j] = (float4)(p[0], p[1], p[2], p[3]);
                    }
                    const int cx_ext = ex * 4 + (wx + BM3D_RANGE);
                    const float4 se = sub4_ssd_f32(re, cand_tile, cx_ext, cy_ext);
                    const int e_idx = ey * 9 + ex;
                    s4_cur[0 * 81 + e_idx] = se.x;
                    s4_cur[1 * 81 + e_idx] = se.y;
                    s4_cur[2 * 81 + e_idx] = se.z;
                    s4_cur[3 * 81 + e_idx] = se.w;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                const int idx00 = ly * 9 + lx;
                const uint pos_base = ((uint)back << 14) | ((uint)(wy + 32) << 7);
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    const int wxc = wx + c;
                    if (wxc > BM3D_RANGE) break;
                    const int off = c * 81 + idx00;
                    const float ssd = s4_cur[off] + s4_cur[off + 1] + s4_cur[off + 9] + s4_cur[off + 10];
                    if (ssd > threshold) continue;
                    const uint qd = min((uint)rint(ssd * inv_thresh_scale), 32766u);
                    const uint key = (qd << 17) | pos_base | (uint)(wxc + 32);
                    if (key >= keys[gcap - 1]) continue;
                    #pragma unroll
                    for (int i = gcap - 1; i > 0; i--) {
                        keys[i] = clamp(key, keys[i - 1], keys[i]);
                    }
                    keys[0] = min(keys[0], key);
                    count = min(count + 1, gcap);
                }
            }
        }
    }

    if (rgx >= ref_count_x || rgy >= ref_count_y) return;
    const int ref_id = rgy * ref_count_x + rgx;
    block_counts[ref_id] = (uchar)count;
    #pragma unroll
    for (int i = 0; i < gcap; i++) {
        if (i < count) {
            const uint pos = keys[i];
            const int idx = ref_id * gcap + i;
            vstore2((short2)((int)(pos & 127) - 32, (int)((pos >> 7) & 127) - 32), idx, similar_coords);
#if TEMPORAL
            similar_frame_idx[idx] = (pos >> 14) & 7;
#endif
        }
    }
}
#endif

#if BM3D_HAS_INTEL_REQD_SG && ((defined(BM3D_MATCH_SUB4) && BM3D_MATCH_SUB4 && BM3D_PACKED_DOT && !TEMPORAL) || (BM3D_MATCH_SLM && bit_depth == 8))
__attribute__((intel_reqd_sub_group_size(8)))
#endif
__kernel void kernel_bm3d_match(
    const __global uchar *src, const int srcPitch,
#if TEMPORAL
    const __global uchar *noisy_ring, const int noisy_ring_pitch,
    const int noisy_ring_slot_stride,
    const int ring_cursor, const int ring_radius, const int ring_filled,
#endif
    const int W, const int H,
    const int ref_count_x, const int ref_count_y,
    __global short *similar_coords,
#if TEMPORAL
    __global uchar *similar_frame_idx,
#endif
    __global uchar *block_counts,
    const int block_step, const int bm_range,
    const int dist_threshold) {

#if defined(BM3D_MATCH_SUB4) && BM3D_MATCH_SUB4 && (bit_depth > 8 || (BM3D_PACKED_DOT && !TEMPORAL))
#if bit_depth == 8
    __local uchar cand_tile[SUB4_CAND_H * SUB4_U8_STRIDE];
    __local uint  ref_extra[17 * 4];
    __local uint  ref_extra_sq[17 * 4];
    __local uint  s4[2 * 4 * 81];
    match_group_sub4_u8_basic(src, srcPitch,
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, dist_threshold,
        cand_tile, ref_extra, ref_extra_sq, s4);
#else
    __local float cand_tile[SUB4_CAND_H * SUB4_CAND_W];
    __local float ref_extra[17 * 16];
    __local float s4[2 * 4 * 81];
    match_group_sub4_f32(src, srcPitch,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, GROUP_SIZE_BASIC, (float)dist_threshold, 0,
        cand_tile, ref_extra, s4);
#endif
#elif BM3D_MATCH_SLM && bit_depth == 8
    __local uchar tile[MG_TILE_H * MG_TILE_W];
    match_group_slm_u8(src, srcPitch,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, GROUP_SIZE_BASIC, dist_threshold, tile);
#else
    match_group(src, srcPitch,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, block_step, bm_range,
        GROUP_SIZE_BASIC, dist_threshold, 0);
#endif
}

#if BM3D_HAS_INTEL_REQD_SG && BM3D_BASIC_U8 && ((defined(BM3D_MATCH_SUB4) && BM3D_MATCH_SUB4 && BM3D_PACKED_DOT && !TEMPORAL) || BM3D_MATCH_SLM)
__attribute__((intel_reqd_sub_group_size(8)))
#endif
__kernel void kernel_bm3d_match_basic(
#if BM3D_BASIC_U8
    const __global uchar *basic, const int basicPitch,
#if TEMPORAL
    const __global uchar *basic_ring, const int basic_ring_pitch,
    const int basic_ring_slot_stride,
    const int ring_cursor, const int ring_radius, const int ring_filled,
#endif
#else
    const __global float *basic, const int basicPitch,
#if TEMPORAL
    const __global float *basic_ring, const int basic_ring_pitch,
    const int basic_ring_slot_stride,
    const int ring_cursor, const int ring_radius, const int ring_filled,
#endif
#endif
    const int W, const int H,
    const int ref_count_x, const int ref_count_y,
    __global short *similar_coords,
#if TEMPORAL
    __global uchar *similar_frame_idx,
#endif
    __global uchar *block_counts,
    const int block_step, const int bm_range,
    const float dist_threshold) {

#if BM3D_BASIC_U8
#if defined(BM3D_MATCH_SUB4) && BM3D_MATCH_SUB4 && BM3D_PACKED_DOT && !TEMPORAL
    __local uchar cand_tile[SUB4_CAND_H * SUB4_U8_STRIDE];
    __local uint  ref_extra[17 * 4];
    __local uint  ref_extra_sq[17 * 4];
    __local uint  s4[2 * 4 * 81];
    match_group_sub4_u8_wiener(basic, basicPitch,
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, (int)rint(dist_threshold),
        cand_tile, ref_extra, ref_extra_sq, s4);
#elif BM3D_MATCH_SLM
    __local uchar tile[MG_TILE_H * MG_TILE_W];
    match_group_slm_u8(basic, basicPitch,
#if TEMPORAL
        basic_ring, basic_ring_pitch, basic_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, GROUP_SIZE, (int)rint(dist_threshold), tile);
#else
    match_group(basic, basicPitch,
#if TEMPORAL
        basic_ring, basic_ring_pitch, basic_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, block_step, bm_range,
        GROUP_SIZE, rint(dist_threshold), 0);
#endif
#else
#if defined(BM3D_MATCH_SUB4) && BM3D_MATCH_SUB4
    __local float cand_tile[SUB4_CAND_H * SUB4_CAND_W];
    __local float ref_extra[17 * 16];
    __local float s4[2 * 4 * 81];
    match_group_sub4_f32((const __global uchar *)basic, basicPitch,
#if TEMPORAL
        (const __global uchar *)basic_ring, basic_ring_pitch, basic_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, GROUP_SIZE, dist_threshold, 1,
        cand_tile, ref_extra, s4);
#else
    match_group((const __global uchar *)basic, basicPitch,
#if TEMPORAL
        (const __global uchar *)basic_ring, basic_ring_pitch, basic_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, block_step, bm_range,
        GROUP_SIZE, dist_threshold, 1);
#endif
#endif
}

// 各行の8要素を連続配置すると、行方向のローカルメモリアクセスをまとめられる。
static inline int tile_index(int n, int y, int x) {
    return n * 64 + y * 8 + x;
}

// 行を変換して列に持ち替える。逆変換でも元の行→列の順を保つ。
static inline void transform_tile(__local FType *tile, FType v[8], int n, int line, int inverse, int valid) {
    // 同じブロックの8スレッドでvalidは共通。無効なブロックも同期には参加する。
    if (valid) {
        if (inverse) idct8_row(v);
        else dct8_row(v);
        #pragma unroll
        for (int i = 0; i < 8; i++) tile[tile_index(n, line, i)] = v[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (valid) {
        #pragma unroll
        for (int i = 0; i < 8; i++) v[i] = tile[tile_index(n, i, line)];
        if (inverse) idct8_row(v);
        else dct8_row(v);
        #pragma unroll
        for (int i = 0; i < 8; i++) v[i] *= FCONST(DCT_NORM_2D);
    }
    if (!inverse) {
        // 未使用のブロックもHaarの入力になるため、呼び出し側で初期化したゼロを書き込む。
        #pragma unroll
        for (int i = 0; i < 8; i++) tile[tile_index(n, i, line)] = v[i];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// BasicとWienerで変換と散布を共用する。wienerは呼び出し側で定数にする。
static inline void filter_group(
    const __global uchar *src, int srcPitch,
    const __global float *basic, int basicPitch,
#if TEMPORAL
    const __global uchar *noisy_ring, int noisy_ring_pitch, int noisy_ring_slot_stride,
    const __global float *basic_ring, int basic_ring_pitch, int basic_ring_slot_stride,
    int ring_cursor, int ring_radius, const __global uchar *similar_frame_idx,
#endif
    int W, int H, const __global short *similar_coords,
    const __global uchar *block_counts, __global float *accumulator, int accPitch,
    __global float *weight_map, int wmapPitch, int block_step, int group_size,
    float sigma_scaled, float tau_1d, int wiener,
    __local FType *stack, __local FType *restore_tile, __local float *weights) {

    const int rx = get_group_id(0) * block_step;
    const int ry = get_group_id(1) * block_step;
    const int ref_id = get_group_id(1) * get_num_groups(0) + get_group_id(0);
    const int count = block_counts[ref_id];
    if (count == 0) return;
    const int base = ref_id * group_size;
    const int line = get_local_id(0);
    const int n = get_local_id(1);
    const float sigma_sq = sigma_scaled * sigma_scaled;
    const float sigma_sq_scaled = sigma_sq * (FSCALE_IN_F * FSCALE_IN_F);
    const FType tau_scaled = FCONST(tau_1d * FSCALE_IN_F);
    float sum = 0.0f;

    // 8枚ずつ2組のタイルを交互に使う。再利用までに別の組の変換で必ず同期する。
    // 17枚以上のWienerで上書きされる組だけ、逆変換まで各スレッドで保持する。
    FType8 first, second;
    // Haarは8枚単位。最後の組の不足分はゼロで埋め、全員が同期に参加する。
    for (int offset = 0; offset < count; offset += 8) {
        __local FType *tile = stack + (offset % 16) * BLOCK_SIZE_SQ;
        FType noise[8] = { FCONST(0.0f) };
        FType clean[8] = { FCONST(0.0f) };
        const int valid = offset + n < count;
        if (valid) {
            const int idx = base + offset + n;
            const int x = rx + similar_coords[2 * idx];
            const int y = ry + similar_coords[2 * idx + 1] + line;
            const __global uchar *input = src;
            const __global float *guide = basic;
            int pitch = srcPitch, guidePitch = basicPitch;
#if TEMPORAL
            const int back = similar_frame_idx[idx];
            if (back > 0) {
                const int slot = (ring_cursor + ring_radius - back) % ring_radius;
                input = noisy_ring + slot * noisy_ring_slot_stride;
                pitch = noisy_ring_pitch;
                if (wiener) {
                    guide = (const __global float *)((const __global uchar *)basic_ring + slot * basic_ring_slot_stride);
                    guidePitch = basic_ring_pitch;
                }
            }
#endif
#if bit_depth == 8 && defined(__ENDIAN_LITTLE__)
            // 読み出し位置を4バイト境界まで戻し、3ワードからDCT用の8画素を取り出す。
            const int left = x & ~3;
            if ((BM3D_USE_FP16 || !wiener || TEMPORAL) && (pitch & 3) == 0 && left >= 0 && left + 11 < W) {
                const int py = clamp(y, 0, H - 1);
                const uint3 p = vload3(0, (const __global uint *)(input + py * pitch + left));
                const int bits = 8 * (x & 3);
                const uint2 data = bits ? (p.xy >> bits) | (p.yz << (32 - bits)) : p.xy;
#if BM3D_USE_FP16
                vstore8(convert_half8(as_uchar8(data)) * FSCALE_IN, 0, noise);
                if (wiener) {
                    const __global uchar *row = (const __global uchar *)guide + py * guidePitch;
                    vstore8(convert_half8(vload8(0, (const __global float *)row + x) * FSCALE_IN_F), 0, clean);
                }
#else
                vstore8(convert_float8(as_uchar8(data)), 0, noise);
                if (wiener) {
                    const __global uchar *row = (const __global uchar *)guide + py * guidePitch;
                    vstore8(vload8(0, (const __global float *)row + x), 0, clean);
                }
#endif
            } else
#endif
            {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    noise[i] = FCONST(read_pixel(input, pitch, x + i, y, W, H) * FSCALE_IN_F);
                    if (wiener) clean[i] = FCONST(read_pixel_f32(guide, guidePitch, x + i, y, W, H) * FSCALE_IN_F);
                }
            }
        }
        transform_tile(tile, noise, n, line, 0, valid);
        // 各スレッドが同一周波数の係数を8枚分受け持つ。
        #pragma unroll
        for (int i = 0; i < 8; i++) noise[i] = tile[tile_index(i, n, line)];
        if (wiener) {
            // 原画の係数を読み終えてから、同じタイルで推定画像を変換する。
            barrier(CLK_LOCAL_MEM_FENCE);
            transform_tile(tile, clean, n, line, 0, valid);
            #pragma unroll
            for (int i = 0; i < 8; i++) clean[i] = tile[tile_index(i, n, line)];
        }
        FType coeff[8], guide_coeff[8];
        haar8(noise, coeff);
        if (wiener) haar8(clean, guide_coeff);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (wiener) {
                const float g = (float)guide_coeff[i];
                const float b2 = g * g;
                const float w = b2 * (1.0f / (b2 + sigma_sq_scaled));
                sum += w * w;
                coeff[i] = FCONST((float)coeff[i] * w);
            } else if (fabs(coeff[i]) <= tau_scaled) {
                coeff[i] = FCONST(0.0f);
            } else {
                sum += 1.0f;
            }
        }
        ihaar8(coeff, noise);
        if (group_size > 16 && offset + 16 < count) {
            if (offset == 0) first = vload8(0, noise);
            else second = vload8(0, noise);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) tile[tile_index(i, n, line)] = noise[i];
        }
    }

    // 重みは8枚ごとに分けず、全ブロックの係数から算出する。
    weights[n * 8 + line] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n == 0) {
        #pragma unroll
        for (int i = 1; i < 8; i++) sum += weights[i * 8 + line];
        weights[line] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) total += weights[i];
#if BM3D_INT_ATOMIC
    // 分子・分母で共通の1/sigma_sqを約分し、固定小数点int32のatomic_addで加算する。
    // total<=1e-12f時は元実装のwx=1.0fに相当するsigma_sqを用いる。
    const float wx = (total > 1e-12f) ? fmin(1.0f / total, 32.0f) : fmin(sigma_sq, 32.0f);
    const float4 window_acc = (wx * BM3D_ACC_SCALE * FSCALE_OUT) * (c_kaiser1d * c_kaiser1d[min(line, 7 - line)]);
#if !BM3D_BLOCK_WEIGHTS
    const float4 window_wmap = (wx * BM3D_WMAP_SCALE) * (c_kaiser1d * c_kaiser1d[min(line, 7 - line)]);
#else
    const int wx_int = (int)rint(wx * BM3D_WMAP_SCALE);
#endif
#else
    const float wx = (total > 1e-12f) ? 1.0f / (sigma_sq * total) : 1.0f;
    // Kaiser窓は上下左右と転置で対称。列ごとの重みは4個で足りる。
    const float4 window = (wx * FSCALE_OUT) * (c_kaiser1d * c_kaiser1d[min(line, 7 - line)]);
#if !BM3D_BLOCK_WEIGHTS
    const float4 window_w = wx * (c_kaiser1d * c_kaiser1d[min(line, 7 - line)]);
#endif
#endif

    for (int offset = 0; offset < count; offset += 8) {
        __local FType *tile = stack + (offset % 16) * BLOCK_SIZE_SQ;
        if (group_size > 16 && offset + 16 < count) {
            // 保存分を専用タイルで逆変換する。2組目は前の列読み出し完了を待つ。
            tile = restore_tile;
            const FType8 saved = (offset == 0) ? first : second;
            if (offset != 0) barrier(CLK_LOCAL_MEM_FENCE);
            #pragma unroll
            for (int i = 0; i < 8; i++) tile[tile_index(i, n, line)] = saved[i];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const int idx = base + offset + n;
        int active = offset + n < count;
#if TEMPORAL
        // 過去のブロックは係数と重みにだけ寄与し、現在フレームへの散布には使わない。
        active = active && similar_frame_idx[idx] == 0;
#endif
        FType v[8];
        if (active) {
            #pragma unroll
            for (int i = 0; i < 8; i++) v[i] = tile[tile_index(n, line, i)];
        }
        transform_tile(tile, v, n, line, 1, active);
        if (!active) continue;
        const int x = rx + similar_coords[2 * idx] + line;
        const int y = ry + similar_coords[2 * idx + 1];
#if BM3D_BLOCK_WEIGHTS
        // 同じ座標のブロックは重みだけを先に集約し、窓の適用は正規化時に行う。
        // 左端の画素が画面外でも、ブロックの一部が画面に入れば集約対象になる。
        if (line == 0 && x >= -7 && x < W && y >= -7 && y < H) {
#if BM3D_INT_ATOMIC
            __global int *row = (__global int *)((__global uchar *)weight_map + (y + 7) * wmapPitch);
            bm3d_add_fixed(&row[x + 7], wmapPitch, wx_int);
#else
            __global float *row = (__global float *)((__global uchar *)weight_map + (y + 7) * wmapPitch);
            atomic_add_global_float(&row[x + 7], wx);
#endif
        }
#endif
        if (x < 0 || x >= W) continue;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const int py = y + i;
            if (py < 0 || py >= H) continue;
#if BM3D_INT_ATOMIC
            __global int *acc_row = (__global int *)((__global uchar *)accumulator + py * accPitch);
            const int ii = min(i, 7 - i);
            bm3d_add_fixed(&acc_row[x], accPitch, convert_int_sat_rte((float)v[i] * window_acc[ii]));
#if !BM3D_BLOCK_WEIGHTS
            __global int *wmap_row = (__global int *)((__global uchar *)weight_map + py * wmapPitch);
            bm3d_add_weight(&wmap_row[x], wmapPitch, (int)rint(window_wmap[ii]));
#endif
#else
            __global float *acc_row = (__global float *)((__global uchar *)accumulator + py * accPitch);
            const int ii = min(i, 7 - i);
            atomic_add_global_float(&acc_row[x], (float)v[i] * window[ii]);
#if !BM3D_BLOCK_WEIGHTS
            __global float *wmap_row = (__global float *)((__global uchar *)weight_map + py * wmapPitch);
            atomic_add_global_float(&wmap_row[x], window_w[ii]);
#endif
#endif
        }
    }
}

#if BM3D_USE_FP16
#define STACK_SIZE_H2(count) (((count) + 7) / 8 * 4 * BLOCK_SIZE_SQ)

// 順変換の1/8正規化はロード時の1/64スケールに、逆変換の1/8正規化はihaar8_h2_scaledに吸収済みのため乗算不要。
static inline void transform_tile_h2(__local half2 *tile, half2 v[8], int n, int line, int inverse, int valid) {
    if (valid) {
        if (inverse) idct8_row_h2(v);
        else dct8_row_h2(v);
        #pragma unroll
        for (int i = 0; i < 8; i++) tile[tile_index(n, line, i)] = v[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (valid) {
        #pragma unroll
        for (int i = 0; i < 8; i++) v[i] = tile[tile_index(n, i, line)];
        if (inverse) idct8_row_h2(v);
        else dct8_row_h2(v);
    }
    if (!inverse) {
        #pragma unroll
        for (int i = 0; i < 8; i++) tile[tile_index(n, i, line)] = v[i];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// noiseとguideの読込を分離し、transform_tile_h2(noise)実行中にguideがライブレジスタを圧迫するのを防ぐ。
static inline half8 load_block_row_noise_h(
    const __global uchar *src, int srcPitch,
#if TEMPORAL
    const __global uchar *noisy_ring, int noisy_ring_pitch, int noisy_ring_slot_stride,
    int ring_cursor, int ring_radius, const __global uchar *similar_frame_idx,
#endif
    int W, int H, int rx, int ry, int line, int idx,
    const __global short *similar_coords) {

    const int x = rx + similar_coords[2 * idx];
    const int y = ry + similar_coords[2 * idx + 1] + line;
    const __global uchar *input = src;
    int pitch = srcPitch;
#if TEMPORAL
    const int back = similar_frame_idx[idx];
    if (back > 0) {
        const int slot = (ring_cursor + ring_radius - back) % ring_radius;
        input = noisy_ring + slot * noisy_ring_slot_stride;
        pitch = noisy_ring_pitch;
    }
#endif
#if bit_depth == 8 && defined(__ENDIAN_LITTLE__)
    const int left = x & ~3;
    if ((pitch & 3) == 0 && left >= 0 && left + 11 < W) {
        const int py = clamp(y, 0, H - 1);
        const uint3 p = vload3(0, (const __global uint *)(input + py * pitch + left));
        const int bits = 8 * (x & 3);
        const uint2 data = bits ? (p.xy >> bits) | (p.yz << (32 - bits)) : p.xy;
        return convert_half8(as_uchar8(data)) * FSCALE_H2_IN;
    }
#endif
    half tmp[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        tmp[i] = (half)(read_pixel(input, pitch, x + i, y, W, H) * FSCALE_H2_IN_F);
    }
    return vload8(0, tmp);
}

static inline half8 load_block_row_guide_h(
#if BM3D_BASIC_FP16
    const __global half *basic, int basicPitch,
#if TEMPORAL
    const __global half *basic_ring, int basic_ring_pitch, int basic_ring_slot_stride,
    int ring_cursor, int ring_radius, const __global uchar *similar_frame_idx,
#endif
#else
    const __global float *basic, int basicPitch,
#if TEMPORAL
    const __global float *basic_ring, int basic_ring_pitch, int basic_ring_slot_stride,
    int ring_cursor, int ring_radius, const __global uchar *similar_frame_idx,
#endif
#endif
    int W, int H, int rx, int ry, int line, int idx,
    const __global short *similar_coords) {

    const int x = rx + similar_coords[2 * idx];
    const int y = ry + similar_coords[2 * idx + 1] + line;
#if BM3D_BASIC_FP16
    const __global half *guide = basic;
#else
    const __global float *guide = basic;
#endif
    int guidePitch = basicPitch;
#if TEMPORAL
    const int back = similar_frame_idx[idx];
    if (back > 0) {
        const int slot = (ring_cursor + ring_radius - back) % ring_radius;
#if BM3D_BASIC_FP16
        guide = (const __global half *)((const __global uchar *)basic_ring + slot * basic_ring_slot_stride);
#else
        guide = (const __global float *)((const __global uchar *)basic_ring + slot * basic_ring_slot_stride);
#endif
        guidePitch = basic_ring_pitch;
    }
#endif
    const int py = clamp(y, 0, H - 1);
    const __global uchar *row = (const __global uchar *)guide + py * guidePitch;
    if (x >= 0 && x + 7 < W) {
#if BM3D_BASIC_FP16
        return vload8(0, (const __global half *)row + x);
#else
        return convert_half8(vload8(0, (const __global float *)row + x) * FSCALE_H2_IN_F);
#endif
    }
    half tmp[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int px = clamp(x + i, 0, W - 1);
#if BM3D_BASIC_FP16
        tmp[i] = ((const __global half *)row)[px];
#else
        tmp[i] = (half)(((const __global float *)row)[px] * FSCALE_H2_IN_F);
#endif
    }
    return vload8(0, tmp);
}

static inline void scatter_block_col_h(
    const half v[8], int rx, int ry, int line, int idx, int W, int H,
    const __global short *similar_coords,
    __global float *accumulator, int accPitch,
    __global float *weight_map, int wmapPitch,
#if BM3D_INT_ATOMIC
    float4 window_acc,
#if !BM3D_BLOCK_WEIGHTS
    float4 window_wmap
#else
    int wx_int
#endif
#else
    float4 window,
#if !BM3D_BLOCK_WEIGHTS
    float4 window_w
#else
    float wx
#endif
#endif
) {
    const int x = rx + similar_coords[2 * idx] + line;
    const int y = ry + similar_coords[2 * idx + 1];
#if BM3D_BLOCK_WEIGHTS
    if (line == 0 && x >= -7 && x < W && y >= -7 && y < H) {
#if BM3D_INT_ATOMIC
        __global int *row = (__global int *)((__global uchar *)weight_map + (y + 7) * wmapPitch);
        bm3d_add_fixed(&row[x + 7], wmapPitch, wx_int);
#else
        __global float *row = (__global float *)((__global uchar *)weight_map + (y + 7) * wmapPitch);
        atomic_add_global_float(&row[x + 7], wx);
#endif
    }
#endif
    if (x < 0 || x >= W) return;
    if (y >= 0 && y + 7 < H) {
        // ブロック全体が画面内の高速パス(境界分岐・毎行乗算を削減)。
#if BM3D_INT_ATOMIC
        __global uchar *ap = (__global uchar *)accumulator + y * accPitch + x * (int)sizeof(int);
#if !BM3D_BLOCK_WEIGHTS
        __global uchar *wp = (__global uchar *)weight_map + y * wmapPitch + x * (int)sizeof(int);
#endif
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const int ii = min(i, 7 - i);
            bm3d_add_fixed((__global int *)ap, accPitch, convert_int_sat_rte((float)v[i] * window_acc[ii]));
            ap += accPitch;
#if !BM3D_BLOCK_WEIGHTS
            bm3d_add_weight((__global int *)wp, wmapPitch, (int)rint(window_wmap[ii]));
            wp += wmapPitch;
#endif
        }
#else
        __global uchar *ap = (__global uchar *)accumulator + y * accPitch + x * (int)sizeof(float);
#if !BM3D_BLOCK_WEIGHTS
        __global uchar *wp = (__global uchar *)weight_map + y * wmapPitch + x * (int)sizeof(float);
#endif
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const int ii = min(i, 7 - i);
            atomic_add_global_float((volatile __global float *)ap, (float)v[i] * window[ii]);
            ap += accPitch;
#if !BM3D_BLOCK_WEIGHTS
            atomic_add_global_float((volatile __global float *)wp, window_w[ii]);
            wp += wmapPitch;
#endif
        }
#endif
        return;
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int py = y + i;
        if (py < 0 || py >= H) continue;
        const int ii = min(i, 7 - i);
#if BM3D_INT_ATOMIC
        __global int *acc_row = (__global int *)((__global uchar *)accumulator + py * accPitch);
        bm3d_add_fixed(&acc_row[x], accPitch, convert_int_sat_rte((float)v[i] * window_acc[ii]));
#if !BM3D_BLOCK_WEIGHTS
        __global int *wmap_row = (__global int *)((__global uchar *)weight_map + py * wmapPitch);
        bm3d_add_weight(&wmap_row[x], wmapPitch, (int)rint(window_wmap[ii]));
#endif
#else
        __global float *acc_row = (__global float *)((__global uchar *)accumulator + py * accPitch);
        atomic_add_global_float(&acc_row[x], (float)v[i] * window[ii]);
#if !BM3D_BLOCK_WEIGHTS
        __global float *wmap_row = (__global float *)((__global uchar *)weight_map + py * wmapPitch);
        atomic_add_global_float(&wmap_row[x], window_w[ii]);
#endif
#endif
    }
}

static inline void filter_group_h2(
    const __global uchar *src, int srcPitch,
#if BM3D_BASIC_FP16
    const __global half *basic, int basicPitch,
#else
    const __global float *basic, int basicPitch,
#endif
#if TEMPORAL
    const __global uchar *noisy_ring, int noisy_ring_pitch, int noisy_ring_slot_stride,
#if BM3D_BASIC_FP16
    const __global half *basic_ring, int basic_ring_pitch, int basic_ring_slot_stride,
#else
    const __global float *basic_ring, int basic_ring_pitch, int basic_ring_slot_stride,
#endif
    int ring_cursor, int ring_radius, const __global uchar *similar_frame_idx,
#endif
    int W, int H, const __global short *similar_coords,
    const __global uchar *block_counts, __global float *accumulator, int accPitch,
    __global float *weight_map, int wmapPitch, int block_step, int group_size,
    float sigma_scaled, float tau_1d, int wiener,
    __local half2 *stack, __local half2 *restore_tile, __local float *weights) {

    const int rx = get_group_id(0) * block_step;
    const int ry = get_group_id(1) * block_step;
    const int ref_id = get_group_id(1) * get_num_groups(0) + get_group_id(0);
    const int count = block_counts[ref_id];
    if (count == 0) return;
    const int base = ref_id * group_size;
    const int line = get_local_id(0);
    const int n = get_local_id(1); // 0..3
    const float sigma_sq = sigma_scaled * sigma_scaled;
    const float sigma_sq_base = sigma_sq * (FSCALE_IN_F * FSCALE_IN_F);
    const float tau_base = tau_1d * FSCALE_IN_F;
    float sum = 0.0f;

    half8 first_x, first_y, second_x, second_y;
    for (int offset = 0; offset < count && offset < group_size; offset += 8) {
        __local half2 *tile = stack + ((offset >> 3) & 1) * (4 * BLOCK_SIZE_SQ);
        const int valid0 = (offset + n) < count;
        const int valid1 = (offset + n + 4) < count;
        half8 n0 = (half8)((half)0.0f), n1 = (half8)((half)0.0f);
        if (valid0) {
            n0 = load_block_row_noise_h(src, srcPitch,
#if TEMPORAL
                noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride,
                ring_cursor, ring_radius, similar_frame_idx,
#endif
                W, H, rx, ry, line, base + offset + n, similar_coords);
        }
        if (valid1) {
            n1 = load_block_row_noise_h(src, srcPitch,
#if TEMPORAL
                noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride,
                ring_cursor, ring_radius, similar_frame_idx,
#endif
                W, H, rx, ry, line, base + offset + n + 4, similar_coords);
        }
        half2 noise[8];
        noise[0] = (half2)(n0.s0, n1.s0); noise[1] = (half2)(n0.s1, n1.s1);
        noise[2] = (half2)(n0.s2, n1.s2); noise[3] = (half2)(n0.s3, n1.s3);
        noise[4] = (half2)(n0.s4, n1.s4); noise[5] = (half2)(n0.s5, n1.s5);
        noise[6] = (half2)(n0.s6, n1.s6); noise[7] = (half2)(n0.s7, n1.s7);

        transform_tile_h2(tile, noise, n, line, 0, valid0 || valid1);
        // 2周波数(y=n と y=n+4)の8ブロック分を4回のhalf2ペア読込(計8回のd32)で一括取得
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const half2 a = tile[tile_index(k, n, line)];
            const half2 b = tile[tile_index(k, n + 4, line)];
            noise[k]     = (half2)(a.x, b.x);
            noise[k + 4] = (half2)(a.y, b.y);
        }
        half2 coeff[8];
        haar8_h2_unnorm(noise, coeff);
        if (wiener) {
            // noiseの係数取得とHaar完了後にguideをロードすることで、ライブレジスタ消費を抑える。
            half8 c0 = (half8)((half)0.0f), c1 = (half8)((half)0.0f);
            if (valid0) {
                c0 = load_block_row_guide_h(basic, basicPitch,
#if TEMPORAL
                    basic_ring, basic_ring_pitch, basic_ring_slot_stride,
                    ring_cursor, ring_radius, similar_frame_idx,
#endif
                    W, H, rx, ry, line, base + offset + n, similar_coords);
            }
            if (valid1) {
                c1 = load_block_row_guide_h(basic, basicPitch,
#if TEMPORAL
                    basic_ring, basic_ring_pitch, basic_ring_slot_stride,
                    ring_cursor, ring_radius, similar_frame_idx,
#endif
                    W, H, rx, ry, line, base + offset + n + 4, similar_coords);
            }
            half2 clean[8];
            clean[0] = (half2)(c0.s0, c1.s0); clean[1] = (half2)(c0.s1, c1.s1);
            clean[2] = (half2)(c0.s2, c1.s2); clean[3] = (half2)(c0.s3, c1.s3);
            clean[4] = (half2)(c0.s4, c1.s4); clean[5] = (half2)(c0.s5, c1.s5);
            clean[6] = (half2)(c0.s6, c1.s6); clean[7] = (half2)(c0.s7, c1.s7);
            barrier(CLK_LOCAL_MEM_FENCE);
            transform_tile_h2(tile, clean, n, line, 0, valid0 || valid1);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const half2 a = tile[tile_index(k, n, line)];
                const half2 b = tile[tile_index(k, n + 4, line)];
                clean[k]     = (half2)(a.x, b.x);
                clean[k + 4] = (half2)(a.y, b.y);
            }
            half2 guide_coeff[8];
            haar8_h2_unnorm(clean, guide_coeff);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                // 非正規化Haarの帯域別倍率: i<2は8倍, i<4は4倍, i>=4は2倍。逆変換+IDCT正規化(1/8)も同時に掛ける。
                const float sig_i = (i < 2) ? (sigma_sq_base * 8.0f) : ((i < 4) ? (sigma_sq_base * 4.0f) : (sigma_sq_base * 2.0f));
                const float inv_s = (i < 2) ? 0.015625f : ((i < 4) ? 0.03125f : 0.0625f);
                const float gx = (float)guide_coeff[i].x;
                const float gy = (float)guide_coeff[i].y;
                const float b2x = gx * gx;
                const float b2y = gy * gy;
                const float wx_i = b2x * (1.0f / (b2x + sig_i));
                const float wy_i = b2y * (1.0f / (b2y + sig_i));
                sum += wx_i * wx_i + wy_i * wy_i;
                coeff[i] = (half2)((half)((float)coeff[i].x * (wx_i * inv_s)), (half)((float)coeff[i].y * (wy_i * inv_s)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const half tau_i = (i < 2) ? (half)(tau_base * 2.8284271247461903f)
                                 : ((i < 4) ? (half)(tau_base * 2.0f) : (half)(tau_base * 1.4142135623730951f));
                const half inv_s = (i < 2) ? (half)0.015625f : ((i < 4) ? (half)0.03125f : (half)0.0625f);
                half cx = coeff[i].x;
                half cy = coeff[i].y;
                if (fabs(cx) <= tau_i) cx = (half)0.0f; else { sum += 1.0f; cx *= inv_s; }
                if (fabs(cy) <= tau_i) cy = (half)0.0f; else { sum += 1.0f; cy *= inv_s; }
                coeff[i] = (half2)(cx, cy);
            }
        }
        ihaar8_h2_unnorm(coeff, noise);
        if (group_size > 16 && offset + 16 < count) {
            const half8 sx = (half8)(noise[0].x, noise[1].x, noise[2].x, noise[3].x,
                                     noise[4].x, noise[5].x, noise[6].x, noise[7].x);
            const half8 sy = (half8)(noise[0].y, noise[1].y, noise[2].y, noise[3].y,
                                     noise[4].y, noise[5].y, noise[6].y, noise[7].y);
            if (offset == 0) { first_x = sx; first_y = sy; }
            else             { second_x = sx; second_y = sy; }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                tile[tile_index(k, n, line)]     = (half2)(noise[k].x, noise[k + 4].x);
                tile[tile_index(k, n + 4, line)] = (half2)(noise[k].y, noise[k + 4].y);
            }
        }
    }

    // 重み集約 (32スレッド)。サブグループ対応環境はsub_group_reduce_addでbarrierを2回→1回へ削減。
#if defined(cl_khr_subgroups) || defined(cl_intel_subgroups)
    const float sg_sum = sub_group_reduce_add(sum);
    if (get_sub_group_local_id() == 0) {
        weights[get_sub_group_id()] = sg_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = 0.0f;
    const uint nsg = get_num_sub_groups();
    for (uint i = 0; i < nsg; i++) total += weights[i];
#else
    weights[n * 8 + line] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n == 0) {
        sum += weights[8 + line] + weights[16 + line] + weights[24 + line];
        weights[line] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) total += weights[i];
#endif
#if BM3D_INT_ATOMIC
    const float wx = (total > 1e-12f) ? fmin(1.0f / total, 32.0f) : fmin(sigma_sq, 32.0f);
    const float4 window_acc = (wx * BM3D_ACC_SCALE * FSCALE_OUT) * (c_kaiser1d * c_kaiser1d[min(line, 7 - line)]);
#if !BM3D_BLOCK_WEIGHTS
    const float4 window_wmap = (wx * BM3D_WMAP_SCALE) * (c_kaiser1d * c_kaiser1d[min(line, 7 - line)]);
#else
    const int wx_int = (int)rint(wx * BM3D_WMAP_SCALE);
#endif
#else
    const float wx = (total > 1e-12f) ? 1.0f / (sigma_sq * total) : 1.0f;
    const float4 window = (wx * FSCALE_OUT) * (c_kaiser1d * c_kaiser1d[min(line, 7 - line)]);
#if !BM3D_BLOCK_WEIGHTS
    const float4 window_w = wx * (c_kaiser1d * c_kaiser1d[min(line, 7 - line)]);
#endif
#endif

    for (int offset = 0; offset < count && offset < group_size; offset += 8) {
        __local half2 *tile = stack + ((offset >> 3) & 1) * (4 * BLOCK_SIZE_SQ);
        if (group_size > 16 && offset + 16 < count) {
            tile = restore_tile;
            const half8 sx = (offset == 0) ? first_x : second_x;
            const half8 sy = (offset == 0) ? first_y : second_y;
            if (offset != 0) barrier(CLK_LOCAL_MEM_FENCE);
            tile[tile_index(0, n, line)]     = (half2)(sx.s0, sx.s4);
            tile[tile_index(1, n, line)]     = (half2)(sx.s1, sx.s5);
            tile[tile_index(2, n, line)]     = (half2)(sx.s2, sx.s6);
            tile[tile_index(3, n, line)]     = (half2)(sx.s3, sx.s7);
            tile[tile_index(0, n + 4, line)] = (half2)(sy.s0, sy.s4);
            tile[tile_index(1, n + 4, line)] = (half2)(sy.s1, sy.s5);
            tile[tile_index(2, n + 4, line)] = (half2)(sy.s2, sy.s6);
            tile[tile_index(3, n + 4, line)] = (half2)(sy.s3, sy.s7);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const int idx0 = base + offset + n;
        const int idx1 = base + offset + n + 4;
        int active0 = (offset + n) < count;
        int active1 = (offset + n + 4) < count;
#if TEMPORAL
        active0 = active0 && similar_frame_idx[idx0] == 0;
        active1 = active1 && similar_frame_idx[idx1] == 0;
#endif
        half2 v[8];
        if (active0 || active1) {
            #pragma unroll
            for (int i = 0; i < 8; i++) v[i] = tile[tile_index(n, line, i)];
        }
        transform_tile_h2(tile, v, n, line, 1, active0 || active1);
        if (active0) {
            half v0[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) v0[i] = v[i].x;
            scatter_block_col_h(v0, rx, ry, line, idx0, W, H, similar_coords,
                accumulator, accPitch, weight_map, wmapPitch,
#if BM3D_INT_ATOMIC
                window_acc,
#if !BM3D_BLOCK_WEIGHTS
                window_wmap
#else
                wx_int
#endif
#else
                window,
#if !BM3D_BLOCK_WEIGHTS
                window_w
#else
                wx
#endif
#endif
            );
        }
        if (active1) {
            half v1[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) v1[i] = v[i].y;
            scatter_block_col_h(v1, rx, ry, line, idx1, W, H, similar_coords,
                accumulator, accPitch, weight_map, wmapPitch,
#if BM3D_INT_ATOMIC
                window_acc,
#if !BM3D_BLOCK_WEIGHTS
                window_wmap
#else
                wx_int
#endif
#else
                window,
#if !BM3D_BLOCK_WEIGHTS
                window_w
#else
                wx
#endif
#endif
            );
        }
    }
}
#endif

__kernel void kernel_bm3d_basic(
    const __global uchar *src, const int srcPitch,
#if TEMPORAL
    const __global uchar *noisy_ring, const int noisy_ring_pitch,
    const int noisy_ring_slot_stride,
    const int ring_cursor, const int ring_radius,
#endif
    const int W, const int H,
    const __global short *similar_coords,
#if TEMPORAL
    const __global uchar *similar_frame_idx,
#endif
    const __global uchar *block_counts,
    __global float *accumulator, const int accPitch,
    __global float *weight_map,  const int wmapPitch,
    const int block_step,
    const float sigma_scaled, const float tau_1d) {

#if BM3D_USE_FP16
    __local half2 stack[STACK_SIZE_H2(GROUP_SIZE_BASIC)];
    __local float weights[32];
    filter_group_h2(src, srcPitch, 0, 0,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride,
        0, 0, 0, ring_cursor, ring_radius, similar_frame_idx,
#endif
        W, H, similar_coords, block_counts, accumulator, accPitch,
        weight_map, wmapPitch, block_step, GROUP_SIZE_BASIC, sigma_scaled, tau_1d, 0,
        stack, 0, weights);
#else
    __local FType stack[STACK_SIZE(GROUP_SIZE_BASIC)];
    __local float weights[64];
    filter_group(src, srcPitch, 0, 0,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride,
        0, 0, 0, ring_cursor, ring_radius, similar_frame_idx,
#endif
        W, H, similar_coords, block_counts, accumulator, accPitch,
        weight_map, wmapPitch, block_step, GROUP_SIZE_BASIC, sigma_scaled, tau_1d, 0,
        stack, 0, weights);
#endif
}

__kernel void kernel_bm3d_wiener(
    const __global uchar *src, const int srcPitch,
#if TEMPORAL
    const __global uchar *noisy_ring, const int noisy_ring_pitch,
    const int noisy_ring_slot_stride,
#endif
#if BM3D_BASIC_FP16
    const __global half *basic, const int basicPitch,
#if TEMPORAL
    const __global half *basic_ring, const int basic_ring_pitch,
    const int basic_ring_slot_stride,
    const int ring_cursor, const int ring_radius,
#endif
#else
    const __global float *basic, const int basicPitch,
#if TEMPORAL
    const __global float *basic_ring, const int basic_ring_pitch,
    const int basic_ring_slot_stride,
    const int ring_cursor, const int ring_radius,
#endif
#endif
    const int W, const int H,
    const __global short *similar_coords,
#if TEMPORAL
    const __global uchar *similar_frame_idx,
#endif
    const __global uchar *block_counts,
    __global float *accumulator, const int accPitch,
    __global float *weight_map,  const int wmapPitch,
    const int block_step,
    const float sigma_scaled) {

#if BM3D_USE_FP16
    __local half2 stack[STACK_SIZE_H2((GROUP_SIZE > 16 ? 16 : GROUP_SIZE))];
#if GROUP_SIZE > 16
    __local half2 restore_tile[STACK_SIZE_H2(8)];
#else
    __local half2 *restore_tile = 0;
#endif
    __local float weights[32];
    filter_group_h2(src, srcPitch, basic, basicPitch,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride,
        basic_ring, basic_ring_pitch, basic_ring_slot_stride, ring_cursor, ring_radius, similar_frame_idx,
#endif
        W, H, similar_coords, block_counts, accumulator, accPitch,
        weight_map, wmapPitch, block_step, GROUP_SIZE, sigma_scaled, 0.0f, 1,
        stack, restore_tile, weights);
#else
    __local FType stack[STACK_SIZE((GROUP_SIZE > 16 ? 16 : GROUP_SIZE))];
#if GROUP_SIZE > 16
    __local FType restore_tile[STACK_SIZE(8)];
#else
    __local FType *restore_tile = 0;
#endif
    __local float weights[64];
    filter_group(src, srcPitch, basic, basicPitch,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride,
        basic_ring, basic_ring_pitch, basic_ring_slot_stride, ring_cursor, ring_radius, similar_frame_idx,
#endif
        W, H, similar_coords, block_counts, accumulator, accPitch,
        weight_map, wmapPitch, block_step, GROUP_SIZE, sigma_scaled, 0.0f, 1,
        stack, restore_tile, weights);
#endif
}
