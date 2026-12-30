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

// 散布用の8×8のKaiser窓（β=2）は対称なため左上の4×4だけを保持する。
__constant float4 c_kaiser[4] = {
    (float4)(0.1924f, 0.2989f, 0.3846f, 0.4325f),
    (float4)(0.2989f, 0.4642f, 0.5974f, 0.6717f),
    (float4)(0.3846f, 0.5974f, 0.7688f, 0.8644f),
    (float4)(0.4325f, 0.6717f, 0.8644f, 0.9718f)
};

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
// wxからフレーム定数の1/sigma_sqを約分し、1/totalを[0,16]に抑えることで
// 32bit符号付き整数に収めつつ高精度を維持する。
#if BM3D_INT_ATOMIC
#define BM3D_ACC_SCALE  (2048.0f / (float)(1 << (bit_depth - 8)))
#define BM3D_WMAP_SCALE 262144.0f
#define BM3D_NORM_SCALE (BM3D_WMAP_SCALE / BM3D_ACC_SCALE)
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

// 8-point DCT-II (in-place via temporaries). Normalised at the end.
static inline void dct8_row(float v[8]) {
    float s[8], t[2], tmp;
    s[0] = v[0] + v[7]; s[1] = v[1] + v[6]; s[2] = v[2] + v[5]; s[3] = v[3] + v[4];
    s[4] = v[3] - v[4]; s[5] = v[2] - v[5]; s[6] = v[1] - v[6]; s[7] = v[0] - v[7];
    float u0 = s[0] + s[3];
    float u1 = s[1] + s[2];
    float u2 = s[1] - s[2];
    float u3 = s[0] - s[3];
    tmp = DCT_C3A * (s[4] + s[7]);
    float u4 = tmp + (DCT_C3B - DCT_C3A) * s[7];
    float u7 = tmp - (DCT_C3A + DCT_C3B) * s[4];
    tmp = DCT_C1A * (s[5] + s[6]);
    float u5 = tmp + (DCT_C1B - DCT_C1A) * s[6];
    float u6 = tmp - (DCT_C1A + DCT_C1B) * s[5];
    v[0] = u0 + u1;
    v[4] = u0 - u1;
    tmp = DCT_S2C3A * (u2 + u3);
    v[2] = tmp + (DCT_S2C3B - DCT_S2C3A) * u3;
    v[6] = tmp - (DCT_S2C3A + DCT_S2C3B) * u2;
    t[0] = u4 + u6;
    t[1] = u5 + u7;
    v[3] = (u7 - u5) * DCT_SQRT2;
    v[5] = (u4 - u6) * DCT_SQRT2;
    v[1] = t[0] + t[1];
    v[7] = t[1] - t[0];
}

// 8-point IDCT-II (in-place via temporaries). Normalised at the end.
static inline void idct8_row(float v[8]) {
    float r[8], s4[2], tmp;
    s4[0] = v[1] - v[7];
    float st5 = v[3] * DCT_SQRT2;
    float st6 = v[5] * DCT_SQRT2;
    s4[1] = v[1] + v[7];
    r[0] = v[0] + v[4];
    r[1] = v[0] - v[4];
    tmp = DCT_S2C3A * (v[2] + v[6]);
    r[2] = tmp - (DCT_S2C3A + DCT_S2C3B) * v[6];
    r[3] = tmp + (DCT_S2C3B - DCT_S2C3A) * v[2];
    r[4] = s4[0] + st6;
    r[5] = s4[1] - st5;
    r[6] = s4[0] - st6;
    r[7] = st5 + s4[1];
    float w[8];
    w[0] = r[0] + r[3];
    w[1] = r[1] + r[2];
    w[2] = r[1] - r[2];
    w[3] = r[0] - r[3];
    tmp = DCT_C3A * (r[4] + r[7]);
    w[4] = tmp - (DCT_C3A + DCT_C3B) * r[7];
    w[7] = tmp + (DCT_C3B - DCT_C3A) * r[4];
    tmp = DCT_C1A * (r[5] + r[6]);
    w[5] = tmp - (DCT_C1A + DCT_C1B) * r[6];
    w[6] = tmp + (DCT_C1B - DCT_C1A) * r[5];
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
static inline void haar8(float x[8], float y[8]) {
    int k = 8;
    for (int j = 0; j < 3; j++) {
        int k2 = k;
        k >>= 1;
        for (int i = 0; i < k; i++) {
            int i2 = i << 1;
            int i21 = i2 + 1;
            y[i]     = (x[i2] + x[i21]) * HAAR_INV_SQRT2;
            y[i + k] = (x[i2] - x[i21]) * HAAR_INV_SQRT2;
        }
        for (int i = 0; i < k2; i++) x[i] = y[i];
    }
}

static inline void ihaar8(float x[8], float y[8]) {
    int k = 1;
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < k; i++) {
            int i2 = i << 1;
            int ik = i + k;
            y[i2]     = (x[i] + x[ik]) * HAAR_INV_SQRT2;
            y[i2 + 1] = (x[i] - x[ik]) * HAAR_INV_SQRT2;
        }
        k <<= 1;
        for (int i = 0; i < k; i++) x[i] = y[i];
    }
}

static inline float bm3d_weight(const __global float *map, int pitch, int x, int y) {
#if BM3D_BLOCK_WEIGHTS
    // ブロック左上の座標に7を足して保存しているので、画素(x,y)に寄与する
    // 8×8個の重みは(x,y)から連続して読める。Kaiser窓の対称な位置を先に足す。
    float w = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
#if BM3D_INT_ATOMIC
        const __global int *a = (const __global int *)((const __global uchar *)map + (y + i) * pitch);
        const __global int *b = (const __global int *)((const __global uchar *)map + (y + 7 - i) * pitch);
        const float8 v = convert_float8(vload8(0, a + x) + vload8(0, b + x));
#else
        const __global float *a = (const __global float *)((const __global uchar *)map + (y + i) * pitch);
        const __global float *b = (const __global float *)((const __global uchar *)map + (y + 7 - i) * pitch);
        const float8 v = vload8(0, a + x) + vload8(0, b + x);
#endif
        w += dot(c_kaiser[i], v.lo + v.hi.wzyx);
    }
    return w;
#else
#if BM3D_INT_ATOMIC
    return (float)((const __global int *)((const __global uchar *)map + y * pitch))[x];
#else
    return ((const __global float *)((const __global uchar *)map + y * pitch))[x];
#endif
#endif
}

// kernel_bm3d_normalize: per output pixel, write sat(acc / w). When
// weight_map is exactly zero (a pixel no reference patch contributed
// to - only possible at extreme image edges with tight bm_range), the
// source pixel passes through.
__kernel void kernel_bm3d_normalize(
    __global uchar *dst, const int dstPitch,
    const __global uchar *src, const int srcPitch,
    const int W, const int H,
    const __global float *accumulator, const int accPitch,
    const __global float *weight_map,  const int wmapPitch,
    const float pixel_max) {

    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= W || y >= H) return;

    const float w = bm3d_weight(weight_map, wmapPitch, x, y);

    __global Type *dst_row = (__global Type *)(dst + y * dstPitch);
    if (w <= 0.0f) {
        const __global Type *src_row = (const __global Type *)(src + y * srcPitch);
        dst_row[x] = src_row[x];
    } else {
#if BM3D_INT_ATOMIC
        const __global int *acc_row = (const __global int *)((const __global char *)accumulator + y * accPitch);
        const float v = ((float)acc_row[x] / w) * BM3D_NORM_SCALE;
#else
        const __global float *acc_row = (const __global float *)((const __global char *)accumulator + y * accPitch);
        const float v = acc_row[x] / w;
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
    __global float *dst, const int dstPitch,
    const __global uchar *src, const int srcPitch,
    const int W, const int H,
    const __global float *accumulator, const int accPitch,
    const __global float *weight_map,  const int wmapPitch) {

    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= W || y >= H) return;

    __global float *dst_row = (__global float *)((__global char *)dst + y * dstPitch);
    const float w = bm3d_weight(weight_map, wmapPitch, x, y);
    if (w <= 0.0f) {
        const __global Type *src_row = (const __global Type *)(src + y * srcPitch);
        dst_row[x] = (float)src_row[x];
    } else {
#if BM3D_INT_ATOMIC
        const __global int *acc_row = (const __global int *)((const __global char *)accumulator + y * accPitch);
        dst_row[x] = ((float)acc_row[x] / w) * BM3D_NORM_SCALE;
#else
        const __global float *acc_row = (const __global float *)((const __global char *)accumulator + y * accPitch);
        dst_row[x] = acc_row[x] / w;
#endif
    }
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
    // 上位候補の保持でレジスタが不足する場合、途中打ち切りまでに使う参照行を優先する。
    const int cache_rows = (packed || gcap <= 8) ? 8 : (gcap <= 16 ? 4 : 1);
    float8 ref[8];
#if BM3D_PACKED_DOT
    uint2 ref_words[8];
    uint ref_sq[8];
#endif
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        if (j < cache_rows) ref[j] = match_reference(src, srcPitch, rx, ry + j, W, H, guide);
#if BM3D_PACKED_DOT
        if (packed) {
            const uint2 v = as_uint2(convert_uchar8(ref[j]));
            ref_words[j] = v;
            ref_sq[j] = dot_4x8packed_uu_uint(v.x, v.x) + dot_4x8packed_uu_uint(v.y, v.y);
        }
#endif
    }
    float distances[GROUP_SIZE];
    uint positions[GROUP_SIZE];
    #pragma unroll
    for (int i = 0; i < GROUP_SIZE; i++) {
        distances[i] = 1e30f;
        positions[i] = 0xffffffffu;
    }
    int count = 0;
#if !TEMPORAL
    const int ring_filled = 0;
#endif
    // 8bit原画では先頭を4バイト境界まで戻し、両端の範囲外候補を挿入前に除く。
    const int first = -bm_range - (packed ? ((rx - bm_range) & 3) : 0);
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
        for (int wy = -bm_range; wy <= bm_range; wy++) {
            for (int wx = first; wx <= bm_range; wx += candidates) {
                // 各行のSSDは非負。全候補が閾値または現在の最下位を超えたら残りを省く。
                const int x = rx + wx;
                float8 dist = 0.0f;
#if BM3D_PACKED_DOT
                if (packed) {
                    const uint limit = min((uint)threshold, positions[gcap - 1] >> 17);
                    uint8 sum = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const __global uchar *row = frame + clamp(ry + wy + j, 0, H - 1) * pitch;
                        const uint4 words = match_words(row, pitch, x, W);
                        sum += match_ssd_row(ref_words[j], ref_sq[j], words);
                        if ((j == 1 || j == 4) && all(sum > limit)) break;
                    }
                    if (all(sum > limit)) continue;
                    dist = convert_float8(sum);
                } else
#endif
                {
                    // 16bitでは整数SSDが32bitを超えるため、差分からfloatで計算する。
                    const float limit = fmin(threshold, distances[gcap - 1]);
                    float nearest = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const __global uchar *row = frame + clamp(ry + wy + j, 0, H - 1) * pitch;
                        const float16 pixels = match_pixels(row, pitch, x, W, guide);
                        const float8 r = j < cache_rows ? ref[j] : match_reference(src, srcPitch, rx, ry + j, W, H, guide);
                        #pragma unroll
                        for (int i = 0; i < 8; i++) {
                            const float4 diff = r[i] - (float4)(pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]);
                            dist.lo += diff * diff;
                        }
                        // 部分SSDの最小値でも上限を超えたら、4候補の残りの行を読まない。
                        nearest = fmin(fmin(dist.x, dist.y), fmin(dist.z, dist.w));
                        if (nearest > limit) break;
                    }
                    if (nearest > limit) continue;
                }
                #pragma unroll
                for (int c = 0; c < candidates; c++) {
                    const float d = dist[c];
                    if (wx + c < -bm_range || wx + c > bm_range || d > threshold) continue;
                    // 下位17bitは探索順（履歴3bit、縦横各7bit）。同距離は先着優先。
                    const uint pos = (back << 14) | ((wy + 32) << 7) | (wx + c + 32);
                    if (packed) {
                        // 8bit原画の採用範囲は整数SSDで0〜2500。位置と合わせて1ワードで比較できる。
                        const uint key = ((uint)d << 17) | pos;
                        if (key >= positions[gcap - 1]) continue;
                        // 挿入後の各順位は、元の隣接2要素の間に新しいキーを収めた値になる。
                        #pragma unroll
                        for (int i = gcap - 1; i > 0; i--) {
                            positions[i] = clamp(key, positions[i - 1], positions[i]);
                        }
                        positions[0] = min(positions[0], key);
                    } else {
                        if (d >= distances[gcap - 1]) continue;
                        #pragma unroll
                        for (int i = gcap - 1; i > 0; i--) {
                            const uint p = d < distances[i - 1] ? positions[i - 1] : pos;
                            positions[i] = d < distances[i] ? p : positions[i];
                            distances[i] = clamp(d, distances[i - 1], distances[i]);
                        }
                        if (d < distances[0]) {
                            distances[0] = d;
                            positions[0] = pos;
                        }
                    }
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

    match_group(src, srcPitch,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, block_step, bm_range,
        GROUP_SIZE_BASIC, dist_threshold, 0);
}

__kernel void kernel_bm3d_match_basic(
    const __global float *basic, const int basicPitch,
#if TEMPORAL
    const __global float *basic_ring, const int basic_ring_pitch,
    const int basic_ring_slot_stride,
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
    const float dist_threshold) {

    match_group((const __global uchar *)basic, basicPitch,
#if TEMPORAL
        (const __global uchar *)basic_ring, basic_ring_pitch, basic_ring_slot_stride, ring_cursor, ring_radius, ring_filled, similar_frame_idx,
#endif
        W, H, ref_count_x, ref_count_y, similar_coords, block_counts, block_step, bm_range,
        GROUP_SIZE, dist_threshold, 1);
}

// 各行の8要素を連続配置すると、行方向のローカルメモリアクセスをまとめられる。
static inline int tile_index(int n, int y, int x) {
    return n * 64 + y * 8 + x;
}

// 行を変換して列に持ち替える。逆変換でも元の行→列の順を保つ。
static inline void transform_tile(__local float *tile, float v[8], int n, int line, int inverse, int valid) {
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
        for (int i = 0; i < 8; i++) v[i] *= DCT_NORM_2D;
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
    __local float *stack, __local float *restore_tile, __local float *weights) {

    const int rx = get_group_id(0) * block_step;
    const int ry = get_group_id(1) * block_step;
    const int ref_id = get_group_id(1) * get_num_groups(0) + get_group_id(0);
    const int count = block_counts[ref_id];
    if (count == 0) return;
    const int base = ref_id * group_size;
    const int line = get_local_id(0);
    const int n = get_local_id(1);
    const float sigma_sq = sigma_scaled * sigma_scaled;
    float sum = 0.0f;

    // 8枚ずつ2組のタイルを交互に使う。再利用までに別の組の変換で必ず同期する。
    // 17枚以上のWienerで上書きされる組だけ、逆変換まで各スレッドで保持する。
    float8 first, second;
    // Haarは8枚単位。最後の組の不足分はゼロで埋め、全員が同期に参加する。
    for (int offset = 0; offset < count; offset += 8) {
        __local float *tile = stack + (offset % 16) * BLOCK_SIZE_SQ;
        float noise[8] = { 0 };
        float clean[8] = { 0 };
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
            // 空間方向のみのWienerでは大きいグループで遅くなるため、従来の読み出しを使う。
            const int left = x & ~3;
            if ((!wiener || TEMPORAL) && (pitch & 3) == 0 && left >= 0 && left + 11 < W) {
                const int py = clamp(y, 0, H - 1);
                const uint3 p = vload3(0, (const __global uint *)(input + py * pitch + left));
                const int bits = 8 * (x & 3);
                const uint2 data = bits ? (p.xy >> bits) | (p.yz << (32 - bits)) : p.xy;
                vstore8(convert_float8(as_uchar8(data)), 0, noise);
                if (wiener) {
                    const __global uchar *row = (const __global uchar *)guide + py * guidePitch;
                    vstore8(vload8(0, (const __global float *)row + x), 0, clean);
                }
            } else
#endif
            {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    noise[i] = read_pixel(input, pitch, x + i, y, W, H);
                    if (wiener) clean[i] = read_pixel_f32(guide, guidePitch, x + i, y, W, H);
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
        float coeff[8], guide_coeff[8];
        haar8(noise, coeff);
        if (wiener) haar8(clean, guide_coeff);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            if (wiener) {
                const float b2 = guide_coeff[i] * guide_coeff[i];
                const float w = b2 * (1.0f / (b2 + sigma_sq));
                sum += w * w;
                coeff[i] *= w;
            } else if (fabs(coeff[i]) <= tau_1d) {
                coeff[i] = 0.0f;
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
    const float4 window_acc = (wx * BM3D_ACC_SCALE) * c_kaiser[min(line, 7 - line)];
#if !BM3D_BLOCK_WEIGHTS
    const float4 window_wmap = (wx * BM3D_WMAP_SCALE) * c_kaiser[min(line, 7 - line)];
#else
    const int wx_int = (int)rint(wx * BM3D_WMAP_SCALE);
#endif
#else
    const float wx = (total > 1e-12f) ? 1.0f / (sigma_sq * total) : 1.0f;
    // Kaiser窓は上下左右と転置で対称。列ごとの重みは4個で足りる。
    const float4 window = wx * c_kaiser[min(line, 7 - line)];
#endif

    for (int offset = 0; offset < count; offset += 8) {
        __local float *tile = stack + (offset % 16) * BLOCK_SIZE_SQ;
        if (group_size > 16 && offset + 16 < count) {
            // 保存分を専用タイルで逆変換する。2組目は前の列読み出し完了を待つ。
            tile = restore_tile;
            const float8 saved = (offset == 0) ? first : second;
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
        float v[8];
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
            atomic_add((volatile __global int *)&row[x + 7], wx_int);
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
            atomic_add((volatile __global int *)&acc_row[x], (int)rint(v[i] * window_acc[ii]));
#if !BM3D_BLOCK_WEIGHTS
            __global int *wmap_row = (__global int *)((__global uchar *)weight_map + py * wmapPitch);
            atomic_add((volatile __global int *)&wmap_row[x], (int)rint(window_wmap[ii]));
#endif
#else
            __global float *acc_row = (__global float *)((__global uchar *)accumulator + py * accPitch);
            const float pix_w = window[min(i, 7 - i)];
            atomic_add_global_float(&acc_row[x], v[i] * pix_w);
#if !BM3D_BLOCK_WEIGHTS
            __global float *wmap_row = (__global float *)((__global uchar *)weight_map + py * wmapPitch);
            atomic_add_global_float(&wmap_row[x], pix_w);
#endif
#endif
        }
    }
}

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

    __local float stack[STACK_SIZE(GROUP_SIZE_BASIC)];
    __local float weights[64];
    filter_group(src, srcPitch, 0, 0,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride,
        0, 0, 0, ring_cursor, ring_radius, similar_frame_idx,
#endif
        W, H, similar_coords, block_counts, accumulator, accPitch,
        weight_map, wmapPitch, block_step, GROUP_SIZE_BASIC, sigma_scaled, tau_1d, 0,
        stack, 0, weights);
}

__kernel void kernel_bm3d_wiener(
    const __global uchar *src, const int srcPitch,
#if TEMPORAL
    const __global uchar *noisy_ring, const int noisy_ring_pitch,
    const int noisy_ring_slot_stride,
#endif
    const __global float *basic, const int basicPitch,
#if TEMPORAL
    const __global float *basic_ring, const int basic_ring_pitch,
    const int basic_ring_slot_stride,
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
    const float sigma_scaled) {

    __local float stack[STACK_SIZE((GROUP_SIZE > 16 ? 16 : GROUP_SIZE))];
    __local float restore_tile[STACK_SIZE(8)];
    __local float weights[64];
    filter_group(src, srcPitch, basic, basicPitch,
#if TEMPORAL
        noisy_ring, noisy_ring_pitch, noisy_ring_slot_stride,
        basic_ring, basic_ring_pitch, basic_ring_slot_stride, ring_cursor, ring_radius, similar_frame_idx,
#endif
        W, H, similar_coords, block_counts, accumulator, accPitch,
        weight_map, wmapPitch, block_step, GROUP_SIZE, sigma_scaled, 0.0f, 1,
        stack, restore_tile, weights);
}
