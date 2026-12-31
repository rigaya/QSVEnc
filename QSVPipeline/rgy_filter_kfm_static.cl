// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc/VCEEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2026 rigaya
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
// ------------------------------------------------------------------------------------------

#ifndef Type
#define Type uchar
#endif

#define KFM_CAT_(a, b) a##b
#define KFM_CAT(a, b) KFM_CAT_(a, b)
#define Type2 KFM_CAT(Type, 2)
#define Type4 KFM_CAT(Type, 4)

static inline int4 kfm_to_int4(const Type4 v) {
#if bit_depth > 8
    return (int4)(v.x, v.y, v.z, v.w);
#else
    return convert_int4(v);
#endif
}

static inline Type4 kfm_to_type4(const int4 v) {
#if bit_depth > 8
    return convert_ushort4_sat(v);
#else
    return convert_uchar4_sat(v);
#endif
}

static inline Type4 kfm_to_type4_float(const float4 v) {
#if bit_depth > 8
    return convert_ushort4_sat(v);
#else
    return convert_uchar4_sat(v);
#endif
}

static inline int4 kfm_calc_combe4(const Type4 a, const Type4 b, const Type4 c, const Type4 d, const Type4 e) {
    const int4 diff = kfm_to_int4(a) + kfm_to_int4(c) * 4 + kfm_to_int4(e) - (kfm_to_int4(b) + kfm_to_int4(d)) * 3;
    return max(diff, -diff);
}

__kernel void kernel_kfm_static(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    const __global Type *pSrc = (const __global Type *)(src + y * srcPitch + x * (int)sizeof(Type));
    __global Type *pDst = (__global Type *)(dst + y * dstPitch + x * (int)sizeof(Type));
    pDst[0] = pSrc[0];
}

__kernel void kernel_kfm_static_from_diff5(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src0,
    const __global uchar *src1,
    const __global uchar *src2,
    const __global uchar *src3,
    const __global uchar *src4,
    const int srcPitch,
    const int width,
    const int height,
    const int threshStatic,
    const int threshMotion) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int srcPitchT = srcPitch / (int)sizeof(Type);
    const int dstPitchT = dstPitch / (int)sizeof(Type);
    const int off = x + y * srcPitchT;
    const int v0 = ((const __global Type *)src0)[off];
    const int v1 = ((const __global Type *)src1)[off];
    const int v2 = ((const __global Type *)src2)[off];
    const int v3 = ((const __global Type *)src3)[off];
    const int v4 = ((const __global Type *)src4)[off];
    const int minv = min(min(v0, v1), min(v2, min(v3, v4)));
    const int maxv = max(max(v0, v1), max(v2, max(v3, v4)));
    const int diff = maxv - minv;
    int coef = 0;
    if (diff <= threshStatic) {
        coef = 128;
    } else if (diff < threshMotion) {
        coef = ((threshMotion - diff) * 128) / max(threshMotion - threshStatic, 1);
    }
    ((__global Type *)dst)[x + y * dstPitchT] = (Type)clamp(coef, 0, 128);
}

__kernel void kernel_kfm_zero(
    __global uchar *dst,
    const int dstPitch,
    const int width,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    __global Type *pDst = (__global Type *)(dst + y * dstPitch + x * (int)sizeof(Type));
    pDst[0] = (Type)0;
}

__kernel void kernel_kfm_temporal_diff5(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src0,
    const __global uchar *src1,
    const __global uchar *src2,
    const __global uchar *src3,
    const __global uchar *src4,
    const int srcPitch,
    const int width4,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width4 || y >= height) return;

    const int off = y * (srcPitch / (int)sizeof(Type4)) + x;
    const Type4 a = ((const __global Type4 *)src0)[off];
    const Type4 b = ((const __global Type4 *)src1)[off];
    const Type4 c = ((const __global Type4 *)src2)[off];
    const Type4 d = ((const __global Type4 *)src3)[off];
    const Type4 e = ((const __global Type4 *)src4)[off];
    const int4 minv = min(min(kfm_to_int4(a), kfm_to_int4(b)), min(kfm_to_int4(c), min(kfm_to_int4(d), kfm_to_int4(e))));
    const int4 maxv = max(max(kfm_to_int4(a), kfm_to_int4(b)), max(kfm_to_int4(c), max(kfm_to_int4(d), kfm_to_int4(e))));
    ((__global Type4 *)dst)[y * (dstPitch / (int)sizeof(Type4)) + x] = kfm_to_type4(maxv - minv);
}

__kernel void kernel_kfm_temporal_min_diff5_3(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src0,
    const __global uchar *src1,
    const __global uchar *src2,
    const __global uchar *src3,
    const __global uchar *src4,
    const __global uchar *src5,
    const __global uchar *src6,
    const int srcPitch,
    const int width4,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width4 || y >= height) return;

    const int off = y * (srcPitch / (int)sizeof(Type4)) + x;
    const int4 v0 = kfm_to_int4(((const __global Type4 *)src0)[off]);
    const int4 v1 = kfm_to_int4(((const __global Type4 *)src1)[off]);
    const int4 v2 = kfm_to_int4(((const __global Type4 *)src2)[off]);
    const int4 v3 = kfm_to_int4(((const __global Type4 *)src3)[off]);
    const int4 v4 = kfm_to_int4(((const __global Type4 *)src4)[off]);
    const int4 v5 = kfm_to_int4(((const __global Type4 *)src5)[off]);
    const int4 v6 = kfm_to_int4(((const __global Type4 *)src6)[off]);

#if bit_depth <= 8
    // 共通する中央3フレームの極値を再利用する。16bitでは改善しなかったため元の式を維持する。
    const int4 min234 = min(v2, min(v3, v4));
    const int4 max234 = max(v2, max(v3, v4));
    const int4 diff0 = max(max(v0, v1), max234) - min(min(v0, v1), min234);
    const int4 diff1 = max(max(v1, v5), max234) - min(min(v1, v5), min234);
    const int4 diff2 = max(max(v5, v6), max234) - min(min(v5, v6), min234);
    ((__global Type4 *)dst)[y * (dstPitch / (int)sizeof(Type4)) + x] = kfm_to_type4(min(diff0, min(diff1, diff2)));
#else
    const int4 min0 = min(min(v0, v1), min(v2, min(v3, v4)));
    const int4 max0 = max(max(v0, v1), max(v2, max(v3, v4)));
    const int4 diff0 = max0 - min0;

    const int4 min1 = min(min(v1, v2), min(v3, min(v4, v5)));
    const int4 max1 = max(max(v1, v2), max(v3, max(v4, v5)));
    const int4 diff1 = max1 - min1;

    const int4 min2 = min(min(v2, v3), min(v4, min(v5, v6)));
    const int4 max2 = max(max(v2, v3), max(v4, max(v5, v6)));
    const int4 diff2 = max2 - min2;

    ((__global Type4 *)dst)[y * (dstPitch / (int)sizeof(Type4)) + x] = kfm_to_type4(min(diff0, min(diff1, diff2)));
#endif
}

__kernel void kernel_kfm_min_frames3(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src0,
    const __global uchar *src1,
    const __global uchar *src2,
    const int srcPitch,
    const int width4,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width4 || y >= height) return;

    const int off = y * (srcPitch / (int)sizeof(Type4)) + x;
    const int4 minv = min(kfm_to_int4(((const __global Type4 *)src0)[off]),
                          min(kfm_to_int4(((const __global Type4 *)src1)[off]),
                              kfm_to_int4(((const __global Type4 *)src2)[off])));
    ((__global Type4 *)dst)[y * (dstPitch / (int)sizeof(Type4)) + x] = kfm_to_type4(minv);
}

__kernel void kernel_kfm_calc_combe(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width4,
    const int height,
    const int srcYOffset) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width4 || y >= height) return;

    const int srcPitch4 = srcPitch / (int)sizeof(Type4);
    const int dstPitch4 = dstPitch / (int)sizeof(Type4);
    const __global Type4 *s = (const __global Type4 *)src;
    const int yy = y + srcYOffset;
    const int yy0 = yy - 2;
    const int yy1 = yy - 1;
    const int yy3 = yy + 1;
    const int yy4 = yy + 2;
    const int4 combe = kfm_calc_combe4(s[x + yy0 * srcPitch4], s[x + yy1 * srcPitch4],
                                       s[x + yy * srcPitch4],
                                       s[x + yy3 * srcPitch4], s[x + yy4 * srcPitch4]);
    ((__global Type4 *)dst)[x + y * dstPitch4] = kfm_to_type4(clamp(combe >> 2, (int4)0, (int4)((1 << bit_depth) - 1)));
}

__kernel void kernel_kfm_merge_uv_coefs_420(
    __global uchar *flagY,
    const int pitchY,
    const __global uchar *flagU,
    const __global uchar *flagV,
    const int pitchUV,
    const int widthUV,
    const int heightUV) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= widthUV || y >= heightUV) return;

    const __global Type *fu = (const __global Type *)(flagU + y * pitchUV);
    const __global Type *fv = (const __global Type *)(flagV + y * pitchUV);
    const Type2 uv = (Type2)max(fu[x], fv[x]);

    __global Type2 *fy0 = (__global Type2 *)(flagY + (y * 2 + 0) * pitchY);
    __global Type2 *fy1 = (__global Type2 *)(flagY + (y * 2 + 1) * pitchY);
    fy0[x] = max(fy0[x], uv);
    fy1[x] = max(fy1[x], uv);
}

__kernel void kernel_kfm_extend_coefs(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width4,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width4 || y >= height) return;

    const int srcPitch4 = srcPitch / (int)sizeof(Type4);
    const int dstPitch4 = dstPitch / (int)sizeof(Type4);
    const int y0 = max(y - 1, 0);
    const int y1 = min(y + 1, height - 1);
    const __global Type4 *s = (const __global Type4 *)src;
    const int4 v = max(kfm_to_int4(s[x + y0 * srcPitch4]),
                       max(kfm_to_int4(s[x + y * srcPitch4]), kfm_to_int4(s[x + y1 * srcPitch4])));
    ((__global Type4 *)dst)[x + y * dstPitch4] = kfm_to_type4(v);
}

__kernel void kernel_kfm_and_coefs(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *diff,
    const int diffPitch,
    const int width4,
    const int height,
    const float invcombe,
    const float invdiff) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width4 || y >= height) return;

    const int dstPitch4 = dstPitch / (int)sizeof(Type4);
    const int diffPitch4 = diffPitch / (int)sizeof(Type4);
    const float4 combe = clamp(convert_float4(kfm_to_int4(((__global Type4 *)dst)[x + y * dstPitch4])) * invcombe - 1.0f, -0.5f, 0.5f);
    const float4 df = clamp(convert_float4(kfm_to_int4(((const __global Type4 *)diff)[x + y * diffPitch4])) * (-invdiff) + 1.0f, -0.5f, 0.5f);
    ((__global Type4 *)dst)[x + y * dstPitch4] = kfm_to_type4_float(max(combe + df, 0.0f) * 128.0f + 0.5f);
}

__kernel void kernel_kfm_apply_uv_coefs_420(
    const __global uchar *flagY,
    const int pitchY,
    __global uchar *flagU,
    __global uchar *flagV,
    const int pitchUV,
    const int widthUV,
    const int heightUV) {
    const int x = get_global_id(0) * 2;
    const int y = get_global_id(1);
    if (x >= widthUV || y >= heightUV) return;

    if (x + 1 < widthUV) {
        const __global Type4 *fy0 = (const __global Type4 *)(flagY + (y * 2 + 0) * pitchY);
        const __global Type4 *fy1 = (const __global Type4 *)(flagY + (y * 2 + 1) * pitchY);
        const int4 top = kfm_to_int4(fy0[x >> 1]);
        const int4 bottom = kfm_to_int4(fy1[x >> 1]);
        const Type2 outv = (Type2)(
            (top.x + top.y + bottom.x + bottom.y + 2) >> 2,
            (top.z + top.w + bottom.z + bottom.w + 2) >> 2);
        ((__global Type2 *)(flagU + y * pitchUV))[x >> 1] = outv;
        ((__global Type2 *)(flagV + y * pitchUV))[x >> 1] = outv;
    } else {
        const __global Type *fy = (const __global Type *)flagY;
        const int pitchYt = pitchY / (int)sizeof(Type);
        const int pitchUVt = pitchUV / (int)sizeof(Type);
        const int v = fy[(x * 2 + 0) + (y * 2 + 0) * pitchYt]
                    + fy[(x * 2 + 1) + (y * 2 + 0) * pitchYt]
                    + fy[(x * 2 + 0) + (y * 2 + 1) * pitchYt]
                    + fy[(x * 2 + 1) + (y * 2 + 1) * pitchYt];
        const Type outv = (Type)((v + 2) >> 2);
        ((__global Type *)flagU)[x + y * pitchUVt] = outv;
        ((__global Type *)flagV)[x + y * pitchUVt] = outv;
    }
}

__kernel void kernel_kfm_merge_static(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src60,
    const __global uchar *src30,
    const int srcPitch,
    const __global uchar *flag,
    const int flagPitch,
    const int width4,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width4 || y >= height) return;

    const int dstPitch4 = dstPitch / (int)sizeof(Type4);
    const int srcPitch4 = srcPitch / (int)sizeof(Type4);
    const int flagPitch4 = flagPitch / (int)sizeof(Type4);
    const int4 coef = kfm_to_int4(((const __global Type4 *)flag)[x + y * flagPitch4]);
    const int4 v30 = kfm_to_int4(((const __global Type4 *)src30)[x + y * srcPitch4]);
    const int4 v60 = kfm_to_int4(((const __global Type4 *)src60)[x + y * srcPitch4]);
    ((__global Type4 *)dst)[x + y * dstPitch4] = kfm_to_type4((coef * v30 + ((int4)128 - coef) * v60 + (int4)64) >> 7);
}

#if bit_depth <= 8
static inline int kfm_static_mirror_index(const int pos, const int size) {
    if (pos < 0) return -pos - 1;
    if (pos >= size) return size - (pos - size) - 1;
    return pos;
}

static inline uchar4 kfm_static_combe_u4(
    const uchar4 a, const uchar4 b, const uchar4 c, const uchar4 d, const uchar4 e) {
    const short4 diff = convert_short4(a) + convert_short4(c) * (short4)4 + convert_short4(e)
        - (convert_short4(b) + convert_short4(d)) * (short4)3;
    return convert_uchar4_sat(abs(diff) >> (ushort4)2);
}

static inline uchar4 kfm_static_tdiff_u4(
    const uchar4 v0, const uchar4 v1, const uchar4 v2, const uchar4 v3,
    const uchar4 v4, const uchar4 v5, const uchar4 v6) {
    const uchar4 min234 = min(v2, min(v3, v4));
    const uchar4 max234 = max(v2, max(v3, v4));
    const uchar4 diff0 = max(max(v0, v1), max234) - min(min(v0, v1), min234);
    const uchar4 diff1 = max(max(v1, v5), max234) - min(min(v1, v5), min234);
    const uchar4 diff2 = max(max(v5, v6), max234) - min(min(v5, v6), min234);
    return min(diff0, min(diff1, diff2));
}

static inline uchar4 kfm_static_and_u4(
    const uchar4 c, const uchar4 d, const float invcombe, const float invdiff) {
    const float4 cf = clamp(convert_float4(convert_int4(c)) * invcombe - 1.0f, -0.5f, 0.5f);
    const float4 df = clamp(convert_float4(convert_int4(d)) * (-invdiff) + 1.0f, -0.5f, 0.5f);
    return convert_uchar4_sat(max(cf + df, 0.0f) * 128.0f + 0.5f);
}

static inline uint kfm_static_merge_u4_8bit(const uint u60, const uint u30, const uint uflag) {
    const ushort4 coef = convert_ushort4(as_uchar4(uflag));
    const ushort4 v30 = convert_ushort4(as_uchar4(u30));
    const ushort4 v60 = convert_ushort4(as_uchar4(u60));
    const ushort4 res = (coef * v30 + ((ushort4)128 - coef) * v60 + (ushort4)64) >> (ushort4)7;
    return as_uint(convert_uchar4(res));
}

// YV12 8bit向け融合カーネル1:
// calc_combe(Y/U/V) + temporal_min_diff5_3(Y/U/V) + merge_uv_coefs_420(x2) を1カーネルに統合する。
// 1スレッドがUV 4x1画素 (= Y 8x2画素) を担当し、現フレーム(src3)のロードをcombeとdiffで共有、
// さらにU/V中間バッファの書き出し・読み戻しを完全に排除する。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_kfm_static_combe_diff_merged_420(
    __global uchar *dstCombeY, const int dstCombePitchY,
    __global uchar *dstDiffY, const int dstDiffPitchY,
    const __global uchar *s0Y, const __global uchar *s1Y, const __global uchar *s2Y,
    const __global uchar *s3Y, const __global uchar *s4Y, const __global uchar *s5Y, const __global uchar *s6Y,
    const int srcPitchY,
    const __global uchar *s0U, const __global uchar *s1U, const __global uchar *s2U,
    const __global uchar *s3U, const __global uchar *s4U, const __global uchar *s5U, const __global uchar *s6U,
    const __global uchar *s0V, const __global uchar *s1V, const __global uchar *s2V,
    const __global uchar *s3V, const __global uchar *s4V, const __global uchar *s5V, const __global uchar *s6V,
    const int srcPitchUV,
    const int widthUV4,
    const int heightUV) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= widthUV4 || gy >= heightUV) return;

    const int uvOff = gy * (srcPitchUV >> 2) + gx;
    const int uym2 = kfm_static_mirror_index(gy - 2, heightUV) * (srcPitchUV >> 2) + gx;
    const int uym1 = kfm_static_mirror_index(gy - 1, heightUV) * (srcPitchUV >> 2) + gx;
    const int uyp1 = kfm_static_mirror_index(gy + 1, heightUV) * (srcPitchUV >> 2) + gx;
    const int uyp2 = kfm_static_mirror_index(gy + 2, heightUV) * (srcPitchUV >> 2) + gx;

    // U 4x1
    const uchar4 u3 = as_uchar4(((const __global uint *)s3U)[uvOff]);
    const uchar4 diffU = kfm_static_tdiff_u4(
        as_uchar4(((const __global uint *)s0U)[uvOff]),
        as_uchar4(((const __global uint *)s1U)[uvOff]),
        as_uchar4(((const __global uint *)s2U)[uvOff]),
        u3,
        as_uchar4(((const __global uint *)s4U)[uvOff]),
        as_uchar4(((const __global uint *)s5U)[uvOff]),
        as_uchar4(((const __global uint *)s6U)[uvOff]));
    const uchar4 combeU = kfm_static_combe_u4(
        as_uchar4(((const __global uint *)s3U)[uym2]),
        as_uchar4(((const __global uint *)s3U)[uym1]),
        u3,
        as_uchar4(((const __global uint *)s3U)[uyp1]),
        as_uchar4(((const __global uint *)s3U)[uyp2]));

    // V 4x1
    const uchar4 v3 = as_uchar4(((const __global uint *)s3V)[uvOff]);
    const uchar4 diffV = kfm_static_tdiff_u4(
        as_uchar4(((const __global uint *)s0V)[uvOff]),
        as_uchar4(((const __global uint *)s1V)[uvOff]),
        as_uchar4(((const __global uint *)s2V)[uvOff]),
        v3,
        as_uchar4(((const __global uint *)s4V)[uvOff]),
        as_uchar4(((const __global uint *)s5V)[uvOff]),
        as_uchar4(((const __global uint *)s6V)[uvOff]));
    const uchar4 combeV = kfm_static_combe_u4(
        as_uchar4(((const __global uint *)s3V)[uym2]),
        as_uchar4(((const __global uint *)s3V)[uym1]),
        v3,
        as_uchar4(((const __global uint *)s3V)[uyp1]),
        as_uchar4(((const __global uint *)s3V)[uyp2]));

    const uchar4 uvCombe = max(combeU, combeV);
    const uchar4 uvDiff = max(diffU, diffV);
    const uchar4 uvCombeLo = (uchar4)(uvCombe.x, uvCombe.x, uvCombe.y, uvCombe.y);
    const uchar4 uvCombeHi = (uchar4)(uvCombe.z, uvCombe.z, uvCombe.w, uvCombe.w);
    const uchar4 uvDiffLo = (uchar4)(uvDiff.x, uvDiff.x, uvDiff.y, uvDiff.y);
    const uchar4 uvDiffHi = (uchar4)(uvDiff.z, uvDiff.z, uvDiff.w, uvDiff.w);

    // Y 8x2: s3Yの6行を一度だけロードし、2行分のcombeとdiffで再利用する
    const int heightY = heightUV << 1;
    const int y0 = gy << 1;
    const int y1 = y0 + 1;
    const int pitchY8 = srcPitchY >> 3;
    const __global uint2 *p3Y = (const __global uint2 *)s3Y;
    const uint2 r3m2 = p3Y[kfm_static_mirror_index(y0 - 2, heightY) * pitchY8 + gx];
    const uint2 r3m1 = p3Y[kfm_static_mirror_index(y0 - 1, heightY) * pitchY8 + gx];
    const uint2 r3_0 = p3Y[y0 * pitchY8 + gx];
    const uint2 r3_1 = p3Y[y1 * pitchY8 + gx];
    const uint2 r3p2 = p3Y[kfm_static_mirror_index(y0 + 2, heightY) * pitchY8 + gx];
    const uint2 r3p3 = p3Y[kfm_static_mirror_index(y0 + 3, heightY) * pitchY8 + gx];

    const uchar4 c0Lo = max(kfm_static_combe_u4(as_uchar4(r3m2.x), as_uchar4(r3m1.x), as_uchar4(r3_0.x), as_uchar4(r3_1.x), as_uchar4(r3p2.x)), uvCombeLo);
    const uchar4 c0Hi = max(kfm_static_combe_u4(as_uchar4(r3m2.y), as_uchar4(r3m1.y), as_uchar4(r3_0.y), as_uchar4(r3_1.y), as_uchar4(r3p2.y)), uvCombeHi);
    const uchar4 c1Lo = max(kfm_static_combe_u4(as_uchar4(r3m1.x), as_uchar4(r3_0.x), as_uchar4(r3_1.x), as_uchar4(r3p2.x), as_uchar4(r3p3.x)), uvCombeLo);
    const uchar4 c1Hi = max(kfm_static_combe_u4(as_uchar4(r3m1.y), as_uchar4(r3_0.y), as_uchar4(r3_1.y), as_uchar4(r3p2.y), as_uchar4(r3p3.y)), uvCombeHi);

    const int dstCPitch8 = dstCombePitchY >> 3;
    ((__global uint2 *)dstCombeY)[y0 * dstCPitch8 + gx] = (uint2)(as_uint(c0Lo), as_uint(c0Hi));
    ((__global uint2 *)dstCombeY)[y1 * dstCPitch8 + gx] = (uint2)(as_uint(c1Lo), as_uint(c1Hi));

    const int dstDPitch8 = dstDiffPitchY >> 3;
    {
        const int off0 = y0 * pitchY8 + gx;
        const uint2 y0_0 = ((const __global uint2 *)s0Y)[off0];
        const uint2 y0_1 = ((const __global uint2 *)s1Y)[off0];
        const uint2 y0_2 = ((const __global uint2 *)s2Y)[off0];
        const uint2 y0_4 = ((const __global uint2 *)s4Y)[off0];
        const uint2 y0_5 = ((const __global uint2 *)s5Y)[off0];
        const uint2 y0_6 = ((const __global uint2 *)s6Y)[off0];
        const uchar4 d0Lo = max(kfm_static_tdiff_u4(
            as_uchar4(y0_0.x), as_uchar4(y0_1.x), as_uchar4(y0_2.x), as_uchar4(r3_0.x),
            as_uchar4(y0_4.x), as_uchar4(y0_5.x), as_uchar4(y0_6.x)), uvDiffLo);
        const uchar4 d0Hi = max(kfm_static_tdiff_u4(
            as_uchar4(y0_0.y), as_uchar4(y0_1.y), as_uchar4(y0_2.y), as_uchar4(r3_0.y),
            as_uchar4(y0_4.y), as_uchar4(y0_5.y), as_uchar4(y0_6.y)), uvDiffHi);
        ((__global uint2 *)dstDiffY)[y0 * dstDPitch8 + gx] = (uint2)(as_uint(d0Lo), as_uint(d0Hi));
    }
    {
        const int off1 = y1 * pitchY8 + gx;
        const uint2 y1_0 = ((const __global uint2 *)s0Y)[off1];
        const uint2 y1_1 = ((const __global uint2 *)s1Y)[off1];
        const uint2 y1_2 = ((const __global uint2 *)s2Y)[off1];
        const uint2 y1_4 = ((const __global uint2 *)s4Y)[off1];
        const uint2 y1_5 = ((const __global uint2 *)s5Y)[off1];
        const uint2 y1_6 = ((const __global uint2 *)s6Y)[off1];
        const uchar4 d1Lo = max(kfm_static_tdiff_u4(
            as_uchar4(y1_0.x), as_uchar4(y1_1.x), as_uchar4(y1_2.x), as_uchar4(r3_1.x),
            as_uchar4(y1_4.x), as_uchar4(y1_5.x), as_uchar4(y1_6.x)), uvDiffLo);
        const uchar4 d1Hi = max(kfm_static_tdiff_u4(
            as_uchar4(y1_0.y), as_uchar4(y1_1.y), as_uchar4(y1_2.y), as_uchar4(r3_1.y),
            as_uchar4(y1_4.y), as_uchar4(y1_5.y), as_uchar4(y1_6.y)), uvDiffHi);
        ((__global uint2 *)dstDiffY)[y1 * dstDPitch8 + gx] = (uint2)(as_uint(d1Lo), as_uint(d1Hi));
    }
}

// YV12 8bit向け融合カーネル2:
// extend_coefs(combe/diff) + and_coefs + apply_uv_coefs_420 を1カーネルに統合する。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_kfm_static_extend_and_apply_420(
    __global uchar *flagY, const int flagPitchY,
    __global uchar *flagU, __global uchar *flagV, const int flagPitchUV,
    const __global uchar *combeY, const int combePitchY,
    const __global uchar *diffY, const int diffPitchY,
    const int widthUV4,
    const int heightUV,
    const float invcombe,
    const float invdiff) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= widthUV4 || gy >= heightUV) return;

    const int heightY = heightUV << 1;
    const int y0 = gy << 1;
    const int y1 = y0 + 1;
    const int ym1 = max(y0 - 1, 0);
    const int yp2 = min(y1 + 1, heightY - 1);

    const int cPitch8 = combePitchY >> 3;
    const __global uint2 *pC = (const __global uint2 *)combeY;
    const uint2 cm1 = pC[ym1 * cPitch8 + gx];
    const uint2 c0  = pC[y0  * cPitch8 + gx];
    const uint2 c1  = pC[y1  * cPitch8 + gx];
    const uint2 cp2 = pC[yp2 * cPitch8 + gx];

    const uchar4 c01Lo = max(as_uchar4(c0.x), as_uchar4(c1.x));
    const uchar4 c01Hi = max(as_uchar4(c0.y), as_uchar4(c1.y));
    const uchar4 extC0Lo = max(as_uchar4(cm1.x), c01Lo);
    const uchar4 extC0Hi = max(as_uchar4(cm1.y), c01Hi);
    const uchar4 extC1Lo = max(c01Lo, as_uchar4(cp2.x));
    const uchar4 extC1Hi = max(c01Hi, as_uchar4(cp2.y));

    const int dPitch8 = diffPitchY >> 3;
    const __global uint2 *pD = (const __global uint2 *)diffY;
    const uint2 dm1 = pD[ym1 * dPitch8 + gx];
    const uint2 d0  = pD[y0  * dPitch8 + gx];
    const uint2 d1  = pD[y1  * dPitch8 + gx];
    const uint2 dp2 = pD[yp2 * dPitch8 + gx];

    const uchar4 d01Lo = max(as_uchar4(d0.x), as_uchar4(d1.x));
    const uchar4 d01Hi = max(as_uchar4(d0.y), as_uchar4(d1.y));
    const uchar4 extD0Lo = max(as_uchar4(dm1.x), d01Lo);
    const uchar4 extD0Hi = max(as_uchar4(dm1.y), d01Hi);
    const uchar4 extD1Lo = max(d01Lo, as_uchar4(dp2.x));
    const uchar4 extD1Hi = max(d01Hi, as_uchar4(dp2.y));

    const uchar4 f0Lo = kfm_static_and_u4(extC0Lo, extD0Lo, invcombe, invdiff);
    const uchar4 f0Hi = kfm_static_and_u4(extC0Hi, extD0Hi, invcombe, invdiff);
    const uchar4 f1Lo = kfm_static_and_u4(extC1Lo, extD1Lo, invcombe, invdiff);
    const uchar4 f1Hi = kfm_static_and_u4(extC1Hi, extD1Hi, invcombe, invdiff);

    const int fPitchY8 = flagPitchY >> 3;
    ((__global uint2 *)flagY)[y0 * fPitchY8 + gx] = (uint2)(as_uint(f0Lo), as_uint(f0Hi));
    ((__global uint2 *)flagY)[y1 * fPitchY8 + gx] = (uint2)(as_uint(f1Lo), as_uint(f1Hi));

    const ushort4 tLo = convert_ushort4(f0Lo);
    const ushort4 bLo = convert_ushort4(f1Lo);
    const ushort4 tHi = convert_ushort4(f0Hi);
    const ushort4 bHi = convert_ushort4(f1Hi);
    const uchar4 uvOut = (uchar4)(
        (uchar)((tLo.x + tLo.y + bLo.x + bLo.y + 2u) >> 2),
        (uchar)((tLo.z + tLo.w + bLo.z + bLo.w + 2u) >> 2),
        (uchar)((tHi.x + tHi.y + bHi.x + bHi.y + 2u) >> 2),
        (uchar)((tHi.z + tHi.w + bHi.z + bHi.w + 2u) >> 2));
    const int uvOff = gy * (flagPitchUV >> 2) + gx;
    const uint uvWord = as_uint(uvOut);
    ((__global uint *)flagU)[uvOff] = uvWord;
    ((__global uint *)flagV)[uvOff] = uvWord;
}

// YV12 8bit向け完全融合静的判定カーネル:
// calc_combe(Y/U/V) + temporal_min_diff5_3(Y/U/V) + merge_uv_coefs_420(x2)
// + extend_coefs(combe/diff) + and_coefs + apply_uv_coefs_420 を1カーネルへ完全統合する。
// local=(16,16) のうち中央14行(ly=1..14)を出力し、上下端(ly=0,15)は隣接行に必要な半行(y1/y0)のみ計算する。
// 自スレッドの(y0,y1)はレジスタ保持しSLMには上下隣へ渡す境界行(14x16x8B x4 = 7,168B <= 8KB)のみ置いて
// SLMサイズとSLM読込を削減する。flagVがNULLのときはmerge_static_420で未使用のflagV書込を省略する。
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void kernel_kfm_static_all_420(
    __global uchar *flagY, const int flagPitchY,
    __global uchar *flagU, __global uchar *flagV, const int flagPitchUV,
    const __global uchar *s0Y, const __global uchar *s1Y, const __global uchar *s2Y,
    const __global uchar *s3Y, const __global uchar *s4Y, const __global uchar *s5Y, const __global uchar *s6Y,
    const int srcPitchY,
    const __global uchar *s0U, const __global uchar *s1U, const __global uchar *s2U,
    const __global uchar *s3U, const __global uchar *s4U, const __global uchar *s5U, const __global uchar *s6U,
    const __global uchar *s0V, const __global uchar *s1V, const __global uchar *s2V,
    const __global uchar *s3V, const __global uchar *s4V, const __global uchar *s5V, const __global uchar *s6V,
    const int srcPitchUV,
    const int widthUV4,
    const int heightUV,
    const float invcombe,
    const float invdiff) {
    __local uint2 lCombeTop[14][16];
    __local uint2 lCombeBot[14][16];
    __local uint2 lDiffTop[14][16];
    __local uint2 lDiffBot[14][16];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int gx = (int)get_global_id(0);
    const int gyRaw = (int)get_group_id(1) * 14 + ly - 1;
    const int gy = clamp(gyRaw, 0, heightUV - 1);

    uint2 myC0 = (uint2)(0u, 0u);
    uint2 myC1 = (uint2)(0u, 0u);
    uint2 myD0 = (uint2)(0u, 0u);
    uint2 myD1 = (uint2)(0u, 0u);

    if (gx < widthUV4) {
        const int pitchUV4 = srcPitchUV >> 2;
        const int uvOff = gy * pitchUV4 + gx;
        const int uym2 = kfm_static_mirror_index(gy - 2, heightUV) * pitchUV4 + gx;
        const int uym1 = kfm_static_mirror_index(gy - 1, heightUV) * pitchUV4 + gx;
        const int uyp1 = kfm_static_mirror_index(gy + 1, heightUV) * pitchUV4 + gx;
        const int uyp2 = kfm_static_mirror_index(gy + 2, heightUV) * pitchUV4 + gx;

        // U 4x1
        const uchar4 u3 = as_uchar4(((const __global uint *)s3U)[uvOff]);
        const uchar4 diffU = kfm_static_tdiff_u4(
            as_uchar4(((const __global uint *)s0U)[uvOff]),
            as_uchar4(((const __global uint *)s1U)[uvOff]),
            as_uchar4(((const __global uint *)s2U)[uvOff]),
            u3,
            as_uchar4(((const __global uint *)s4U)[uvOff]),
            as_uchar4(((const __global uint *)s5U)[uvOff]),
            as_uchar4(((const __global uint *)s6U)[uvOff]));
        const uchar4 combeU = kfm_static_combe_u4(
            as_uchar4(((const __global uint *)s3U)[uym2]),
            as_uchar4(((const __global uint *)s3U)[uym1]),
            u3,
            as_uchar4(((const __global uint *)s3U)[uyp1]),
            as_uchar4(((const __global uint *)s3U)[uyp2]));

        // V 4x1
        const uchar4 v3 = as_uchar4(((const __global uint *)s3V)[uvOff]);
        const uchar4 diffV = kfm_static_tdiff_u4(
            as_uchar4(((const __global uint *)s0V)[uvOff]),
            as_uchar4(((const __global uint *)s1V)[uvOff]),
            as_uchar4(((const __global uint *)s2V)[uvOff]),
            v3,
            as_uchar4(((const __global uint *)s4V)[uvOff]),
            as_uchar4(((const __global uint *)s5V)[uvOff]),
            as_uchar4(((const __global uint *)s6V)[uvOff]));
        const uchar4 combeV = kfm_static_combe_u4(
            as_uchar4(((const __global uint *)s3V)[uym2]),
            as_uchar4(((const __global uint *)s3V)[uym1]),
            v3,
            as_uchar4(((const __global uint *)s3V)[uyp1]),
            as_uchar4(((const __global uint *)s3V)[uyp2]));

        const uchar4 uvCombe = max(combeU, combeV);
        const uchar4 uvDiff = max(diffU, diffV);
        const uchar4 uvCombeLo = (uchar4)(uvCombe.x, uvCombe.x, uvCombe.y, uvCombe.y);
        const uchar4 uvCombeHi = (uchar4)(uvCombe.z, uvCombe.z, uvCombe.w, uvCombe.w);
        const uchar4 uvDiffLo = (uchar4)(uvDiff.x, uvDiff.x, uvDiff.y, uvDiff.y);
        const uchar4 uvDiffHi = (uchar4)(uvDiff.z, uvDiff.z, uvDiff.w, uvDiff.w);

        // Y 8x2 (ly==0はy1のみ、ly==15はy0のみ必要)
        const int heightY = heightUV << 1;
        const int y0 = gy << 1;
        const int y1 = y0 + 1;
        const int pitchY8 = srcPitchY >> 3;
        const __global uint2 *p3Y = (const __global uint2 *)s3Y;
        const uint2 r3m1 = p3Y[kfm_static_mirror_index(y0 - 1, heightY) * pitchY8 + gx];
        const uint2 r3_0 = p3Y[y0 * pitchY8 + gx];
        const uint2 r3_1 = p3Y[y1 * pitchY8 + gx];
        const uint2 r3p2 = p3Y[kfm_static_mirror_index(y0 + 2, heightY) * pitchY8 + gx];

        if (ly >= 1) {
            const uint2 r3m2 = p3Y[kfm_static_mirror_index(y0 - 2, heightY) * pitchY8 + gx];
            const uchar4 c0Lo = max(kfm_static_combe_u4(as_uchar4(r3m2.x), as_uchar4(r3m1.x), as_uchar4(r3_0.x), as_uchar4(r3_1.x), as_uchar4(r3p2.x)), uvCombeLo);
            const uchar4 c0Hi = max(kfm_static_combe_u4(as_uchar4(r3m2.y), as_uchar4(r3m1.y), as_uchar4(r3_0.y), as_uchar4(r3_1.y), as_uchar4(r3p2.y)), uvCombeHi);
            myC0 = (uint2)(as_uint(c0Lo), as_uint(c0Hi));

            const int off0 = y0 * pitchY8 + gx;
            const uint2 y0_0 = ((const __global uint2 *)s0Y)[off0];
            const uint2 y0_1 = ((const __global uint2 *)s1Y)[off0];
            const uint2 y0_2 = ((const __global uint2 *)s2Y)[off0];
            const uint2 y0_4 = ((const __global uint2 *)s4Y)[off0];
            const uint2 y0_5 = ((const __global uint2 *)s5Y)[off0];
            const uint2 y0_6 = ((const __global uint2 *)s6Y)[off0];
            const uchar4 d0Lo = max(kfm_static_tdiff_u4(
                as_uchar4(y0_0.x), as_uchar4(y0_1.x), as_uchar4(y0_2.x), as_uchar4(r3_0.x),
                as_uchar4(y0_4.x), as_uchar4(y0_5.x), as_uchar4(y0_6.x)), uvDiffLo);
            const uchar4 d0Hi = max(kfm_static_tdiff_u4(
                as_uchar4(y0_0.y), as_uchar4(y0_1.y), as_uchar4(y0_2.y), as_uchar4(r3_0.y),
                as_uchar4(y0_4.y), as_uchar4(y0_5.y), as_uchar4(y0_6.y)), uvDiffHi);
            myD0 = (uint2)(as_uint(d0Lo), as_uint(d0Hi));
            if (ly >= 2) {
                lCombeBot[ly - 2][lx] = myC0;
                lDiffBot[ly - 2][lx] = myD0;
            }
        }
        if (ly <= 14) {
            const uint2 r3p3 = p3Y[kfm_static_mirror_index(y0 + 3, heightY) * pitchY8 + gx];
            const uchar4 c1Lo = max(kfm_static_combe_u4(as_uchar4(r3m1.x), as_uchar4(r3_0.x), as_uchar4(r3_1.x), as_uchar4(r3p2.x), as_uchar4(r3p3.x)), uvCombeLo);
            const uchar4 c1Hi = max(kfm_static_combe_u4(as_uchar4(r3m1.y), as_uchar4(r3_0.y), as_uchar4(r3_1.y), as_uchar4(r3p2.y), as_uchar4(r3p3.y)), uvCombeHi);
            myC1 = (uint2)(as_uint(c1Lo), as_uint(c1Hi));

            const int off1 = y1 * pitchY8 + gx;
            const uint2 y1_0 = ((const __global uint2 *)s0Y)[off1];
            const uint2 y1_1 = ((const __global uint2 *)s1Y)[off1];
            const uint2 y1_2 = ((const __global uint2 *)s2Y)[off1];
            const uint2 y1_4 = ((const __global uint2 *)s4Y)[off1];
            const uint2 y1_5 = ((const __global uint2 *)s5Y)[off1];
            const uint2 y1_6 = ((const __global uint2 *)s6Y)[off1];
            const uchar4 d1Lo = max(kfm_static_tdiff_u4(
                as_uchar4(y1_0.x), as_uchar4(y1_1.x), as_uchar4(y1_2.x), as_uchar4(r3_1.x),
                as_uchar4(y1_4.x), as_uchar4(y1_5.x), as_uchar4(y1_6.x)), uvDiffLo);
            const uchar4 d1Hi = max(kfm_static_tdiff_u4(
                as_uchar4(y1_0.y), as_uchar4(y1_1.y), as_uchar4(y1_2.y), as_uchar4(r3_1.y),
                as_uchar4(y1_4.y), as_uchar4(y1_5.y), as_uchar4(y1_6.y)), uvDiffHi);
            myD1 = (uint2)(as_uint(d1Lo), as_uint(d1Hi));
            if (ly <= 13) {
                lCombeTop[ly][lx] = myC1;
                lDiffTop[ly][lx] = myD1;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (gx >= widthUV4 || ly == 0 || ly == 15 || gyRaw >= heightUV) {
        return;
    }

    const uint2 cm1 = (gyRaw == 0) ? myC0 : lCombeTop[ly - 1][lx];
    const uint2 cp2 = (gyRaw == heightUV - 1) ? myC1 : lCombeBot[ly - 1][lx];

    const uchar4 c01Lo = max(as_uchar4(myC0.x), as_uchar4(myC1.x));
    const uchar4 c01Hi = max(as_uchar4(myC0.y), as_uchar4(myC1.y));
    const uchar4 extC0Lo = max(as_uchar4(cm1.x), c01Lo);
    const uchar4 extC0Hi = max(as_uchar4(cm1.y), c01Hi);
    const uchar4 extC1Lo = max(c01Lo, as_uchar4(cp2.x));
    const uchar4 extC1Hi = max(c01Hi, as_uchar4(cp2.y));

    const uint2 dm1 = (gyRaw == 0) ? myD0 : lDiffTop[ly - 1][lx];
    const uint2 dp2 = (gyRaw == heightUV - 1) ? myD1 : lDiffBot[ly - 1][lx];

    const uchar4 d01Lo = max(as_uchar4(myD0.x), as_uchar4(myD1.x));
    const uchar4 d01Hi = max(as_uchar4(myD0.y), as_uchar4(myD1.y));
    const uchar4 extD0Lo = max(as_uchar4(dm1.x), d01Lo);
    const uchar4 extD0Hi = max(as_uchar4(dm1.y), d01Hi);
    const uchar4 extD1Lo = max(d01Lo, as_uchar4(dp2.x));
    const uchar4 extD1Hi = max(d01Hi, as_uchar4(dp2.y));

    const uchar4 f0Lo = kfm_static_and_u4(extC0Lo, extD0Lo, invcombe, invdiff);
    const uchar4 f0Hi = kfm_static_and_u4(extC0Hi, extD0Hi, invcombe, invdiff);
    const uchar4 f1Lo = kfm_static_and_u4(extC1Lo, extD1Lo, invcombe, invdiff);
    const uchar4 f1Hi = kfm_static_and_u4(extC1Hi, extD1Hi, invcombe, invdiff);

    const int y0 = gyRaw << 1;
    const int y1 = y0 + 1;
    const int fPitchY8 = flagPitchY >> 3;
    ((__global uint2 *)flagY)[y0 * fPitchY8 + gx] = (uint2)(as_uint(f0Lo), as_uint(f0Hi));
    ((__global uint2 *)flagY)[y1 * fPitchY8 + gx] = (uint2)(as_uint(f1Lo), as_uint(f1Hi));

    const ushort4 tLo = convert_ushort4(f0Lo);
    const ushort4 bLo = convert_ushort4(f1Lo);
    const ushort4 tHi = convert_ushort4(f0Hi);
    const ushort4 bHi = convert_ushort4(f1Hi);
    const uchar4 uvOut = (uchar4)(
        (uchar)((tLo.x + tLo.y + bLo.x + bLo.y + 2u) >> 2),
        (uchar)((tLo.z + tLo.w + bLo.z + bLo.w + 2u) >> 2),
        (uchar)((tHi.x + tHi.y + bHi.x + bHi.y + 2u) >> 2),
        (uchar)((tHi.z + tHi.w + bHi.z + bHi.w + 2u) >> 2));
    const int uvOff = gyRaw * (flagPitchUV >> 2) + gx;
    const uint uvWord = as_uint(uvOut);
    ((__global uint *)flagU)[uvOff] = uvWord;
    if (flagV != 0) {
        ((__global uint *)flagV)[uvOff] = uvWord;
    }
}

// YV12 8bit向け3プレーン融合 merge_static (16B uint4 ロード/ストア)。
// Yの下にU/Vを横並び配置した仮想画像で1起動に統合し、U/Vは共通のflagUを参照する。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_kfm_merge_static_420(
    __global uchar *dstY, __global uchar *dstU, __global uchar *dstV,
    const int dstPitchY, const int dstPitchUV,
    const __global uchar *src60Y, const __global uchar *src60U, const __global uchar *src60V,
    const int src60PitchY, const int src60PitchUV,
    const __global uchar *src30Y, const __global uchar *src30U, const __global uchar *src30V,
    const int src30PitchY, const int src30PitchUV,
    const __global uchar *flagY, const __global uchar *flagUV,
    const int flagPitchY, const int flagPitchUV,
    const int widthY16,
    const int heightY) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    const int totalH = heightY + (heightY >> 1);
    if (x >= widthY16 || y >= totalH) return;

    const int chroma = (y >= heightY);
    const int halfW16 = widthY16 >> 1;
    const int isV = chroma && (x >= halfW16);
    const int col = isV ? (x - halfW16) : x;
    const int row = chroma ? (y - heightY) : y;

    const __global uchar *p60 = chroma ? (isV ? src60V : src60U) : src60Y;
    const __global uchar *p30 = chroma ? (isV ? src30V : src30U) : src30Y;
    const __global uchar *pFlag = chroma ? flagUV : flagY;
    __global uchar *pDst = chroma ? (isV ? dstV : dstU) : dstY;

    const int pitch60 = chroma ? src60PitchUV : src60PitchY;
    const int pitch30 = chroma ? src30PitchUV : src30PitchY;
    const int pitchFlag = chroma ? flagPitchUV : flagPitchY;
    const int pitchDst = chroma ? dstPitchUV : dstPitchY;

    const uint4 w60 = ((const __global uint4 *)(p60 + row * pitch60))[col];
    const uint4 w30 = ((const __global uint4 *)(p30 + row * pitch30))[col];
    const uint4 wf  = ((const __global uint4 *)(pFlag + row * pitchFlag))[col];
    const uint4 out = (uint4)(
        kfm_static_merge_u4_8bit(w60.x, w30.x, wf.x),
        kfm_static_merge_u4_8bit(w60.y, w30.y, wf.y),
        kfm_static_merge_u4_8bit(w60.z, w30.z, wf.z),
        kfm_static_merge_u4_8bit(w60.w, w30.w, wf.w));
    ((__global uint4 *)(pDst + row * pitchDst))[col] = out;
}
#endif
