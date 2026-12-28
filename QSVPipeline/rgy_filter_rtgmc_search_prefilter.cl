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

#ifndef TypePixel
#define TypePixel uchar
#endif

#ifndef RTGMC_SEARCH_PREFILTER_PIXEL_MAX
#define RTGMC_SEARCH_PREFILTER_PIXEL_MAX 255
#endif

#ifndef RTGMC_SEARCH_PREFILTER_LIMITED_Y_MIN
#define RTGMC_SEARCH_PREFILTER_LIMITED_Y_MIN 16
#endif

#ifndef RTGMC_SEARCH_PREFILTER_LIMITED_Y_RANGE
#define RTGMC_SEARCH_PREFILTER_LIMITED_Y_RANGE 219
#endif

#ifndef RTGMC_SEARCH_PREFILTER_LIMITED_C_OFFSET
#define RTGMC_SEARCH_PREFILTER_LIMITED_C_OFFSET 128
#endif

#ifndef RTGMC_SEARCH_PREFILTER_LIMITED_C_RANGE
#define RTGMC_SEARCH_PREFILTER_LIMITED_C_RANGE 112
#endif

#ifndef RTGMC_SEARCH_REFINE2_GAUSS_W0
#define RTGMC_SEARCH_REFINE2_GAUSS_W0 0.227027029f
#endif
#ifndef RTGMC_SEARCH_REFINE2_GAUSS_W1
#define RTGMC_SEARCH_REFINE2_GAUSS_W1 0.197707996f
#endif
#ifndef RTGMC_SEARCH_REFINE2_GAUSS_W2
#define RTGMC_SEARCH_REFINE2_GAUSS_W2 0.130435750f
#endif
#ifndef RTGMC_SEARCH_REFINE2_GAUSS_W3
#define RTGMC_SEARCH_REFINE2_GAUSS_W3 0.065223776f
#endif
#ifndef RTGMC_SEARCH_REFINE2_GAUSS_W4
#define RTGMC_SEARCH_REFINE2_GAUSS_W4 0.024685025f
#endif

#define RTGMC_SEARCH_PREFILTER_SCENECHANGE 28
#define RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS (rtgmc_search_prefilter_block_x * rtgmc_search_prefilter_block_y)
#define RTGMC_SEARCH_REPAIR_THIN_WIDE_CORE (1u << 0)
#define RTGMC_SEARCH_REPAIR_THIN_CORE_BLEND (1u << 1)
#define RTGMC_SEARCH_REPAIR_THIN_RANK_LIMIT (1u << 2)
#define RTGMC_SEARCH_REPAIR_RESTORE_WIDE_ENVELOPE (1u << 0)
#define RTGMC_SEARCH_REPAIR_RESTORE_LEVEL4_PATH (1u << 1)
#define RTGMC_SEARCH_REPAIR_RESTORE_ENABLED (1u << 2)

static inline int rtgmc_search_repair_profile_restore_padding_level(const uint repairProfile) {
    return (int)(((repairProfile) >> 8) & 0xffu);
}

static inline uint rtgmc_search_repair_profile_thin_reject_flags(const uint repairProfile) {
    return ((repairProfile) >> 16) & 0xffu;
}

static inline uint rtgmc_search_repair_profile_restore_flags(const uint repairProfile) {
    return ((repairProfile) >> 24) & 0xffu;
}

static inline TypePixel rtgmc_search_prefilter_clamp_pixel(const int value) {
    return (TypePixel)clamp(value, 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
}

static inline int rtgmc_search_prefilter_pixel_load(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int x,
    const int y) {
    const int px = clamp(x, 0, width - 1);
    const int py = clamp(y, 0, height - 1);
    return (int)(*(__global const TypePixel *)(src + py * pitch + px * (int)sizeof(TypePixel)));
}

static inline void rtgmc_search_prefilter_pixel_store(
    __global uchar *dst,
    const int pitch,
    const int x,
    const int y,
    const int value) {
    *(__global TypePixel *)(dst + y * pitch + x * (int)sizeof(TypePixel)) = rtgmc_search_prefilter_clamp_pixel(value);
}

static inline int rtgmc_search_prefilter_blur3x3_weighted(
    const int p00,
    const int p10,
    const int p20,
    const int p01,
    const int p11,
    const int p21,
    const int p02,
    const int p12,
    const int p22) {
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

static inline int rtgmc_search_prefilter_range_half(void) {
    return (RTGMC_SEARCH_PREFILTER_PIXEL_MAX + 1) >> 1;
}

static inline int rtgmc_search_prefilter_range_scale(void) {
    return max((RTGMC_SEARCH_PREFILTER_PIXEL_MAX + 1) >> 8, 1);
}

static inline int rtgmc_search_prefilter_extreme_seed(const int highSide) {
    return highSide ? 0 : RTGMC_SEARCH_PREFILTER_PIXEL_MAX;
}

static inline int rtgmc_search_prefilter_extreme_merge(const int value, const int sample, const int highSide) {
    return highSide ? max(value, sample) : min(value, sample);
}

static inline int rtgmc_search_prefilter_polarity_core_seed(const int positive) {
    return rtgmc_search_prefilter_extreme_seed(!positive);
}

static inline int rtgmc_search_prefilter_polarity_core_merge(const int value, const int sample, const int positive) {
    return rtgmc_search_prefilter_extreme_merge(value, sample, !positive);
}

static inline int rtgmc_search_prefilter_polarity_envelope_seed(const int positive) {
    return rtgmc_search_prefilter_extreme_seed(positive);
}

static inline int rtgmc_search_prefilter_polarity_envelope_merge(const int value, const int sample, const int positive) {
    return rtgmc_search_prefilter_extreme_merge(value, sample, positive);
}

static inline void rtgmc_search_prefilter_sort2(__private int *a, __private int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = lo;
    *b = hi;
}

static inline void rtgmc_search_prefilter_sort2_desc(__private int *a, __private int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = hi;
    *b = lo;
}

// Batcher's Bitonic Sort (1968), 8 elements / 24 comparisons / depth 6.
static inline void rtgmc_search_prefilter_sort8(__private int *v) {
    rtgmc_search_prefilter_sort2     (&v[0], &v[1]); rtgmc_search_prefilter_sort2_desc(&v[2], &v[3]); rtgmc_search_prefilter_sort2     (&v[4], &v[5]); rtgmc_search_prefilter_sort2_desc(&v[6], &v[7]);
    rtgmc_search_prefilter_sort2     (&v[0], &v[2]); rtgmc_search_prefilter_sort2     (&v[1], &v[3]); rtgmc_search_prefilter_sort2_desc(&v[4], &v[6]); rtgmc_search_prefilter_sort2_desc(&v[5], &v[7]);
    rtgmc_search_prefilter_sort2     (&v[0], &v[1]); rtgmc_search_prefilter_sort2     (&v[2], &v[3]); rtgmc_search_prefilter_sort2_desc(&v[4], &v[5]); rtgmc_search_prefilter_sort2_desc(&v[6], &v[7]);
    rtgmc_search_prefilter_sort2     (&v[0], &v[4]); rtgmc_search_prefilter_sort2     (&v[1], &v[5]); rtgmc_search_prefilter_sort2     (&v[2], &v[6]); rtgmc_search_prefilter_sort2     (&v[3], &v[7]);
    rtgmc_search_prefilter_sort2     (&v[0], &v[2]); rtgmc_search_prefilter_sort2     (&v[1], &v[3]); rtgmc_search_prefilter_sort2     (&v[4], &v[6]); rtgmc_search_prefilter_sort2     (&v[5], &v[7]);
    rtgmc_search_prefilter_sort2     (&v[0], &v[1]); rtgmc_search_prefilter_sort2     (&v[2], &v[3]); rtgmc_search_prefilter_sort2     (&v[4], &v[5]); rtgmc_search_prefilter_sort2     (&v[6], &v[7]);
}

static inline int rtgmc_search_prefilter_temporal_sample(
    __global const uchar *srcPrev2,
    __global const uchar *srcPrev,
    __global const uchar *srcCur,
    __global const uchar *srcNext,
    __global const uchar *srcNext2,
    const int pitch,
    const int srcWidth,
    const int srcHeight,
    const int px,
    const int py,
    const int slot) {
    switch (slot) {
    case 0:
        return rtgmc_search_prefilter_pixel_load(srcPrev2, pitch, srcWidth, srcHeight, px, py);
    case 1:
        return rtgmc_search_prefilter_pixel_load(srcPrev,  pitch, srcWidth, srcHeight, px, py);
    case 3:
        return rtgmc_search_prefilter_pixel_load(srcNext,  pitch, srcWidth, srcHeight, px, py);
    case 4:
        return rtgmc_search_prefilter_pixel_load(srcNext2, pitch, srcWidth, srcHeight, px, py);
    default:
        return rtgmc_search_prefilter_pixel_load(srcCur,   pitch, srcWidth, srcHeight, px, py);
    }
}

static inline int rtgmc_search_prefilter_temporal_weighted_value(
    __global const uchar *srcPrev2,
    __global const uchar *srcPrev,
    __global const uchar *srcCur,
    __global const uchar *srcNext,
    __global const uchar *srcNext2,
    const int pitch,
    const int srcWidth,
    const int srcHeight,
    const int px,
    const int py,
    const int tapCount) {
    int sum = 0;
    if (tapCount >= 5) {
        const int taps[5] = { 1, 4, 6, 4, 1 };
#pragma unroll
        for (int i = 0; i < 5; i++) {
            sum += taps[i] * rtgmc_search_prefilter_temporal_sample(
                srcPrev2, srcPrev, srcCur, srcNext, srcNext2, pitch,
                srcWidth, srcHeight, px, py, i);
        }
        return (sum + 4) >> 4;
    }
    const int taps[3] = { 1, 2, 1 };
#pragma unroll
    for (int i = 0; i < 3; i++) {
        sum += taps[i] * rtgmc_search_prefilter_temporal_sample(
            srcPrev2, srcPrev, srcCur, srcNext, srcNext2, pitch,
            srcWidth, srcHeight, px, py, i + 1);
    }
    return (sum + 2) >> 2;
}

static inline int rtgmc_search_prefilter_temporal_candidate_value(
    __global const uchar *srcPrev2,
    __global const uchar *srcPrev,
    __global const uchar *srcCur,
    __global const uchar *srcNext,
    __global const uchar *srcNext2,
    const int pitch,
    const int srcWidth,
    const int srcHeight,
    const int px,
    const int py,
    const int smoothRadius) {
    if (smoothRadius >= 2) {
        return rtgmc_search_prefilter_temporal_weighted_value(
            srcPrev2, srcPrev, srcCur, srcNext, srcNext2, pitch,
            srcWidth, srcHeight, px, py, 5);
    }
    if (smoothRadius >= 1) {
        return rtgmc_search_prefilter_temporal_weighted_value(
            srcPrev2, srcPrev, srcCur, srcNext, srcNext2, pitch,
            srcWidth, srcHeight, px, py, 3);
    }
    return rtgmc_search_prefilter_pixel_load(srcCur, pitch, srcWidth, srcHeight, px, py);
}

static inline int rtgmc_search_prefilter_makediff_value(const int ref, const int src) {
    return clamp(ref - src + rtgmc_search_prefilter_range_half(), 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
}

static inline int rtgmc_search_prefilter_select_signed_correction(
    const int proposedSigned,
    const int positiveMaskSigned,
    const int negativeMaskSigned,
    const int threshold) {
    if (proposedSigned >= threshold) {
        return (positiveMaskSigned > 0) ? positiveMaskSigned : 0;
    }
    if (proposedSigned <= -threshold) {
        return (negativeMaskSigned < 0) ? negativeMaskSigned : 0;
    }
    return 0;
}

static inline int rtgmc_search_prefilter_apply_signed_correction(
    const int src,
    const int proposedSigned,
    const int positiveMaskSigned,
    const int negativeMaskSigned,
    const int threshold) {
    const int appliedSigned = rtgmc_search_prefilter_select_signed_correction(
        proposedSigned,
        positiveMaskSigned,
        negativeMaskSigned,
        threshold);
    return clamp(src + appliedSigned, 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
}

static inline int rtgmc_search_prefilter_round_float_to_pixel(const float value) {
    return clamp((int)(value + 0.5f), 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
}

static inline int rtgmc_search_prefilter_motion_guide_blend_value(const int spatialGuide, const int motionGuide) {
    const float guideWeight = 0.10f;
    const float value = mix((float)spatialGuide, (float)motionGuide, guideWeight);
    return clamp(convert_int_rte(value), 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
}

static inline int rtgmc_search_prefilter_search_smoothed3x3_value(
    __global const uchar *src,
    const int src_pitch,
    const int width,
    const int height,
    const int x,
    const int y) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x, y);
    }
    const int p00 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x - 1, y - 1);
    const int p10 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x,     y - 1);
    const int p20 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x + 1, y - 1);
    const int p01 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x - 1, y);
    const int p11 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x,     y);
    const int p21 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x + 1, y);
    const int p02 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x - 1, y + 1);
    const int p12 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x,     y + 1);
    const int p22 = rtgmc_search_prefilter_pixel_load(src, src_pitch, width, height, x + 1, y + 1);
    return rtgmc_search_prefilter_blur3x3_weighted(p00, p10, p20, p01, p11, p21, p02, p12, p22);
}

static inline int rtgmc_search_prefilter_motion_guide_stabilize_value(
    const int motionGuide,
    const int fieldGuide,
    const int spatialGuide) {
    const float guideEnvelope = 4.0f;
    const float residualGain = 0.50f;
    const float residualLimit = 3.0f;
    const float scale = (float)rtgmc_search_prefilter_range_scale();
    const float invScale = 1.0f / scale;
    const float motionGuidef = motionGuide * invScale;
    const float fieldGuidef = fieldGuide * invScale;
    const float spatialGuidef = spatialGuide * invScale;
    const float candidate = clamp(fieldGuidef, motionGuidef - guideEnvelope, motionGuidef + guideEnvelope);

    // Smooth bounded residual correction around the spatial guide.
    const float residual = candidate - spatialGuidef;
    const float normalized = residual * (residualGain / residualLimit);
    const float correction = residualGain * residual * native_rsqrt(1.0f + normalized * normalized);
    const float ret = spatialGuidef + correction;
    return rtgmc_search_prefilter_round_float_to_pixel(ret * scale);
}

static inline int rtgmc_search_prefilter_motion_guide_blend_stabilized_value(
    const int spatialGuide,
    const int motionGuide,
    const int fieldGuide) {
    const int blendedGuide = rtgmc_search_prefilter_motion_guide_blend_value(spatialGuide, motionGuide);
    return rtgmc_search_prefilter_motion_guide_stabilize_value(motionGuide, fieldGuide, blendedGuide);
}

#ifndef RTGMC_SEARCH_PREFILTER_SCENE_RADIUS
#define RTGMC_SEARCH_PREFILTER_SCENE_RADIUS 2
#endif
#ifndef RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP
#define RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP 0
#endif
#if RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP == 2
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#elif RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP == 1
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif
#ifndef RTGMC_SEARCH_PREFILTER_INTEL_SG16
#define RTGMC_SEARCH_PREFILTER_INTEL_SG16 0
#endif
#if RTGMC_SEARCH_PREFILTER_INTEL_SG16 && (RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP != 2)
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

#if RTGMC_SEARCH_PREFILTER_PIXEL_MAX <= 255
static inline uint rtgmc_search_prefilter_sad_u4_word(const uint a, const uint b) {
    // Intel IGCではabs_diff(uchar4)が約44命令に展開されるため、short4差分absで10命令に抑える。
    const ushort4 d = abs(convert_short4(as_uchar4(a)) - convert_short4(as_uchar4(b)));
    return (uint)((ushort)(d.x + d.y) + (ushort)(d.z + d.w));
}

static inline uint rtgmc_search_prefilter_sad_u16(const uint4 a, const uint4 b) {
    return rtgmc_search_prefilter_sad_u4_word(a.x, b.x)
         + rtgmc_search_prefilter_sad_u4_word(a.y, b.y)
         + rtgmc_search_prefilter_sad_u4_word(a.z, b.z)
         + rtgmc_search_prefilter_sad_u4_word(a.w, b.w);
}
#endif

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_scenechange(
    __global const uchar *prev2,
    __global const uchar *prev,
    __global const uchar *cur,
    __global const uchar *next,
    __global const uchar *next2,
    const int src_pitch,
    __global uint *partial,
    const int groupCount,
    const int width,
    const int height) {
    const int y = (int)get_global_id(1);
    const int lid = (int)get_local_id(1) * rtgmc_search_prefilter_block_x + (int)get_local_id(0);
    const int groupIndex = (int)get_group_id(1) * (int)get_num_groups(0) + (int)get_group_id(0);

    __local uint sadPrev[RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS];
    __local uint sadNext[RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS];
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    __local uint sadPrev2[RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS];
    __local uint sadNext2[RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS];
#endif

    uint diffPrev = 0;
    uint diffNext = 0;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    uint diffPrev2 = 0;
    uint diffNext2 = 0;
#endif
#if RTGMC_SEARCH_PREFILTER_PIXEL_MAX <= 255
    // 8bit時は1スレッドで16画素(uint4)をまとめて処理し、workgroup数とbarrier数を1/16にする。
    const int x = (int)get_global_id(0) * 16;
    if (y < height && x < width) {
        if (x + 15 < width && (src_pitch & 15) == 0) {
            const int off = y * src_pitch + x;
            const uint4 vc = *(const __global uint4 *)(cur + off);
            const uint4 vp = *(const __global uint4 *)(prev + off);
            const uint4 vn = *(const __global uint4 *)(next + off);
            diffPrev = rtgmc_search_prefilter_sad_u16(vc, vp);
            diffNext = rtgmc_search_prefilter_sad_u16(vc, vn);
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
            const uint4 vp2 = *(const __global uint4 *)(prev2 + off);
            const uint4 vn2 = *(const __global uint4 *)(next2 + off);
            diffPrev2 = rtgmc_search_prefilter_sad_u16(vc, vp2);
            diffNext2 = rtgmc_search_prefilter_sad_u16(vc, vn2);
#endif
        } else {
            const int rowOff = y * src_pitch;
            for (int i = 0; i < 16 && x + i < width; i++) {
                const int off = rowOff + x + i;
                const int value = (int)cur[off];
                diffPrev += (uint)abs(value - (int)prev[off]);
                diffNext += (uint)abs(value - (int)next[off]);
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
                diffPrev2 += (uint)abs(value - (int)prev2[off]);
                diffNext2 += (uint)abs(value - (int)next2[off]);
#endif
            }
        }
    }
#else
    const int x = (int)get_global_id(0);
    if (x < width && y < height) {
        const int value = rtgmc_search_prefilter_pixel_load(cur, src_pitch, width, height, x, y);
        diffPrev = (uint)abs(value - rtgmc_search_prefilter_pixel_load(prev, src_pitch, width, height, x, y));
        diffNext = (uint)abs(value - rtgmc_search_prefilter_pixel_load(next, src_pitch, width, height, x, y));
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        diffPrev2 = (uint)abs(value - rtgmc_search_prefilter_pixel_load(prev2, src_pitch, width, height, x, y));
        diffNext2 = (uint)abs(value - rtgmc_search_prefilter_pixel_load(next2, src_pitch, width, height, x, y));
#endif
    }
#endif
#if RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP
    const int subgroup = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    uint sumPrev = sub_group_reduce_add(diffPrev);
    uint sumNext = sub_group_reduce_add(diffNext);
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    uint sumPrev2 = sub_group_reduce_add(diffPrev2);
    uint sumNext2 = sub_group_reduce_add(diffNext2);
#endif
    if (lane == 0) {
        sadPrev[subgroup] = sumPrev;
        sadNext[subgroup] = sumNext;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        sadPrev2[subgroup] = sumPrev2;
        sadNext2[subgroup] = sumNext2;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        sumPrev = 0;
        sumNext = 0;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        sumPrev2 = 0;
        sumNext2 = 0;
#endif
        for (int i = lane; i < (int)get_num_sub_groups(); i += (int)get_sub_group_size()) {
            sumPrev += sadPrev[i];
            sumNext += sadNext[i];
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
            sumPrev2 += sadPrev2[i];
            sumNext2 += sadNext2[i];
#endif
        }
        sumPrev = sub_group_reduce_add(sumPrev);
        sumNext = sub_group_reduce_add(sumNext);
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        sumPrev2 = sub_group_reduce_add(sumPrev2);
        sumNext2 = sub_group_reduce_add(sumNext2);
#endif
    }
    const int writer = subgroup == 0 && lane == 0;
#else
    sadPrev[lid] = diffPrev;
    sadNext[lid] = diffNext;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    sadPrev2[lid] = diffPrev2;
    sadNext2[lid] = diffNext2;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) {
            sadPrev[lid] += sadPrev[lid + stride];
            sadNext[lid] += sadNext[lid + stride];
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
            sadPrev2[lid] += sadPrev2[lid + stride];
            sadNext2[lid] += sadNext2[lid + stride];
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint sumPrev = sadPrev[0];
    const uint sumNext = sadNext[0];
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    const uint sumPrev2 = sadPrev2[0];
    const uint sumNext2 = sadNext2[0];
#endif
    const int writer = lid == 0;
#endif
    if (writer && groupIndex < groupCount) {
        partial[4 + groupIndex + groupCount * 0] = sumPrev;
        partial[4 + groupIndex + groupCount * 1] = sumNext;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        partial[4 + groupIndex + groupCount * 2] = sumPrev2;
        partial[4 + groupIndex + groupCount * 3] = sumNext2;
#endif
    }
}

// 先頭4要素へ判定を保存し、部分和の読み戻しを不要にする。
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void kernel_rtgmc_search_prefilter_scenechange_reduce(
    __global uint *state, const int groupCount, const ulong sceneThreshold, const int smoothRadius) {
    const int lid = (int)get_local_id(0);
    const int direction = (int)get_group_id(0);
    __local ulong sums[256];
    ulong sum = 0;
    if (smoothRadius >= 1 && (direction < 2 || smoothRadius >= 2)) {
        for (int i = lid; i < groupCount; i += 256) {
            sum += (ulong)state[4 + direction * groupCount + i];
        }
    }
    sums[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            sums[lid] += sums[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        state[direction] = (smoothRadius >= 1 && (direction < 2 || smoothRadius >= 2) && sums[0] >= sceneThreshold) ? 1u : 0u;
    }
}

// 前フレームの next/next2 判定を再利用するための前方専用 scenechange カーネル。
// prev/prev2 の読込とSAD計算を丸ごと省き、cur/next(/next2) のみから dir=1(,3) を集計する。
__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_scenechange_forward(
    __global const uchar *cur,
    __global const uchar *next,
    __global const uchar *next2,
    const int src_pitch,
    __global uint *partial,
    const int groupCount,
    const int width,
    const int height) {
    const int y = (int)get_global_id(1);
    const int lid = (int)get_local_id(1) * rtgmc_search_prefilter_block_x + (int)get_local_id(0);
    const int groupIndex = (int)get_group_id(1) * (int)get_num_groups(0) + (int)get_group_id(0);

    __local uint sadNext[RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS];
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    __local uint sadNext2[RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS];
#endif

    uint diffNext = 0;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    uint diffNext2 = 0;
#endif
#if RTGMC_SEARCH_PREFILTER_PIXEL_MAX <= 255
    const int x = (int)get_global_id(0) * 16;
    if (y < height && x < width) {
        if (x + 15 < width && (src_pitch & 15) == 0) {
            const int off = y * src_pitch + x;
            const uint4 vc = *(const __global uint4 *)(cur + off);
            const uint4 vn = *(const __global uint4 *)(next + off);
            diffNext = rtgmc_search_prefilter_sad_u16(vc, vn);
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
            const uint4 vn2 = *(const __global uint4 *)(next2 + off);
            diffNext2 = rtgmc_search_prefilter_sad_u16(vc, vn2);
#endif
        } else {
            const int rowOff = y * src_pitch;
            for (int i = 0; i < 16 && x + i < width; i++) {
                const int off = rowOff + x + i;
                const int value = (int)cur[off];
                diffNext += (uint)abs(value - (int)next[off]);
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
                diffNext2 += (uint)abs(value - (int)next2[off]);
#endif
            }
        }
    }
#else
    const int x = (int)get_global_id(0);
    if (x < width && y < height) {
        const int value = rtgmc_search_prefilter_pixel_load(cur, src_pitch, width, height, x, y);
        diffNext = (uint)abs(value - rtgmc_search_prefilter_pixel_load(next, src_pitch, width, height, x, y));
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        diffNext2 = (uint)abs(value - rtgmc_search_prefilter_pixel_load(next2, src_pitch, width, height, x, y));
#endif
    }
#endif
#if RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP
    const int subgroup = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    uint sumNext = sub_group_reduce_add(diffNext);
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    uint sumNext2 = sub_group_reduce_add(diffNext2);
#endif
    if (lane == 0) {
        sadNext[subgroup] = sumNext;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        sadNext2[subgroup] = sumNext2;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        sumNext = 0;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        sumNext2 = 0;
#endif
        for (int i = lane; i < (int)get_num_sub_groups(); i += (int)get_sub_group_size()) {
            sumNext += sadNext[i];
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
            sumNext2 += sadNext2[i];
#endif
        }
        sumNext = sub_group_reduce_add(sumNext);
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        sumNext2 = sub_group_reduce_add(sumNext2);
#endif
    }
    const int writer = subgroup == 0 && lane == 0;
#else
    sadNext[lid] = diffNext;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    sadNext2[lid] = diffNext2;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = RTGMC_SEARCH_PREFILTER_BLOCK_PIXELS >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) {
            sadNext[lid] += sadNext[lid + stride];
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
            sadNext2[lid] += sadNext2[lid + stride];
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint sumNext = sadNext[0];
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
    const uint sumNext2 = sadNext2[0];
#endif
    const int writer = lid == 0;
#endif
    if (writer && groupIndex < groupCount) {
        partial[4 + groupIndex + groupCount * 1] = sumNext;
#if RTGMC_SEARCH_PREFILTER_SCENE_RADIUS >= 2
        partial[4 + groupIndex + groupCount * 3] = sumNext2;
#endif
    }
}

// 4方向の判定を確定しつつ、履歴リングへも書き出す。
// reusePrev1!=0時はdir=0をprev1Flags[1]から、reusePrev2!=0時はdir=2をprev2Flags[3]から引き継ぐ。
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void kernel_rtgmc_search_prefilter_scenechange_reduce_history(
    __global uint *state,
    __global uint *histOut,
    const __global uint *prev1Hist,
    const __global uint *prev2Hist,
    const int groupCount,
    const ulong sceneThreshold,
    const int smoothRadius,
    const int reusePrev1,
    const int reusePrev2) {
    const int lid = (int)get_local_id(0);
    const int direction = (int)get_group_id(0);
    if (direction == 0 && reusePrev1) {
        if (lid == 0) {
            const uint f = (smoothRadius >= 1) ? prev1Hist[1] : 0u;
            state[0] = f;
            histOut[0] = f;
        }
        return;
    }
    if (direction == 2 && reusePrev2) {
        if (lid == 0) {
            const uint f = (smoothRadius >= 2) ? prev2Hist[3] : 0u;
            state[2] = f;
            histOut[2] = f;
        }
        return;
    }
    __local ulong sums[256];
    ulong sum = 0;
    if (smoothRadius >= 1 && (direction < 2 || smoothRadius >= 2)) {
        for (int i = lid; i < groupCount; i += 256) {
            sum += (ulong)state[4 + direction * groupCount + i];
        }
    }
    sums[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            sums[lid] += sums[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        const uint f = (smoothRadius >= 1 && (direction < 2 || smoothRadius >= 2) && sums[0] >= sceneThreshold) ? 1u : 0u;
        state[direction] = f;
        histOut[direction] = f;
    }
}

static inline int rtgmc_search_prefilter_to_full_range(
    const int value,
    const int planeMode) {
    if (planeMode == 1) {
        const float lumaScale = (float)RTGMC_SEARCH_PREFILTER_PIXEL_MAX / (float)RTGMC_SEARCH_PREFILTER_LIMITED_Y_RANGE;
        const float lumaOffset = -(float)RTGMC_SEARCH_PREFILTER_LIMITED_Y_MIN * lumaScale;
        return clamp(convert_int_rte(fma((float)value, lumaScale, lumaOffset)), 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
    }
    if (planeMode == 2) {
        const float rangeHalfF = (float)((RTGMC_SEARCH_PREFILTER_PIXEL_MAX + 1) >> 1);
        const float converted = ((float)value - (float)RTGMC_SEARCH_PREFILTER_LIMITED_C_OFFSET)
            * (rangeHalfF / (float)RTGMC_SEARCH_PREFILTER_LIMITED_C_RANGE)
            + rangeHalfF;
        return clamp((int)(converted + 0.5f), 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
    }
    return value;
}

// 中間プレーンは仮想座標をそのまま格納する。画面内へのクランプはTC/Dの参照だけで行う。
static inline int rtgmc_search_prefilter_repair_plane_load(
    __global const uchar *src, const int pitch,
    const int hx, const int hy, const int x, const int y) {
    return (int)(*(__global const TypePixel *)(src + (y + hy) * pitch + (x + hx) * (int)sizeof(TypePixel)));
}

// 端の判定にはハロー内の格納座標ではなく、旧実装と同じ仮想的な評価座標を使う。
static inline int rtgmc_search_prefilter_repair_plane_mean3x3(
    __global const uchar *src, const int pitch, const int hx, const int hy,
    const int width, const int height, const int x, const int y) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_search_prefilter_repair_plane_load(src, pitch, hx, hy, x, y);
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmc_search_prefilter_repair_plane_load(src, pitch, hx, hy, x + dx, y + dy);
        }
    }
    return (sum + 4) / 9;
}

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_repair_temporal(
    __global const uchar *prev2, __global const uchar *prev, __global const uchar *cur,
    __global const uchar *next, __global const uchar *next2, const int srcPitch,
    __global uchar *tc, __global uchar *delta, const int planePitch,
    const int width, const int height, const int tr0, __global const uint *sceneFlags) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    // tr0で使う近傍だけを置換する。参照なしの経路ではflagsを渡さなくてよい。
    if (sceneFlags != 0 && tr0 >= 1) {
        prev = sceneFlags[0] ? cur : prev;
        next = sceneFlags[1] ? cur : next;
        if (tr0 >= 2) {
            prev2 = sceneFlags[2] ? cur : prev2;
            next2 = sceneFlags[3] ? cur : next2;
        }
    }
    const int value = rtgmc_search_prefilter_temporal_candidate_value(
        prev2, prev, cur, next, next2, srcPitch, width, height, x, y, tr0);
    const int ref = rtgmc_search_prefilter_pixel_load(cur, srcPitch, width, height, x, y);
    rtgmc_search_prefilter_pixel_store(tc, planePitch, x, y, value);
    rtgmc_search_prefilter_pixel_store(delta, planePitch, x, y, rtgmc_search_prefilter_makediff_value(ref, value));
}

#if RTGMC_SEARCH_PREFILTER_PIXEL_MAX <= 255
static inline uint rtgmc_search_prefilter_temporal_tr2_u4(
    const uint a0, const uint a1, const uint a2, const uint a3, const uint a4) {
    // 8bit画素(0..255)では最大値16*255+4=4084でushortに収まり、>>4の結果も0..255のためclamp不要。
    const ushort4 p0 = convert_ushort4(as_uchar4(a0));
    const ushort4 p1 = convert_ushort4(as_uchar4(a1));
    const ushort4 p2 = convert_ushort4(as_uchar4(a2));
    const ushort4 p3 = convert_ushort4(as_uchar4(a3));
    const ushort4 p4 = convert_ushort4(as_uchar4(a4));
    const ushort4 val = (p0 + (ushort4)4 * (p1 + p3) + (ushort4)6 * p2 + p4 + (ushort4)4) >> (ushort4)4;
    return as_uint(convert_uchar4(val));
}

static inline uint rtgmc_search_prefilter_temporal_tr1_u4(
    const uint a1, const uint a2, const uint a3) {
    const ushort4 p1 = convert_ushort4(as_uchar4(a1));
    const ushort4 p2 = convert_ushort4(as_uchar4(a2));
    const ushort4 p3 = convert_ushort4(as_uchar4(a3));
    const ushort4 val = (p1 + (ushort4)2 * p2 + p3 + (ushort4)2) >> (ushort4)2;
    return as_uint(convert_uchar4(val));
}
#endif

// 無修復かつ中間ダンプ不要時(既定faster等)に、TC計算結果をdelta/FC中間コピーを経由せず直接dstへ書き出す。
// 8bit時は1 work-itemあたり横16画素(uint4)をushort4演算で処理し、コアレス幅とSIMD効率を高める。
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void kernel_rtgmc_search_prefilter_temporal_direct(
    __global const uchar *prev2, __global const uchar *prev, __global const uchar *cur,
    __global const uchar *next, __global const uchar *next2, const int srcPitch,
    __global uchar *dst, const int dstPitch,
    const int width, const int height, const int tr0, __global const uint *sceneFlags) {
#if RTGMC_SEARCH_PREFILTER_PIXEL_MAX <= 255
    const int x = (int)get_global_id(0) * 16;
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    if (sceneFlags != 0 && tr0 >= 1) {
        prev = sceneFlags[0] ? cur : prev;
        next = sceneFlags[1] ? cur : next;
        if (tr0 >= 2) {
            prev2 = sceneFlags[2] ? cur : prev2;
            next2 = sceneFlags[3] ? cur : next2;
        }
    }
    if (sizeof(TypePixel) == 1 && x + 15 < width && ((srcPitch | dstPitch) & 15) == 0) {
        const size_t sOff = (size_t)y * (size_t)srcPitch + (size_t)x;
        const size_t dOff = (size_t)y * (size_t)dstPitch + (size_t)x;
        const uint4 cRaw = *(const __global uint4 *)(cur + sOff);
        uint4 outRaw = cRaw;
        if (tr0 >= 2) {
            const uint4 p0 = *(const __global uint4 *)(prev2 + sOff);
            const uint4 p1 = *(const __global uint4 *)(prev + sOff);
            const uint4 p3 = *(const __global uint4 *)(next + sOff);
            const uint4 p4 = *(const __global uint4 *)(next2 + sOff);
            outRaw = (uint4)(
                rtgmc_search_prefilter_temporal_tr2_u4(p0.x, p1.x, cRaw.x, p3.x, p4.x),
                rtgmc_search_prefilter_temporal_tr2_u4(p0.y, p1.y, cRaw.y, p3.y, p4.y),
                rtgmc_search_prefilter_temporal_tr2_u4(p0.z, p1.z, cRaw.z, p3.z, p4.z),
                rtgmc_search_prefilter_temporal_tr2_u4(p0.w, p1.w, cRaw.w, p3.w, p4.w));
        } else if (tr0 >= 1) {
            const uint4 p1 = *(const __global uint4 *)(prev + sOff);
            const uint4 p3 = *(const __global uint4 *)(next + sOff);
            outRaw = (uint4)(
                rtgmc_search_prefilter_temporal_tr1_u4(p1.x, cRaw.x, p3.x),
                rtgmc_search_prefilter_temporal_tr1_u4(p1.y, cRaw.y, p3.y),
                rtgmc_search_prefilter_temporal_tr1_u4(p1.z, cRaw.z, p3.z),
                rtgmc_search_prefilter_temporal_tr1_u4(p1.w, cRaw.w, p3.w));
        }
        *(__global uint4 *)(dst + dOff) = outRaw;
        return;
    }
    for (int dx = 0; dx < 16 && x + dx < width; dx++) {
        const int value = rtgmc_search_prefilter_temporal_candidate_value(
            prev2, prev, cur, next, next2, srcPitch, width, height, x + dx, y, tr0);
        rtgmc_search_prefilter_pixel_store(dst, dstPitch, x + dx, y, value);
    }
#else
    const int x = (int)get_global_id(0) * 4;
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    if (sceneFlags != 0 && tr0 >= 1) {
        prev = sceneFlags[0] ? cur : prev;
        next = sceneFlags[1] ? cur : next;
        if (tr0 >= 2) {
            prev2 = sceneFlags[2] ? cur : prev2;
            next2 = sceneFlags[3] ? cur : next2;
        }
    }
    for (int dx = 0; dx < 4 && x + dx < width; dx++) {
        const int value = rtgmc_search_prefilter_temporal_candidate_value(
            prev2, prev, cur, next, next2, srcPitch, width, height, x + dx, y, tr0);
        rtgmc_search_prefilter_pixel_store(dst, dstPitch, x + dx, y, value);
    }
#endif
}

static inline int rtgmc_search_prefilter_repair_stage_value(
    __global const uchar *src, const int pitch, const int hx, const int hy,
    const int width, const int height, const int x, const int y,
    const uint repairProfile, const int stage, const int positive,
    __global const uchar *core, const int corePitch, const int coreHx, const int coreHy) {
    const uint thinFlags = rtgmc_search_repair_profile_thin_reject_flags(repairProfile);
    const uint restoreFlags = rtgmc_search_repair_profile_restore_flags(repairProfile);
    if (restoreFlags & RTGMC_SEARCH_REPAIR_RESTORE_LEVEL4_PATH) {
        if (stage == 0 || stage == 3) {
            int value = (stage == 0) ? rtgmc_search_prefilter_polarity_core_seed(positive)
                : rtgmc_search_prefilter_polarity_envelope_seed(positive);
            for (int dy = -2; dy <= 2; dy++) {
                // はみ出した行は評価行へ戻す。例えばy=1,dy=-2では0ではなく1を読む。
                // Dの画面クランプとは別の置換であり、仮想座標での評価でもこの順序を保つ。
                const int sampleY = (y + dy < 0 || y + dy >= height) ? y : y + dy;
                const int sample = (stage == 0)
                    ? rtgmc_search_prefilter_pixel_load(src, pitch, width, height, x, sampleY)
                    : rtgmc_search_prefilter_repair_plane_load(src, pitch, hx, hy, x, sampleY);
                value = (stage == 0) ? rtgmc_search_prefilter_polarity_core_merge(value, sample, positive)
                    : rtgmc_search_prefilter_polarity_envelope_merge(value, sample, positive);
            }
            return value;
        }
        if (stage == 1) {
            return rtgmc_search_prefilter_repair_plane_mean3x3(src, pitch, hx, hy, width, height, x, y);
        }
        // level4のmidは前段の平均とstage0のcoreを合成する。平均だけをcoreと再合成してはいけない。
        const int mean = rtgmc_search_prefilter_repair_plane_load(src, pitch, hx, hy, x, y);
        const int center = rtgmc_search_prefilter_repair_plane_load(core, corePitch, coreHx, coreHy, x, y);
        return rtgmc_search_prefilter_polarity_core_merge(center, mean, positive);
    }
    if (stage == 0) {
        const int radius = 2 + ((thinFlags & RTGMC_SEARCH_REPAIR_THIN_WIDE_CORE) ? 1 : 0);
        int value = rtgmc_search_prefilter_polarity_core_seed(positive);
        for (int dy = -radius; dy <= radius; dy++) {
            // Dだけは画面サイズ。旧実装の入力画素読み込みと同じクランプを保つ。
            const int sample = rtgmc_search_prefilter_pixel_load(src, pitch, width, height, x, y + dy);
            value = rtgmc_search_prefilter_polarity_core_merge(value, sample, positive);
        }
        return value;
    }
    if (stage == 3) {
        const int radius = 2 + ((restoreFlags & RTGMC_SEARCH_REPAIR_RESTORE_WIDE_ENVELOPE) ? 1 : 0);
        int value = rtgmc_search_prefilter_polarity_envelope_seed(positive);
        for (int dy = -radius; dy <= radius; dy++) {
            const int sample = rtgmc_search_prefilter_repair_plane_load(src, pitch, hx, hy, x, y + dy);
            value = rtgmc_search_prefilter_polarity_envelope_merge(value, sample, positive);
        }
        return value;
    }
    const int center = rtgmc_search_prefilter_repair_plane_load(src, pitch, hx, hy, x, y);
    if (stage == 1 && (thinFlags & RTGMC_SEARCH_REPAIR_THIN_CORE_BLEND)) {
        const int mean = rtgmc_search_prefilter_repair_plane_mean3x3(src, pitch, hx, hy, width, height, x, y);
        return rtgmc_search_prefilter_polarity_core_merge(center, mean, positive);
    }
    if (stage == 2 && (thinFlags & RTGMC_SEARCH_REPAIR_THIN_RANK_LIMIT)) {
        if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
            return center;
        }
        int v[8];
        int count = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx != 0 || dy != 0) {
                    v[count++] = rtgmc_search_prefilter_repair_plane_load(src, pitch, hx, hy, x + dx, y + dy);
                }
            }
        }
        rtgmc_search_prefilter_sort8(v);
        return clamp(center, v[3], v[4]);
    }
    const int padding = rtgmc_search_repair_profile_restore_padding_level(repairProfile);
    if ((stage == 4 && (padding == 1 || padding == 2)) || stage == 5) {
        // pad=2ではR1を保持した後、同じ端分岐と整数丸めでR2を別段として評価する。
        const int mean = rtgmc_search_prefilter_repair_plane_mean3x3(src, pitch, hx, hy, width, height, x, y);
        return rtgmc_search_prefilter_extreme_merge(center, mean, positive);
    }
    if (stage == 4 && padding >= 3) {
        // area envelopeには平均の端分岐がない。画面外のBも仮想座標のまま参照する。
        int value = rtgmc_search_prefilter_extreme_seed(positive);
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                const int sample = rtgmc_search_prefilter_repair_plane_load(src, pitch, hx, hy, x + dx, y + dy);
                value = rtgmc_search_prefilter_extreme_merge(value, sample, positive);
            }
        }
        return value;
    }
    return center;
}

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_repair_stage(
    __global const uchar *srcPos, __global const uchar *srcNeg,
    const int srcPitch, const int srcHx, const int srcHy,
    __global uchar *dstPos, __global uchar *dstNeg,
    const int dstPitch, const int dstHx, const int dstHy,
    const int width, const int height, const uint repairProfile, const int stage,
    __global const uchar *corePos, __global const uchar *coreNeg,
    const int corePitch, const int coreHx, const int coreHy) {
    const int sx = (int)get_global_id(0);
    const int sy = (int)get_global_id(1);
    if (sx >= width + 2 * dstHx || sy >= height + 2 * dstHy) {
        return;
    }
    const int x = sx - dstHx;
    const int y = sy - dstHy;
    const int positive = rtgmc_search_prefilter_repair_stage_value(
        srcPos, srcPitch, srcHx, srcHy, width, height, x, y, repairProfile, stage, 1, corePos, corePitch, coreHx, coreHy);
    const int negative = rtgmc_search_prefilter_repair_stage_value(
        srcNeg, srcPitch, srcHx, srcHy, width, height, x, y, repairProfile, stage, 0, coreNeg, corePitch, coreHx, coreHy);
    rtgmc_search_prefilter_pixel_store(dstPos, dstPitch, sx, sy, positive);
    rtgmc_search_prefilter_pixel_store(dstNeg, dstPitch, sx, sy, negative);
}

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_repair_apply(
    __global const uchar *tc, __global const uchar *delta, const int temporalPitch,
    __global const uchar *gatePos, __global const uchar *gateNeg,
    const int gatePitch, const int gateHx, const int gateHy,
    __global uchar *dst, const int dstPitch, const int dstHx, const int dstHy,
    const int width, const int height, const uint repairProfile) {
    const int sx = (int)get_global_id(0);
    const int sy = (int)get_global_id(1);
    if (sx >= width + 2 * dstHx || sy >= height + 2 * dstHy) {
        return;
    }
    const int x = sx - dstHx;
    const int y = sy - dstHy;
    const int base = rtgmc_search_prefilter_pixel_load(tc, temporalPitch, width, height, x, y);
    int value = base;
    if (rtgmc_search_repair_profile_restore_flags(repairProfile) & RTGMC_SEARCH_REPAIR_RESTORE_ENABLED) {
        const int rangeHalf = rtgmc_search_prefilter_range_half();
        const int diff = rtgmc_search_prefilter_pixel_load(delta, temporalPitch, width, height, x, y);
        const int positive = rtgmc_search_prefilter_repair_plane_load(gatePos, gatePitch, gateHx, gateHy, x, y);
        const int negative = rtgmc_search_prefilter_repair_plane_load(gateNeg, gatePitch, gateHx, gateHy, x, y);
        value = rtgmc_search_prefilter_apply_signed_correction(
            base, diff - rangeHalf, positive - rangeHalf, negative - rangeHalf, rtgmc_search_prefilter_range_scale());
    }
    rtgmc_search_prefilter_pixel_store(dst, dstPitch, sx, sy, value);
}

static inline int rtgmc_search_prefilter_half_search_base_from_fc_value(
    __global const uchar *fc, const int fcPitch, const int fcHx, const int fcHy,
    const int srcWidth, const int srcHeight, const int hx, const int hy) {
    const int filterSize = 4;
    const float filterSupport = 2.0f;
    const float filterStep = 0.5f;
    const float posY = 0.5f + 2.0f * (float)hy;
    int endY = (int)(posY + filterSupport);
    endY = min(endY, srcHeight - 1);
    int startY = max(endY - filterSize + 1, 0);
    const float okPosY = clamp(posY, 0.0f, (float)(srcHeight - 1));

    float totalY = 0.0f;
    float coeffY[4];
    for (int iy = 0; iy < filterSize; iy++) {
        const float d = fabs(((float)(startY + iy) - okPosY) * filterStep);
        coeffY[iy] = (d < 1.0f) ? (1.0f - d) : 0.0f;
        totalY += coeffY[iy];
    }
    totalY = (totalY == 0.0f) ? 1.0f : totalY;

    const float posX = 0.5f + 2.0f * (float)hx;
    int endX = (int)(posX + filterSupport);
    endX = min(endX, srcWidth - 1);
    int startX = max(endX - filterSize + 1, 0);
    const float okPosX = clamp(posX, 0.0f, (float)(srcWidth - 1));

    float totalX = 0.0f;
    float coeffX[4];
    for (int ix = 0; ix < filterSize; ix++) {
        const float d = fabs(((float)(startX + ix) - okPosX) * filterStep);
        coeffX[ix] = (d < 1.0f) ? (1.0f - d) : 0.0f;
        totalX += coeffX[ix];
    }
    totalX = (totalX == 0.0f) ? 1.0f : totalX;

    float sumY = 0.5f;
    for (int iy = 0; iy < filterSize; iy++) {
        float sumX = 0.5f;
        for (int ix = 0; ix < filterSize; ix++) {
            // 小寸法では4タップが画面外へ出る。FCハローの仮想座標をクランプせず読む。
            const int sample = rtgmc_search_prefilter_repair_plane_load(
                fc, fcPitch, fcHx, fcHy, startX + ix, startY + iy);
            sumX += (coeffX[ix] / totalX) * (float)sample;
        }
        const int rowValue = clamp((int)sumX, 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
        sumY += (coeffY[iy] / totalY) * (float)rowValue;
    }
    return clamp((int)sumY, 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
}

static inline int rtgmc_search_prefilter_half_search_smoothed_from_fc_value(
    __global const uchar *fc, const int fcPitch, const int fcHx, const int fcHy,
    const int srcWidth, const int srcHeight, const int hx, const int hy) {
    const int halfWidth = max(srcWidth >> 1, 1);
    const int halfHeight = max(srcHeight >> 1, 1);
    if (hx <= 0 || hy <= 0 || hx >= halfWidth - 1 || hy >= halfHeight - 1) {
        return rtgmc_search_prefilter_half_search_base_from_fc_value(
            fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight,
            clamp(hx, 0, halfWidth - 1), clamp(hy, 0, halfHeight - 1));
    }
    const int x0 = clamp(hx - 1, 0, halfWidth - 1);
    const int x1 = clamp(hx,     0, halfWidth - 1);
    const int x2 = clamp(hx + 1, 0, halfWidth - 1);
    const int y0 = clamp(hy - 1, 0, halfHeight - 1);
    const int y1 = clamp(hy,     0, halfHeight - 1);
    const int y2 = clamp(hy + 1, 0, halfHeight - 1);
    const int p00 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x0, y0);
    const int p10 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x1, y0);
    const int p20 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x2, y0);
    const int p01 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x0, y1);
    const int p11 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x1, y1);
    const int p21 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x2, y1);
    const int p02 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x0, y2);
    const int p12 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x1, y2);
    const int p22 = rtgmc_search_prefilter_half_search_base_from_fc_value(fc, fcPitch, fcHx, fcHy, srcWidth, srcHeight, x2, y2);
    return rtgmc_search_prefilter_blur3x3_weighted(p00, p10, p20, p01, p11, p21, p02, p12, p22);
}

static inline int rtgmc_search_prefilter_half_resolution_search_from_fc_value(
    __global const uchar *fc, const int fcPitch, const int fcHx, const int fcHy,
    const int srcWidth, const int srcHeight, const int px, const int py) {
    const int halfWidth = max(srcWidth >> 1, 1);
    const int halfHeight = max(srcHeight >> 1, 1);
    const int filterSize = 2;
    const float filterSupport = 1.0f;
    const float posY = -0.25f + 0.5f * (float)py;
    int endY = (int)(posY + filterSupport);
    endY = min(endY, halfHeight - 1);
    int startY = max(endY - filterSize + 1, 0);
    const float okPosY = clamp(posY, 0.0f, (float)(halfHeight - 1));

    float totalY = 0.0f;
    float coeffY[2];
    for (int iy = 0; iy < filterSize; iy++) {
        const float d = fabs((float)(startY + iy) - okPosY);
        coeffY[iy] = (d < 1.0f) ? (1.0f - d) : 0.0f;
        totalY += coeffY[iy];
    }
    totalY = (totalY == 0.0f) ? 1.0f : totalY;

    const float posX = -0.25f + 0.5f * (float)px;
    int endX = (int)(posX + filterSupport);
    endX = min(endX, halfWidth - 1);
    int startX = max(endX - filterSize + 1, 0);
    const float okPosX = clamp(posX, 0.0f, (float)(halfWidth - 1));

    float totalX = 0.0f;
    float coeffX[2];
    for (int ix = 0; ix < filterSize; ix++) {
        const float d = fabs((float)(startX + ix) - okPosX);
        coeffX[ix] = (d < 1.0f) ? (1.0f - d) : 0.0f;
        totalX += coeffX[ix];
    }
    totalX = (totalX == 0.0f) ? 1.0f : totalX;

    float sumY = 0.5f;
    for (int iy = 0; iy < filterSize; iy++) {
        float sumX = 0.5f;
        for (int ix = 0; ix < filterSize; ix++) {
            const int sample = rtgmc_search_prefilter_half_search_smoothed_from_fc_value(
                fc, fcPitch, fcHx, fcHy,
                srcWidth, srcHeight,
                clamp(startX + ix, 0, halfWidth - 1),
                clamp(startY + iy, 0, halfHeight - 1));
            sumX += (coeffX[ix] / totalX) * (float)sample;
        }
        const int rowValue = clamp((int)sumX, 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
        sumY += (coeffY[iy] / totalY) * (float)rowValue;
    }
    return clamp((int)sumY, 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
}

// FCを読む経路は入力画像群を参照しない。丸めと係数の加算順序は旧経路に合わせる。
__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_half_search_base_from_fc(
    __global const uchar *fc, const int fcPitch, const int fcHx, const int fcHy,
    __global uchar *dst, const int dstPitch, const int width, const int height) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= max(width >> 1, 1) || y >= max(height >> 1, 1)) return;
    const int value = rtgmc_search_prefilter_half_search_base_from_fc_value(
        fc, fcPitch, fcHx, fcHy, width, height, x, y);
    rtgmc_search_prefilter_pixel_store(dst, dstPitch, x, y, value);
}

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_half_search_smoothed_from_fc(
    __global const uchar *fc, const int fcPitch, const int fcHx, const int fcHy,
    __global uchar *dst, const int dstPitch, const int width, const int height) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= max(width >> 1, 1) || y >= max(height >> 1, 1)) return;
    const int value = rtgmc_search_prefilter_half_search_smoothed_from_fc_value(
        fc, fcPitch, fcHx, fcHy, width, height, x, y);
    rtgmc_search_prefilter_pixel_store(dst, dstPitch, x, y, value);
}

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_luma_from_fc(
    __global const uchar *fc, const int fcPitch, const int fcHx, const int fcHy,
    __global uchar *dst, const int dstPitch, const int width, const int height,
    const int search_refine, const int fullRangeMode) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int value = (search_refine >= 1)
        ? rtgmc_search_prefilter_half_resolution_search_from_fc_value(fc, fcPitch, fcHx, fcHy, width, height, x, y)
        : rtgmc_search_prefilter_repair_plane_load(fc, fcPitch, fcHx, fcHy, x, y);
    rtgmc_search_prefilter_pixel_store(dst, dstPitch, x, y,
        rtgmc_search_prefilter_to_full_range(value, fullRangeMode));
}

// TC/D/G/FCのデバッグ表示と画面内への出力を共通化する。無修復のゲートだけ中立値にする。
__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_copy_from_plane(
    __global const uchar *src, const int srcPitch, const int srcHx, const int srcHy,
    __global uchar *dst, const int dstPitch, const int width, const int height, const int neutral) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) return;
    const int value = neutral ? rtgmc_search_prefilter_range_half()
        : rtgmc_search_prefilter_repair_plane_load(src, srcPitch, srcHx, srcHy, x, y);
    rtgmc_search_prefilter_pixel_store(dst, dstPitch, x, y, value);
}

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_search_smoothed3x3(
    __global const uchar *src,
    const int pitch,
    __global uchar *dst,
    const int width,
    const int height) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    rtgmc_search_prefilter_pixel_store(dst, pitch, x, y,
        rtgmc_search_prefilter_search_smoothed3x3_value(src, pitch, width, height, x, y));
}

#if RTGMC_SEARCH_PREFILTER_PIXEL_MAX <= 255
static inline int4 rtgmc_search_prefilter_refine2_h121_4(
    __global const uchar *row,
    const int sx) {
    const int pL = (int)row[sx - 1];
    const uchar4 pC = as_uchar4(*(const __global uint *)(row + sx));
    const int pR = (int)row[sx + 4];
    const int c0 = (int)pC.x;
    const int c1 = (int)pC.y;
    const int c2 = (int)pC.z;
    const int c3 = (int)pC.w;
    return (int4)(
        pL + 2 * c0 + c1,
        c0 + 2 * c1 + c2,
        c1 + 2 * c2 + c3,
        c2 + 2 * c3 + pR);
}
#endif

// 32x16 出力タイルを (32, 8) ワークグループ (1スレッドあたり縦2画素) で処理する。
// 8bit 内側タイルでは Stage 1 の 40x24 = 240×4画素を 240 スレッドが1回の反復で4画素まとめて
// 4byte整列 uint ロードにより計算し (クランプ・剰余除算を撤去、レジスタスピルも回避)、
// Stage 3 では隣接2行で垂直 9-tap のうち 8-tap を再利用する。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_rtgmc_search_prefilter_refine2_tile(
    __global const uchar *motionGuide,
    const int pitch,
    __global uchar *dst,
    const int width,
    const int height,
    const int fullRangeMode) {
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int localIndex = ly * 32 + lx;
    const int groupX = (int)get_group_id(0) * 32;
    const int groupY = (int)get_group_id(1) * 16;

    const int tileW = 40;
    const int tileH = 24;
    __local int smoothTile[24 * 40];
    __local float gaussHTile[24][32];

#if RTGMC_SEARCH_PREFILTER_PIXEL_MAX <= 255
    const int fastInterior = (groupX >= 5) && (groupX + 37 <= width)
        && (groupY >= 5) && (groupY + 21 <= height) && ((pitch & 3) == 0);
    if (fastInterior) {
        if (localIndex < 240) {
            const int ty = (localIndex * 6554) >> 16; // exact localIndex / 10 for 0..239
            const int gx4 = localIndex - ty * 10;
            const int sx = groupX - 4 + gx4 * 4;
            const int sy = groupY - 4 + ty;
            const int4 h0 = rtgmc_search_prefilter_refine2_h121_4(motionGuide + (sy - 1) * pitch, sx);
            const int4 h1 = rtgmc_search_prefilter_refine2_h121_4(motionGuide + (sy + 0) * pitch, sx);
            const int4 h2 = rtgmc_search_prefilter_refine2_h121_4(motionGuide + (sy + 1) * pitch, sx);
            const int4 sm = (h0 + 2 * h1 + h2 + (int4)8) >> (int4)4;
            const int outIdx = ty * 40 + gx4 * 4;
            smoothTile[outIdx + 0] = sm.x;
            smoothTile[outIdx + 1] = sm.y;
            smoothTile[outIdx + 2] = sm.z;
            smoothTile[outIdx + 3] = sm.w;
        }
    } else
#endif
    {
        for (int i = localIndex; i < tileW * tileH; i += 256) {
            const int tx = i % tileW;
            const int ty = i / tileW;
            const int sx = clamp(groupX + tx - 4, 0, width - 1);
            const int sy = clamp(groupY + ty - 4, 0, height - 1);
            smoothTile[i] = rtgmc_search_prefilter_search_smoothed3x3_value(
                motionGuide, pitch, width, height, sx, sy);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int s = 0; s < 3; s++) {
        const int hy = ly + s * 8;
        const int base = hy * 40 + lx;
        const float value =
            (float)smoothTile[base + 0] * RTGMC_SEARCH_REFINE2_GAUSS_W4 +
            (float)smoothTile[base + 1] * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
            (float)smoothTile[base + 2] * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
            (float)smoothTile[base + 3] * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
            (float)smoothTile[base + 4] * RTGMC_SEARCH_REFINE2_GAUSS_W0 +
            (float)smoothTile[base + 5] * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
            (float)smoothTile[base + 6] * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
            (float)smoothTile[base + 7] * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
            (float)smoothTile[base + 8] * RTGMC_SEARCH_REFINE2_GAUSS_W4;
        gaussHTile[hy][lx] = value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int x = groupX + lx;
    if (x >= width) {
        return;
    }
    const int y0 = ly * 2;
    const float g0 = gaussHTile[y0 + 0][lx];
    const float g1 = gaussHTile[y0 + 1][lx];
    const float g2 = gaussHTile[y0 + 2][lx];
    const float g3 = gaussHTile[y0 + 3][lx];
    const float g4 = gaussHTile[y0 + 4][lx];
    const float g5 = gaussHTile[y0 + 5][lx];
    const float g6 = gaussHTile[y0 + 6][lx];
    const float g7 = gaussHTile[y0 + 7][lx];
    const float g8 = gaussHTile[y0 + 8][lx];
    const float g9 = gaussHTile[y0 + 9][lx];

    const int gy0 = groupY + y0;
    if (gy0 < height) {
        const float blur0 =
            g0 * RTGMC_SEARCH_REFINE2_GAUSS_W4 +
            g1 * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
            g2 * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
            g3 * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
            g4 * RTGMC_SEARCH_REFINE2_GAUSS_W0 +
            g5 * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
            g6 * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
            g7 * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
            g8 * RTGMC_SEARCH_REFINE2_GAUSS_W4;
        const int sg0 = (int)(clamp(blur0, 0.0f, (float)RTGMC_SEARCH_PREFILTER_PIXEL_MAX) + 0.5f);
        const int mg0 = (int)(*(__global const TypePixel *)(motionGuide + gy0 * pitch + x * (int)sizeof(TypePixel)));
        const int v0 = rtgmc_search_prefilter_to_full_range(
            rtgmc_search_prefilter_motion_guide_blend_value(sg0, mg0), fullRangeMode);
        rtgmc_search_prefilter_pixel_store(dst, pitch, x, gy0, v0);
    }
    const int gy1 = gy0 + 1;
    if (gy1 < height) {
        const float blur1 =
            g1 * RTGMC_SEARCH_REFINE2_GAUSS_W4 +
            g2 * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
            g3 * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
            g4 * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
            g5 * RTGMC_SEARCH_REFINE2_GAUSS_W0 +
            g6 * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
            g7 * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
            g8 * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
            g9 * RTGMC_SEARCH_REFINE2_GAUSS_W4;
        const int sg1 = (int)(clamp(blur1, 0.0f, (float)RTGMC_SEARCH_PREFILTER_PIXEL_MAX) + 0.5f);
        const int mg1 = (int)(*(__global const TypePixel *)(motionGuide + gy1 * pitch + x * (int)sizeof(TypePixel)));
        const int v1 = rtgmc_search_prefilter_to_full_range(
            rtgmc_search_prefilter_motion_guide_blend_value(sg1, mg1), fullRangeMode);
        rtgmc_search_prefilter_pixel_store(dst, pitch, x, gy1, v1);
    }
}

#if RTGMC_SEARCH_PREFILTER_PIXEL_MAX <= 255
static inline int4 rtgmc_search_prefilter_to_full_range4(const int4 value, const int planeMode) {
    if (planeMode == 1) {
        const float lumaScale = (float)RTGMC_SEARCH_PREFILTER_PIXEL_MAX / (float)RTGMC_SEARCH_PREFILTER_LIMITED_Y_RANGE;
        const float lumaOffset = -(float)RTGMC_SEARCH_PREFILTER_LIMITED_Y_MIN * lumaScale;
        return clamp(convert_int4_rte(fma(convert_float4(value), (float4)lumaScale, (float4)lumaOffset)), (int4)0, (int4)RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
    }
    if (planeMode == 2) {
        const float rangeHalfF = (float)((RTGMC_SEARCH_PREFILTER_PIXEL_MAX + 1) >> 1);
        const float4 converted = (convert_float4(value) - (float4)RTGMC_SEARCH_PREFILTER_LIMITED_C_OFFSET)
            * (rangeHalfF / (float)RTGMC_SEARCH_PREFILTER_LIMITED_C_RANGE)
            + (float4)rangeHalfF;
        return clamp(convert_int4(converted + (float4)0.5f), (int4)0, (int4)RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
    }
    return value;
}

// 8bit向け4画素並列 refine2_tile (出力120x16, work-group 32x8 = 256スレッド):
// SLM 14.6KB(16KB枠=最大4WG/Xe-core)の制約下でlocal=256スレッドにしてOccupancy 100%(1024スレッド)を引き出す。
// 1) Stage 1: 32レーンx4画素=128画素を3行ずつ縦スライディング窓で3x3スムージングしSLMへ格納
// 2) Stage 2: 3回のSLM uintロードで4画素分の9-tap水平ガウスをfloat4並列計算
// 3) Stage 3: 縦スライディング窓で2行分の9-tap垂直ガウス・motionGuide 4B整列ロード・4B一括ストアを実行
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_rtgmc_search_prefilter_refine2_tile_u8x4(
    __global const uchar *motionGuide,
    const int pitch,
    __global uchar *dst,
    const int width,
    const int height,
    const int fullRangeMode) {
    __local uint smoothTile[24][32];
    __local float4 gaussHTile[24][30];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int x0 = (int)get_group_id(0) * 120;
    const int y0 = (int)get_group_id(1) * 16;

    const int fastInterior = (x0 >= 5) && (x0 + 125 <= width)
        && (y0 >= 5) && (y0 + 21 <= height) && ((pitch & 3) == 0);
    const int tyBegin = ly * 3;
    if (fastInterior) {
        const int sx = x0 - 4 + lx * 4;
        int4 h0 = rtgmc_search_prefilter_refine2_h121_4(motionGuide + (y0 - 4 + tyBegin - 1) * pitch, sx);
        int4 h1 = rtgmc_search_prefilter_refine2_h121_4(motionGuide + (y0 - 4 + tyBegin + 0) * pitch, sx);
        for (int k = 0; k < 3; k++) {
            const int ty = tyBegin + k;
            const int4 h2 = rtgmc_search_prefilter_refine2_h121_4(motionGuide + (y0 - 4 + ty + 1) * pitch, sx);
            const int4 sm = (h0 + (h1 << 1) + h2 + (int4)8) >> (int4)4;
            smoothTile[ty][lx] = as_uint(convert_uchar4(sm));
            h0 = h1;
            h1 = h2;
        }
    } else {
        const int sxBase = x0 - 4 + lx * 4;
        for (int k = 0; k < 3; k++) {
            const int ty = tyBegin + k;
            const int sy = clamp(y0 - 4 + ty, 0, height - 1);
            const uchar4 sm = (uchar4)(
                (uchar)rtgmc_search_prefilter_search_smoothed3x3_value(motionGuide, pitch, width, height, clamp(sxBase + 0, 0, width - 1), sy),
                (uchar)rtgmc_search_prefilter_search_smoothed3x3_value(motionGuide, pitch, width, height, clamp(sxBase + 1, 0, width - 1), sy),
                (uchar)rtgmc_search_prefilter_search_smoothed3x3_value(motionGuide, pitch, width, height, clamp(sxBase + 2, 0, width - 1), sy),
                (uchar)rtgmc_search_prefilter_search_smoothed3x3_value(motionGuide, pitch, width, height, clamp(sxBase + 3, 0, width - 1), sy));
            smoothTile[ty][lx] = as_uint(sm);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lx >= 1 && lx <= 30) {
        const int col = lx - 1;
        for (int k = 0; k < 3; k++) {
            const int hy = tyBegin + k;
            const float4 pL = convert_float4(as_uchar4(smoothTile[hy][lx - 1]));
            const float4 pC = convert_float4(as_uchar4(smoothTile[hy][lx    ]));
            const float4 pR = convert_float4(as_uchar4(smoothTile[hy][lx + 1]));
            const float4 val =
                (float4)(pL.x, pL.y, pL.z, pL.w) * RTGMC_SEARCH_REFINE2_GAUSS_W4 +
                (float4)(pL.y, pL.z, pL.w, pC.x) * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                (float4)(pL.z, pL.w, pC.x, pC.y) * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                (float4)(pL.w, pC.x, pC.y, pC.z) * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                (float4)(pC.x, pC.y, pC.z, pC.w) * RTGMC_SEARCH_REFINE2_GAUSS_W0 +
                (float4)(pC.y, pC.z, pC.w, pR.x) * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                (float4)(pC.z, pC.w, pR.x, pR.y) * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                (float4)(pC.w, pR.x, pR.y, pR.z) * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                (float4)(pR.x, pR.y, pR.z, pR.w) * RTGMC_SEARCH_REFINE2_GAUSS_W4;
            gaussHTile[hy][col] = val;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lx >= 30) {
        return;
    }
    const int x = x0 + lx * 4;
    if (x >= width) {
        return;
    }
    const int iyBase = ly * 2;
    float4 g0 = gaussHTile[iyBase + 0][lx];
    float4 g1 = gaussHTile[iyBase + 1][lx];
    float4 g2 = gaussHTile[iyBase + 2][lx];
    float4 g3 = gaussHTile[iyBase + 3][lx];
    float4 g4 = gaussHTile[iyBase + 4][lx];
    float4 g5 = gaussHTile[iyBase + 5][lx];
    float4 g6 = gaussHTile[iyBase + 6][lx];
    float4 g7 = gaussHTile[iyBase + 7][lx];
    const int aligned4 = (x + 3 < width) && ((pitch & 3) == 0);
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        const int iy = iyBase + k;
        const int y = y0 + iy;
        const float4 g8 = gaussHTile[iy + 8][lx];
        if (y < height) {
            const float4 blur =
                g0 * RTGMC_SEARCH_REFINE2_GAUSS_W4 +
                g1 * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                g2 * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                g3 * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                g4 * RTGMC_SEARCH_REFINE2_GAUSS_W0 +
                g5 * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                g6 * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                g7 * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                g8 * RTGMC_SEARCH_REFINE2_GAUSS_W4;
            const int4 sg = convert_int4(clamp(blur, (float4)0.0f, (float4)255.0f) + (float4)0.5f);
            if (aligned4) {
                const int4 mg = convert_int4(as_uchar4(*(const __global uint *)(motionGuide + y * pitch + x)));
                const int4 blended = clamp(convert_int4_rte(mix(convert_float4(sg), convert_float4(mg), (float4)0.10f)), (int4)0, (int4)255);
                const int4 out = rtgmc_search_prefilter_to_full_range4(blended, fullRangeMode);
                *((__global uint *)(dst + y * pitch + x)) = as_uint(convert_uchar4(out));
            } else {
                const int sgArr[4] = { sg.x, sg.y, sg.z, sg.w };
                for (int c = 0; c < 4 && x + c < width; c++) {
                    const int mg = (int)motionGuide[y * pitch + x + c];
                    const int v = rtgmc_search_prefilter_to_full_range(
                        rtgmc_search_prefilter_motion_guide_blend_value(sgArr[c], mg), fullRangeMode);
                    dst[y * pitch + x + c] = (uchar)clamp(v, 0, 255);
                }
            }
        }
        g0 = g1; g1 = g2; g2 = g3; g3 = g4; g4 = g5; g5 = g6; g6 = g7; g7 = g8;
    }
}

#if RTGMC_SEARCH_PREFILTER_INTEL_SG16
// SIMD16サブグループシャッフルを用いて4B整列ロード1回で隣接1Bを取得する水平[1,2,1]和。
// 16スレッドx4B = 64B(キャッシュラインちょうど1本)の完全コアレスロードで非整列1B読込を両端のみへ削減する。
static inline int4 rtgmc_search_prefilter_refine2_h121_4_sg16(
    __global const uchar *row,
    const int sx,
    const int lx) {
    const uint curU = *(const __global uint *)(row + sx);
    const uint prevU = intel_sub_group_shuffle_up(0u, curU, 1u);
    const uint nextU = intel_sub_group_shuffle_down(curU, 0u, 1u);
    const int pL = (lx == 0) ? (int)row[sx - 1] : (int)(prevU >> 24);
    const int pR = (lx == 15) ? (int)row[sx + 4] : (int)(nextU & 255u);
    const uchar4 pC = as_uchar4(curU);
    const int c0 = (int)pC.x;
    const int c1 = (int)pC.y;
    const int c2 = (int)pC.z;
    const int c3 = (int)pC.w;
    return (int4)(
        pL + 2 * c0 + c1,
        c0 + 2 * c1 + c2,
        c1 + 2 * c2 + c3,
        c2 + 2 * c3 + pR);
}

// Intel SIMD16向け 4画素並列 refine2_tile (出力56x24, work-group 16x8 = 128スレッド):
// 1) Stage 1 (3x3平滑) と Stage 2 (水平9-tapガウス) をintel_sub_group_shuffle_up/downで直接連結し、
//    smoothTile (3,072B SLM) とbarrier #1を完全廃止
// 2) 出力高さを16->24行へ拡大しつつSLMを7,168B (<=8KB枠) に収め、Gen9 100% Occupancyを維持しながら
//    上下8行haloの重複演算(-11%)とStage 3のSLMロード(-27%)を削減する
__attribute__((reqd_work_group_size(16, 8, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void kernel_rtgmc_search_prefilter_refine2_tile_u8x4_sg16(
    __global const uchar *motionGuide,
    const int pitch,
    __global uchar *dst,
    const int width,
    const int height,
    const int fullRangeMode) {
    __local float4 gaussHTile[32][14];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int x0 = (int)get_group_id(0) * 56;
    const int y0 = (int)get_group_id(1) * 24;

    const int fastInterior = (x0 >= 5) && (x0 + 61 <= width)
        && (y0 >= 5) && (y0 + 29 <= height) && ((pitch & 3) == 0);
    const int tyBegin = ly * 4;
    if (fastInterior) {
        const int sx = x0 - 4 + lx * 4;
        int4 h0 = rtgmc_search_prefilter_refine2_h121_4_sg16(motionGuide + (y0 - 4 + tyBegin - 1) * pitch, sx, lx);
        int4 h1 = rtgmc_search_prefilter_refine2_h121_4_sg16(motionGuide + (y0 - 4 + tyBegin + 0) * pitch, sx, lx);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int ty = tyBegin + k;
            const int4 h2 = rtgmc_search_prefilter_refine2_h121_4_sg16(motionGuide + (y0 - 4 + ty + 1) * pitch, sx, lx);
            const uint smU = as_uint(convert_uchar4((h0 + (h1 << 1) + h2 + (int4)8) >> (int4)4));
            const uint smL = intel_sub_group_shuffle_up(0u, smU, 1u);
            const uint smR = intel_sub_group_shuffle_down(smU, 0u, 1u);
            if (lx >= 1 && lx <= 14) {
                const float4 pL = convert_float4(as_uchar4(smL));
                const float4 pC = convert_float4(as_uchar4(smU));
                const float4 pR = convert_float4(as_uchar4(smR));
                const float4 val =
                    (float4)(pL.x, pL.y, pL.z, pL.w) * RTGMC_SEARCH_REFINE2_GAUSS_W4 +
                    (float4)(pL.y, pL.z, pL.w, pC.x) * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                    (float4)(pL.z, pL.w, pC.x, pC.y) * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                    (float4)(pL.w, pC.x, pC.y, pC.z) * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                    (float4)(pC.x, pC.y, pC.z, pC.w) * RTGMC_SEARCH_REFINE2_GAUSS_W0 +
                    (float4)(pC.y, pC.z, pC.w, pR.x) * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                    (float4)(pC.z, pC.w, pR.x, pR.y) * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                    (float4)(pC.w, pR.x, pR.y, pR.z) * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                    (float4)(pR.x, pR.y, pR.z, pR.w) * RTGMC_SEARCH_REFINE2_GAUSS_W4;
                gaussHTile[ty][lx - 1] = val;
            }
            h0 = h1;
            h1 = h2;
        }
    } else {
        const int sxBase = x0 - 4 + lx * 4;
        __attribute__((opencl_unroll_hint(1)))
        for (int k = 0; k < 4; k++) {
            const int ty = tyBegin + k;
            const int sy = clamp(y0 - 4 + ty, 0, height - 1);
            const uchar4 sm = (uchar4)(
                (uchar)rtgmc_search_prefilter_search_smoothed3x3_value(motionGuide, pitch, width, height, clamp(sxBase + 0, 0, width - 1), sy),
                (uchar)rtgmc_search_prefilter_search_smoothed3x3_value(motionGuide, pitch, width, height, clamp(sxBase + 1, 0, width - 1), sy),
                (uchar)rtgmc_search_prefilter_search_smoothed3x3_value(motionGuide, pitch, width, height, clamp(sxBase + 2, 0, width - 1), sy),
                (uchar)rtgmc_search_prefilter_search_smoothed3x3_value(motionGuide, pitch, width, height, clamp(sxBase + 3, 0, width - 1), sy));
            const uint smU = as_uint(sm);
            const uint smL = intel_sub_group_shuffle_up(0u, smU, 1u);
            const uint smR = intel_sub_group_shuffle_down(smU, 0u, 1u);
            if (lx >= 1 && lx <= 14) {
                const float4 pL = convert_float4(as_uchar4(smL));
                const float4 pC = convert_float4(as_uchar4(smU));
                const float4 pR = convert_float4(as_uchar4(smR));
                const float4 val =
                    (float4)(pL.x, pL.y, pL.z, pL.w) * RTGMC_SEARCH_REFINE2_GAUSS_W4 +
                    (float4)(pL.y, pL.z, pL.w, pC.x) * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                    (float4)(pL.z, pL.w, pC.x, pC.y) * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                    (float4)(pL.w, pC.x, pC.y, pC.z) * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                    (float4)(pC.x, pC.y, pC.z, pC.w) * RTGMC_SEARCH_REFINE2_GAUSS_W0 +
                    (float4)(pC.y, pC.z, pC.w, pR.x) * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                    (float4)(pC.z, pC.w, pR.x, pR.y) * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                    (float4)(pC.w, pR.x, pR.y, pR.z) * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                    (float4)(pR.x, pR.y, pR.z, pR.w) * RTGMC_SEARCH_REFINE2_GAUSS_W4;
                gaussHTile[ty][lx - 1] = val;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lx >= 14) {
        return;
    }
    const int x = x0 + lx * 4;
    if (x >= width) {
        return;
    }
    const int iyBase = ly * 3;
    float4 g0 = gaussHTile[iyBase + 0][lx];
    float4 g1 = gaussHTile[iyBase + 1][lx];
    float4 g2 = gaussHTile[iyBase + 2][lx];
    float4 g3 = gaussHTile[iyBase + 3][lx];
    float4 g4 = gaussHTile[iyBase + 4][lx];
    float4 g5 = gaussHTile[iyBase + 5][lx];
    float4 g6 = gaussHTile[iyBase + 6][lx];
    float4 g7 = gaussHTile[iyBase + 7][lx];
    const int aligned4 = (x + 3 < width) && ((pitch & 3) == 0);
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        const int iy = iyBase + k;
        const int y = y0 + iy;
        const float4 g8 = gaussHTile[iy + 8][lx];
        if (y < height) {
            const float4 blur =
                g0 * RTGMC_SEARCH_REFINE2_GAUSS_W4 +
                g1 * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                g2 * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                g3 * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                g4 * RTGMC_SEARCH_REFINE2_GAUSS_W0 +
                g5 * RTGMC_SEARCH_REFINE2_GAUSS_W1 +
                g6 * RTGMC_SEARCH_REFINE2_GAUSS_W2 +
                g7 * RTGMC_SEARCH_REFINE2_GAUSS_W3 +
                g8 * RTGMC_SEARCH_REFINE2_GAUSS_W4;
            const int4 sg = convert_int4(clamp(blur, (float4)0.0f, (float4)255.0f) + (float4)0.5f);
            if (aligned4) {
                const int4 mg = convert_int4(as_uchar4(*(const __global uint *)(motionGuide + y * pitch + x)));
                const int4 blended = clamp(convert_int4_rte(mix(convert_float4(sg), convert_float4(mg), (float4)0.10f)), (int4)0, (int4)255);
                const int4 out = rtgmc_search_prefilter_to_full_range4(blended, fullRangeMode);
                *((__global uint *)(dst + y * pitch + x)) = as_uint(convert_uchar4(out));
            } else {
                const int sgArr[4] = { sg.x, sg.y, sg.z, sg.w };
                for (int c = 0; c < 4 && x + c < width; c++) {
                    const int mg = (int)motionGuide[y * pitch + x + c];
                    const int v = rtgmc_search_prefilter_to_full_range(
                        rtgmc_search_prefilter_motion_guide_blend_value(sgArr[c], mg), fullRangeMode);
                    dst[y * pitch + x + c] = (uchar)clamp(v, 0, 255);
                }
            }
        }
        g0 = g1; g1 = g2; g2 = g3; g3 = g4; g4 = g5; g5 = g6; g6 = g7; g7 = g8;
    }
}
#endif
#endif

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_softened_search_blend(
    __global const uchar *spatialGuide,
    __global const uchar *motionGuide,
    __global uchar *dst,
    const int pitch,
    const int width,
    const int height,
    const int fullRangeMode) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const int spatialGuideValue = rtgmc_search_prefilter_pixel_load(spatialGuide, pitch, width, height, x, y);
    const int motionGuideValue = rtgmc_search_prefilter_pixel_load(motionGuide, pitch, width, height, x, y);
    int value = rtgmc_search_prefilter_motion_guide_blend_value(spatialGuideValue, motionGuideValue);
    value = rtgmc_search_prefilter_to_full_range(value, fullRangeMode);
    rtgmc_search_prefilter_pixel_store(dst, pitch, x, y, value);
}

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_softened_search_blend_stabilized(
    __global const uchar *spatialGuide,
    __global const uchar *motionGuide,
    __global const uchar *fieldGuide,
    __global uchar *dst,
    const int pitch,
    const int width,
    const int height,
    const int fullRangeMode) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const int spatialGuideValue = rtgmc_search_prefilter_pixel_load(spatialGuide, pitch, width, height, x, y);
    const int motionGuideValue = rtgmc_search_prefilter_pixel_load(motionGuide, pitch, width, height, x, y);
    const int fieldGuideValue = rtgmc_search_prefilter_pixel_load(fieldGuide, pitch, width, height, x, y);
    int value = rtgmc_search_prefilter_motion_guide_blend_stabilized_value(spatialGuideValue, motionGuideValue, fieldGuideValue);
    value = rtgmc_search_prefilter_to_full_range(value, fullRangeMode);
    rtgmc_search_prefilter_pixel_store(dst, pitch, x, y, value);
}

__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_stabilized_search(
    __global const uchar *motionGuide,
    __global const uchar *fieldGuide,
    __global const uchar *spatialGuide,
    __global uchar *dst,
    const int pitch,
    const int width,
    const int height,
    const int fullRangeMode) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const int motionGuideValue = rtgmc_search_prefilter_pixel_load(motionGuide, pitch, width, height, x, y);
    const int fieldGuideValue = rtgmc_search_prefilter_pixel_load(fieldGuide, pitch, width, height, x, y);
    const int spatialGuideValue = rtgmc_search_prefilter_pixel_load(spatialGuide, pitch, width, height, x, y);
    int value = rtgmc_search_prefilter_motion_guide_stabilize_value(motionGuideValue, fieldGuideValue, spatialGuideValue);
    value = rtgmc_search_prefilter_to_full_range(value, fullRangeMode);
    rtgmc_search_prefilter_pixel_store(dst, pitch, x, y, value);
}

// search_refine=1 段階実行用: half_resolution_search_value と同一の係数・丸め手順で
// 半解像度smoothed planeからフル解像度へ戻し、fullRangeModeも同時に適用する。
__attribute__((reqd_work_group_size(rtgmc_search_prefilter_block_x, rtgmc_search_prefilter_block_y, 1)))
__kernel void kernel_rtgmc_search_prefilter_half_resolution_upsample(
    __global const uchar *smoothed,
    const int smoothedPitch,
    __global uchar *dst,
    const int dstPitch,
    const int width,
    const int height,
    const int fullRangeMode) {
    const int px = (int)get_global_id(0);
    const int py = (int)get_global_id(1);
    if (px >= width || py >= height) {
        return;
    }
    const int halfWidth = max(width >> 1, 1);
    const int halfHeight = max(height >> 1, 1);
    const int filterSize = 2;
    const float filterSupport = 1.0f;
    const float posY = -0.25f + 0.5f * (float)py;
    int endY = (int)(posY + filterSupport);
    endY = min(endY, halfHeight - 1);
    int startY = max(endY - filterSize + 1, 0);
    const float okPosY = clamp(posY, 0.0f, (float)(halfHeight - 1));

    float totalY = 0.0f;
    float coeffY[2];
    for (int iy = 0; iy < filterSize; iy++) {
        const float d = fabs((float)(startY + iy) - okPosY);
        coeffY[iy] = (d < 1.0f) ? (1.0f - d) : 0.0f;
        totalY += coeffY[iy];
    }
    totalY = (totalY == 0.0f) ? 1.0f : totalY;

    const float posX = -0.25f + 0.5f * (float)px;
    int endX = (int)(posX + filterSupport);
    endX = min(endX, halfWidth - 1);
    int startX = max(endX - filterSize + 1, 0);
    const float okPosX = clamp(posX, 0.0f, (float)(halfWidth - 1));

    float totalX = 0.0f;
    float coeffX[2];
    for (int ix = 0; ix < filterSize; ix++) {
        const float d = fabs((float)(startX + ix) - okPosX);
        coeffX[ix] = (d < 1.0f) ? (1.0f - d) : 0.0f;
        totalX += coeffX[ix];
    }
    totalX = (totalX == 0.0f) ? 1.0f : totalX;

    float sumY = 0.5f;
    for (int iy = 0; iy < filterSize; iy++) {
        float sumX = 0.5f;
        for (int ix = 0; ix < filterSize; ix++) {
            const int sample = rtgmc_search_prefilter_pixel_load(
                smoothed, smoothedPitch, halfWidth, halfHeight,
                clamp(startX + ix, 0, halfWidth - 1),
                clamp(startY + iy, 0, halfHeight - 1));
            sumX += (coeffX[ix] / totalX) * (float)sample;
        }
        const int rowValue = clamp((int)sumX, 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX);
        sumY += (coeffY[iy] / totalY) * (float)rowValue;
    }
    const int value = rtgmc_search_prefilter_to_full_range(
        clamp((int)sumY, 0, RTGMC_SEARCH_PREFILTER_PIXEL_MAX),
        fullRangeMode);
    rtgmc_search_prefilter_pixel_store(dst, dstPitch, px, py, value);
}
