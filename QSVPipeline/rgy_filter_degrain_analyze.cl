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

#ifndef DEGRAIN_TV_RANGE
#define DEGRAIN_TV_RANGE 0
#endif

static inline int degrain_analysis_luma_to_full_range(const int value) {
#if DEGRAIN_TV_RANGE
#if DEGRAIN_PIXEL_MAX <= 255
    const int converted = ((value - 16) * DEGRAIN_PIXEL_MAX + (219 >> 1)) / 219;
#else
    const int limitedScale = max((DEGRAIN_PIXEL_MAX + 1) >> 8, 1);
    const int limitedOffset = 16 * limitedScale;
    const int limitedRange = 219 * limitedScale;
    const int delta = value - limitedOffset;
    const int converted = delta + (delta * (DEGRAIN_PIXEL_MAX - limitedRange) + (limitedRange >> 1)) / limitedRange;
#endif
    return clamp(converted, 0, DEGRAIN_PIXEL_MAX);
#else
    return value;
#endif
}

__kernel void kernel_degrain_downsample_luma2x(
    __global const uchar *src,
    const int src_pitch,
    __global uchar *dst,
    const int dst_pitch,
    const int src_width,
    const int src_height,
    const int dst_width,
    const int dst_height) {
    // 4-tap 対称フィルタによる 2x ダウンサンプル。重み (1,3,3,1) を縦横独立に適用し、
    // 合計 (1+3+3+1)^2 = 64 で正規化する。SLM・barrierを使わず1スレッドで横4出力画素を
    // 4-byte整列ロード(行あたり4 uint)で処理し、L1キャッシュ効率を最大化する。
    const int x = (int)get_global_id(0) * 4;
    const int y = (int)get_global_id(1);
    if (x >= dst_width || y >= dst_height) {
        return;
    }

    const int sx = x * 2;
    const int sy = y * 2;
#if DEGRAIN_PIXEL_MAX <= 255
    if (x + 3 < dst_width && sx >= 4 && sx + 11 < src_width && sy >= 1 && sy + 2 < src_height
        && ((src_pitch | dst_pitch) & 3) == 0) {
        const int wBase = sx >> 2;
        const int wy[4] = { 1, 3, 3, 1 };
        int4 sum4 = (int4)0;
        #pragma unroll
        for (int ky = 0; ky < 4; ++ky) {
            const __global uint *row4 = (const __global uint *)(src + (sy + ky - 1) * src_pitch);
            const uchar4 u0 = as_uchar4(row4[wBase - 1]);
            const uchar4 u1 = as_uchar4(row4[wBase + 0]);
            const uchar4 u2 = as_uchar4(row4[wBase + 1]);
            const uchar4 u3 = as_uchar4(row4[wBase + 2]);
            const int4 h = (int4)(
                (int)u0.w + 3 * ((int)u1.x + (int)u1.y) + (int)u1.z,
                (int)u1.y + 3 * ((int)u1.z + (int)u1.w) + (int)u2.x,
                (int)u1.w + 3 * ((int)u2.x + (int)u2.y) + (int)u2.z,
                (int)u2.y + 3 * ((int)u2.z + (int)u2.w) + (int)u3.x);
            sum4 += h * wy[ky];
        }
        const uchar4 out4 = convert_uchar4(clamp((sum4 + 32) >> 6, (int4)0, (int4)DEGRAIN_PIXEL_MAX));
        ((__global uint *)(dst + y * dst_pitch))[x >> 2] = as_uint(out4);
        return;
    }
#endif

    const int wx[4] = { 1, 3, 3, 1 };
    const int wy[4] = { 1, 3, 3, 1 };
    for (int i = 0; i < 4 && x + i < dst_width; ++i) {
        const int sx_i = (x + i) * 2;
        int sum = 0;
        for (int ky = 0; ky < 4; ++ky) {
            const int py = sy + ky - 1;
            for (int kx = 0; kx < 4; ++kx) {
                const int px = sx_i + kx - 1;
                const int pix = degrain_pixel_load(src, src_pitch, src_width, src_height, px, py);
                sum += pix * wy[ky] * wx[kx];
            }
        }
        *(__global TypePixel *)(dst + y * dst_pitch + (x + i) * (int)sizeof(TypePixel)) = degrain_clamp_pixel((sum + 32) >> 6);
    }
}

#ifndef DEGRAIN_TR0
#define DEGRAIN_TR0 -1
#endif

#ifndef DEGRAIN_SEARCH_REFINE
#define DEGRAIN_SEARCH_REFINE -1
#endif

#ifndef DEGRAIN_REP0
#define DEGRAIN_REP0 -1
#endif

static inline int degrain_temporal_smooth_value(
    __global const uchar *srcPrev2,
    const int srcPrev2Pitch,
    __global const uchar *srcPrev,
    const int srcPrevPitch,
    __global const uchar *srcCur,
    const int srcCurPitch,
    __global const uchar *srcNext,
    const int srcNextPitch,
    __global const uchar *srcNext2,
    const int srcNext2Pitch,
    const int srcWidth,
    const int srcHeight,
    const int px,
    const int py,
    const int smoothRadius) {
    int value = degrain_pixel_load(srcCur, srcCurPitch, srcWidth, srcHeight, px, py);
#if DEGRAIN_TR0 >= 2
    const int sum =
        degrain_pixel_load(srcPrev2, srcPrev2Pitch, srcWidth, srcHeight, px, py)
      + 4 * degrain_pixel_load(srcPrev, srcPrevPitch, srcWidth, srcHeight, px, py)
      + 6 * value
      + 4 * degrain_pixel_load(srcNext, srcNextPitch, srcWidth, srcHeight, px, py)
      + degrain_pixel_load(srcNext2, srcNext2Pitch, srcWidth, srcHeight, px, py);
    value = (sum + 8) >> 4;
#elif DEGRAIN_TR0 >= 1
    const int sum =
        degrain_pixel_load(srcPrev, srcPrevPitch, srcWidth, srcHeight, px, py)
      + 2 * value
      + degrain_pixel_load(srcNext, srcNextPitch, srcWidth, srcHeight, px, py);
    value = (sum + 2) >> 2;
#elif DEGRAIN_TR0 == 0
    (void)smoothRadius;
#else
    if (smoothRadius >= 2) {
        const int sum =
            degrain_pixel_load(srcPrev2, srcPrev2Pitch, srcWidth, srcHeight, px, py)
          + 4 * degrain_pixel_load(srcPrev, srcPrevPitch, srcWidth, srcHeight, px, py)
          + 6 * value
          + 4 * degrain_pixel_load(srcNext, srcNextPitch, srcWidth, srcHeight, px, py)
          + degrain_pixel_load(srcNext2, srcNext2Pitch, srcWidth, srcHeight, px, py);
        value = (sum + 8) >> 4;
    } else if (smoothRadius >= 1) {
        const int sum =
            degrain_pixel_load(srcPrev, srcPrevPitch, srcWidth, srcHeight, px, py)
          + 2 * value
          + degrain_pixel_load(srcNext, srcNextPitch, srcWidth, srcHeight, px, py);
        value = (sum + 2) >> 2;
    }
#endif
    return value;
}

static inline int degrain_search_refine1_value(
    __global const uchar *srcPrev2,
    const int srcPrev2Pitch,
    __global const uchar *srcPrev,
    const int srcPrevPitch,
    __global const uchar *srcCur,
    const int srcCurPitch,
    __global const uchar *srcNext,
    const int srcNextPitch,
    __global const uchar *srcNext2,
    const int srcNext2Pitch,
    const int srcWidth,
    const int srcHeight,
    const int px,
    const int py,
    const int smoothRadius) {
    const int p00 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px - 1, py - 1, smoothRadius);
    const int p10 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px,     py - 1, smoothRadius);
    const int p20 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px + 1, py - 1, smoothRadius);
    const int p01 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px - 1, py,     smoothRadius);
    const int p11 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px,     py,     smoothRadius);
    const int p21 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px + 1, py,     smoothRadius);
    const int p02 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px - 1, py + 1, smoothRadius);
    const int p12 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px,     py + 1, smoothRadius);
    const int p22 = degrain_temporal_smooth_value(srcPrev2, srcPrev2Pitch, srcPrev, srcPrevPitch, srcCur, srcCurPitch, srcNext, srcNextPitch, srcNext2, srcNext2Pitch, srcWidth, srcHeight, px + 1, py + 1, smoothRadius);
    const int blur = degrain_blur3x3_weighted(p00, p10, p20, p01, p11, p21, p02, p12, p22);
    const int edgeSoft = degrain_edge_soften_cross(p01, p10, p11, p12, p21);
    return degrain_search_refine1_blend(p11, blur, edgeSoft, p01, p10, p21, p12);
}

static inline int degrain_analysis_prefilter_value(
    __global const uchar *srcPrev2,
    const int srcPrev2Pitch,
    __global const uchar *srcPrev,
    const int srcPrevPitch,
    __global const uchar *srcCur,
    const int srcCurPitch,
    __global const uchar *srcNext,
    const int srcNextPitch,
    __global const uchar *srcNext2,
    const int srcNext2Pitch,
    const int srcWidth,
    const int srcHeight,
    const int px,
    const int py,
    const int smoothRadius,
    const int search_refine) {
#if DEGRAIN_SEARCH_REFINE >= 1
    return degrain_search_refine1_value(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py, smoothRadius);
#elif DEGRAIN_SEARCH_REFINE == 0
    (void)search_refine;
    return degrain_temporal_smooth_value(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py, smoothRadius);
#else
    int value = degrain_temporal_smooth_value(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py, smoothRadius);
    if (search_refine >= 1) {
        value = degrain_search_refine1_value(
            srcPrev2, srcPrev2Pitch,
            srcPrev, srcPrevPitch,
            srcCur, srcCurPitch,
            srcNext, srcNextPitch,
            srcNext2, srcNext2Pitch,
            srcWidth, srcHeight,
            px, py, smoothRadius);
    }
    return value;
#endif
}

static inline int degrain_rep0_repair_value(
    __global const uchar *srcPrev2,
    const int srcPrev2Pitch,
    __global const uchar *srcPrev,
    const int srcPrevPitch,
    __global const uchar *srcCur,
    const int srcCurPitch,
    __global const uchar *srcNext,
    const int srcNextPitch,
    __global const uchar *srcNext2,
    const int srcNext2Pitch,
    const int srcWidth,
    const int srcHeight,
    const int px,
    const int py,
    const int smoothRadius,
    const int search_refine) {
    const int p0 = degrain_analysis_prefilter_value(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py, smoothRadius, search_refine);
    const int p1u = degrain_analysis_prefilter_value(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py - 1, smoothRadius, search_refine);
    const int p1d = degrain_analysis_prefilter_value(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py + 1, smoothRadius, search_refine);
    const int p2u = degrain_analysis_prefilter_value(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py - 2, smoothRadius, search_refine);
    const int p2d = degrain_analysis_prefilter_value(
        srcPrev2, srcPrev2Pitch,
        srcPrev, srcPrevPitch,
        srcCur, srcCurPitch,
        srcNext, srcNextPitch,
        srcNext2, srcNext2Pitch,
        srcWidth, srcHeight,
        px, py + 2, smoothRadius, search_refine);

    const int vertAvg = (p1u + p1d + 1) >> 1;
    const int nearDiff = abs(p1u - p1d);
    const int farDiff = abs(p2u - p2d);
    const int centerDiff = abs(p0 - vertAvg);
    const int flatness = nearDiff + (farDiff >> 1);
    const int threshold = max(flatness + max(DEGRAIN_PIXEL_MAX / 64, 1), max(DEGRAIN_PIXEL_MAX / 32, 1));
    if (centerDiff <= threshold) {
        return p0;
    }

    const int repair = (p0 + 3 * vertAvg + 2) >> 2;
    const int lo = min(min(p1u, p1d), min(p2u, p2d));
    const int hi = max(max(p1u, p1d), max(p2u, p2d));
    return clamp(repair, lo, hi);
}

__kernel void kernel_degrain_temporal_smooth_luma(
    __global const uchar *prev2,
    __global const uchar *prev,
    __global const uchar *cur,
    __global const uchar *next,
    __global const uchar *next2,
    const int src_pitch,
    __global uchar *dst,
    const int dst_pitch,
    const int width,
    const int height,
    const int tr0,
    const int search_refine,
    const int rep0) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
#if DEGRAIN_SEARCH_REFINE == 0 && DEGRAIN_REP0 == 0
    if (x >= width || y >= height) {
        return;
    }
    const int analysisValue = degrain_temporal_smooth_value(
        prev2, src_pitch, prev, src_pitch, cur, src_pitch,
        next, src_pitch, next2, src_pitch, width, height, x, y, tr0);
#else
    // 仮想座標のまま各段を評価する。先に座標を丸めると端のrefine/repairが変わる。
    enum { tileWidth = 16, tileHeight = 16,
#if DEGRAIN_REP0 == 0
        repairHalo = 0,
#else
        repairHalo = 2,
#endif
        prefilterHeight = tileHeight + 2 * repairHalo };
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int originX = (int)get_group_id(0) * tileWidth;
    const int originY = (int)get_group_id(1) * tileHeight;
    const int localIndex = ly * tileWidth + lx;
#if DEGRAIN_SEARCH_REFINE >= 1
    const int refineEnabled = 1;
#elif DEGRAIN_SEARCH_REFINE == 0
    const int refineEnabled = 0;
#else
    const int refineEnabled = search_refine >= 1;
#endif
#if DEGRAIN_SEARCH_REFINE != 0
    enum { temporalWidth = tileWidth + 2, temporalHeight = prefilterHeight + 2 };
    __local int temporal[temporalHeight][temporalWidth];
    for (int i = localIndex; i < temporalWidth * temporalHeight; i += tileWidth * tileHeight) {
        const int tx = i % temporalWidth;
        const int ty = i / temporalWidth;
        temporal[ty][tx] = degrain_temporal_smooth_value(
            prev2, src_pitch, prev, src_pitch, cur, src_pitch,
            next, src_pitch, next2, src_pitch, width, height,
            originX + tx - 1, originY + ty - repairHalo - 1, tr0);
    }
    // 範囲外のwork-itemもhaloの生成と同期に参加させる。
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
#if DEGRAIN_REP0 != 0
    __local int prefilter[prefilterHeight][tileWidth];
#endif
    int analysisValue = 0;
    for (int i = localIndex; i < tileWidth * prefilterHeight; i += tileWidth * tileHeight) {
        const int px = i % tileWidth;
        const int py = i / tileWidth;
        int value;
#if DEGRAIN_SEARCH_REFINE != 0
        const int p11 = temporal[py + 1][px + 1];
        value = p11;
        if (refineEnabled) {
            const int p00 = temporal[py][px];
            const int p10 = temporal[py][px + 1];
            const int p20 = temporal[py][px + 2];
            const int p01 = temporal[py + 1][px];
            const int p21 = temporal[py + 1][px + 2];
            const int p02 = temporal[py + 2][px];
            const int p12 = temporal[py + 2][px + 1];
            const int p22 = temporal[py + 2][px + 2];
            const int blur = degrain_blur3x3_weighted(p00, p10, p20, p01, p11, p21, p02, p12, p22);
            const int edgeSoft = degrain_edge_soften_cross(p01, p10, p11, p12, p21);
            value = degrain_search_refine1_blend(p11, blur, edgeSoft, p01, p10, p21, p12);
        }
#else
        value = degrain_temporal_smooth_value(
            prev2, src_pitch, prev, src_pitch, cur, src_pitch,
            next, src_pitch, next2, src_pitch, width, height,
            originX + px, originY + py - repairHalo, tr0);
#endif
#if DEGRAIN_REP0 != 0
        prefilter[py][px] = value;
#else
        analysisValue = value;
#endif
    }
#if DEGRAIN_REP0 != 0
    barrier(CLK_LOCAL_MEM_FENCE);
    analysisValue = prefilter[ly + repairHalo][lx];
#if DEGRAIN_REP0 >= 1
    const int repairEnabled = 1;
#else
    const int repairEnabled = rep0 >= 1;
#endif
    if (repairEnabled) {
        const int p0 = analysisValue;
        const int p1u = prefilter[ly + 1][lx];
        const int p1d = prefilter[ly + 3][lx];
        const int p2u = prefilter[ly][lx];
        const int p2d = prefilter[ly + 4][lx];
        const int vertAvg = (p1u + p1d + 1) >> 1;
        const int nearDiff = abs(p1u - p1d);
        const int farDiff = abs(p2u - p2d);
        const int centerDiff = abs(p0 - vertAvg);
        const int flatness = nearDiff + (farDiff >> 1);
        const int threshold = max(flatness + max(DEGRAIN_PIXEL_MAX / 64, 1), max(DEGRAIN_PIXEL_MAX / 32, 1));
        if (centerDiff > threshold) {
            const int repair = (p0 + 3 * vertAvg + 2) >> 2;
            const int lo = min(min(p1u, p1d), min(p2u, p2d));
            const int hi = max(max(p1u, p1d), max(p2u, p2d));
            analysisValue = clamp(repair, lo, hi);
        }
    }
#endif
    if (x >= width || y >= height) {
        return;
    }
#endif
    *(__global TypePixel *)(dst + y * dst_pitch + x * (int)sizeof(TypePixel)) =
        degrain_clamp_pixel(degrain_analysis_luma_to_full_range(analysisValue));
}

#if DEGRAIN_PIXEL_MAX <= 255
#ifdef DEGRAIN_TEMPORAL_SHUFFLE16
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

static inline void degrain_temporal_smooth_luma_u4_load_row(
    __global const uchar *prev,
    __global const uchar *cur,
    __global const uchar *next,
    const int src_pitch,
    const int width,
    const int height,
    const int safeX,
    const int lx,
    const int ry,
    __private int outRow[6]) {
    const int cy = clamp(ry, 0, height - 1);
    const int rowOff = cy * src_pitch;
    const uchar4 p = as_uchar4(*(const __global uint *)(prev + rowOff + safeX));
    const uchar4 c = as_uchar4(*(const __global uint *)(cur  + rowOff + safeX));
    const uchar4 n = as_uchar4(*(const __global uint *)(next + rowOff + safeX));
    const short4 t = (convert_short4(p) + (short4)2 * convert_short4(c) + convert_short4(n) + (short4)2) >> (short4)2;
#ifdef DEGRAIN_TEMPORAL_SHUFFLE16
    int tL = intel_sub_group_shuffle_up((int)t.w, (int)t.w, 1);
    if (lx == 0) {
        const int xL = max(safeX - 1, 0);
        tL = ((int)prev[rowOff + xL] + 2 * (int)cur[rowOff + xL] + (int)next[rowOff + xL] + 2) >> 2;
    }
    int tR = intel_sub_group_shuffle_down((int)t.x, (int)t.x, 1);
    if (lx == 15 || safeX + 4 >= width) {
        const int xR = min(safeX + 4, width - 1);
        tR = ((int)prev[rowOff + xR] + 2 * (int)cur[rowOff + xR] + (int)next[rowOff + xR] + 2) >> 2;
    }
#else
    const int xL = max(safeX - 1, 0);
    const int xR = min(safeX + 4, width - 1);
    const int tL = ((int)prev[rowOff + xL] + 2 * (int)cur[rowOff + xL] + (int)next[rowOff + xL] + 2) >> 2;
    const int tR = ((int)prev[rowOff + xR] + 2 * (int)cur[rowOff + xR] + (int)next[rowOff + xR] + 2) >> 2;
#endif
    outRow[0] = tL;
    outRow[1] = (int)t.x;
    outRow[2] = (int)t.y;
    outRow[3] = (int)t.z;
    outRow[4] = (int)t.w;
    outRow[5] = tR;
}

// 8bit / tr0=1 / search_refine>=1 / rep0=0 専用高速経路。
// 1スレッドが横4画素×縦4行(計16出力画素)を3行レジスタスライディングウィンドウで処理し、
// 横境界1画素はsubgroup shuffleで隣接レーンから受け渡すことでSLM・barrierを完全に撤去する。
__attribute__((reqd_work_group_size(16, 8, 1)))
#ifdef DEGRAIN_TEMPORAL_SHUFFLE16
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void kernel_degrain_temporal_smooth_luma_u4(
    __global const uchar *prev,
    __global const uchar *cur,
    __global const uchar *next,
    const int src_pitch,
    __global uchar *dst,
    const int dst_pitch,
    const int width,
    const int height) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int lx = (int)get_local_id(0);
    const int x = gx * 4;
    const int y0 = gy * 4;
    const int validX = (x < width);
    const int safeX = min(x, width - 4);

    int r0[6], r1[6], r2[6];
    degrain_temporal_smooth_luma_u4_load_row(prev, cur, next, src_pitch, width, height, safeX, lx, y0 - 1, r0);
    degrain_temporal_smooth_luma_u4_load_row(prev, cur, next, src_pitch, width, height, safeX, lx, y0 + 0, r1);
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        degrain_temporal_smooth_luma_u4_load_row(prev, cur, next, src_pitch, width, height, safeX, lx, y0 + r + 1, r2);
        if (validX && (y0 + r) < height) {
            uchar outPix[4];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int blur = degrain_blur3x3_weighted(
                    r0[k], r0[k + 1], r0[k + 2],
                    r1[k], r1[k + 1], r1[k + 2],
                    r2[k], r2[k + 1], r2[k + 2]);
                const int edgeSoft = degrain_edge_soften_cross(
                    r1[k], r0[k + 1], r1[k + 1], r2[k + 1], r1[k + 2]);
                const int val = degrain_search_refine1_blend(
                    r1[k + 1], blur, edgeSoft, r1[k], r0[k + 1], r1[k + 2], r2[k + 1]);
                outPix[k] = degrain_clamp_pixel(degrain_analysis_luma_to_full_range(val));
            }
            *( __global uint *)(dst + (y0 + r) * dst_pitch + x) =
                as_uint((uchar4)(outPix[0], outPix[1], outPix[2], outPix[3]));
        }
        #pragma unroll
        for (int k = 0; k < 6; k++) {
            r0[k] = r1[k];
            r1[k] = r2[k];
        }
    }
}
#endif

__kernel void kernel_degrain_clear_analysis(
    __global degrain_mv_t *mv,
    __global degrain_sad_t *sad,
    const int count) {
    const int idx = (int)get_global_id(0);
    if (idx >= count) {
        return;
    }

    mv[idx].dx = 0;
    mv[idx].dy = 0;
    mv[idx].sad = 0;
    mv[idx].refdir = 0;
    mv[idx].flags = 0;
    mv[idx].reserved = 0;

    sad[idx].sad = 0;
    sad[idx].srcAvg = 0;
    sad[idx].refAvg = 0;
    sad[idx].reserved = 0;
}
