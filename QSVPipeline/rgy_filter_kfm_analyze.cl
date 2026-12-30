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

#ifndef KFM_ANALYZE_SUBGROUP
#define KFM_ANALYZE_SUBGROUP 0
#endif

#if KFM_ANALYZE_SUBGROUP == 2
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

#ifndef __has_builtin
#define __has_builtin(x) 0
#endif
#if bit_depth == 8 && defined(KFM_ANALYZE_AMD_SG) && (KFM_ANALYZE_AMD_SG == 32 || KFM_ANALYZE_AMD_SG == 64) \
    && (__has_builtin(__builtin_amdgcn_sad_u8) || defined(cl_amd_media_ops))
#define KFM_ANALYZE_AMD 1
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#if !__has_builtin(__builtin_amdgcn_sad_u8) && defined(cl_amd_media_ops)
#pragma OPENCL EXTENSION cl_amd_media_ops : enable
#endif
#endif

#define KFM_CAT_(a, b) a##b
#define KFM_CAT(a, b) KFM_CAT_(a, b)
#define Type16 KFM_CAT(Type, 16)

typedef struct {
    int move;
    int shima;
    int lshima;
} FMCount;

static inline int kfm_absdiff(const int a, const int b) {
    return convert_int(abs(a - b));
}

static inline int kfm_calc_combe(
    const int L0, const int L1, const int L2, const int L3,
    const int L4, const int L5, const int L6, const int L7) {
    const int diff8 = kfm_absdiff(L0, L7);
    const int diffT =
        kfm_absdiff(L0, L1) + kfm_absdiff(L1, L2) + kfm_absdiff(L2, L3) + kfm_absdiff(L3, L4) +
        kfm_absdiff(L4, L5) + kfm_absdiff(L5, L6) + kfm_absdiff(L6, L7) - diff8;
    const int diffE =
        kfm_absdiff(L0, L2) + kfm_absdiff(L2, L4) + kfm_absdiff(L4, L6) + kfm_absdiff(L6, L7) - diff8;
    const int diffO =
        kfm_absdiff(L0, L1) + kfm_absdiff(L1, L3) + kfm_absdiff(L3, L5) + kfm_absdiff(L5, L7) - diff8;
    return diffT - diffE - diffO;
}

static inline int kfm_calc_diff(
    const int L00, const int L10, const int L01, const int L11,
    const int L02, const int L12, const int L03, const int L13) {
    return kfm_absdiff(L00, L10) + kfm_absdiff(L01, L11) + kfm_absdiff(L02, L12) + kfm_absdiff(L03, L13);
}

static inline int kfm_clamp_u8(const int v) {
    return clamp(v, 0, 255);
}

static inline Type kfm_load_src(
    const __global Type *src,
    const int pitch,
    const int x,
    const int y,
    const int pixelStep,
    const int pixelOffset) {
    return src[x * pixelStep + pixelOffset + y * pitch];
}

#if bit_depth == 8
static inline short4 kfm_absdiff_s4(const short4 a, const short4 b) {
    return convert_short4(abs(a - b));
}

static inline short4 kfm_calc_combe_s4(
    const short4 L0, const short4 L1, const short4 L2, const short4 L3,
    const short4 L4, const short4 L5, const short4 L6, const short4 L7) {
    const short4 diff8 = kfm_absdiff_s4(L0, L7);
    const short4 diffT =
        kfm_absdiff_s4(L0, L1) + kfm_absdiff_s4(L1, L2) + kfm_absdiff_s4(L2, L3) + kfm_absdiff_s4(L3, L4) +
        kfm_absdiff_s4(L4, L5) + kfm_absdiff_s4(L5, L6) + kfm_absdiff_s4(L6, L7) - diff8;
    const short4 diffE =
        kfm_absdiff_s4(L0, L2) + kfm_absdiff_s4(L2, L4) + kfm_absdiff_s4(L4, L6) + kfm_absdiff_s4(L6, L7) - diff8;
    const short4 diffO =
        kfm_absdiff_s4(L0, L1) + kfm_absdiff_s4(L1, L3) + kfm_absdiff_s4(L3, L5) + kfm_absdiff_s4(L5, L7) - diff8;
    return diffT - diffE - diffO;
}

static inline int kfm_hsum_s4(const short4 v) {
    return (int)v.x + (int)v.y + (int)v.z + (int)v.w;
}

// 8bit 4x8列(col4, by)の (combe0, move0, combe1, move1) 部分和を計算する。
// same と mixed の共通の偶数/奇数行間差分を再利用し、diff8減算も+diff8の1回に整理する。
static inline short4 kfm_analyze_col4_8bit(
    const __global uchar4 *f0_4,
    const __global uchar4 *f1_4,
    const int pitch4,
    const int parity,
    const int col4,
    const int by) {
    const int yBase = by * 4;
    const short4 a0 = convert_short4(f0_4[col4 + (yBase + 0) * pitch4]);
    const short4 a1 = convert_short4(f0_4[col4 + (yBase + 1) * pitch4]);
    const short4 a2 = convert_short4(f0_4[col4 + (yBase + 2) * pitch4]);
    const short4 a3 = convert_short4(f0_4[col4 + (yBase + 3) * pitch4]);
    const short4 a4 = convert_short4(f0_4[col4 + (yBase + 4) * pitch4]);
    const short4 a5 = convert_short4(f0_4[col4 + (yBase + 5) * pitch4]);
    const short4 a6 = convert_short4(f0_4[col4 + (yBase + 6) * pitch4]);
    const short4 a7 = convert_short4(f0_4[col4 + (yBase + 7) * pitch4]);
    const short4 b0 = convert_short4(f1_4[col4 + (yBase + 0) * pitch4]);
    const short4 b1 = convert_short4(f1_4[col4 + (yBase + 1) * pitch4]);
    const short4 b2 = convert_short4(f1_4[col4 + (yBase + 2) * pitch4]);
    const short4 b3 = convert_short4(f1_4[col4 + (yBase + 3) * pitch4]);
    const short4 b4 = convert_short4(f1_4[col4 + (yBase + 4) * pitch4]);
    const short4 b5 = convert_short4(f1_4[col4 + (yBase + 5) * pitch4]);
    const short4 b6 = convert_short4(f1_4[col4 + (yBase + 6) * pitch4]);
    const short4 b7 = convert_short4(f1_4[col4 + (yBase + 7) * pitch4]);

    // same: diffT - diffE - diffO = (|0-1|+|1-2|+...+|6-7|) - (|0-2|+|2-4|+|4-6|+|6-7|) - (|0-1|+|1-3|+|3-5|+|5-7|) + |0-7|
    //     = |1-2|+|2-3|+|3-4|+|4-5|+|5-6| - (|0-2|+|2-4|+|4-6|) - (|1-3|+|3-5|+|5-7|) + |0-7|
    // (|0-1|と|6-7|はdiffTとdiffO/diffEで相殺され、3回の-diff8は+diff8に簡約される! 整数厳密一致)
    const short4 diffE_a = kfm_absdiff_s4(a0, a2) + kfm_absdiff_s4(a2, a4) + kfm_absdiff_s4(a4, a6);
    const short4 diffO_a = kfm_absdiff_s4(a1, a3) + kfm_absdiff_s4(a3, a5) + kfm_absdiff_s4(a5, a7);
    const short4 same =
        kfm_absdiff_s4(a1, a2) + kfm_absdiff_s4(a2, a3) + kfm_absdiff_s4(a3, a4) +
        kfm_absdiff_s4(a4, a5) + kfm_absdiff_s4(a5, a6) - diffE_a - diffO_a + kfm_absdiff_s4(a0, a7);
    short4 mixed;
    if (parity) {
        // mixed = combe(b0, a1, b2, a3, b4, a5, b6, a7): diffO_aを共有
        const short4 diffE_b = kfm_absdiff_s4(b0, b2) + kfm_absdiff_s4(b2, b4) + kfm_absdiff_s4(b4, b6);
        mixed = kfm_absdiff_s4(a1, b2) + kfm_absdiff_s4(b2, a3) + kfm_absdiff_s4(a3, b4) +
                kfm_absdiff_s4(b4, a5) + kfm_absdiff_s4(a5, b6) - diffE_b - diffO_a + kfm_absdiff_s4(b0, a7);
    } else {
        // mixed = combe(a0, b1, a2, b3, a4, b5, a6, b7): diffE_aを共有
        const short4 diffO_b = kfm_absdiff_s4(b1, b3) + kfm_absdiff_s4(b3, b5) + kfm_absdiff_s4(b5, b7);
        mixed = kfm_absdiff_s4(b1, a2) + kfm_absdiff_s4(a2, b3) + kfm_absdiff_s4(b3, a4) +
                kfm_absdiff_s4(a4, b5) + kfm_absdiff_s4(b5, a6) - diffE_a - diffO_b + kfm_absdiff_s4(a0, b7);
    }
    const short4 move0 = kfm_absdiff_s4(a0, b0) + kfm_absdiff_s4(a2, b2) + kfm_absdiff_s4(a4, b4) + kfm_absdiff_s4(a6, b6);
    const short4 move1 = kfm_absdiff_s4(a1, b1) + kfm_absdiff_s4(a3, b3) + kfm_absdiff_s4(a5, b5) + kfm_absdiff_s4(a7, b7);
    const short4 combe0 = parity ? same : mixed;
    const short4 combe1 = parity ? mixed : same;
    // 最大絶対値 6*255*4 = 6120 (2列加算でも12240) のため short4 に余裕で収まる。
    return (short4)((short)kfm_hsum_s4(combe0), (short)kfm_hsum_s4(move0), (short)kfm_hsum_s4(combe1), (short)kfm_hsum_s4(move1));
}
#endif

static inline uchar4 kfm_analyze_block(
    const __global uchar *src0,
    const __global uchar *src1,
    const int srcPitch,
    const int parity,
    const int pixelStep,
    const int pixelOffset,
    const int bx,
    const int by) {
    const int shift = bit_depth - 8 + 4;
    const int pitch = srcPitch / (int)sizeof(Type);
    const __global Type *f0 = (const __global Type *)src0;
    const __global Type *f1 = (const __global Type *)src1;
    const int xBase = bx * 4;
    const int yBase = by * 4;
    int4 totals = 0;
#if bit_depth == 8
    // pixelStep==1 かつ 4-byte 整列時は 4 列ずつ uchar4 で一括ロードし、
    // short4 の abs で Intel IGC の abs_diff(uchar4) 展開ペナルティを回避する。
    if (pixelStep == 1 && pixelOffset == 0 && (srcPitch & 3) == 0) {
        const int pitch4 = srcPitch >> 2;
        const __global uchar4 *f0_4 = (const __global uchar4 *)src0;
        const __global uchar4 *f1_4 = (const __global uchar4 *)src1;
        #pragma unroll
        for (int colHalf = 0; colHalf < 2; colHalf++) {
            const int col4 = bx + colHalf;
            const short4 a0 = convert_short4(f0_4[col4 + (yBase + 0) * pitch4]);
            const short4 a1 = convert_short4(f0_4[col4 + (yBase + 1) * pitch4]);
            const short4 a2 = convert_short4(f0_4[col4 + (yBase + 2) * pitch4]);
            const short4 a3 = convert_short4(f0_4[col4 + (yBase + 3) * pitch4]);
            const short4 a4 = convert_short4(f0_4[col4 + (yBase + 4) * pitch4]);
            const short4 a5 = convert_short4(f0_4[col4 + (yBase + 5) * pitch4]);
            const short4 a6 = convert_short4(f0_4[col4 + (yBase + 6) * pitch4]);
            const short4 a7 = convert_short4(f0_4[col4 + (yBase + 7) * pitch4]);
            const short4 b0 = convert_short4(f1_4[col4 + (yBase + 0) * pitch4]);
            const short4 b1 = convert_short4(f1_4[col4 + (yBase + 1) * pitch4]);
            const short4 b2 = convert_short4(f1_4[col4 + (yBase + 2) * pitch4]);
            const short4 b3 = convert_short4(f1_4[col4 + (yBase + 3) * pitch4]);
            const short4 b4 = convert_short4(f1_4[col4 + (yBase + 4) * pitch4]);
            const short4 b5 = convert_short4(f1_4[col4 + (yBase + 5) * pitch4]);
            const short4 b6 = convert_short4(f1_4[col4 + (yBase + 6) * pitch4]);
            const short4 b7 = convert_short4(f1_4[col4 + (yBase + 7) * pitch4]);
            const short4 same = kfm_calc_combe_s4(a0, a1, a2, a3, a4, a5, a6, a7);
            const short4 mixed = parity
                ? kfm_calc_combe_s4(b0, a1, b2, a3, b4, a5, b6, a7)
                : kfm_calc_combe_s4(a0, b1, a2, b3, a4, b5, a6, b7);
            const short4 move0 = kfm_absdiff_s4(a0, b0) + kfm_absdiff_s4(a2, b2) + kfm_absdiff_s4(a4, b4) + kfm_absdiff_s4(a6, b6);
            const short4 move1 = kfm_absdiff_s4(a1, b1) + kfm_absdiff_s4(a3, b3) + kfm_absdiff_s4(a5, b5) + kfm_absdiff_s4(a7, b7);
            const short4 combe0 = parity ? same : mixed;
            const short4 combe1 = parity ? mixed : same;
            totals += (int4)(kfm_hsum_s4(combe0), kfm_hsum_s4(move0), kfm_hsum_s4(combe1), kfm_hsum_s4(move1));
        }
        return convert_uchar4(clamp(totals >> shift, (int4)0, (int4)255));
    }
#endif
    // 8列を同時に保持するとレジスタから溢れるため、列を順に処理して整数和を保つ。
    #pragma unroll 1
    for (int column = 0; column < 8; column++) {
        int row0[8];
        int row1[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            row0[r] = kfm_load_src(f0, pitch, xBase + column, yBase + r, pixelStep, pixelOffset);
            row1[r] = kfm_load_src(f1, pitch, xBase + column, yBase + r, pixelStep, pixelOffset);
        }
        const int same = kfm_calc_combe(row0[0], row0[1], row0[2], row0[3], row0[4], row0[5], row0[6], row0[7]);
        const int mixed = parity
            ? kfm_calc_combe(row1[0], row0[1], row1[2], row0[3], row1[4], row0[5], row1[6], row0[7])
            : kfm_calc_combe(row0[0], row1[1], row0[2], row1[3], row0[4], row1[5], row0[6], row1[7]);
        const int move0 = kfm_calc_diff(row0[0], row1[0], row0[2], row1[2], row0[4], row1[4], row0[6], row1[6]);
        const int move1 = kfm_calc_diff(row0[1], row1[1], row0[3], row1[3], row0[5], row1[5], row0[7], row1[7]);
        const int combe0 = parity ? same : mixed;
        const int combe1 = parity ? mixed : same;
        totals += (int4)(combe0, move0, combe1, move1);
    }
    return convert_uchar4(clamp(totals >> shift, (int4)0, (int4)255));
}

// prevField1.y (奇数行の move1) のみを計算する軽量版。
static inline uchar kfm_analyze_block_move1(
    const __global uchar *src0,
    const __global uchar *src1,
    const int srcPitch,
    const int pixelStep,
    const int pixelOffset,
    const int bx,
    const int by) {
    const int shift = bit_depth - 8 + 4;
    const int xBase = bx * 4;
    const int yBase = by * 4;
    int total = 0;
#if bit_depth == 8
    if (pixelStep == 1 && pixelOffset == 0 && (srcPitch & 3) == 0) {
        const int pitch4 = srcPitch >> 2;
        const __global uchar4 *f0_4 = (const __global uchar4 *)src0;
        const __global uchar4 *f1_4 = (const __global uchar4 *)src1;
        #pragma unroll
        for (int colHalf = 0; colHalf < 2; colHalf++) {
            const int col4 = bx + colHalf;
            const short4 m =
                kfm_absdiff_s4(convert_short4(f0_4[col4 + (yBase + 1) * pitch4]), convert_short4(f1_4[col4 + (yBase + 1) * pitch4])) +
                kfm_absdiff_s4(convert_short4(f0_4[col4 + (yBase + 3) * pitch4]), convert_short4(f1_4[col4 + (yBase + 3) * pitch4])) +
                kfm_absdiff_s4(convert_short4(f0_4[col4 + (yBase + 5) * pitch4]), convert_short4(f1_4[col4 + (yBase + 5) * pitch4])) +
                kfm_absdiff_s4(convert_short4(f0_4[col4 + (yBase + 7) * pitch4]), convert_short4(f1_4[col4 + (yBase + 7) * pitch4]));
            total += kfm_hsum_s4(m);
        }
        return (uchar)clamp(total >> shift, 0, 255);
    }
#endif
    const int pitch = srcPitch / (int)sizeof(Type);
    const __global Type *f0 = (const __global Type *)src0;
    const __global Type *f1 = (const __global Type *)src1;
    #pragma unroll 1
    for (int column = 0; column < 8; column++) {
        total += kfm_calc_diff(
            kfm_load_src(f0, pitch, xBase + column, yBase + 1, pixelStep, pixelOffset),
            kfm_load_src(f1, pitch, xBase + column, yBase + 1, pixelStep, pixelOffset),
            kfm_load_src(f0, pitch, xBase + column, yBase + 3, pixelStep, pixelOffset),
            kfm_load_src(f1, pitch, xBase + column, yBase + 3, pixelStep, pixelOffset),
            kfm_load_src(f0, pitch, xBase + column, yBase + 5, pixelStep, pixelOffset),
            kfm_load_src(f1, pitch, xBase + column, yBase + 5, pixelStep, pixelOffset),
            kfm_load_src(f0, pitch, xBase + column, yBase + 7, pixelStep, pixelOffset),
            kfm_load_src(f1, pitch, xBase + column, yBase + 7, pixelStep, pixelOffset));
    }
    return (uchar)clamp(total >> shift, 0, 255);
}

__kernel void kernel_kfm_analyze(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src0,
    const __global uchar *src1,
    const int srcPitch,
    const int width,
    const int height,
    const int parity,
    const int pixelStep,
    const int pixelOffset) {
    // width/height are the block-grid dimensions.
    const int bx = get_global_id(0);
    const int by = get_global_id(1);
    if (bx >= width - 1 || by >= height - 1) return;

    const int dstPitchT = dstPitch / (int)sizeof(uchar2);
    __global uchar2 *flag = (__global uchar2 *)dst;
    const uchar4 v = kfm_analyze_block(src0, src1, srcPitch, parity, pixelStep, pixelOffset, bx, by);

    const int dstX = bx + 1;
    const int dstY = (by + 1) * 2;
    flag[dstX + (dstY + 0) * dstPitchT] = (uchar2)(v.x, v.y);
    flag[dstX + (dstY + 1) * dstPitchT] = (uchar2)(v.z, v.w);
}

__kernel void kernel_kfm_clean_super(
    __global uchar *dst0,
    __global uchar *dst1,
    const __global uchar *prev0,
    const __global uchar *prev1,
    const __global uchar *cur0,
    const __global uchar *cur1,
    const int pitch,
    const int width,
    const int height,
    const int thresh) {
    const int plane = get_global_id(2);
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (plane >= 2 || x >= width || y >= height) return;

    __global uchar *dst = (plane == 0) ? dst0 : dst1;
    const __global uchar *prev = (plane == 0) ? prev0 : prev1;
    const __global uchar *cur = (plane == 0) ? cur0 : cur1;
    if (dst == 0 || prev == 0 || cur == 0) return;

    const int pitchT = pitch / (int)sizeof(uchar2);
    __global uchar2 *dst2 = (__global uchar2 *)dst;
    const __global uchar2 *prev2 = (const __global uchar2 *)prev;
    const __global uchar2 *cur2 = (const __global uchar2 *)cur;

    uchar2 v = cur2[x + y * pitchT];
    if (prev2[x + y * pitchT].y <= thresh && v.y <= thresh) {
        v.x = 0;
    }
    dst2[x + y * pitchT] = v;
}

__kernel void kernel_kfm_init_fmcount(
    __global FMCount *dst) {
    const int idx = get_global_id(0);
    if (idx >= 2) return;
    dst[idx].move = 0;
    dst[idx].shima = 0;
    dst[idx].lshima = 0;
}

__kernel void kernel_kfm_count_cmflags(
    __global FMCount *dst,
    const __global uchar *combe0,
    const __global uchar *combe1,
    const int pitch,
    const int width,
    const int height,
    const int parity,
    const int threshM,
    const int threshS,
    const int threshLS) {
    // The caller is expected to pass the inner region, matching the crop.
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int pitchT = pitch / (int)sizeof(uchar2);
    const __global uchar2 *c0 = (const __global uchar2 *)combe0;
    const __global uchar2 *c1 = (const __global uchar2 *)combe1;

    for (int i = 0; i < 2; ++i) {
        const uchar2 v = (i == 0 ? c0 : c1)[x + y * pitchT];
        const int dstIdx = i ^ (parity == 0);
        if (v.y >= threshM) atomic_add((volatile __global int *)&dst[dstIdx].move, 1);
        if (v.x >= threshS) atomic_add((volatile __global int *)&dst[dstIdx].shima, 1);
        if (v.x >= threshLS) atomic_add((volatile __global int *)&dst[dstIdx].lshima, 1);
    }
}

__kernel void kernel_kfm_count_cmflags_clean(
    __global FMCount *dst,
    const int dstOffset,
    const __global uchar *prevSuper,
    const __global uchar *curSuper,
    const int pitch,
    const int width,
    const int height,
    const int parity,
    const int threshM,
    const int threshS,
    const int threshLS,
    const int cleanThresh) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    dst += dstOffset;

    const int pitchT = pitch / (int)sizeof(uchar2);
    const int sx = x + 1;
    const int sy = y + 1;
    const __global uchar2 *prev = (const __global uchar2 *)prevSuper;
    const __global uchar2 *cur = (const __global uchar2 *)curSuper;

    const uchar2 prevField1 = prev[sx + (sy * 2 + 1) * pitchT];
    const uchar2 curField0 = cur[sx + (sy * 2 + 0) * pitchT];
    const uchar2 curField1 = cur[sx + (sy * 2 + 1) * pitchT];

    uchar2 v0 = curField0;
    if (prevField1.y <= cleanThresh && v0.y <= cleanThresh) {
        v0.x = 0;
    }
    uchar2 v1 = curField1;
    if (curField0.y <= cleanThresh && v1.y <= cleanThresh) {
        v1.x = 0;
    }

    const uchar2 vals[2] = { v0, v1 };
    for (int i = 0; i < 2; ++i) {
        const uchar2 v = vals[i];
        const int dstIdx = i ^ (parity == 0);
        if (v.y >= threshM) atomic_add((volatile __global int *)&dst[dstIdx].move, 1);
        if (v.x >= threshS) atomic_add((volatile __global int *)&dst[dstIdx].shima, 1);
        if (v.x >= threshLS) atomic_add((volatile __global int *)&dst[dstIdx].lshima, 1);
    }
}

__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_kfm_analyze_count_cmflags_clean(
    __global FMCount *dst,
    const int dstOffset,
    const __global uchar *prevSrc0,
    const __global uchar *prevSrc1,
    const __global uchar *curSrc0,
    const __global uchar *curSrc1,
    const int prevSrcPitch,
    const int curSrcPitch,
    const int width,
    const int height,
    const int prevParity,
    const int curParity,
    const int countParity,
    const int pixelStep,
    const int pixelOffset,
    const int threshM,
    const int threshS,
    const int threshLS,
    const int cleanThresh,
    __global uchar4 *clean,
    const int cleanOffset) {
    (void)prevParity;
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    // 1グループ(横32スレッド)で31ブロック出力し、右端スレッド(lx==31)がhalo列を担当することで
    // 全スレッドがちょうど1回だけ4x8列を計算する(サブグループ内の2回計算分岐をゼロ化)。
    const int x = get_group_id(0) * 31 + lx;
    const int y = get_global_id(1);
    const bool validOut = (lx < 31) && (x < width) && (y < height);

    uint pack0 = 0u;
    uint pack1 = 0u;
#if bit_depth == 8
    // 8bit整列時は横隣ブロックと完全に重複する4x8列の計算結果をSLM(short4, 2KB)で共有し、
    // グローバル読込とcombe/move演算をほぼ半減させる (出力完全一致)。
    __local short4 lcol[8][32];
    const bool fast8 = (pixelStep == 1 && pixelOffset == 0 && (curSrcPitch & 3) == 0);
    if (fast8) {
        const int pitch4 = curSrcPitch >> 2;
        const __global uchar4 *f0_4 = (const __global uchar4 *)curSrc0;
        const __global uchar4 *f1_4 = (const __global uchar4 *)curSrc1;
        if (x <= width && y < height) {
            lcol[ly][lx] = kfm_analyze_col4_8bit(f0_4, f1_4, pitch4, curParity, x, y);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#endif
    if (validOut) {
#if bit_depth == 8
        const uchar4 curBlock = fast8
            ? convert_uchar4(clamp((lcol[ly][lx] + lcol[ly][lx + 1]) >> (short4)4, (short4)0, (short4)255))
            : kfm_analyze_block(curSrc0, curSrc1, curSrcPitch, curParity, pixelStep, pixelOffset, x, y);
#else
        const uchar4 curBlock = kfm_analyze_block(curSrc0, curSrc1, curSrcPitch, curParity, pixelStep, pixelOffset, x, y);
#endif
        uchar2 v0 = (uchar2)(curBlock.x, curBlock.y);
        uchar2 v1 = (uchar2)(curBlock.z, curBlock.w);

        // prevBlock は move1 (奇数4行) のみ使い、しかも v0.y <= cleanThresh かつ v0.x > 0 の場合のみ必要。
        if (v0.y <= cleanThresh && v0.x > 0) {
            const uchar prevMove1 = kfm_analyze_block_move1(prevSrc0, prevSrc1, prevSrcPitch, pixelStep, pixelOffset, x, y);
            if (prevMove1 <= cleanThresh) {
                v0.x = 0;
            }
        }
        if (curBlock.y <= cleanThresh && v1.y <= cleanThresh) {
            v1.x = 0;
        }

        if (clean) {
            clean[cleanOffset + y * (width + 1) + x] = (uchar4)(v0, v1);
        }

        // 各カウンタ最大256 (< 1024) なので 10bit x 3 を 1 uint にパックして workgroup 内集計する。
        pack0 = (uint)(v0.y >= threshM) | ((uint)(v0.x >= threshS) << 10) | ((uint)(v0.x >= threshLS) << 20);
        pack1 = (uint)(v1.y >= threshM) | ((uint)(v1.x >= threshS) << 10) | ((uint)(v1.x >= threshLS) << 20);
    }

    __local uint lpack0[8][32];
    __local uint lpack1[8][32];
    lpack0[ly][lx] = pack0;
    lpack1[ly][lx] = pack1;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ly == 0) {
        uint s0 = lpack0[0][lx] + lpack0[1][lx] + lpack0[2][lx] + lpack0[3][lx]
                + lpack0[4][lx] + lpack0[5][lx] + lpack0[6][lx] + lpack0[7][lx];
        uint s1 = lpack1[0][lx] + lpack1[1][lx] + lpack1[2][lx] + lpack1[3][lx]
                + lpack1[4][lx] + lpack1[5][lx] + lpack1[6][lx] + lpack1[7][lx];
        lpack0[0][lx] = s0;
        lpack1[0][lx] = s1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ly == 0 && lx == 0) {
        uint total0 = 0u;
        uint total1 = 0u;
        #pragma unroll
        for (int i = 0; i < 32; i++) {
            total0 += lpack0[0][i];
            total1 += lpack1[0][i];
        }
        dst += dstOffset;
        const int idx0 = (countParity == 0) ? 1 : 0;
        const int idx1 = 1 - idx0;
        const uint m0 = total0 & 1023u;
        const uint s0 = (total0 >> 10) & 1023u;
        const uint ls0 = (total0 >> 20) & 1023u;
        const uint m1 = total1 & 1023u;
        const uint s1 = (total1 >> 10) & 1023u;
        const uint ls1 = (total1 >> 20) & 1023u;
        if (m0)  atomic_add((volatile __global int *)&dst[idx0].move, (int)m0);
        if (s0)  atomic_add((volatile __global int *)&dst[idx0].shima, (int)s0);
        if (ls0) atomic_add((volatile __global int *)&dst[idx0].lshima, (int)ls0);
        if (m1)  atomic_add((volatile __global int *)&dst[idx1].move, (int)m1);
        if (s1)  atomic_add((volatile __global int *)&dst[idx1].shima, (int)s1);
        if (ls1) atomic_add((volatile __global int *)&dst[idx1].lshima, (int)ls1);
    }
}

#if bit_depth == 8 && KFM_ANALYZE_SUBGROUP == 2
// 縦に隣接する2ブロック(by0, by0+1)の4x8列を12行ロードで同時計算し、
// 中央4行(a4..a7, b4..b7)のロードと差分演算を再利用する。
static inline void kfm_analyze_col4_pair_8bit(
    const __global uchar4 *f0_4,
    const __global uchar4 *f1_4,
    const int pitch4,
    const int parity,
    const int col4,
    const int by0,
    const int hasSecond,
    short4 *outCol0,
    short4 *outCol1) {
    const int yBase = by0 * 4;
    const short4 a0 = convert_short4(f0_4[col4 + (yBase + 0) * pitch4]);
    const short4 a1 = convert_short4(f0_4[col4 + (yBase + 1) * pitch4]);
    const short4 a2 = convert_short4(f0_4[col4 + (yBase + 2) * pitch4]);
    const short4 a3 = convert_short4(f0_4[col4 + (yBase + 3) * pitch4]);
    const short4 a4 = convert_short4(f0_4[col4 + (yBase + 4) * pitch4]);
    const short4 a5 = convert_short4(f0_4[col4 + (yBase + 5) * pitch4]);
    const short4 a6 = convert_short4(f0_4[col4 + (yBase + 6) * pitch4]);
    const short4 a7 = convert_short4(f0_4[col4 + (yBase + 7) * pitch4]);
    const short4 b0 = convert_short4(f1_4[col4 + (yBase + 0) * pitch4]);
    const short4 b1 = convert_short4(f1_4[col4 + (yBase + 1) * pitch4]);
    const short4 b2 = convert_short4(f1_4[col4 + (yBase + 2) * pitch4]);
    const short4 b3 = convert_short4(f1_4[col4 + (yBase + 3) * pitch4]);
    const short4 b4 = convert_short4(f1_4[col4 + (yBase + 4) * pitch4]);
    const short4 b5 = convert_short4(f1_4[col4 + (yBase + 5) * pitch4]);
    const short4 b6 = convert_short4(f1_4[col4 + (yBase + 6) * pitch4]);
    const short4 b7 = convert_short4(f1_4[col4 + (yBase + 7) * pitch4]);

    const short4 dE46 = kfm_absdiff_s4(a4, a6);
    const short4 dO57 = kfm_absdiff_s4(a5, a7);
    const short4 d56  = kfm_absdiff_s4(a5, a6);
    const short4 m0_46 = kfm_absdiff_s4(a4, b4) + kfm_absdiff_s4(a6, b6);
    const short4 m1_57 = kfm_absdiff_s4(a5, b5) + kfm_absdiff_s4(a7, b7);

    const short4 diffE_a0 = kfm_absdiff_s4(a0, a2) + kfm_absdiff_s4(a2, a4) + dE46;
    const short4 diffO_a0 = kfm_absdiff_s4(a1, a3) + kfm_absdiff_s4(a3, a5) + dO57;
    const short4 same0 =
        kfm_absdiff_s4(a1, a2) + kfm_absdiff_s4(a2, a3) + kfm_absdiff_s4(a3, a4) +
        kfm_absdiff_s4(a4, a5) + d56 - diffE_a0 - diffO_a0 + kfm_absdiff_s4(a0, a7);
    short4 mixed0;
    short4 dEB46 = (short4)0;
    short4 dOB57 = (short4)0;
    short4 dA5B6 = (short4)0;
    short4 dB5A6 = (short4)0;
    if (parity) {
        dEB46 = kfm_absdiff_s4(b4, b6);
        dA5B6 = kfm_absdiff_s4(a5, b6);
        const short4 diffE_b0 = kfm_absdiff_s4(b0, b2) + kfm_absdiff_s4(b2, b4) + dEB46;
        mixed0 = kfm_absdiff_s4(a1, b2) + kfm_absdiff_s4(b2, a3) + kfm_absdiff_s4(a3, b4) +
                 kfm_absdiff_s4(b4, a5) + dA5B6 - diffE_b0 - diffO_a0 + kfm_absdiff_s4(b0, a7);
    } else {
        dOB57 = kfm_absdiff_s4(b5, b7);
        dB5A6 = kfm_absdiff_s4(b5, a6);
        const short4 diffO_b0 = kfm_absdiff_s4(b1, b3) + kfm_absdiff_s4(b3, b5) + dOB57;
        mixed0 = kfm_absdiff_s4(b1, a2) + kfm_absdiff_s4(a2, b3) + kfm_absdiff_s4(b3, a4) +
                 kfm_absdiff_s4(a4, b5) + dB5A6 - diffE_a0 - diffO_b0 + kfm_absdiff_s4(a0, b7);
    }
    const short4 move0_0 = kfm_absdiff_s4(a0, b0) + kfm_absdiff_s4(a2, b2) + m0_46;
    const short4 move1_0 = kfm_absdiff_s4(a1, b1) + kfm_absdiff_s4(a3, b3) + m1_57;
    const short4 combe0_0 = parity ? same0 : mixed0;
    const short4 combe1_0 = parity ? mixed0 : same0;
    *outCol0 = (short4)((short)kfm_hsum_s4(combe0_0), (short)kfm_hsum_s4(move0_0),
                        (short)kfm_hsum_s4(combe1_0), (short)kfm_hsum_s4(move1_0));

    if (!hasSecond) {
        *outCol1 = (short4)0;
        return;
    }

    const short4 a8  = convert_short4(f0_4[col4 + (yBase + 8) * pitch4]);
    const short4 a9  = convert_short4(f0_4[col4 + (yBase + 9) * pitch4]);
    const short4 a10 = convert_short4(f0_4[col4 + (yBase + 10) * pitch4]);
    const short4 a11 = convert_short4(f0_4[col4 + (yBase + 11) * pitch4]);
    const short4 b8  = convert_short4(f1_4[col4 + (yBase + 8) * pitch4]);
    const short4 b9  = convert_short4(f1_4[col4 + (yBase + 9) * pitch4]);
    const short4 b10 = convert_short4(f1_4[col4 + (yBase + 10) * pitch4]);
    const short4 b11 = convert_short4(f1_4[col4 + (yBase + 11) * pitch4]);

    const short4 diffE_a1 = dE46 + kfm_absdiff_s4(a6, a8) + kfm_absdiff_s4(a8, a10);
    const short4 diffO_a1 = dO57 + kfm_absdiff_s4(a7, a9) + kfm_absdiff_s4(a9, a11);
    const short4 same1 =
        d56 + kfm_absdiff_s4(a6, a7) + kfm_absdiff_s4(a7, a8) +
        kfm_absdiff_s4(a8, a9) + kfm_absdiff_s4(a9, a10) - diffE_a1 - diffO_a1 + kfm_absdiff_s4(a4, a11);
    short4 mixed1;
    if (parity) {
        const short4 diffE_b1 = dEB46 + kfm_absdiff_s4(b6, b8) + kfm_absdiff_s4(b8, b10);
        mixed1 = dA5B6 + kfm_absdiff_s4(b6, a7) + kfm_absdiff_s4(a7, b8) +
                 kfm_absdiff_s4(b8, a9) + kfm_absdiff_s4(a9, b10) - diffE_b1 - diffO_a1 + kfm_absdiff_s4(b4, a11);
    } else {
        const short4 diffO_b1 = dOB57 + kfm_absdiff_s4(b7, b9) + kfm_absdiff_s4(b9, b11);
        mixed1 = dB5A6 + kfm_absdiff_s4(a6, b7) + kfm_absdiff_s4(b7, a8) +
                 kfm_absdiff_s4(a8, b9) + kfm_absdiff_s4(b9, a10) - diffE_a1 - diffO_b1 + kfm_absdiff_s4(a4, b11);
    }
    const short4 move0_1 = m0_46 + kfm_absdiff_s4(a8, b8) + kfm_absdiff_s4(a10, b10);
    const short4 move1_1 = m1_57 + kfm_absdiff_s4(a9, b9) + kfm_absdiff_s4(a11, b11);
    const short4 combe0_1 = parity ? same1 : mixed1;
    const short4 combe1_1 = parity ? mixed1 : same1;
    *outCol1 = (short4)((short)kfm_hsum_s4(combe0_1), (short)kfm_hsum_s4(move0_1),
                        (short)kfm_hsum_s4(combe1_1), (short)kfm_hsum_s4(move1_1));
}

// Intel SIMD16向け高速版:
// 1) local=(16,8)で横16レーン=1サブグループとし、intel_sub_group_shuffle_downで隣接列を直接共有
//    (SLM lcol 2KBとbarrierを完全廃止しつつWG並列度を維持)
// 2) 1スレッドで縦2ブロック(12行)を連続処理し、重複4行のグローバル読込(-25%)と差分演算を削減
// 3) カウンタ集計もsub_group_reduce_addでSLMを64Bへ圧縮し、barrierを3回->1回へ削減
__attribute__((reqd_work_group_size(16, 8, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void kernel_kfm_analyze_count_cmflags_clean_sg16(
    __global FMCount *dst,
    const int dstOffset,
    const __global uchar *prevSrc0,
    const __global uchar *prevSrc1,
    const __global uchar *curSrc0,
    const __global uchar *curSrc1,
    const int prevSrcPitch,
    const int curSrcPitch,
    const int width,
    const int height,
    const int prevParity,
    const int curParity,
    const int countParity,
    const int pixelStep,
    const int pixelOffset,
    const int threshM,
    const int threshS,
    const int threshLS,
    const int cleanThresh,
    __global uchar4 *clean,
    const int cleanOffset) {
    (void)prevParity;
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int x = (int)get_group_id(0) * 15 + lx;
    const int y0 = (int)get_global_id(1) * 2;
    const int has0 = (y0 < height);
    const int has1 = (y0 + 1 < height);

    short4 col0 = (short4)0;
    short4 col1 = (short4)0;
    if (x <= width && has0) {
        const int pitch4 = curSrcPitch >> 2;
        const __global uchar4 *f0_4 = (const __global uchar4 *)curSrc0;
        const __global uchar4 *f1_4 = (const __global uchar4 *)curSrc1;
        kfm_analyze_col4_pair_8bit(f0_4, f1_4, pitch4, curParity, x, y0, has1, &col0, &col1);
    }

    const uint2 c0u = as_uint2(col0);
    const short4 col0R = as_short4((uint2)(
        intel_sub_group_shuffle_down(c0u.x, 0u, 1u),
        intel_sub_group_shuffle_down(c0u.y, 0u, 1u)));
    const uint2 c1u = as_uint2(col1);
    const short4 col1R = as_short4((uint2)(
        intel_sub_group_shuffle_down(c1u.x, 0u, 1u),
        intel_sub_group_shuffle_down(c1u.y, 0u, 1u)));

    uint pack0 = 0u;
    uint pack1 = 0u;
    const bool validX = (lx < 15) && (x < width);
    if (validX && has0) {
        const uchar4 curBlock = convert_uchar4(clamp((col0 + col0R) >> (short4)4, (short4)0, (short4)255));
        uchar2 v0 = (uchar2)(curBlock.x, curBlock.y);
        uchar2 v1 = (uchar2)(curBlock.z, curBlock.w);
        if (v0.y <= cleanThresh && v0.x > 0) {
            const uchar prevMove1 = kfm_analyze_block_move1(prevSrc0, prevSrc1, prevSrcPitch, pixelStep, pixelOffset, x, y0);
            if (prevMove1 <= cleanThresh) {
                v0.x = 0;
            }
        }
        if (curBlock.y <= cleanThresh && v1.y <= cleanThresh) {
            v1.x = 0;
        }
        if (clean) {
            clean[cleanOffset + y0 * (width + 1) + x] = (uchar4)(v0, v1);
        }
        pack0 += (uint)(v0.y >= threshM) | ((uint)(v0.x >= threshS) << 10) | ((uint)(v0.x >= threshLS) << 20);
        pack1 += (uint)(v1.y >= threshM) | ((uint)(v1.x >= threshS) << 10) | ((uint)(v1.x >= threshLS) << 20);
    }
    if (validX && has1) {
        const int y1 = y0 + 1;
        const uchar4 curBlock = convert_uchar4(clamp((col1 + col1R) >> (short4)4, (short4)0, (short4)255));
        uchar2 v0 = (uchar2)(curBlock.x, curBlock.y);
        uchar2 v1 = (uchar2)(curBlock.z, curBlock.w);
        if (v0.y <= cleanThresh && v0.x > 0) {
            const uchar prevMove1 = kfm_analyze_block_move1(prevSrc0, prevSrc1, prevSrcPitch, pixelStep, pixelOffset, x, y1);
            if (prevMove1 <= cleanThresh) {
                v0.x = 0;
            }
        }
        if (curBlock.y <= cleanThresh && v1.y <= cleanThresh) {
            v1.x = 0;
        }
        if (clean) {
            clean[cleanOffset + y1 * (width + 1) + x] = (uchar4)(v0, v1);
        }
        pack0 += (uint)(v0.y >= threshM) | ((uint)(v0.x >= threshS) << 10) | ((uint)(v0.x >= threshLS) << 20);
        pack1 += (uint)(v1.y >= threshM) | ((uint)(v1.x >= threshS) << 10) | ((uint)(v1.x >= threshLS) << 20);
    }

    // 1WG最大15*16=240ブロック(<1024)のため10bit x 3パックが桁溢れなく収まる。
    const uint sg0 = sub_group_reduce_add(pack0);
    const uint sg1 = sub_group_reduce_add(pack1);
    __local uint lpack0[8];
    __local uint lpack1[8];
    if (lx == 0) {
        lpack0[ly] = sg0;
        lpack1[ly] = sg1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ly == 0) {
        const uint total0 = sub_group_reduce_add((lx < 8) ? lpack0[lx] : 0u);
        const uint total1 = sub_group_reduce_add((lx < 8) ? lpack1[lx] : 0u);
        if (lx == 0) {
            dst += dstOffset;
            const int idx0 = (countParity == 0) ? 1 : 0;
            const int idx1 = 1 - idx0;
            const uint m0 = total0 & 1023u;
            const uint s0 = (total0 >> 10) & 1023u;
            const uint ls0 = (total0 >> 20) & 1023u;
            const uint m1 = total1 & 1023u;
            const uint s1 = (total1 >> 10) & 1023u;
            const uint ls1 = (total1 >> 20) & 1023u;
            if (m0)  atomic_add((volatile __global int *)&dst[idx0].move, (int)m0);
            if (s0)  atomic_add((volatile __global int *)&dst[idx0].shima, (int)s0);
            if (ls0) atomic_add((volatile __global int *)&dst[idx0].lshima, (int)ls0);
            if (m1)  atomic_add((volatile __global int *)&dst[idx1].move, (int)m1);
            if (s1)  atomic_add((volatile __global int *)&dst[idx1].shima, (int)s1);
            if (ls1) atomic_add((volatile __global int *)&dst[idx1].lshima, (int)ls1);
        }
    }
}

// 8bit YV12向け: Y/U/Vの3プレーンを1カーネルへ統合したSIMD16+縦2ブロック融合版。
// 3起動->1起動のコマンド削減に加え、UVのWGをYと同時実行することでXe世代(Arc A310等)でも
// UVのWG並列度低下を起こさず縦2ブロック読込(-25%)とbarrier削減(3->1)の恩恵を得る(完全ビット一致)。
__attribute__((reqd_work_group_size(16, 8, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void kernel_kfm_analyze_count_cmflags_clean_sg16_420(
    __global FMCount *dst,
    const int dstOffset,
    const __global uchar *prevY, const __global uchar *cur0Y, const __global uchar *cur1Y, const int pitchY,
    const __global uchar *prevU, const __global uchar *cur0U, const __global uchar *cur1U,
    const __global uchar *prevV, const __global uchar *cur0V, const __global uchar *cur1V, const int pitchUV,
    const int widthY, const int heightY,
    const int widthUV, const int heightUV,
    const int groupsXY, const int cntY,
    const int groupsXUV, const int cntUV,
    const int curParity,
    const int countParity,
    const int threshMY, const int threshSY, const int threshLSY, const int cleanThreshY,
    const int threshMC, const int threshSC, const int threshLSC, const int cleanThreshC,
    __global uchar4 *clean,
    const int cleanOffsetY, const int cleanOffsetU, const int cleanOffsetV) {
    const int gid = (int)get_group_id(0);
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);

    int planeId, gx, gy, width, height;
    int threshM, threshS, threshLS, cleanThresh, cleanOffset;
    if (gid < cntY) {
        planeId = 0;
        gx = gid % groupsXY;
        gy = gid / groupsXY;
        width = widthY; height = heightY;
        threshM = threshMY; threshS = threshSY; threshLS = threshLSY; cleanThresh = cleanThreshY;
        cleanOffset = cleanOffsetY;
    } else if (gid < cntY + cntUV) {
        planeId = 1;
        const int g2 = gid - cntY;
        gx = g2 % groupsXUV;
        gy = g2 / groupsXUV;
        width = widthUV; height = heightUV;
        threshM = threshMC; threshS = threshSC; threshLS = threshLSC; cleanThresh = cleanThreshC;
        cleanOffset = cleanOffsetU;
    } else {
        planeId = 2;
        const int g2 = gid - cntY - cntUV;
        gx = g2 % groupsXUV;
        gy = g2 / groupsXUV;
        width = widthUV; height = heightUV;
        threshM = threshMC; threshS = threshSC; threshLS = threshLSC; cleanThresh = cleanThreshC;
        cleanOffset = cleanOffsetV;
    }

    const int x = gx * 15 + lx;
    const int y0 = (gy * 8 + ly) * 2;
    const int has0 = (y0 < height);
    const int has1 = (y0 + 1 < height);

    short4 col0 = (short4)0;
    short4 col1 = (short4)0;
    // 実行時ポインタ選択によるstateless(a64)化を防ぐため、各プレーン引数から直接ロードする。
    if (x <= width && has0) {
        if (planeId == 0) {
            kfm_analyze_col4_pair_8bit((const __global uchar4 *)cur0Y, (const __global uchar4 *)cur1Y, pitchY >> 2, curParity, x, y0, has1, &col0, &col1);
        } else if (planeId == 1) {
            kfm_analyze_col4_pair_8bit((const __global uchar4 *)cur0U, (const __global uchar4 *)cur1U, pitchUV >> 2, curParity, x, y0, has1, &col0, &col1);
        } else {
            kfm_analyze_col4_pair_8bit((const __global uchar4 *)cur0V, (const __global uchar4 *)cur1V, pitchUV >> 2, curParity, x, y0, has1, &col0, &col1);
        }
    }

    const uint2 c0u = as_uint2(col0);
    const short4 col0R = as_short4((uint2)(
        intel_sub_group_shuffle_down(c0u.x, 0u, 1u),
        intel_sub_group_shuffle_down(c0u.y, 0u, 1u)));
    const uint2 c1u = as_uint2(col1);
    const short4 col1R = as_short4((uint2)(
        intel_sub_group_shuffle_down(c1u.x, 0u, 1u),
        intel_sub_group_shuffle_down(c1u.y, 0u, 1u)));

    uint pack0 = 0u;
    uint pack1 = 0u;
    const bool validX = (lx < 15) && (x < width);
    if (validX && has0) {
        const uchar4 curBlock = convert_uchar4(clamp((col0 + col0R) >> (short4)4, (short4)0, (short4)255));
        uchar2 v0 = (uchar2)(curBlock.x, curBlock.y);
        uchar2 v1 = (uchar2)(curBlock.z, curBlock.w);
        if (v0.y <= cleanThresh && v0.x > 0) {
            uchar prevMove1;
            if (planeId == 0)      prevMove1 = kfm_analyze_block_move1(prevY, cur0Y, pitchY, 1, 0, x, y0);
            else if (planeId == 1) prevMove1 = kfm_analyze_block_move1(prevU, cur0U, pitchUV, 1, 0, x, y0);
            else                   prevMove1 = kfm_analyze_block_move1(prevV, cur0V, pitchUV, 1, 0, x, y0);
            if (prevMove1 <= cleanThresh) {
                v0.x = 0;
            }
        }
        if (curBlock.y <= cleanThresh && v1.y <= cleanThresh) {
            v1.x = 0;
        }
        if (clean) {
            clean[cleanOffset + y0 * (width + 1) + x] = (uchar4)(v0, v1);
        }
        pack0 += (uint)(v0.y >= threshM) | ((uint)(v0.x >= threshS) << 10) | ((uint)(v0.x >= threshLS) << 20);
        pack1 += (uint)(v1.y >= threshM) | ((uint)(v1.x >= threshS) << 10) | ((uint)(v1.x >= threshLS) << 20);
    }
    if (validX && has1) {
        const int y1 = y0 + 1;
        const uchar4 curBlock = convert_uchar4(clamp((col1 + col1R) >> (short4)4, (short4)0, (short4)255));
        uchar2 v0 = (uchar2)(curBlock.x, curBlock.y);
        uchar2 v1 = (uchar2)(curBlock.z, curBlock.w);
        if (v0.y <= cleanThresh && v0.x > 0) {
            uchar prevMove1;
            if (planeId == 0)      prevMove1 = kfm_analyze_block_move1(prevY, cur0Y, pitchY, 1, 0, x, y1);
            else if (planeId == 1) prevMove1 = kfm_analyze_block_move1(prevU, cur0U, pitchUV, 1, 0, x, y1);
            else                   prevMove1 = kfm_analyze_block_move1(prevV, cur0V, pitchUV, 1, 0, x, y1);
            if (prevMove1 <= cleanThresh) {
                v0.x = 0;
            }
        }
        if (curBlock.y <= cleanThresh && v1.y <= cleanThresh) {
            v1.x = 0;
        }
        if (clean) {
            clean[cleanOffset + y1 * (width + 1) + x] = (uchar4)(v0, v1);
        }
        pack0 += (uint)(v0.y >= threshM) | ((uint)(v0.x >= threshS) << 10) | ((uint)(v0.x >= threshLS) << 20);
        pack1 += (uint)(v1.y >= threshM) | ((uint)(v1.x >= threshS) << 10) | ((uint)(v1.x >= threshLS) << 20);
    }

    const uint sg0 = sub_group_reduce_add(pack0);
    const uint sg1 = sub_group_reduce_add(pack1);
    __local uint lpack0[8];
    __local uint lpack1[8];
    if (lx == 0) {
        lpack0[ly] = sg0;
        lpack1[ly] = sg1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ly == 0) {
        const uint total0 = sub_group_reduce_add((lx < 8) ? lpack0[lx] : 0u);
        const uint total1 = sub_group_reduce_add((lx < 8) ? lpack1[lx] : 0u);
        if (lx == 0) {
            dst += dstOffset;
            const int idx0 = (countParity == 0) ? 1 : 0;
            const int idx1 = 1 - idx0;
            const uint m0 = total0 & 1023u;
            const uint s0 = (total0 >> 10) & 1023u;
            const uint ls0 = (total0 >> 20) & 1023u;
            const uint m1 = total1 & 1023u;
            const uint s1 = (total1 >> 10) & 1023u;
            const uint ls1 = (total1 >> 20) & 1023u;
            if (m0)  atomic_add((volatile __global int *)&dst[idx0].move, (int)m0);
            if (s0)  atomic_add((volatile __global int *)&dst[idx0].shima, (int)s0);
            if (ls0) atomic_add((volatile __global int *)&dst[idx0].lshima, (int)ls0);
            if (m1)  atomic_add((volatile __global int *)&dst[idx1].move, (int)m1);
            if (s1)  atomic_add((volatile __global int *)&dst[idx1].shima, (int)s1);
            if (ls1) atomic_add((volatile __global int *)&dst[idx1].lshima, (int)ls1);
        }
    }
}
#endif

#ifdef KFM_ANALYZE_AMD
// AMD GPU (Wave32/Wave64) 向け高速版:
// 1) short4 x 24本の差分演算をネイティブ1命令のv_sad_u8(またはamd_sad) + uint1本へ置き換え、VGPRを劇的削減
// 2) 縦2ブロック(12行)を連続処理して重複4行のグローバル読込(-25%)を削減
// 3) 横隣接列の共有にds_bpermute(非対応環境はSLM+sub_group_barrier)を使い、集計もsub_group_reduce_addで圧縮
static inline uint kfm_analyze_amd_sad_u8(const uint a, const uint b, const uint acc) {
#if __has_builtin(__builtin_amdgcn_sad_u8)
    return __builtin_amdgcn_sad_u8(a, b, acc);
#else
    return amd_sad(a, b, acc);
#endif
}

static inline void kfm_analyze_col4_pair_8bit_amd(
    const __global uint *f0_u,
    const __global uint *f1_u,
    const int pitch4,
    const int parity,
    const int col4,
    const int by0,
    const int hasSecond,
    short4 *outCol0,
    short4 *outCol1) {
    const int yBase = by0 * 4;
    const uint a0 = f0_u[col4 + (yBase + 0) * pitch4];
    const uint a1 = f0_u[col4 + (yBase + 1) * pitch4];
    const uint a2 = f0_u[col4 + (yBase + 2) * pitch4];
    const uint a3 = f0_u[col4 + (yBase + 3) * pitch4];
    const uint a4 = f0_u[col4 + (yBase + 4) * pitch4];
    const uint a5 = f0_u[col4 + (yBase + 5) * pitch4];
    const uint a6 = f0_u[col4 + (yBase + 6) * pitch4];
    const uint a7 = f0_u[col4 + (yBase + 7) * pitch4];
    const uint b0 = f1_u[col4 + (yBase + 0) * pitch4];
    const uint b1 = f1_u[col4 + (yBase + 1) * pitch4];
    const uint b2 = f1_u[col4 + (yBase + 2) * pitch4];
    const uint b3 = f1_u[col4 + (yBase + 3) * pitch4];
    const uint b4 = f1_u[col4 + (yBase + 4) * pitch4];
    const uint b5 = f1_u[col4 + (yBase + 5) * pitch4];
    const uint b6 = f1_u[col4 + (yBase + 6) * pitch4];
    const uint b7 = f1_u[col4 + (yBase + 7) * pitch4];

    const uint dE46  = kfm_analyze_amd_sad_u8(a4, a6, 0u);
    const uint dO57  = kfm_analyze_amd_sad_u8(a5, a7, 0u);
    const uint d56   = kfm_analyze_amd_sad_u8(a5, a6, 0u);
    const uint m0_46 = kfm_analyze_amd_sad_u8(a4, b4, kfm_analyze_amd_sad_u8(a6, b6, 0u));
    const uint m1_57 = kfm_analyze_amd_sad_u8(a5, b5, kfm_analyze_amd_sad_u8(a7, b7, 0u));

    const uint diffE_a0 = kfm_analyze_amd_sad_u8(a0, a2, kfm_analyze_amd_sad_u8(a2, a4, dE46));
    const uint diffO_a0 = kfm_analyze_amd_sad_u8(a1, a3, kfm_analyze_amd_sad_u8(a3, a5, dO57));
    const uint same0Pos = kfm_analyze_amd_sad_u8(a1, a2,
        kfm_analyze_amd_sad_u8(a2, a3,
        kfm_analyze_amd_sad_u8(a3, a4,
        kfm_analyze_amd_sad_u8(a4, a5,
        kfm_analyze_amd_sad_u8(a0, a7, d56)))));
    const int same0 = (int)same0Pos - (int)diffE_a0 - (int)diffO_a0;

    int mixed0;
    uint dEB46 = 0u, dOB57 = 0u, dA5B6 = 0u, dB5A6 = 0u;
    if (parity) {
        dEB46 = kfm_analyze_amd_sad_u8(b4, b6, 0u);
        dA5B6 = kfm_analyze_amd_sad_u8(a5, b6, 0u);
        const uint diffE_b0 = kfm_analyze_amd_sad_u8(b0, b2, kfm_analyze_amd_sad_u8(b2, b4, dEB46));
        const uint mixed0Pos = kfm_analyze_amd_sad_u8(a1, b2,
            kfm_analyze_amd_sad_u8(b2, a3,
            kfm_analyze_amd_sad_u8(a3, b4,
            kfm_analyze_amd_sad_u8(b4, a5,
            kfm_analyze_amd_sad_u8(b0, a7, dA5B6)))));
        mixed0 = (int)mixed0Pos - (int)diffE_b0 - (int)diffO_a0;
    } else {
        dOB57 = kfm_analyze_amd_sad_u8(b5, b7, 0u);
        dB5A6 = kfm_analyze_amd_sad_u8(b5, a6, 0u);
        const uint diffO_b0 = kfm_analyze_amd_sad_u8(b1, b3, kfm_analyze_amd_sad_u8(b3, b5, dOB57));
        const uint mixed0Pos = kfm_analyze_amd_sad_u8(b1, a2,
            kfm_analyze_amd_sad_u8(a2, b3,
            kfm_analyze_amd_sad_u8(b3, a4,
            kfm_analyze_amd_sad_u8(a4, b5,
            kfm_analyze_amd_sad_u8(a0, b7, dB5A6)))));
        mixed0 = (int)mixed0Pos - (int)diffE_a0 - (int)diffO_b0;
    }
    const uint move0_0 = kfm_analyze_amd_sad_u8(a0, b0, kfm_analyze_amd_sad_u8(a2, b2, m0_46));
    const uint move1_0 = kfm_analyze_amd_sad_u8(a1, b1, kfm_analyze_amd_sad_u8(a3, b3, m1_57));
    const int combe0_0 = parity ? same0 : mixed0;
    const int combe1_0 = parity ? mixed0 : same0;
    *outCol0 = (short4)((short)combe0_0, (short)move0_0, (short)combe1_0, (short)move1_0);

    if (!hasSecond) {
        *outCol1 = (short4)0;
        return;
    }

    const uint a8  = f0_u[col4 + (yBase + 8) * pitch4];
    const uint a9  = f0_u[col4 + (yBase + 9) * pitch4];
    const uint a10 = f0_u[col4 + (yBase + 10) * pitch4];
    const uint a11 = f0_u[col4 + (yBase + 11) * pitch4];
    const uint b8  = f1_u[col4 + (yBase + 8) * pitch4];
    const uint b9  = f1_u[col4 + (yBase + 9) * pitch4];
    const uint b10 = f1_u[col4 + (yBase + 10) * pitch4];
    const uint b11 = f1_u[col4 + (yBase + 11) * pitch4];

    const uint diffE_a1 = kfm_analyze_amd_sad_u8(a6, a8, kfm_analyze_amd_sad_u8(a8, a10, dE46));
    const uint diffO_a1 = kfm_analyze_amd_sad_u8(a7, a9, kfm_analyze_amd_sad_u8(a9, a11, dO57));
    const uint same1Pos = kfm_analyze_amd_sad_u8(a6, a7,
        kfm_analyze_amd_sad_u8(a7, a8,
        kfm_analyze_amd_sad_u8(a8, a9,
        kfm_analyze_amd_sad_u8(a9, a10,
        kfm_analyze_amd_sad_u8(a4, a11, d56)))));
    const int same1 = (int)same1Pos - (int)diffE_a1 - (int)diffO_a1;

    int mixed1;
    if (parity) {
        const uint diffE_b1 = kfm_analyze_amd_sad_u8(b6, b8, kfm_analyze_amd_sad_u8(b8, b10, dEB46));
        const uint mixed1Pos = kfm_analyze_amd_sad_u8(b6, a7,
            kfm_analyze_amd_sad_u8(a7, b8,
            kfm_analyze_amd_sad_u8(b8, a9,
            kfm_analyze_amd_sad_u8(a9, b10,
            kfm_analyze_amd_sad_u8(b4, a11, dA5B6)))));
        mixed1 = (int)mixed1Pos - (int)diffE_b1 - (int)diffO_a1;
    } else {
        const uint diffO_b1 = kfm_analyze_amd_sad_u8(b7, b9, kfm_analyze_amd_sad_u8(b9, b11, dOB57));
        const uint mixed1Pos = kfm_analyze_amd_sad_u8(a6, b7,
            kfm_analyze_amd_sad_u8(b7, a8,
            kfm_analyze_amd_sad_u8(a8, b9,
            kfm_analyze_amd_sad_u8(b9, a10,
            kfm_analyze_amd_sad_u8(a4, b11, dB5A6)))));
        mixed1 = (int)mixed1Pos - (int)diffE_a1 - (int)diffO_b1;
    }
    const uint move0_1 = kfm_analyze_amd_sad_u8(a8, b8, kfm_analyze_amd_sad_u8(a10, b10, m0_46));
    const uint move1_1 = kfm_analyze_amd_sad_u8(a9, b9, kfm_analyze_amd_sad_u8(a11, b11, m1_57));
    const int combe0_1 = parity ? same1 : mixed1;
    const int combe1_1 = parity ? mixed1 : same1;
    *outCol1 = (short4)((short)combe0_1, (short)move0_1, (short)combe1_1, (short)move1_1);
}

static inline uchar kfm_analyze_block_move1_8bit_amd(
    const __global uchar *f0,
    const __global uchar *f1,
    const int pitch,
    const int bx,
    const int by) {
    if ((pitch & 3) == 0) {
        const int pitch4 = pitch >> 2;
        const __global uint *p0 = (const __global uint *)f0 + (by * 4) * pitch4 + bx;
        const __global uint *p1 = (const __global uint *)f1 + (by * 4) * pitch4 + bx;
        uint s = kfm_analyze_amd_sad_u8(p0[1 * pitch4 + 0], p1[1 * pitch4 + 0], 0u);
        s = kfm_analyze_amd_sad_u8(p0[1 * pitch4 + 1], p1[1 * pitch4 + 1], s);
        s = kfm_analyze_amd_sad_u8(p0[3 * pitch4 + 0], p1[3 * pitch4 + 0], s);
        s = kfm_analyze_amd_sad_u8(p0[3 * pitch4 + 1], p1[3 * pitch4 + 1], s);
        s = kfm_analyze_amd_sad_u8(p0[5 * pitch4 + 0], p1[5 * pitch4 + 0], s);
        s = kfm_analyze_amd_sad_u8(p0[5 * pitch4 + 1], p1[5 * pitch4 + 1], s);
        s = kfm_analyze_amd_sad_u8(p0[7 * pitch4 + 0], p1[7 * pitch4 + 0], s);
        s = kfm_analyze_amd_sad_u8(p0[7 * pitch4 + 1], p1[7 * pitch4 + 1], s);
        return (uchar)min(s >> 4, 255u);
    }
    return kfm_analyze_block_move1(f0, f1, pitch, 1, 0, bx, by);
}

#define KFM_ANALYZE_AMD_LOCAL_X KFM_ANALYZE_AMD_SG
#define KFM_ANALYZE_AMD_LOCAL_Y (128 / KFM_ANALYZE_AMD_SG)
__attribute__((reqd_work_group_size(KFM_ANALYZE_AMD_LOCAL_X, KFM_ANALYZE_AMD_LOCAL_Y, 1)))
__kernel void kernel_kfm_analyze_count_cmflags_clean_amd(
    __global FMCount *dst,
    const int dstOffset,
    const __global uchar *prevSrc0,
    const __global uchar *prevSrc1,
    const __global uchar *curSrc0,
    const __global uchar *curSrc1,
    const int prevSrcPitch,
    const int curSrcPitch,
    const int width,
    const int height,
    const int prevParity,
    const int curParity,
    const int countParity,
    const int pixelStep,
    const int pixelOffset,
    const int threshM,
    const int threshS,
    const int threshLS,
    const int cleanThresh,
    __global uchar4 *clean,
    const int cleanOffset) {
    (void)prevParity;
    (void)pixelStep;
    (void)pixelOffset;
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int x = (int)get_group_id(0) * (KFM_ANALYZE_AMD_SG - 1) + lx;
    const int y0 = (int)get_global_id(1) * 2;
    const int has0 = (y0 < height);
    const int has1 = (y0 + 1 < height);

    short4 col0 = (short4)0;
    short4 col1 = (short4)0;
    if (x <= width && has0) {
        const int pitch4 = curSrcPitch >> 2;
        const __global uint *f0_u = (const __global uint *)curSrc0;
        const __global uint *f1_u = (const __global uint *)curSrc1;
        kfm_analyze_col4_pair_8bit_amd(f0_u, f1_u, pitch4, curParity, x, y0, has1, &col0, &col1);
    }

#if __has_builtin(__builtin_amdgcn_ds_bpermute)
    const int peerR = min(lx + 1, KFM_ANALYZE_AMD_SG - 1) << 2;
    const uint2 c0u = as_uint2(col0);
    const short4 col0R = as_short4((uint2)(
        as_uint(__builtin_amdgcn_ds_bpermute(peerR, as_int(c0u.x))),
        as_uint(__builtin_amdgcn_ds_bpermute(peerR, as_int(c0u.y)))));
    const uint2 c1u = as_uint2(col1);
    const short4 col1R = as_short4((uint2)(
        as_uint(__builtin_amdgcn_ds_bpermute(peerR, as_int(c1u.x))),
        as_uint(__builtin_amdgcn_ds_bpermute(peerR, as_int(c1u.y)))));
#else
    __local short4 lcol0[KFM_ANALYZE_AMD_LOCAL_Y][KFM_ANALYZE_AMD_LOCAL_X];
    __local short4 lcol1[KFM_ANALYZE_AMD_LOCAL_Y][KFM_ANALYZE_AMD_LOCAL_X];
    lcol0[ly][lx] = col0;
    lcol1[ly][lx] = col1;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    const int rx = min(lx + 1, KFM_ANALYZE_AMD_SG - 1);
    const short4 col0R = lcol0[ly][rx];
    const short4 col1R = lcol1[ly][rx];
#endif

    uint pack0 = 0u;
    uint pack1 = 0u;
    const bool validX = (lx < KFM_ANALYZE_AMD_SG - 1) && (x < width);
    if (validX && has0) {
        const uchar4 curBlock = convert_uchar4(clamp((col0 + col0R) >> (short4)4, (short4)0, (short4)255));
        uchar2 v0 = (uchar2)(curBlock.x, curBlock.y);
        uchar2 v1 = (uchar2)(curBlock.z, curBlock.w);
        if (v0.y <= cleanThresh && v0.x > 0) {
            const uchar prevMove1 = kfm_analyze_block_move1_8bit_amd(prevSrc0, prevSrc1, prevSrcPitch, x, y0);
            if (prevMove1 <= cleanThresh) {
                v0.x = 0;
            }
        }
        if (curBlock.y <= cleanThresh && v1.y <= cleanThresh) {
            v1.x = 0;
        }
        if (clean) {
            clean[cleanOffset + y0 * (width + 1) + x] = (uchar4)(v0, v1);
        }
        pack0 += (uint)(v0.y >= threshM) | ((uint)(v0.x >= threshS) << 10) | ((uint)(v0.x >= threshLS) << 20);
        pack1 += (uint)(v1.y >= threshM) | ((uint)(v1.x >= threshS) << 10) | ((uint)(v1.x >= threshLS) << 20);
    }
    if (validX && has1) {
        const int y1 = y0 + 1;
        const uchar4 curBlock = convert_uchar4(clamp((col1 + col1R) >> (short4)4, (short4)0, (short4)255));
        uchar2 v0 = (uchar2)(curBlock.x, curBlock.y);
        uchar2 v1 = (uchar2)(curBlock.z, curBlock.w);
        if (v0.y <= cleanThresh && v0.x > 0) {
            const uchar prevMove1 = kfm_analyze_block_move1_8bit_amd(prevSrc0, prevSrc1, prevSrcPitch, x, y1);
            if (prevMove1 <= cleanThresh) {
                v0.x = 0;
            }
        }
        if (curBlock.y <= cleanThresh && v1.y <= cleanThresh) {
            v1.x = 0;
        }
        if (clean) {
            clean[cleanOffset + y1 * (width + 1) + x] = (uchar4)(v0, v1);
        }
        pack0 += (uint)(v0.y >= threshM) | ((uint)(v0.x >= threshS) << 10) | ((uint)(v0.x >= threshLS) << 20);
        pack1 += (uint)(v1.y >= threshM) | ((uint)(v1.x >= threshS) << 10) | ((uint)(v1.x >= threshLS) << 20);
    }

    // 1WG最大248(Wave32)または252(Wave64)ブロック(<1024)のため10bit x 3パックが桁溢れなく収まる。
    const uint sg0 = sub_group_reduce_add(pack0);
    const uint sg1 = sub_group_reduce_add(pack1);
    __local uint lpack0[KFM_ANALYZE_AMD_LOCAL_Y];
    __local uint lpack1[KFM_ANALYZE_AMD_LOCAL_Y];
    if (lx == 0) {
        lpack0[ly] = sg0;
        lpack1[ly] = sg1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ly == 0 && lx == 0) {
        uint total0 = 0u;
        uint total1 = 0u;
        #pragma unroll
        for (int i = 0; i < KFM_ANALYZE_AMD_LOCAL_Y; i++) {
            total0 += lpack0[i];
            total1 += lpack1[i];
        }
        dst += dstOffset;
        const int idx0 = (countParity == 0) ? 1 : 0;
        const int idx1 = 1 - idx0;
        const uint m0 = total0 & 1023u;
        const uint s0 = (total0 >> 10) & 1023u;
        const uint ls0 = (total0 >> 20) & 1023u;
        const uint m1 = total1 & 1023u;
        const uint s1 = (total1 >> 10) & 1023u;
        const uint ls1 = (total1 >> 20) & 1023u;
        if (m0)  atomic_add((volatile __global int *)&dst[idx0].move, (int)m0);
        if (s0)  atomic_add((volatile __global int *)&dst[idx0].shima, (int)s0);
        if (ls0) atomic_add((volatile __global int *)&dst[idx0].lshima, (int)ls0);
        if (m1)  atomic_add((volatile __global int *)&dst[idx1].move, (int)m1);
        if (s1)  atomic_add((volatile __global int *)&dst[idx1].shima, (int)s1);
        if (ls1) atomic_add((volatile __global int *)&dst[idx1].lshima, (int)ls1);
    }
}
#undef KFM_ANALYZE_AMD_LOCAL_X
#undef KFM_ANALYZE_AMD_LOCAL_Y
#endif

__kernel void kernel_kfm_count_cmflags_2planes(
    __global FMCount *dst,
    const __global uchar *combe0U,
    const __global uchar *combe1U,
    const __global uchar *combe0V,
    const __global uchar *combe1V,
    const int pitch,
    const int width,
    const int height,
    const int parity,
    const int threshM,
    const int threshS,
    const int threshLS) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int pitchT = pitch / (int)sizeof(uchar2);
    const __global uchar2 *c0U = (const __global uchar2 *)combe0U;
    const __global uchar2 *c1U = (const __global uchar2 *)combe1U;
    const __global uchar2 *c0V = (const __global uchar2 *)combe0V;
    const __global uchar2 *c1V = (const __global uchar2 *)combe1V;

    for (int i = 0; i < 2; ++i) {
        int cntM = 0;
        int cntS = 0;
        int cntLS = 0;

        uchar2 v = (i == 0 ? c0U : c1U)[x + y * pitchT];
        if (v.y >= threshM) cntM++;
        if (v.x >= threshS) cntS++;
        if (v.x >= threshLS) cntLS++;

        v = (i == 0 ? c0V : c1V)[x + y * pitchT];
        if (v.y >= threshM) cntM++;
        if (v.x >= threshS) cntS++;
        if (v.x >= threshLS) cntLS++;

        const int dstIdx = i ^ (parity == 0);
        if (cntM > 0) atomic_add((volatile __global int *)&dst[dstIdx].move, cntM);
        if (cntS > 0) atomic_add((volatile __global int *)&dst[dstIdx].shima, cntS);
        if (cntLS > 0) atomic_add((volatile __global int *)&dst[dstIdx].lshima, cntLS);
    }
}
