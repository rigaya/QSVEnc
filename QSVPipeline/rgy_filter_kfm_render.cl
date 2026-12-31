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
#define Type4 KFM_CAT(Type, 4)
#define Type16 KFM_CAT(Type, 16)

#ifndef bit_depth
#define bit_depth 8
#endif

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

static inline Type kfm_max_value(void) {
#if bit_depth > 8
    return (Type)((1 << bit_depth) - 1);
#else
    return (Type)255;
#endif
}

static inline Type kfm_load_pixel(
    const __global uchar *src,
    const int pitch,
    const int x,
    const int y) {
    return ((const __global Type *)(src + y * pitch))[x];
}

static inline void kfm_store_pixel(
    __global uchar *dst,
    const int pitch,
    const int x,
    const int y,
    const Type v) {
    ((__global Type *)(dst + y * pitch))[x] = v;
}

static inline Type4 kfm_load_pixel4(
    const __global uchar *src,
    const int pitch,
    const int x,
    const int y) {
    return vload4(0, ((const __global Type *)(src + y * pitch)) + x);
}

static inline void kfm_store_pixel4(
    __global uchar *dst,
    const int pitch,
    const int x,
    const int y,
    const Type4 v) {
    vstore4(v, 0, ((__global Type *)(dst + y * pitch)) + x);
}

static inline int kfm_absdiff_render(const int a, const int b) {
    return (int)abs(a - b);
}

static inline int kfm_calc_combe_render(
    const int L0, const int L1, const int L2, const int L3,
    const int L4, const int L5, const int L6, const int L7) {
    const int diff8 = kfm_absdiff_render(L0, L7);
    const int diffT =
        kfm_absdiff_render(L0, L1) + kfm_absdiff_render(L1, L2) + kfm_absdiff_render(L2, L3) + kfm_absdiff_render(L3, L4) +
        kfm_absdiff_render(L4, L5) + kfm_absdiff_render(L5, L6) + kfm_absdiff_render(L6, L7) - diff8;
    const int diffE =
        kfm_absdiff_render(L0, L2) + kfm_absdiff_render(L2, L4) + kfm_absdiff_render(L4, L6) + kfm_absdiff_render(L6, L7) - diff8;
    const int diffO =
        kfm_absdiff_render(L0, L1) + kfm_absdiff_render(L1, L3) + kfm_absdiff_render(L3, L5) + kfm_absdiff_render(L5, L7) - diff8;
    return diffT - diffE - diffO;
}

static inline int kfm_calc_diff_render(
    const int L00, const int L10, const int L01, const int L11,
    const int L02, const int L12, const int L03, const int L13) {
    return kfm_absdiff_render(L00, L10) + kfm_absdiff_render(L01, L11) + kfm_absdiff_render(L02, L12) + kfm_absdiff_render(L03, L13);
}

static inline Type kfm_load_src_render(
    const __global Type *src,
    const int pitch,
    const int x,
    const int y,
    const int pixelStep,
    const int pixelOffset) {
    return src[x * pixelStep + pixelOffset + y * pitch];
}

#if bit_depth == 8
static inline short4 kfm_absdiff_render_s4(const short4 a, const short4 b) {
    return convert_short4(abs(a - b));
}

static inline short4 kfm_calc_combe_render_s4(
    const short4 L0, const short4 L1, const short4 L2, const short4 L3,
    const short4 L4, const short4 L5, const short4 L6, const short4 L7) {
    const short4 diff8 = kfm_absdiff_render_s4(L0, L7);
    const short4 diffT =
        kfm_absdiff_render_s4(L0, L1) + kfm_absdiff_render_s4(L1, L2) + kfm_absdiff_render_s4(L2, L3) + kfm_absdiff_render_s4(L3, L4) +
        kfm_absdiff_render_s4(L4, L5) + kfm_absdiff_render_s4(L5, L6) + kfm_absdiff_render_s4(L6, L7) - diff8;
    const short4 diffE =
        kfm_absdiff_render_s4(L0, L2) + kfm_absdiff_render_s4(L2, L4) + kfm_absdiff_render_s4(L4, L6) + kfm_absdiff_render_s4(L6, L7) - diff8;
    const short4 diffO =
        kfm_absdiff_render_s4(L0, L1) + kfm_absdiff_render_s4(L1, L3) + kfm_absdiff_render_s4(L3, L5) + kfm_absdiff_render_s4(L5, L7) - diff8;
    return diffT - diffE - diffO;
}

static inline int kfm_hsum_render_s4(const short4 v) {
    return (int)v.x + (int)v.y + (int)v.z + (int)v.w;
}
#endif

// 指定フィールド (srcField=0: combe0+move0, srcField=1: combe1+move1+move0) のみ計算する軽量版。
static inline uchar3 kfm_analyze_block_render_field(
    const __global uchar *src0,
    const __global uchar *src1,
    const int srcPitch,
    const int parity,
    const int srcField,
    const int pixelStep,
    const int pixelOffset,
    const int bx,
    const int by) {
    const int shift = bit_depth - 8 + 4;
    const int xBase = bx * 4;
    const int yBase = by * 4;
    const bool needSame = (srcField == 0) ? (parity != 0) : (parity == 0);
    int sumCombe = 0, sumMoveCur = 0, sumMovePrev = 0;
#if bit_depth == 8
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
            const short4 combe = needSame
                ? kfm_calc_combe_render_s4(a0, a1, a2, a3, a4, a5, a6, a7)
                : (parity
                    ? kfm_calc_combe_render_s4(b0, a1, b2, a3, b4, a5, b6, a7)
                    : kfm_calc_combe_render_s4(a0, b1, a2, b3, a4, b5, a6, b7));
            const short4 move0 = kfm_absdiff_render_s4(a0, b0) + kfm_absdiff_render_s4(a2, b2) + kfm_absdiff_render_s4(a4, b4) + kfm_absdiff_render_s4(a6, b6);
            sumCombe += kfm_hsum_render_s4(combe);
            if (srcField == 0) {
                sumMoveCur += kfm_hsum_render_s4(move0);
            } else {
                const short4 move1 = kfm_absdiff_render_s4(a1, b1) + kfm_absdiff_render_s4(a3, b3) + kfm_absdiff_render_s4(a5, b5) + kfm_absdiff_render_s4(a7, b7);
                sumMoveCur += kfm_hsum_render_s4(move1);
                sumMovePrev += kfm_hsum_render_s4(move0);
            }
        }
        return (uchar3)(
            (uchar)clamp(sumCombe >> shift, 0, 255),
            (uchar)clamp(sumMoveCur >> shift, 0, 255),
            (uchar)clamp(sumMovePrev >> shift, 0, 255));
    }
#endif
    const int pitch = srcPitch / (int)sizeof(Type);
    const __global Type *f0 = (const __global Type *)src0;
    const __global Type *f1 = (const __global Type *)src1;
    #pragma unroll 1
    for (int c = 0; c < 8; c++) {
        int row0[8], row1[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            row0[r] = kfm_load_src_render(f0, pitch, xBase + c, yBase + r, pixelStep, pixelOffset);
            row1[r] = kfm_load_src_render(f1, pitch, xBase + c, yBase + r, pixelStep, pixelOffset);
        }
        const int combe = needSame
            ? kfm_calc_combe_render(row0[0], row0[1], row0[2], row0[3], row0[4], row0[5], row0[6], row0[7])
            : (parity
                ? kfm_calc_combe_render(row1[0], row0[1], row1[2], row0[3], row1[4], row0[5], row1[6], row0[7])
                : kfm_calc_combe_render(row0[0], row1[1], row0[2], row1[3], row0[4], row1[5], row0[6], row1[7]));
        const int move0 = kfm_calc_diff_render(row0[0], row1[0], row0[2], row1[2], row0[4], row1[4], row0[6], row1[6]);
        sumCombe += combe;
        if (srcField == 0) {
            sumMoveCur += move0;
        } else {
            sumMoveCur += kfm_calc_diff_render(row0[1], row1[1], row0[3], row1[3], row0[5], row1[5], row0[7], row1[7]);
            sumMovePrev += move0;
        }
    }
    return (uchar3)(
        (uchar)clamp(sumCombe >> shift, 0, 255),
        (uchar)clamp(sumMoveCur >> shift, 0, 255),
        (uchar)clamp(sumMovePrev >> shift, 0, 255));
}

static inline uchar kfm_analyze_block_render_move1(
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
                kfm_absdiff_render_s4(convert_short4(f0_4[col4 + (yBase + 1) * pitch4]), convert_short4(f1_4[col4 + (yBase + 1) * pitch4])) +
                kfm_absdiff_render_s4(convert_short4(f0_4[col4 + (yBase + 3) * pitch4]), convert_short4(f1_4[col4 + (yBase + 3) * pitch4])) +
                kfm_absdiff_render_s4(convert_short4(f0_4[col4 + (yBase + 5) * pitch4]), convert_short4(f1_4[col4 + (yBase + 5) * pitch4])) +
                kfm_absdiff_render_s4(convert_short4(f0_4[col4 + (yBase + 7) * pitch4]), convert_short4(f1_4[col4 + (yBase + 7) * pitch4]));
            total += kfm_hsum_render_s4(m);
        }
        return (uchar)clamp(total >> shift, 0, 255);
    }
#endif
    const int pitch = srcPitch / (int)sizeof(Type);
    const __global Type *f0 = (const __global Type *)src0;
    const __global Type *f1 = (const __global Type *)src1;
    #pragma unroll 1
    for (int c = 0; c < 8; c++) {
        total += kfm_calc_diff_render(
            kfm_load_src_render(f0, pitch, xBase + c, yBase + 1, pixelStep, pixelOffset),
            kfm_load_src_render(f1, pitch, xBase + c, yBase + 1, pixelStep, pixelOffset),
            kfm_load_src_render(f0, pitch, xBase + c, yBase + 3, pixelStep, pixelOffset),
            kfm_load_src_render(f1, pitch, xBase + c, yBase + 3, pixelStep, pixelOffset),
            kfm_load_src_render(f0, pitch, xBase + c, yBase + 5, pixelStep, pixelOffset),
            kfm_load_src_render(f1, pitch, xBase + c, yBase + 5, pixelStep, pixelOffset),
            kfm_load_src_render(f0, pitch, xBase + c, yBase + 7, pixelStep, pixelOffset),
            kfm_load_src_render(f1, pitch, xBase + c, yBase + 7, pixelStep, pixelOffset));
    }
    return (uchar)clamp(total >> shift, 0, 255);
}

static inline uchar4 kfm_analyze_block_render(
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
    int sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
    // 列ごとに8行を解析して加算し、私有配列の生存範囲を小さくする。
    #pragma unroll 1
    for (int c = 0; c < 8; c++) {
        int row0[8], row1[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            row0[r] = kfm_load_src_render(f0, pitch, xBase + c, yBase + r, pixelStep, pixelOffset);
            row1[r] = kfm_load_src_render(f1, pitch, xBase + c, yBase + r, pixelStep, pixelOffset);
        }
        const int same = kfm_calc_combe_render(row0[0], row0[1], row0[2], row0[3], row0[4], row0[5], row0[6], row0[7]);
        const int mixed = parity
            ? kfm_calc_combe_render(row1[0], row0[1], row1[2], row0[3], row1[4], row0[5], row1[6], row0[7])
            : kfm_calc_combe_render(row0[0], row1[1], row0[2], row1[3], row0[4], row1[5], row0[6], row1[7]);
        const int move0 = kfm_calc_diff_render(row0[0], row1[0], row0[2], row1[2], row0[4], row1[4], row0[6], row1[6]);
        const int move1 = kfm_calc_diff_render(row0[1], row1[1], row0[3], row1[3], row0[5], row1[5], row0[7], row1[7]);
        sum0 += parity ? same : mixed;
        sum1 += move0;
        sum2 += parity ? mixed : same;
        sum3 += move1;
    }
    return (uchar4)(
        (uchar)clamp(sum0 >> shift, 0, 255),
        (uchar)clamp(sum1 >> shift, 0, 255),
        (uchar)clamp(sum2 >> shift, 0, 255),
        (uchar)clamp(sum3 >> shift, 0, 255));
}

// blockを丸ごと(uchar4)返す版。1つのblockからfield 0/1の両方を取り出す場合に使う
static inline uchar4 kfm_analyze_super_pair_render4(
    const __global uchar *src0,
    const __global uchar *src1,
    const int srcPitch,
    const int widthPairs,
    const int height,
    const int parity,
    const int pixelStep,
    const int pixelOffset,
    const int x,
    const int row) {
    if (x <= 0 || x >= widthPairs || row < 2 || row >= height * 2) {
        return (uchar4)(0, 0, 0, 0);
    }
    const int bx = x - 1;
    const int by = (row >> 1) - 1;
    if (bx >= widthPairs - 1 || by < 0 || by >= height - 1) {
        return (uchar4)(0, 0, 0, 0);
    }
    return kfm_analyze_block_render(src0, src1, srcPitch, parity, pixelStep, pixelOffset, bx, by);
}

static inline uchar2 kfm_analyze_super_pair_render(
    const __global uchar *src0,
    const __global uchar *src1,
    const int srcPitch,
    const int widthPairs,
    const int height,
    const int parity,
    const int pixelStep,
    const int pixelOffset,
    const int x,
    const int row) {
    const uchar4 v = kfm_analyze_super_pair_render4(
        src0, src1, srcPitch, widthPairs, height, parity, pixelStep, pixelOffset, x, row);
    return (row & 1) ? (uchar2)(v.z, v.w) : (uchar2)(v.x, v.y);
}

static inline Type kfm_telecine_weave_pixel(
    const __global uchar *src0,
    const int src0Pitch,
    const __global uchar *src1,
    const int src1Pitch,
    const __global uchar *src2,
    const int src2Pitch,
    const int x,
    const int y,
    const int srcYOffset,
    const int fieldStart,
    const int fieldCount,
    const int parity) {
    const int srcOutY = y + srcYOffset;
    const int outField = ((srcOutY & 1) == (parity & 1)) ? 1 : 0;
    const int fieldBase = fieldStart & ~1;
    const int fieldEnd = fieldStart + fieldCount;
    Type sum = (Type)0;
    int count = 0;

    for (int field = fieldStart; field < fieldEnd; field++) {
        if ((field & 1) != outField) {
            continue;
        }
        const int frameOffset = (field - fieldBase) >> 1;
        const int srcY = (field & 1) + ((srcOutY >> 1) << 1);
        Type v = (Type)0;
        if (frameOffset == 0) {
            v = kfm_load_pixel(src0, src0Pitch, x, srcY);
        } else if (frameOffset == 1) {
            v = kfm_load_pixel(src1, src1Pitch, x, srcY);
        } else {
            v = kfm_load_pixel(src2, src2Pitch, x, srcY);
        }
        if (count == 0) {
            sum = v;
        } else {
            sum = (Type)(((int)sum + (int)v) >> 1);
        }
        count++;
    }
    return sum;
}

static inline Type4 kfm_telecine_weave_pixel4(
    const __global uchar *src0,
    const int src0Pitch,
    const __global uchar *src1,
    const int src1Pitch,
    const __global uchar *src2,
    const int src2Pitch,
    const int x,
    const int y,
    const int srcYOffset,
    const int fieldStart,
    const int fieldCount,
    const int parity) {
    const int srcOutY = y + srcYOffset;
    const int outField = ((srcOutY & 1) == (parity & 1)) ? 1 : 0;
    const int fieldBase = fieldStart & ~1;
    const int fieldEnd = fieldStart + fieldCount;
    Type4 sum = (Type4)0;
    int count = 0;

    for (int field = fieldStart; field < fieldEnd; field++) {
        if ((field & 1) != outField) {
            continue;
        }
        const int frameOffset = (field - fieldBase) >> 1;
        const int srcY = (field & 1) + ((srcOutY >> 1) << 1);
        Type4 v = (Type4)0;
        if (frameOffset == 0) {
            v = kfm_load_pixel4(src0, src0Pitch, x, srcY);
        } else if (frameOffset == 1) {
            v = kfm_load_pixel4(src1, src1Pitch, x, srcY);
        } else {
            v = kfm_load_pixel4(src2, src2Pitch, x, srcY);
        }
        if (count == 0) {
            sum = v;
        } else {
            sum = kfm_to_type4((kfm_to_int4(sum) + kfm_to_int4(v)) >> 1);
        }
        count++;
    }
    return sum;
}

__kernel void kernel_kfm_render(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    kfm_store_pixel(dst, dstPitch, x, y, kfm_load_pixel(src, srcPitch, x, y));
}

__kernel void kernel_kfm_select_field(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const int field) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    kfm_store_pixel(dst, dstPitch, x, y, kfm_load_pixel(src, srcPitch, x, y * 2 + (field & 1)));
}

__kernel void kernel_kfm_weave_fields(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *field0,
    const int field0Pitch,
    const __global uchar *field1,
    const int field1Pitch,
    const int width,
    const int height,
    const int parity) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int fy = y >> 1;
    const int useField0 = ((y & 1) == (parity & 1));
    const Type v = useField0
        ? kfm_load_pixel(field0, field0Pitch, x, fy)
        : kfm_load_pixel(field1, field1Pitch, x, fy);
    kfm_store_pixel(dst, dstPitch, x, y, v);
}

__kernel void kernel_kfm_telecine_weave(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src0,
    const int src0Pitch,
    const __global uchar *src1,
    const int src1Pitch,
    const __global uchar *src2,
    const int src2Pitch,
    const int width,
    const int height,
    const int srcYOffset,
    const int fieldStart,
    const int fieldCount,
    const int parity) {
    const int x = get_global_id(0) * 4;
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    if (x + 3 < width) {
        const Type4 v = kfm_telecine_weave_pixel4(
            src0, src0Pitch, src1, src1Pitch, src2, src2Pitch,
            x, y, srcYOffset, fieldStart, fieldCount, parity);
        kfm_store_pixel4(dst, dstPitch, x, y, v);
    } else {
        for (int ix = x; ix < width; ix++) {
            const Type v = kfm_telecine_weave_pixel(
                src0, src0Pitch, src1, src1Pitch, src2, src2Pitch,
                ix, y, srcYOffset, fieldStart, fieldCount, parity);
            kfm_store_pixel(dst, dstPitch, ix, y, v);
        }
    }
}

__kernel void kernel_kfm_telecine_super_max(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src0,
    const int src0Pitch,
    const __global uchar *src1,
    const int src1Pitch,
    const __global uchar *src2,
    const int src2Pitch,
    const int width,
    const int height,
    const int frameCount) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    Type v = kfm_load_pixel(src0, src0Pitch, x, y);
    if (frameCount > 1) {
        v = max(v, kfm_load_pixel(src1, src1Pitch, x, y));
    }
    if (frameCount > 2) {
        v = max(v, kfm_load_pixel(src2, src2Pitch, x, y));
    }
    kfm_store_pixel(dst, dstPitch, x, y, v);
}

__kernel void kernel_kfm_clean_separated_super_max(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *prevSuper,
    const __global uchar *curSuper,
    const int superPitch,
    const int widthPairs,
    const int height,
    const int field,
    const int cleanThresh,
    const int maxMode,
    const int dstStep,
    const int dstOffset) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= widthPairs || y >= height) return;

    const int pitchT = superPitch / (int)sizeof(uchar2);
    const int srcField = field & 1;
    const int curRow = y * 2 + srcField;
    const int prevRow = (srcField == 0) ? (y * 2 + 1) : (y * 2);
    const __global uchar2 *prev = (const __global uchar2 *)((srcField == 0) ? prevSuper : curSuper);
    const __global uchar2 *cur = (const __global uchar2 *)curSuper;

    uchar2 v = cur[x + curRow * pitchT];
    const uchar2 pv = prev[x + prevRow * pitchT];
    if (pv.y <= cleanThresh && v.y <= cleanThresh) {
        v.x = 0;
    }

    __global uchar *p0 = dst + y * dstPitch + (x * 2 + 0) * dstStep + dstOffset;
    __global uchar *p1 = dst + y * dstPitch + (x * 2 + 1) * dstStep + dstOffset;
    if (maxMode) {
        p0[0] = max(p0[0], v.x);
        p1[0] = max(p1[0], v.y);
    } else {
        p0[0] = v.x;
        p1[0] = v.y;
    }
}

__kernel void kernel_kfm_clean_super_direct_max(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *prevSrc0,
    const __global uchar *prevSrc1,
    const int prevSrcPitch,
    const int prevParity,
    const __global uchar *curSrc0,
    const __global uchar *curSrc1,
    const int curSrcPitch,
    const int curParity,
    const int widthPairs,
    const int height,
    const int field,
    const int cleanThresh,
    const int maxMode,
    const int dstStep,
    const int dstOffset,
    const int pixelStep,
    const int pixelOffset) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= widthPairs || y >= height) return;

    (void)prevParity;
    const int srcField = field & 1;
    uchar2 v = (uchar2)(0, 0);
    if (x > 0 && x < widthPairs && y > 0 && y < height) {
        const int bx = x - 1;
        const int by = y - 1;
        const uchar3 cur = kfm_analyze_block_render_field(
            curSrc0, curSrc1, curSrcPitch, curParity, srcField, pixelStep, pixelOffset, bx, by);
        v = (uchar2)(cur.x, cur.y);
        if (v.y <= cleanThresh && v.x > 0) {
            const uchar prevMove = (srcField == 0)
                ? kfm_analyze_block_render_move1(prevSrc0, prevSrc1, prevSrcPitch, pixelStep, pixelOffset, bx, by)
                : cur.z;
            if (prevMove <= cleanThresh) {
                v.x = 0;
            }
        }
    }

    __global uchar *p0 = dst + y * dstPitch + (x * 2 + 0) * dstStep + dstOffset;
    __global uchar *p1 = dst + y * dstPitch + (x * 2 + 1) * dstStep + dstOffset;
    if (maxMode) {
        p0[0] = max(p0[0], v.x);
        p1[0] = max(p1[0], v.y);
    } else {
        p0[0] = v.x;
        p1[0] = v.y;
    }
}

__kernel void kernel_kfm_remove_combe_copy(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const __global uchar *clean,
    const int cleanPitch,
    const __global uchar *mask,
    const int maskPitch,
    const int width,
    const int height,
    const int threshold) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int m = (int)kfm_load_pixel(mask, maskPitch, x, y);
    const Type v = (m >= threshold)
        ? kfm_load_pixel(clean, cleanPitch, x, y)
        : kfm_load_pixel(src, srcPitch, x, y);
    kfm_store_pixel(dst, dstPitch, x, y, v);
}

__kernel void kernel_kfm_remove_combe_binomial(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const __global uchar *combe,
    const int combePitch,
    const __global uchar *teleSrc0,
    const int teleSrc0Pitch,
    const __global uchar *teleSrc1,
    const int teleSrc1Pitch,
    const __global uchar *teleSrc2,
    const int teleSrc2Pitch,
    const int width,
    const int height,
    const int threshold,
    const int srcStep,
    const int srcOffset,
    const int combeStep,
    const int combeOffset,
    const int teleSrcYOffset,
    const int teleFieldStart,
    const int teleFieldCount,
    const int teleParity) {
    const int x = get_global_id(0) * 4;
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int cy = y >> 2;
    if (srcStep == 1 && x + 3 < width) {
        const int sx = x + srcOffset;
        const int cx = (x >> 2) * 2 * combeStep + combeOffset;
        const int score = (int)combe[cy * combePitch + cx];
        Type4 v = kfm_load_pixel4(src, srcPitch, sx, y);
        if (score >= threshold) {
            const int prevY = max(y - 1, 0);
            const int nextY = min(y + 1, height - 1);
            const Type4 prev = (y > 0)
                ? kfm_load_pixel4(src, srcPitch, sx, prevY)
                : kfm_telecine_weave_pixel4(teleSrc0, teleSrc0Pitch, teleSrc1, teleSrc1Pitch, teleSrc2, teleSrc2Pitch, sx, y - 1, teleSrcYOffset, teleFieldStart, teleFieldCount, teleParity);
            const Type4 next = (y + 1 < height)
                ? kfm_load_pixel4(src, srcPitch, sx, nextY)
                : kfm_telecine_weave_pixel4(teleSrc0, teleSrc0Pitch, teleSrc1, teleSrc1Pitch, teleSrc2, teleSrc2Pitch, sx, y + 1, teleSrcYOffset, teleFieldStart, teleFieldCount, teleParity);
            v = kfm_to_type4((kfm_to_int4(prev) + (int4)2 * kfm_to_int4(v) + kfm_to_int4(next) + (int4)2) >> 2);
        }
        kfm_store_pixel4(dst, dstPitch, sx, y, v);
        return;
    }

    const int xEnd = min(x + 4, width);
    for (int ix = x; ix < xEnd; ix++) {
        const int sx = ix * srcStep + srcOffset;
        const int cx = (ix >> 2) * 2 * combeStep + combeOffset;
        const int score = (int)combe[cy * combePitch + cx];
        Type v = kfm_load_pixel(src, srcPitch, sx, y);
        if (score < threshold) {
            kfm_store_pixel(dst, dstPitch, sx, y, v);
            continue;
        }
        const int prevY = max(y - 1, 0);
        const int nextY = min(y + 1, height - 1);
        const int prev = (int)((y > 0)
            ? kfm_load_pixel(src, srcPitch, sx, prevY)
            : kfm_telecine_weave_pixel(teleSrc0, teleSrc0Pitch, teleSrc1, teleSrc1Pitch, teleSrc2, teleSrc2Pitch, sx, y - 1, teleSrcYOffset, teleFieldStart, teleFieldCount, teleParity));
        const int cur = (int)v;
        const int next = (int)((y + 1 < height)
            ? kfm_load_pixel(src, srcPitch, sx, nextY)
            : kfm_telecine_weave_pixel(teleSrc0, teleSrc0Pitch, teleSrc1, teleSrc1Pitch, teleSrc2, teleSrc2Pitch, sx, y + 1, teleSrcYOffset, teleFieldStart, teleFieldCount, teleParity));
        v = (Type)((prev + 2 * cur + next + 2) >> 2);
        kfm_store_pixel(dst, dstPitch, sx, y, v);
    }
}

// FMCountの判定値から直接スーパー画像を生成する。Yの後ろにU、Vの順で格納し、
// 直接計算と同じく各面の先頭行と先頭列はゼロにする。
__kernel void kernel_kfm_clean_super_cached(
    __global uchar *dstY, __global uchar *dstU, __global uchar *dstV,
    int pitchY, int pitchU, int pitchV, int widthPairs, int height,
    __global const uchar4 *first, int firstOffset, __global const uchar4 *second, int secondOffset, int parity) {
    const int tx = get_global_id(0);
    const int ty = get_global_id(1);
    if (tx >= widthPairs || ty >= height + height / 2) return;
    const int chroma = ty >= height;
    const int isV = chroma && tx >= widthPairs / 2;
    const int x = isV ? tx - widthPairs / 2 : tx;
    const int y = chroma ? ty - height : ty;
    const int sizeY = widthPairs * height;
    const int base = chroma ? sizeY + isV * (sizeY / 4) : 0;
    uchar2 v = (uchar2)0;
    if (x && y) {
        const int pos = base + (y - 1) * (widthPairs >> chroma) + x - 1;
        const uchar4 a = first[firstOffset + pos];
        v = parity ? a.zw : a.xy;
        if (second) {
            const uchar4 b = second[secondOffset + pos];
            v = max(v, parity ? b.xy : b.zw);
        }
    }
    __global uchar *dst = chroma ? (isV ? dstV : dstU) : dstY;
    const int pitch = chroma ? (isV ? pitchV : pitchU) : pitchY;
    vstore2(v, x, dst + y * pitch);
}

#if bit_depth <= 8
static inline uchar16 kfm_telecine_weave_u16_8bit(
    const __global uchar *src0,
    const int src0Pitch,
    const __global uchar *src1,
    const int src1Pitch,
    const __global uchar *src2,
    const int src2Pitch,
    const int x16,
    const int y,
    const int srcYOffset,
    const int fieldStart,
    const int fieldCount,
    const int parity) {
    const int srcOutY = y + srcYOffset;
    const int outField = ((srcOutY & 1) == (parity & 1)) ? 1 : 0;
    const int fieldBase = fieldStart & ~1;
    const int fieldEnd = fieldStart + fieldCount;
    uchar16 sum = (uchar16)0;
    int count = 0;
    for (int field = fieldStart; field < fieldEnd; field++) {
        if ((field & 1) != outField) {
            continue;
        }
        const int frameOffset = (field - fieldBase) >> 1;
        const int srcY = (field & 1) + ((srcOutY >> 1) << 1);
        uchar16 v;
        if (frameOffset == 0) {
            v = as_uchar16(((const __global uint4 *)(src0 + srcY * src0Pitch))[x16]);
        } else if (frameOffset == 1) {
            v = as_uchar16(((const __global uint4 *)(src1 + srcY * src1Pitch))[x16]);
        } else {
            v = as_uchar16(((const __global uint4 *)(src2 + srcY * src2Pitch))[x16]);
        }
        sum = (count == 0) ? v : hadd(sum, v);
        count++;
    }
    return sum;
}

static inline uchar4 kfm_binomial_u4_8bit(const uchar4 prev, const uchar4 cur, const uchar4 next) {
    const ushort4 s = convert_ushort4(prev) + (ushort4)2u * convert_ushort4(cur) + convert_ushort4(next) + (ushort4)2u;
    return convert_uchar4(s >> (ushort4)2u);
}

// 8bit YV12向け: telecine_weave(Y/U/V) + remove_combe_binomial(Y/U/V) の6起動を1起動へ完全融合する。
// 中間deint24フレームの書出・読戻しを排除し、1スレッド16B(uint4)一括処理でU/Vも横並び配置する。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_kfm_telecine_weave_remove_combe_420(
    __global uchar *dstY, __global uchar *dstU, __global uchar *dstV,
    const int dstPitchY, const int dstPitchUV,
    const __global uchar *combeY, const __global uchar *combeU, const __global uchar *combeV,
    const int combePitchY, const int combePitchUV,
    const __global uchar *src0Y, const __global uchar *src0U, const __global uchar *src0V,
    const __global uchar *src1Y, const __global uchar *src1U, const __global uchar *src1V,
    const __global uchar *src2Y, const __global uchar *src2U, const __global uchar *src2V,
    const int srcPitchY, const int srcPitchUV,
    const int widthY16,
    const int heightY,
    const int srcYOffsetY,
    const int srcYOffsetUV,
    const int threshY,
    const int threshC,
    const int fieldStart,
    const int fieldCount,
    const int parity) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    const int totalH = heightY + (heightY >> 1);
    if (x >= widthY16 || y >= totalH) {
        return;
    }

    const int chroma = (y >= heightY);
    const int halfW16 = widthY16 >> 1;
    const int isV = chroma && (x >= halfW16);
    const int col16 = isV ? (x - halfW16) : x;
    const int row = chroma ? (y - heightY) : y;

    __global uchar *pDst = chroma ? (isV ? dstV : dstU) : dstY;
    const __global uchar *pCombe = chroma ? (isV ? combeV : combeU) : combeY;
    const __global uchar *pS0 = chroma ? (isV ? src0V : src0U) : src0Y;
    const __global uchar *pS1 = chroma ? (isV ? src1V : src1U) : src1Y;
    const __global uchar *pS2 = chroma ? (isV ? src2V : src2U) : src2Y;
    const int dstPitch = chroma ? dstPitchUV : dstPitchY;
    const int combePitch = chroma ? combePitchUV : combePitchY;
    const int srcPitch = chroma ? srcPitchUV : srcPitchY;
    const int srcYOffset = chroma ? srcYOffsetUV : srcYOffsetY;
    const int thresh = chroma ? threshC : threshY;

    // 16画素 = 4個の4画素ブロック。combe配列は横4画素ごとに2バイト間隔でスコアを格納している。
    const int cy = row >> 2;
    const int cBase = cy * combePitch + (col16 << 3);
    const int sc0 = (int)pCombe[cBase + 0];
    const int sc1 = (int)pCombe[cBase + 2];
    const int sc2 = (int)pCombe[cBase + 4];
    const int sc3 = (int)pCombe[cBase + 6];

    uchar16 cur = kfm_telecine_weave_u16_8bit(
        pS0, srcPitch, pS1, srcPitch, pS2, srcPitch,
        col16, row, srcYOffset, fieldStart, fieldCount, parity);

    if (sc0 >= thresh || sc1 >= thresh || sc2 >= thresh || sc3 >= thresh) {
        const uchar16 prev = kfm_telecine_weave_u16_8bit(
            pS0, srcPitch, pS1, srcPitch, pS2, srcPitch,
            col16, row - 1, srcYOffset, fieldStart, fieldCount, parity);
        const uchar16 next = kfm_telecine_weave_u16_8bit(
            pS0, srcPitch, pS1, srcPitch, pS2, srcPitch,
            col16, row + 1, srcYOffset, fieldStart, fieldCount, parity);
        if (sc0 >= thresh) cur.s0123 = kfm_binomial_u4_8bit(prev.s0123, cur.s0123, next.s0123);
        if (sc1 >= thresh) cur.s4567 = kfm_binomial_u4_8bit(prev.s4567, cur.s4567, next.s4567);
        if (sc2 >= thresh) cur.s89ab = kfm_binomial_u4_8bit(prev.s89ab, cur.s89ab, next.s89ab);
        if (sc3 >= thresh) cur.scdef = kfm_binomial_u4_8bit(prev.scdef, cur.scdef, next.scdef);
    }
    ((__global uint4 *)(pDst + row * dstPitch))[col16] = as_uint4(cur);
}
#endif
