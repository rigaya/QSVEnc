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

static inline int readPix(
    const __global uchar *plane, int x, int y,
    const int pitch, const int width, const int height
) {
    x = clamp(x, 0, width  - 1);
    y = clamp(y, 0, height - 1);
    return (int)(*(const __global Type *)(plane + y * pitch + x * sizeof(Type)));
}

// Mitchell & Netravali, "Reconstruction Filters in Computer Graphics", SIGGRAPH 1988.
static inline float mitchell_netravali_weight(const float x, const float b, const float c) {
    const float ax = fabs(x);
    if (ax < 1.0f) {
        return ((12.0f - 9.0f * b - 6.0f * c) * ax * ax * ax
              + (-18.0f + 12.0f * b + 6.0f * c) * ax * ax
              + (6.0f - 2.0f * b)) / 6.0f;
    }
    if (ax < 2.0f) {
        return ((-b - 6.0f * c) * ax * ax * ax
              + (6.0f * b + 30.0f * c) * ax * ax
              + (-12.0f * b - 48.0f * c) * ax
              + (8.0f * b + 24.0f * c)) / 6.0f;
    }
    return 0.0f;
}

static inline int bobInterpolate(
    const __global uchar *src, const int ix, const int iy,
    const int pitch, const int width, const int height,
    const int preservedParity, const int phaseQuarter
) {
    const int sourceHeight = (height + 1 - preservedParity) >> 1;
    const float cropStart = 0.25f * (float)phaseQuarter;
    const float fieldPosRaw = cropStart - 0.25f + 0.5f * (float)iy;
    const float fieldPos = clamp(fieldPosRaw, 0.0f, (float)(sourceHeight - 1));
    int endTapField = (int)(fieldPosRaw + 2.0f);
    if (endTapField > sourceHeight - 1) {
        endTapField = sourceHeight - 1;
    }
    int firstTapField = endTapField - 3;
    if (firstTapField < 0) {
        firstTapField = 0;
    }
    float weightSum = 0.0f;
    float interp = 0.0f;

    for (int tap = 0; tap < 4; tap++) {
        const int tapField = firstTapField + tap;
        const int tapY = preservedParity + tapField * 2;
        const float tapWeight = mitchell_netravali_weight((float)tapField - fieldPos, 0.0f, 0.5f);
        interp += (float)readPix(src, ix, tapY, pitch, width, height) * tapWeight;
        weightSum += tapWeight;
    }
    return (int)(interp / weightSum + 0.5f);
}

#if bit_depth > 8
#define Type4 ushort4
#define convert_Type4 convert_ushort4
#else
#define Type4 uchar4
#define convert_Type4 convert_uchar4
#endif

static inline Type4 readPix4Row(
    const __global uchar *plane, const int x, const int y,
    const int pitch
) {
#if bit_depth <= 8
    if ((pitch & 3) == 0) {
        return as_uchar4(((const __global uint *)(plane + y * pitch))[x >> 2]);
    }
#endif
    return vload4(0, (const __global Type *)(plane + y * pitch) + x);
}

static inline void writePix4Row(
    __global uchar *plane, const int x, const int y,
    const int pitch, const Type4 val
) {
#if bit_depth <= 8
    if ((pitch & 3) == 0) {
        ((__global uint *)(plane + y * pitch))[x >> 2] = as_uint(val);
        return;
    }
#endif
    vstore4(val, 0, (__global Type *)(plane + y * pitch) + x);
}

__attribute__((reqd_work_group_size(rtgmc_bob_block_x, rtgmc_bob_block_y, 1)))
__kernel void kernel_rtgmc_bob(
    __global uchar *restrict pDst, const int dstPitch,
    const __global uchar *restrict pSrc, const int srcPitch,
    const int width,
    const int height,
    const int preservedParity,
    const int phaseQuarter
) {
    // 1 work-itemで横4画素をまとめて処理し、行内共通のMitchell-Netravali重み計算とメモリ読書きを1/4にする。
    const int ix = get_global_id(0) * 4;
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;

    const int copySource = ((iy & 1) == preservedParity);
    if (ix + 3 < width) {
        if (copySource) {
            writePix4Row(pDst, ix, iy, dstPitch, readPix4Row(pSrc, ix, iy, srcPitch));
            return;
        }
        const int sourceHeight = (height + 1 - preservedParity) >> 1;
        const float cropStart = 0.25f * (float)phaseQuarter;
        const float fieldPosRaw = cropStart - 0.25f + 0.5f * (float)iy;
        const float fieldPos = clamp(fieldPosRaw, 0.0f, (float)(sourceHeight - 1));
        int endTapField = (int)(fieldPosRaw + 2.0f);
        if (endTapField > sourceHeight - 1) {
            endTapField = sourceHeight - 1;
        }
        int firstTapField = endTapField - 3;
        if (firstTapField < 0) {
            firstTapField = 0;
        }
        float weightSum = 0.0f;
        float4 interp = (float4)0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; tap++) {
            const int tapField = firstTapField + tap;
            const int tapY = clamp(preservedParity + tapField * 2, 0, height - 1);
            const float tapWeight = mitchell_netravali_weight((float)tapField - fieldPos, 0.0f, 0.5f);
            const Type4 p = readPix4Row(pSrc, ix, tapY, srcPitch);
            interp += convert_float4(p) * tapWeight;
            weightSum += tapWeight;
        }
        const int4 val = convert_int4(interp / weightSum + (float4)0.5f);
        writePix4Row(pDst, ix, iy, dstPitch, convert_Type4(clamp(val, (int4)0, (int4)max_val)));
        return;
    }

    for (int x = ix; x < width; x++) {
        const int value = copySource
            ? readPix(pSrc, x, iy, srcPitch, width, height)
            : bobInterpolate(pSrc, x, iy, srcPitch, width, height, preservedParity, phaseQuarter);
        __global Type *dstPix = (__global Type *)(pDst + iy * dstPitch + x * sizeof(Type));
        dstPix[0] = (Type)clamp(value, 0, max_val);
    }
}

#if bit_depth <= 8
static inline uint rtgmc_bob_interp_u4(
    const uint p0, const uint p1, const uint p2, const uint p3,
    const float w0, const float w1, const float w2, const float w3, const float weightSum
) {
    float4 interp = convert_float4(as_uchar4(p0)) * w0;
    interp += convert_float4(as_uchar4(p1)) * w1;
    interp += convert_float4(as_uchar4(p2)) * w2;
    interp += convert_float4(as_uchar4(p3)) * w3;
    const int4 val = convert_int4(interp / weightSum + (float4)0.5f);
    return as_uint(convert_uchar4(clamp(val, (int4)0, (int4)255)));
}

static inline uint rtgmc_bob_interp_half_u4(
    const uint p0, const uint p1, const uint p2, const uint p3
) {
    // 内部行のCatmull-Rom (b=0, c=0.5, x=-1.5,-0.5,+0.5,+1.5) の重みは厳密に (-1, 9, 9, -1)/16。
    // 8bit画素では分子が [-502, 4598] に収まるためshort4整数演算でfloat除算版とbit-exactに一致する。
    const short4 s0 = convert_short4(as_uchar4(p0));
    const short4 s1 = convert_short4(as_uchar4(p1));
    const short4 s2 = convert_short4(as_uchar4(p2));
    const short4 s3 = convert_short4(as_uchar4(p3));
    const short4 val = ((s1 + s2) * (short4)9 - (s0 + s3) + (short4)8) >> (short4)4;
    return as_uint(convert_uchar4(clamp(val, (short4)0, (short4)255)));
}

static inline uint4 rtgmc_bob_interp_half_u16(
    const uint4 r0, const uint4 r1, const uint4 r2, const uint4 r3
) {
    return (uint4)(
        rtgmc_bob_interp_half_u4(r0.x, r1.x, r2.x, r3.x),
        rtgmc_bob_interp_half_u4(r0.y, r1.y, r2.y, r3.y),
        rtgmc_bob_interp_half_u4(r0.z, r1.z, r2.z, r3.z),
        rtgmc_bob_interp_half_u4(r0.w, r1.w, r2.w, r3.w));
}

static inline void rtgmc_bob_process_pair_general(
    __global uchar *restrict pDst, const int dstPitch,
    const __global uchar *restrict pSrc, const int srcPitch,
    const int col, const int yPair, const int planeH,
    const int preservedParity, const int phaseQuarter
) {
    const int copyY = (yPair << 1) + preservedParity;
    const int interpY = (yPair << 1) + (1 - preservedParity);

    const uint4 copyVal = ((const __global uint4 *)(pSrc + copyY * srcPitch))[col];
    ((__global uint4 *)(pDst + copyY * dstPitch))[col] = copyVal;

    const int sourceHeight = (planeH + 1 - preservedParity) >> 1;
    const float cropStart = 0.25f * (float)phaseQuarter;
    const float fieldPosRaw = cropStart - 0.25f + 0.5f * (float)interpY;
    const float fieldPos = clamp(fieldPosRaw, 0.0f, (float)(sourceHeight - 1));
    int endTapField = (int)(fieldPosRaw + 2.0f);
    if (endTapField > sourceHeight - 1) {
        endTapField = sourceHeight - 1;
    }
    int firstTapField = endTapField - 3;
    if (firstTapField < 0) {
        firstTapField = 0;
    }

    const int tapY0 = clamp(preservedParity + (firstTapField + 0) * 2, 0, planeH - 1);
    const int tapY1 = clamp(preservedParity + (firstTapField + 1) * 2, 0, planeH - 1);
    const int tapY2 = clamp(preservedParity + (firstTapField + 2) * 2, 0, planeH - 1);
    const int tapY3 = clamp(preservedParity + (firstTapField + 3) * 2, 0, planeH - 1);

    const float w0 = mitchell_netravali_weight((float)(firstTapField + 0) - fieldPos, 0.0f, 0.5f);
    const float w1 = mitchell_netravali_weight((float)(firstTapField + 1) - fieldPos, 0.0f, 0.5f);
    const float w2 = mitchell_netravali_weight((float)(firstTapField + 2) - fieldPos, 0.0f, 0.5f);
    const float w3 = mitchell_netravali_weight((float)(firstTapField + 3) - fieldPos, 0.0f, 0.5f);
    const float weightSum = w0 + w1 + w2 + w3;

    const uint4 r0 = (tapY0 == copyY) ? copyVal : ((const __global uint4 *)(pSrc + tapY0 * srcPitch))[col];
    const uint4 r1 = (tapY1 == copyY) ? copyVal : ((const __global uint4 *)(pSrc + tapY1 * srcPitch))[col];
    const uint4 r2 = (tapY2 == copyY) ? copyVal : ((const __global uint4 *)(pSrc + tapY2 * srcPitch))[col];
    const uint4 r3 = (tapY3 == copyY) ? copyVal : ((const __global uint4 *)(pSrc + tapY3 * srcPitch))[col];

    const uint4 outVal = (uint4)(
        rtgmc_bob_interp_u4(r0.x, r1.x, r2.x, r3.x, w0, w1, w2, w3, weightSum),
        rtgmc_bob_interp_u4(r0.y, r1.y, r2.y, r3.y, w0, w1, w2, w3, weightSum),
        rtgmc_bob_interp_u4(r0.z, r1.z, r2.z, r3.z, w0, w1, w2, w3, weightSum),
        rtgmc_bob_interp_u4(r0.w, r1.w, r2.w, r3.w, w0, w1, w2, w3, weightSum));
    ((__global uint4 *)(pDst + interpY * dstPitch))[col] = outVal;
}

// YV12 8bit向け3プレーン融合・縦2ペア(4行)x16画素(uint4) bobカーネル:
// 1スレッドが縦に隣接する2ペア(コピー2行+補間2行=計64画素)を一括処理する。
// 内部行では5回のソース行ロードを両補間行とコピー行で共有し、定数重み(-1,9,9,-1)/16をshort4整数で計算する。
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void kernel_rtgmc_bob_420_u8x16(
    __global uchar *restrict dstY, __global uchar *restrict dstU, __global uchar *restrict dstV,
    const int dstPitchY, const int dstPitchUV,
    const __global uchar *restrict srcY, const __global uchar *restrict srcU, const __global uchar *restrict srcV,
    const int srcPitchY, const int srcPitchUV,
    const int widthY16,
    const int heightY,
    const int preservedParity,
    const int phaseQuarter
) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    const int pairHY = heightY >> 1;
    const int pairHUV = heightY >> 2;
    const int pair2HY = (pairHY + 1) >> 1;
    const int pair2HUV = (pairHUV + 1) >> 1;
    if (x >= widthY16 || y >= pair2HY + pair2HUV) {
        return;
    }

    const int chroma = (y >= pair2HY);
    const int halfW16 = widthY16 >> 1;
    const int isV = chroma && (x >= halfW16);
    const int col = isV ? (x - halfW16) : x;
    const int yPair0 = (chroma ? (y - pair2HY) : y) << 1;
    const int yPair1 = yPair0 + 1;
    const int pairH = chroma ? pairHUV : pairHY;
    const int planeH = chroma ? (heightY >> 1) : heightY;

    __global uchar *pDst = chroma ? (isV ? dstV : dstU) : dstY;
    const __global uchar *pSrc = chroma ? (isV ? srcV : srcU) : srcY;
    const int dstPitch = chroma ? dstPitchUV : dstPitchY;
    const int srcPitch = chroma ? srcPitchUV : srcPitchY;

    const int sourceHeight = (planeH + 1 - preservedParity) >> 1;
    const int baseField = yPair0 - 1 - preservedParity;
    const int isStdPhase = (preservedParity == 0 && phaseQuarter == 1)
        || (preservedParity == 1 && phaseQuarter == -1);
    if (isStdPhase && yPair1 < pairH && baseField >= 0 && baseField + 4 < sourceHeight) {
        const int row0 = preservedParity + (baseField + 0) * 2;
        const uint4 r0 = ((const __global uint4 *)(pSrc + (row0 + 0) * srcPitch))[col];
        const uint4 r1 = ((const __global uint4 *)(pSrc + (row0 + 2) * srcPitch))[col];
        const uint4 r2 = ((const __global uint4 *)(pSrc + (row0 + 4) * srcPitch))[col];
        const uint4 r3 = ((const __global uint4 *)(pSrc + (row0 + 6) * srcPitch))[col];
        const uint4 r4 = ((const __global uint4 *)(pSrc + (row0 + 8) * srcPitch))[col];

        const int copyY0 = (yPair0 << 1) + preservedParity;
        const int interpY0 = (yPair0 << 1) + (1 - preservedParity);
        const int copyY1 = copyY0 + 2;
        const int interpY1 = interpY0 + 2;

        ((__global uint4 *)(pDst + copyY0 * dstPitch))[col] = (preservedParity == 0) ? r1 : r2;
        ((__global uint4 *)(pDst + interpY0 * dstPitch))[col] = rtgmc_bob_interp_half_u16(r0, r1, r2, r3);
        ((__global uint4 *)(pDst + copyY1 * dstPitch))[col] = (preservedParity == 0) ? r2 : r3;
        ((__global uint4 *)(pDst + interpY1 * dstPitch))[col] = rtgmc_bob_interp_half_u16(r1, r2, r3, r4);
        return;
    }

    rtgmc_bob_process_pair_general(pDst, dstPitch, pSrc, srcPitch, col, yPair0, planeH, preservedParity, phaseQuarter);
    if (yPair1 < pairH) {
        rtgmc_bob_process_pair_general(pDst, dstPitch, pSrc, srcPitch, col, yPair1, planeH, preservedParity, phaseQuarter);
    }
}
#endif
