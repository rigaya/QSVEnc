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
// KFM phase4 placeholder resource: UCF stage.
// These kernels intentionally keep the frame unchanged so host-side wiring can
// be staged without embedding OpenCL C in .cpp.
// -----------------------------------------------------------------------------------------

#ifndef Type
#define Type uchar
#endif

#ifndef bit_depth
#define bit_depth 8
#endif

#ifndef __has_builtin
#define __has_builtin(x) 0
#endif

#if defined(cl_amd_media_ops)
#pragma OPENCL EXTENSION cl_amd_media_ops : enable
#endif

#define KFM_CAT_(a, b) a##b
#define KFM_CAT(a, b) KFM_CAT_(a, b)
#define Type4 KFM_CAT(Type, 4)

#define KFM_UCF_COPY_KERNEL(kernel_name) \
__kernel void kernel_name( \
    __global uchar *dst, \
    const int dstPitch, \
    const __global uchar *src, \
    const int srcPitch, \
    const int width, \
    const int height) { \
    const int x = get_global_id(0); \
    const int y = get_global_id(1); \
    if (x >= width || y >= height) return; \
    const __global Type *pSrc = (const __global Type *)(src + y * srcPitch + x * (int)sizeof(Type)); \
    __global Type *pDst = (__global Type *)(dst + y * dstPitch + x * (int)sizeof(Type)); \
    pDst[0] = pSrc[0]; \
}

KFM_UCF_COPY_KERNEL(kernel_kfm_ucf)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_noise)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_param)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_30)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_24)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_60_flag)
KFM_UCF_COPY_KERNEL(kernel_kfm_ucf_60)

#undef KFM_UCF_COPY_KERNEL

__kernel void kernel_kfm_ucf_field_crop(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const int srcXOffset,
    const int srcYOffset,
    const int srcYStep) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int srcX = x + srcXOffset;
    const int srcY = y * srcYStep + srcYOffset;
    const __global Type *pSrc = (const __global Type *)(src + srcY * srcPitch + srcX * (int)sizeof(Type));
    __global Type *pDst = (__global Type *)(dst + y * dstPitch + x * (int)sizeof(Type));
    pDst[0] = pSrc[0];
}

static inline int kfm_ucf_read_pix(const __global uchar *ptr, const int x, const int y, const int pitch, const int width, const int height) {
    const int ix = clamp(x, 0, width - 1);
    const int iy = clamp(y, 0, height - 1);
    const __global Type *p = (const __global Type *)(ptr + iy * pitch + ix * (int)sizeof(Type));
    return convert_int(p[0]);
}

static inline void kfm_ucf_write_pix(__global uchar *ptr, const int x, const int y, const int pitch, const int value) {
    __global Type *p = (__global Type *)(ptr + y * pitch + x * (int)sizeof(Type));
    p[0] = (Type)value;
}

__kernel void kernel_kfm_ucf_gaussresize_v(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const __global int *offset,
    const __global float *coeff,
    const int filterSize) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int begin = offset[y];
    const int maxValue = (1 << bit_depth) - 1;
    float result = 0.0f;
    for (int i = 0; i < filterSize; i++) {
        result += (float)kfm_ucf_read_pix(src, x, begin + i, srcPitch, width, height) * coeff[y * filterSize + i];
    }
    kfm_ucf_write_pix(dst, x, y, dstPitch, (int)(clamp(result, 0.0f, (float)maxValue) + 0.5f));
}

static inline int kfm_ucf_read_field_crop_pix(
    const __global uchar *src,
    const int x,
    const int y,
    const int srcPitch,
    const int width,
    const int height,
    const int srcXOffset,
    const int srcYOffset,
    const int srcYStep) {
    const int ix = clamp(x, 0, width - 1);
    const int iy = clamp(y, 0, height - 1);
    const int sx = ix + srcXOffset;
    const int sy = iy * srcYStep + srcYOffset;
    const __global Type *p = (const __global Type *)(src + sy * srcPitch + sx * (int)sizeof(Type));
    return convert_int(p[0]);
}

__kernel void kernel_kfm_ucf_field_crop_gaussresize_v(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const int srcXOffset,
    const int srcYOffset,
    const int srcYStep,
    const __global int *offset,
    const __global float *coeff,
    const int filterSize) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int begin = offset[y];
    const int maxValue = (1 << bit_depth) - 1;
    float result = 0.0f;
    for (int i = 0; i < filterSize; i++) {
        result += (float)kfm_ucf_read_field_crop_pix(src, x, begin + i, srcPitch, width, height, srcXOffset, srcYOffset, srcYStep) * coeff[y * filterSize + i];
    }
    kfm_ucf_write_pix(dst, x, y, dstPitch, (int)(clamp(result, 0.0f, (float)maxValue) + 0.5f));
}

__kernel void kernel_kfm_ucf_gaussresize_h(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const __global int *offset,
    const __global float *coeff,
    const int filterSize) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int begin = offset[x];
    const int maxValue = (1 << bit_depth) - 1;
    float result = 0.0f;
    for (int i = 0; i < filterSize; i++) {
        result += (float)kfm_ucf_read_pix(src, begin + i, y, srcPitch, width, height) * coeff[x * filterSize + i];
    }
    kfm_ucf_write_pix(dst, x, y, dstPitch, (int)(clamp(result, 0.0f, (float)maxValue) + 0.5f));
}

static inline int kfm_ucf_read_pix_uv_interleaved(
    const __global uchar *ptr,
    const int chromaX,
    const int channel,
    const int y,
    const int pitch,
    const int chromaWidth,
    const int height) {
    const int ix = clamp(chromaX, 0, chromaWidth - 1);
    const int iy = clamp(y, 0, height - 1);
    const __global Type *p = (const __global Type *)(ptr + iy * pitch + ((ix << 1) + channel) * (int)sizeof(Type));
    return convert_int(p[0]);
}

__kernel void kernel_kfm_ucf_gaussresize_h_uv_interleaved(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const int chromaWidth,
    const __global int *offset,
    const __global float *coeff,
    const int filterSize) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int chromaX = x >> 1;
    const int channel = x & 1;
    const int begin = offset[chromaX];
    const int maxValue = (1 << bit_depth) - 1;
    float result = 0.0f;
    for (int i = 0; i < filterSize; i++) {
        result += (float)kfm_ucf_read_pix_uv_interleaved(src, begin + i, channel, y, srcPitch, chromaWidth, height) * coeff[chromaX * filterSize + i];
    }
    kfm_ucf_write_pix(dst, x, y, dstPitch, (int)(clamp(result, 0.0f, (float)maxValue) + 0.5f));
}

typedef struct {
    ulong noise0;
    ulong noise1;
    ulong noiseR0;
    ulong noiseR1;
    ulong diff0;
    ulong diff1;
} KFMUcfNoiseResult;

static inline int4 kfm_ucf_to_int4(const Type4 v) {
#if bit_depth > 8
    return (int4)(v.x, v.y, v.z, v.w);
#else
    return convert_int4(v);
#endif
}

static inline ulong kfm_ucf_hsum4(const int4 v) {
    return (ulong)(v.x + v.y + v.z + v.w);
}

static inline ulong kfm_ucf_hsum4u(const uint4 v) {
    return (ulong)v.x + (ulong)v.y + (ulong)v.z + (ulong)v.w;
}

static inline int4 kfm_ucf_calc_combe4(const Type4 a, const Type4 b, const Type4 c, const Type4 d, const Type4 e) {
    const int4 diff = kfm_ucf_to_int4(a) + kfm_ucf_to_int4(c) * 4 + kfm_ucf_to_int4(e) - (kfm_ucf_to_int4(b) + kfm_ucf_to_int4(d)) * 3;
    return max(diff, -diff);
}

__kernel void kernel_kfm_ucf_analyze_noise_partial(
    __global KFMUcfNoiseResult *dst,
    const int dstOffset,
    const __global uchar *src0,
    const __global uchar *src1,
    const __global uchar *src2,
    const int srcPitch,
    const int width4,
    const int height) {
    const int groupLinear = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const int localLinear = get_local_id(0) + get_local_size(0) * get_local_id(1);
    const int localSize = get_local_size(0) * get_local_size(1);
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    __local ulong lsum0[512];
    __local ulong lsum1[512];
    __local ulong lsumR0[512];
    __local ulong lsumR1[512];

    ulong sum0 = 0;
    ulong sum1 = 0;
    ulong sumR0 = 0;
    ulong sumR1 = 0;
    if (x < width4 && y < height) {
        const int pitch4 = srcPitch / (int)sizeof(Type4);
        const int off = x + y * pitch4;
        const int4 s0 = kfm_ucf_to_int4(((const __global Type4 *)src0)[off]);
        const int4 s1 = kfm_ucf_to_int4(((const __global Type4 *)src1)[off]);
        const int4 s2 = kfm_ucf_to_int4(((const __global Type4 *)src2)[off]);
        const int neutral = 1 << max(bit_depth - 1, 0);
        sum0 = kfm_ucf_hsum4u(abs(s0 - neutral));
        sum1 = kfm_ucf_hsum4u(abs(s1 - neutral));
        sumR0 = kfm_ucf_hsum4u(abs(s1 - s0));
        sumR1 = kfm_ucf_hsum4u(abs(s2 - s1));
    }

    lsum0[localLinear] = sum0;
    lsum1[localLinear] = sum1;
    lsumR0[localLinear] = sumR0;
    lsumR1[localLinear] = sumR1;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int step = localSize >> 1; step > 0; step >>= 1) {
        if (localLinear < step) {
            lsum0[localLinear] += lsum0[localLinear + step];
            lsum1[localLinear] += lsum1[localLinear + step];
            lsumR0[localLinear] += lsumR0[localLinear + step];
            lsumR1[localLinear] += lsumR1[localLinear + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (localLinear == 0) {
        KFMUcfNoiseResult result;
        result.noise0 = lsum0[0];
        result.noise1 = lsum1[0];
        result.noiseR0 = lsumR0[0];
        result.noiseR1 = lsumR1[0];
        result.diff0 = 0;
        result.diff1 = 0;
        dst[dstOffset + groupLinear] = result;
    }
}

__kernel void kernel_kfm_ucf_analyze_diff_partial(
    __global KFMUcfNoiseResult *dst,
    const int dstOffset,
    const __global uchar *src0,
    const __global uchar *src1,
    const int srcPitch,
    const int width4,
    const int height,
    const int srcYOffset) {
    const int groupLinear = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    const int localLinear = get_local_id(0) + get_local_size(0) * get_local_id(1);
    const int localSize = get_local_size(0) * get_local_size(1);
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    __local ulong ldiff0[512];
    __local ulong ldiff1[512];

    ulong sum0 = 0;
    ulong sum1 = 0;
    if (x < width4 && y < height) {
        const int pitch4 = srcPitch / (int)sizeof(Type4);
        const __global Type4 *f0 = (const __global Type4 *)src0;
        const __global Type4 *f1 = (const __global Type4 *)src1;
        const int yy = y + srcYOffset;
        const Type4 a0 = f0[x + (yy - 2) * pitch4];
        const Type4 b0 = f0[x + (yy - 1) * pitch4];
        const Type4 c0 = f0[x + yy * pitch4];
        const Type4 d0 = f0[x + (yy + 1) * pitch4];
        const Type4 e0 = f0[x + (yy + 2) * pitch4];
        sum0 = kfm_ucf_hsum4(kfm_ucf_calc_combe4(a0, b0, c0, d0, e0));

        if (y & 1) {
            const Type4 a = f0[x + (yy - 2) * pitch4];
            const Type4 b = f1[x + (yy - 1) * pitch4];
            const Type4 c = f0[x + yy * pitch4];
            const Type4 d = f1[x + (yy + 1) * pitch4];
            const Type4 e = f0[x + (yy + 2) * pitch4];
            sum1 = kfm_ucf_hsum4(kfm_ucf_calc_combe4(a, b, c, d, e));
        } else {
            const Type4 a = f1[x + (yy - 2) * pitch4];
            const Type4 b = f0[x + (yy - 1) * pitch4];
            const Type4 c = f1[x + yy * pitch4];
            const Type4 d = f0[x + (yy + 1) * pitch4];
            const Type4 e = f1[x + (yy + 2) * pitch4];
            sum1 = kfm_ucf_hsum4(kfm_ucf_calc_combe4(a, b, c, d, e));
        }
    }

    ldiff0[localLinear] = sum0;
    ldiff1[localLinear] = sum1;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int step = localSize >> 1; step > 0; step >>= 1) {
        if (localLinear < step) {
            ldiff0[localLinear] += ldiff0[localLinear + step];
            ldiff1[localLinear] += ldiff1[localLinear + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (localLinear == 0) {
        KFMUcfNoiseResult result;
        result.noise0 = 0;
        result.noise1 = 0;
        result.noiseR0 = 0;
        result.noiseR1 = 0;
        result.diff0 = ldiff0[0];
        result.diff1 = ldiff1[0];
        dst[dstOffset + groupLinear] = result;
    }
}

static inline int kfm_ucf_limiter(const int x, const int neutral, const int maxValue, const int nmin, const int range) {
    if (x == neutral) {
        return neutral;
    }
    if (x < neutral) {
        return (((neutral - 1 - range) < x) & (x < (neutral - nmin))) ? 0 : ((56 * neutral) >> 7);
    }
    return (((neutral + nmin) < x) & (x < (neutral + 1 + range))) ? maxValue : ((199 * neutral) >> 7);
}

__kernel void kernel_kfm_ucf_noise_limit(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const __global uchar *noise,
    const int noisePitch,
    const int width,
    const int height,
    const int nmin,
    const int range) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const __global Type *pSrc = (const __global Type *)(src + y * srcPitch + x * (int)sizeof(Type));
    const __global Type *pNoise = (const __global Type *)(noise + y * noisePitch + x * (int)sizeof(Type));
    __global Type *pDst = (__global Type *)(dst + y * dstPitch + x * (int)sizeof(Type));

    const int neutral = 1 << max(bit_depth - 1, 0);
    const int maxValue = (1 << bit_depth) - 1;
    const int v = (convert_int(pSrc[0]) - convert_int(pNoise[0]) + neutral * 2) >> 1;
    const int scaledNmin = nmin << max(bit_depth - 8, 0);
    const int scaledRange = range << max(bit_depth - 8, 0);
    pDst[0] = (Type)clamp(kfm_ucf_limiter(v, neutral, maxValue, scaledNmin, scaledRange), 0, maxValue);
}

__kernel void kernel_kfm_ucf_source_crop_noise_limit(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const __global uchar *noise,
    const int noisePitch,
    const int width,
    const int height,
    const int srcXOffset,
    const int srcYOffset,
    const int srcYStep,
    const int nmin,
    const int range) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int sx = x + srcXOffset;
    const int sy = y * srcYStep + srcYOffset;
    const __global Type *pSrc = (const __global Type *)(src + sy * srcPitch + sx * (int)sizeof(Type));
    const __global Type *pNoise = (const __global Type *)(noise + y * noisePitch + x * (int)sizeof(Type));
    __global Type *pDst = (__global Type *)(dst + y * dstPitch + x * (int)sizeof(Type));

    const int neutral = 1 << max(bit_depth - 1, 0);
    const int maxValue = (1 << bit_depth) - 1;
    const int v = (convert_int(pSrc[0]) - convert_int(pNoise[0]) + neutral * 2) >> 1;
    const int scaledNmin = nmin << max(bit_depth - 8, 0);
    const int scaledRange = range << max(bit_depth - 8, 0);
    pDst[0] = (Type)clamp(kfm_ucf_limiter(v, neutral, maxValue, scaledNmin, scaledRange), 0, maxValue);
}

// V段の整数丸めをタイル内で済ませ、H段とnoise limitまで中間画像を作らず実行する。
// 左右8画素の余裕は端で片側へ寄る9 tapとUVインターリーブにも対応する。
#if bit_depth > 8
typedef ulong KFMUcfPacked4;
#define KFM_UCF_PACK4(v) as_ulong(v)
#define KFM_UCF_UNPACK4(v) as_ushort4(v)
#else
typedef uint KFMUcfPacked4;
#define KFM_UCF_PACK4(v) as_uint(v)
#define KFM_UCF_UNPACK4(v) as_uchar4(v)
#endif

#define KFM_TO_TYPE4(v) KFM_CAT(convert_, Type4)(v)

static inline int4 kfm_ucf_limiter4(const int4 x, const int neutral, const int maxValue, const int nmin, const int range) {
    const int4 low = select((int4)((56 * neutral) >> 7), (int4)0,
        ((neutral - 1 - range) < x) & (x < (neutral - nmin)));
    const int4 high = select((int4)((199 * neutral) >> 7), (int4)maxValue,
        ((neutral + nmin) < x) & (x < (neutral + 1 + range)));
    return select(select(high, low, x < neutral), (int4)neutral, x == neutral);
}

// 1 work-itemで横4画素を扱い、V段と入出力のアドレス計算をまとめる。
static inline void kfm_ucf_preprocess(
    __global uchar *dst, const int dstPitch,
    const __global uchar *src, const int srcPitch,
    const int width, const int height,
    const int srcXOffset, const int srcYOffset, const int srcYStep, const int channels,
    const __global int *offsetV, const __global float *coeffV,
    const __global int *offsetH, const __global float *coeffH,
    const int nmin, const int range, __local Type vertical[4][152]) {
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int x = get_global_id(0) * 4;
    const int y = get_global_id(1);
    const int baseX = get_group_id(0) * 128;
    const int channelShift = channels == 2 ? 1 : 0;
    const int planeWidth = width >> channelShift;
    const int tileBegin = offsetH[baseX >> channelShift];
    const int tileEnd = min(offsetH[min((baseX + 127) >> channelShift, planeWidth - 1)] + 9, planeWidth);
    // source上のpackedロードを揃える。余分な左端画素はH段から参照しない。
    const int tileOrigin = ((tileBegin * channels + srcXOffset) & ~3) - srcXOffset;
    const int tileWidth = tileEnd * channels - tileOrigin;
    const int maxValue = (1 << bit_depth) - 1;
    const int4 hx = min((int4)(x, x + 1, x + 2, x + 3) >> channelShift, (int4)(planeWidth - 1));
    if (y < height) {
        const int begin = offsetV[y];
        float cv[9];
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            cv[i] = coeffV[y * 9 + i];
        }
        for (int tx = lx * 4; tx < tileWidth; tx += 128) {
            const int vx = tileOrigin + tx;
            float4 result = 0.0f;
            #pragma unroll
            for (int i = 0; i < 9; i++) {
                const int iy = (height >= 9) ? begin + i : min(begin + i, height - 1);
                const int sy = iy * srcYStep + srcYOffset;
                const __global Type *p = (const __global Type *)(src + sy * srcPitch) + srcXOffset;
                Type4 pixels;
                if ((srcPitch & ((int)sizeof(KFMUcfPacked4) - 1)) == 0) {
                    const __global KFMUcfPacked4 *packed = (const __global KFMUcfPacked4 *)(src + sy * srcPitch);
                    pixels = KFM_UCF_UNPACK4(packed[(vx + srcXOffset) >> 2]);
                } else {
                    pixels = vx + 3 < width ? vload4(0, p + vx)
                        : (Type4)(p[min(vx, width - 1)], p[min(vx + 1, width - 1)],
                            p[min(vx + 2, width - 1)], p[min(vx + 3, width - 1)]);
                }
                result += convert_float4(pixels) * cv[i];
            }
            ((__local KFMUcfPacked4 *)vertical[ly])[tx >> 2] = KFM_UCF_PACK4(KFM_TO_TYPE4(convert_int4(clamp(result, (float4)0.0f, (float4)maxValue) + 0.5f)));
        }
    }
    // V結果をここで同期する。
    barrier(CLK_LOCAL_MEM_FENCE);
    if (x >= width || y >= height) return;
    const int4 begin = (int4)(offsetH[hx.s0], offsetH[hx.s1], offsetH[hx.s2], offsetH[hx.s3]);
    const int4 channel = (int4)(x, x + 1, x + 2, x + 3) & (channels - 1);
    const bool contiguous = x + 3 < width && begin.s3 == begin.s0 + (3 >> channelShift);
    const int coeffPitch = (planeWidth + 3) & ~3;
    float4 result = 0.0f;
#if bit_depth <= 8 && defined(__ENDIAN_LITTLE__)
    if (contiguous && channels == 1) {
        // 連続12バイトを最初に最大4個の32-bit SLMロードでレジスタ(a0,a1,a2)へ揃えることで、
        // 9-tap水平ループ内の18回SLMロードとシフト分岐を排除する。
        const int ix0 = begin.s0 - tileOrigin;
        const int wIdx = ix0 >> 2;
        const uint s = (uint)((ix0 & 3) * 8);
        const __local uint *packed = (const __local uint *)vertical[ly];
        const uint w0 = packed[wIdx + 0];
        const uint w1 = packed[wIdx + 1];
        const uint w2 = packed[wIdx + 2];
        const uint w3 = (s != 0u) ? packed[wIdx + 3] : 0u;
        const uint rs = 32u - s;
        const uint a0 = (s == 0u) ? w0 : ((w0 >> s) | (w1 << rs));
        const uint a1 = (s == 0u) ? w1 : ((w1 >> s) | (w2 << rs));
        const uint a2 = (s == 0u) ? w2 : ((w2 >> s) | (w3 << rs));
        const uint taps[9] = {
            a0,
            (a0 >> 8)  | (a1 << 24),
            (a0 >> 16) | (a1 << 16),
            (a0 >> 24) | (a1 << 8),
            a1,
            (a1 >> 8)  | (a2 << 24),
            (a1 >> 16) | (a2 << 16),
            (a1 >> 24) | (a2 << 8),
            a2
        };
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            const float4 coeff = vload4(0, coeffH + i * coeffPitch + x);
            result += convert_float4(as_uchar4(taps[i])) * coeff;
        }
    } else
#endif
    {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            Type4 pixels;
            if (contiguous) {
                const int ix = (begin.s0 + i) * channels - tileOrigin;
                const __local KFMUcfPacked4 *packed = (const __local KFMUcfPacked4 *)vertical[ly];
                const int shift = (ix & 3) * (int)sizeof(Type) * 8;
                const KFMUcfPacked4 lo = packed[ix >> 2];
#ifdef __ENDIAN_LITTLE__
                const KFMUcfPacked4 value = shift == 0 ? lo
                    : (lo >> shift) | (packed[(ix >> 2) + 1] << ((int)sizeof(KFMUcfPacked4) * 8 - shift));
#else
                const KFMUcfPacked4 value = shift == 0 ? lo
                    : (lo << shift) | (packed[(ix >> 2) + 1] >> ((int)sizeof(KFMUcfPacked4) * 8 - shift));
#endif
                pixels = KFM_UCF_UNPACK4(value);
            } else {
                const int4 ix = min(begin + i, (int4)(planeWidth - 1)) * channels + channel - tileOrigin;
                pixels = (Type4)(vertical[ly][ix.s0], vertical[ly][ix.s1], vertical[ly][ix.s2], vertical[ly][ix.s3]);
            }
            const float4 coeff = channels == 1 ? vload4(0, coeffH + i * coeffPitch + x)
                : vload2(0, coeffH + i * coeffPitch + (x >> 1)).s0011;
            result += convert_float4(pixels) * coeff;
        }
    }
    const int4 noise = convert_int4(clamp(result, (float4)0.0f, (float4)maxValue) + 0.5f);
    const __global Type *original = (const __global Type *)(src + (y * srcYStep + srcYOffset) * srcPitch) + srcXOffset;
    const Type4 original4 = x + 3 < width ? vload4(0, original + x)
        : (Type4)(original[min(x, width - 1)], original[min(x + 1, width - 1)],
            original[min(x + 2, width - 1)], original[min(x + 3, width - 1)]);
    const int neutral = 1 << (bit_depth - 1);
    const int4 value = (convert_int4(original4) - noise + neutral * 2) >> 1;
    const int scaledNmin = nmin << max(bit_depth - 8, 0);
    const int scaledRange = range << max(bit_depth - 8, 0);
    const Type4 limited = KFM_TO_TYPE4(clamp(kfm_ucf_limiter4(value, neutral, maxValue, scaledNmin, scaledRange), (int4)0, (int4)maxValue));
    __global Type *out = (__global Type *)(dst + y * dstPitch);
    if (x + 3 < width) {
        if ((dstPitch & ((int)sizeof(KFMUcfPacked4) - 1)) == 0) {
            ((__global KFMUcfPacked4 *)out)[x >> 2] = KFM_UCF_PACK4(limited);
        } else {
            vstore4(limited, 0, out + x);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            if (x + i < width) out[x + i] = limited[i];
        }
    }
}

// 8bit 平面向け分離4画素並列高速パス:
// 1) 64スレッド x 4列 = 256列 (出力240列 + 左右halo最大16列) を1行ずつストリーミングで4B整列uintロードし、
//    sample[12]/origTileを廃止してライブレジスタとSLM(2,208B->1,168B)を大幅削減
// 2) coeffV(36 float)をSLMへ1度だけキャッシュし、36回のグローバル再読込を排除
// 3) H段では4列分のfloat4スライディング窓(c0..c3)でuchar->float変換を144回->48回(1/3)へ削減し、出力は4B一括ストア
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void kernel_kfm_ucf_preprocess_fast8(
    __global uchar *dst, const int dstPitch,
    const __global uchar *src, const int srcPitch,
    const int width, const int height,
    const int srcXOffset, const int srcYOffset, const int srcYStep,
    const __global int *offsetV, const __global float *coeffV,
    const __global int *offsetH, const __global float *coeffH,
    const int nmin, const int range) {
#if bit_depth == 8
    __local uint tile[256];
    __local float lCoeffV[36];
    const int lane = (int)get_local_id(0);
    const int baseX = (int)get_group_id(0) * 240;
    const int y = (int)get_group_id(1) * 4;
    if (y >= height || baseX >= width) {
        return;
    }
    const int origin = offsetH[baseX];
    const int alignedOrigin = max(origin & ~3, 0);
    const int begin0 = offsetV[y];
    const int fastV = (y + 3 < height && offsetV[y + 3] == begin0 + 3);

    if (fastV && lane < 36) {
        lCoeffV[lane] = coeffV[y * 9 + lane];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int colBase = alignedOrigin + lane * 4;
    if (fastV) {
        float4 v0 = (float4)0.0f, v1 = (float4)0.0f, v2 = (float4)0.0f, v3 = (float4)0.0f;
        const int alignedLoad = (colBase + 3 < width) && (((srcPitch | srcXOffset) & 3) == 0);
        if (alignedLoad) {
            const int sx = colBase + srcXOffset;
            #pragma unroll
            for (int i = 0; i < 12; i++) {
                const float4 px = convert_float4(as_uchar4(*(const __global uint *)(src + ((begin0 + i) * srcYStep + srcYOffset) * srcPitch + sx)));
                if (i < 9)               v0 = fma(px, (float4)lCoeffV[ 0 + i    ], v0);
                if (i >= 1 && i < 10)    v1 = fma(px, (float4)lCoeffV[ 9 + i - 1], v1);
                if (i >= 2 && i < 11)    v2 = fma(px, (float4)lCoeffV[18 + i - 2], v2);
                if (i >= 3)              v3 = fma(px, (float4)lCoeffV[27 + i - 3], v3);
            }
        } else {
            const int sx0 = min(width - 1, colBase + 0) + srcXOffset;
            const int sx1 = min(width - 1, colBase + 1) + srcXOffset;
            const int sx2 = min(width - 1, colBase + 2) + srcXOffset;
            const int sx3 = min(width - 1, colBase + 3) + srcXOffset;
            __attribute__((opencl_unroll_hint(1)))
            for (int i = 0; i < 12; i++) {
                const __global uchar *rowPtr = src + ((begin0 + i) * srcYStep + srcYOffset) * srcPitch;
                const float4 px = convert_float4((uchar4)(rowPtr[sx0], rowPtr[sx1], rowPtr[sx2], rowPtr[sx3]));
                if (i < 9)               v0 = fma(px, (float4)lCoeffV[ 0 + i    ], v0);
                if (i >= 1 && i < 10)    v1 = fma(px, (float4)lCoeffV[ 9 + i - 1], v1);
                if (i >= 2 && i < 11)    v2 = fma(px, (float4)lCoeffV[18 + i - 2], v2);
                if (i >= 3)              v3 = fma(px, (float4)lCoeffV[27 + i - 3], v3);
            }
        }
        const uchar4 u0 = convert_uchar4(convert_int4(clamp(v0, 0.0f, 255.0f) + 0.5f));
        const uchar4 u1 = convert_uchar4(convert_int4(clamp(v1, 0.0f, 255.0f) + 0.5f));
        const uchar4 u2 = convert_uchar4(convert_int4(clamp(v2, 0.0f, 255.0f) + 0.5f));
        const uchar4 u3 = convert_uchar4(convert_int4(clamp(v3, 0.0f, 255.0f) + 0.5f));
        tile[lane * 4 + 0] = as_uint((uchar4)(u0.x, u1.x, u2.x, u3.x));
        tile[lane * 4 + 1] = as_uint((uchar4)(u0.y, u1.y, u2.y, u3.y));
        tile[lane * 4 + 2] = as_uint((uchar4)(u0.z, u1.z, u2.z, u3.z));
        tile[lane * 4 + 3] = as_uint((uchar4)(u0.w, u1.w, u2.w, u3.w));
    } else {
        const int sx0 = min(width - 1, colBase + 0) + srcXOffset;
        const int sx1 = min(width - 1, colBase + 1) + srcXOffset;
        const int sx2 = min(width - 1, colBase + 2) + srcXOffset;
        const int sx3 = min(width - 1, colBase + 3) + srcXOffset;
        uchar4 uRows[4];
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 4; r++) {
            const int row = min(y + r, height - 1);
            const int beginR = offsetV[row];
            float4 sum = (float4)0.0f;
            __attribute__((opencl_unroll_hint(1)))
            for (int i = 0; i < 9; i++) {
                const int iy = min(beginR + i, height - 1);
                const __global uchar *rowPtr = src + (iy * srcYStep + srcYOffset) * srcPitch;
                const uchar4 px = (uchar4)(rowPtr[sx0], rowPtr[sx1], rowPtr[sx2], rowPtr[sx3]);
                sum = fma(convert_float4(px), (float4)coeffV[row * 9 + i], sum);
            }
            uRows[r] = convert_uchar4(convert_int4(clamp(sum, 0.0f, 255.0f) + 0.5f));
        }
        tile[lane * 4 + 0] = as_uint((uchar4)(uRows[0].x, uRows[1].x, uRows[2].x, uRows[3].x));
        tile[lane * 4 + 1] = as_uint((uchar4)(uRows[0].y, uRows[1].y, uRows[2].y, uRows[3].y));
        tile[lane * 4 + 2] = as_uint((uchar4)(uRows[0].z, uRows[1].z, uRows[2].z, uRows[3].z));
        tile[lane * 4 + 3] = as_uint((uchar4)(uRows[0].w, uRows[1].w, uRows[2].w, uRows[3].w));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane >= 60) {
        return;
    }
    const int x = baseX + lane * 4;
    if (x >= width) {
        return;
    }
    const int stride = (width + 3) & ~3;
    const int start0 = offsetH[x] - alignedOrigin;
    const int fastH = (x + 3 < width) && (y + 3 < height) && ((dstPitch & 3) == 0)
        && (offsetH[x + 3] == offsetH[x] + 3) && (start0 >= 0) && (start0 + 11 < 256);
    if (fastH) {
        // 4列分のfloat4スライディング窓により、uchar->float変換を9x16=144回から12x4=48回へ削減する。
        float4 c0 = convert_float4(as_uchar4(tile[start0 + 0]));
        float4 c1 = convert_float4(as_uchar4(tile[start0 + 1]));
        float4 c2 = convert_float4(as_uchar4(tile[start0 + 2]));
        float4 sum0 = (float4)0.0f, sum1 = (float4)0.0f, sum2 = (float4)0.0f, sum3 = (float4)0.0f;
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            const float4 c3 = convert_float4(as_uchar4(tile[start0 + i + 3]));
            const float4 cH = vload4(0, coeffH + i * stride + x);
            sum0 = fma((float4)(c0.x, c1.x, c2.x, c3.x), cH, sum0);
            sum1 = fma((float4)(c0.y, c1.y, c2.y, c3.y), cH, sum1);
            sum2 = fma((float4)(c0.z, c1.z, c2.z, c3.z), cH, sum2);
            sum3 = fma((float4)(c0.w, c1.w, c2.w, c3.w), cH, sum3);
            c0 = c1; c1 = c2; c2 = c3;
        }
        const int4 n0 = convert_int4(clamp(sum0, 0.0f, 255.0f) + 0.5f);
        const int4 n1 = convert_int4(clamp(sum1, 0.0f, 255.0f) + 0.5f);
        const int4 n2 = convert_int4(clamp(sum2, 0.0f, 255.0f) + 0.5f);
        const int4 n3 = convert_int4(clamp(sum3, 0.0f, 255.0f) + 0.5f);
        uchar4 o0, o1, o2, o3;
        if (((srcPitch | srcXOffset) & 3) == 0) {
            const int sx = x + srcXOffset;
            o0 = as_uchar4(*(const __global uint *)(src + ((y + 0) * srcYStep + srcYOffset) * srcPitch + sx));
            o1 = as_uchar4(*(const __global uint *)(src + ((y + 1) * srcYStep + srcYOffset) * srcPitch + sx));
            o2 = as_uchar4(*(const __global uint *)(src + ((y + 2) * srcYStep + srcYOffset) * srcPitch + sx));
            o3 = as_uchar4(*(const __global uint *)(src + ((y + 3) * srcYStep + srcYOffset) * srcPitch + sx));
        } else {
            o0 = vload4(0, src + ((y + 0) * srcYStep + srcYOffset) * srcPitch + x + srcXOffset);
            o1 = vload4(0, src + ((y + 1) * srcYStep + srcYOffset) * srcPitch + x + srcXOffset);
            o2 = vload4(0, src + ((y + 2) * srcYStep + srcYOffset) * srcPitch + x + srcXOffset);
            o3 = vload4(0, src + ((y + 3) * srcYStep + srcYOffset) * srcPitch + x + srcXOffset);
        }
        const uchar4 out0 = convert_uchar4(kfm_ucf_limiter4((convert_int4(o0) - n0 + 256) >> 1, 128, 255, nmin, range));
        const uchar4 out1 = convert_uchar4(kfm_ucf_limiter4((convert_int4(o1) - n1 + 256) >> 1, 128, 255, nmin, range));
        const uchar4 out2 = convert_uchar4(kfm_ucf_limiter4((convert_int4(o2) - n2 + 256) >> 1, 128, 255, nmin, range));
        const uchar4 out3 = convert_uchar4(kfm_ucf_limiter4((convert_int4(o3) - n3 + 256) >> 1, 128, 255, nmin, range));
        *((__global uint *)(dst + (y + 0) * dstPitch + x)) = as_uint(out0);
        *((__global uint *)(dst + (y + 1) * dstPitch + x)) = as_uint(out1);
        *((__global uint *)(dst + (y + 2) * dstPitch + x)) = as_uint(out2);
        *((__global uint *)(dst + (y + 3) * dstPitch + x)) = as_uint(out3);
        return;
    }

    for (int c = 0; c < 4; c++) {
        const int px = x + c;
        if (px >= width) break;
        const int start = offsetH[px] - alignedOrigin;
        float4 sum = (float4)0.0f;
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            sum = fma(convert_float4(as_uchar4(tile[start + i])), (float4)coeffH[i * stride + px], sum);
        }
        const int4 noise = convert_int4(clamp(sum, 0.0f, 255.0f) + 0.5f);
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (y + r < height) {
                const int original = (int)src[((y + r) * srcYStep + srcYOffset) * srcPitch + px + srcXOffset];
                dst[(y + r) * dstPitch + px] = (uchar)kfm_ucf_limiter((original - noise[r] + 256) >> 1, 128, 255, nmin, range);
            }
        }
    }
#endif
}

// 8bit 3プレーン平面形式(YV12等)向け2フィールド×3プレーン(計6枚)一括UCF前処理。
#if bit_depth == 8 && defined(KFM_UCF_PREPROCESS_BTI) && KFM_UCF_PREPROCESS_BTI
// 実行時ポインタ選択によるstateless(a64)化を防ぐため、各プレーン引数から直接BTIアクセスするヘルパ。
static inline void kfm_ucf_preprocess_fast8_plane_bti(
    __global uchar *dst0, __global uchar *dst1, const int useDst1,
    const int dstPitch,
    const __global uchar *src, const int srcPitch,
    const int width, const int height,
    const int srcXOffset, const int srcYOffset,
    const __global int *offsetV, const __global float *coeffV,
    const __global int *offsetH, const __global float *coeffH,
    const int gx, const int gy,
    const int nmin, const int range,
    __local uint *tile, __local float *lCoeffV) {
    const int lane = (int)get_local_id(0);
    const int baseX = gx * 240;
    const int y = gy * 4;
    if (y >= height || baseX >= width) {
        return;
    }
    const int origin = offsetH[baseX];
    const int alignedOrigin = max(origin & ~3, 0);
    const int begin0 = offsetV[y];
    const int fastV = (y + 3 < height && offsetV[y + 3] == begin0 + 3);

    if (fastV && lane < 36) {
        lCoeffV[lane] = coeffV[y * 9 + lane];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int colBase = alignedOrigin + lane * 4;
    if (fastV) {
        float4 v0 = (float4)0.0f, v1 = (float4)0.0f, v2 = (float4)0.0f, v3 = (float4)0.0f;
        const int alignedLoad = (colBase + 3 < width) && (((srcPitch | srcXOffset) & 3) == 0);
        if (alignedLoad) {
            const int sx = colBase + srcXOffset;
            #pragma unroll
            for (int i = 0; i < 12; i++) {
                const float4 px = convert_float4(as_uchar4(*(const __global uint *)(src + ((begin0 + i) * 2 + srcYOffset) * srcPitch + sx)));
                if (i < 9)               v0 = fma(px, (float4)lCoeffV[ 0 + i    ], v0);
                if (i >= 1 && i < 10)    v1 = fma(px, (float4)lCoeffV[ 9 + i - 1], v1);
                if (i >= 2 && i < 11)    v2 = fma(px, (float4)lCoeffV[18 + i - 2], v2);
                if (i >= 3)              v3 = fma(px, (float4)lCoeffV[27 + i - 3], v3);
            }
        } else {
            const int sx0 = min(width - 1, colBase + 0) + srcXOffset;
            const int sx1 = min(width - 1, colBase + 1) + srcXOffset;
            const int sx2 = min(width - 1, colBase + 2) + srcXOffset;
            const int sx3 = min(width - 1, colBase + 3) + srcXOffset;
            __attribute__((opencl_unroll_hint(1)))
            for (int i = 0; i < 12; i++) {
                const __global uchar *rowPtr = src + ((begin0 + i) * 2 + srcYOffset) * srcPitch;
                const float4 px = convert_float4((uchar4)(rowPtr[sx0], rowPtr[sx1], rowPtr[sx2], rowPtr[sx3]));
                if (i < 9)               v0 = fma(px, (float4)lCoeffV[ 0 + i    ], v0);
                if (i >= 1 && i < 10)    v1 = fma(px, (float4)lCoeffV[ 9 + i - 1], v1);
                if (i >= 2 && i < 11)    v2 = fma(px, (float4)lCoeffV[18 + i - 2], v2);
                if (i >= 3)              v3 = fma(px, (float4)lCoeffV[27 + i - 3], v3);
            }
        }
        const uchar4 u0 = convert_uchar4(convert_int4(clamp(v0, 0.0f, 255.0f) + 0.5f));
        const uchar4 u1 = convert_uchar4(convert_int4(clamp(v1, 0.0f, 255.0f) + 0.5f));
        const uchar4 u2 = convert_uchar4(convert_int4(clamp(v2, 0.0f, 255.0f) + 0.5f));
        const uchar4 u3 = convert_uchar4(convert_int4(clamp(v3, 0.0f, 255.0f) + 0.5f));
        tile[lane * 4 + 0] = as_uint((uchar4)(u0.x, u1.x, u2.x, u3.x));
        tile[lane * 4 + 1] = as_uint((uchar4)(u0.y, u1.y, u2.y, u3.y));
        tile[lane * 4 + 2] = as_uint((uchar4)(u0.z, u1.z, u2.z, u3.z));
        tile[lane * 4 + 3] = as_uint((uchar4)(u0.w, u1.w, u2.w, u3.w));
    } else {
        const int sx0 = min(width - 1, colBase + 0) + srcXOffset;
        const int sx1 = min(width - 1, colBase + 1) + srcXOffset;
        const int sx2 = min(width - 1, colBase + 2) + srcXOffset;
        const int sx3 = min(width - 1, colBase + 3) + srcXOffset;
        uchar4 uRows[4];
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 4; r++) {
            const int row = min(y + r, height - 1);
            const int beginR = offsetV[row];
            float4 sum = (float4)0.0f;
            __attribute__((opencl_unroll_hint(1)))
            for (int i = 0; i < 9; i++) {
                const int iy = min(beginR + i, height - 1);
                const __global uchar *rowPtr = src + (iy * 2 + srcYOffset) * srcPitch;
                const uchar4 px = (uchar4)(rowPtr[sx0], rowPtr[sx1], rowPtr[sx2], rowPtr[sx3]);
                sum = fma(convert_float4(px), (float4)coeffV[row * 9 + i], sum);
            }
            uRows[r] = convert_uchar4(convert_int4(clamp(sum, 0.0f, 255.0f) + 0.5f));
        }
        tile[lane * 4 + 0] = as_uint((uchar4)(uRows[0].x, uRows[1].x, uRows[2].x, uRows[3].x));
        tile[lane * 4 + 1] = as_uint((uchar4)(uRows[0].y, uRows[1].y, uRows[2].y, uRows[3].y));
        tile[lane * 4 + 2] = as_uint((uchar4)(uRows[0].z, uRows[1].z, uRows[2].z, uRows[3].z));
        tile[lane * 4 + 3] = as_uint((uchar4)(uRows[0].w, uRows[1].w, uRows[2].w, uRows[3].w));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane >= 60) {
        return;
    }
    const int x = baseX + lane * 4;
    if (x >= width) {
        return;
    }
    const int stride = (width + 3) & ~3;
    const int start0 = offsetH[x] - alignedOrigin;
    const int fastH = (x + 3 < width) && (y + 3 < height) && ((dstPitch & 3) == 0)
        && (offsetH[x + 3] == offsetH[x] + 3) && (start0 >= 0) && (start0 + 11 < 256);
    if (fastH) {
        float4 c0 = convert_float4(as_uchar4(tile[start0 + 0]));
        float4 c1 = convert_float4(as_uchar4(tile[start0 + 1]));
        float4 c2 = convert_float4(as_uchar4(tile[start0 + 2]));
        float4 sum0 = (float4)0.0f, sum1 = (float4)0.0f, sum2 = (float4)0.0f, sum3 = (float4)0.0f;
        const int stride4 = stride >> 2;
        const int x4 = x >> 2;
        const __global float4 *coeffH4 = (const __global float4 *)coeffH;
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            const float4 c3 = convert_float4(as_uchar4(tile[start0 + i + 3]));
            const float4 cH = coeffH4[i * stride4 + x4];
            sum0 = fma((float4)(c0.x, c1.x, c2.x, c3.x), cH, sum0);
            sum1 = fma((float4)(c0.y, c1.y, c2.y, c3.y), cH, sum1);
            sum2 = fma((float4)(c0.z, c1.z, c2.z, c3.z), cH, sum2);
            sum3 = fma((float4)(c0.w, c1.w, c2.w, c3.w), cH, sum3);
            c0 = c1; c1 = c2; c2 = c3;
        }
        const int4 n0 = convert_int4(clamp(sum0, 0.0f, 255.0f) + 0.5f);
        const int4 n1 = convert_int4(clamp(sum1, 0.0f, 255.0f) + 0.5f);
        const int4 n2 = convert_int4(clamp(sum2, 0.0f, 255.0f) + 0.5f);
        const int4 n3 = convert_int4(clamp(sum3, 0.0f, 255.0f) + 0.5f);
        uchar4 o0, o1, o2, o3;
        if (((srcPitch | srcXOffset) & 3) == 0) {
            const int sx = x + srcXOffset;
            o0 = as_uchar4(*(const __global uint *)(src + ((y + 0) * 2 + srcYOffset) * srcPitch + sx));
            o1 = as_uchar4(*(const __global uint *)(src + ((y + 1) * 2 + srcYOffset) * srcPitch + sx));
            o2 = as_uchar4(*(const __global uint *)(src + ((y + 2) * 2 + srcYOffset) * srcPitch + sx));
            o3 = as_uchar4(*(const __global uint *)(src + ((y + 3) * 2 + srcYOffset) * srcPitch + sx));
        } else {
            o0 = vload4(0, src + ((y + 0) * 2 + srcYOffset) * srcPitch + x + srcXOffset);
            o1 = vload4(0, src + ((y + 1) * 2 + srcYOffset) * srcPitch + x + srcXOffset);
            o2 = vload4(0, src + ((y + 2) * 2 + srcYOffset) * srcPitch + x + srcXOffset);
            o3 = vload4(0, src + ((y + 3) * 2 + srcYOffset) * srcPitch + x + srcXOffset);
        }
        const uint w0 = as_uint(convert_uchar4(kfm_ucf_limiter4((convert_int4(o0) - n0 + 256) >> 1, 128, 255, nmin, range)));
        const uint w1 = as_uint(convert_uchar4(kfm_ucf_limiter4((convert_int4(o1) - n1 + 256) >> 1, 128, 255, nmin, range)));
        const uint w2 = as_uint(convert_uchar4(kfm_ucf_limiter4((convert_int4(o2) - n2 + 256) >> 1, 128, 255, nmin, range)));
        const uint w3 = as_uint(convert_uchar4(kfm_ucf_limiter4((convert_int4(o3) - n3 + 256) >> 1, 128, 255, nmin, range)));
        if (!useDst1) {
            *((__global uint *)(dst0 + (y + 0) * dstPitch + x)) = w0;
            *((__global uint *)(dst0 + (y + 1) * dstPitch + x)) = w1;
            *((__global uint *)(dst0 + (y + 2) * dstPitch + x)) = w2;
            *((__global uint *)(dst0 + (y + 3) * dstPitch + x)) = w3;
        } else {
            *((__global uint *)(dst1 + (y + 0) * dstPitch + x)) = w0;
            *((__global uint *)(dst1 + (y + 1) * dstPitch + x)) = w1;
            *((__global uint *)(dst1 + (y + 2) * dstPitch + x)) = w2;
            *((__global uint *)(dst1 + (y + 3) * dstPitch + x)) = w3;
        }
        return;
    }

    __attribute__((opencl_unroll_hint(1)))
    for (int c = 0; c < 4; c++) {
        const int px = x + c;
        if (px >= width) break;
        const int start = offsetH[px] - alignedOrigin;
        float4 sum = (float4)0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (int i = 0; i < 9; i++) {
            sum = fma(convert_float4(as_uchar4(tile[start + i])), (float4)coeffH[i * stride + px], sum);
        }
        const int4 noise = convert_int4(clamp(sum, 0.0f, 255.0f) + 0.5f);
        __attribute__((opencl_unroll_hint(1)))
        for (int r = 0; r < 4; r++) {
            if (y + r < height) {
                const int original = (int)src[((y + r) * 2 + srcYOffset) * srcPitch + px + srcXOffset];
                const uchar val = (uchar)kfm_ucf_limiter((original - noise[r] + 256) >> 1, 128, 255, nmin, range);
                if (!useDst1) dst0[(y + r) * dstPitch + px] = val;
                else          dst1[(y + r) * dstPitch + px] = val;
            }
        }
    }
}
#endif

// 6回のカーネル起動を1回に融合してU/Vの低占有率と起動オーバーヘッドを解消しつつ、
// 4行タイル構成と静的ポインタBTIアクセスを維持してSIMD16・スピル0を確保する(完全ビット一致)。
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void kernel_kfm_ucf_preprocess_fast8_420_both(
    __global uchar *dstY0, __global uchar *dstU0, __global uchar *dstV0,
    __global uchar *dstY1, __global uchar *dstU1, __global uchar *dstV1,
    const int dstPitchY, const int dstPitchUV,
    const __global uchar *srcY, const __global uchar *srcU, const __global uchar *srcV,
    const int srcPitchY, const int srcPitchUV,
    const int widthY, const int heightY, const int widthUV, const int heightUV,
    const int srcXOffY, const int srcYOffY0, const int srcXOffUV, const int srcYOffUV0,
    const __global int *offsetVY, const __global float *coeffVY,
    const __global int *offsetHY, const __global float *coeffHY,
    const __global int *offsetVUV, const __global float *coeffVUV,
    const __global int *offsetHUV, const __global float *coeffHUV,
    const int groupsX_Y, const int groupsY_Y, const int groupsX_UV, const int groupsY_UV,
    const int nmin, const int range) {
#if bit_depth == 8
    const int gz = (int)get_group_id(2);
    const int gxRaw = (int)get_group_id(0);
    const int gyRaw = (int)get_group_id(1);
#if defined(KFM_UCF_PREPROCESS_BTI) && KFM_UCF_PREPROCESS_BTI
    __local uint tile[256];
    __local float lCoeffV[36];

    if (gz < 2) {
        if (gxRaw >= groupsX_Y || gyRaw >= groupsY_Y) return;
        kfm_ucf_preprocess_fast8_plane_bti(
            dstY0, dstY1, gz, dstPitchY,
            srcY, srcPitchY, widthY, heightY,
            srcXOffY, srcYOffY0 + gz,
            offsetVY, coeffVY, offsetHY, coeffHY,
            gxRaw, gyRaw, nmin, range, tile, lCoeffV);
    } else {
        const int isV = (gxRaw >= groupsX_UV) ? 1 : 0;
        const int parity = (gyRaw >= groupsY_UV) ? 1 : 0;
        const int gx = isV ? (gxRaw - groupsX_UV) : gxRaw;
        const int gy = parity ? (gyRaw - groupsY_UV) : gyRaw;
        if (gx >= groupsX_UV || gy >= groupsY_UV) return;
        if (!isV) {
            kfm_ucf_preprocess_fast8_plane_bti(
                dstU0, dstU1, parity, dstPitchUV,
                srcU, srcPitchUV, widthUV, heightUV,
                srcXOffUV, srcYOffUV0 + parity,
                offsetVUV, coeffVUV, offsetHUV, coeffHUV,
                gx, gy, nmin, range, tile, lCoeffV);
        } else {
            kfm_ucf_preprocess_fast8_plane_bti(
                dstV0, dstV1, parity, dstPitchUV,
                srcV, srcPitchUV, widthUV, heightUV,
                srcXOffUV, srcYOffUV0 + parity,
                offsetVUV, coeffVUV, offsetHUV, coeffHUV,
                gx, gy, nmin, range, tile, lCoeffV);
        }
    }
#else
    __global uchar *dst;
    const __global uchar *src;
    const __global int *offsetV;
    const __global float *coeffV;
    const __global int *offsetH;
    const __global float *coeffH;
    int dstPitch, srcPitch, width, height, srcXOffset, srcYOffset;
    int gx, gy;

    if (gz < 2) {
        if (gxRaw >= groupsX_Y || gyRaw >= groupsY_Y) return;
        gx = gxRaw;
        gy = gyRaw;
        dst = (gz == 0) ? dstY0 : dstY1;
        src = srcY;
        dstPitch = dstPitchY;
        srcPitch = srcPitchY;
        width = widthY;
        height = heightY;
        srcXOffset = srcXOffY;
        srcYOffset = srcYOffY0 + gz;
        offsetV = offsetVY;
        coeffV = coeffVY;
        offsetH = offsetHY;
        coeffH = coeffHY;
    } else {
        const int isV = (gxRaw >= groupsX_UV) ? 1 : 0;
        const int parity = (gyRaw >= groupsY_UV) ? 1 : 0;
        gx = isV ? (gxRaw - groupsX_UV) : gxRaw;
        gy = parity ? (gyRaw - groupsY_UV) : gyRaw;
        if (gx >= groupsX_UV || gy >= groupsY_UV) return;
        dst = isV ? (parity ? dstV1 : dstV0) : (parity ? dstU1 : dstU0);
        src = isV ? srcV : srcU;
        dstPitch = dstPitchUV;
        srcPitch = srcPitchUV;
        width = widthUV;
        height = heightUV;
        srcXOffset = srcXOffUV;
        srcYOffset = srcYOffUV0 + parity;
        offsetV = offsetVUV;
        coeffV = coeffVUV;
        offsetH = offsetHUV;
        coeffH = coeffHUV;
    }

    __local uint tile[256];
    __local float lCoeffV[36];
    const int lane = (int)get_local_id(0);
    const int baseX = gx * 240;
    const int y = gy * 4;
    if (y >= height || baseX >= width) {
        return;
    }
    const int origin = offsetH[baseX];
    const int alignedOrigin = max(origin & ~3, 0);
    const int begin0 = offsetV[y];
    const int fastV = (y + 3 < height && offsetV[y + 3] == begin0 + 3);

    if (fastV && lane < 36) {
        lCoeffV[lane] = coeffV[y * 9 + lane];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int colBase = alignedOrigin + lane * 4;
    if (fastV) {
        float4 v0 = (float4)0.0f, v1 = (float4)0.0f, v2 = (float4)0.0f, v3 = (float4)0.0f;
        const int alignedLoad = (colBase + 3 < width) && (((srcPitch | srcXOffset) & 3) == 0);
        if (alignedLoad) {
            const int sx = colBase + srcXOffset;
            #pragma unroll
            for (int i = 0; i < 12; i++) {
                const float4 px = convert_float4(as_uchar4(*(const __global uint *)(src + ((begin0 + i) * 2 + srcYOffset) * srcPitch + sx)));
                if (i < 9)               v0 = fma(px, (float4)lCoeffV[ 0 + i    ], v0);
                if (i >= 1 && i < 10)    v1 = fma(px, (float4)lCoeffV[ 9 + i - 1], v1);
                if (i >= 2 && i < 11)    v2 = fma(px, (float4)lCoeffV[18 + i - 2], v2);
                if (i >= 3)              v3 = fma(px, (float4)lCoeffV[27 + i - 3], v3);
            }
        } else {
            const int sx0 = min(width - 1, colBase + 0) + srcXOffset;
            const int sx1 = min(width - 1, colBase + 1) + srcXOffset;
            const int sx2 = min(width - 1, colBase + 2) + srcXOffset;
            const int sx3 = min(width - 1, colBase + 3) + srcXOffset;
            #pragma unroll
            for (int i = 0; i < 12; i++) {
                const __global uchar *rowPtr = src + ((begin0 + i) * 2 + srcYOffset) * srcPitch;
                const float4 px = convert_float4((uchar4)(rowPtr[sx0], rowPtr[sx1], rowPtr[sx2], rowPtr[sx3]));
                if (i < 9)               v0 = fma(px, (float4)lCoeffV[ 0 + i    ], v0);
                if (i >= 1 && i < 10)    v1 = fma(px, (float4)lCoeffV[ 9 + i - 1], v1);
                if (i >= 2 && i < 11)    v2 = fma(px, (float4)lCoeffV[18 + i - 2], v2);
                if (i >= 3)              v3 = fma(px, (float4)lCoeffV[27 + i - 3], v3);
            }
        }
        const uchar4 u0 = convert_uchar4(convert_int4(clamp(v0, 0.0f, 255.0f) + 0.5f));
        const uchar4 u1 = convert_uchar4(convert_int4(clamp(v1, 0.0f, 255.0f) + 0.5f));
        const uchar4 u2 = convert_uchar4(convert_int4(clamp(v2, 0.0f, 255.0f) + 0.5f));
        const uchar4 u3 = convert_uchar4(convert_int4(clamp(v3, 0.0f, 255.0f) + 0.5f));
        tile[lane * 4 + 0] = as_uint((uchar4)(u0.x, u1.x, u2.x, u3.x));
        tile[lane * 4 + 1] = as_uint((uchar4)(u0.y, u1.y, u2.y, u3.y));
        tile[lane * 4 + 2] = as_uint((uchar4)(u0.z, u1.z, u2.z, u3.z));
        tile[lane * 4 + 3] = as_uint((uchar4)(u0.w, u1.w, u2.w, u3.w));
    } else {
        const int sx0 = min(width - 1, colBase + 0) + srcXOffset;
        const int sx1 = min(width - 1, colBase + 1) + srcXOffset;
        const int sx2 = min(width - 1, colBase + 2) + srcXOffset;
        const int sx3 = min(width - 1, colBase + 3) + srcXOffset;
        uchar4 uRows[4];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            const int row = min(y + r, height - 1);
            const int beginR = offsetV[row];
            float4 sum = (float4)0.0f;
            #pragma unroll
            for (int i = 0; i < 9; i++) {
                const int iy = min(beginR + i, height - 1);
                const __global uchar *rowPtr = src + (iy * 2 + srcYOffset) * srcPitch;
                const uchar4 px = (uchar4)(rowPtr[sx0], rowPtr[sx1], rowPtr[sx2], rowPtr[sx3]);
                sum = fma(convert_float4(px), (float4)coeffV[row * 9 + i], sum);
            }
            uRows[r] = convert_uchar4(convert_int4(clamp(sum, 0.0f, 255.0f) + 0.5f));
        }
        tile[lane * 4 + 0] = as_uint((uchar4)(uRows[0].x, uRows[1].x, uRows[2].x, uRows[3].x));
        tile[lane * 4 + 1] = as_uint((uchar4)(uRows[0].y, uRows[1].y, uRows[2].y, uRows[3].y));
        tile[lane * 4 + 2] = as_uint((uchar4)(uRows[0].z, uRows[1].z, uRows[2].z, uRows[3].z));
        tile[lane * 4 + 3] = as_uint((uchar4)(uRows[0].w, uRows[1].w, uRows[2].w, uRows[3].w));
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane >= 60) {
        return;
    }
    const int x = baseX + lane * 4;
    if (x >= width) {
        return;
    }
    const int stride = (width + 3) & ~3;
    const int start0 = offsetH[x] - alignedOrigin;
    const int fastH = (x + 3 < width) && (y + 3 < height) && ((dstPitch & 3) == 0)
        && (offsetH[x + 3] == offsetH[x] + 3) && (start0 >= 0) && (start0 + 11 < 256);
    if (fastH) {
        float4 c0 = convert_float4(as_uchar4(tile[start0 + 0]));
        float4 c1 = convert_float4(as_uchar4(tile[start0 + 1]));
        float4 c2 = convert_float4(as_uchar4(tile[start0 + 2]));
        float4 sum0 = (float4)0.0f, sum1 = (float4)0.0f, sum2 = (float4)0.0f, sum3 = (float4)0.0f;
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            const float4 c3 = convert_float4(as_uchar4(tile[start0 + i + 3]));
            const float4 cH = vload4(0, coeffH + i * stride + x);
            sum0 = fma((float4)(c0.x, c1.x, c2.x, c3.x), cH, sum0);
            sum1 = fma((float4)(c0.y, c1.y, c2.y, c3.y), cH, sum1);
            sum2 = fma((float4)(c0.z, c1.z, c2.z, c3.z), cH, sum2);
            sum3 = fma((float4)(c0.w, c1.w, c2.w, c3.w), cH, sum3);
            c0 = c1; c1 = c2; c2 = c3;
        }
        const int4 n0 = convert_int4(clamp(sum0, 0.0f, 255.0f) + 0.5f);
        const int4 n1 = convert_int4(clamp(sum1, 0.0f, 255.0f) + 0.5f);
        const int4 n2 = convert_int4(clamp(sum2, 0.0f, 255.0f) + 0.5f);
        const int4 n3 = convert_int4(clamp(sum3, 0.0f, 255.0f) + 0.5f);
        uchar4 o0, o1, o2, o3;
        if (((srcPitch | srcXOffset) & 3) == 0) {
            const int sx = x + srcXOffset;
            o0 = as_uchar4(*(const __global uint *)(src + ((y + 0) * 2 + srcYOffset) * srcPitch + sx));
            o1 = as_uchar4(*(const __global uint *)(src + ((y + 1) * 2 + srcYOffset) * srcPitch + sx));
            o2 = as_uchar4(*(const __global uint *)(src + ((y + 2) * 2 + srcYOffset) * srcPitch + sx));
            o3 = as_uchar4(*(const __global uint *)(src + ((y + 3) * 2 + srcYOffset) * srcPitch + sx));
        } else {
            o0 = vload4(0, src + ((y + 0) * 2 + srcYOffset) * srcPitch + x + srcXOffset);
            o1 = vload4(0, src + ((y + 1) * 2 + srcYOffset) * srcPitch + x + srcXOffset);
            o2 = vload4(0, src + ((y + 2) * 2 + srcYOffset) * srcPitch + x + srcXOffset);
            o3 = vload4(0, src + ((y + 3) * 2 + srcYOffset) * srcPitch + x + srcXOffset);
        }
        const uchar4 out0 = convert_uchar4(kfm_ucf_limiter4((convert_int4(o0) - n0 + 256) >> 1, 128, 255, nmin, range));
        const uchar4 out1 = convert_uchar4(kfm_ucf_limiter4((convert_int4(o1) - n1 + 256) >> 1, 128, 255, nmin, range));
        const uchar4 out2 = convert_uchar4(kfm_ucf_limiter4((convert_int4(o2) - n2 + 256) >> 1, 128, 255, nmin, range));
        const uchar4 out3 = convert_uchar4(kfm_ucf_limiter4((convert_int4(o3) - n3 + 256) >> 1, 128, 255, nmin, range));
        *((__global uint *)(dst + (y + 0) * dstPitch + x)) = as_uint(out0);
        *((__global uint *)(dst + (y + 1) * dstPitch + x)) = as_uint(out1);
        *((__global uint *)(dst + (y + 2) * dstPitch + x)) = as_uint(out2);
        *((__global uint *)(dst + (y + 3) * dstPitch + x)) = as_uint(out3);
        return;
    }

    for (int c = 0; c < 4; c++) {
        const int px = x + c;
        if (px >= width) break;
        const int start = offsetH[px] - alignedOrigin;
        float4 sum = (float4)0.0f;
        #pragma unroll
        for (int i = 0; i < 9; i++) {
            sum = fma(convert_float4(as_uchar4(tile[start + i])), (float4)coeffH[i * stride + px], sum);
        }
        const int4 noise = convert_int4(clamp(sum, 0.0f, 255.0f) + 0.5f);
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            if (y + r < height) {
                const int original = (int)src[((y + r) * 2 + srcYOffset) * srcPitch + px + srcXOffset];
                dst[(y + r) * dstPitch + px] = (uchar)kfm_ucf_limiter((original - noise[r] + 256) >> 1, 128, 255, nmin, range);
            }
        }
    }
#endif
#endif
}

// plane形式ごとにchannelsを定数化し、共通本体の分岐とアドレス計算を減らす。
__attribute__((reqd_work_group_size(32, 4, 1)))
__kernel void kernel_kfm_ucf_preprocess(
    __global uchar *dst, const int dstPitch,
    const __global uchar *src, const int srcPitch,
    const int width, const int height,
    const int srcXOffset, const int srcYOffset, const int srcYStep,
    const __global int *offsetV, const __global float *coeffV,
    const __global int *offsetH, const __global float *coeffH,
    const int nmin, const int range) {
#if bit_depth == 8
    // 4行分の9タップ窓が1行ずつ進む内側では、12画素を読み込んで垂直積和を共有する。
    // 横の128列に対して両側の参照分を含めた最大136列を作る。
    __local float4 tile[136];
    const int y = get_group_id(1) * 4;
    if (y + 3 < height && width >= 9 && height >= 9 && offsetV[y + 3] == offsetV[y] + 3) {
        const int lane = get_local_id(1) * 32 + get_local_id(0);
        const int baseX = get_group_id(0) * 128;
        const int origin = offsetH[baseX];
        const int begin = offsetV[y];
        for (int k = lane; k < 136; k += 128) {
            const int sx = min(width - 1, origin + k) + srcXOffset;
            float sample[12];
            #pragma unroll
            for (int i = 0; i < 12; i++) sample[i] = src[((begin + i) * srcYStep + srcYOffset) * srcPitch + sx];
            float4 v = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                #pragma unroll
                for (int i = 0; i < 9; i++) v[r] += sample[r + i] * coeffV[(y + r) * 9 + i];
            }
            tile[k] = convert_float4(convert_int4(clamp(v, 0.0f, 255.0f) + 0.5f));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int x = baseX + lane;
        if (x < width) {
            const int start = offsetH[x] - origin;
            const int stride = (width + 3) & ~3;
            float4 sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 9; i++) sum += tile[start + i] * coeffH[i * stride + x];
            const int4 noise = convert_int4(clamp(sum, 0.0f, 255.0f) + 0.5f);
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const int original = src[((y + r) * srcYStep + srcYOffset) * srcPitch + x + srcXOffset];
                dst[(y + r) * dstPitch + x] = (uchar)kfm_ucf_limiter((original - noise[r] + 256) >> 1, 128, 255, nmin, range);
            }
        }
        return;
    }
#endif
    // UVのhaloとアラインメント調整分（最大147）に余裕を持たせる。
    __local Type vertical[4][152] __attribute__((aligned(16)));
    kfm_ucf_preprocess(dst, dstPitch, src, srcPitch, width, height,
        srcXOffset, srcYOffset, srcYStep, 1, offsetV, coeffV, offsetH, coeffH,
        nmin, range, vertical);
}

// plane形式ごとにchannelsを定数化し、共通本体の分岐とアドレス計算を減らす。
__attribute__((reqd_work_group_size(32, 4, 1)))
__kernel void kernel_kfm_ucf_preprocess_uv(
    __global uchar *dst, const int dstPitch,
    const __global uchar *src, const int srcPitch,
    const int width, const int height,
    const int srcXOffset, const int srcYOffset, const int srcYStep,
    const __global int *offsetV, const __global float *coeffV,
    const __global int *offsetH, const __global float *coeffH,
    const int nmin, const int range) {
    // UVのhaloとアラインメント調整分（最大147）に余裕を持たせる。
    __local Type vertical[4][152] __attribute__((aligned(16)));
    kfm_ucf_preprocess(dst, dstPitch, src, srcPitch, width, height,
        srcXOffset, srcYOffset, srcYStep, 2, offsetV, coeffV, offsetH, coeffH,
        nmin, range, vertical);
}

#ifndef KFM_UCF_SUBGROUP
#define KFM_UCF_SUBGROUP 0
#endif

#if KFM_UCF_SUBGROUP && !defined(KFM_UCF_DISABLE_SUBGROUPS)
#if KFM_UCF_SUBGROUP == 2
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif
#endif

#if bit_depth <= 8
static inline uint kfm_ucf_hsum_us4(const ushort4 v) {
    return (uint)((ushort)(v.x + v.y) + (ushort)(v.z + v.w));
}

static inline uint kfm_ucf_sad_u4_8bit(const uint a, const uint b, const uint acc) {
#if __has_builtin(__builtin_amdgcn_sad_u8)
    return __builtin_amdgcn_sad_u8(a, b, acc);
#elif defined(cl_amd_media_ops)
    return amd_sad(a, b, acc);
#else
    return acc + kfm_ucf_hsum_us4(abs(convert_short4(as_uchar4(a)) - convert_short4(as_uchar4(b))));
#endif
}

static inline uint kfm_ucf_combe_u4_8bit(const uint a, const uint b, const uint c, const uint d, const uint e) {
    const short4 sa = convert_short4(as_uchar4(a));
    const short4 sb = convert_short4(as_uchar4(b));
    const short4 sc = convert_short4(as_uchar4(c));
    const short4 sd = convert_short4(as_uchar4(d));
    const short4 se = convert_short4(as_uchar4(e));
    // 最大絶対値 6*255 = 1530 のため short4 に収まる。
    const ushort4 diff = abs(sa + sc * (short4)4 + se - (sb + sd) * (short4)3);
    return kfm_ucf_hsum_us4(diff);
}
#endif

__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_kfm_ucf_analyze_partial(
    __global KFMUcfNoiseResult *dst, const int dstOffset,
    const __global uchar *noise0, const __global uchar *noise1, const __global uchar *noise2,
    const int noisePitch, const int noiseWidth4, const int noiseHeight,
    const __global uchar *src0, const __global uchar *src1,
    const int diffPitch, const int diffWidth4, const int diffHeight, const int srcYOffset) {
    const int baseX = get_global_id(0) * 4;
    const int localLinear = get_local_id(0) + 32 * get_local_id(1);
    const int groupLinear = get_group_id(0) + get_num_groups(0) * get_group_id(1);
    // 8bitは縦2行ペア×横16画素(32画素/スレッド)を処理しても部分和は256*32*1530=12.5Mでuintに収まる。
    // サブグループ有効時は最大32サブグループ(最小sg=8)分のみ確保し、LDSを6144B->768Bへ削減する。
#if KFM_UCF_SUBGROUP && !defined(KFM_UCF_DISABLE_SUBGROUPS)
    __local uint partial[6][32];
#else
    __local uint partial[6][256];
#endif
    uint sums[6] = { 0, 0, 0, 0, 0, 0 };
#if bit_depth <= 8
    // 8bitでは偶数行y0と奇数行y0+1をペア処理し、src0(10->6行)・src1(5->3行)の重複読込40%削減、
    // y&1の分岐発散解消、およびworkgroup数・リダクション回数の半減を同時に実現する。
    const int y0 = (int)get_global_id(1) * 2;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        const int y = y0 + r;
        if (y < noiseHeight) {
            if (baseX + 3 < noiseWidth4 && ((noisePitch & 15) == 0)) {
                const int byteOff = y * noisePitch + (baseX << 2);
                const uint4 w0 = *(const __global uint4 *)(noise0 + byteOff);
                const uint4 w1 = *(const __global uint4 *)(noise1 + byteOff);
                const uint4 w2 = *(const __global uint4 *)(noise2 + byteOff);
                sums[0] = kfm_ucf_sad_u4_8bit(w0.x, 0x80808080u, kfm_ucf_sad_u4_8bit(w0.y, 0x80808080u,
                          kfm_ucf_sad_u4_8bit(w0.z, 0x80808080u, kfm_ucf_sad_u4_8bit(w0.w, 0x80808080u, sums[0]))));
                sums[1] = kfm_ucf_sad_u4_8bit(w1.x, 0x80808080u, kfm_ucf_sad_u4_8bit(w1.y, 0x80808080u,
                          kfm_ucf_sad_u4_8bit(w1.z, 0x80808080u, kfm_ucf_sad_u4_8bit(w1.w, 0x80808080u, sums[1]))));
                sums[2] = kfm_ucf_sad_u4_8bit(w1.x, w0.x, kfm_ucf_sad_u4_8bit(w1.y, w0.y,
                          kfm_ucf_sad_u4_8bit(w1.z, w0.z, kfm_ucf_sad_u4_8bit(w1.w, w0.w, sums[2]))));
                sums[3] = kfm_ucf_sad_u4_8bit(w2.x, w1.x, kfm_ucf_sad_u4_8bit(w2.y, w1.y,
                          kfm_ucf_sad_u4_8bit(w2.z, w1.z, kfm_ucf_sad_u4_8bit(w2.w, w1.w, sums[3]))));
            } else {
                const int pitch4 = noisePitch >> 2;
                const int rowOff = y * pitch4;
                for (int j = 0; j < 4; j++) {
                    const int x = baseX + j;
                    if (x < noiseWidth4) {
                        const int off = x + rowOff;
                        const uint s0 = ((const __global uint *)noise0)[off];
                        const uint s1 = ((const __global uint *)noise1)[off];
                        const uint s2 = ((const __global uint *)noise2)[off];
                        sums[0] = kfm_ucf_sad_u4_8bit(s0, 0x80808080u, sums[0]);
                        sums[1] = kfm_ucf_sad_u4_8bit(s1, 0x80808080u, sums[1]);
                        sums[2] = kfm_ucf_sad_u4_8bit(s1, s0, sums[2]);
                        sums[3] = kfm_ucf_sad_u4_8bit(s2, s1, sums[3]);
                    }
                }
            }
        }
    }
    if (y0 + 1 < diffHeight && baseX + 3 < diffWidth4 && ((diffPitch & 15) == 0)) {
        const int yy = y0 + srcYOffset;
        const int bx = baseX << 2;
        const uint4 va0 = *(const __global uint4 *)(src0 + (yy - 2) * diffPitch + bx);
        const uint4 vb0 = *(const __global uint4 *)(src0 + (yy - 1) * diffPitch + bx);
        const uint4 vc0 = *(const __global uint4 *)(src0 + (yy + 0) * diffPitch + bx);
        const uint4 vd0 = *(const __global uint4 *)(src0 + (yy + 1) * diffPitch + bx);
        const uint4 ve0 = *(const __global uint4 *)(src0 + (yy + 2) * diffPitch + bx);
        const uint4 va1 = *(const __global uint4 *)(src1 + (yy - 2) * diffPitch + bx);
        const uint4 vc1 = *(const __global uint4 *)(src1 + (yy + 0) * diffPitch + bx);
        const uint4 ve1 = *(const __global uint4 *)(src1 + (yy + 2) * diffPitch + bx);
        // 偶数行 y0
        sums[4] += kfm_ucf_combe_u4_8bit(va0.x, vb0.x, vc0.x, vd0.x, ve0.x)
                 + kfm_ucf_combe_u4_8bit(va0.y, vb0.y, vc0.y, vd0.y, ve0.y)
                 + kfm_ucf_combe_u4_8bit(va0.z, vb0.z, vc0.z, vd0.z, ve0.z)
                 + kfm_ucf_combe_u4_8bit(va0.w, vb0.w, vc0.w, vd0.w, ve0.w);
        sums[5] += kfm_ucf_combe_u4_8bit(va1.x, vb0.x, vc1.x, vd0.x, ve1.x)
                 + kfm_ucf_combe_u4_8bit(va1.y, vb0.y, vc1.y, vd0.y, ve1.y)
                 + kfm_ucf_combe_u4_8bit(va1.z, vb0.z, vc1.z, vd0.z, ve1.z)
                 + kfm_ucf_combe_u4_8bit(va1.w, vb0.w, vc1.w, vd0.w, ve1.w);
        // 奇数行 y0 + 1 (src1のyy/yy+2行は偶数行と完全共通のため追加ロード不要)
        const uint4 vf0 = *(const __global uint4 *)(src0 + (yy + 3) * diffPitch + bx);
        sums[4] += kfm_ucf_combe_u4_8bit(vb0.x, vc0.x, vd0.x, ve0.x, vf0.x)
                 + kfm_ucf_combe_u4_8bit(vb0.y, vc0.y, vd0.y, ve0.y, vf0.y)
                 + kfm_ucf_combe_u4_8bit(vb0.z, vc0.z, vd0.z, ve0.z, vf0.z)
                 + kfm_ucf_combe_u4_8bit(vb0.w, vc0.w, vd0.w, ve0.w, vf0.w);
        sums[5] += kfm_ucf_combe_u4_8bit(vb0.x, vc1.x, vd0.x, ve1.x, vf0.x)
                 + kfm_ucf_combe_u4_8bit(vb0.y, vc1.y, vd0.y, ve1.y, vf0.y)
                 + kfm_ucf_combe_u4_8bit(vb0.z, vc1.z, vd0.z, ve1.z, vf0.z)
                 + kfm_ucf_combe_u4_8bit(vb0.w, vc1.w, vd0.w, ve1.w, vf0.w);
    } else {
        const int pitch4 = diffPitch >> 2;
        const __global uint *f0 = (const __global uint *)src0;
        const __global uint *f1 = (const __global uint *)src1;
        for (int r = 0; r < 2; r++) {
            const int y = y0 + r;
            if (y < diffHeight) {
                const int yy = y + srcYOffset;
                for (int j = 0; j < 4; j++) {
                    const int x = baseX + j;
                    if (x < diffWidth4) {
                        const uint a0 = f0[x + (yy - 2) * pitch4];
                        const uint b0 = f0[x + (yy - 1) * pitch4];
                        const uint c0 = f0[x + yy * pitch4];
                        const uint d0 = f0[x + (yy + 1) * pitch4];
                        const uint e0 = f0[x + (yy + 2) * pitch4];
                        sums[4] += kfm_ucf_combe_u4_8bit(a0, b0, c0, d0, e0);
                        if (y & 1) {
                            const uint b = f1[x + (yy - 1) * pitch4];
                            const uint d = f1[x + (yy + 1) * pitch4];
                            sums[5] += kfm_ucf_combe_u4_8bit(a0, b, c0, d, e0);
                        } else {
                            const uint a = f1[x + (yy - 2) * pitch4];
                            const uint c = f1[x + yy * pitch4];
                            const uint e = f1[x + (yy + 2) * pitch4];
                            sums[5] += kfm_ucf_combe_u4_8bit(a, b0, c, d0, e);
                        }
                    }
                }
            }
        }
    }
#else
    const int y = get_global_id(1);
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const int x = baseX + j;
        if (x < noiseWidth4 && y < noiseHeight) {
            const int pitch4 = noisePitch / (int)sizeof(Type4);
            const int off = x + y * pitch4;
            const int4 s0 = kfm_ucf_to_int4(((const __global Type4 *)noise0)[off]);
            const int4 s1 = kfm_ucf_to_int4(((const __global Type4 *)noise1)[off]);
            const int4 s2 = kfm_ucf_to_int4(((const __global Type4 *)noise2)[off]);
            const int neutral = 1 << max(bit_depth - 1, 0);
            sums[0] += kfm_ucf_hsum4u(abs(s0 - neutral));
            sums[1] += kfm_ucf_hsum4u(abs(s1 - neutral));
            sums[2] += kfm_ucf_hsum4u(abs(s1 - s0));
            sums[3] += kfm_ucf_hsum4u(abs(s2 - s1));
        }

        if (x < diffWidth4 && y < diffHeight) {
            const int pitch4 = diffPitch / (int)sizeof(Type4);
            const __global Type4 *f0 = (const __global Type4 *)src0;
            const __global Type4 *f1 = (const __global Type4 *)src1;
            const int yy = y + srcYOffset;
            const Type4 a0 = f0[x + (yy - 2) * pitch4];
            const Type4 b0 = f0[x + (yy - 1) * pitch4];
            const Type4 c0 = f0[x + yy * pitch4];
            const Type4 d0 = f0[x + (yy + 1) * pitch4];
            const Type4 e0 = f0[x + (yy + 2) * pitch4];
            sums[4] += kfm_ucf_hsum4(kfm_ucf_calc_combe4(a0, b0, c0, d0, e0));

            if (y & 1) {
                const Type4 b = f1[x + (yy - 1) * pitch4];
                const Type4 d = f1[x + (yy + 1) * pitch4];
                sums[5] += kfm_ucf_hsum4(kfm_ucf_calc_combe4(a0, b, c0, d, e0));
            } else {
                const Type4 a = f1[x + (yy - 2) * pitch4];
                const Type4 c = f1[x + yy * pitch4];
                const Type4 e = f1[x + (yy + 2) * pitch4];
                sums[5] += kfm_ucf_hsum4(kfm_ucf_calc_combe4(a, b0, c, d0, e));
            }
        }
    }
#endif

#if KFM_UCF_SUBGROUP && !defined(KFM_UCF_DISABLE_SUBGROUPS)
    const int subgroup = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    for (int i = 0; i < 6; i++) {
        const uint sum = sub_group_reduce_add(sums[i]);
        if (lane == 0) partial[i][subgroup] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        for (int i = 0; i < 6; i++) {
            uint sum = 0;
            for (int j = lane; j < get_num_sub_groups(); j += get_sub_group_size()) sum += partial[i][j];
            sums[i] = sub_group_reduce_add(sum);
        }
    }
    const bool leader = subgroup == 0 && lane == 0;
#else
    for (int i = 0; i < 6; i++) partial[i][localLinear] = sums[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = 128; step > 0; step >>= 1) {
        if (localLinear < step) {
            for (int i = 0; i < 6; i++) partial[i][localLinear] += partial[i][localLinear + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 6; i++) sums[i] = partial[i][0];
    const bool leader = localLinear == 0;
#endif
    if (leader) {
        KFMUcfNoiseResult result;
        result.noise0 = sums[0];
        result.noise1 = sums[1];
        result.noiseR0 = sums[2];
        result.noiseR1 = sums[3];
        result.diff0 = sums[4];
        result.diff1 = sums[5];
        dst[dstOffset + groupLinear] = result;
    }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void kernel_kfm_ucf_analyze_reduce(
    __global KFMUcfNoiseResult *dst, const int dstOffset, const __global KFMUcfNoiseResult *src,
    const int lumaCount, const int chromaCount) {
    const int plane = get_group_id(0);
    const int lid = get_local_id(0);
    const int begin = plane == 0 ? 0 : lumaCount;
    const int count = plane == 0 ? lumaCount : chromaCount;
    __local ulong partial[6][256];
    ulong sums[6] = { 0, 0, 0, 0, 0, 0 };
    for (int i = lid; i < count; i += 256) {
        const KFMUcfNoiseResult v = src[begin + i];
        sums[0] += v.noise0;
        sums[1] += v.noise1;
        sums[2] += v.noiseR0;
        sums[3] += v.noiseR1;
        sums[4] += v.diff0;
        sums[5] += v.diff1;
    }
    for (int i = 0; i < 6; i++) partial[i][lid] = sums[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = 128; step > 0; step >>= 1) {
        if (lid < step) {
            for (int i = 0; i < 6; i++) partial[i][lid] += partial[i][lid + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        KFMUcfNoiseResult result;
        result.noise0 = partial[0][0];
        result.noise1 = partial[1][0];
        result.noiseR0 = partial[2][0];
        result.noiseR1 = partial[3][0];
        result.diff0 = partial[4][0];
        result.diff1 = partial[5][0];
        dst[dstOffset + plane] = result;
    }
}

#if bit_depth <= 8
static inline void kfm_ucf_atomic_add_u64(__global ulong *dst, const uint val) {
    if (val == 0u) return;
    __global uint *p = (__global uint *)dst;
    const uint old = atomic_add(&p[0], val);
    if (old + val < old) {
        atomic_inc(&p[1]);
    }
}

// 8bit 3プレーン平面形式向けY/U/V一括集計＋直接アトミック加算カーネル。
// 3回のanalyze_partialと2WGのみのanalyze_reduceを1起動へ統合し、
// 縦4行ブロック化によりdiff側のソース読込を33%削減する(完全ビット一致)。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_kfm_ucf_analyze_420_atomic(
    __global KFMUcfNoiseResult *dst, const int dstOffset,
    const __global uchar *n0Y, const __global uchar *n1Y, const __global uchar *n2Y,
    const __global uchar *n0U, const __global uchar *n1U, const __global uchar *n2U,
    const __global uchar *n0V, const __global uchar *n1V, const __global uchar *n2V,
    const int noisePitchY, const int noisePitchUV,
    const int noiseW4Y, const int noiseHY, const int noiseW4UV, const int noiseHUV,
    const __global uchar *d0Y, const __global uchar *d1Y,
    const __global uchar *d0U, const __global uchar *d1U,
    const __global uchar *d0V, const __global uchar *d1V,
    const int diffPitchY, const int diffPitchUV,
    const int diffW4Y, const int diffHY, const int vpadY,
    const int diffW4UV, const int diffHUV, const int vpadUV,
    const int gxY, const int cntY, const int gxUV, const int cntUV) {
    const int gid = (int)get_group_id(0);
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int localLinear = lx + 32 * ly;

    const __global uchar *noise0, *noise1, *noise2;
    const __global uchar *src0, *src1;
    int noisePitch, noiseWidth4, noiseHeight;
    int diffPitch, diffWidth4, diffHeight, srcYOffset;
    int gx, gy, outPlane;

    if (gid < cntY) {
        outPlane = 0;
        gx = gid % gxY;
        gy = gid / gxY;
        noise0 = n0Y; noise1 = n1Y; noise2 = n2Y;
        noisePitch = noisePitchY; noiseWidth4 = noiseW4Y; noiseHeight = noiseHY;
        src0 = d0Y; src1 = d1Y;
        diffPitch = diffPitchY; diffWidth4 = diffW4Y; diffHeight = diffHY; srcYOffset = vpadY;
    } else if (gid < cntY + cntUV) {
        outPlane = 1;
        const int g2 = gid - cntY;
        gx = g2 % gxUV;
        gy = g2 / gxUV;
        noise0 = n0U; noise1 = n1U; noise2 = n2U;
        noisePitch = noisePitchUV; noiseWidth4 = noiseW4UV; noiseHeight = noiseHUV;
        src0 = d0U; src1 = d1U;
        diffPitch = diffPitchUV; diffWidth4 = diffW4UV; diffHeight = diffHUV; srcYOffset = vpadUV;
    } else {
        outPlane = 1;
        const int g2 = gid - cntY - cntUV;
        gx = g2 % gxUV;
        gy = g2 / gxUV;
        noise0 = n0V; noise1 = n1V; noise2 = n2V;
        noisePitch = noisePitchUV; noiseWidth4 = noiseW4UV; noiseHeight = noiseHUV;
        src0 = d0V; src1 = d1V;
        diffPitch = diffPitchUV; diffWidth4 = diffW4UV; diffHeight = diffHUV; srcYOffset = vpadUV;
    }

    const int baseX = (gx * 32 + lx) * 4;
    const int y0 = (gy * 8 + ly) * 2;

#if KFM_UCF_SUBGROUP && !defined(KFM_UCF_DISABLE_SUBGROUPS)
    __local uint partial[6][32];
#else
    __local uint partial[6][256];
#endif
    uint sums[6] = { 0u, 0u, 0u, 0u, 0u, 0u };

    #pragma unroll
    for (int r = 0; r < 2; r++) {
        const int y = y0 + r;
        if (y < noiseHeight) {
            if (baseX + 3 < noiseWidth4 && ((noisePitch & 15) == 0)) {
                const int byteOff = y * noisePitch + (baseX << 2);
                const uint4 w0 = *(const __global uint4 *)(noise0 + byteOff);
                const uint4 w1 = *(const __global uint4 *)(noise1 + byteOff);
                const uint4 w2 = *(const __global uint4 *)(noise2 + byteOff);
                sums[0] = kfm_ucf_sad_u4_8bit(w0.x, 0x80808080u, kfm_ucf_sad_u4_8bit(w0.y, 0x80808080u,
                          kfm_ucf_sad_u4_8bit(w0.z, 0x80808080u, kfm_ucf_sad_u4_8bit(w0.w, 0x80808080u, sums[0]))));
                sums[1] = kfm_ucf_sad_u4_8bit(w1.x, 0x80808080u, kfm_ucf_sad_u4_8bit(w1.y, 0x80808080u,
                          kfm_ucf_sad_u4_8bit(w1.z, 0x80808080u, kfm_ucf_sad_u4_8bit(w1.w, 0x80808080u, sums[1]))));
                sums[2] = kfm_ucf_sad_u4_8bit(w1.x, w0.x, kfm_ucf_sad_u4_8bit(w1.y, w0.y,
                          kfm_ucf_sad_u4_8bit(w1.z, w0.z, kfm_ucf_sad_u4_8bit(w1.w, w0.w, sums[2]))));
                sums[3] = kfm_ucf_sad_u4_8bit(w2.x, w1.x, kfm_ucf_sad_u4_8bit(w2.y, w1.y,
                          kfm_ucf_sad_u4_8bit(w2.z, w1.z, kfm_ucf_sad_u4_8bit(w2.w, w1.w, sums[3]))));
            } else {
                const int pitch4 = noisePitch >> 2;
                const int rowOff = y * pitch4;
                for (int j = 0; j < 4; j++) {
                    const int x = baseX + j;
                    if (x < noiseWidth4) {
                        const int off = x + rowOff;
                        const uint s0 = ((const __global uint *)noise0)[off];
                        const uint s1 = ((const __global uint *)noise1)[off];
                        const uint s2 = ((const __global uint *)noise2)[off];
                        sums[0] = kfm_ucf_sad_u4_8bit(s0, 0x80808080u, sums[0]);
                        sums[1] = kfm_ucf_sad_u4_8bit(s1, 0x80808080u, sums[1]);
                        sums[2] = kfm_ucf_sad_u4_8bit(s1, s0, sums[2]);
                        sums[3] = kfm_ucf_sad_u4_8bit(s2, s1, sums[3]);
                    }
                }
            }
        }
    }

    if (y0 + 1 < diffHeight && baseX + 3 < diffWidth4 && ((diffPitch & 15) == 0)) {
        const int yy = y0 + srcYOffset;
        const int bx = baseX << 2;
        const uint4 va0 = *(const __global uint4 *)(src0 + (yy - 2) * diffPitch + bx);
        const uint4 vb0 = *(const __global uint4 *)(src0 + (yy - 1) * diffPitch + bx);
        const uint4 vc0 = *(const __global uint4 *)(src0 + (yy + 0) * diffPitch + bx);
        const uint4 vd0 = *(const __global uint4 *)(src0 + (yy + 1) * diffPitch + bx);
        const uint4 ve0 = *(const __global uint4 *)(src0 + (yy + 2) * diffPitch + bx);
        const uint4 va1 = *(const __global uint4 *)(src1 + (yy - 2) * diffPitch + bx);
        const uint4 vc1 = *(const __global uint4 *)(src1 + (yy + 0) * diffPitch + bx);
        const uint4 ve1 = *(const __global uint4 *)(src1 + (yy + 2) * diffPitch + bx);
        sums[4] += kfm_ucf_combe_u4_8bit(va0.x, vb0.x, vc0.x, vd0.x, ve0.x)
                 + kfm_ucf_combe_u4_8bit(va0.y, vb0.y, vc0.y, vd0.y, ve0.y)
                 + kfm_ucf_combe_u4_8bit(va0.z, vb0.z, vc0.z, vd0.z, ve0.z)
                 + kfm_ucf_combe_u4_8bit(va0.w, vb0.w, vc0.w, vd0.w, ve0.w);
        sums[5] += kfm_ucf_combe_u4_8bit(va1.x, vb0.x, vc1.x, vd0.x, ve1.x)
                 + kfm_ucf_combe_u4_8bit(va1.y, vb0.y, vc1.y, vd0.y, ve1.y)
                 + kfm_ucf_combe_u4_8bit(va1.z, vb0.z, vc1.z, vd0.z, ve1.z)
                 + kfm_ucf_combe_u4_8bit(va1.w, vb0.w, vc1.w, vd0.w, ve1.w);
        const uint4 vf0 = *(const __global uint4 *)(src0 + (yy + 3) * diffPitch + bx);
        sums[4] += kfm_ucf_combe_u4_8bit(vb0.x, vc0.x, vd0.x, ve0.x, vf0.x)
                 + kfm_ucf_combe_u4_8bit(vb0.y, vc0.y, vd0.y, ve0.y, vf0.y)
                 + kfm_ucf_combe_u4_8bit(vb0.z, vc0.z, vd0.z, ve0.z, vf0.z)
                 + kfm_ucf_combe_u4_8bit(vb0.w, vc0.w, vd0.w, ve0.w, vf0.w);
        sums[5] += kfm_ucf_combe_u4_8bit(vb0.x, vc1.x, vd0.x, ve1.x, vf0.x)
                 + kfm_ucf_combe_u4_8bit(vb0.y, vc1.y, vd0.y, ve1.y, vf0.y)
                 + kfm_ucf_combe_u4_8bit(vb0.z, vc1.z, vd0.z, ve1.z, vf0.z)
                 + kfm_ucf_combe_u4_8bit(vb0.w, vc1.w, vd0.w, ve1.w, vf0.w);
    } else {
        const int pitch4 = diffPitch >> 2;
        const __global uint *f0 = (const __global uint *)src0;
        const __global uint *f1 = (const __global uint *)src1;
        for (int r = 0; r < 2; r++) {
            const int y = y0 + r;
            if (y < diffHeight) {
                const int yy = y + srcYOffset;
                for (int j = 0; j < 4; j++) {
                    const int x = baseX + j;
                    if (x < diffWidth4) {
                        const uint a0 = f0[x + (yy - 2) * pitch4];
                        const uint b0 = f0[x + (yy - 1) * pitch4];
                        const uint c0 = f0[x + yy * pitch4];
                        const uint d0 = f0[x + (yy + 1) * pitch4];
                        const uint e0 = f0[x + (yy + 2) * pitch4];
                        sums[4] += kfm_ucf_combe_u4_8bit(a0, b0, c0, d0, e0);
                        if (y & 1) {
                            const uint b = f1[x + (yy - 1) * pitch4];
                            const uint d = f1[x + (yy + 1) * pitch4];
                            sums[5] += kfm_ucf_combe_u4_8bit(a0, b, c0, d, e0);
                        } else {
                            const uint a = f1[x + (yy - 2) * pitch4];
                            const uint c = f1[x + yy * pitch4];
                            const uint e = f1[x + (yy + 2) * pitch4];
                            sums[5] += kfm_ucf_combe_u4_8bit(a, b0, c, d0, e);
                        }
                    }
                }
            }
        }
    }

#if KFM_UCF_SUBGROUP && !defined(KFM_UCF_DISABLE_SUBGROUPS)
    const int subgroup = get_sub_group_id();
    const int lane = get_sub_group_local_id();
    for (int i = 0; i < 6; i++) {
        const uint sum = sub_group_reduce_add(sums[i]);
        if (lane == 0) partial[i][subgroup] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (subgroup == 0) {
        for (int i = 0; i < 6; i++) {
            uint sum = 0u;
            for (int j = lane; j < get_num_sub_groups(); j += get_sub_group_size()) sum += partial[i][j];
            sums[i] = sub_group_reduce_add(sum);
        }
    }
    const bool leader = (subgroup == 0 && lane == 0);
#else
    for (int i = 0; i < 6; i++) partial[i][localLinear] = sums[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = 128; step > 0; step >>= 1) {
        if (localLinear < step) {
            for (int i = 0; i < 6; i++) partial[i][localLinear] += partial[i][localLinear + step];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 6; i++) sums[i] = partial[i][0];
    const bool leader = (localLinear == 0);
#endif
    if (leader) {
        __global KFMUcfNoiseResult *slot = &dst[dstOffset + outPlane];
        kfm_ucf_atomic_add_u64(&slot->noise0, sums[0]);
        kfm_ucf_atomic_add_u64(&slot->noise1, sums[1]);
        kfm_ucf_atomic_add_u64(&slot->noiseR0, sums[2]);
        kfm_ucf_atomic_add_u64(&slot->noiseR1, sums[3]);
        kfm_ucf_atomic_add_u64(&slot->diff0, sums[4]);
        kfm_ucf_atomic_add_u64(&slot->diff1, sums[5]);
    }
}
#endif
