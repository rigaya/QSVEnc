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

#define RGY_FLT_EPS (1.192092896e-07F) // from float.h

#ifndef Type
#define Type uchar
#endif
#ifndef Type2
#define Type2 uchar2
#endif
#ifndef Type4
#define Type4 uchar4
#endif
#ifndef Type8
#define Type8 uchar8
#endif
#ifndef NNEDI_BIT_DEPTH
#define NNEDI_BIT_DEPTH 8
#endif

#ifndef NNEDI_PRED_XDIA
#error "NNEDI_PRED_XDIA must be defined"
#endif
#ifndef NNEDI_PRED_YDIA
#error "NNEDI_PRED_YDIA must be defined"
#endif
#ifndef NNEDI_PRED_K
#error "NNEDI_PRED_K must be defined"
#endif
#ifndef NNEDI_PRED_NNS
#error "NNEDI_PRED_NNS must be defined"
#endif
#ifndef NNEDI_PRED_QUAL
#error "NNEDI_PRED_QUAL must be defined"
#endif
#ifndef NNEDI_PRED_SUBGROUP_OPT
#define NNEDI_PRED_SUBGROUP_OPT 0
#endif
#ifndef NNEDI_PRED_SUBGROUP_SIZE
#define NNEDI_PRED_SUBGROUP_SIZE 0
#endif
#ifndef __has_builtin
#define __has_builtin(x) 0
#endif
#ifndef NNEDI_AMD
#define NNEDI_AMD 0
#endif
#ifndef NNEDI_KHR_SUBGROUP
#define NNEDI_KHR_SUBGROUP 0
#endif
#if NNEDI_PRED_K != (NNEDI_PRED_XDIA * NNEDI_PRED_YDIA)
#error "NNEDI_PRED_K must match NNEDI_PRED_XDIA * NNEDI_PRED_YDIA"
#endif
#if !(NNEDI_PRED_XDIA == 8 || NNEDI_PRED_XDIA == 16 || NNEDI_PRED_XDIA == 32 || NNEDI_PRED_XDIA == 48)
#error "NNEDI_PRED_XDIA must be one of 8, 16, 32, 48"
#endif
#if !(NNEDI_PRED_YDIA == 4 || NNEDI_PRED_YDIA == 6)
#error "NNEDI_PRED_YDIA must be one of 4, 6"
#endif
#if !(NNEDI_PRED_NNS == 16 || NNEDI_PRED_NNS == 32 || NNEDI_PRED_NNS == 64 || NNEDI_PRED_NNS == 128 || NNEDI_PRED_NNS == 256)
#error "NNEDI_PRED_NNS must be one of 16, 32, 64, 128, 256"
#endif
#if !(NNEDI_PRED_QUAL == 1 || NNEDI_PRED_QUAL == 2)
#error "NNEDI_PRED_QUAL must be one of 1, 2"
#endif

#ifndef NNEDI_PRED_LOCAL_X
#define NNEDI_PRED_LOCAL_X 16
#endif
#ifndef NNEDI_PRED_LOCAL_Y
#define NNEDI_PRED_LOCAL_Y 32
#endif
#if (NNEDI_PRED_NNS % NNEDI_PRED_LOCAL_X) != 0
#error "NNEDI_PRED_NNS must be divisible by NNEDI_PRED_LOCAL_X"
#endif
#define NNEDI_PRED_GROUPS (NNEDI_PRED_NNS / NNEDI_PRED_LOCAL_X)
#define NNEDI_PRED_BLOCK_FLOAT2_COUNT (NNEDI_PRED_K * NNEDI_PRED_LOCAL_X)
#define NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT (NNEDI_PRED_GROUPS * NNEDI_PRED_BLOCK_FLOAT2_COUNT)
#define NNEDI_PRED_BODY_FLOAT2_COUNT (NNEDI_PRED_QUAL * NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT)
#ifndef NNEDI_TILE_GROUPS_X
#define NNEDI_TILE_GROUPS_X 32
#endif
#ifndef NNEDI_TILE_ROWS
#define NNEDI_TILE_ROWS 16
#endif
#define NNEDI_TILE_PIXELS_X (NNEDI_TILE_GROUPS_X * 4)
#define NNEDI_TILE_MASK_COUNT (NNEDI_TILE_GROUPS_X * NNEDI_TILE_ROWS)
#define NNEDI_TILE_MAX_CANDIDATES (NNEDI_TILE_MASK_COUNT * 4)
#define NNEDI_PRE_HIDDEN_COUNT 4
#define NNEDI_PRE_OUTPUT_LANES 4
#define NNEDI_PRE_SAMPLE_ROWS 4
#define NNEDI_PRE_ROW_TAPS 16
#define NNEDI_PRE_CENTER_TAP_OFFSET 2
#define NNEDI_PRE_SAMPLE_COUNT (NNEDI_PRE_SAMPLE_ROWS * NNEDI_PRE_ROW_TAPS)
#define NNEDI_PRE_HIDDEN_WEIGHT4_OFFSET 0
#define NNEDI_PRE_HIDDEN_SCALE4_INDEX (NNEDI_PRE_HIDDEN_WEIGHT4_OFFSET + NNEDI_PRE_SAMPLE_COUNT)
#define NNEDI_PRE_HIDDEN_BIAS4_INDEX (NNEDI_PRE_HIDDEN_SCALE4_INDEX + 1)
#define NNEDI_PRE_OUTPUT_MIX4_OFFSET (NNEDI_PRE_HIDDEN_BIAS4_INDEX + 1)
#define NNEDI_PRE_OUTPUT_BIAS4_INDEX (NNEDI_PRE_OUTPUT_MIX4_OFFSET + NNEDI_PRE_OUTPUT_LANES)
#define NNEDI_PRE_WEIGHT_FLOAT4_COUNT (NNEDI_PRE_OUTPUT_BIAS4_INDEX + 1)
#define NNEDI_PRED_PATCH_AT(row, col) ((row) * NNEDI_PRED_K + (col))
#define NNEDI_PRED_PART_AT(row, col)  ((row) * NNEDI_PRED_LOCAL_X + (col))
// 加重和のオーバーフローを避けるため、重みと判定閾値を同じ比率で縮小する。
#define NNEDI_VOTE_SCALE (1.0f / 1024.0f)
#define NNEDI_PRED_SOFTMAX_DENOM_EPS (1.0e-10f * NNEDI_VOTE_SCALE)
#if NNEDI_XMX || NNEDI_WMMA
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#define NNEDI_PRED_ELLIOTT_OUTPUT_SCALE (5.0f)

#if NNEDI_PRED_SUBGROUP_OPT
#if !(NNEDI_PRED_SUBGROUP_SIZE == 16 || NNEDI_PRED_SUBGROUP_SIZE == 32)
#error "NNEDI_PRED_SUBGROUP_SIZE must be 16 or 32 when NNEDI_PRED_SUBGROUP_OPT is enabled"
#endif
#endif
#if NNEDI_PRED_SUBGROUP_OPT || NNEDI_KHR_SUBGROUP
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#if NNEDI_WMMA
// Wave32の前後半でRDNA 3は偶数行と奇数行、RDNA 4は上8行と下8行を受け取る。
static inline int nnedi_wmma_row_index(const int r, const int group) {
#if NNEDI_WMMA_GFX12
    return r + 8 * group;
#else
    return 2 * r + group;
#endif
}
static inline float nnedi_wmma_row(const float v, const int r) {
    const float lo = sub_group_broadcast(v, nnedi_wmma_row_index(r, 0));
    const float hi = sub_group_broadcast(v, nnedi_wmma_row_index(r, 1));
    return get_sub_group_local_id() < 16 ? lo : hi;
}
#endif

static inline int nnedi_mirror_index(const int pos, const int length) {
    if (length <= 0) {
        return 0;
    }
    if (pos < 0) {
        return -pos - 1;
    }
    if (pos >= length) {
        return length - (pos - length) - 1;
    }
    return pos;
}
static inline void nnedi_load_patch_distributed(
    __local Type *restrict patch,
    const __global uchar *restrict pRef, const int refPitch, const int refOffset,
    const int x, const int y, const bool active, const int tx
) {
#if NNEDI_PRED_XDIA == 8
        for (int chunk = tx; chunk < (NNEDI_PRED_YDIA << 2); chunk += 16) {
            const int row = chunk >> 2;
            const int col = (chunk & 3) << 1;
            __local Type *dst = patch + row * 8 + col;
            const __global Type *src = (const __global Type *)(pRef + refOffset + (y + row) * refPitch + (x + col) * (int)sizeof(Type));
            Type2 v = (Type2)(0);
            if (active) {
                v = vload2(0, src);
            }
            vstore2(v, 0, dst);
        }
#else
    const int chunksPerRow = NNEDI_PRED_XDIA >> 3;
    const int chunks = chunksPerRow * NNEDI_PRED_YDIA;
    for (int chunk = tx; chunk < chunks; chunk += 16) {
        const int row = chunk / chunksPerRow;
        const int col = (chunk - row * chunksPerRow) << 3;
        __local Type *dst = patch + row * NNEDI_PRED_XDIA + col;
        const __global Type *src = (const __global Type *)(pRef + refOffset + (y + row) * refPitch + (x + col) * (int)sizeof(Type));
        Type8 v = (Type8)(0);
        if (active) {
            v = vload8(0, src);
        }
        vstore8(v, 0, dst);
    }
#endif
}

__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_nnedi_pad_ref_and_copy_half_scalar(
    __global uchar *restrict pDst, const int dstPitch, const int dstOffset,
    __global uchar *restrict pRef, const int refPitch, const int refOffset,
    const __global uchar *restrict pSrc, const int srcPitch, const int srcOffset,
    const int width, const int height,
    const int hpad, const int vpad
) {
    const int xBase = (get_global_id(0) << 2) - hpad;
    const int y = get_global_id(1) - vpad;
    const int paddedWidth = ((width + hpad * 2 + 3) >> 2) << 2;

    if (xBase >= paddedWidth - hpad || y >= height + vpad) {
        return;
    }

    const bool pady = (y < 0 || y >= height);
    const int srcy = nnedi_mirror_index(y, height);
    if (xBase >= 0 && xBase + 3 < width) {
        const __global Type *src = (const __global Type *)(pSrc + srcOffset + srcy * srcPitch + xBase * (int)sizeof(Type));
        const Type4 packed = vload4(0, src);
        __global Type *ref = (__global Type *)(pRef + refOffset + (y + vpad) * refPitch + (xBase + hpad) * (int)sizeof(Type));
        vstore4(packed, 0, ref);
        if (!pady) {
            __global Type *dst = (__global Type *)(pDst + dstOffset + y * dstPitch + xBase * (int)sizeof(Type));
            vstore4(packed, 0, dst);
        }
        return;
    }

    for (int lane = 0; lane < 4; lane++) {
        const int x = xBase + lane;
        if (x >= paddedWidth - hpad) {
            continue;
        }
        const bool padx = (x < 0 || x >= width);
        const int srcx = nnedi_mirror_index(x, width);
        const Type v = *(const __global Type *)(pSrc + srcOffset + srcy * srcPitch + srcx * (int)sizeof(Type));

        *(__global Type *)(pRef + refOffset + (y + vpad) * refPitch + (x + hpad) * (int)sizeof(Type)) = v;

        if (!padx && !pady) {
            *(__global Type *)(pDst + dstOffset + y * dstPitch + x * (int)sizeof(Type)) = v;
        }
    }
}

static inline int4 nnedi_to_int4(const Type4 v) {
    return (int4)(v.x, v.y, v.z, v.w);
}

// expf overflow guard: clamp the upper end below the float32 overflow point
// (~88.72). Underflow toward 0 is acceptable in the softmax-style ratio below.
static inline float nnedi_expf(const float f) {
    return native_exp(min(f, 88.0f)) * NNEDI_VOTE_SCALE;
}

static inline float nnedi_reduce16_sum(const __local float *v) {
    float s = 0.0f;
    for (int i = 0; i < 16; i++) {
        s += v[i];
    }
    return s;
}

#if NNEDI_PRED_SUBGROUP_OPT
static inline float nnedi_subgroup_reduce16_float(const float v) {
#if NNEDI_PRED_SUBGROUP_SIZE == 16
    return sub_group_reduce_add(v);
#else
    const uint lane = get_sub_group_local_id();
    const float lo = sub_group_reduce_add((lane < 16u) ? v : 0.0f);
    const float hi = sub_group_reduce_add((lane >= 16u) ? v : 0.0f);
    return (lane < 16u) ? lo : hi;
#endif
}

static inline int nnedi_subgroup_reduce16_int(const int v) {
#if NNEDI_PRED_SUBGROUP_SIZE == 16
    return sub_group_reduce_add(v);
#else
    const uint lane = get_sub_group_local_id();
    const int lo = sub_group_reduce_add((lane < 16u) ? v : 0);
    const int hi = sub_group_reduce_add((lane >= 16u) ? v : 0);
    return (lane < 16u) ? lo : hi;
#endif
}

static inline float nnedi_subgroup_broadcast16_float(const float v) {
#if NNEDI_PRED_SUBGROUP_SIZE == 16
    return sub_group_broadcast(v, 0u);
#else
    const uint lane = get_sub_group_local_id();
    const float lo = sub_group_broadcast(v, 0u);
    const float hi = sub_group_broadcast(v, 16u);
    return (lane < 16u) ? lo : hi;
#endif
}
#endif

static inline int nnedi_round_to_pixel_match(const float value) {
    return (int)(value + 0.5f);
}

#if NNEDI_BIT_DEPTH <= 8
static inline void nnedi_predictor_lane_patch_moments(
    const __local Type *restrict patch,
    __local int *restrict sumPart,
    __local int *restrict sumsqPart,
    const int row,
    const int lane
) {
    int sum = 0;
    int sumsq = 0;
    for (int k = lane; k < NNEDI_PRED_K; k += NNEDI_PRED_LOCAL_X) {
        const int v = (int)patch[k];
        sum += v;
        sumsq += v * v;
    }
    sumPart[NNEDI_PRED_PART_AT(row, lane)] = sum;
    sumsqPart[NNEDI_PRED_PART_AT(row, lane)] = sumsq;
}

static inline void nnedi_predictor_finalize_patch_stats(
    __local int *restrict sumPart,
    __local int *restrict sumsqPart,
    __local float *restrict avg,
    __local float *restrict stddev,
    __local float *restrict invvar,
    const int row
) {
    int sumAll = 0;
    int sumsqAll = 0;
    __local int *sumPartRow = sumPart + row * NNEDI_PRED_LOCAL_X;
    __local int *sumsqPartRow = sumsqPart + row * NNEDI_PRED_LOCAL_X;
    for (int i = 0; i < NNEDI_PRED_LOCAL_X; i++) {
        sumAll += sumPartRow[i];
        sumsqAll += sumsqPartRow[i];
    }
    const float scale = 1.0f / (float)NNEDI_PRED_K;
    const float avg_ = (float)sumAll * scale;
    float stddev_ = (float)sumsqAll * scale - avg_ * avg_;
    float invvar_ = 0.0f;
    if (stddev_ <= RGY_FLT_EPS) {
        stddev_ = 0.0f;
    } else {
        stddev_ = sqrt(stddev_);
        invvar_ = 1.0f / stddev_;
    }
    avg[row] = avg_;
    stddev[row] = stddev_;
    invvar[row] = invvar_;
}
#else
static inline void nnedi_predictor_lane_patch_sum(
    const __local Type *restrict patch,
    __local int *restrict sumPart,
    const int row,
    const int lane
) {
    int sum = 0;
    for (int k = lane; k < NNEDI_PRED_K; k += NNEDI_PRED_LOCAL_X) {
        sum += (int)patch[k];
    }
    sumPart[NNEDI_PRED_PART_AT(row, lane)] = sum;
}

static inline void nnedi_predictor_finalize_patch_avg(
    __local int *restrict sumPart,
    __local float *restrict avg,
    const int row
) {
    int sumAll = 0;
    __local int *sumPartRow = sumPart + row * NNEDI_PRED_LOCAL_X;
    for (int i = 0; i < NNEDI_PRED_LOCAL_X; i++) {
        sumAll += sumPartRow[i];
    }
    avg[row] = (float)sumAll * (1.0f / (float)NNEDI_PRED_K);
}

static inline void nnedi_predictor_lane_patch_variance(
    const __local Type *restrict patch,
    __local float *restrict varPart,
    const int row,
    const int lane,
    const float avg
) {
    float sumsq = 0.0f;
    for (int k = lane; k < NNEDI_PRED_K; k += NNEDI_PRED_LOCAL_X) {
        const float diff = (float)patch[k] - avg;
        sumsq = fma(diff, diff, sumsq);
    }
    varPart[NNEDI_PRED_PART_AT(row, lane)] = sumsq;
}

static inline void nnedi_predictor_finalize_patch_stddev(
    __local float *restrict varPart,
    __local float *restrict stddev,
    __local float *restrict invvar,
    const int row
) {
    const int partBase = row * NNEDI_PRED_LOCAL_X;
    float stddev_ = nnedi_reduce16_sum(&varPart[partBase]) * (1.0f / (float)NNEDI_PRED_K);
    float invvar_ = 0.0f;
    if (stddev_ <= RGY_FLT_EPS) {
        stddev_ = 0.0f;
    } else {
        stddev_ = sqrt(stddev_);
        invvar_ = 1.0f / stddev_;
    }
    stddev[row] = stddev_;
    invvar[row] = invvar_;
}
#endif

static inline float2 nnedi_predictor_lane_vote(
    const __local Type *restrict patch,
    const __global float2 *restrict weightsBody,
    const __global float2 *restrict weightsBias,
    const int tx,
    const int q,
    const float invvar
) {
    float weightedElliottVoteSum = 0.0f;
    float softmaxVoteWeightSum = 0.0f;
    const __global float2 *neuronBlockWeights = weightsBody + q * NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT;
    const __global float2 *neuronBiasPtr = weightsBias + q * NNEDI_PRED_NNS + tx;
    for (int neuronGroup = 0; neuronGroup < NNEDI_PRED_GROUPS; neuronGroup++) {
        // Weights are repacked into a contiguous fp32 layout for coalesced vector loads.
        // The predictor body is stored as [q][neuronBlock16][sample][lane], so
        // tx=0..15 read adjacent float2 values for each sample.
        // 8サンプルずつまとめてロードすることでIGCの1ロード毎ストールと64 GRF分のアドレス先行展開を回避する
        float2 weightedPatchSums = (float2)(0.0f, 0.0f);
        __attribute__((opencl_unroll_hint(1)))
        for (int s = 0; s < NNEDI_PRED_K; s += 8) {
            const int base = s * NNEDI_PRED_LOCAL_X + tx;
            const float2 w0 = neuronBlockWeights[base + 0 * NNEDI_PRED_LOCAL_X];
            const float2 w1 = neuronBlockWeights[base + 1 * NNEDI_PRED_LOCAL_X];
            const float2 w2 = neuronBlockWeights[base + 2 * NNEDI_PRED_LOCAL_X];
            const float2 w3 = neuronBlockWeights[base + 3 * NNEDI_PRED_LOCAL_X];
            const float2 w4 = neuronBlockWeights[base + 4 * NNEDI_PRED_LOCAL_X];
            const float2 w5 = neuronBlockWeights[base + 5 * NNEDI_PRED_LOCAL_X];
            const float2 w6 = neuronBlockWeights[base + 6 * NNEDI_PRED_LOCAL_X];
            const float2 w7 = neuronBlockWeights[base + 7 * NNEDI_PRED_LOCAL_X];
            weightedPatchSums = fma((float)(int)patch[s + 0], w0, weightedPatchSums);
            weightedPatchSums = fma((float)(int)patch[s + 1], w1, weightedPatchSums);
            weightedPatchSums = fma((float)(int)patch[s + 2], w2, weightedPatchSums);
            weightedPatchSums = fma((float)(int)patch[s + 3], w3, weightedPatchSums);
            weightedPatchSums = fma((float)(int)patch[s + 4], w4, weightedPatchSums);
            weightedPatchSums = fma((float)(int)patch[s + 5], w5, weightedPatchSums);
            weightedPatchSums = fma((float)(int)patch[s + 6], w6, weightedPatchSums);
            weightedPatchSums = fma((float)(int)patch[s + 7], w7, weightedPatchSums);
        }

        const float2 neuronBias = *neuronBiasPtr;
        const float softmaxLogit = fma(weightedPatchSums.x, invvar, neuronBias.x);
        const float elliottInput = fma(weightedPatchSums.y, invvar, neuronBias.y);
        const float softmaxVoteWeight = nnedi_expf(softmaxLogit);
        weightedElliottVoteSum += softmaxVoteWeight * (elliottInput / (1.0f + fabs(elliottInput)));
        softmaxVoteWeightSum += softmaxVoteWeight;
        neuronBlockWeights += NNEDI_PRED_BLOCK_FLOAT2_COUNT;
        neuronBiasPtr += NNEDI_PRED_LOCAL_X;
    }
    return (float2)(weightedElliottVoteSum, softmaxVoteWeightSum);
}

static inline float nnedi_predictor_merge_votes(
    const __local float *restrict weightedElliottVoteParts,
    const __local float *restrict softmaxVoteWeightParts,
    const int row,
    const float avg,
    const float stddev,
    const float result
) {
    const int partBase = row * NNEDI_PRED_LOCAL_X;
    const float weightedElliottVoteSum = nnedi_reduce16_sum(&weightedElliottVoteParts[partBase]);
    const float softmaxVoteWeightSum = nnedi_reduce16_sum(&softmaxVoteWeightParts[partBase]);
    if (softmaxVoteWeightSum > NNEDI_PRED_SOFTMAX_DENOM_EPS) {
        return result + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weightedElliottVoteSum) / softmaxVoteWeightSum) * stddev + avg;
    }
    return result + avg;
}

#if NNEDI_PRED_SUBGROUP_OPT
static inline float nnedi_predictor_merge_vote_sums(
    const float weightedElliottVoteSum,
    const float softmaxVoteWeightSum,
    const float avg,
    const float stddev,
    const float result
) {
    if (softmaxVoteWeightSum > NNEDI_PRED_SOFTMAX_DENOM_EPS) {
        return result + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weightedElliottVoteSum) / softmaxVoteWeightSum) * stddev + avg;
    }
    return result + avg;
}
#endif

static inline void nnedi_predictor_write_result(
    __global uchar *restrict pDst,
    const int dstPitch,
    const int dstOffset,
    const int x,
    const int y,
    const float result,
    const int valMin,
    const int valMax
) {
    const float scale = 1.0f / (float)NNEDI_PRED_QUAL;
    *(__global Type *)(pDst + dstOffset + y * dstPitch + x * (int)sizeof(Type)) = (Type)clamp(nnedi_round_to_pixel_match(result * scale), valMin, valMax);
}

#define NNEDI_PRE_LOCAL_Y (NNEDI_TILE_ROWS / 2)
#define NNEDI_PRE_THREADS (NNEDI_TILE_GROUPS_X * NNEDI_PRE_LOCAL_Y)

static inline void nnedi_prescreen_cache_weights(
    __local float4 *restrict prescreenWeights,
    const __global float *restrict weights,
    const int tid,
    const int stride
) {
    // Prescreener weights are a compact fp32 MLP block:
    // [sample][hidden4], hidden scale/bias, [outputLane][hidden4], output bias.
    // Caching it as one float4 array keeps the kernel layout tied to GPU vector
    // reads instead of the source weight-file prescreener packing.
    const __global float4 *weights4 = (const __global float4 *)weights;
    for (int i = tid; i < NNEDI_PRE_WEIGHT_FLOAT4_COUNT; i += stride) {
        prescreenWeights[i] = weights4[i];
    }
}

#if NNEDI_AMD
// AMD GPUではprescreen重みを__global constのまま参照することでSMEM(スカラーキャッシュ/SGPR)に乗り、
// LDS経由でのVGPR大量消費とレジスタスピルを回避できる。
#define NNEDI_PRE_WEIGHT_AS __global
#else
#define NNEDI_PRE_WEIGHT_AS __local
#endif

#if NNEDI_BIT_DEPTH <= 8
static inline void nnedi_prescreen_accumulate_pair_row_u8(
    const uint a0, const uint a1, const uint a2, const uint a3, const uint a4,
    const uint b0, const uint b1, const uint b2, const uint b3, const uint b4,
    const NNEDI_PRE_WEIGHT_AS float4 *restrict weights,
    float4 *restrict hiddenDot0,
    float4 *restrict hiddenDot1
) {
    // 重みweights[0..15]を1回だけSLMから読み出し、縦に隣接する2行分(sum0/sum1)へ同時にFMA適用する。
    // これにより重みSLMロードを半減させつつ、2本の独立FMAチェーンで命令レベル並列性(ILP)を引き出す。
    float4 sum0 = (float4)(0.0f);
    float4 sum1 = (float4)(0.0f);
    float4 w;
    {
        const uchar4 ua = as_uchar4(a0);
        const uchar4 ub = as_uchar4(b0);
        w = weights[ 0]; sum0 = fma((float4)((float)ua.z), w, sum0); sum1 = fma((float4)((float)ub.z), w, sum1);
        w = weights[ 1]; sum0 = fma((float4)((float)ua.w), w, sum0); sum1 = fma((float4)((float)ub.w), w, sum1);
    }
    {
        const float4 fa = convert_float4(as_uchar4(a1));
        const float4 fb = convert_float4(as_uchar4(b1));
        w = weights[ 2]; sum0 = fma((float4)(fa.x), w, sum0); sum1 = fma((float4)(fb.x), w, sum1);
        w = weights[ 3]; sum0 = fma((float4)(fa.y), w, sum0); sum1 = fma((float4)(fb.y), w, sum1);
        w = weights[ 4]; sum0 = fma((float4)(fa.z), w, sum0); sum1 = fma((float4)(fb.z), w, sum1);
        w = weights[ 5]; sum0 = fma((float4)(fa.w), w, sum0); sum1 = fma((float4)(fb.w), w, sum1);
    }
    {
        const float4 fa = convert_float4(as_uchar4(a2));
        const float4 fb = convert_float4(as_uchar4(b2));
        w = weights[ 6]; sum0 = fma((float4)(fa.x), w, sum0); sum1 = fma((float4)(fb.x), w, sum1);
        w = weights[ 7]; sum0 = fma((float4)(fa.y), w, sum0); sum1 = fma((float4)(fb.y), w, sum1);
        w = weights[ 8]; sum0 = fma((float4)(fa.z), w, sum0); sum1 = fma((float4)(fb.z), w, sum1);
        w = weights[ 9]; sum0 = fma((float4)(fa.w), w, sum0); sum1 = fma((float4)(fb.w), w, sum1);
    }
    {
        const float4 fa = convert_float4(as_uchar4(a3));
        const float4 fb = convert_float4(as_uchar4(b3));
        w = weights[10]; sum0 = fma((float4)(fa.x), w, sum0); sum1 = fma((float4)(fb.x), w, sum1);
        w = weights[11]; sum0 = fma((float4)(fa.y), w, sum0); sum1 = fma((float4)(fb.y), w, sum1);
        w = weights[12]; sum0 = fma((float4)(fa.z), w, sum0); sum1 = fma((float4)(fb.z), w, sum1);
        w = weights[13]; sum0 = fma((float4)(fa.w), w, sum0); sum1 = fma((float4)(fb.w), w, sum1);
    }
    {
        const uchar4 ua = as_uchar4(a4);
        const uchar4 ub = as_uchar4(b4);
        w = weights[14]; sum0 = fma((float4)((float)ua.x), w, sum0); sum1 = fma((float4)((float)ub.x), w, sum1);
        w = weights[15]; sum0 = fma((float4)((float)ua.y), w, sum0); sum1 = fma((float4)((float)ub.y), w, sum1);
    }
    *hiddenDot0 += sum0;
    *hiddenDot1 += sum1;
}
#endif

static inline float4 nnedi_prescreen_accumulate_aligned_window4(
    const int4 v0,
    const int4 v1,
    const int4 v2,
    const int4 v3,
    const int4 v4,
    const NNEDI_PRE_WEIGHT_AS float4 *restrict weights
) {
    float4 sum = (float4)(0.0f);
    sum = fma((float4)((float)v0.z), weights[ 0], sum);
    sum = fma((float4)((float)v0.w), weights[ 1], sum);
    sum = fma((float4)((float)v1.x), weights[ 2], sum);
    sum = fma((float4)((float)v1.y), weights[ 3], sum);
    sum = fma((float4)((float)v1.z), weights[ 4], sum);
    sum = fma((float4)((float)v1.w), weights[ 5], sum);
    sum = fma((float4)((float)v2.x), weights[ 6], sum);
    sum = fma((float4)((float)v2.y), weights[ 7], sum);
    sum = fma((float4)((float)v2.z), weights[ 8], sum);
    sum = fma((float4)((float)v2.w), weights[ 9], sum);
    sum = fma((float4)((float)v3.x), weights[10], sum);
    sum = fma((float4)((float)v3.y), weights[11], sum);
    sum = fma((float4)((float)v3.z), weights[12], sum);
    sum = fma((float4)((float)v3.w), weights[13], sum);
    sum = fma((float4)((float)v4.x), weights[14], sum);
    sum = fma((float4)((float)v4.y), weights[15], sum);
    return sum;
}

static inline float4 nnedi_prescreen_hidden_response4(
    const __global Type4 *restrict ref4,
    const int refPitch4,
    const int xbase,
    const int ybase,
    const NNEDI_PRE_WEIGHT_AS float4 *restrict prescreenWeights
) {
    float4 sum = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (int y = 0; y < NNEDI_PRE_SAMPLE_ROWS; y++) {
        const int refRow = (y + ybase) * refPitch4;
        const int4 v0 = nnedi_to_int4(ref4[xbase + 0 + refRow]);
        const int4 v1 = nnedi_to_int4(ref4[xbase + 1 + refRow]);
        const int4 v2 = nnedi_to_int4(ref4[xbase + 2 + refRow]);
        const int4 v3 = nnedi_to_int4(ref4[xbase + 3 + refRow]);
        const int4 v4 = nnedi_to_int4(ref4[xbase + 4 + refRow]);
        const NNEDI_PRE_WEIGHT_AS float4 *rowWeights = prescreenWeights + NNEDI_PRE_HIDDEN_WEIGHT4_OFFSET + y * NNEDI_PRE_ROW_TAPS;
        sum += nnedi_prescreen_accumulate_aligned_window4(v0, v1, v2, v3, v4, rowWeights);
    }
    return sum;
}

static inline float4 nnedi_prescreen_hidden_activation4(
    const float4 hiddenDot,
    const NNEDI_PRE_WEIGHT_AS float4 *restrict prescreenWeights
) {
    const float4 hiddenInput = fma(
        hiddenDot,
        prescreenWeights[NNEDI_PRE_HIDDEN_SCALE4_INDEX],
        prescreenWeights[NNEDI_PRE_HIDDEN_BIAS4_INDEX]);
    return hiddenInput / (fabs(hiddenInput) + 1.0f);
}

static inline float4 nnedi_prescreen_output_logits4(
    const float4 hiddenActivation,
    const NNEDI_PRE_WEIGHT_AS float4 *restrict prescreenWeights
) {
    const NNEDI_PRE_WEIGHT_AS float4 *outputMix = prescreenWeights + NNEDI_PRE_OUTPUT_MIX4_OFFSET;
    return (float4)(
        dot(hiddenActivation, outputMix[0]),
        dot(hiddenActivation, outputMix[1]),
        dot(hiddenActivation, outputMix[2]),
        dot(hiddenActivation, outputMix[3])) + prescreenWeights[NNEDI_PRE_OUTPUT_BIAS4_INDEX];
}

static inline float4 nnedi_prescreen_classify4(
    const __global uchar *restrict pRef,
    const int refPitch,
    const int refOffset,
    const int xbase,
    const int ybase,
    const NNEDI_PRE_WEIGHT_AS float4 *restrict prescreenWeights
) {
    const __global Type4 *ref4 = (const __global Type4 *)(pRef + refOffset);
    const int refPitch4 = refPitch / (4 * (int)sizeof(Type));
    const float4 hiddenDot = nnedi_prescreen_hidden_response4(ref4, refPitch4, xbase, ybase, prescreenWeights);
    const float4 hiddenActivation = nnedi_prescreen_hidden_activation4(hiddenDot, prescreenWeights);
    return nnedi_prescreen_output_logits4(hiddenActivation, prescreenWeights);
}

static inline int nnedi_prescreen_valid_lane_mask(const int xpixel, const int width) {
    const int remain = width - xpixel;
    return (remain >= 4) ? 15 : ((remain <= 0) ? 0 : ((1 << remain) - 1));
}

static inline int nnedi_prescreen_candidate_mask(const float4 result, const int validLaneMask) {
    const int4 bits = select((int4)(0), (int4)(1, 2, 4, 8), result <= (float4)(0.0f));
    return (bits.x | bits.y | bits.z | bits.w) & validLaneMask;
}

static inline int nnedi_prescreen_lane_count(const int mask) {
    return popcount((uint)(mask & 15));
}

// Intel向けの候補数集計とサブグループ内同期は、他のGPUでは従来のワークグループ版を使う。
// Radeonではサブグループ版で一部の候補画素が書き込まれないことがある。
#define NNEDI_INTEL_SUBGROUP (NNEDI_INTEL && NNEDI_PRED_SUBGROUP_OPT)
#if !NNEDI_INTEL_SUBGROUP
static inline void nnedi_local_prefix512(__local int *restrict prefix, const int tid, const int count) {
    prefix[tid] = count;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int offset = 1; offset < NNEDI_TILE_MASK_COUNT; offset <<= 1) {
        const int addend = (tid >= offset) ? prefix[tid - offset] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        prefix[tid] += addend;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
#endif

static inline ushort nnedi_pack_tile_xy(const int x, const int y) {
    return (ushort)((y << 7) | x);
}

static inline void nnedi_unpack_tile_xy(const ushort packed, int *restrict x, int *restrict y) {
    *x = (int)(packed & 127);
    *y = (int)(packed >> 7);
}

static inline void nnedi_predictor_expand_tile_masks(
    __local ushort *restrict candidateQueue,
    __local int *restrict candidatePrefix,
    const __global uchar *restrict candidateMask,
    const int maskOffset,
    const int tid
) {
    const int mask = (int)(candidateMask[maskOffset + tid] & 15);
    const int count = nnedi_prescreen_lane_count(mask);
#if NNEDI_INTEL_SUBGROUP
    // subgroup scanによりHillis-Steeleの19回バリアを2回に削減する
    const uint sgSize = (uint)NNEDI_PRED_SUBGROUP_SIZE;
    const uint sgId = get_sub_group_id();
    const uint sgLane = get_sub_group_local_id();
    const int sgInc = sub_group_scan_inclusive_add(count);
    if (sgLane == sgSize - 1u) {
        candidatePrefix[sgId] = sgInc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint numSg = (uint)(NNEDI_TILE_MASK_COUNT / NNEDI_PRED_SUBGROUP_SIZE);
    if (sgId == 0u) {
        const int v0 = (sgLane < numSg) ? candidatePrefix[sgLane] : 0;
        const int s0 = sub_group_scan_inclusive_add(v0);
        if (sgLane < numSg) {
            candidatePrefix[sgLane] = s0 - v0;
        }
#if (NNEDI_TILE_MASK_COUNT / NNEDI_PRED_SUBGROUP_SIZE) > NNEDI_PRED_SUBGROUP_SIZE
        const int carry = sub_group_broadcast(s0, sgSize - 1u);
        const uint idx1 = sgLane + sgSize;
        const int v1 = (idx1 < numSg) ? candidatePrefix[idx1] : 0;
        const int s1 = sub_group_scan_inclusive_add(v1);
        if (idx1 < numSg) {
            candidatePrefix[idx1] = carry + s1 - v1;
        }
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int index = candidatePrefix[sgId] + sgInc - count;
#elif NNEDI_KHR_SUBGROUP
    // AMD GPU等のcl_khr_subgroups向け: 2回のbarrierのみでprefix scanを完了する (Wave32/Wave64両対応)。
    const uint sgSize = get_sub_group_size();
    const uint sgId = get_sub_group_id();
    const uint sgLane = get_sub_group_local_id();
    const int sgInc = sub_group_scan_inclusive_add(count);
    if (sgLane == sgSize - 1u) {
        candidatePrefix[sgId] = sgInc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        const uint numSg = get_num_sub_groups();
        int acc = 0;
        for (uint i = 0u; i < numSg; i++) {
            const int v = candidatePrefix[i];
            candidatePrefix[i] = acc;
            acc += v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int index = candidatePrefix[sgId] + sgInc - count;
#else
    nnedi_local_prefix512(candidatePrefix, tid, count);
    int index = candidatePrefix[tid] - count;
#endif
    const int groupX = tid - (tid / NNEDI_TILE_GROUPS_X) * NNEDI_TILE_GROUPS_X;
    const int y = tid / NNEDI_TILE_GROUPS_X;
    const int x = groupX << 2;
    if (mask & 1) candidateQueue[index++] = nnedi_pack_tile_xy(x + 0, y);
    if (mask & 2) candidateQueue[index++] = nnedi_pack_tile_xy(x + 1, y);
    if (mask & 4) candidateQueue[index++] = nnedi_pack_tile_xy(x + 2, y);
    if (mask & 8) candidateQueue[index++] = nnedi_pack_tile_xy(x + 3, y);
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline int4 nnedi_keys_cubic_fallback4(
    const int4 upperOuterPixels,
    const int4 upperInnerPixels,
    const int4 lowerInnerPixels,
    const int4 lowerOuterPixels,
    const int valMin,
    const int valMax
) {
    return clamp(
        ((upperOuterPixels * -3 + (upperInnerPixels + lowerInnerPixels) * 19 + lowerOuterPixels * -3 + 16) >> 5),
        (int4)(valMin), (int4)(valMax));
}

static inline void nnedi_prescreen_write_cubic4(
    __global uchar *restrict pDst,
    const int dstPitch,
    const int dstOffset,
    const __global uchar *restrict pRef,
    const int refPitch,
    const int refOffset,
    const int xbase,
    const int ybase,
    const int xpixel,
    const int valMin,
    const int valMax,
    const int laneMask
) {
    const __global Type4 *ref4 = (const __global Type4 *)(pRef + refOffset);
    const int refPitch4 = refPitch / (4 * (int)sizeof(Type));
    const int4 upperOuterPixels = nnedi_to_int4(ref4[(xbase + 2) + (ybase + 0) * refPitch4]);
    const int4 upperInnerPixels = nnedi_to_int4(ref4[(xbase + 2) + (ybase + 1) * refPitch4]);
    const int4 lowerInnerPixels = nnedi_to_int4(ref4[(xbase + 2) + (ybase + 2) * refPitch4]);
    const int4 lowerOuterPixels = nnedi_to_int4(ref4[(xbase + 2) + (ybase + 3) * refPitch4]);
    const int4 cubicInterpolatedPixels = nnedi_keys_cubic_fallback4(
        upperOuterPixels, upperInnerPixels, lowerInnerPixels, lowerOuterPixels, valMin, valMax);
    __global Type *dstPixels = (__global Type *)(pDst + dstOffset + ybase * dstPitch + xpixel * (int)sizeof(Type));
    if (laneMask == 15) {
        vstore4((Type4)(
            (Type)cubicInterpolatedPixels.x,
            (Type)cubicInterpolatedPixels.y,
            (Type)cubicInterpolatedPixels.z,
            (Type)cubicInterpolatedPixels.w), 0, dstPixels);
    } else {
        if (laneMask & 1) dstPixels[0] = (Type)cubicInterpolatedPixels.x;
        if (laneMask & 2) dstPixels[1] = (Type)cubicInterpolatedPixels.y;
        if (laneMask & 4) dstPixels[2] = (Type)cubicInterpolatedPixels.z;
        if (laneMask & 8) dstPixels[3] = (Type)cubicInterpolatedPixels.w;
    }
}

__attribute__((reqd_work_group_size(NNEDI_TILE_GROUPS_X, NNEDI_PRE_LOCAL_Y, 1)))
#if NNEDI_PRE_THREADS <= 64 && defined(NNEDI_PRED_REQD_SUBGROUP_SIZE) && NNEDI_PRED_REQD_SUBGROUP_SIZE == 16
// Gen9等で64スレッドWGがSIMD32(2 HWスレッド/WG)になりSLM上限でOccupancyが低下するのを防ぐ。
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void kernel_nnedi_prescreen_cubic(
    __global uchar *restrict pDst, const int dstPitch, const int dstOffset,
    const __global uchar *restrict pRef, const int refPitch, const int refOffset,
    const __global float *restrict weights,
    __global uchar *restrict candidateMask, __global int *restrict numblocks,
    const int width4, const int width, const int height, const int valMin, const int valMax
) {
    // 1スレッドが縦に隣接する2行(ty0, ty1)を担当し、5行分のrefTile読込と重みSLMロードを共有する。
    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int ty0 = ty << 1;
    const int ty1 = ty0 + 1;
    const int tid = tx + ty * NNEDI_TILE_GROUPS_X;
    const int xbase = tx + get_group_id(0) * NNEDI_TILE_GROUPS_X;
    const int ybase0 = ty0 + get_group_id(1) * NNEDI_TILE_ROWS;
    const int ybase1 = ybase0 + 1;

#if NNEDI_AMD
    const __global float4 *restrict prescreenWeights = (const __global float4 *restrict)weights;
#else
    __local float4 prescreenWeights[NNEDI_PRE_WEIGHT_FLOAT4_COUNT];
#endif
#if NNEDI_BIT_DEPTH <= 8
    // 5x4窓の横5倍・縦4倍の重複グローバル読込とfallback cubicの4回再読込を排除するため、
    // タイル+haloを1回のbarrierでSLMへキャッシュする (stride +5でバンク競合回避)。
    __local uint refTile[NNEDI_TILE_ROWS + 3][NNEDI_TILE_GROUPS_X + 5];
#endif
#if NNEDI_INTEL_SUBGROUP || NNEDI_KHR_SUBGROUP
    __local int candidateCount[64];
#else
    __local int candidateCount[NNEDI_PRE_THREADS];
#endif

#if !NNEDI_AMD
    nnedi_prescreen_cache_weights(prescreenWeights, weights, tid, NNEDI_PRE_THREADS);
#endif
#if NNEDI_BIT_DEPTH <= 8
    {
        const int tileW4 = NNEDI_TILE_GROUPS_X + 4;
        const int tileTotal = tileW4 * (NNEDI_TILE_ROWS + 3);
        const int gxBase = get_group_id(0) * NNEDI_TILE_GROUPS_X;
        const int gyBase = get_group_id(1) * NNEDI_TILE_ROWS;
        const __global uint *refU = (const __global uint *)(pRef + refOffset);
        const int refPitch4 = refPitch >> 2;
        for (int idx = tid; idx < tileTotal; idx += NNEDI_PRE_THREADS) {
            const int cy = idx / tileW4;
            const int cx = idx - cy * tileW4;
            const int rx = gxBase + cx;
            const int ry = gyBase + cy;
            refTile[cy][cx] = (rx < width4 + 4 && ry < height + 3) ? refU[rx + ry * refPitch4] : 0u;
        }
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 result0 = (float4)(1.0f, 1.0f, 1.0f, 1.0f);
    float4 result1 = (float4)(1.0f, 1.0f, 1.0f, 1.0f);
    const bool validX = xbase < width4;
    const bool valid0 = validX && ybase0 < height;
    const bool valid1 = validX && ybase1 < height;
    const int xpixel = xbase << 2;
    const int validLaneMask0 = valid0 ? nnedi_prescreen_valid_lane_mask(xpixel, width) : 0;
    const int validLaneMask1 = valid1 ? nnedi_prescreen_valid_lane_mask(xpixel, width) : 0;

#if NNEDI_BIT_DEPTH <= 8
    uint c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u;
    if (valid0) {
        float4 hiddenDot0 = (float4)(0.0f);
        float4 hiddenDot1 = (float4)(0.0f);
        uint a0 = refTile[ty0 + 0][tx + 0];
        uint a1 = refTile[ty0 + 0][tx + 1];
        uint a2 = refTile[ty0 + 0][tx + 2];
        uint a3 = refTile[ty0 + 0][tx + 3];
        uint a4 = refTile[ty0 + 0][tx + 4];
        c0 = a2;

#if NNEDI_AMD
        // AMD LLVMの過度な展開・重み先読みによるVGPR爆発(256/spill)を抑止するためループを展開しない。
        __attribute__((opencl_unroll_hint(1)))
#else
        #pragma unroll
#endif
        for (int y = 0; y < NNEDI_PRE_SAMPLE_ROWS; y++) {
            const uint b0 = refTile[ty0 + y + 1][tx + 0];
            const uint b1 = refTile[ty0 + y + 1][tx + 1];
            const uint b2 = refTile[ty0 + y + 1][tx + 2];
            const uint b3 = refTile[ty0 + y + 1][tx + 3];
            const uint b4 = refTile[ty0 + y + 1][tx + 4];
            if (y == 0) c1 = b2;
            else if (y == 1) c2 = b2;
            else if (y == 2) c3 = b2;
            else c4 = b2;
            const NNEDI_PRE_WEIGHT_AS float4 *rowWeights = prescreenWeights + NNEDI_PRE_HIDDEN_WEIGHT4_OFFSET + y * NNEDI_PRE_ROW_TAPS;
            nnedi_prescreen_accumulate_pair_row_u8(
                a0, a1, a2, a3, a4,
                b0, b1, b2, b3, b4,
                rowWeights, &hiddenDot0, &hiddenDot1);
            a0 = b0; a1 = b1; a2 = b2; a3 = b3; a4 = b4;
        }
        result0 = nnedi_prescreen_output_logits4(
            nnedi_prescreen_hidden_activation4(hiddenDot0, prescreenWeights), prescreenWeights);
        if (valid1) {
            result1 = nnedi_prescreen_output_logits4(
                nnedi_prescreen_hidden_activation4(hiddenDot1, prescreenWeights), prescreenWeights);
        }
    }
#else
    if (valid0) {
        result0 = nnedi_prescreen_classify4(pRef, refPitch, refOffset, xbase, ybase0, prescreenWeights);
    }
    if (valid1) {
        result1 = nnedi_prescreen_classify4(pRef, refPitch, refOffset, xbase, ybase1, prescreenWeights);
    }
#endif

    const int mask0 = nnedi_prescreen_candidate_mask(result0, validLaneMask0);
    const int mask1 = nnedi_prescreen_candidate_mask(result1, validLaneMask1);
    const int num0 = nnedi_prescreen_lane_count(mask0);
    const int num1 = nnedi_prescreen_lane_count(mask1);
    const int bid = get_group_id(0) + get_group_id(1) * get_num_groups(0);
    const int maskBase = bid * NNEDI_TILE_MASK_COUNT;
    candidateMask[maskBase + tx + ty0 * NNEDI_TILE_GROUPS_X] = (uchar)mask0;
    candidateMask[maskBase + tx + ty1 * NNEDI_TILE_GROUPS_X] = (uchar)mask1;

    const int num = num0 + num1;
#if NNEDI_INTEL_SUBGROUP
    const int sgSum = sub_group_reduce_add(num);
    if (get_sub_group_local_id() == 0u) {
        candidateCount[get_sub_group_id()] = sgSum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_id() == 0u) {
        const uint numSg = get_num_sub_groups();
        const uint sgSize = get_sub_group_size();
        const uint lane = get_sub_group_local_id();
        int v = 0;
        for (uint i = lane; i < numSg; i += sgSize) {
            v += candidateCount[i];
        }
        const int total = sub_group_reduce_add(v);
        if (lane == 0u) {
            numblocks[bid] = total;
        }
    }
#elif NNEDI_KHR_SUBGROUP
    const int sgSum = sub_group_reduce_add(num);
    if (get_sub_group_local_id() == 0u) {
        candidateCount[get_sub_group_id()] = sgSum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        const uint numSg = get_num_sub_groups();
        int total = 0;
        for (uint i = 0u; i < numSg; i++) {
            total += candidateCount[i];
        }
        numblocks[bid] = total;
    }
#else
    candidateCount[tid] = num;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = NNEDI_PRE_THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            candidateCount[tid] += candidateCount[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        numblocks[bid] = candidateCount[0];
    }
#endif

    if (num0 < 4 && valid0) {
#if NNEDI_BIT_DEPTH <= 8
        const int4 cubicInterpolatedPixels = nnedi_keys_cubic_fallback4(
            convert_int4(as_uchar4(c0)),
            convert_int4(as_uchar4(c1)),
            convert_int4(as_uchar4(c2)),
            convert_int4(as_uchar4(c3)), valMin, valMax);
        __global uchar *dstPixels = pDst + dstOffset + ybase0 * dstPitch + xpixel;
        if (validLaneMask0 == 15) {
            vstore4(convert_uchar4(cubicInterpolatedPixels), 0, dstPixels);
        } else {
            if (validLaneMask0 & 1) dstPixels[0] = (uchar)cubicInterpolatedPixels.x;
            if (validLaneMask0 & 2) dstPixels[1] = (uchar)cubicInterpolatedPixels.y;
            if (validLaneMask0 & 4) dstPixels[2] = (uchar)cubicInterpolatedPixels.z;
            if (validLaneMask0 & 8) dstPixels[3] = (uchar)cubicInterpolatedPixels.w;
        }
#else
        nnedi_prescreen_write_cubic4(
            pDst, dstPitch, dstOffset,
            pRef, refPitch, refOffset,
            xbase, ybase0, xpixel,
            valMin, valMax,
            validLaneMask0);
#endif
    }
    if (num1 < 4 && valid1) {
#if NNEDI_BIT_DEPTH <= 8
        const int4 cubicInterpolatedPixels = nnedi_keys_cubic_fallback4(
            convert_int4(as_uchar4(c1)),
            convert_int4(as_uchar4(c2)),
            convert_int4(as_uchar4(c3)),
            convert_int4(as_uchar4(c4)), valMin, valMax);
        __global uchar *dstPixels = pDst + dstOffset + ybase1 * dstPitch + xpixel;
        if (validLaneMask1 == 15) {
            vstore4(convert_uchar4(cubicInterpolatedPixels), 0, dstPixels);
        } else {
            if (validLaneMask1 & 1) dstPixels[0] = (uchar)cubicInterpolatedPixels.x;
            if (validLaneMask1 & 2) dstPixels[1] = (uchar)cubicInterpolatedPixels.y;
            if (validLaneMask1 & 4) dstPixels[2] = (uchar)cubicInterpolatedPixels.z;
            if (validLaneMask1 & 8) dstPixels[3] = (uchar)cubicInterpolatedPixels.w;
        }
#else
        nnedi_prescreen_write_cubic4(
            pDst, dstPitch, dstOffset,
            pRef, refPitch, refOffset,
            xbase, ybase1, xpixel,
            valMin, valMax,
            validLaneMask1);
#endif
    }
}

__attribute__((reqd_work_group_size(NNEDI_PRED_LOCAL_X, NNEDI_PRED_LOCAL_Y, 1)))
#if defined(NNEDI_PRED_REQD_SUBGROUP_SIZE) && NNEDI_PRED_REQD_SUBGROUP_SIZE > 0
// コンパイラが自動選択するSIMD幅 (Arc A310ではSIMD8) ではサブグループ版を使えないため、
// cl_intel_required_subgroup_size対応デバイスではホストが幅を指定してビルドする
__attribute__((intel_reqd_sub_group_size(NNEDI_PRED_REQD_SUBGROUP_SIZE)))
#endif
__kernel void kernel_nnedi_predictor_network(
    __global uchar *restrict pDst, const int dstPitch, const int dstOffset,
    const __global uchar *restrict pRef, const int refPitch, const int refOffset,
    const __global uchar *restrict candidateMask, const __global int *restrict numblocks,
    const __global float *restrict weights,
    const int width4, const int height, const int valMin, const int valMax
) {
    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int blockX = get_group_id(0);
    const int blockY = get_group_id(1);
    const int blocksX = get_num_groups(0);
    const int bid = blockX + blockY * blocksX;
    const int maskOffset = bid * NNEDI_TILE_MASK_COUNT;
    const int tid = ty * NNEDI_PRED_LOCAL_X + tx;
    const int xbase = blockX * NNEDI_TILE_PIXELS_X;
    const int ybase = blockY * NNEDI_TILE_ROWS;

// XMX用の重みは16ビットに圧縮されており、FP32用の要素数で読むと範囲を超える。
#define NNEDI_PRED_FAST8X4_SLM (!NNEDI_XMX && NNEDI_INTEL_SUBGROUP && NNEDI_PRED_SUBGROUP_SIZE == 16 && NNEDI_PRED_XDIA == 8 && NNEDI_PRED_YDIA == 4 && NNEDI_BIT_DEPTH <= 8 && NNEDI_PRED_BODY_FLOAT2_COUNT <= 2048)
// AMD GPU向け8x4・8bit高速経路: Wave32/Wave64共通で16レーン独立演算を行い、
// ループ内のwork-group barrierを全廃してSLM重みキャッシュ+4候補バッチで処理する。
// ds_bpermute非対応環境(HSAIL等)ではSLMスクラッチ+sub_group_barrierで同等の4候補バッチを実行する。
#define NNEDI_PRED_FAST8X4_AMD (!NNEDI_XMX && !NNEDI_WMMA && NNEDI_AMD && NNEDI_KHR_SUBGROUP \
    && NNEDI_PRED_XDIA == 8 && NNEDI_PRED_YDIA == 4 && NNEDI_BIT_DEPTH <= 8 && NNEDI_PRED_BODY_FLOAT2_COUNT <= 2048)

#if NNEDI_PRED_FAST8X4_SLM || NNEDI_PRED_FAST8X4_AMD
    __local float2 weightsCache[NNEDI_PRED_BODY_FLOAT2_COUNT];
#if NNEDI_PRED_FAST8X4_AMD && !__has_builtin(__builtin_amdgcn_ds_bpermute)
    __local float4 patchBcast0[NNEDI_PRED_LOCAL_Y][16];
    __local float4 patchBcast1[NNEDI_PRED_LOCAL_Y][16];
    __local float4 patchReduce[NNEDI_PRED_LOCAL_Y][8];
#endif
#else
    __local Type patchPixels[NNEDI_PRED_LOCAL_Y * NNEDI_PRED_K];
#endif
    __local ushort candidateQueue[NNEDI_TILE_MAX_CANDIDATES];
#if NNEDI_INTEL_SUBGROUP
    __local int candidatePrefix[NNEDI_TILE_MASK_COUNT / NNEDI_PRED_SUBGROUP_SIZE];
#elif NNEDI_KHR_SUBGROUP
    __local int candidatePrefix[64];
#else
    __local int candidatePrefix[NNEDI_TILE_MASK_COUNT];
#endif
#if !NNEDI_PRED_SUBGROUP_OPT && !NNEDI_PRED_FAST8X4_AMD
    __local int sumPart[NNEDI_PRED_LOCAL_Y * NNEDI_PRED_LOCAL_X];
#if NNEDI_BIT_DEPTH <= 8
    __local int sumsqPart[NNEDI_PRED_LOCAL_Y * NNEDI_PRED_LOCAL_X];
#else
    __local float varPart[NNEDI_PRED_LOCAL_Y * NNEDI_PRED_LOCAL_X];
#endif
    __local float avg[NNEDI_PRED_LOCAL_Y];
    __local float stddev[NNEDI_PRED_LOCAL_Y];
    __local float invvar[NNEDI_PRED_LOCAL_Y];
    __local float weightedElliottVoteParts[NNEDI_PRED_LOCAL_Y * NNEDI_PRED_LOCAL_X];
    __local float softmaxVoteWeightParts[NNEDI_PRED_LOCAL_Y * NNEDI_PRED_LOCAL_X];
#endif

    const int nb = numblocks[bid];
    if (nb <= 0) {
        return;
    }
    const __global float2 *weightsBody = (const __global float2 *)weights;
    const __global float2 *weightsBias = weightsBody + NNEDI_PRED_BODY_FLOAT2_COUNT;

#if NNEDI_PRED_FAST8X4_SLM || NNEDI_PRED_FAST8X4_AMD
    // 重みをworkgroup全体でSLMへ1度だけキャッシュする (後続のexpand_tile_masks末尾のbarrierで同期)。
    for (int i = tid; i < NNEDI_PRED_BODY_FLOAT2_COUNT; i += NNEDI_PRED_LOCAL_X * NNEDI_PRED_LOCAL_Y) {
        weightsCache[i] = weightsBody[i];
    }
#endif

    // OpenCL kernel uses tile-local candidate masks to avoid running the expensive
    // predictor on pixels rejected by prescreening. That keeps most lanes within
    // a subgroup on real network work instead of diverging on sparse per-pixel
    // branches after the inexpensive fallback pass.
    nnedi_predictor_expand_tile_masks(candidateQueue, candidatePrefix, candidateMask, maskOffset, tid);

#if NNEDI_XMX || NNEDI_WMMA
    // 16レーンごとに16ニューロンを担当し、各レーンは8行の結果を保持する。
    // 最後の端数は末尾の候補を複製し、行列演算とリダクションに全レーンを参加させる。
    const int lane = get_sub_group_local_id();
    const int columns = NNEDI_PRED_NNS * NNEDI_PRED_QUAL;
    const __global int8 *body = (const __global int8 *)weights;
    const __global float2 *bias = (const __global float2 *)(body + NNEDI_PRED_K / 16 * columns * 2);
    const __global float2 *weightSum = bias + columns;
    const int rowStep = NNEDI_PRED_SUBGROUP_SIZE / 16;
    const int batch = 8 * rowStep;
    for (int b = get_sub_group_id() * batch; b < nb; b += get_num_sub_groups() * batch) {
        float8 mean, sigma, corr;
#if NNEDI_WMMA
        // RDNA 4では同じ候補を担当する2レーンでK方向を8要素ずつ分担する。
#if NNEDI_WMMA_GFX12
        uchar8 pixels[NNEDI_PRED_K / 16];
        half8 a[NNEDI_PRED_K / 16];
#else
        uchar16 pixels[NNEDI_PRED_K / 16];
        half16 a[NNEDI_PRED_K / 16];
#endif
        int x, y;
        nnedi_unpack_tile_xy(candidateQueue[min(b + lane % 16, nb - 1)], &x, &y);
        const __global uchar *src = pRef + refOffset + (ybase + y) * refPitch + xbase + x;
        int sum = 0, sq = 0;
        #pragma unroll
        for (int t = 0; t < NNEDI_PRED_K / 16; t++) {
#if NNEDI_WMMA_GFX12
            const int k = t * 16 + (lane / 16) * 8;
            pixels[t] = vload8(0, src + (k / NNEDI_PRED_XDIA) * refPitch + k % NNEDI_PRED_XDIA);
#else
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                const int k = t * 16 + j;
                pixels[t][j] = src[(k / NNEDI_PRED_XDIA) * refPitch + k % NNEDI_PRED_XDIA];
            }
#endif
            #pragma unroll
            for (int j = 0; j < sizeof(pixels[t]); j++) {
                const int v = pixels[t][j];
                sum += v;
                sq += v * v;
            }
        }
#if NNEDI_WMMA_GFX12
        // ds_bpermuteのアドレスはバイト単位。正規化には両レーンの合計を使う。
        const int peer = (lane ^ 16) * 4;
        sum += __builtin_amdgcn_ds_bpermute(peer, sum);
        sq += __builtin_amdgcn_ds_bpermute(peer, sq);
#endif
        const float avg = sum * (1.0f / NNEDI_PRED_K);
        const float var = sq * (1.0f / NNEDI_PRED_K) - avg * avg;
        const float sd = var > RGY_FLT_EPS ? sqrt(var) : 0.0f;
        const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
        #pragma unroll
        for (int t = 0; t < NNEDI_PRED_K / 16; t++) {
#if NNEDI_WMMA_GFX12
            a[t] = convert_half8_rte((convert_float8(pixels[t]) - avg) * inv);
#else
            a[t] = convert_half16_rte((convert_float16(pixels[t]) - avg) * inv);
#endif
        }
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            mean[r] = nnedi_wmma_row(avg, r);
            sigma[r] = nnedi_wmma_row(sd, r);
            corr[r] = nnedi_wmma_row(avg * inv, r);
        }
#else
        short8 a[NNEDI_PRED_K / 16];
        // 小規模なネットワークでは後続の積和も全展開されるため、入力の展開を半分に制限する。
#if NNEDI_PRED_XDIA == 48 && NNEDI_PRED_NNS <= 32 && NNEDI_PRED_QUAL == 1
        #pragma unroll 4
#else
        #pragma unroll
#endif
        for (int r = 0; r < 8; r++) {
            int x, y;
            nnedi_unpack_tile_xy(candidateQueue[min(b + r, nb - 1)], &x, &y);
            const __global uchar *src = pRef + refOffset + (ybase + y) * refPitch + xbase + x;
            int sum = 0, sq = 0;
            uchar pixels[NNEDI_PRED_K / 16];
            #pragma unroll
            for (int t = 0; t < NNEDI_PRED_K / 16; t++) {
                // 幅8では16レーンが2行にまたがるため、パッチ内の通し番号から座標を求める。
                const int k = t * 16 + lane;
                const int v = src[(k / NNEDI_PRED_XDIA) * refPitch + k % NNEDI_PRED_XDIA];
                pixels[t] = v;
                sum += v;
                sq += v * v;
            }
            const float avg = sub_group_reduce_add(sum) * (1.0f / NNEDI_PRED_K);
            const float var = sub_group_reduce_add(sq) * (1.0f / NNEDI_PRED_K) - avg * avg;
            const float sd = var > RGY_FLT_EPS ? sqrt(var) : 0.0f;
            const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
            mean[r] = avg;
            sigma[r] = sd;
            corr[r] = avg * inv;
            #pragma unroll
            for (int t = 0; t < NNEDI_PRED_K / 16; t++) {
                a[t][r] = as_short(convert_half_rte((pixels[t] - avg) * inv));
            }
        }
#endif
        // 正規化済みの入力を共有し、各ネットワークで独立に加重平均を求める。
        // 予測値の合計は書き出し時に組数で割ってから丸める。
        float8 result = 0.0f;
        #pragma unroll 1
        for (int q = 0; q < NNEDI_PRED_QUAL; q++) {
            float8 votes = 0.0f, totals = 0.0f;
            // ニューロン数の増加に伴うコードサイズの膨張を抑える。
            #pragma unroll 2
            for (int g = 0; g < NNEDI_PRED_GROUPS; g++) {
                const int n = q * NNEDI_PRED_NNS + g * 16 + lane % 16;
                float8 logits = 0.0f, elliott = 0.0f;
                #pragma unroll
                for (int t = 0; t < NNEDI_PRED_K / 16; t++) {
                    const int idx = (t * columns + n) * 2;
#if NNEDI_WMMA_GFX12
                    // 各列はSoftmaxとElliottをhalf16ずつ格納し、それぞれの前半または後半を読む。
                    const __global half8 *w = (const __global half8 *)(body + idx) + lane / 16;
                    logits = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[t], w[0], logits);
                    elliott = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[t], w[2], elliott);
#elif NNEDI_WMMA
                    logits = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[t], as_half16(body[idx]), logits);
                    elliott = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[t], as_half16(body[idx + 1]), elliott);
#else
                    logits = intel_sub_group_f16_f16_matrix_mad_k16(a[t], body[idx], logits);
                    elliott = intel_sub_group_f16_f16_matrix_mad_k16(a[t], body[idx + 1], elliott);
#endif
                }
                // 中心化で除いた平均値の寄与を量子化前の重み和で補正する。
                const float2 s = weightSum[n], c = bias[n];
                logits += fma(corr, (float8)s.x, (float8)c.x);
                elliott += fma(corr, (float8)s.y, (float8)c.y);
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    const float w = nnedi_expf(logits[r]);
                    votes[r] += w * (elliott[r] / (1.0f + fabs(elliott[r])));
                    totals[r] += w;
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const float vote = nnedi_subgroup_reduce16_float(votes[r]);
                const float total = nnedi_subgroup_reduce16_float(totals[r]);
                result[r] = nnedi_predictor_merge_vote_sums(vote, total, mean[r], sigma[r], result[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; r++) {
#if NNEDI_WMMA
            const int row = b + nnedi_wmma_row_index(r, lane / 16);
#else
            const int row = b + r;
#endif
            if (lane % 16 == 0 && row < nb) {
                int x, y;
                nnedi_unpack_tile_xy(candidateQueue[row], &x, &y);
                nnedi_predictor_write_result(pDst, dstPitch, dstOffset, xbase + x, ybase + y, result[r], valMin, valMax);
            }
        }
    }
#else
#if NNEDI_PRED_FAST8X4_SLM
    // 8x4(32画素)・8bit・SIMD16専用高速経路:
    // byte-SLMとsub_group_barrierを廃止し、各レーンがパッチの2画素(row0/row1)をレジスタに保持。
    // 定数インデックスのsub_group_broadcastはXe ISAでmad命令のスカラブロードキャストオペランドに畳み込まれる。
    // 4候補をバッチ処理してSLMからの重みロード回数を1/4に削減しつつ、FMA加算順(k=0..31)を完全維持(ビット一致)。
    const int laneRow0 = tx >> 3;
    const int laneCol = tx & 7;
    const int laneRow1 = laneRow0 + 2;
    const int laneOff0 = laneRow0 * refPitch + laneCol;
    const int laneOff1 = laneRow1 * refPitch + laneCol;
    const __global uchar *refBase = pRef + refOffset;

#define NNEDI_LOAD_PATCH_STATS(CAND_IDX, OUT_X, OUT_Y, OUT_F0, OUT_F1, OUT_AVG, OUT_SD, OUT_INV) \
    do { \
        int _lx = 0, _ly = 0; \
        nnedi_unpack_tile_xy(candidateQueue[(CAND_IDX)], &_lx, &_ly); \
        (OUT_X) = xbase + _lx; \
        (OUT_Y) = ybase + _ly; \
        const int _baseOff = (OUT_Y) * refPitch + (OUT_X); \
        const int _v0 = (int)refBase[_baseOff + laneOff0]; \
        const int _v1 = (int)refBase[_baseOff + laneOff1]; \
        (OUT_F0) = (float)_v0; \
        (OUT_F1) = (float)_v1; \
        const int _sumAll = sub_group_reduce_add(_v0 + _v1); \
        const int _sumsqAll = sub_group_reduce_add(_v0 * _v0 + _v1 * _v1); \
        float _avg = 0.0f, _sd = 0.0f, _inv = 0.0f; \
        if (tx == 0) { \
            const float _scale = 1.0f / 32.0f; \
            _avg = (float)_sumAll * _scale; \
            _sd = (float)_sumsqAll * _scale - _avg * _avg; \
            if (_sd <= RGY_FLT_EPS) { \
                _sd = 0.0f; \
                _inv = 0.0f; \
            } else { \
                _sd = sqrt(_sd); \
                _inv = 1.0f / _sd; \
            } \
        } \
        (OUT_AVG) = sub_group_broadcast(_avg, 0u); \
        (OUT_SD) = sub_group_broadcast(_sd, 0u); \
        (OUT_INV) = sub_group_broadcast(_inv, 0u); \
    } while (0)

#define NNEDI_DOT4_STEP(WBASE, K_OFF, B_LANE, F0, F1, F2, F3, A0, A1, A2, A3) \
    do { \
        const float2 _w = (WBASE)[(K_OFF) * 16 + tx]; \
        (A0) = fma(sub_group_broadcast((F0), (B_LANE)), _w, (A0)); \
        (A1) = fma(sub_group_broadcast((F1), (B_LANE)), _w, (A1)); \
        (A2) = fma(sub_group_broadcast((F2), (B_LANE)), _w, (A2)); \
        (A3) = fma(sub_group_broadcast((F3), (B_LANE)), _w, (A3)); \
    } while (0)

#define NNEDI_DOT1_STEP(WBASE, K_OFF, B_LANE, F0, A0) \
    do { \
        const float2 _w = (WBASE)[(K_OFF) * 16 + tx]; \
        (A0) = fma(sub_group_broadcast((F0), (B_LANE)), _w, (A0)); \
    } while (0)

    int b = ty;
    for (; b + 3 * NNEDI_PRED_LOCAL_Y < nb; b += 4 * NNEDI_PRED_LOCAL_Y) {
        int x0, y0, x1, y1, x2, y2, x3, y3;
        float p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3;
        float avg0, sd0, inv0, avg1, sd1, inv1, avg2, sd2, inv2, avg3, sd3, inv3;
        NNEDI_LOAD_PATCH_STATS(b + 0 * NNEDI_PRED_LOCAL_Y, x0, y0, p0_0, p1_0, avg0, sd0, inv0);
        NNEDI_LOAD_PATCH_STATS(b + 1 * NNEDI_PRED_LOCAL_Y, x1, y1, p0_1, p1_1, avg1, sd1, inv1);
        NNEDI_LOAD_PATCH_STATS(b + 2 * NNEDI_PRED_LOCAL_Y, x2, y2, p0_2, p1_2, avg2, sd2, inv2);
        NNEDI_LOAD_PATCH_STATS(b + 3 * NNEDI_PRED_LOCAL_Y, x3, y3, p0_3, p1_3, avg3, sd3, inv3);

        float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
        for (int q = 0; q < NNEDI_PRED_QUAL; q++) {
            float we0 = 0.0f, sw0 = 0.0f;
            float we1 = 0.0f, sw1 = 0.0f;
            float we2 = 0.0f, sw2 = 0.0f;
            float we3 = 0.0f, sw3 = 0.0f;
            const __local float2 *wBase = weightsCache + q * NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT;
            const __global float2 *biasPtr = weightsBias + q * NNEDI_PRED_NNS + tx;
            for (int g = 0; g < NNEDI_PRED_GROUPS; g++) {
                float2 acc0 = (float2)(0.0f, 0.0f);
                float2 acc1 = (float2)(0.0f, 0.0f);
                float2 acc2 = (float2)(0.0f, 0.0f);
                float2 acc3 = (float2)(0.0f, 0.0f);
                NNEDI_DOT4_STEP(wBase,  0,  0u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  1,  1u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  2,  2u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  3,  3u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  4,  4u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  5,  5u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  6,  6u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  7,  7u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  8,  8u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase,  9,  9u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 10, 10u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 11, 11u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 12, 12u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 13, 13u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 14, 14u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 15, 15u, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 16,  0u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 17,  1u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 18,  2u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 19,  3u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 20,  4u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 21,  5u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 22,  6u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 23,  7u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 24,  8u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 25,  9u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 26, 10u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 27, 11u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 28, 12u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 29, 13u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 30, 14u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                NNEDI_DOT4_STEP(wBase, 31, 15u, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);

                const float2 nbBias = *biasPtr;
                {
                    const float sm = nnedi_expf(fma(acc0.x, inv0, nbBias.x));
                    const float el = fma(acc0.y, inv0, nbBias.y);
                    we0 += sm * (el / (1.0f + fabs(el)));
                    sw0 += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc1.x, inv1, nbBias.x));
                    const float el = fma(acc1.y, inv1, nbBias.y);
                    we1 += sm * (el / (1.0f + fabs(el)));
                    sw1 += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc2.x, inv2, nbBias.x));
                    const float el = fma(acc2.y, inv2, nbBias.y);
                    we2 += sm * (el / (1.0f + fabs(el)));
                    sw2 += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc3.x, inv3, nbBias.x));
                    const float el = fma(acc3.y, inv3, nbBias.y);
                    we3 += sm * (el / (1.0f + fabs(el)));
                    sw3 += sm;
                }
                wBase += NNEDI_PRED_BLOCK_FLOAT2_COUNT;
                biasPtr += NNEDI_PRED_LOCAL_X;
            }
            res0 = nnedi_predictor_merge_vote_sums(sub_group_reduce_add(we0), sub_group_reduce_add(sw0), avg0, sd0, res0);
            res1 = nnedi_predictor_merge_vote_sums(sub_group_reduce_add(we1), sub_group_reduce_add(sw1), avg1, sd1, res1);
            res2 = nnedi_predictor_merge_vote_sums(sub_group_reduce_add(we2), sub_group_reduce_add(sw2), avg2, sd2, res2);
            res3 = nnedi_predictor_merge_vote_sums(sub_group_reduce_add(we3), sub_group_reduce_add(sw3), avg3, sd3, res3);
        }
        if (tx == 0) {
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x0, y0, res0, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x1, y1, res1, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x2, y2, res2, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x3, y3, res3, valMin, valMax);
        }
    }
    for (; b < nb; b += NNEDI_PRED_LOCAL_Y) {
        int x0, y0;
        float p0_0, p1_0, avg0, sd0, inv0;
        NNEDI_LOAD_PATCH_STATS(b, x0, y0, p0_0, p1_0, avg0, sd0, inv0);
        float res0 = 0.0f;
        for (int q = 0; q < NNEDI_PRED_QUAL; q++) {
            float we0 = 0.0f, sw0 = 0.0f;
            const __local float2 *wBase = weightsCache + q * NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT;
            const __global float2 *biasPtr = weightsBias + q * NNEDI_PRED_NNS + tx;
            for (int g = 0; g < NNEDI_PRED_GROUPS; g++) {
                float2 acc0 = (float2)(0.0f, 0.0f);
                NNEDI_DOT1_STEP(wBase,  0,  0u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  1,  1u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  2,  2u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  3,  3u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  4,  4u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  5,  5u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  6,  6u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  7,  7u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  8,  8u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase,  9,  9u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase, 10, 10u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase, 11, 11u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase, 12, 12u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase, 13, 13u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase, 14, 14u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase, 15, 15u, p0_0, acc0);
                NNEDI_DOT1_STEP(wBase, 16,  0u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 17,  1u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 18,  2u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 19,  3u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 20,  4u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 21,  5u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 22,  6u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 23,  7u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 24,  8u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 25,  9u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 26, 10u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 27, 11u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 28, 12u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 29, 13u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 30, 14u, p1_0, acc0);
                NNEDI_DOT1_STEP(wBase, 31, 15u, p1_0, acc0);
                const float2 nbBias = *biasPtr;
                const float sm = nnedi_expf(fma(acc0.x, inv0, nbBias.x));
                const float el = fma(acc0.y, inv0, nbBias.y);
                we0 += sm * (el / (1.0f + fabs(el)));
                sw0 += sm;
                wBase += NNEDI_PRED_BLOCK_FLOAT2_COUNT;
                biasPtr += NNEDI_PRED_LOCAL_X;
            }
            res0 = nnedi_predictor_merge_vote_sums(sub_group_reduce_add(we0), sub_group_reduce_add(sw0), avg0, sd0, res0);
        }
        if (tx == 0) {
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x0, y0, res0, valMin, valMax);
        }
    }
#undef NNEDI_LOAD_PATCH_STATS
#undef NNEDI_DOT4_STEP
#undef NNEDI_DOT1_STEP
#elif NNEDI_PRED_FAST8X4_AMD
    // AMD Wave32/Wave64共通の8x4・8bit高速経路:
    // 16レーン(tx=0..15)は常に同一tyに属し、Wave内の16レーン区画に整列している。
    const int laneRow0 = tx >> 3;
    const int laneCol = tx & 7;
    const int laneRow1 = laneRow0 + 2;
    const int laneOff0 = laneRow0 * refPitch + laneCol;
    const int laneOff1 = laneRow1 * refPitch + laneCol;
    const __global uchar *refBase = pRef + refOffset;

#if __has_builtin(__builtin_amdgcn_ds_bpermute)
    const uint sgLane = get_sub_group_local_id();
    const uint halfBase = sgLane & ~15u;

#define NNEDI_AMD_BCAST16_F(VAL, BLANE) \
    as_float(__builtin_amdgcn_ds_bpermute((int)((halfBase + (uint)(BLANE)) << 2), as_int((float)(VAL))))

#define NNEDI_AMD_REDUCE16_I(VAL, OUT_SUM) \
    do { \
        int _r = (VAL); \
        _r += __builtin_amdgcn_ds_bpermute((int)((sgLane ^ 1u) << 2), _r); \
        _r += __builtin_amdgcn_ds_bpermute((int)((sgLane ^ 2u) << 2), _r); \
        _r += __builtin_amdgcn_ds_bpermute((int)((sgLane ^ 4u) << 2), _r); \
        _r += __builtin_amdgcn_ds_bpermute((int)((sgLane ^ 8u) << 2), _r); \
        (OUT_SUM) = _r; \
    } while (0)

#define NNEDI_AMD_REDUCE16_F(VAL, OUT_SUM) \
    do { \
        float _r = (VAL); \
        _r += as_float(__builtin_amdgcn_ds_bpermute((int)((sgLane ^ 1u) << 2), as_int(_r))); \
        _r += as_float(__builtin_amdgcn_ds_bpermute((int)((sgLane ^ 2u) << 2), as_int(_r))); \
        _r += as_float(__builtin_amdgcn_ds_bpermute((int)((sgLane ^ 4u) << 2), as_int(_r))); \
        _r += as_float(__builtin_amdgcn_ds_bpermute((int)((sgLane ^ 8u) << 2), as_int(_r))); \
        (OUT_SUM) = _r; \
    } while (0)

#define NNEDI_AMD_LOAD_PATCH(CAND_IDX, OUT_X, OUT_Y, OUT_F0, OUT_F1, OUT_AVG, OUT_SD, OUT_INV) \
    do { \
        int _lx = 0, _ly = 0; \
        nnedi_unpack_tile_xy(candidateQueue[(CAND_IDX)], &_lx, &_ly); \
        (OUT_X) = xbase + _lx; \
        (OUT_Y) = ybase + _ly; \
        const int _baseOff = (OUT_Y) * refPitch + (OUT_X); \
        const int _v0 = (int)refBase[_baseOff + laneOff0]; \
        const int _v1 = (int)refBase[_baseOff + laneOff1]; \
        (OUT_F0) = (float)_v0; \
        (OUT_F1) = (float)_v1; \
        int _sumAll = 0, _sumsqAll = 0; \
        NNEDI_AMD_REDUCE16_I(_v0 + _v1, _sumAll); \
        NNEDI_AMD_REDUCE16_I(_v0 * _v0 + _v1 * _v1, _sumsqAll); \
        const float _scale = 1.0f / 32.0f; \
        const float _avg = (float)_sumAll * _scale; \
        float _sd = (float)_sumsqAll * _scale - _avg * _avg; \
        float _inv = 0.0f; \
        if (_sd <= RGY_FLT_EPS) { \
            _sd = 0.0f; \
        } else { \
            _sd = sqrt(_sd); \
            _inv = 1.0f / _sd; \
        } \
        (OUT_AVG) = _avg; \
        (OUT_SD) = _sd; \
        (OUT_INV) = _inv; \
    } while (0)

#define NNEDI_AMD_DOT4_STEP(WBASE, K_OFF, B_LANE, F0, F1, F2, F3, A0, A1, A2, A3) \
    do { \
        const float2 _w = (WBASE)[(K_OFF) * 16 + tx]; \
        (A0) = fma(NNEDI_AMD_BCAST16_F((F0), (B_LANE)), _w, (A0)); \
        (A1) = fma(NNEDI_AMD_BCAST16_F((F1), (B_LANE)), _w, (A1)); \
        (A2) = fma(NNEDI_AMD_BCAST16_F((F2), (B_LANE)), _w, (A2)); \
        (A3) = fma(NNEDI_AMD_BCAST16_F((F3), (B_LANE)), _w, (A3)); \
    } while (0)

#define NNEDI_AMD_DOT1_STEP(WBASE, K_OFF, B_LANE, F0, A0) \
    do { \
        const float2 _w = (WBASE)[(K_OFF) * 16 + tx]; \
        (A0) = fma(NNEDI_AMD_BCAST16_F((F0), (B_LANE)), _w, (A0)); \
    } while (0)

    int b = ty;
    for (; b + 3 * NNEDI_PRED_LOCAL_Y < nb; b += 4 * NNEDI_PRED_LOCAL_Y) {
        int x0, y0, x1, y1, x2, y2, x3, y3;
        float p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3;
        float avg0, sd0, inv0, avg1, sd1, inv1, avg2, sd2, inv2, avg3, sd3, inv3;
        NNEDI_AMD_LOAD_PATCH(b + 0 * NNEDI_PRED_LOCAL_Y, x0, y0, p0_0, p1_0, avg0, sd0, inv0);
        NNEDI_AMD_LOAD_PATCH(b + 1 * NNEDI_PRED_LOCAL_Y, x1, y1, p0_1, p1_1, avg1, sd1, inv1);
        NNEDI_AMD_LOAD_PATCH(b + 2 * NNEDI_PRED_LOCAL_Y, x2, y2, p0_2, p1_2, avg2, sd2, inv2);
        NNEDI_AMD_LOAD_PATCH(b + 3 * NNEDI_PRED_LOCAL_Y, x3, y3, p0_3, p1_3, avg3, sd3, inv3);

        float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
        for (int q = 0; q < NNEDI_PRED_QUAL; q++) {
            float we0 = 0.0f, sw0 = 0.0f;
            float we1 = 0.0f, sw1 = 0.0f;
            float we2 = 0.0f, sw2 = 0.0f;
            float we3 = 0.0f, sw3 = 0.0f;
            const __local float2 *wBase = weightsCache + q * NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT;
            const __global float2 *biasPtr = weightsBias + q * NNEDI_PRED_NNS + tx;
            for (int g = 0; g < NNEDI_PRED_GROUPS; g++) {
                float2 acc0 = (float2)(0.0f, 0.0f);
                float2 acc1 = (float2)(0.0f, 0.0f);
                float2 acc2 = (float2)(0.0f, 0.0f);
                float2 acc3 = (float2)(0.0f, 0.0f);
                __attribute__((opencl_unroll_hint(1)))
                for (int k = 0; k < 16; k += 4) {
                    NNEDI_AMD_DOT4_STEP(wBase, k + 0, k + 0, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                    NNEDI_AMD_DOT4_STEP(wBase, k + 1, k + 1, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                    NNEDI_AMD_DOT4_STEP(wBase, k + 2, k + 2, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                    NNEDI_AMD_DOT4_STEP(wBase, k + 3, k + 3, p0_0, p0_1, p0_2, p0_3, acc0, acc1, acc2, acc3);
                }
                __attribute__((opencl_unroll_hint(1)))
                for (int k = 0; k < 16; k += 4) {
                    NNEDI_AMD_DOT4_STEP(wBase, 16 + k + 0, k + 0, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                    NNEDI_AMD_DOT4_STEP(wBase, 16 + k + 1, k + 1, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                    NNEDI_AMD_DOT4_STEP(wBase, 16 + k + 2, k + 2, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                    NNEDI_AMD_DOT4_STEP(wBase, 16 + k + 3, k + 3, p1_0, p1_1, p1_2, p1_3, acc0, acc1, acc2, acc3);
                }
                const float2 nbBias = *biasPtr;
                {
                    const float sm = nnedi_expf(fma(acc0.x, inv0, nbBias.x));
                    const float el = fma(acc0.y, inv0, nbBias.y);
                    we0 += sm * (el / (1.0f + fabs(el)));
                    sw0 += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc1.x, inv1, nbBias.x));
                    const float el = fma(acc1.y, inv1, nbBias.y);
                    we1 += sm * (el / (1.0f + fabs(el)));
                    sw1 += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc2.x, inv2, nbBias.x));
                    const float el = fma(acc2.y, inv2, nbBias.y);
                    we2 += sm * (el / (1.0f + fabs(el)));
                    sw2 += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc3.x, inv3, nbBias.x));
                    const float el = fma(acc3.y, inv3, nbBias.y);
                    we3 += sm * (el / (1.0f + fabs(el)));
                    sw3 += sm;
                }
                wBase += NNEDI_PRED_BLOCK_FLOAT2_COUNT;
                biasPtr += NNEDI_PRED_LOCAL_X;
            }
            float weSum, swSum;
            NNEDI_AMD_REDUCE16_F(we0, weSum); NNEDI_AMD_REDUCE16_F(sw0, swSum);
            res0 = (swSum > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res0 + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum) / swSum) * sd0 + avg0) : (res0 + avg0);
            NNEDI_AMD_REDUCE16_F(we1, weSum); NNEDI_AMD_REDUCE16_F(sw1, swSum);
            res1 = (swSum > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res1 + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum) / swSum) * sd1 + avg1) : (res1 + avg1);
            NNEDI_AMD_REDUCE16_F(we2, weSum); NNEDI_AMD_REDUCE16_F(sw2, swSum);
            res2 = (swSum > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res2 + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum) / swSum) * sd2 + avg2) : (res2 + avg2);
            NNEDI_AMD_REDUCE16_F(we3, weSum); NNEDI_AMD_REDUCE16_F(sw3, swSum);
            res3 = (swSum > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res3 + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum) / swSum) * sd3 + avg3) : (res3 + avg3);
        }
        if (tx == 0) {
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x0, y0, res0, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x1, y1, res1, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x2, y2, res2, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x3, y3, res3, valMin, valMax);
        }
    }
    for (; b < nb; b += NNEDI_PRED_LOCAL_Y) {
        int x0, y0;
        float p0_0, p1_0, avg0, sd0, inv0;
        NNEDI_AMD_LOAD_PATCH(b, x0, y0, p0_0, p1_0, avg0, sd0, inv0);
        float res0 = 0.0f;
        for (int q = 0; q < NNEDI_PRED_QUAL; q++) {
            float we0 = 0.0f, sw0 = 0.0f;
            const __local float2 *wBase = weightsCache + q * NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT;
            const __global float2 *biasPtr = weightsBias + q * NNEDI_PRED_NNS + tx;
            for (int g = 0; g < NNEDI_PRED_GROUPS; g++) {
                float2 acc0 = (float2)(0.0f, 0.0f);
                __attribute__((opencl_unroll_hint(1)))
                for (int k = 0; k < 16; k += 4) {
                    NNEDI_AMD_DOT1_STEP(wBase, k + 0, k + 0, p0_0, acc0);
                    NNEDI_AMD_DOT1_STEP(wBase, k + 1, k + 1, p0_0, acc0);
                    NNEDI_AMD_DOT1_STEP(wBase, k + 2, k + 2, p0_0, acc0);
                    NNEDI_AMD_DOT1_STEP(wBase, k + 3, k + 3, p0_0, acc0);
                }
                __attribute__((opencl_unroll_hint(1)))
                for (int k = 0; k < 16; k += 4) {
                    NNEDI_AMD_DOT1_STEP(wBase, 16 + k + 0, k + 0, p1_0, acc0);
                    NNEDI_AMD_DOT1_STEP(wBase, 16 + k + 1, k + 1, p1_0, acc0);
                    NNEDI_AMD_DOT1_STEP(wBase, 16 + k + 2, k + 2, p1_0, acc0);
                    NNEDI_AMD_DOT1_STEP(wBase, 16 + k + 3, k + 3, p1_0, acc0);
                }
                const float2 nbBias = *biasPtr;
                const float sm = nnedi_expf(fma(acc0.x, inv0, nbBias.x));
                const float el = fma(acc0.y, inv0, nbBias.y);
                we0 += sm * (el / (1.0f + fabs(el)));
                sw0 += sm;
                wBase += NNEDI_PRED_BLOCK_FLOAT2_COUNT;
                biasPtr += NNEDI_PRED_LOCAL_X;
            }
            float weSum, swSum;
            NNEDI_AMD_REDUCE16_F(we0, weSum); NNEDI_AMD_REDUCE16_F(sw0, swSum);
            res0 = (swSum > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res0 + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum) / swSum) * sd0 + avg0) : (res0 + avg0);
        }
        if (tx == 0) {
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x0, y0, res0, valMin, valMax);
        }
    }
#undef NNEDI_AMD_BCAST16_F
#undef NNEDI_AMD_REDUCE16_I
#undef NNEDI_AMD_REDUCE16_F
#undef NNEDI_AMD_LOAD_PATCH
#undef NNEDI_AMD_DOT4_STEP
#undef NNEDI_AMD_DOT1_STEP
#else
    // ds_bpermute非対応環境(HSAIL等)向けSLMブロードキャスト版:
    // Wave内の全レーンが同一回数ループを回るようbBase単位で反復し、sub_group_barrierのみで安全に同期する。
    int bBase = 0;
    for (; bBase + 4 * NNEDI_PRED_LOCAL_Y <= nb; bBase += 4 * NNEDI_PRED_LOCAL_Y) {
        int x0, y0, x1, y1, x2, y2, x3, y3;
        int lx, ly;
        nnedi_unpack_tile_xy(candidateQueue[bBase + ty + 0 * NNEDI_PRED_LOCAL_Y], &lx, &ly); x0 = xbase + lx; y0 = ybase + ly;
        nnedi_unpack_tile_xy(candidateQueue[bBase + ty + 1 * NNEDI_PRED_LOCAL_Y], &lx, &ly); x1 = xbase + lx; y1 = ybase + ly;
        nnedi_unpack_tile_xy(candidateQueue[bBase + ty + 2 * NNEDI_PRED_LOCAL_Y], &lx, &ly); x2 = xbase + lx; y2 = ybase + ly;
        nnedi_unpack_tile_xy(candidateQueue[bBase + ty + 3 * NNEDI_PRED_LOCAL_Y], &lx, &ly); x3 = xbase + lx; y3 = ybase + ly;

        const int off0 = y0 * refPitch + x0;
        const int off1 = y1 * refPitch + x1;
        const int off2 = y2 * refPitch + x2;
        const int off3 = y3 * refPitch + x3;
        const int v00 = (int)refBase[off0 + laneOff0], v10 = (int)refBase[off0 + laneOff1];
        const int v01 = (int)refBase[off1 + laneOff0], v11 = (int)refBase[off1 + laneOff1];
        const int v02 = (int)refBase[off2 + laneOff0], v12 = (int)refBase[off2 + laneOff1];
        const int v03 = (int)refBase[off3 + laneOff0], v13 = (int)refBase[off3 + laneOff1];

        // 4候補分のパッチ画素をSLMへ1度だけ展開し、内積ブロードキャストとsum/sumsq並列リダクションで共有する。
        patchBcast0[ty][tx] = (float4)((float)v00, (float)v01, (float)v02, (float)v03);
        patchBcast1[ty][tx] = (float4)((float)v10, (float)v11, (float)v12, (float)v13);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (tx < 4) {
            const int base = tx << 2;
            const float4 a0 = patchBcast0[ty][base + 0], b0 = patchBcast1[ty][base + 0];
            const float4 a1 = patchBcast0[ty][base + 1], b1 = patchBcast1[ty][base + 1];
            const float4 a2 = patchBcast0[ty][base + 2], b2 = patchBcast1[ty][base + 2];
            const float4 a3 = patchBcast0[ty][base + 3], b3 = patchBcast1[ty][base + 3];
            patchReduce[ty][tx]     = ((a0 + b0) + (a1 + b1)) + ((a2 + b2) + (a3 + b3));
            patchReduce[ty][tx + 4] = (fma(a0, a0, b0 * b0) + fma(a1, a1, b1 * b1))
                                    + (fma(a2, a2, b2 * b2) + fma(a3, a3, b3 * b3));
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        const float4 sum4   = (patchReduce[ty][0] + patchReduce[ty][1]) + (patchReduce[ty][2] + patchReduce[ty][3]);
        const float4 sumsq4 = (patchReduce[ty][4] + patchReduce[ty][5]) + (patchReduce[ty][6] + patchReduce[ty][7]);
        const float4 avg4 = sum4 * (1.0f / 32.0f);
        const float4 var4 = sumsq4 * (1.0f / 32.0f) - avg4 * avg4;
        const float4 sd4 = (float4)(
            var4.x > RGY_FLT_EPS ? sqrt(var4.x) : 0.0f,
            var4.y > RGY_FLT_EPS ? sqrt(var4.y) : 0.0f,
            var4.z > RGY_FLT_EPS ? sqrt(var4.z) : 0.0f,
            var4.w > RGY_FLT_EPS ? sqrt(var4.w) : 0.0f);
        const float4 inv4 = (float4)(
            sd4.x > 0.0f ? (1.0f / sd4.x) : 0.0f,
            sd4.y > 0.0f ? (1.0f / sd4.y) : 0.0f,
            sd4.z > 0.0f ? (1.0f / sd4.z) : 0.0f,
            sd4.w > 0.0f ? (1.0f / sd4.w) : 0.0f);

        float4 res4 = (float4)0.0f;
        for (int q = 0; q < NNEDI_PRED_QUAL; q++) {
            float4 we4 = (float4)0.0f;
            float4 sw4 = (float4)0.0f;
            const __local float2 *wBase = weightsCache + q * NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT;
            const __global float2 *biasPtr = weightsBias + q * NNEDI_PRED_NNS + tx;
            for (int g = 0; g < NNEDI_PRED_GROUPS; g++) {
                float2 acc0 = (float2)(0.0f, 0.0f);
                float2 acc1 = (float2)(0.0f, 0.0f);
                float2 acc2 = (float2)(0.0f, 0.0f);
                float2 acc3 = (float2)(0.0f, 0.0f);
                __attribute__((opencl_unroll_hint(1)))
                for (int k = 0; k < 16; k += 4) {
                    const float2 w0 = wBase[(k + 0) * 16 + tx];
                    const float2 w1 = wBase[(k + 1) * 16 + tx];
                    const float2 w2 = wBase[(k + 2) * 16 + tx];
                    const float2 w3 = wBase[(k + 3) * 16 + tx];
                    const float4 p0 = patchBcast0[ty][k + 0];
                    const float4 p1 = patchBcast0[ty][k + 1];
                    const float4 p2 = patchBcast0[ty][k + 2];
                    const float4 p3 = patchBcast0[ty][k + 3];
                    acc0 = fma(p0.x, w0, acc0); acc1 = fma(p0.y, w0, acc1); acc2 = fma(p0.z, w0, acc2); acc3 = fma(p0.w, w0, acc3);
                    acc0 = fma(p1.x, w1, acc0); acc1 = fma(p1.y, w1, acc1); acc2 = fma(p1.z, w1, acc2); acc3 = fma(p1.w, w1, acc3);
                    acc0 = fma(p2.x, w2, acc0); acc1 = fma(p2.y, w2, acc1); acc2 = fma(p2.z, w2, acc2); acc3 = fma(p2.w, w2, acc3);
                    acc0 = fma(p3.x, w3, acc0); acc1 = fma(p3.y, w3, acc1); acc2 = fma(p3.z, w3, acc2); acc3 = fma(p3.w, w3, acc3);
                }
                __attribute__((opencl_unroll_hint(1)))
                for (int k = 0; k < 16; k += 4) {
                    const float2 w0 = wBase[(16 + k + 0) * 16 + tx];
                    const float2 w1 = wBase[(16 + k + 1) * 16 + tx];
                    const float2 w2 = wBase[(16 + k + 2) * 16 + tx];
                    const float2 w3 = wBase[(16 + k + 3) * 16 + tx];
                    const float4 p0 = patchBcast1[ty][k + 0];
                    const float4 p1 = patchBcast1[ty][k + 1];
                    const float4 p2 = patchBcast1[ty][k + 2];
                    const float4 p3 = patchBcast1[ty][k + 3];
                    acc0 = fma(p0.x, w0, acc0); acc1 = fma(p0.y, w0, acc1); acc2 = fma(p0.z, w0, acc2); acc3 = fma(p0.w, w0, acc3);
                    acc0 = fma(p1.x, w1, acc0); acc1 = fma(p1.y, w1, acc1); acc2 = fma(p1.z, w1, acc2); acc3 = fma(p1.w, w1, acc3);
                    acc0 = fma(p2.x, w2, acc0); acc1 = fma(p2.y, w2, acc1); acc2 = fma(p2.z, w2, acc2); acc3 = fma(p2.w, w2, acc3);
                    acc0 = fma(p3.x, w3, acc0); acc1 = fma(p3.y, w3, acc1); acc2 = fma(p3.z, w3, acc2); acc3 = fma(p3.w, w3, acc3);
                }
                const float2 nbBias = *biasPtr;
                {
                    const float sm = nnedi_expf(fma(acc0.x, inv4.x, nbBias.x));
                    const float el = fma(acc0.y, inv4.x, nbBias.y);
                    we4.x += sm * (el / (1.0f + fabs(el)));
                    sw4.x += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc1.x, inv4.y, nbBias.x));
                    const float el = fma(acc1.y, inv4.y, nbBias.y);
                    we4.y += sm * (el / (1.0f + fabs(el)));
                    sw4.y += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc2.x, inv4.z, nbBias.x));
                    const float el = fma(acc2.y, inv4.z, nbBias.y);
                    we4.z += sm * (el / (1.0f + fabs(el)));
                    sw4.z += sm;
                }
                {
                    const float sm = nnedi_expf(fma(acc3.x, inv4.w, nbBias.x));
                    const float el = fma(acc3.y, inv4.w, nbBias.y);
                    we4.w += sm * (el / (1.0f + fabs(el)));
                    sw4.w += sm;
                }
                wBase += NNEDI_PRED_BLOCK_FLOAT2_COUNT;
                biasPtr += NNEDI_PRED_LOCAL_X;
            }
            // 2段階並列リダクション(4レーンx4要素 -> tx==0で4要素集計)で直列16反復を短縮する。
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            patchBcast0[ty][tx] = we4;
            patchBcast1[ty][tx] = sw4;
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            if (tx < 4) {
                const int base = tx << 2;
                patchReduce[ty][tx]     = (patchBcast0[ty][base + 0] + patchBcast0[ty][base + 1])
                                        + (patchBcast0[ty][base + 2] + patchBcast0[ty][base + 3]);
                patchReduce[ty][tx + 4] = (patchBcast1[ty][base + 0] + patchBcast1[ty][base + 1])
                                        + (patchBcast1[ty][base + 2] + patchBcast1[ty][base + 3]);
            }
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            if (tx == 0) {
                const float4 weSum = (patchReduce[ty][0] + patchReduce[ty][1]) + (patchReduce[ty][2] + patchReduce[ty][3]);
                const float4 swSum = (patchReduce[ty][4] + patchReduce[ty][5]) + (patchReduce[ty][6] + patchReduce[ty][7]);
                res4.x = (swSum.x > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res4.x + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum.x) / swSum.x) * sd4.x + avg4.x) : (res4.x + avg4.x);
                res4.y = (swSum.y > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res4.y + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum.y) / swSum.y) * sd4.y + avg4.y) : (res4.y + avg4.y);
                res4.z = (swSum.z > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res4.z + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum.z) / swSum.z) * sd4.z + avg4.z) : (res4.z + avg4.z);
                res4.w = (swSum.w > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res4.w + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum.w) / swSum.w) * sd4.w + avg4.w) : (res4.w + avg4.w);
            }
#if NNEDI_PRED_QUAL > 1
            if (q + 1 < NNEDI_PRED_QUAL) {
                patchBcast0[ty][tx] = (float4)((float)v00, (float)v01, (float)v02, (float)v03);
                patchBcast1[ty][tx] = (float4)((float)v10, (float)v11, (float)v12, (float)v13);
                sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            }
#endif
        }
        if (tx == 0) {
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x0, y0, res4.x, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x1, y1, res4.y, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x2, y2, res4.z, valMin, valMax);
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x3, y3, res4.w, valMin, valMax);
        }
    }
    for (; bBase < nb; bBase += NNEDI_PRED_LOCAL_Y) {
        const int idx = bBase + ty;
        const bool active = (idx < nb);
        int x0 = 0, y0 = 0;
        int v00 = 0, v10 = 0;
        if (active) {
            int lx, ly;
            nnedi_unpack_tile_xy(candidateQueue[idx], &lx, &ly);
            x0 = xbase + lx;
            y0 = ybase + ly;
            const int off0 = y0 * refPitch + x0;
            v00 = (int)refBase[off0 + laneOff0];
            v10 = (int)refBase[off0 + laneOff1];
        }
        patchBcast0[ty][tx] = (float4)((float)v00, (float)v10, (float)(v00 + v10), (float)(v00 * v00 + v10 * v10));
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        float sum = 0.0f, sumsq = 0.0f;
        for (int k = 0; k < 16; k++) {
            const float4 pv = patchBcast0[ty][k];
            sum += pv.z;
            sumsq += pv.w;
        }
        const float avg0 = sum * (1.0f / 32.0f);
        float sd0 = sumsq * (1.0f / 32.0f) - avg0 * avg0;
        float inv0 = 0.0f;
        if (sd0 <= RGY_FLT_EPS) {
            sd0 = 0.0f;
        } else {
            sd0 = sqrt(sd0);
            inv0 = 1.0f / sd0;
        }
        float res0 = 0.0f;
        for (int q = 0; q < NNEDI_PRED_QUAL; q++) {
            float we0 = 0.0f, sw0 = 0.0f;
            if (active) {
                const __local float2 *wBase = weightsCache + q * NNEDI_PRED_QUAL_BODY_FLOAT2_COUNT;
                const __global float2 *biasPtr = weightsBias + q * NNEDI_PRED_NNS + tx;
                for (int g = 0; g < NNEDI_PRED_GROUPS; g++) {
                    float2 acc0 = (float2)(0.0f, 0.0f);
                    __attribute__((opencl_unroll_hint(1)))
                    for (int k = 0; k < 16; k++) {
                        const float4 pv = patchBcast0[ty][k];
                        acc0 = fma(pv.x, wBase[k * 16 + tx], acc0);
                        acc0 = fma(pv.y, wBase[(16 + k) * 16 + tx], acc0);
                    }
                    const float2 nbBias = *biasPtr;
                    const float sm = nnedi_expf(fma(acc0.x, inv0, nbBias.x));
                    const float el = fma(acc0.y, inv0, nbBias.y);
                    we0 += sm * (el / (1.0f + fabs(el)));
                    sw0 += sm;
                    wBase += NNEDI_PRED_BLOCK_FLOAT2_COUNT;
                    biasPtr += NNEDI_PRED_LOCAL_X;
                }
            }
            patchBcast1[ty][tx] = (float4)(we0, sw0, 0.0f, 0.0f);
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            if (active && tx == 0) {
                float weSum = 0.0f, swSum = 0.0f;
                for (int k = 0; k < 16; k++) {
                    const float4 ws = patchBcast1[ty][k];
                    weSum += ws.x;
                    swSum += ws.y;
                }
                res0 = (swSum > NNEDI_PRED_SOFTMAX_DENOM_EPS) ? (res0 + ((NNEDI_PRED_ELLIOTT_OUTPUT_SCALE * weSum) / swSum) * sd0 + avg0) : (res0 + avg0);
            }
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (active && tx == 0) {
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x0, y0, res0, valMin, valMax);
        }
    }
#endif
#else
#if NNEDI_INTEL_SUBGROUP && NNEDI_PRED_SUBGROUP_SIZE == 16
    // 各subgroup(16 lane)は専有のpatch領域のみを扱うため、workgroup全体のbarrierは不要で、
    // 末尾バッチで候補がないsubgroupも即座にループを終了できる
    for (int b = 0; b + ty < nb; b += NNEDI_PRED_LOCAL_Y) {
        int localX = 0;
        int localY = 0;
        const bool active = true;
        nnedi_unpack_tile_xy(candidateQueue[b + ty], &localX, &localY);
        const int x = xbase + localX;
        const int y = ybase + localY;

        __local Type *patch = &patchPixels[NNEDI_PRED_PATCH_AT(ty, 0)];
        nnedi_load_patch_distributed(patch, pRef, refPitch, refOffset, x, y, active, tx);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#else
    for (int b = 0; b < nb; b += NNEDI_PRED_LOCAL_Y) {
        int localX = 0;
        int localY = 0;
        const bool active = (b + ty < nb);
        if (active) {
            nnedi_unpack_tile_xy(candidateQueue[b + ty], &localX, &localY);
        }
        const int x = xbase + localX;
        const int y = ybase + localY;

        __local Type *patch = &patchPixels[NNEDI_PRED_PATCH_AT(ty, 0)];
        nnedi_load_patch_distributed(patch, pRef, refPitch, refOffset, x, y, active, tx);
#if NNEDI_INTEL_SUBGROUP
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#else
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
#endif

        float avgValue = 0.0f;
        float stddevValue = 0.0f;
        float invvarValue = 0.0f;
#if NNEDI_BIT_DEPTH <= 8
#if NNEDI_PRED_SUBGROUP_OPT
        int sum = 0;
        int sumsq = 0;
        for (int k = tx; k < NNEDI_PRED_K; k += NNEDI_PRED_LOCAL_X) {
            const int v = (int)patch[k];
            sum += v;
            sumsq += v * v;
        }
        const int sumAll = nnedi_subgroup_reduce16_int(sum);
        const int sumsqAll = nnedi_subgroup_reduce16_int(sumsq);
        if (tx == 0) {
            const float scale = 1.0f / (float)NNEDI_PRED_K;
            avgValue = (float)sumAll * scale;
            stddevValue = (float)sumsqAll * scale - avgValue * avgValue;
            if (stddevValue <= RGY_FLT_EPS) {
                stddevValue = 0.0f;
                invvarValue = 0.0f;
            } else {
                stddevValue = sqrt(stddevValue);
                invvarValue = 1.0f / stddevValue;
            }
        }
        avgValue = nnedi_subgroup_broadcast16_float(avgValue);
        stddevValue = nnedi_subgroup_broadcast16_float(stddevValue);
        invvarValue = nnedi_subgroup_broadcast16_float(invvarValue);
#else
        nnedi_predictor_lane_patch_moments(patch, sumPart, sumsqPart, ty, tx);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (tx == 0) {
            nnedi_predictor_finalize_patch_stats(sumPart, sumsqPart, avg, stddev, invvar, ty);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        avgValue = avg[ty];
        stddevValue = stddev[ty];
        invvarValue = invvar[ty];
#endif
#else
#if NNEDI_PRED_SUBGROUP_OPT
        int sum = 0;
        for (int k = tx; k < NNEDI_PRED_K; k += NNEDI_PRED_LOCAL_X) {
            sum += (int)patch[k];
        }
        const int sumAll = nnedi_subgroup_reduce16_int(sum);
        if (tx == 0) {
            avgValue = (float)sumAll * (1.0f / (float)NNEDI_PRED_K);
        }
        avgValue = nnedi_subgroup_broadcast16_float(avgValue);

        float sumsq = 0.0f;
        for (int k = tx; k < NNEDI_PRED_K; k += NNEDI_PRED_LOCAL_X) {
            const float diff = (float)patch[k] - avgValue;
            sumsq = fma(diff, diff, sumsq);
        }
        const float varAll = nnedi_subgroup_reduce16_float(sumsq) * (1.0f / (float)NNEDI_PRED_K);
        if (tx == 0) {
            if (varAll <= RGY_FLT_EPS) {
                stddevValue = 0.0f;
                invvarValue = 0.0f;
            } else {
                stddevValue = sqrt(varAll);
                invvarValue = 1.0f / stddevValue;
            }
        }
        stddevValue = nnedi_subgroup_broadcast16_float(stddevValue);
        invvarValue = nnedi_subgroup_broadcast16_float(invvarValue);
#else
        nnedi_predictor_lane_patch_sum(patch, sumPart, ty, tx);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (tx == 0) {
            nnedi_predictor_finalize_patch_avg(sumPart, avg, ty);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        nnedi_predictor_lane_patch_variance(patch, varPart, ty, tx, avg[ty]);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (tx == 0) {
            nnedi_predictor_finalize_patch_stddev(varPart, stddev, invvar, ty);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        avgValue = avg[ty];
        stddevValue = stddev[ty];
        invvarValue = invvar[ty];
#endif
#endif

        float result = 0.0f;
#if !NNEDI_PRED_SUBGROUP_OPT
        const int partBase = ty * NNEDI_PRED_LOCAL_X;
#endif
        for (int q = 0; q < NNEDI_PRED_QUAL; q++) {
            const float2 vote = nnedi_predictor_lane_vote(
                patch, weightsBody, weightsBias,
                tx, q, invvarValue);
#if NNEDI_PRED_SUBGROUP_OPT
            const float weightedElliottVoteSum = nnedi_subgroup_reduce16_float(vote.x);
            const float softmaxVoteWeightSum = nnedi_subgroup_reduce16_float(vote.y);
            result = nnedi_predictor_merge_vote_sums(
                weightedElliottVoteSum, softmaxVoteWeightSum,
                avgValue, stddevValue, result);
#else
            weightedElliottVoteParts[partBase + tx] = vote.x;
            softmaxVoteWeightParts[partBase + tx] = vote.y;
            barrier(CLK_LOCAL_MEM_FENCE);

            if (tx == 0) {
                result = nnedi_predictor_merge_votes(
                    weightedElliottVoteParts, softmaxVoteWeightParts,
                    ty, avgValue, stddevValue, result);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
#endif
        }

        if (tx == 0 && active) {
            nnedi_predictor_write_result(pDst, dstPitch, dstOffset, x, y, result, valMin, valMax);
        }
#if NNEDI_INTEL_SUBGROUP
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#else
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
    }
#endif
#endif
}
