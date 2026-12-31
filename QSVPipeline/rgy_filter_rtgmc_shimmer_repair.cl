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

static inline int rtgmc_read_pix(
    const __global uchar *src, int x, int y,
    const int pitch, const int width, const int height
) {
    x = clamp(x, 0, width  - 1);
    y = clamp(y, 0, height - 1);
    return (int)(*(const __global Type *)(src + y * pitch + x * sizeof(Type)));
}

static inline void rtgmc_write_pix(
    __global uchar *dst, int x, int y, const int pitch, const int value
) {
    __global Type *dstPix = (__global Type *)(dst + y * pitch + x * sizeof(Type));
    dstPix[0] = (Type)clamp(value, 0, max_val);
}

static inline int rtgmc_signed_to_diff(const int signedValue) {
    return clamp(signedValue + range_half, 0, max_val);
}

static inline int rtgmc_repair_delta_centered(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    return clamp(
        rtgmc_read_pix(reference, x, y, referencePitch, width, height)
            - rtgmc_read_pix(input, x, y, inputPitch, width, height)
            + range_half,
        0,
        max_val);
}

static inline int rtgmc_repair_vertical_window(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height,
    const int useMax
) {
    int value = rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, x, y, width, height);
    for (int dy = -2; dy <= 2; dy++) {
        const int sample = rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, x, y + dy, width, height);
        value = useMax ? max(value, sample) : min(value, sample);
    }
    return value;
}

static inline int rtgmc_repair_pos_vertical_contract(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = rtgmc_repair_vertical_window(input, inputPitch, reference, referencePitch, x, y, width, height, 0);
    if (RTGMC_SHIMMER_REPAIR_THIN_LEVEL > 5) {
        for (int dy = -1; dy <= 1; dy++) {
            value = min(value, rtgmc_repair_vertical_window(input, inputPitch, reference, referencePitch, x, y + dy, width, height, 0));
        }
    }
    return value;
}

static inline int rtgmc_repair_neg_vertical_expand(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = rtgmc_repair_vertical_window(input, inputPitch, reference, referencePitch, x, y, width, height, 1);
    if (RTGMC_SHIMMER_REPAIR_THIN_LEVEL > 5) {
        for (int dy = -1; dy <= 1; dy++) {
            value = max(value, rtgmc_repair_vertical_window(input, inputPitch, reference, referencePitch, x, y + dy, width, height, 1));
        }
    }
    return value;
}

static inline int rtgmc_repair_pos_local_contract(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    const int center = rtgmc_repair_pos_vertical_contract(input, inputPitch, reference, referencePitch, x, y, width, height);
    if ((RTGMC_SHIMMER_REPAIR_THIN_LEVEL % 3) == 0) {
        return center;
    }
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmc_repair_pos_vertical_contract(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height);
        }
    }
    return min(center, (sum + 4) / 9);
}

static inline int rtgmc_repair_neg_local_expand(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    const int center = rtgmc_repair_neg_vertical_expand(input, inputPitch, reference, referencePitch, x, y, width, height);
    if ((RTGMC_SHIMMER_REPAIR_THIN_LEVEL % 3) == 0) {
        return center;
    }
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmc_repair_neg_vertical_expand(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height);
        }
    }
    return max(center, (sum + 4) / 9);
}

static inline void rtgmc_repair_sort2(__private int *a, __private int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = lo;
    *b = hi;
}

static inline void rtgmc_repair_sort2_desc(__private int *a, __private int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = hi;
    *b = lo;
}

static inline void rtgmc_repair_sort8(__private int *v) {
    rtgmc_repair_sort2     (&v[0], &v[1]); rtgmc_repair_sort2_desc(&v[2], &v[3]); rtgmc_repair_sort2     (&v[4], &v[5]); rtgmc_repair_sort2_desc(&v[6], &v[7]);
    rtgmc_repair_sort2     (&v[0], &v[2]); rtgmc_repair_sort2     (&v[1], &v[3]); rtgmc_repair_sort2_desc(&v[4], &v[6]); rtgmc_repair_sort2_desc(&v[5], &v[7]);
    rtgmc_repair_sort2     (&v[0], &v[1]); rtgmc_repair_sort2     (&v[2], &v[3]); rtgmc_repair_sort2_desc(&v[4], &v[5]); rtgmc_repair_sort2_desc(&v[6], &v[7]);
    rtgmc_repair_sort2     (&v[0], &v[4]); rtgmc_repair_sort2     (&v[1], &v[5]); rtgmc_repair_sort2     (&v[2], &v[6]); rtgmc_repair_sort2     (&v[3], &v[7]);
    rtgmc_repair_sort2     (&v[0], &v[2]); rtgmc_repair_sort2     (&v[1], &v[3]); rtgmc_repair_sort2     (&v[4], &v[6]); rtgmc_repair_sort2     (&v[5], &v[7]);
    rtgmc_repair_sort2     (&v[0], &v[1]); rtgmc_repair_sort2     (&v[2], &v[3]); rtgmc_repair_sort2     (&v[4], &v[5]); rtgmc_repair_sort2     (&v[6], &v[7]);
}

static inline int rtgmc_repair_pos_rank_limit(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    const int center = rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x, y, width, height);
#if RTGMC_SHIMMER_REPAIR_THIN_LEVEL != 2 && RTGMC_SHIMMER_REPAIR_THIN_LEVEL != 5
    return center;
#endif
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int v[8] = {
        rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x - 1, y - 1, width, height),
        rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x    , y - 1, width, height),
        rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x + 1, y - 1, width, height),
        rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x - 1, y    , width, height),
        rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x + 1, y    , width, height),
        rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x - 1, y + 1, width, height),
        rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x    , y + 1, width, height),
        rtgmc_repair_pos_local_contract(input, inputPitch, reference, referencePitch, x + 1, y + 1, width, height)
    };
    rtgmc_repair_sort8(v);
    return clamp(center, v[3], v[4]);
}

static inline int rtgmc_repair_neg_rank_limit(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    const int center = rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x, y, width, height);
#if RTGMC_SHIMMER_REPAIR_THIN_LEVEL != 2 && RTGMC_SHIMMER_REPAIR_THIN_LEVEL != 5
    return center;
#endif
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int v[8] = {
        rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x - 1, y - 1, width, height),
        rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x    , y - 1, width, height),
        rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x + 1, y - 1, width, height),
        rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x - 1, y    , width, height),
        rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x + 1, y    , width, height),
        rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x - 1, y + 1, width, height),
        rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x    , y + 1, width, height),
        rtgmc_repair_neg_local_expand(input, inputPitch, reference, referencePitch, x + 1, y + 1, width, height)
    };
    rtgmc_repair_sort8(v);
    return clamp(center, v[3], v[4]);
}

static inline int rtgmc_repair_pos_vertical_restore(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = 0;
    // 5段×3x3×5段の完全展開によるI-cache溢れ(10K命令超)を抑止しつつ、dy==0の二重計算も省く。
#if __OPENCL_C_VERSION__ >= 200
    __attribute__((opencl_unroll_hint(1)))
#endif
    for (int dy = -2; dy <= 2; dy++) {
        value = max(value, rtgmc_repair_pos_rank_limit(input, inputPitch, reference, referencePitch, x, y + dy, width, height));
    }
    return value;
}

static inline int rtgmc_repair_neg_vertical_restore(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = max_val;
#if __OPENCL_C_VERSION__ >= 200
    __attribute__((opencl_unroll_hint(1)))
#endif
    for (int dy = -2; dy <= 2; dy++) {
        value = min(value, rtgmc_repair_neg_rank_limit(input, inputPitch, reference, referencePitch, x, y + dy, width, height));
    }
    return value;
}

static inline int rtgmc_repair_pos_restore_wide(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = rtgmc_repair_pos_vertical_restore(input, inputPitch, reference, referencePitch, x, y, width, height);
    if (RTGMC_SHIMMER_REPAIR_THIN_LEVEL > 4) {
        for (int dy = -1; dy <= 1; dy++) {
            value = max(value, rtgmc_repair_pos_vertical_restore(input, inputPitch, reference, referencePitch, x, y + dy, width, height));
        }
    }
    return value;
}

static inline int rtgmc_repair_neg_restore_wide(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = rtgmc_repair_neg_vertical_restore(input, inputPitch, reference, referencePitch, x, y, width, height);
    if (RTGMC_SHIMMER_REPAIR_THIN_LEVEL > 4) {
        for (int dy = -1; dy <= 1; dy++) {
            value = min(value, rtgmc_repair_neg_vertical_restore(input, inputPitch, reference, referencePitch, x, y + dy, width, height));
        }
    }
    return value;
}

static inline int rtgmc_repair_pos_restore_soft_once(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    const int center = rtgmc_repair_pos_restore_wide(input, inputPitch, reference, referencePitch, x, y, width, height);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmc_repair_pos_restore_wide(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height);
        }
    }
    return max(center, (sum + 4) / 9);
}

static inline int rtgmc_repair_neg_restore_soft_once(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    const int center = rtgmc_repair_neg_restore_wide(input, inputPitch, reference, referencePitch, x, y, width, height);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmc_repair_neg_restore_wide(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height);
        }
    }
    return min(center, (sum + 4) / 9);
}

static inline int rtgmc_repair_pos_restore_soft_twice(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    const int center = rtgmc_repair_pos_restore_soft_once(input, inputPitch, reference, referencePitch, x, y, width, height);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmc_repair_pos_restore_soft_once(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height);
        }
    }
    return max(center, (sum + 4) / 9);
}

static inline int rtgmc_repair_neg_restore_soft_twice(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    const int center = rtgmc_repair_neg_restore_soft_once(input, inputPitch, reference, referencePitch, x, y, width, height);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return center;
    }
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            sum += rtgmc_repair_neg_restore_soft_once(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height);
        }
    }
    return min(center, (sum + 4) / 9);
}

static inline int rtgmc_repair_pos_restore_area(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = rtgmc_repair_pos_restore_wide(input, inputPitch, reference, referencePitch, x, y, width, height);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            value = max(value, rtgmc_repair_pos_restore_wide(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height));
        }
    }
    return value;
}

static inline int rtgmc_repair_neg_restore_area(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = rtgmc_repair_neg_restore_wide(input, inputPitch, reference, referencePitch, x, y, width, height);
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            value = min(value, rtgmc_repair_neg_restore_wide(input, inputPitch, reference, referencePitch, x + dx, y + dy, width, height));
        }
    }
    return value;
}

static inline int rtgmc_repair_pos_limit(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = rtgmc_repair_pos_restore_wide(input, inputPitch, reference, referencePitch, x, y, width, height);
#if RTGMC_SHIMMER_REPAIR_PAD_LEVEL == 1 || RTGMC_SHIMMER_REPAIR_PAD_LEVEL == 2
    value = (RTGMC_SHIMMER_REPAIR_PAD_LEVEL == 1)
        ? rtgmc_repair_pos_restore_soft_once(input, inputPitch, reference, referencePitch, x, y, width, height)
        : rtgmc_repair_pos_restore_soft_twice(input, inputPitch, reference, referencePitch, x, y, width, height);
#elif RTGMC_SHIMMER_REPAIR_PAD_LEVEL >= 3
    value = rtgmc_repair_pos_restore_area(input, inputPitch, reference, referencePitch, x, y, width, height);
#endif
    return value;
}

static inline int rtgmc_repair_neg_limit(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int value = rtgmc_repair_neg_restore_wide(input, inputPitch, reference, referencePitch, x, y, width, height);
#if RTGMC_SHIMMER_REPAIR_PAD_LEVEL == 1 || RTGMC_SHIMMER_REPAIR_PAD_LEVEL == 2
    value = (RTGMC_SHIMMER_REPAIR_PAD_LEVEL == 1)
        ? rtgmc_repair_neg_restore_soft_once(input, inputPitch, reference, referencePitch, x, y, width, height)
        : rtgmc_repair_neg_restore_soft_twice(input, inputPitch, reference, referencePitch, x, y, width, height);
#elif RTGMC_SHIMMER_REPAIR_PAD_LEVEL >= 3
    value = rtgmc_repair_neg_restore_area(input, inputPitch, reference, referencePitch, x, y, width, height);
#endif
    return value;
}

static inline int rtgmc_repair_limited_delta(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x, const int y,
    const int width, const int height
) {
    int diff = rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, x, y, width, height);
    if (diff >= range_half + 1) {
        const int upperEnvelope = rtgmc_repair_pos_limit(input, inputPitch, reference, referencePitch, x, y, width, height);
        diff = max(upperEnvelope, range_half);
    } else if (diff <= range_half - 1) {
        const int lowerEnvelope = rtgmc_repair_neg_limit(input, inputPitch, reference, referencePitch, x, y, width, height);
        diff = min(lowerEnvelope, range_half);
    }
    return clamp(diff, 0, max_val);
}

static inline int rtgmc_repair_stage_read(
    const __global Type *src,
    const int pitch,
    const int x,
    const int bufferY
) {
    return (int)(*(const __global Type *)((const __global uchar *)src + bufferY * pitch + x * sizeof(Type)));
}

static inline void rtgmc_repair_stage_write(
    __global Type *dst,
    const int pitch,
    const int x,
    const int bufferY,
    const int value
) {
    *(__global Type *)((__global uchar *)dst + bufferY * pitch + x * sizeof(Type)) = (Type)value;
}

__attribute__((reqd_work_group_size(rtgmc_shimmer_repair_block_x, rtgmc_shimmer_repair_block_y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_stage_vertical(
    __global Type *restrict pVerticalContractPositive,
    __global Type *restrict pVerticalExpandNegative,
    const int stagePitch,
    const __global Type *pInput, const int inputPitch,
    const __global Type *pReference, const int referencePitch,
    const int width,
    const int height,
    const int stageYOffset
) {
    const int ix = get_global_id(0);
    const int bufferY = get_global_id(1);
    const int stagedHeight = height + stageYOffset * 2;
    if (ix >= width || bufferY >= stagedHeight) return;

    const int logicalY = bufferY - stageYOffset;
    const __global uchar *input = (const __global uchar *)pInput;
    const __global uchar *reference = (const __global uchar *)pReference;
    int positive = max_val;
    int negative = 0;
    for (int dy = -2; dy <= 2; dy++) {
        const int sample = rtgmc_repair_delta_centered(
            input, inputPitch, reference, referencePitch, ix, logicalY + dy, width, height);
        positive = min(positive, sample);
        negative = max(negative, sample);
    }
    rtgmc_repair_stage_write(pVerticalContractPositive, stagePitch, ix, bufferY, positive);
    rtgmc_repair_stage_write(pVerticalExpandNegative, stagePitch, ix, bufferY, negative);
}

__attribute__((reqd_work_group_size(rtgmc_shimmer_repair_block_x, rtgmc_shimmer_repair_block_y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_stage_local(
    __global Type *restrict pLocalContractPositive,
    __global Type *restrict pLocalExpandNegative,
    const __global Type *pVerticalContractPositive,
    const __global Type *pVerticalExpandNegative,
    const int stagePitch,
    const int width,
    const int height,
    const int stageYOffset
) {
    const int ix = get_global_id(0);
    const int bufferY = get_global_id(1);
    const int stagedHeight = height + stageYOffset * 2;
    if (ix >= width || bufferY >= stagedHeight) return;

    const int logicalY = bufferY - stageYOffset;
    const int centerPositive = rtgmc_repair_stage_read(pVerticalContractPositive, stagePitch, ix, bufferY);
    const int centerNegative = rtgmc_repair_stage_read(pVerticalExpandNegative, stagePitch, ix, bufferY);
    int positive = centerPositive;
    int negative = centerNegative;
    if (ix > 0 && ix < width - 1 && logicalY > 0 && logicalY < height - 1) {
        int sumPositive = 0;
        int sumNegative = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                sumPositive += rtgmc_repair_stage_read(
                    pVerticalContractPositive, stagePitch, ix + dx, bufferY + dy);
                sumNegative += rtgmc_repair_stage_read(
                    pVerticalExpandNegative, stagePitch, ix + dx, bufferY + dy);
            }
        }
        positive = min(centerPositive, (sumPositive + 4) / 9);
        negative = max(centerNegative, (sumNegative + 4) / 9);
    }
    rtgmc_repair_stage_write(pLocalContractPositive, stagePitch, ix, bufferY, positive);
    rtgmc_repair_stage_write(pLocalExpandNegative, stagePitch, ix, bufferY, negative);
}

static inline int rtgmc_repair_staged_limited_delta(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const __global Type *localContractPositive,
    const __global Type *localExpandNegative,
    const int stagePitch,
    const int x,
    const int y,
    const int width,
    const int height,
    const int stageYOffset
) {
    int diff = rtgmc_repair_delta_centered(
        input, inputPitch, reference, referencePitch, x, y, width, height);
    if (diff >= range_half + 1) {
        int upperEnvelope = rtgmc_repair_stage_read(
            localContractPositive, stagePitch, x, y - 2 + stageYOffset);
        for (int dy = -1; dy <= 2; dy++) {
            upperEnvelope = max(upperEnvelope, rtgmc_repair_stage_read(
                localContractPositive, stagePitch, x, y + dy + stageYOffset));
        }
        diff = max(upperEnvelope, range_half);
    } else if (diff <= range_half - 1) {
        int lowerEnvelope = rtgmc_repair_stage_read(
            localExpandNegative, stagePitch, x, y - 2 + stageYOffset);
        for (int dy = -1; dy <= 2; dy++) {
            lowerEnvelope = min(lowerEnvelope, rtgmc_repair_stage_read(
                localExpandNegative, stagePitch, x, y + dy + stageYOffset));
        }
        diff = min(lowerEnvelope, range_half);
    }
    return clamp(diff, 0, max_val);
}

__attribute__((reqd_work_group_size(rtgmc_shimmer_repair_block_x, rtgmc_shimmer_repair_block_y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_apply_staged(
    __global Type *restrict pDst, const int dstPitch,
    const __global Type *pInput, const int inputPitch,
    const __global Type *pReference, const int referencePitch,
    const __global Type *pLocalContractPositive,
    const __global Type *pLocalExpandNegative,
    const int stagePitch,
    const int width,
    const int height,
    const int stageYOffset
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;

    const __global uchar *input = (const __global uchar *)pInput;
    const __global uchar *reference = (const __global uchar *)pReference;
    const int inputValue = rtgmc_read_pix(input, ix, iy, inputPitch, width, height);
    const int mergedDiff = rtgmc_repair_staged_limited_delta(
        input, inputPitch, reference, referencePitch,
        pLocalContractPositive, pLocalExpandNegative, stagePitch,
        ix, iy, width, height, stageYOffset);
    rtgmc_write_pix((__global uchar *)pDst, ix, iy, dstPitch,
        clamp(inputValue + mergedDiff - range_half, 0, max_val));
}

// -----------------------------------------------------------------------------------------
// staged経路 (thin 4 / pad 0) の3段 (stage_vertical -> stage_local -> apply_staged) を1カーネルで行う版。
// 3段版は段ごとに全画面の中間バッファ (正/負の2プレーン) をglobalへ書いては読み戻しており、
// 1画素1 work-itemで3x3平均も18回のglobal読み出しになっていた。
// 3x3平均は横3和を縦に3行足す分離形で、直前2行の横3和をレジスタに持ち回す。
// ここではwork-groupが出力タイル (RTGMC_SHIMMER_REPAIR_TILE_W x RTGMC_SHIMMER_REPAIR_TILE_H) を担当し、
// halo (縦5行、横1列) を含めてlocal memory上で delta -> 縦5tap min/max -> 3x3平均 -> 縦5tap envelope を計算する。
// すべて整数演算で、端の扱い (画素読み出しの座標clamp、3x3はlogical行1..h-2かつ列1..w-2のみ) も3段版と同じなので、出力は一致する。
// -----------------------------------------------------------------------------------------
#define RTGMC_SHIMMER_REPAIR_TILE_W 64
#define RTGMC_SHIMMER_REPAIR_TILE_H 16
// work-groupは64x4。x方向はタイル幅と同じにして、各段のループで除算・剰余を使わないようにする。
#define RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y 4
// local memoryの中間値はintで持つ。uchar/ushortのままだと隣接laneが同じ32bit語へ書き込んで衝突し、
// 3段版より遅くなった (A310で uchar 1.68ms → int 0.88ms/回)。
#define RTGMC_SHIMMER_REPAIR_TILE_STORE int
// delta: 出力行の上下5行 (envelope 2 + 3x3 1 + 縦window 2)、左右1列
#define RTGMC_SHIMMER_REPAIR_TILE_DELTA_H (RTGMC_SHIMMER_REPAIR_TILE_H + 10)
#define RTGMC_SHIMMER_REPAIR_TILE_DELTA_W (RTGMC_SHIMMER_REPAIR_TILE_W + 2)
// 縦5tap min/max: 出力行の上下3行、左右1列
#define RTGMC_SHIMMER_REPAIR_TILE_V_H (RTGMC_SHIMMER_REPAIR_TILE_H + 6)
// 3x3平均: 出力行の上下2行
#define RTGMC_SHIMMER_REPAIR_TILE_L_H (RTGMC_SHIMMER_REPAIR_TILE_H + 4)

__attribute__((reqd_work_group_size(RTGMC_SHIMMER_REPAIR_TILE_W, RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_staged_tile(
    __global Type *restrict pDst, const int dstPitch,
    const __global Type *pInput, const int inputPitch,
    const __global Type *pReference, const int referencePitch,
    const int width,
    const int height
) {
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int x0 = get_group_id(0) * RTGMC_SHIMMER_REPAIR_TILE_W;
    const int y0 = get_group_id(1) * RTGMC_SHIMMER_REPAIR_TILE_H;
    const __global uchar *input = (const __global uchar *)pInput;
    const __global uchar *reference = (const __global uchar *)pReference;

#if bit_depth <= 8
    // 8bit時はpositive/negativeを1つのuint ((neg<<16)|pos) にパックし、
    // さらにdeltaをSLMに置かず列方向5行スライディング窓で直接verticalPNを生成する。
    // 内側タイルではStage 1+2で読んだ(input, diff)を32bit uint SLM(origInDiff)に保持して
    // Stage 4のグローバル再読込を排除し、Stage 4も縦5tapスライディング窓でSLM読込を削減する。
    // 注意: Intel Arcでは__local ushort書込が32bit語衝突を起こすため必ず__local uintを使用する。
    __local uint verticalPN[RTGMC_SHIMMER_REPAIR_TILE_V_H][RTGMC_SHIMMER_REPAIR_TILE_DELTA_W];
    __local uint localPN[RTGMC_SHIMMER_REPAIR_TILE_L_H][RTGMC_SHIMMER_REPAIR_TILE_W];
    __local uint origInDiff[RTGMC_SHIMMER_REPAIR_TILE_H][RTGMC_SHIMMER_REPAIR_TILE_W];

    const int fastInterior = (x0 >= 1) && (x0 + RTGMC_SHIMMER_REPAIR_TILE_W < width)
        && (y0 >= 5) && (y0 + RTGMC_SHIMMER_REPAIR_TILE_H + 5 <= height);
    if (fastInterior) {
        const int vRowsPerItem = (RTGMC_SHIMMER_REPAIR_TILE_V_H + RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y - 1) / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
        const int vRowBegin = ly * vRowsPerItem;
        const int vRowEnd = min(vRowBegin + vRowsPerItem, RTGMC_SHIMMER_REPAIR_TILE_V_H);
        for (int ix = lx; ix < RTGMC_SHIMMER_REPAIR_TILE_DELTA_W; ix += RTGMC_SHIMMER_REPAIR_TILE_W) {
            const int px = x0 - 1 + ix;
            const __global uchar *inCol = input + px;
            const __global uchar *refCol = reference + px;
            const int baseY = y0 - 5 + vRowBegin;
            int d0 = clamp((int)refCol[(baseY + 0) * referencePitch] - (int)inCol[(baseY + 0) * inputPitch] + range_half, 0, max_val);
            int d1 = clamp((int)refCol[(baseY + 1) * referencePitch] - (int)inCol[(baseY + 1) * inputPitch] + range_half, 0, max_val);
            int d2 = clamp((int)refCol[(baseY + 2) * referencePitch] - (int)inCol[(baseY + 2) * inputPitch] + range_half, 0, max_val);
            int d3 = clamp((int)refCol[(baseY + 3) * referencePitch] - (int)inCol[(baseY + 3) * inputPitch] + range_half, 0, max_val);
            const int saveCol = (ix >= 1 && ix <= RTGMC_SHIMMER_REPAIR_TILE_W);
            for (int iy = vRowBegin; iy < vRowEnd; iy++) {
                const int curY = y0 - 1 + iy;
                const int inVal = (int)inCol[curY * inputPitch];
                const int refVal = (int)refCol[curY * referencePitch];
                const int d4 = clamp(refVal - inVal + range_half, 0, max_val);
                if (saveCol) {
                    const int oy = iy - 1;
                    if ((uint)oy < (uint)RTGMC_SHIMMER_REPAIR_TILE_H) {
                        origInDiff[oy][ix - 1] = ((uint)inVal << 8) | (uint)d4;
                    }
                }
                const int positive = min(min(min(d0, d1), min(d2, d3)), d4);
                const int negative = max(max(max(d0, d1), max(d2, d3)), d4);
                verticalPN[iy][ix] = ((uint)negative << 16) | (uint)positive;
                d0 = d1; d1 = d2; d2 = d3; d3 = d4;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int rowsPerItem = RTGMC_SHIMMER_REPAIR_TILE_L_H / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
        const int rowBegin = ly * rowsPerItem;
        const int rowEnd = rowBegin + rowsPerItem;
        uint hPN0 = verticalPN[rowBegin][lx] + verticalPN[rowBegin][lx + 1] + verticalPN[rowBegin][lx + 2];
        uint hPN1 = verticalPN[rowBegin + 1][lx] + verticalPN[rowBegin + 1][lx + 1] + verticalPN[rowBegin + 1][lx + 2];
        for (int iy = rowBegin; iy < rowEnd; iy++) {
            const uint hPN2 = verticalPN[iy + 2][lx] + verticalPN[iy + 2][lx + 1] + verticalPN[iy + 2][lx + 2];
            const uint centerPN = verticalPN[iy + 1][lx + 1];
            const uint sumPN = hPN0 + hPN1 + hPN2;
            const uint meanPos = (((sumPN & 0xFFFFu) + 4u) * 7282u) >> 16;
            const uint meanNeg = (((sumPN >> 16) + 4u) * 7282u) >> 16;
            const uint positive = min(centerPN & 0xFFFFu, meanPos);
            const uint negative = max(centerPN >> 16, meanNeg);
            localPN[iy][lx] = (negative << 16) | positive;
            hPN0 = hPN1;
            hPN1 = hPN2;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int x = x0 + lx;
        const int iyBase = ly * 4;
        uint w0 = localPN[iyBase + 0][lx];
        uint w1 = localPN[iyBase + 1][lx];
        uint w2 = localPN[iyBase + 2][lx];
        uint w3 = localPN[iyBase + 3][lx];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int iy = iyBase + k;
            const uint w4 = localPN[iy + 4][lx];
            const uint packed = origInDiff[iy][lx];
            const int inputValue = (int)(packed >> 8);
            int diff = (int)(packed & 0xFFu);
            if (diff >= range_half + 1) {
                const uint upper = max(max(w0 & 0xFFFFu, w1 & 0xFFFFu), max(max(w2 & 0xFFFFu, w3 & 0xFFFFu), w4 & 0xFFFFu));
                diff = max((int)upper, range_half);
            } else if (diff <= range_half - 1) {
                const uint lower = min(min(w0 >> 16, w1 >> 16), min(min(w2 >> 16, w3 >> 16), w4 >> 16));
                diff = min((int)lower, range_half);
            }
            diff = clamp(diff, 0, max_val);
            *((__global uchar *)pDst + (y0 + iy) * dstPitch + x) = (uchar)clamp(inputValue + diff - range_half, 0, max_val);
            w0 = w1; w1 = w2; w2 = w3; w3 = w4;
        }
        return;
    }

    // Stage 1+2: 縦5tap min/max (verticalPN): logical行 y0-3+iy、delta行 y0-5+iy..y0-1+iy
    {
        const int vRowsPerItem = (RTGMC_SHIMMER_REPAIR_TILE_V_H + RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y - 1) / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
        const int vRowBegin = ly * vRowsPerItem;
        const int vRowEnd = min(vRowBegin + vRowsPerItem, RTGMC_SHIMMER_REPAIR_TILE_V_H);
        if (vRowBegin < vRowEnd) {
            for (int ix = lx; ix < RTGMC_SHIMMER_REPAIR_TILE_DELTA_W; ix += RTGMC_SHIMMER_REPAIR_TILE_W) {
                const int px = clamp(x0 - 1 + ix, 0, width - 1);
                const int baseY = y0 - 5 + vRowBegin;
                int d0 = rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, px, baseY + 0, width, height);
                int d1 = rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, px, baseY + 1, width, height);
                int d2 = rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, px, baseY + 2, width, height);
                int d3 = rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, px, baseY + 3, width, height);
                for (int iy = vRowBegin; iy < vRowEnd; iy++) {
                    const int d4 = rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, px, y0 - 1 + iy, width, height);
                    const int positive = min(min(min(d0, d1), min(d2, d3)), d4);
                    const int negative = max(max(max(d0, d1), max(d2, d3)), d4);
                    verticalPN[iy][ix] = ((uint)negative << 16) | (uint)positive;
                    d0 = d1; d1 = d2; d2 = d3; d3 = d4;
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Stage 3: 3x3平均 (localPN): pos/negともに<=255なので9画素和(<=2295)は16bit内で桁上がりせず1つのuintで同時加算できる。
    {
        const int x = x0 + lx;
        const int rowsPerItem = (RTGMC_SHIMMER_REPAIR_TILE_L_H + RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y - 1) / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
        const int rowBegin = ly * rowsPerItem;
        const int rowEnd = min(rowBegin + rowsPerItem, RTGMC_SHIMMER_REPAIR_TILE_L_H);
        const int interiorX = x > 0 && x < width - 1;
        uint hPN0 = 0u, hPN1 = 0u;
        if (rowBegin < rowEnd) {
            hPN0 = verticalPN[rowBegin][lx] + verticalPN[rowBegin][lx + 1] + verticalPN[rowBegin][lx + 2];
            hPN1 = verticalPN[rowBegin + 1][lx] + verticalPN[rowBegin + 1][lx + 1] + verticalPN[rowBegin + 1][lx + 2];
        }
        for (int iy = rowBegin; iy < rowEnd; iy++) {
            const uint hPN2 = verticalPN[iy + 2][lx] + verticalPN[iy + 2][lx + 1] + verticalPN[iy + 2][lx + 2];
            const int logicalY = y0 - 2 + iy;
            const uint centerPN = verticalPN[iy + 1][lx + 1];
            uint positive = centerPN & 0xFFFFu;
            uint negative = centerPN >> 16;
            if (interiorX && logicalY > 0 && logicalY < height - 1) {
                const uint sumPN = hPN0 + hPN1 + hPN2;
                // 0 <= (sum + 4) <= 2299 の範囲で ((n * 7282) >> 16) == n / 9 と厳密一致。
                const uint meanPos = (((sumPN & 0xFFFFu) + 4u) * 7282u) >> 16;
                const uint meanNeg = (((sumPN >> 16) + 4u) * 7282u) >> 16;
                positive = min(positive, meanPos);
                negative = max(negative, meanNeg);
            }
            localPN[iy][lx] = (negative << 16) | positive;
            hPN0 = hPN1;
            hPN1 = hPN2;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Stage 4: 縦5tap envelopeで制限して適用
    const int x = x0 + lx;
    if (x >= width) {
        return;
    }
    for (int iy = ly; iy < RTGMC_SHIMMER_REPAIR_TILE_H; iy += RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y) {
        const int y = y0 + iy;
        if (y >= height) {
            break;
        }
        const int inputValue = (int)(*(const __global Type *)(input + y * inputPitch + x));
        const int refValue = (int)(*(const __global Type *)(reference + y * referencePitch + x));
        int diff = clamp(refValue - inputValue + range_half, 0, max_val);
        if (diff >= range_half + 1) {
            int upperEnvelope = (int)(localPN[iy][lx] & 0xFFFFu);
            #pragma unroll
            for (int dy = 1; dy < 5; dy++) {
                upperEnvelope = max(upperEnvelope, (int)(localPN[iy + dy][lx] & 0xFFFFu));
            }
            diff = max(upperEnvelope, range_half);
        } else if (diff <= range_half - 1) {
            int lowerEnvelope = (int)(localPN[iy][lx] >> 16);
            #pragma unroll
            for (int dy = 1; dy < 5; dy++) {
                lowerEnvelope = min(lowerEnvelope, (int)(localPN[iy + dy][lx] >> 16));
            }
            diff = min(lowerEnvelope, range_half);
        }
        diff = clamp(diff, 0, max_val);
        rtgmc_write_pix((__global uchar *)pDst, x, y, dstPitch, clamp(inputValue + diff - range_half, 0, max_val));
    }
#else
    __local RTGMC_SHIMMER_REPAIR_TILE_STORE delta[RTGMC_SHIMMER_REPAIR_TILE_DELTA_H][RTGMC_SHIMMER_REPAIR_TILE_DELTA_W];
    __local RTGMC_SHIMMER_REPAIR_TILE_STORE verticalPositive[RTGMC_SHIMMER_REPAIR_TILE_V_H][RTGMC_SHIMMER_REPAIR_TILE_DELTA_W];
    __local RTGMC_SHIMMER_REPAIR_TILE_STORE verticalNegative[RTGMC_SHIMMER_REPAIR_TILE_V_H][RTGMC_SHIMMER_REPAIR_TILE_DELTA_W];
    __local RTGMC_SHIMMER_REPAIR_TILE_STORE localPositive[RTGMC_SHIMMER_REPAIR_TILE_L_H][RTGMC_SHIMMER_REPAIR_TILE_W];
    __local RTGMC_SHIMMER_REPAIR_TILE_STORE localNegative[RTGMC_SHIMMER_REPAIR_TILE_L_H][RTGMC_SHIMMER_REPAIR_TILE_W];

    // delta: logical座標 (x0-1+ix, y0-5+iy)。座標のclampはrtgmc_read_pix内で行う (3段版と同じ)。
    for (int iy = ly; iy < RTGMC_SHIMMER_REPAIR_TILE_DELTA_H; iy += RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y) {
        for (int ix = lx; ix < RTGMC_SHIMMER_REPAIR_TILE_DELTA_W; ix += RTGMC_SHIMMER_REPAIR_TILE_W) {
            delta[iy][ix] = (RTGMC_SHIMMER_REPAIR_TILE_STORE)rtgmc_repair_delta_centered(input, inputPitch, reference, referencePitch, x0 - 1 + ix, y0 - 5 + iy, width, height);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 縦5tap min/max (stage_vertical): logical行 y0-3+iy、delta行 iy..iy+4
    for (int iy = ly; iy < RTGMC_SHIMMER_REPAIR_TILE_V_H; iy += RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y) {
        for (int ix = lx; ix < RTGMC_SHIMMER_REPAIR_TILE_DELTA_W; ix += RTGMC_SHIMMER_REPAIR_TILE_W) {
            int positive = max_val;
            int negative = 0;
            for (int dy = 0; dy < 5; dy++) {
                const int sample = delta[iy + dy][ix];
                positive = min(positive, sample);
                negative = max(negative, sample);
            }
            verticalPositive[iy][ix] = (RTGMC_SHIMMER_REPAIR_TILE_STORE)positive;
            verticalNegative[iy][ix] = (RTGMC_SHIMMER_REPAIR_TILE_STORE)negative;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3x3平均 (stage_local): logical (x0+lx, y0-2+iy)、vertical行 iy+1 / 列 lx+1 が中心。
    // 各work-itemは連続する行を担当し、横3和を直前2行ぶんレジスタに持ち回して縦に3行足す (整数和なので順序に依らず一致)。
    {
        const int x = x0 + lx;
        const int rowsPerItem = (RTGMC_SHIMMER_REPAIR_TILE_L_H + RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y - 1) / RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y;
        const int rowBegin = ly * rowsPerItem;
        const int rowEnd = min(rowBegin + rowsPerItem, RTGMC_SHIMMER_REPAIR_TILE_L_H);
        const int interiorX = x > 0 && x < width - 1;
        int hPositive0 = 0, hPositive1 = 0, hNegative0 = 0, hNegative1 = 0;
        if (rowBegin < rowEnd) {
            hPositive0 = verticalPositive[rowBegin][lx] + verticalPositive[rowBegin][lx + 1] + verticalPositive[rowBegin][lx + 2];
            hNegative0 = verticalNegative[rowBegin][lx] + verticalNegative[rowBegin][lx + 1] + verticalNegative[rowBegin][lx + 2];
            hPositive1 = verticalPositive[rowBegin + 1][lx] + verticalPositive[rowBegin + 1][lx + 1] + verticalPositive[rowBegin + 1][lx + 2];
            hNegative1 = verticalNegative[rowBegin + 1][lx] + verticalNegative[rowBegin + 1][lx + 1] + verticalNegative[rowBegin + 1][lx + 2];
        }
        for (int iy = rowBegin; iy < rowEnd; iy++) {
            const int hPositive2 = verticalPositive[iy + 2][lx] + verticalPositive[iy + 2][lx + 1] + verticalPositive[iy + 2][lx + 2];
            const int hNegative2 = verticalNegative[iy + 2][lx] + verticalNegative[iy + 2][lx + 1] + verticalNegative[iy + 2][lx + 2];
            const int logicalY = y0 - 2 + iy;
            const int centerPositive = verticalPositive[iy + 1][lx + 1];
            const int centerNegative = verticalNegative[iy + 1][lx + 1];
            int positive = centerPositive;
            int negative = centerNegative;
            if (interiorX && logicalY > 0 && logicalY < height - 1) {
                positive = min(centerPositive, (int)((uint)(hPositive0 + hPositive1 + hPositive2 + 4) / 9u)); // 和は非負なので符号無し除算でも同じ値
                negative = max(centerNegative, (int)((uint)(hNegative0 + hNegative1 + hNegative2 + 4) / 9u));
            }
            localPositive[iy][lx] = (RTGMC_SHIMMER_REPAIR_TILE_STORE)positive;
            localNegative[iy][lx] = (RTGMC_SHIMMER_REPAIR_TILE_STORE)negative;
            hPositive0 = hPositive1; hPositive1 = hPositive2;
            hNegative0 = hNegative1; hNegative1 = hNegative2;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 縦5tap envelopeで制限して適用 (apply_staged): logical (x0+lx, y0+iy)、local行 iy..iy+4
    const int x = x0 + lx;
    if (x >= width) {
        return;
    }
    for (int iy = ly; iy < RTGMC_SHIMMER_REPAIR_TILE_H; iy += RTGMC_SHIMMER_REPAIR_TILE_LOCAL_Y) {
        const int y = y0 + iy;
        if (y >= height) {
            break;
        }
        int diff = delta[iy + 5][lx + 1];
        if (diff >= range_half + 1) {
            int upperEnvelope = localPositive[iy][lx];
            for (int dy = 1; dy < 5; dy++) {
                upperEnvelope = max(upperEnvelope, (int)localPositive[iy + dy][lx]);
            }
            diff = max(upperEnvelope, range_half);
        } else if (diff <= range_half - 1) {
            int lowerEnvelope = localNegative[iy][lx];
            for (int dy = 1; dy < 5; dy++) {
                lowerEnvelope = min(lowerEnvelope, (int)localNegative[iy + dy][lx]);
            }
            diff = min(lowerEnvelope, range_half);
        }
        diff = clamp(diff, 0, max_val);
        const int inputValue = rtgmc_read_pix(input, x, y, inputPitch, width, height);
        rtgmc_write_pix((__global uchar *)pDst, x, y, dstPitch, clamp(inputValue + diff - range_half, 0, max_val));
    }
#endif
}

#if bit_depth <= 8
#define RTGMC_SHIMMER_REPAIR_TILE_U8X4_W 120
#define RTGMC_SHIMMER_REPAIR_TILE_U8X4_H 16
#define RTGMC_SHIMMER_REPAIR_TILE_U8X4_LOCAL_X 32
#define RTGMC_SHIMMER_REPAIR_TILE_U8X4_LOCAL_Y 4
#define RTGMC_SHIMMER_REPAIR_TILE_U8X4_V_H (RTGMC_SHIMMER_REPAIR_TILE_U8X4_H + 6)
#define RTGMC_SHIMMER_REPAIR_TILE_U8X4_L_H (RTGMC_SHIMMER_REPAIR_TILE_U8X4_H + 4)

static inline uchar4 rtgmc_repair_delta_u4(const uint refU, const uint inU) {
    const short4 d = clamp(
        convert_short4(as_uchar4(refU)) - convert_short4(as_uchar4(inU)) + (short4)128,
        (short4)0, (short4)255);
    return convert_uchar4(d);
}

static inline uchar4 rtgmc_repair_delta_clamped_u4(
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int xBase, const int y, const int width, const int height) {
    const int cy = clamp(y, 0, height - 1);
    const __global uchar *inRow = input + cy * inputPitch;
    const __global uchar *refRow = reference + cy * referencePitch;
    const int x0 = clamp(xBase + 0, 0, width - 1);
    const int x1 = clamp(xBase + 1, 0, width - 1);
    const int x2 = clamp(xBase + 2, 0, width - 1);
    const int x3 = clamp(xBase + 3, 0, width - 1);
    const uchar4 inV = (uchar4)(inRow[x0], inRow[x1], inRow[x2], inRow[x3]);
    const uchar4 refV = (uchar4)(refRow[x0], refRow[x1], refRow[x2], refRow[x3]);
    return rtgmc_repair_delta_u4(as_uint(refV), as_uint(inV));
}

static inline ushort4 rtgmc_repair_hsum3_u4(const uint prevU, const uint curU, const uint nextU) {
    const uchar4 prev = as_uchar4(prevU);
    const uchar4 cur  = as_uchar4(curU);
    const uchar4 next = as_uchar4(nextU);
    const uchar4 pL = (uchar4)(prev.w, cur.x, cur.y, cur.z);
    const uchar4 pR = (uchar4)(cur.y, cur.z, cur.w, next.x);
    return convert_ushort4(pL) + convert_ushort4(cur) + convert_ushort4(pR);
}

// 8bit向け4画素並列タイル版 (出力120x16, work-group 32x4 = 128スレッド):
// 32レーン x 4画素 = 128画素 (左halo4B + 出力120B + 右halo4B) を1パスで4B整列uintロードし、
// 従来64x4版の2周目遊休レーン(62/64アイドル)と1バイト細粒度メモリアクセスを解消する。
__attribute__((reqd_work_group_size(RTGMC_SHIMMER_REPAIR_TILE_U8X4_LOCAL_X, RTGMC_SHIMMER_REPAIR_TILE_U8X4_LOCAL_Y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_staged_tile_u8x4(
    __global uchar *restrict pDst, const int dstPitch,
    const __global uchar *pInput, const int inputPitch,
    const __global uchar *pReference, const int referencePitch,
    const int width,
    const int height
) {
    // SLM使用量を14,272B→5,632Bへ削減し、Gen9等でワークグループ同時実行数(Occupancy)を引き上げる。
    // verticalPos/NegとlocalPos/NegはStage 2で一時レジスタ配列経由のバリアを挟んで同一バッファを再利用し、
    // origIn/origDiffはL1キャッシュからの再ロードに切り替える。
    __local uint tilePos[RTGMC_SHIMMER_REPAIR_TILE_U8X4_V_H][RTGMC_SHIMMER_REPAIR_TILE_U8X4_LOCAL_X];
    __local uint tileNeg[RTGMC_SHIMMER_REPAIR_TILE_U8X4_V_H][RTGMC_SHIMMER_REPAIR_TILE_U8X4_LOCAL_X];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int x0 = (int)get_group_id(0) * RTGMC_SHIMMER_REPAIR_TILE_U8X4_W;
    const int y0 = (int)get_group_id(1) * RTGMC_SHIMMER_REPAIR_TILE_U8X4_H;

    const int fastInterior = (x0 >= 4) && (x0 + RTGMC_SHIMMER_REPAIR_TILE_U8X4_W + 4 <= width)
        && (y0 >= 5) && (y0 + RTGMC_SHIMMER_REPAIR_TILE_U8X4_H + 5 <= height)
        && (((inputPitch | referencePitch | dstPitch) & 3) == 0);

    if (fastInterior) {
        const int vRowsPerItem = 6;
        const int vRowBegin = ly * vRowsPerItem;
        const int vRowEnd = min(vRowBegin + vRowsPerItem, RTGMC_SHIMMER_REPAIR_TILE_U8X4_V_H);
        const int wx = (x0 >> 2) - 1 + lx;
        const int inPitch4 = inputPitch >> 2;
        const int refPitch4 = referencePitch >> 2;
        const __global uint *inCol = (const __global uint *)pInput + wx;
        const __global uint *refCol = (const __global uint *)pReference + wx;
        const int baseY = y0 - 5 + vRowBegin;
        uchar4 d0 = rtgmc_repair_delta_u4(refCol[(baseY + 0) * refPitch4], inCol[(baseY + 0) * inPitch4]);
        uchar4 d1 = rtgmc_repair_delta_u4(refCol[(baseY + 1) * refPitch4], inCol[(baseY + 1) * inPitch4]);
        uchar4 d2 = rtgmc_repair_delta_u4(refCol[(baseY + 2) * refPitch4], inCol[(baseY + 2) * inPitch4]);
        uchar4 d3 = rtgmc_repair_delta_u4(refCol[(baseY + 3) * refPitch4], inCol[(baseY + 3) * inPitch4]);
        for (int iy = vRowBegin; iy < vRowEnd; iy++) {
            const int curY = y0 - 1 + iy;
            const uint inU = inCol[curY * inPitch4];
            const uint refU = refCol[curY * refPitch4];
            const uchar4 d4 = rtgmc_repair_delta_u4(refU, inU);
            const uchar4 pos = min(min(min(d0, d1), min(d2, d3)), d4);
            const uchar4 neg = max(max(max(d0, d1), max(d2, d3)), d4);
            tilePos[iy][lx] = as_uint(pos);
            tileNeg[iy][lx] = as_uint(neg);
            d0 = d1; d1 = d2; d2 = d3; d3 = d4;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint outPosArr[5];
        uint outNegArr[5];
        const int rowBegin = ly * 5;
        if (lx < 30) {
            ushort4 hp0 = rtgmc_repair_hsum3_u4(tilePos[rowBegin + 0][lx], tilePos[rowBegin + 0][lx + 1], tilePos[rowBegin + 0][lx + 2]);
            ushort4 hp1 = rtgmc_repair_hsum3_u4(tilePos[rowBegin + 1][lx], tilePos[rowBegin + 1][lx + 1], tilePos[rowBegin + 1][lx + 2]);
            ushort4 hn0 = rtgmc_repair_hsum3_u4(tileNeg[rowBegin + 0][lx], tileNeg[rowBegin + 0][lx + 1], tileNeg[rowBegin + 0][lx + 2]);
            ushort4 hn1 = rtgmc_repair_hsum3_u4(tileNeg[rowBegin + 1][lx], tileNeg[rowBegin + 1][lx + 1], tileNeg[rowBegin + 1][lx + 2]);
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                const int iy = rowBegin + k;
                const ushort4 hp2 = rtgmc_repair_hsum3_u4(tilePos[iy + 2][lx], tilePos[iy + 2][lx + 1], tilePos[iy + 2][lx + 2]);
                const ushort4 hn2 = rtgmc_repair_hsum3_u4(tileNeg[iy + 2][lx], tileNeg[iy + 2][lx + 1], tileNeg[iy + 2][lx + 2]);
                const uchar4 cPos = as_uchar4(tilePos[iy + 1][lx + 1]);
                const uchar4 cNeg = as_uchar4(tileNeg[iy + 1][lx + 1]);
                const uint4 sumP = convert_uint4(hp0 + hp1 + hp2);
                const uint4 sumN = convert_uint4(hn0 + hn1 + hn2);
                const uchar4 meanPos = convert_uchar4(((sumP + 4u) * 7282u) >> 16u);
                const uchar4 meanNeg = convert_uchar4(((sumN + 4u) * 7282u) >> 16u);
                outPosArr[k] = as_uint(min(cPos, meanPos));
                outNegArr[k] = as_uint(max(cNeg, meanNeg));
                hp0 = hp1; hp1 = hp2;
                hn0 = hn1; hn1 = hn2;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lx < 30) {
            #pragma unroll
            for (int k = 0; k < 5; k++) {
                tilePos[rowBegin + k][lx] = outPosArr[k];
                tileNeg[rowBegin + k][lx] = outNegArr[k];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lx < 30) {
            const int dstPitch4 = dstPitch >> 2;
            const int outWx = (x0 >> 2) + lx;
            const __global uint *inOutCol = (const __global uint *)pInput + outWx;
            const __global uint *refOutCol = (const __global uint *)pReference + outWx;
            __global uint *dstCol = (__global uint *)pDst + outWx;
            const int iyBase = ly * 4;
            uchar4 p0 = as_uchar4(tilePos[iyBase + 0][lx]);
            uchar4 p1 = as_uchar4(tilePos[iyBase + 1][lx]);
            uchar4 p2 = as_uchar4(tilePos[iyBase + 2][lx]);
            uchar4 p3 = as_uchar4(tilePos[iyBase + 3][lx]);
            uchar4 n0 = as_uchar4(tileNeg[iyBase + 0][lx]);
            uchar4 n1 = as_uchar4(tileNeg[iyBase + 1][lx]);
            uchar4 n2 = as_uchar4(tileNeg[iyBase + 2][lx]);
            uchar4 n3 = as_uchar4(tileNeg[iyBase + 3][lx]);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int iy = iyBase + k;
                const int y = y0 + iy;
                const uchar4 p4 = as_uchar4(tilePos[iy + 4][lx]);
                const uchar4 n4 = as_uchar4(tileNeg[iy + 4][lx]);
                const uint inU = inOutCol[y * inPitch4];
                const uint refU = refOutCol[y * refPitch4];
                const uchar4 in4 = as_uchar4(inU);
                const uchar4 diff4 = rtgmc_repair_delta_u4(refU, inU);
                const uchar4 upper = max(max(p0, p1), max(max(p2, p3), p4));
                const uchar4 lower = min(min(n0, n1), min(min(n2, n3), n4));
                uchar4 limDiff = select(diff4, max(upper, (uchar4)128), convert_uchar4(diff4 >= (uchar4)129));
                limDiff = select(limDiff, min(lower, (uchar4)128), convert_uchar4(diff4 <= (uchar4)127));
                const short4 outS = clamp(convert_short4(in4) + convert_short4(limDiff) - (short4)128, (short4)0, (short4)255);
                dstCol[y * dstPitch4] = as_uint(convert_uchar4(outS));
                p0 = p1; p1 = p2; p2 = p3; p3 = p4;
                n0 = n1; n1 = n2; n2 = n3; n3 = n4;
            }
        }
        return;
    }

    // 端タイル用フォールバック (出力120x16, 境界clampと3x3除外条件を厳密一致させる)
    {
        const int vRowsPerItem = 6;
        const int vRowBegin = ly * vRowsPerItem;
        const int vRowEnd = min(vRowBegin + vRowsPerItem, RTGMC_SHIMMER_REPAIR_TILE_U8X4_V_H);
        const int xBase = x0 - 4 + lx * 4;
        const int baseY = y0 - 5 + vRowBegin;
        uchar4 d0 = rtgmc_repair_delta_clamped_u4(pInput, inputPitch, pReference, referencePitch, xBase, baseY + 0, width, height);
        uchar4 d1 = rtgmc_repair_delta_clamped_u4(pInput, inputPitch, pReference, referencePitch, xBase, baseY + 1, width, height);
        uchar4 d2 = rtgmc_repair_delta_clamped_u4(pInput, inputPitch, pReference, referencePitch, xBase, baseY + 2, width, height);
        uchar4 d3 = rtgmc_repair_delta_clamped_u4(pInput, inputPitch, pReference, referencePitch, xBase, baseY + 3, width, height);
        for (int iy = vRowBegin; iy < vRowEnd; iy++) {
            const uchar4 d4 = rtgmc_repair_delta_clamped_u4(pInput, inputPitch, pReference, referencePitch, xBase, y0 - 1 + iy, width, height);
            tilePos[iy][lx] = as_uint(min(min(min(d0, d1), min(d2, d3)), d4));
            tileNeg[iy][lx] = as_uint(max(max(max(d0, d1), max(d2, d3)), d4));
            d0 = d1; d1 = d2; d2 = d3; d3 = d4;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 動的添字によるprivateメモリスピルを避けるため5行分をスカラで保持する。
    uint ep0 = 0u, ep1 = 0u, ep2 = 0u, ep3 = 0u, ep4 = 0u;
    uint en0 = 0u, en1 = 0u, en2 = 0u, en3 = 0u, en4 = 0u;
    const int edgeRowBegin = ly * 5;
    if (lx < 30) {
        const int x = x0 + lx * 4;
        const uchar4 interiorX = (uchar4)(
            (uchar)((x + 0 > 0 && x + 0 < width - 1) ? 0xFF : 0),
            (uchar)((x + 1 > 0 && x + 1 < width - 1) ? 0xFF : 0),
            (uchar)((x + 2 > 0 && x + 2 < width - 1) ? 0xFF : 0),
            (uchar)((x + 3 > 0 && x + 3 < width - 1) ? 0xFF : 0));
        ushort4 hp0 = rtgmc_repair_hsum3_u4(tilePos[edgeRowBegin + 0][lx], tilePos[edgeRowBegin + 0][lx + 1], tilePos[edgeRowBegin + 0][lx + 2]);
        ushort4 hp1 = rtgmc_repair_hsum3_u4(tilePos[edgeRowBegin + 1][lx], tilePos[edgeRowBegin + 1][lx + 1], tilePos[edgeRowBegin + 1][lx + 2]);
        ushort4 hn0 = rtgmc_repair_hsum3_u4(tileNeg[edgeRowBegin + 0][lx], tileNeg[edgeRowBegin + 0][lx + 1], tileNeg[edgeRowBegin + 0][lx + 2]);
        ushort4 hn1 = rtgmc_repair_hsum3_u4(tileNeg[edgeRowBegin + 1][lx], tileNeg[edgeRowBegin + 1][lx + 1], tileNeg[edgeRowBegin + 1][lx + 2]);
        #pragma unroll
        for (int k = 0; k < 5; k++) {
            const int iy = edgeRowBegin + k;
            const ushort4 hp2 = rtgmc_repair_hsum3_u4(tilePos[iy + 2][lx], tilePos[iy + 2][lx + 1], tilePos[iy + 2][lx + 2]);
            const ushort4 hn2 = rtgmc_repair_hsum3_u4(tileNeg[iy + 2][lx], tileNeg[iy + 2][lx + 1], tileNeg[iy + 2][lx + 2]);
            const uchar4 cPos = as_uchar4(tilePos[iy + 1][lx + 1]);
            const uchar4 cNeg = as_uchar4(tileNeg[iy + 1][lx + 1]);
            const int logicalY = y0 - 2 + iy;
            uchar4 outPos = cPos;
            uchar4 outNeg = cNeg;
            if (logicalY > 0 && logicalY < height - 1) {
                const uint4 sumP = convert_uint4(hp0 + hp1 + hp2);
                const uint4 sumN = convert_uint4(hn0 + hn1 + hn2);
                const uchar4 meanPos = convert_uchar4(((sumP + 4u) * 7282u) >> 16u);
                const uchar4 meanNeg = convert_uchar4(((sumN + 4u) * 7282u) >> 16u);
                outPos = select(cPos, min(cPos, meanPos), interiorX);
                outNeg = select(cNeg, max(cNeg, meanNeg), interiorX);
            }
            const uint opU = as_uint(outPos);
            const uint onU = as_uint(outNeg);
            if (k == 0) { ep0 = opU; en0 = onU; }
            else if (k == 1) { ep1 = opU; en1 = onU; }
            else if (k == 2) { ep2 = opU; en2 = onU; }
            else if (k == 3) { ep3 = opU; en3 = onU; }
            else { ep4 = opU; en4 = onU; }
            hp0 = hp1; hp1 = hp2;
            hn0 = hn1; hn1 = hn2;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lx < 30) {
        tilePos[edgeRowBegin + 0][lx] = ep0; tileNeg[edgeRowBegin + 0][lx] = en0;
        tilePos[edgeRowBegin + 1][lx] = ep1; tileNeg[edgeRowBegin + 1][lx] = en1;
        tilePos[edgeRowBegin + 2][lx] = ep2; tileNeg[edgeRowBegin + 2][lx] = en2;
        tilePos[edgeRowBegin + 3][lx] = ep3; tileNeg[edgeRowBegin + 3][lx] = en3;
        tilePos[edgeRowBegin + 4][lx] = ep4; tileNeg[edgeRowBegin + 4][lx] = en4;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lx < 30) {
        const int x = x0 + lx * 4;
        if (x >= width) return;
        for (int iy = ly; iy < RTGMC_SHIMMER_REPAIR_TILE_U8X4_H; iy += RTGMC_SHIMMER_REPAIR_TILE_U8X4_LOCAL_Y) {
            const int y = y0 + iy;
            if (y >= height) break;
            uchar4 upper = as_uchar4(tilePos[iy][lx]);
            uchar4 lower = as_uchar4(tileNeg[iy][lx]);
            #pragma unroll
            for (int dy = 1; dy < 5; dy++) {
                upper = max(upper, as_uchar4(tilePos[iy + dy][lx]));
                lower = min(lower, as_uchar4(tileNeg[iy + dy][lx]));
            }
            if (x + 3 < width && (((inputPitch | referencePitch | dstPitch) & 3) == 0)) {
                const uint inU = ((const __global uint *)(pInput + y * inputPitch))[x >> 2];
                const uint refU = ((const __global uint *)(pReference + y * referencePitch))[x >> 2];
                const uchar4 diff4 = rtgmc_repair_delta_u4(refU, inU);
                uchar4 limDiff = select(diff4, max(upper, (uchar4)128), convert_uchar4(diff4 >= (uchar4)129));
                limDiff = select(limDiff, min(lower, (uchar4)128), convert_uchar4(diff4 <= (uchar4)127));
                const short4 outS = clamp(convert_short4(as_uchar4(inU)) + convert_short4(limDiff) - (short4)128, (short4)0, (short4)255);
                ((__global uint *)(pDst + y * dstPitch))[x >> 2] = as_uint(convert_uchar4(outS));
            } else {
                const uint upPacked = as_uint(upper);
                const uint loPacked = as_uint(lower);
                for (int c = 0; c < 4 && x + c < width; c++) {
                    const int inV = (int)pInput[y * inputPitch + x + c];
                    const int refV = (int)pReference[y * referencePitch + x + c];
                    int diff = clamp(refV - inV + 128, 0, 255);
                    if (diff >= 129) {
                        diff = max((int)((upPacked >> (c * 8)) & 0xFFu), 128);
                    } else if (diff <= 127) {
                        diff = min((int)((loPacked >> (c * 8)) & 0xFFu), 128);
                    }
                    pDst[y * dstPitch + x + c] = (uchar)clamp(inV + diff - 128, 0, 255);
                }
            }
        }
    }
}
#endif

__attribute__((reqd_work_group_size(rtgmc_shimmer_repair_block_x, rtgmc_shimmer_repair_block_y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_apply_fused_staged(
    __global Type *restrict pDst, const int dstPitch,
    __global Type *restrict pCorrectionDelta, const int correctionDeltaPitch,
    __global Type *restrict pPositiveCorrectionGate, const int positiveCorrectionGatePitch,
    __global Type *restrict pNegativeCorrectionGate, const int negativeCorrectionGatePitch,
    const __global Type *pInput, const int inputPitch,
    const __global Type *pReference, const int referencePitch,
    const __global Type *pLocalContractPositive,
    const __global Type *pLocalExpandNegative,
    const int stagePitch,
    const int width,
    const int height,
    const int stageYOffset
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;

    const __global uchar *input = (const __global uchar *)pInput;
    const __global uchar *reference = (const __global uchar *)pReference;
    const int inputValue = rtgmc_read_pix(input, ix, iy, inputPitch, width, height);
    const int referenceValue = rtgmc_read_pix(reference, ix, iy, referencePitch, width, height);
    const int signedDelta = referenceValue - inputValue;
    const int mergedDiff = rtgmc_repair_staged_limited_delta(
        input, inputPitch, reference, referencePitch,
        pLocalContractPositive, pLocalExpandNegative, stagePitch,
        ix, iy, width, height, stageYOffset);
    const int selectedSigned = mergedDiff - range_half;
    const int positiveGateSigned = (signedDelta > 0 && selectedSigned > 0) ? selectedSigned : 0;
    const int negativeGateSigned = (signedDelta < 0 && selectedSigned < 0) ? selectedSigned : 0;

    rtgmc_write_pix((__global uchar *)pCorrectionDelta, ix, iy, correctionDeltaPitch, rtgmc_signed_to_diff(signedDelta));
    rtgmc_write_pix((__global uchar *)pPositiveCorrectionGate, ix, iy, positiveCorrectionGatePitch, rtgmc_signed_to_diff(positiveGateSigned));
    rtgmc_write_pix((__global uchar *)pNegativeCorrectionGate, ix, iy, negativeCorrectionGatePitch, rtgmc_signed_to_diff(negativeGateSigned));
    rtgmc_write_pix((__global uchar *)pDst, ix, iy, dstPitch,
        clamp(inputValue + selectedSigned, 0, max_val));
}

__attribute__((reqd_work_group_size(rtgmc_shimmer_repair_block_x, rtgmc_shimmer_repair_block_y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_copy(
    __global Type *restrict pDst, const int dstPitch,
    const __global Type *restrict pSrc, const int srcPitch,
    const int width,
    const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int value = rtgmc_read_pix((const __global uchar *)pSrc, ix, iy, srcPitch, width, height);
    rtgmc_write_pix((__global uchar *)pDst, ix, iy, dstPitch, value);
}

__attribute__((reqd_work_group_size(rtgmc_shimmer_repair_block_x, rtgmc_shimmer_repair_block_y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_apply(
    __global Type *restrict pDst, const int dstPitch,
    const __global Type *pInput, const int inputPitch,
    const __global Type *pReference, const int referencePitch,
    const int width,
    const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;

    const __global uchar *input = (const __global uchar *)pInput;
    const __global uchar *reference = (const __global uchar *)pReference;
    const int inputValue = rtgmc_read_pix(input, ix, iy, inputPitch, width, height);
    const int mergedDiff = rtgmc_repair_limited_delta(input, inputPitch, reference, referencePitch, ix, iy, width, height);

    rtgmc_write_pix((__global uchar *)pDst, ix, iy, dstPitch,
        clamp(inputValue + mergedDiff - range_half, 0, max_val));
}

#if bit_depth <= 8
// 実行時ポインタ選択によるstateless(a64)化とSIMD8落ちを防ぐため、U/V各プレーンを静的ポインタで直接アクセスするヘルパ。
static inline void rtgmc_shimmer_repair_apply_plane_u8x4(
    __global uchar *restrict dst, const int dstPitch,
    const __global uchar *input, const int inputPitch,
    const __global uchar *reference, const int referencePitch,
    const int x0, const int iy,
    const int width, const int height
) {
    if (x0 + 3 < width) {
        const uint in4 = *(const __global uint *)(input + iy * inputPitch + x0);
        const uint ref4 = *(const __global uint *)(reference + iy * referencePitch + x0);
        if (in4 == ref4) {
            *(__global uint *)(dst + iy * dstPitch + x0) = in4;
            return;
        }
        uint out4 = in4;
#if __OPENCL_C_VERSION__ >= 200
        __attribute__((opencl_unroll_hint(1)))
#endif
        for (int i = 0; i < 4; i++) {
            const int inVal = (int)((in4 >> (i * 8)) & 0xffu);
            const int refVal = (int)((ref4 >> (i * 8)) & 0xffu);
            if (inVal != refVal) {
                const int mergedDiff = rtgmc_repair_limited_delta(input, inputPitch, reference, referencePitch, x0 + i, iy, width, height);
                const uint res = (uint)clamp(inVal + mergedDiff - range_half, 0, max_val);
                out4 = (out4 & ~(0xffu << (i * 8))) | (res << (i * 8));
            }
        }
        *(__global uint *)(dst + iy * dstPitch + x0) = out4;
    } else {
        for (int ix = x0; ix < width; ix++) {
            const int inVal = (int)input[iy * inputPitch + ix];
            const int refVal = (int)reference[iy * referencePitch + ix];
            if (inVal == refVal) {
                dst[iy * dstPitch + ix] = (uchar)inVal;
            } else {
                const int mergedDiff = rtgmc_repair_limited_delta(input, inputPitch, reference, referencePitch, ix, iy, width, height);
                dst[iy * dstPitch + ix] = (uchar)clamp(inVal + mergedDiff - range_half, 0, max_val);
            }
        }
    }
}

// 8bit色差プレーン(U/V)向け4画素並列・2プレーン融合版。
// 色差は入力と参照が一致する画素が多いため、4バイト単位の比較で早期スキップし、
// 起動回数とメモリ帯域を同時に削減する。
__attribute__((reqd_work_group_size(rtgmc_shimmer_repair_block_x, rtgmc_shimmer_repair_block_y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_apply_uv_u8x4(
    __global uchar *restrict pDstU, const int dstPitchU,
    __global uchar *restrict pDstV, const int dstPitchV,
    const __global uchar *pInputU, const int inputPitchU,
    const __global uchar *pInputV, const int inputPitchV,
    const __global uchar *pRefU, const int refPitchU,
    const __global uchar *pRefV, const int refPitchV,
    const int width,
    const int height
) {
    const int gx = get_global_id(0);
    const int gy = get_global_id(1);
    const int x0 = gx * 4;
    if (x0 >= width || gy >= height * 2) return;

    const bool isV = (gy >= height);
    const int iy = isV ? (gy - height) : gy;
    if (!isV) {
        rtgmc_shimmer_repair_apply_plane_u8x4(pDstU, dstPitchU, pInputU, inputPitchU, pRefU, refPitchU, x0, iy, width, height);
    } else {
        rtgmc_shimmer_repair_apply_plane_u8x4(pDstV, dstPitchV, pInputV, inputPitchV, pRefV, refPitchV, x0, iy, width, height);
    }
}
#endif

__attribute__((reqd_work_group_size(rtgmc_shimmer_repair_block_x, rtgmc_shimmer_repair_block_y, 1)))
__kernel void kernel_rtgmc_shimmer_repair_apply_fused(
    __global Type *restrict pDst, const int dstPitch,
    __global Type *restrict pCorrectionDelta, const int correctionDeltaPitch,
    __global Type *restrict pPositiveCorrectionGate, const int positiveCorrectionGatePitch,
    __global Type *restrict pNegativeCorrectionGate, const int negativeCorrectionGatePitch,
    const __global Type *pInput, const int inputPitch,
    const __global Type *pReference, const int referencePitch,
    const int width,
    const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;

    const __global uchar *input = (const __global uchar *)pInput;
    const __global uchar *reference = (const __global uchar *)pReference;
    const int inputValue = rtgmc_read_pix(input, ix, iy, inputPitch, width, height);
    const int referenceValue = rtgmc_read_pix(reference, ix, iy, referencePitch, width, height);
    const int signedDelta = referenceValue - inputValue;
    const int mergedDiff = rtgmc_repair_limited_delta(input, inputPitch, reference, referencePitch, ix, iy, width, height);
    const int selectedSigned = mergedDiff - range_half;
    const int positiveGateSigned = (signedDelta > 0 && selectedSigned > 0) ? selectedSigned : 0;
    const int negativeGateSigned = (signedDelta < 0 && selectedSigned < 0) ? selectedSigned : 0;

    rtgmc_write_pix((__global uchar *)pCorrectionDelta, ix, iy, correctionDeltaPitch, rtgmc_signed_to_diff(signedDelta));
    rtgmc_write_pix((__global uchar *)pPositiveCorrectionGate, ix, iy, positiveCorrectionGatePitch, rtgmc_signed_to_diff(positiveGateSigned));
    rtgmc_write_pix((__global uchar *)pNegativeCorrectionGate, ix, iy, negativeCorrectionGatePitch, rtgmc_signed_to_diff(negativeGateSigned));
    rtgmc_write_pix((__global uchar *)pDst, ix, iy, dstPitch,
        clamp(inputValue + selectedSigned, 0, max_val));
}
