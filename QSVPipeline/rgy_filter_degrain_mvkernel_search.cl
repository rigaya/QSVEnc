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

#ifndef RGY_FILTER_DEGRAIN_MOTION_SEARCH_SEARCH_CL
#define RGY_FILTER_DEGRAIN_MOTION_SEARCH_SEARCH_CL

#define DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES 3
#define DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS 8
#define DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE (DEGRAIN_BLK_SIZE * 8)
#define DEGRAIN_MOTION_SEARCH_LARGE_COST 0xffffffffu

#ifndef DEGRAIN_MOTION_SEARCH_SUBGROUP
#define DEGRAIN_MOTION_SEARCH_SUBGROUP 0
#endif

#ifndef DEGRAIN_MOTION_SEARCH_SUBGROUP_SIZE
#define DEGRAIN_MOTION_SEARCH_SUBGROUP_SIZE 0
#endif

#ifndef DEGRAIN_MOTION_SEARCH_SUBGROUP_DIRECT_REDUCE
#define DEGRAIN_MOTION_SEARCH_SUBGROUP_DIRECT_REDUCE 1
#endif

#ifndef DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE
#define DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE 1
#endif

#ifndef DEGRAIN_MOTION_SEARCH_LAZY_REF_WINDOW
#define DEGRAIN_MOTION_SEARCH_LAZY_REF_WINDOW 1
#endif

#ifndef DEGRAIN_MOTION_SEARCH_SPATIAL_REUSE_PREVIOUS_SAD
#define DEGRAIN_MOTION_SEARCH_SPATIAL_REUSE_PREVIOUS_SAD 1
#endif

#ifndef DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD
#define DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD -1
#endif

#ifndef DEGRAIN_MOTION_SPATIAL_EARLY_SAD_THRESHOLD
#define DEGRAIN_MOTION_SPATIAL_EARLY_SAD_THRESHOLD -1
#endif

#ifndef DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
#define DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG 0
#endif

// spatial refineへ平坦判定を渡す間だけscore_primaryの上位bitを使用する。
// export_sadが最終SADでscore_primaryを正規化するため外部表現には残らない。
#define DEGRAIN_MOTION_SEARCH_FLAT_FLAG 0x80000000u
// 2分割探索(init_hex6 -> refine8)で後段のsquare8を省略すべきブロックを示す一時フラグ。
#define DEGRAIN_MOTION_SEARCH_DONE_FLAG 0x40000000u

#ifndef DEGRAIN_PIXEL_BYTES
#define DEGRAIN_PIXEL_BYTES 1
#endif

#ifndef DEGRAIN_PAD
#define DEGRAIN_PAD 0
#endif

#ifndef DEGRAIN_MOTION_COST_SCALE
#define DEGRAIN_MOTION_COST_SCALE 0
#endif

#ifndef DEGRAIN_LOW_SAD_WEIGHT_SCALE
#define DEGRAIN_LOW_SAD_WEIGHT_SCALE 0
#endif

#ifndef DEGRAIN_ZERO_CANDIDATE_COST_SCALE
#define DEGRAIN_ZERO_CANDIDATE_COST_SCALE 0
#endif

#ifndef DEGRAIN_FRAME_AVERAGE_CANDIDATE_COST_SCALE
#define DEGRAIN_FRAME_AVERAGE_CANDIDATE_COST_SCALE 0
#endif

#ifndef DEGRAIN_NEW_CANDIDATE_COST_SCALE
#define DEGRAIN_NEW_CANDIDATE_COST_SCALE 0
#endif

#ifndef DEGRAIN_LEVEL
#define DEGRAIN_LEVEL 0
#endif

static inline int degrain_motion_search_const_width(const int width) {
#if defined(DEGRAIN_WIDTH)
    return DEGRAIN_WIDTH;
#else
    return width;
#endif
}

static inline int degrain_motion_search_const_height(const int height) {
#if defined(DEGRAIN_HEIGHT)
    return DEGRAIN_HEIGHT;
#else
    return height;
#endif
}

static inline int degrain_motion_search_const_blocks_x(const int blocksX) {
#if defined(DEGRAIN_BLOCKS_X)
    return DEGRAIN_BLOCKS_X;
#else
    return blocksX;
#endif
}

static inline int degrain_motion_search_const_blocks_y(const int blocksY) {
#if defined(DEGRAIN_BLOCKS_Y)
    return DEGRAIN_BLOCKS_Y;
#else
    return blocksY;
#endif
}

static inline int degrain_motion_search_const_step(const int step) {
#if defined(DEGRAIN_STEP)
    return DEGRAIN_STEP;
#else
    return step;
#endif
}

#define DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_RADIUS 3
#define DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE (DEGRAIN_BLK_SIZE + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_RADIUS * 2)

#if DEGRAIN_MOTION_SEARCH_SUBGROUP
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

typedef struct {
    uint score_primary;
    uint sad_metric;
    short pos_x;
    short pos_y;
} degrain_motion_search_candidate_cost_t;

static inline degrain_motion_search_saved_vector_t degrain_motion_search_candidate_cost_to_saved_vector(
    const degrain_motion_search_candidate_cost_t candidateCosts) {
    return degrain_motion_search_make_vector(candidateCosts.pos_x, candidateCosts.pos_y, candidateCosts.sad_metric, candidateCosts.score_primary);
}

static inline degrain_motion_search_candidate_cost_t degrain_motion_search_make_candidate_cost(
    const int posX,
    const int posY,
    const uint sadMetric,
    const uint scorePrimary) {
    degrain_motion_search_candidate_cost_t candidateCosts;
    candidateCosts.score_primary = scorePrimary;
    candidateCosts.sad_metric = sadMetric;
    candidateCosts.pos_x = (short)posX;
    candidateCosts.pos_y = (short)posY;
    return candidateCosts;
}

static inline degrain_motion_search_candidate_t degrain_motion_search_saved_vector_to_spatial_candidate(
    degrain_motion_search_saved_vector_t vec) {
    vec.score_primary &= ~DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
    return degrain_motion_search_saved_vector_to_candidate(vec);
}

typedef struct {
    int minX;
    int minY;
    int maxX;
    int maxY;
    int motionCostWeight;
} degrain_motion_search_search_context_t;

typedef enum {
    DEGRAIN_MOTION_SEARCH_CANDIDATE_ZERO = 0,
    DEGRAIN_MOTION_SEARCH_CANDIDATE_FRAME_AVERAGE = 1,
    DEGRAIN_MOTION_SEARCH_CANDIDATE_SEED = 2
} degrain_motion_search_candidate_kind_t;

static inline int degrain_motion_search_squared_distance(
    const int ax,
    const int ay,
    const int bx,
    const int by) {
    const int motionOffsetX = ax - bx;
    const int motionOffsetY = ay - by;
    return motionOffsetX * motionOffsetX + motionOffsetY * motionOffsetY;
}

static inline int degrain_motion_search_median_of_three(
    const int a,
    const int b,
    const int c) {
    const int lo = min(a, b);
    const int hi = max(a, b);
    return max(lo, min(hi, c));
}

static inline degrain_motion_search_candidate_t degrain_motion_search_constrain_candidate(
    degrain_motion_search_candidate_t candidate,
    __local const degrain_motion_search_search_context_t *context) {
    const int maxX = context->maxX;
    const int maxY = context->maxY;
    const int minX = context->minX;
    const int minY = context->minY;
    if (maxX > minX && maxY > minY) {
        candidate.pos_x = (short)clamp((int)candidate.pos_x, minX, maxX - 1);
        candidate.pos_y = (short)clamp((int)candidate.pos_y, minY, maxY - 1);
    }
    return candidate;
}

static inline int degrain_motion_search_motion_inside_search_window(
    const int motionOffsetX,
    const int motionOffsetY,
    __local const degrain_motion_search_search_context_t *context) {
    const int maxX = context->maxX;
    const int maxY = context->maxY;
    const int minX = context->minX;
    const int minY = context->minY;
    return maxX > minX && maxY > minY
        && motionOffsetX >= minX && motionOffsetX < maxX
        && motionOffsetY >= minY && motionOffsetY < maxY;
}

#define DEGRAIN_MOTION_SEARCH_COST_SHIFT 10
#define DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE (1 << (DEGRAIN_MOTION_SEARCH_COST_SHIFT - 8))
#define DEGRAIN_MOTION_SEARCH_COST_ROUND ((ulong)1 << (DEGRAIN_MOTION_SEARCH_COST_SHIFT - 1))

static inline uint degrain_motion_search_calc_motion_cost(
    const degrain_motion_search_candidate_t candidate,
    const int seedDx,
    const int seedDy,
    __local const degrain_motion_search_search_context_t *context) {
    const ulong accum = (ulong)max(context->motionCostWeight, 0) * (ulong)degrain_motion_search_squared_distance(
        (int)candidate.pos_x,
        (int)candidate.pos_y,
        seedDx,
        seedDy);
    return (uint)((accum + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);
}

static inline uint degrain_motion_search_scaled_sad_penalty(
    const uint sad,
    const int penalty) {
    const ulong accum = (ulong)sad * (ulong)max(penalty, 0);
    return (uint)((accum + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);
}

#if DEGRAIN_LEVEL == 0
#define DEGRAIN_MOTION_SEARCH_ZERO_CANDIDATE_COST_SCALE_VALUE 0
#else
#define DEGRAIN_MOTION_SEARCH_ZERO_CANDIDATE_COST_SCALE_VALUE (DEGRAIN_ZERO_CANDIDATE_COST_SCALE * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE)
#endif

#define degrain_motion_search_initial_cost_scale(candidateGroupIndex) ( \
    ((candidateGroupIndex) == DEGRAIN_MOTION_SEARCH_CANDIDATE_ZERO)   ? DEGRAIN_MOTION_SEARCH_ZERO_CANDIDATE_COST_SCALE_VALUE : \
    ((candidateGroupIndex) == DEGRAIN_MOTION_SEARCH_CANDIDATE_FRAME_AVERAGE) ? (DEGRAIN_FRAME_AVERAGE_CANDIDATE_COST_SCALE * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE) : \
    ((candidateGroupIndex) == DEGRAIN_MOTION_SEARCH_CANDIDATE_SEED)   ? 0 : \
                                                              (DEGRAIN_NEW_CANDIDATE_COST_SCALE * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE))

static inline degrain_motion_search_search_context_t degrain_motion_search_make_search_context(
    const degrain_mv_internal_t seed,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step) {
    const int sourceBaseX = blockGridX * step;
    const int sourceBaseY = blockGridY * step;
    degrain_motion_search_search_context_t context;
    context.maxX = DEGRAIN_PEL * (width + DEGRAIN_PAD - sourceBaseX - DEGRAIN_BLK_SIZE);
    context.maxY = DEGRAIN_PEL * (height + DEGRAIN_PAD - sourceBaseY - DEGRAIN_BLK_SIZE);
    context.minX = -DEGRAIN_PEL * (sourceBaseX + DEGRAIN_PAD);
    context.minY = -DEGRAIN_PEL * (sourceBaseY + DEGRAIN_PAD);
    const int sadHalf = (int)(seed.sad_metric >> 1);
    context.motionCostWeight = 0;
    if (blockGridY > 0 && DEGRAIN_LOW_SAD_WEIGHT_SCALE > 0) {
        const long denomLL = (long)DEGRAIN_LOW_SAD_WEIGHT_SCALE + (long)sadHalf;
        const long denom2 = denomLL * denomLL;
        const int motionCostWeight = (denom2 > 0)
            ? (int)(((long)DEGRAIN_MOTION_COST_SCALE * (long)DEGRAIN_LOW_SAD_WEIGHT_SCALE * (long)DEGRAIN_LOW_SAD_WEIGHT_SCALE) / denom2)
            : DEGRAIN_MOTION_COST_SCALE;
        context.motionCostWeight = motionCostWeight * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE;
    }
    return context;
}

static inline uint degrain_motion_search_accumulate_luma_sad_lane(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    const int refPitch,
    const int width,
    const int height,
    const int blockX,
    const int blockY,
    const int step,
    const int motionOffsetX,
    const int motionOffsetY,
    const int sadLane) {
    const int referenceX = degrain_motion_search_ref_x(blockX, step, motionOffsetX);
    const int referenceY = degrain_motion_search_ref_y(blockY, step, motionOffsetY);
    // 4 pixel lanes map directly to vload4 and keep the minimum supported block/chroma
    // widths practical without extra tail handling.
    const int lanesPerRow = DEGRAIN_BLK_SIZE / 4;
    const int x = (sadLane % lanesPerRow) * 4;
    const int rowsPerLane = DEGRAIN_BLK_SIZE / lanesPerRow;
    const int firstLaneRow = sadLane / lanesPerRow;
    const int sourceStridePerLane = rowsPerLane * DEGRAIN_BLK_SIZE;
#if DEGRAIN_PEL == 2 && DEGRAIN_PIXEL_BYTES == 1
    // 事前計算済みの4位相サブペルプレーンがあれば、半ペル候補も整数座標のプレーン参照になる。
    // プレーン値は degrain_pixel_load_pel_mirror と同一の補間結果なのでビット一致。
    const int useSubpelPlanes = (subpelPlaneStride != 0);
    const int subpelPhase = (motionOffsetX & 1) + ((motionOffsetY & 1) << 1);
    __global const uchar *fastReferencePlane = useSubpelPlanes
        ? subpelPlanes + (size_t)subpelPhase * (size_t)subpelPlaneStride
        : referencePlane;
    const int useFastPath =
        (useSubpelPlanes || degrain_motion_search_ref_is_integer_pel(motionOffsetX, motionOffsetY))
        && referenceX >= 0 && referenceY >= 0
        && referenceX + DEGRAIN_BLK_SIZE <= width
        && referenceY + DEGRAIN_BLK_SIZE <= height;
#else
    __global const uchar *fastReferencePlane = referencePlane;
    const int useFastPath =
#if DEGRAIN_PIXEL_BYTES == 1
#if DEGRAIN_PEL > 1
        degrain_motion_search_ref_is_integer_pel(motionOffsetX, motionOffsetY) &&
#endif
        referenceX >= 0 && referenceY >= 0
        && referenceX + DEGRAIN_BLK_SIZE <= width
        && referenceY + DEGRAIN_BLK_SIZE <= height;
#else
        0;
#endif
#endif
    int sad = 0;
    if (useFastPath) {
#if DEGRAIN_PIXEL_BYTES == 1
        __local const uchar *sourcePtr = (__local const uchar *)(sourceBlockPixels + firstLaneRow * DEGRAIN_BLK_SIZE + x);
        const int referenceStridePerLane = rowsPerLane * refPitch;
        __global const uchar *referencePtr = fastReferencePlane + (referenceY + firstLaneRow) * refPitch + referenceX + x;
        for (int y = firstLaneRow; y < DEGRAIN_BLK_SIZE; y += rowsPerLane) {
            const uchar4 sourceValue = as_uchar4(*(const __local uint *)sourcePtr);
            const uchar4 referenceValue = vload4(0, referencePtr);
            const ushort4 diff = abs(convert_short4(sourceValue) - convert_short4(referenceValue));
            sad += (int)((ushort)(diff.x + diff.y) + (ushort)(diff.z + diff.w));
            sourcePtr += sourceStridePerLane;
            referencePtr += referenceStridePerLane;
        }
#endif
    } else {
#if DEGRAIN_PIXEL_BYTES == 1
        __local const uchar *sourcePtr = (__local const uchar *)(sourceBlockPixels + firstLaneRow * DEGRAIN_BLK_SIZE + x);
        for (int y = firstLaneRow; y < DEGRAIN_BLK_SIZE; y += rowsPerLane) {
            const uchar4 sourceValue = vload4(0, sourcePtr);
#if DEGRAIN_PEL <= 1 && DEGRAIN_PIXEL_BYTES == 1
            const int referenceSampleY = degrain_mirror_coord(referenceY + y, height);
            const int referenceSampleX0 = degrain_mirror_coord(referenceX + x + 0, width);
            const int referenceSampleX1 = degrain_mirror_coord(referenceX + x + 1, width);
            const int referenceSampleX2 = degrain_mirror_coord(referenceX + x + 2, width);
            const int referenceSampleX3 = degrain_mirror_coord(referenceX + x + 3, width);
            __global const uchar *referenceLine = referencePlane + referenceSampleY * refPitch;
            const int referenceValue0 = (int)referenceLine[referenceSampleX0];
            const int referenceValue1 = (int)referenceLine[referenceSampleX1];
            const int referenceValue2 = (int)referenceLine[referenceSampleX2];
            const int referenceValue3 = (int)referenceLine[referenceSampleX3];
#else
            const int referenceValue0 = degrain_motion_search_ref_sample(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 0, y);
            const int referenceValue1 = degrain_motion_search_ref_sample(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 1, y);
            const int referenceValue2 = degrain_motion_search_ref_sample(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 2, y);
            const int referenceValue3 = degrain_motion_search_ref_sample(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 3, y);
#endif
            sad += abs((int)sourceValue.x - referenceValue0);
            sad += abs((int)sourceValue.y - referenceValue1);
            sad += abs((int)sourceValue.z - referenceValue2);
            sad += abs((int)sourceValue.w - referenceValue3);
            sourcePtr += sourceStridePerLane;
        }
#else
        for (int y = firstLaneRow; y < DEGRAIN_BLK_SIZE; y += rowsPerLane) {
            const int sourceBase = y * DEGRAIN_BLK_SIZE + x;
            const int sourceValue0 = (int)sourceBlockPixels[sourceBase + 0];
            const int sourceValue1 = (int)sourceBlockPixels[sourceBase + 1];
            const int sourceValue2 = (int)sourceBlockPixels[sourceBase + 2];
            const int sourceValue3 = (int)sourceBlockPixels[sourceBase + 3];
            const int referenceValue0 = degrain_motion_search_ref_sample(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 0, y);
            const int referenceValue1 = degrain_motion_search_ref_sample(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 1, y);
            const int referenceValue2 = degrain_motion_search_ref_sample(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 2, y);
            const int referenceValue3 = degrain_motion_search_ref_sample(referencePlane, refPitch, width, height, blockX, blockY, step, motionOffsetX, motionOffsetY, x + 3, y);
            sad += abs(sourceValue0 - referenceValue0);
            sad += abs(sourceValue1 - referenceValue1);
            sad += abs(sourceValue2 - referenceValue2);
            sad += abs(sourceValue3 - referenceValue3);
        }
#endif
    }
    return (uint)sad;
}

#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
static inline void degrain_motion_search_load_reference_window(
    __local uchar *referenceWindowPixels,
    __global const uchar *referencePlane,
    const int refPitch,
    const int width,
    const int height,
    const int referenceWindowX,
    const int referenceWindowY,
    const int referenceWindowIsValid,
    const int localThreadId,
    const int localSize) {
    if (referenceWindowIsValid) {
        for (int i = localThreadId; i < DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE * DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE; i += localSize) {
            const int x = i % DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE;
            const int y = i / DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE;
            referenceWindowPixels[i] = referencePlane[(referenceWindowY + y) * refPitch + referenceWindowX + x];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline uint degrain_motion_search_accumulate_luma_sad_lane_cached_ref(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __local const uchar *referenceWindowPixels,
    const int refPitch,
    const int width,
    const int height,
    const int blockX,
    const int blockY,
    const int step,
    const int motionOffsetX,
    const int motionOffsetY,
    const int sadLane,
    const int referenceWindowX,
    const int referenceWindowY,
    const int referenceWindowIsValid) {
#if DEGRAIN_PEL <= 1
    const int referenceX = degrain_motion_search_ref_x(blockX, step, motionOffsetX);
    const int referenceY = degrain_motion_search_ref_y(blockY, step, motionOffsetY);
    const int useLocalRef = referenceWindowIsValid
        && referenceX >= referenceWindowX && referenceY >= referenceWindowY
        && referenceX + DEGRAIN_BLK_SIZE <= referenceWindowX + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE
        && referenceY + DEGRAIN_BLK_SIZE <= referenceWindowY + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE;
    if (useLocalRef) {
        // Keep the same 4 pixel lane shape as the global-memory SAD path so the
        // cached reference window only changes the memory source, not scheduling.
        const int lanesPerRow = DEGRAIN_BLK_SIZE / 4;
        const int x = (sadLane % lanesPerRow) * 4;
        const int rowsPerLane = DEGRAIN_BLK_SIZE / lanesPerRow;
        const int firstLaneRow = sadLane / lanesPerRow;
        const int sourceStridePerLane = rowsPerLane * DEGRAIN_BLK_SIZE;
        const int referenceStridePerLane = rowsPerLane * DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE;
        const int localReferenceX = referenceX - referenceWindowX;
        const int localReferenceY = referenceY - referenceWindowY;
        int sad = 0u;
        __local const uchar *sourcePtr = (__local const uchar *)(sourceBlockPixels + firstLaneRow * DEGRAIN_BLK_SIZE + x);
        __local const uchar *referencePtr = referenceWindowPixels + (localReferenceY + firstLaneRow) * DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE + localReferenceX + x;
        for (int y = firstLaneRow; y < DEGRAIN_BLK_SIZE; y += rowsPerLane) {
            const uchar4 sourceValue = as_uchar4(*(const __local uint *)sourcePtr);
            const uchar4 referenceValue = vload4(0, referencePtr);
            const ushort4 diff = abs(convert_short4(sourceValue) - convert_short4(referenceValue));
            sad += (int)((ushort)(diff.x + diff.y) + (ushort)(diff.z + diff.w));
            sourcePtr += sourceStridePerLane;
            referencePtr += referenceStridePerLane;
        }
        return (uint)sad;
    }
#endif
    return degrain_motion_search_accumulate_luma_sad_lane(
        sourceBlockPixels,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        refPitch,
        width,
        height,
        blockX,
        blockY,
        step,
        motionOffsetX,
        motionOffsetY,
        sadLane);
}
#endif

static inline uint degrain_motion_search_sum_candidate_sad_lanes(
    __local uint *candidateLaneSums,
    const uint sad,
    const int candidateIsValid,
    const int sadLane,
    const int candidateGroupIndex) {
    const int partialBase = candidateGroupIndex * DEGRAIN_BLK_SIZE;
#if DEGRAIN_MOTION_SEARCH_SUBGROUP
#if DEGRAIN_MOTION_SEARCH_SUBGROUP_SIZE > 0
    const uint subgroupSize = (uint)DEGRAIN_MOTION_SEARCH_SUBGROUP_SIZE;
    const int useSubgroup = subgroupSize <= (uint)DEGRAIN_BLK_SIZE
        && (((uint)DEGRAIN_BLK_SIZE % subgroupSize) == 0u)
        && (((uint)DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE % subgroupSize) == 0u);
#else
    const uint subgroupSize = get_sub_group_size();
    const uint subgroupCountInWorkgroup = get_num_sub_groups();
    const uint localSize = get_local_size(0);
    const int useSubgroup = subgroupSize <= (uint)DEGRAIN_BLK_SIZE
        && (((uint)DEGRAIN_BLK_SIZE % subgroupSize) == 0u)
        && (subgroupCountInWorkgroup == localSize / subgroupSize);
#endif
    if (useSubgroup) {
        const uint subgroupSad = sub_group_reduce_add(candidateIsValid ? sad : 0u);
#if DEGRAIN_MOTION_SEARCH_SUBGROUP_DIRECT_REDUCE && DEGRAIN_MOTION_SEARCH_SUBGROUP_SIZE == DEGRAIN_BLK_SIZE
        return subgroupSad;
#else
        if (candidateIsValid && get_sub_group_local_id() == 0u) {
            candidateLaneSums[partialBase + sadLane / (int)subgroupSize] = subgroupSad;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint totalSad = 0u;
        if (candidateIsValid && sadLane == 0) {
            const int subgroupCount = DEGRAIN_BLK_SIZE / (int)subgroupSize;
            for (int i = 0; i < subgroupCount; i++) {
                totalSad += candidateLaneSums[partialBase + i];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        return totalSad;
#endif
    }
#endif

    if (candidateIsValid) {
        candidateLaneSums[partialBase + sadLane] = sad;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 各候補グループの先頭レーンがDEGRAIN_BLK_SIZE個を逐次加算する。
    // 以前の木構造リダクションはlog2(DEGRAIN_BLK_SIZE)回のworkgroup barrierを要し、
    // 1ブロック=1 workgroupの探索ではbarrier待ちが支配的だった。整数加算なので結果は同一。
    // 呼び出し元はすべて、この後candidateLaneSumsへ再度書き込む前にbarrierを置いていること。
    uint totalSad = 0u;
    if (candidateIsValid && sadLane == 0) {
        for (int i = 0; i < DEGRAIN_BLK_SIZE; i++) {
            totalSad += candidateLaneSums[partialBase + i];
        }
    }
    return totalSad;
}

static inline int degrain_motion_search_candidate_cost_magnitude(
    const degrain_motion_search_candidate_cost_t candidateCost) {
    return abs((int)candidateCost.pos_x) + abs((int)candidateCost.pos_y);
}

static inline int degrain_motion_search_candidate_cost_prefers(
    const degrain_motion_search_candidate_cost_t lhs,
    const degrain_motion_search_candidate_cost_t rhs) {
    if (lhs.score_primary != rhs.score_primary) {
        return lhs.score_primary < rhs.score_primary;
    }
    return degrain_motion_search_candidate_cost_magnitude(lhs) < degrain_motion_search_candidate_cost_magnitude(rhs);
}

static inline void degrain_motion_search_select_lowest_candidate_cost(
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    const int localThreadId,
    const int candidateCount) {
    // 候補数は最大8個のため、4回のworkgroup barrierを伴う木構造リダクションより
    // thread 0 の逐次比較＋1回barrierの方がIntel Arcでは圧倒的に低レイテンシ。
    if (localThreadId == 0) {
        degrain_motion_search_candidate_cost_t best = candidateCosts[0];
        for (int i = 1; i < candidateCount; i++) {
            if (degrain_motion_search_candidate_cost_prefers(candidateCosts[i], best)) {
                best = candidateCosts[i];
            }
        }
        candidateCosts[0] = best;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline int degrain_motion_search_find_first_matching_candidate(
    __local const degrain_motion_search_candidate_t *candidate,
    const int candidateGroupIndex,
    const int candidateCount) {
    int canonical = candidateGroupIndex;
    if (candidateGroupIndex < candidateCount) {
        const degrain_motion_search_candidate_t motionVector = candidate[candidateGroupIndex];
        for (int i = 0; i < candidateGroupIndex; i++) {
            if (candidate[i].pos_x == motionVector.pos_x && candidate[i].pos_y == motionVector.pos_y) {
                canonical = i;
                break;
            }
        }
    }
    return canonical;
}

static inline int2 degrain_motion_search_refine_wide6_offset(const int offsetIndex) {
    const int row = offsetIndex >> 1;
    const int side = offsetIndex & 1;
    const int y = (row - 1) * 2;
    const int x = (row == 1) ? (side * 4 - 2) : (side * 2 - 1);
    return (int2)(x, y);
}

static inline int2 degrain_motion_search_refine_square_offset(const int offsetIndex) {
    const int gridIndex = offsetIndex + ((offsetIndex >= 4) ? 1 : 0);
    return (int2)(gridIndex % 3 - 1, gridIndex / 3 - 1);
}

static inline void degrain_motion_search_refine_clear_results(
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    const int localThreadId) {
    if (localThreadId < 8) {
        candidateCosts[localThreadId] = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
}

static inline void degrain_motion_search_refine_prepare_offset_candidate(
    __local const degrain_motion_search_search_context_t *context,
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    __local degrain_motion_search_candidate_cost_t *bestCandidateCost,
    const int localThreadId,
    const int candidateCount,
    const int baseX,
    const int baseY,
    const int2 offset) {
    if (localThreadId < candidateCount) {
        const int motionOffsetX = baseX + offset.x;
        const int motionOffsetY = baseY + offset.y;
        const degrain_motion_search_candidate_t candidate = degrain_motion_search_make_candidate(motionOffsetX, motionOffsetY, 0u, 0u);
        const uint motionCost = degrain_motion_search_calc_motion_cost(candidate, baseX, baseY, context);
        if (degrain_motion_search_motion_inside_search_window(motionOffsetX, motionOffsetY, context) && motionCost < bestCandidateCost->score_primary) {
            candidateCosts[localThreadId].pos_x = (short)motionOffsetX;
            candidateCosts[localThreadId].pos_y = (short)motionOffsetY;
            candidateCosts[localThreadId].score_primary = motionCost;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline void degrain_motion_search_refine_prepare_hex_candidates(
    __local const degrain_motion_search_search_context_t *context,
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    __local degrain_motion_search_candidate_cost_t *bestCandidateCost,
    const int localThreadId,
    const int baseX,
    const int baseY) {
    degrain_motion_search_refine_clear_results(candidateCosts, localThreadId);
    degrain_motion_search_refine_prepare_offset_candidate(
        context, candidateCosts, bestCandidateCost, localThreadId, 6, baseX, baseY, degrain_motion_search_refine_wide6_offset(localThreadId));
}

static inline void degrain_motion_search_refine_prepare_square_candidates(
    __local const degrain_motion_search_search_context_t *context,
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    __local degrain_motion_search_candidate_cost_t *bestCandidateCost,
    const int localThreadId,
    const int baseX,
    const int baseY) {
    degrain_motion_search_refine_clear_results(candidateCosts, localThreadId);
    degrain_motion_search_refine_prepare_offset_candidate(
        context, candidateCosts, bestCandidateCost, localThreadId, 8, baseX, baseY, degrain_motion_search_refine_square_offset(localThreadId));
}

static inline int degrain_motion_search_refine_has_valid_candidates(
    __local const degrain_motion_search_candidate_cost_t *candidateCosts,
    const int candidateCount) {
    int hasCandidateToEvaluate = 0;
    for (int i = 0; i < candidateCount; i++) {
        hasCandidateToEvaluate |= candidateCosts[i].score_primary != DEGRAIN_MOTION_SEARCH_LARGE_COST;
    }
    return hasCandidateToEvaluate;
}

static inline void degrain_motion_search_refine_evaluate_candidates(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __local const degrain_motion_search_search_context_t *context,
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    __local uint *candidateLaneSums,
    __local degrain_motion_search_candidate_cost_t *bestCandidateCost,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int candidateCount,
    const int blockX,
    const int blockY,
    const int step,
    const int refPitch,
    const int width,
    const int height
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    ,
    __local const uchar *referenceWindowPixels,
    const int referenceWindowX,
    const int referenceWindowY,
    const int referenceWindowIsValid
#endif
    ) {

    const int candidateIsValid = candidateGroupIndex < candidateCount
        && candidateCosts[candidateGroupIndex].score_primary != DEGRAIN_MOTION_SEARCH_LARGE_COST;
    uint sad = 0u;
    if (candidateIsValid) {
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
        sad = degrain_motion_search_accumulate_luma_sad_lane_cached_ref(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            referenceWindowPixels,
            refPitch,
            width,
            height,
            blockX,
            blockY,
            step,
            candidateCosts[candidateGroupIndex].pos_x,
            candidateCosts[candidateGroupIndex].pos_y,
            sadLane,
            referenceWindowX,
            referenceWindowY,
            referenceWindowIsValid);
#else
        sad = degrain_motion_search_accumulate_luma_sad_lane(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            refPitch,
            width,
            height,
            blockX,
            blockY,
            step,
            candidateCosts[candidateGroupIndex].pos_x,
            candidateCosts[candidateGroupIndex].pos_y,
            sadLane);
#endif
    }
    sad = degrain_motion_search_sum_candidate_sad_lanes(candidateLaneSums, sad, candidateIsValid, sadLane, candidateGroupIndex);

    if (candidateIsValid && sadLane == 0) {
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary += sad + degrain_motion_search_scaled_sad_penalty(sad, DEGRAIN_NEW_CANDIDATE_COST_SCALE * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    degrain_motion_search_select_lowest_candidate_cost(candidateCosts, localThreadId, candidateCount);

    if (localThreadId == 0 && degrain_motion_search_candidate_cost_prefers(candidateCosts[0], *bestCandidateCost)) {
        *bestCandidateCost = candidateCosts[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline void degrain_motion_search_refine_prepared_candidates(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __local const degrain_motion_search_search_context_t *context,
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    __local uint *candidateLaneSums,
    __local degrain_motion_search_candidate_cost_t *bestCandidateCost,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int blockX,
    const int blockY,
    const int step,
    const int refPitch,
    const int width,
    const int height,
    const int candidateCount
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    ,
    __local const uchar *referenceWindowPixels,
    const int referenceWindowX,
    const int referenceWindowY,
    const int referenceWindowIsValid
#endif
    ) {
    degrain_motion_search_refine_evaluate_candidates(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
        localThreadId, sadLane, candidateGroupIndex, candidateCount, blockX, blockY, step, refPitch, width, height
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
        ,
        referenceWindowPixels,
        referenceWindowX,
        referenceWindowY,
        referenceWindowIsValid
#endif
        );
}

static inline void degrain_motion_search_refine_hex2(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __local const degrain_motion_search_search_context_t *context,
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    __local uint *candidateLaneSums,
    __local degrain_motion_search_candidate_cost_t *bestCandidateCost,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int blockX,
    const int blockY,
    const int step,
    const int refPitch,
    const int width,
    const int height
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    ,
    __local const uchar *referenceWindowPixels,
    const int referenceWindowX,
    const int referenceWindowY,
    const int referenceWindowIsValid
#endif
    ) {
    degrain_motion_search_refine_prepare_hex_candidates(context, candidateCosts, bestCandidateCost, localThreadId, bestCandidateCost->pos_x, bestCandidateCost->pos_y);
    degrain_motion_search_refine_prepared_candidates(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
        localThreadId, sadLane, candidateGroupIndex, blockX, blockY, step, refPitch, width, height, 6
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
        ,
        referenceWindowPixels,
        referenceWindowX,
        referenceWindowY,
        referenceWindowIsValid
#endif
        );
}

static inline void degrain_motion_search_refine_square8(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __local const degrain_motion_search_search_context_t *context,
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    __local uint *candidateLaneSums,
    __local degrain_motion_search_candidate_cost_t *bestCandidateCost,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int blockX,
    const int blockY,
    const int step,
    const int refPitch,
    const int width,
    const int height
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    ,
    __local const uchar *referenceWindowPixels,
    const int referenceWindowX,
    const int referenceWindowY,
    const int referenceWindowIsValid
#endif
    ) {
    degrain_motion_search_refine_prepare_square_candidates(context, candidateCosts, bestCandidateCost, localThreadId, bestCandidateCost->pos_x, bestCandidateCost->pos_y);
    degrain_motion_search_refine_prepared_candidates(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
        localThreadId, sadLane, candidateGroupIndex, blockX, blockY, step, refPitch, width, height, 8
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
        ,
        referenceWindowPixels,
        referenceWindowX,
        referenceWindowY,
        referenceWindowIsValid
#endif
        );
}

// workgroup全体でuintの部分和を総和し、全スレッドへ同一の合計値を返す。
// 整数加算のみのため加算順序に依らず結果は一意。
// 内部でbarrierを使うので、workgroup全スレッドから一様に呼び出すこと。
static inline uint degrain_motion_search_workgroup_reduce_add(
    __local uint *laneSums,
    const uint value,
    const int localThreadId) {
    laneSums[localThreadId] = value;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int offset = DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE >> 1; offset > 0; offset >>= 1) {
        if (localThreadId < offset) {
            laneSums[localThreadId] += laneSums[localThreadId + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint total = laneSums[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return total;
}

// source blockの分散をworkgroup並列で求める。
// 内部でbarrierを使うので、workgroup全スレッドから一様に呼び出すこと。
static inline uint degrain_motion_search_source_block_variance_parallel(
    __local const TypePixel *sourceBlockPixels,
    __local uint *laneSums,
    const int localThreadId) {
    const int count = DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE;
#if DEGRAIN_PIXEL_BYTES == 1
    // 8bit画素: 列ごとの和/2乗和をDEGRAIN_BLK_SIZEレーンで求め、1回のbarrierで集約する。
    // 以前はworkgroup全体(256レーン)の木構造リダクションを2回行っており、barrierが約20回発生して
    // L0探索カーネルの約1/4をこの判定だけで消費していた。整数加算なので集約順序を変えても結果は同一。
    // 列の2乗和は最大 DEGRAIN_BLK_SIZE * 255^2 で32bitに収まる。
    if (localThreadId < DEGRAIN_BLK_SIZE) {
        uint columnSum = 0u;
        uint columnSumSq = 0u;
        for (int y = 0; y < DEGRAIN_BLK_SIZE; y++) {
            const uint value = (uint)sourceBlockPixels[y * DEGRAIN_BLK_SIZE + localThreadId];
            columnSum += value;
            columnSumSq += value * value;
        }
        laneSums[localThreadId] = columnSum;
        laneSums[DEGRAIN_BLK_SIZE + localThreadId] = columnSumSq;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    long sum = 0;
    long sumSq = 0;
    for (int i = 0; i < DEGRAIN_BLK_SIZE; i++) {
        sum += laneSums[i];
        sumSq += laneSums[DEGRAIN_BLK_SIZE + i];
    }
    // 呼び出し元がlaneSumsを再利用するため、全スレッドの読み出し完了を待つ
    barrier(CLK_LOCAL_MEM_FENCE);
#else
    uint partialSum = 0u;
    // 16bit画素は2乗和の合計が32bitを超えるため、v^2 (32bitに収まる) を上位/下位に分けて総和する
    uint partialSumSqLo = 0u;
    uint partialSumSqHi = 0u;
    for (int i = localThreadId; i < count; i += DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE) {
        const uint value = (uint)sourceBlockPixels[i];
        partialSum += value;
        const uint valueSq = value * value;
        partialSumSqLo += valueSq & 0xffffu;
        partialSumSqHi += valueSq >> 16;
    }
    const long sum = (long)degrain_motion_search_workgroup_reduce_add(laneSums, partialSum, localThreadId);
    const long sumSqLo = (long)degrain_motion_search_workgroup_reduce_add(laneSums, partialSumSqLo, localThreadId);
    const long sumSqHi = (long)degrain_motion_search_workgroup_reduce_add(laneSums, partialSumSqHi, localThreadId);
    const long sumSq = (sumSqHi << 16) + sumSqLo;
#endif
    const long mean = sum / count;
    const long varianceNumer = sumSq - mean * sum;
    return (varianceNumer <= 0) ? 0u : (uint)(varianceNumer / count);
}

// full-block SADをworkgroup並列で求める。レーン分割は探索時のSAD計算と同一。
// 内部でbarrierを使うので、workgroup全スレッドから一様に呼び出すこと。
static inline uint degrain_motion_search_full_block_sad_parallel(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __local uint *laneSums,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int motionOffsetX,
    const int motionOffsetY,
    const int localThreadId) {
    uint partialSad = 0u;
    if (localThreadId < DEGRAIN_BLK_SIZE) {
        partialSad = degrain_motion_search_accumulate_luma_sad_lane(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            pitch,
            width,
            height,
            blockGridX,
            blockGridY,
            step,
            motionOffsetX,
            motionOffsetY,
            localThreadId);
    }
    return degrain_motion_search_workgroup_reduce_add(laneSums, partialSad, localThreadId);
}

// 探索勝者のraw SAD確定とflat領域補正 (分散0のブロックはMVの信頼性がないためzero MVへ寄せる)。
// 分散はworkgroup内で同一値になるため、flat分岐は全スレッド一様でbarrier安全。
// 内部でbarrierを使うので、workgroup全スレッドから同一のbestを渡して一様に呼び出すこと。
static inline degrain_motion_search_candidate_cost_t degrain_motion_search_finalize_candidate_cost_parallel(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __local uint *laneSums,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    degrain_motion_search_candidate_cost_t best,
    const int sourceBlockIsFlat,
    const int localThreadId) {
    // 探索時に保持したraw SADを再利用し、勝者位置の同一SAD計算を省略する。
    best.score_primary = best.sad_metric;

    const int isFlat = (sourceBlockIsFlat >= 0)
        ? sourceBlockIsFlat
        : (degrain_motion_search_source_block_variance_parallel(sourceBlockPixels, laneSums, localThreadId) == 0u);
    if (isFlat) {
        const uint sadZero = degrain_motion_search_full_block_sad_parallel(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            laneSums,
            pitch,
            width,
            height,
            blockGridX,
            blockGridY,
            step,
            0,
            0,
            localThreadId);
        best.pos_x = 0;
        best.pos_y = 0;
        best.sad_metric = sadZero;
        best.score_primary = sadZero;
    }
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
    if (isFlat) {
        best.score_primary |= DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
    }
#endif
    return best;
}

static inline degrain_motion_search_candidate_t degrain_motion_search_load_base_candidate(
    __global const degrain_mv_internal_t *vectors,
    __local const degrain_motion_search_search_context_t *context,
    const int candidateSlot,
    const int planeBase,
    const int blockCount,
    const int block) {
    degrain_motion_search_saved_vector_t motionVector = degrain_motion_search_make_vector(0, 0, 0u, 0u);
    switch (candidateSlot) {
    case DEGRAIN_MOTION_SEARCH_CANDIDATE_ZERO:
        motionVector = vectors[degrain_motion_search_vec_zero_index(planeBase)];
        break;
    case DEGRAIN_MOTION_SEARCH_CANDIDATE_FRAME_AVERAGE:
        motionVector = vectors[degrain_motion_search_vec_global_index(planeBase)];
        break;
    case DEGRAIN_MOTION_SEARCH_CANDIDATE_SEED:
        motionVector = vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)];
        break;
    default:
        break;
    }
    return degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_candidate(motionVector), context);
}

static inline void degrain_motion_search_search_one_block(
    __global const uchar *sourcePlane,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __global degrain_mv_internal_t *vectors,
    const int pitch,
    const int width,
    const int height,
    const int contextWidth,
    const int contextHeight,
    const int planeBase,
    const int blockCount,
    const int step,
    const int block,
    const int blockGridX,
    const int blockGridY,
    const int localThreadId,
    const int sadLane,
    const int candidateGroupIndex,
    const int localSize,
    __local TypePixel *sourceBlockPixels,
    __local degrain_motion_search_search_context_t *context,
    __local degrain_motion_search_candidate_t *candidate,
    __local degrain_motion_search_candidate_cost_t *candidateCosts,
    __local degrain_motion_search_candidate_cost_t *bestCandidateCost,
    __local uint *candidateLaneSums
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    ,
    __local uchar *referenceWindowPixels,
    const int useRefLocalCache
#endif
    ) {
    const int sourceBaseX = blockGridX * step;
    const int sourceBaseY = blockGridY * step;
    for (int i = localThreadId; i < DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE; i += localSize) {
        const int x = i % DEGRAIN_BLK_SIZE;
        const int y = i / DEGRAIN_BLK_SIZE;
        sourceBlockPixels[i] = (TypePixel)degrain_pixel_load(sourcePlane, pitch, width, height, sourceBaseX + x, sourceBaseY + y);
    }

    const degrain_mv_internal_t initialSeed = vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)];
    if (localThreadId == 0) {
        *context = degrain_motion_search_make_search_context(initialSeed, contextWidth, contextHeight, blockGridX, blockGridY, step);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (localThreadId < DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES) {
        candidate[localThreadId] = degrain_motion_search_load_base_candidate(
            vectors,
            context,
            localThreadId,
            planeBase,
            blockCount,
            block);
    }
    if (localThreadId < DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS) {
        candidateCosts[localThreadId] = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int candidateIsValid = candidateGroupIndex < DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES;
    degrain_motion_search_candidate_t motionVector = degrain_motion_search_make_candidate(0, 0, 0u, 0u);
    if (candidateIsValid) {
        motionVector = candidate[candidateGroupIndex];
    }
    const int firstMatchingCandidateIndex = degrain_motion_search_find_first_matching_candidate(
        candidate, candidateGroupIndex, DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES);
    const int candidateNeedsEvaluation = candidateIsValid && firstMatchingCandidateIndex == candidateGroupIndex;
    uint sad = 0u;
    if (candidateNeedsEvaluation) {
        sad = degrain_motion_search_accumulate_luma_sad_lane(
            sourceBlockPixels,
            referencePlane,
            subpelPlanes,
            subpelPlaneStride,
            pitch,
            width,
            height,
            blockGridX,
            blockGridY,
            step,
            motionVector.pos_x,
            motionVector.pos_y,
            sadLane);
    }
    sad = degrain_motion_search_sum_candidate_sad_lanes(candidateLaneSums, sad, candidateNeedsEvaluation, sadLane, candidateGroupIndex);

    if (candidateNeedsEvaluation && sadLane == 0) {
        uint cost = sad;
        if (candidateGroupIndex < 3) {
            cost += degrain_motion_search_scaled_sad_penalty(sad, degrain_motion_search_initial_cost_scale(candidateGroupIndex));
        } else {
            cost += degrain_motion_search_calc_motion_cost(motionVector, initialSeed.pos_x, initialSeed.pos_y, context);
        }
        candidateCosts[candidateGroupIndex].pos_x = motionVector.pos_x;
        candidateCosts[candidateGroupIndex].pos_y = motionVector.pos_y;
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary = cost;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (candidateIsValid && !candidateNeedsEvaluation && sadLane == 0) {
        sad = candidateCosts[firstMatchingCandidateIndex].sad_metric;
        uint cost = sad;
        if (candidateGroupIndex < 3) {
            cost += degrain_motion_search_scaled_sad_penalty(sad, degrain_motion_search_initial_cost_scale(candidateGroupIndex));
        } else {
            cost += degrain_motion_search_calc_motion_cost(motionVector, initialSeed.pos_x, initialSeed.pos_y, context);
        }
        candidateCosts[candidateGroupIndex].pos_x = motionVector.pos_x;
        candidateCosts[candidateGroupIndex].pos_y = motionVector.pos_y;
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary = cost;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    degrain_motion_search_select_lowest_candidate_cost(candidateCosts, localThreadId, DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES);

    if (localThreadId == 0) {
        *bestCandidateCost = candidateCosts[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 1 work-groupが1 blockだけを担当するため、全work-itemで一様な分岐になる。
    // 閾値はホスト側でblock sizeとbit depthに合わせてスケール済み。
    // 0はSAD==0だけを対象とし、負値では探索を省略しない。
#if DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD >= 0
    const int skipFullSearch = (DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD == 0)
        ? (bestCandidateCost->sad_metric == 0u)
        : (bestCandidateCost->sad_metric < (uint)DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD);
#else
    const int skipFullSearch = 0;
#endif
    if (!skipFullSearch) {
// searchparam<=1はsquare8のみ、searchparam>=2はwide6+square8を実行する。
#if DEGRAIN_SEARCH_PARAM >= 2
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    degrain_motion_search_refine_prepare_hex_candidates(context, candidateCosts, bestCandidateCost, localThreadId, bestCandidateCost->pos_x, bestCandidateCost->pos_y);
    {
        const int hasCandidateToEvaluate = degrain_motion_search_refine_has_valid_candidates(candidateCosts, 6);
        const int refWinCenterX = degrain_motion_search_ref_x(blockGridX, step, bestCandidateCost->pos_x);
        const int refWinCenterY = degrain_motion_search_ref_y(blockGridY, step, bestCandidateCost->pos_y);
        const int referenceWindowX = refWinCenterX - DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_RADIUS;
        const int referenceWindowY = refWinCenterY - DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_RADIUS;
        const int referenceWindowIsValid = useRefLocalCache
#if DEGRAIN_PEL <= 1
            && referenceWindowX >= 0 && referenceWindowY >= 0
            && referenceWindowX + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE <= width
            && referenceWindowY + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE <= height
#else
            && 0
#endif
            ;
        if (useRefLocalCache && (!DEGRAIN_MOTION_SEARCH_LAZY_REF_WINDOW || hasCandidateToEvaluate)) {
            degrain_motion_search_load_reference_window(referenceWindowPixels, referencePlane, pitch, width, height, referenceWindowX, referenceWindowY, referenceWindowIsValid, localThreadId, localSize);
        }
        degrain_motion_search_refine_evaluate_candidates(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
            localThreadId, sadLane, candidateGroupIndex, 6, blockGridX, blockGridY, step, pitch, width, height,
            referenceWindowPixels, referenceWindowX, referenceWindowY, referenceWindowIsValid);
    }
#else
    degrain_motion_search_refine_hex2(
        sourceBlockPixels,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        context,
        candidateCosts,
        candidateLaneSums,
        bestCandidateCost,
        localThreadId,
        sadLane,
        candidateGroupIndex,
        blockGridX,
        blockGridY,
        step,
        pitch,
        width,
        height
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
        ,
        referenceWindowPixels,
        referenceWindowX,
        referenceWindowY,
        referenceWindowIsValid
#endif
        );
#endif
#endif // DEGRAIN_SEARCH_PARAM >= 2

#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    degrain_motion_search_refine_prepare_square_candidates(context, candidateCosts, bestCandidateCost, localThreadId, bestCandidateCost->pos_x, bestCandidateCost->pos_y);
    {
        const int hasCandidateToEvaluate = degrain_motion_search_refine_has_valid_candidates(candidateCosts, 8);
        const int refWinCenterX = degrain_motion_search_ref_x(blockGridX, step, bestCandidateCost->pos_x);
        const int refWinCenterY = degrain_motion_search_ref_y(blockGridY, step, bestCandidateCost->pos_y);
        const int referenceWindowX = refWinCenterX - DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_RADIUS;
        const int referenceWindowY = refWinCenterY - DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_RADIUS;
        const int referenceWindowIsValid = useRefLocalCache
#if DEGRAIN_PEL <= 1
            && referenceWindowX >= 0 && referenceWindowY >= 0
            && referenceWindowX + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE <= width
            && referenceWindowY + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE <= height
#else
            && 0
#endif
            ;
        if (useRefLocalCache && (!DEGRAIN_MOTION_SEARCH_LAZY_REF_WINDOW || hasCandidateToEvaluate)) {
            degrain_motion_search_load_reference_window(referenceWindowPixels, referencePlane, pitch, width, height, referenceWindowX, referenceWindowY, referenceWindowIsValid, localThreadId, localSize);
        }
        degrain_motion_search_refine_evaluate_candidates(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, candidateCosts, candidateLaneSums, bestCandidateCost,
            localThreadId, sadLane, candidateGroupIndex, 8, blockGridX, blockGridY, step, pitch, width, height,
            referenceWindowPixels, referenceWindowX, referenceWindowY, referenceWindowIsValid);
    }
#else
    degrain_motion_search_refine_square8(
        sourceBlockPixels,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        context,
        candidateCosts,
        candidateLaneSums,
        bestCandidateCost,
        localThreadId,
        sadLane,
        candidateGroupIndex,
        blockGridX,
        blockGridY,
        step,
        pitch,
        width,
        height
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
        ,
        referenceWindowPixels,
        referenceWindowX,
        referenceWindowY,
        referenceWindowIsValid
#endif
        );
#endif

    }

    // bestCandidateCostは直前のsquare8 refine末尾のbarrierにより全スレッドから可視
    const degrain_motion_search_candidate_cost_t finalizedBest = degrain_motion_search_finalize_candidate_cost_parallel(
        sourceBlockPixels,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        candidateLaneSums,
        pitch,
        width,
        height,
        blockGridX,
        blockGridY,
        step,
        *bestCandidateCost,
        -1,
        localThreadId);
    if (localThreadId == 0) {
        vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)] =
            degrain_motion_search_candidate_cost_to_saved_vector(finalizedBest);
    }
}

__kernel void kernel_degrain_mv_search_parallel(
    __global const uchar *sourcePlane,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __global degrain_mv_internal_t *vectors,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step) {
    const int localThreadId = get_local_id(0);
    // Split a work-group into candidate groups and SAD lanes. This keeps candidate
    // evaluation parallel, reuses the local source block for spatial locality,
    // minimizes global memory traffic, and keeps synchronization points limited to
    // the reductions and best-candidate updates.
    const int sadLane = localThreadId % DEGRAIN_BLK_SIZE;
    const int candidateGroupIndex = localThreadId / DEGRAIN_BLK_SIZE;
    const int localSize = get_local_size(0);
    const int block = (int)get_group_id(0);
    const int kernelWidth = degrain_motion_search_const_width(width);
    const int kernelHeight = degrain_motion_search_const_height(height);
    const int kernelBlocksX = degrain_motion_search_const_blocks_x(blocksX);
    const int kernelBlocksY = degrain_motion_search_const_blocks_y(blocksY);
    const int kernelStep = degrain_motion_search_const_step(step);

    __local TypePixel sourceBlockPixels[DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE] __attribute__((aligned(16)));
    __local degrain_motion_search_search_context_t context;
    // Candidate/result/best stay in local memory because they are small, reused by
    // all lanes, and updated between initial search and refine without global trips.
    __local degrain_motion_search_candidate_t candidate[DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES];
    __local degrain_motion_search_candidate_cost_t candidateCosts[8];
    __local degrain_motion_search_candidate_cost_t bestCandidateCost;
    __local uint candidateLaneSums[DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE];
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    __local uchar referenceWindowPixels[DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE * DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE];
#endif

    if (sourcePlane == 0 || referencePlane == 0 || kernelBlocksX <= 0 || kernelBlocksY <= 0 || block >= blockCount) {
        return;
    }

    const int blockGridX = block % kernelBlocksX;
    const int blockGridY = block / kernelBlocksX;
    if (blockGridY >= kernelBlocksY) {
        return;
    }

    degrain_motion_search_search_one_block(
        sourcePlane,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        vectors,
        pitch,
        kernelWidth,
        kernelHeight,
        width,
        height,
        planeBase,
        blockCount,
        kernelStep,
        block,
        blockGridX,
        blockGridY,
        localThreadId,
        sadLane,
        candidateGroupIndex,
        localSize,
        sourceBlockPixels,
        &context,
        candidate,
        candidateCosts,
        &bestCandidateCost,
        candidateLaneSums
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
        ,
        referenceWindowPixels,
        1
#endif
        );
}

__kernel void kernel_degrain_mv_spatial_refine(
    __global const uchar *sourcePlane,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __global degrain_mv_internal_t *vectors,
    __global const degrain_mv_internal_t *vectorsPrev,
    __global degrain_mv_internal_t *vectorsFinal,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int finalBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step) {
    const int localThreadId = get_local_id(0);
    // Use the same lane layout as the initial search so this pass keeps candidate
    // evaluation parallel, preserves local source-block reuse, minimizes global
    // memory traffic, and needs only the reduction/update barriers.
    const int sadLane = localThreadId % DEGRAIN_BLK_SIZE;
    const int candidateGroupIndex = localThreadId / DEGRAIN_BLK_SIZE;
    const int localSize = get_local_size(0);
    const int block = get_group_id(0);
    const int kernelWidth = degrain_motion_search_const_width(width);
    const int kernelHeight = degrain_motion_search_const_height(height);
    const int kernelBlocksX = degrain_motion_search_const_blocks_x(blocksX);
    const int kernelBlocksY = degrain_motion_search_const_blocks_y(blocksY);
    const int kernelStep = degrain_motion_search_const_step(step);
    if (sourcePlane == 0 || referencePlane == 0 || block >= blockCount || kernelBlocksX <= 0 || kernelBlocksY <= 0) {
        return;
    }

    const int blockGridX = block % kernelBlocksX;
    const int blockGridY = block / kernelBlocksX;
    __local TypePixel sourceBlockPixels[DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE] __attribute__((aligned(16)));
    __local degrain_motion_search_search_context_t context;
    // Keep the small candidate set in local memory so it can be scored and refined
    // together without serial candidate loops or extra global-memory round trips.
    __local degrain_motion_search_candidate_t candidate[5];
    __local degrain_motion_search_candidate_cost_t candidateCosts[8];
    __local degrain_motion_search_candidate_cost_t bestCandidateCost;
    __local int reusePreviousSad;
    __local int sourceBlockIsFlat;
    __local degrain_motion_search_saved_vector_t baseVector;
    __local uint candidateLaneSums[DEGRAIN_MOTION_SEARCH_SEARCH_LOCAL_SIZE];
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    __local uchar referenceWindowPixels[DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE * DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE];
#endif

    if (localThreadId == 0) {
        baseVector = vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)];
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
        sourceBlockIsFlat = (baseVector.score_primary & DEGRAIN_MOTION_SEARCH_FLAT_FLAG) != 0u;
#else
        sourceBlockIsFlat = -1;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
    if (sourceBlockIsFlat) {
        if (localThreadId == 0) {
            vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] = baseVector;
        }
        return;
    }
#endif

    // level searchで十分小さいraw SADが得られたblockは、近傍MVを使った再探索を省略する。
    // 1 work-groupが1 blockだけを担当するため、全work-itemで一様な分岐になる。
#if DEGRAIN_MOTION_SPATIAL_EARLY_SAD_THRESHOLD >= 0
    const int skipSpatialRefine = (DEGRAIN_MOTION_SPATIAL_EARLY_SAD_THRESHOLD == 0)
        ? (baseVector.sad_metric == 0u)
        : (baseVector.sad_metric < (uint)DEGRAIN_MOTION_SPATIAL_EARLY_SAD_THRESHOLD);
    if (skipSpatialRefine) {
        if (localThreadId == 0) {
            vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] = baseVector;
        }
        return;
    }
#endif

    const int sourceBaseX = blockGridX * kernelStep;
    const int sourceBaseY = blockGridY * kernelStep;
#if DEGRAIN_PIXEL_BYTES == 1 && (DEGRAIN_BLK_SIZE % 16) == 0
    // Intel Arcのbyte SLM書込みペナルティを回避するため、16byte整列uint4でSLMへ転送する。
    if (sourceBaseX + DEGRAIN_BLK_SIZE <= kernelWidth && sourceBaseY + DEGRAIN_BLK_SIZE <= kernelHeight) {
        const int chunksPerRow = DEGRAIN_BLK_SIZE / 16;
        const __global uchar *source = sourcePlane + sourceBaseY * pitch + sourceBaseX;
        __local uint4 *dst16 = (__local uint4 *)sourceBlockPixels;
        if (((sourceBaseX | pitch) & 15) == 0) {
            for (int i = localThreadId; i < DEGRAIN_BLK_SIZE * chunksPerRow; i += localSize) {
                const int x = (i % chunksPerRow) * 16;
                const int y = i / chunksPerRow;
                dst16[i] = *(const __global uint4 *)(source + y * pitch + x);
            }
        } else {
            for (int i = localThreadId; i < DEGRAIN_BLK_SIZE * chunksPerRow; i += localSize) {
                const int x = (i % chunksPerRow) * 16;
                const int y = i / chunksPerRow;
                dst16[i] = as_uint4(vload16(0, source + y * pitch + x));
            }
        }
    } else
#endif
    {
        for (int i = localThreadId; i < DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE; i += localSize) {
            const int x = i % DEGRAIN_BLK_SIZE;
            const int y = i / DEGRAIN_BLK_SIZE;
            sourceBlockPixels[i] = (TypePixel)degrain_pixel_load(sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX + x, sourceBaseY + y);
        }
    }

    const degrain_mv_internal_t initialSeed =
        vectorsPrev[degrain_motion_search_vec_prev_index(planeBase, blockCount, block)];
    if (localThreadId == 0) {
        context = degrain_motion_search_make_search_context(initialSeed, width, height, blockGridX, blockGridY, kernelStep);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (localThreadId == 0) {
        degrain_motion_search_saved_vector_t baseWithoutFlatFlag = baseVector;
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
        baseWithoutFlatFlag.score_primary &= ~DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
#endif
        const degrain_motion_search_candidate_t baseCandidate =
            degrain_motion_search_saved_vector_to_spatial_candidate(baseWithoutFlatFlag);
        bestCandidateCost.pos_x = baseVector.pos_x;
        bestCandidateCost.pos_y = baseVector.pos_y;
        bestCandidateCost.sad_metric = baseVector.sad_metric;
        bestCandidateCost.score_primary = baseWithoutFlatFlag.score_primary;
        candidate[0] = degrain_motion_search_constrain_candidate(baseCandidate, &context);
        // candidate[0] is the constrained base vector; reuse its SAD only when bounds keep it unchanged.
        reusePreviousSad = DEGRAIN_MOTION_SEARCH_SPATIAL_REUSE_PREVIOUS_SAD
            && candidate[0].pos_x == baseVector.pos_x
            && candidate[0].pos_y == baseVector.pos_y;
        candidate[1] = (blockGridX > 0)
            ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block - 1)]), &context)
            : candidate[0];
        candidate[2] = (blockGridY > 0)
            ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block - kernelBlocksX)]), &context)
            : candidate[0];
        candidate[3] = (blockGridX + 1 < kernelBlocksX && blockGridY + 1 < kernelBlocksY)
            ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block + kernelBlocksX + 1)]), &context)
            : candidate[0];
        candidate[4].pos_x = (short)degrain_motion_search_median_of_three(candidate[1].pos_x, candidate[2].pos_x, candidate[3].pos_x);
        candidate[4].pos_y = (short)degrain_motion_search_median_of_three(candidate[1].pos_y, candidate[2].pos_y, candidate[3].pos_y);
        candidate[4].sad_metric = 0u;
        candidate[4].score_primary = 0u;
    }
    if (localThreadId < 5) {
        candidateCosts[localThreadId] = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int candidateCount = 5;
    const int candidateIsValid = candidateGroupIndex < candidateCount;
    const int firstMatchingCandidateIndex = degrain_motion_search_find_first_matching_candidate(
        candidate, candidateGroupIndex, candidateCount);
    const int candidateNeedsEvaluation = candidateIsValid && firstMatchingCandidateIndex == candidateGroupIndex;
    uint sad = 0u;
    if (candidateNeedsEvaluation) {
        if (candidateGroupIndex == 0 && reusePreviousSad) {
            sad = (sadLane == 0) ? bestCandidateCost.sad_metric : 0u;
        } else {
            const degrain_motion_search_candidate_t motionVector = candidate[candidateGroupIndex];
            sad = degrain_motion_search_accumulate_luma_sad_lane(
                sourceBlockPixels,
                referencePlane,
                subpelPlanes,
                subpelPlaneStride,
                pitch,
                kernelWidth,
                kernelHeight,
                blockGridX,
                blockGridY,
                kernelStep,
                motionVector.pos_x,
                motionVector.pos_y,
                sadLane);
        }
    }
    sad = degrain_motion_search_sum_candidate_sad_lanes(candidateLaneSums, sad, candidateNeedsEvaluation, sadLane, candidateGroupIndex);

    if (candidateNeedsEvaluation && sadLane == 0) {
        const degrain_motion_search_candidate_t motionVector = candidate[candidateGroupIndex];
        uint cost = sad;
        if (candidateGroupIndex > 0) {
            cost += degrain_motion_search_calc_motion_cost(motionVector, initialSeed.pos_x, initialSeed.pos_y, &context);
        } else {
            cost = min(bestCandidateCost.score_primary, sad);
        }
        candidateCosts[candidateGroupIndex].pos_x = motionVector.pos_x;
        candidateCosts[candidateGroupIndex].pos_y = motionVector.pos_y;
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary = cost;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (candidateIsValid && !candidateNeedsEvaluation && sadLane == 0) {
        const degrain_motion_search_candidate_t motionVector = candidate[candidateGroupIndex];
        sad = candidateCosts[firstMatchingCandidateIndex].sad_metric;
        uint cost = sad;
        if (candidateGroupIndex > 0) {
            cost += degrain_motion_search_calc_motion_cost(motionVector, initialSeed.pos_x, initialSeed.pos_y, &context);
        } else {
            cost = min(bestCandidateCost.score_primary, sad);
        }
        candidateCosts[candidateGroupIndex].pos_x = motionVector.pos_x;
        candidateCosts[candidateGroupIndex].pos_y = motionVector.pos_y;
        candidateCosts[candidateGroupIndex].sad_metric = sad;
        candidateCosts[candidateGroupIndex].score_primary = cost;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    degrain_motion_search_select_lowest_candidate_cost(candidateCosts, localThreadId, candidateCount);

    if (localThreadId == 0 && degrain_motion_search_candidate_cost_prefers(candidateCosts[0], bestCandidateCost)) {
        bestCandidateCost = candidateCosts[0];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
    degrain_motion_search_refine_prepare_square_candidates(&context, candidateCosts, &bestCandidateCost, localThreadId, bestCandidateCost.pos_x, bestCandidateCost.pos_y);
    {
        const int hasCandidateToEvaluate = degrain_motion_search_refine_has_valid_candidates(candidateCosts, 8);
        const int refWinCenterX = degrain_motion_search_ref_x(blockGridX, kernelStep, bestCandidateCost.pos_x);
        const int refWinCenterY = degrain_motion_search_ref_y(blockGridY, kernelStep, bestCandidateCost.pos_y);
        const int referenceWindowX = refWinCenterX - DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_RADIUS;
        const int referenceWindowY = refWinCenterY - DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_RADIUS;
        const int referenceWindowIsValid =
#if DEGRAIN_PEL <= 1
            referenceWindowX >= 0 && referenceWindowY >= 0
            && referenceWindowX + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE <= kernelWidth
            && referenceWindowY + DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE_SIZE <= kernelHeight
#else
            0
#endif
            ;
        if (!DEGRAIN_MOTION_SEARCH_LAZY_REF_WINDOW || hasCandidateToEvaluate) {
            degrain_motion_search_load_reference_window(referenceWindowPixels, referencePlane, pitch, kernelWidth, kernelHeight, referenceWindowX, referenceWindowY, referenceWindowIsValid, localThreadId, localSize);
        }
        degrain_motion_search_refine_evaluate_candidates(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, &context, candidateCosts, candidateLaneSums, &bestCandidateCost,
            localThreadId, sadLane, candidateGroupIndex, 8, blockGridX, blockGridY, kernelStep, pitch, kernelWidth, kernelHeight,
            referenceWindowPixels, referenceWindowX, referenceWindowY, referenceWindowIsValid);
    }
#else
    degrain_motion_search_refine_square8(
        sourceBlockPixels,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        &context,
        candidateCosts,
        candidateLaneSums,
        &bestCandidateCost,
        localThreadId,
        sadLane,
        candidateGroupIndex,
        blockGridX,
        blockGridY,
        kernelStep,
        pitch,
        kernelWidth,
        kernelHeight
#if DEGRAIN_MOTION_SEARCH_REF_LOCAL_CACHE && DEGRAIN_PIXEL_BYTES == 1
        ,
        referenceWindowPixels,
        referenceWindowX,
        referenceWindowY,
        referenceWindowIsValid
#endif
        );
#endif

    // bestCandidateCostは直前のrefine末尾のbarrierにより全スレッドから可視
    const degrain_motion_search_candidate_cost_t finalizedBest = degrain_motion_search_finalize_candidate_cost_parallel(
        sourceBlockPixels,
        referencePlane,
        subpelPlanes,
        subpelPlaneStride,
        candidateLaneSums,
        pitch,
        kernelWidth,
        kernelHeight,
        blockGridX,
        blockGridY,
        kernelStep,
        bestCandidateCost,
        sourceBlockIsFlat,
        localThreadId);
    if (localThreadId == 0) {
        vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] =
            degrain_motion_search_candidate_cost_to_saved_vector(finalizedBest);
    }
}

// -----------------------------------------------------------------------------------------
// 1 subgroup = 1 block で探索する版 (kernel_degrain_mv_search_sgblock)
//
// kernel_degrain_mv_search_parallel は1 work-group(256 work-item)で1 blockを担当し、候補評価・lane集約・
// 最良候補の選択を段ごとにbarrierで区切っている。1 blockあたりのSAD計算量は小さく(候補20程度 x 32x32画素)、
// 1 blockに16 HWスレッドを割り当てる割に、各段で動くlaneが少ない (初期候補は8グループ中3つだけ)。
// ここでは1 subgroupが1 blockを担当し、候補を逐次評価して、集約はsub_group_reduce_addだけで行う。
// work-group内の各subgroupは別々のblockを処理するため、work-groupのbarrierは使わない。
// Arc A310での実測 (1440x1080, blksize 32):
// - barrierを無くしただけ (4画素単位の読み出し) では、逆に遅くなった (level0 1.9ms -> 2.2ms)。
// - 16画素単位の読み出し + subgroup幅16の固定 + work-group 64で、level0 1.9ms -> 1.12ms、level1 0.81ms -> 0.54ms。
// - 行ループのunroll、複数候補をまとめて評価する形は、レジスタが溢れて遅くなったため採用していない。
//
// 出力はkernel_degrain_mv_search_parallelとビット一致させる。
// - 候補の順序、重複候補でのSAD再利用、コスト式は同じ。
// - 最良候補の選択: 元の実装は「右が厳密に優れる場合のみ置き換える」木構造の最小値選択で、
//   これは添字順の逐次走査で同じ関係(candidate_cost_prefers)を使った場合と同じ結果(最小のうち最も左)になる。
// - SADは整数の総和なので、画素のlaneへの割り当てや集約の順序を変えても一致する。
//   高速経路でない場合 (フレーム端など) は、元と同じaccumulate_luma_sad_laneをsadLaneごとに呼ぶ。
// - 参照窓のlocal cacheは値を変えない性能用の経路なので、ここではglobal参照のみを使う。
// -----------------------------------------------------------------------------------------
#if DEGRAIN_MOTION_SEARCH_SGBLOCK
#if DEGRAIN_MOTION_SEARCH_SGBLOCK == 2
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifndef DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE
#define DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE 128
#endif
// subgroup幅を固定できる場合 (cl_intel_required_subgroup_size) はその幅、できない場合は下限を8と見て、
// work-group内の最大block数ぶんのlocal memoryを確保する。
#ifdef DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG
#define DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS (DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE / DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG)
#else
#define DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS (DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE / 8)
#endif

#if DEGRAIN_PIXEL_BYTES == 1 && (DEGRAIN_BLK_SIZE % 16) == 0
#define DEGRAIN_MOTION_SEARCH_SGBLOCK_WIDE_LOAD 1
// 参照blockの左上を指すポインタを返す。高速経路 (参照がフレーム内に収まり、整数画素またはsubpelプレーンで読める) に
// 乗らない場合は0を返す。参照プレーンの選択と条件はaccumulate_luma_sad_laneと同じ。
static inline __global const uchar *degrain_motion_search_sgblock_fast_reference(
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int motionOffsetX,
    const int motionOffsetY) {
    const int referenceX = degrain_motion_search_ref_x(blockGridX, step, motionOffsetX);
    const int referenceY = degrain_motion_search_ref_y(blockGridY, step, motionOffsetY);
#if DEGRAIN_PEL == 2
    const int useSubpelPlanes = (subpelPlaneStride != 0);
    const int subpelPhase = (motionOffsetX & 1) + ((motionOffsetY & 1) << 1);
    __global const uchar *fastReferencePlane = useSubpelPlanes
        ? subpelPlanes + (size_t)subpelPhase * (size_t)subpelPlaneStride
        : referencePlane;
    const int useFastPath = (useSubpelPlanes || degrain_motion_search_ref_is_integer_pel(motionOffsetX, motionOffsetY))
        && referenceX >= 0 && referenceY >= 0 && referenceX + DEGRAIN_BLK_SIZE <= width && referenceY + DEGRAIN_BLK_SIZE <= height;
#else
    __global const uchar *fastReferencePlane = referencePlane;
    const int useFastPath =
#if DEGRAIN_PEL > 1
        degrain_motion_search_ref_is_integer_pel(motionOffsetX, motionOffsetY) &&
#endif
        referenceX >= 0 && referenceY >= 0 && referenceX + DEGRAIN_BLK_SIZE <= width && referenceY + DEGRAIN_BLK_SIZE <= height;
#endif
    return useFastPath ? fastReferencePlane + referenceY * pitch + referenceX : (__global const uchar *)0;
}

static inline uint degrain_motion_search_sad_u4_word(const uint a, const uint b) {
    // Intel IGCではabs_diff(uchar4, uchar4)がcmp/selを含む約44命令に展開されるが、
    // short4差分へのabs()はハードウェアの(abs)修飾子＋add3で10命令に畳み込まれる。
    const uchar4 va = as_uchar4(a);
    const uchar4 vb = as_uchar4(b);
    const ushort4 d = abs(convert_short4(va) - convert_short4(vb));
    return (uint)((ushort)(d.x + d.y) + (ushort)(d.z + d.w));
}

static inline uint degrain_motion_search_sgblock_sad_u4(const uint4 src4, const uint4 ref4) {
    // 4ワード分をushort4のまま合算してから水平集約することで、水平加算命令を削減する (最大値 4*255=1020 < 65535)。
    ushort4 acc = abs(convert_short4(as_uchar4(src4.x)) - convert_short4(as_uchar4(ref4.x)));
    acc += abs(convert_short4(as_uchar4(src4.y)) - convert_short4(as_uchar4(ref4.y)));
    acc += abs(convert_short4(as_uchar4(src4.z)) - convert_short4(as_uchar4(ref4.z)));
    acc += abs(convert_short4(as_uchar4(src4.w)) - convert_short4(as_uchar4(ref4.w)));
    return (uint)((ushort)(acc.x + acc.y) + (ushort)(acc.z + acc.w));
}

static inline uint4 degrain_motion_search_sgblock_shift_u4(const uint4 r0, const uint4 r1, const int byteOff) {
    uint4 w;
    uint tail;
    const int wordOff = byteOff >> 2;
    if (wordOff == 0) {
        w = r0;
        tail = r1.x;
    } else if (wordOff == 1) {
        w = (uint4)(r0.y, r0.z, r0.w, r1.x);
        tail = r1.y;
    } else if (wordOff == 2) {
        w = (uint4)(r0.z, r0.w, r1.x, r1.y);
        tail = r1.z;
    } else {
        w = (uint4)(r0.w, r1.x, r1.y, r1.z);
        tail = r1.w;
    }
    const int bitShift = (byteOff & 3) * 8;
    if (bitShift != 0) {
        const int rShift = 32 - bitShift;
        w = (uint4)(
            (w.x >> bitShift) | (w.y << rShift),
            (w.y >> bitShift) | (w.z << rShift),
            (w.z >> bitShift) | (w.w << rShift),
            (w.w >> bitShift) | (tail << rShift));
    }
    return w;
}
#else
#define DEGRAIN_MOTION_SEARCH_SGBLOCK_WIDE_LOAD 0
#endif

static inline uint degrain_motion_search_sgblock_sad(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int motionOffsetX,
    const int motionOffsetY,
    const int lane,
    const int subgroupSize) {
    uint sad = 0u;
#if DEGRAIN_MOTION_SEARCH_SGBLOCK_WIDE_LOAD
    // 高速経路では1 laneで16画素ずつ読む。4byte整列vload4(uint)＋シフト再構成と
    // short4差分abs()により、4分岐wordOff展開と命令数・メモリ転送量を大幅に削減する。
    // SADは整数和なので、画素の割り当てや行間の累積順序を変えても結果は同一。
    const int referenceX = degrain_motion_search_ref_x(blockGridX, step, motionOffsetX);
    __global const uchar *reference = degrain_motion_search_sgblock_fast_reference(
        referencePlane, subpelPlanes, subpelPlaneStride, pitch, width, height, blockGridX, blockGridY, step, motionOffsetX, motionOffsetY);
    const int loadsPerRow = DEGRAIN_BLK_SIZE / 16;
    if (reference && (subgroupSize % loadsPerRow) == 0) {
        const int rowsPerStep = subgroupSize / loadsPerRow;
        const int x = (lane % loadsPerRow) * 16;
        const int refX = referenceX + x;
        const int byteOff4 = refX & 3;
        const int alignedX4 = refX & ~3;
        const int needBytes4 = (byteOff4 == 0) ? 16 : 20;
        if (((pitch & 3) == 0) && ((subpelPlaneStride & 3) == 0) && (alignedX4 + needBytes4 <= pitch)) {
            __global const uchar *refRowBase = reference - referenceX + alignedX4;
            ushort4 sadVec = (ushort4)0;
            if (byteOff4 == 0) {
                for (int y = lane / loadsPerRow; y < DEGRAIN_BLK_SIZE; y += rowsPerStep) {
                    const uint4 src4 = *(const __local uint4 *)((__local const uchar *)sourceBlockPixels + y * DEGRAIN_BLK_SIZE + x);
                    const uint4 ref4 = vload4(0, (const __global uint *)(refRowBase + y * pitch));
                    sadVec += abs(convert_short4(as_uchar4(src4.x)) - convert_short4(as_uchar4(ref4.x)));
                    sadVec += abs(convert_short4(as_uchar4(src4.y)) - convert_short4(as_uchar4(ref4.y)));
                    sadVec += abs(convert_short4(as_uchar4(src4.z)) - convert_short4(as_uchar4(ref4.z)));
                    sadVec += abs(convert_short4(as_uchar4(src4.w)) - convert_short4(as_uchar4(ref4.w)));
                }
            } else {
                const uint bitShift = (uint)(byteOff4 * 8);
                const uint rShift = 32u - bitShift;
                for (int y = lane / loadsPerRow; y < DEGRAIN_BLK_SIZE; y += rowsPerStep) {
                    const uint4 src4 = *(const __local uint4 *)((__local const uchar *)sourceBlockPixels + y * DEGRAIN_BLK_SIZE + x);
                    const __global uint *pRef = (const __global uint *)(refRowBase + y * pitch);
                    const uint4 r0 = vload4(0, pRef);
                    const uint tail = pRef[4];
                    const uint4 ref4 = (uint4)(
                        (r0.x >> bitShift) | (r0.y << rShift),
                        (r0.y >> bitShift) | (r0.z << rShift),
                        (r0.z >> bitShift) | (r0.w << rShift),
                        (r0.w >> bitShift) | (tail << rShift));
                    sadVec += abs(convert_short4(as_uchar4(src4.x)) - convert_short4(as_uchar4(ref4.x)));
                    sadVec += abs(convert_short4(as_uchar4(src4.y)) - convert_short4(as_uchar4(ref4.y)));
                    sadVec += abs(convert_short4(as_uchar4(src4.z)) - convert_short4(as_uchar4(ref4.z)));
                    sadVec += abs(convert_short4(as_uchar4(src4.w)) - convert_short4(as_uchar4(ref4.w)));
                }
            }
            sad = (uint)((ushort)(sadVec.x + sadVec.y) + (ushort)(sadVec.z + sadVec.w));
        } else {
            __attribute__((opencl_unroll_hint(1)))
            for (int y = lane / loadsPerRow; y < DEGRAIN_BLK_SIZE; y += rowsPerStep) {
                const uint4 src4 = *(const __local uint4 *)((__local const uchar *)sourceBlockPixels + y * DEGRAIN_BLK_SIZE + x);
                const uint4 ref4 = as_uint4(vload16(0, reference + y * pitch + x));
                sad += degrain_motion_search_sgblock_sad_u4(src4, ref4);
            }
        }
        return sub_group_reduce_add(sad);
    }
#endif
    __attribute__((opencl_unroll_hint(1)))
    for (int sadLane = lane; sadLane < DEGRAIN_BLK_SIZE; sadLane += subgroupSize) {
        sad += degrain_motion_search_accumulate_luma_sad_lane(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, width, height,
            blockGridX, blockGridY, step, motionOffsetX, motionOffsetY, sadLane);
    }
    return sub_group_reduce_add(sad);
}

// candidate_cost_prefersで添字順に最小を選ぶ (select_lowest_candidate_costと同じ結果)。
static inline degrain_motion_search_candidate_cost_t degrain_motion_search_sgblock_select_lowest(
    const degrain_motion_search_candidate_cost_t *candidateCosts) {
    degrain_motion_search_candidate_cost_t best = candidateCosts[0];
    for (int i = 1; i < DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS; i++) {
        if (degrain_motion_search_candidate_cost_prefers(candidateCosts[i], best)) {
            best = candidateCosts[i];
        }
    }
    return best;
}

#if DEGRAIN_MOTION_SEARCH_SGBLOCK == 2 && DEGRAIN_MOTION_SEARCH_SGBLOCK_WIDE_LOAD && DEGRAIN_PEL <= 1 && DEGRAIN_BLK_SIZE == 32
static inline uint4 degrain_motion_search_sgblock_shfl_xor_u4(const uint4 v, const uint mask) {
    return (uint4)(
        intel_sub_group_shuffle_xor(v.x, mask),
        intel_sub_group_shuffle_xor(v.y, mask),
        intel_sub_group_shuffle_xor(v.z, mask),
        intel_sub_group_shuffle_xor(v.w, mask));
}

static inline uint4 degrain_motion_search_sgblock_shift_r1(const uint4 w, const uint tail) {
    return (uint4)(
        (w.x >> 8) | (w.y << 24),
        (w.y >> 8) | (w.z << 24),
        (w.z >> 8) | (w.w << 24),
        (w.w >> 8) | (tail << 24));
}

static inline uint4 degrain_motion_search_sgblock_shift_r2(const uint4 w, const uint tail) {
    return (uint4)(
        (w.x >> 16) | (w.y << 16),
        (w.y >> 16) | (w.z << 16),
        (w.z >> 16) | (w.w << 16),
        (w.w >> 16) | (tail << 16));
}

static inline uint4 degrain_motion_search_sgblock_shift_r3(const uint4 w, const uint tail) {
    return (uint4)(
        (w.x >> 24) | (w.y << 8),
        (w.y >> 24) | (w.z << 8),
        (w.z >> 24) | (w.w << 8),
        (w.w >> 24) | (tail << 8));
}

// 1行分の参照画素(half==0は+0..+19, half==1は+16..+35の計20byte)を
// 4byte整列ロード(計40byte)＋subgroup shuffleで取得する。wordOff分岐を排除し命令数を大幅削減。
static inline void degrain_motion_search_sgblock_load_ref20(
    const __global uchar *refRowAligned4,
    const uint bitShift,
    const uint rShift,
    const int laneHalf,
    uint4 *outW,
    uint *outTail) {
    const __global uint *p4 = (const __global uint *)refRowAligned4;
    const uint4 r0 = vload4(0, p4 + laneHalf * 4);
    uint2 r1 = (uint2)(
        intel_sub_group_shuffle_xor(r0.x, 1u),
        intel_sub_group_shuffle_xor(r0.y, 1u));
    if (laneHalf != 0) {
        r1 = vload2(0, p4 + 8);
    }
    if (bitShift == 0u) {
        *outW = r0;
        *outTail = r1.x;
    } else {
        *outW = (uint4)(
            (r0.x >> bitShift) | (r0.y << rShift),
            (r0.y >> bitShift) | (r0.z << rShift),
            (r0.z >> bitShift) | (r0.w << rShift),
            (r0.w >> bitShift) | (r1.x << rShift));
        *outTail = (r1.x >> bitShift) | (r1.y << rShift);
    }
}

static inline degrain_motion_search_candidate_cost_t degrain_motion_search_sgblock_refine_fused(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __local const degrain_motion_search_search_context_t *context,
    degrain_motion_search_candidate_cost_t best,
    const int offsetCount,
    const int pitch,
    const int refBaseX,
    const int refBaseY,
    const int lane) {
    const int baseX = best.pos_x;
    const int baseY = best.pos_y;
    const uint mw = (uint)max(context->motionCostWeight, 0);
    const uint costA = (uint)(((ulong)mw * (ulong)((offsetCount == 6) ? 5 : 2) + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);
    const uint costB = (uint)(((ulong)mw * (ulong)((offsetCount == 6) ? 4 : 1) + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);

    uint validMask = 0u;
    for (int i = 0; i < offsetCount; i++) {
        const int2 off = (offsetCount == 6) ? degrain_motion_search_refine_wide6_offset(i) : degrain_motion_search_refine_square_offset(i);
        const int mx = baseX + off.x;
        const int my = baseY + off.y;
        const uint mc = (offsetCount == 6)
            ? ((i == 2 || i == 3) ? costB : costA)
            : ((i == 0 || i == 2 || i == 5 || i == 7) ? costA : costB);
        if (degrain_motion_search_motion_inside_search_window(mx, my, context) && mc < best.score_primary) {
            validMask |= (1u << i);
        }
    }
    if (validMask == 0u) {
        return best;
    }

    const int laneHalf = lane & 1;
    const int x = laneHalf * 16;
    const int y0 = (lane >> 1) * 4;
    const int radius = (offsetCount == 6) ? 2 : 1;
    const int rowAlignedX4 = (refBaseX - radius) & ~3;
    const uint bitShift = (uint)(((refBaseX - radius) & 3) * 8);
    const uint rShift = 32u - bitShift;
    const __global uchar *refBaseAligned = referencePlane + rowAlignedX4;
    const __local uchar *srcBase = (__local const uchar *)sourceBlockPixels + x;

    uint sadAcc[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };

    if (offsetCount == 6) {
        // hex6: offsets (-1,-2),(+1,-2),(-2,0),(+2,0),(-1,+2),(+1,+2)
        // 参照行 ry = refBaseY + y0 - 2 .. refBaseY + y0 + 5 の8行を1回ずつ読み全6候補を同時集計。
        // 全lane一様な分岐とL1キャッシュ再利用を保つためkループ形式を維持する。
        __attribute__((opencl_unroll_hint(1)))
        for (int k = 0; k < 8; k++) {
            const int ry = refBaseY + y0 - 2 + k;
            uint4 w;
            uint tail;
            degrain_motion_search_sgblock_load_ref20(refBaseAligned + ry * pitch, bitShift, rShift, laneHalf, &w, &tail);
            const uint4 rM1 = degrain_motion_search_sgblock_shift_r1(w, tail);
            const uint4 rP1 = degrain_motion_search_sgblock_shift_r3(w, tail);
            if (k < 4) {
                const uint4 s = *(const __local uint4 *)(srcBase + (y0 + k) * 32);
                sadAcc[0] += degrain_motion_search_sgblock_sad_u4(s, rM1);
                sadAcc[1] += degrain_motion_search_sgblock_sad_u4(s, rP1);
            }
            if (k >= 4) {
                const uint4 s = *(const __local uint4 *)(srcBase + (y0 + k - 4) * 32);
                sadAcc[4] += degrain_motion_search_sgblock_sad_u4(s, rM1);
                sadAcc[5] += degrain_motion_search_sgblock_sad_u4(s, rP1);
            }
            if (k >= 2 && k < 6) {
                const uint4 s = *(const __local uint4 *)(srcBase + (y0 + k - 2) * 32);
                const uint4 rP2 = (uint4)(w.y, w.z, w.w, tail);
                sadAcc[2] += degrain_motion_search_sgblock_sad_u4(s, w);
                sadAcc[3] += degrain_motion_search_sgblock_sad_u4(s, rP2);
            }
        }
    } else {
        // square8: 3x3周囲8点。参照行 ry = refBaseY + y0 - 1 .. refBaseY + y0 + 4 の6行を1回ずつ読み全8候補を同時集計。
        __attribute__((opencl_unroll_hint(1)))
        for (int k = 0; k < 6; k++) {
            const int ry = refBaseY + y0 - 1 + k;
            uint4 w;
            uint tail;
            degrain_motion_search_sgblock_load_ref20(refBaseAligned + ry * pitch, bitShift, rShift, laneHalf, &w, &tail);
            const uint4 r0 = degrain_motion_search_sgblock_shift_r1(w, tail);
            const uint4 rP1 = degrain_motion_search_sgblock_shift_r2(w, tail);
            if (k < 4) {
                const uint4 s = *(const __local uint4 *)(srcBase + (y0 + k) * 32);
                sadAcc[0] += degrain_motion_search_sgblock_sad_u4(s, w);
                sadAcc[1] += degrain_motion_search_sgblock_sad_u4(s, r0);
                sadAcc[2] += degrain_motion_search_sgblock_sad_u4(s, rP1);
            }
            if (k >= 1 && k < 5) {
                const uint4 s = *(const __local uint4 *)(srcBase + (y0 + k - 1) * 32);
                sadAcc[3] += degrain_motion_search_sgblock_sad_u4(s, w);
                sadAcc[4] += degrain_motion_search_sgblock_sad_u4(s, rP1);
            }
            if (k >= 2) {
                const uint4 s = *(const __local uint4 *)(srcBase + (y0 + k - 2) * 32);
                sadAcc[5] += degrain_motion_search_sgblock_sad_u4(s, w);
                sadAcc[6] += degrain_motion_search_sgblock_sad_u4(s, r0);
                sadAcc[7] += degrain_motion_search_sgblock_sad_u4(s, rP1);
            }
        }
    }

    degrain_motion_search_candidate_cost_t lowest = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    for (int i = 0; i < offsetCount; i++) {
        const uint totalSad = sub_group_reduce_add(sadAcc[i]);
        if ((validMask & (1u << i)) == 0u) {
            continue;
        }
        const int2 off = (offsetCount == 6) ? degrain_motion_search_refine_wide6_offset(i) : degrain_motion_search_refine_square_offset(i);
        const uint mc = (offsetCount == 6)
            ? ((i == 2 || i == 3) ? costB : costA)
            : ((i == 0 || i == 2 || i == 5 || i == 7) ? costA : costB);
        const degrain_motion_search_candidate_cost_t cand = degrain_motion_search_make_candidate_cost(
            baseX + off.x, baseY + off.y, totalSad,
            mc + totalSad + degrain_motion_search_scaled_sad_penalty(totalSad, DEGRAIN_NEW_CANDIDATE_COST_SCALE * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE));
        if (degrain_motion_search_candidate_cost_prefers(cand, lowest)) {
            lowest = cand;
        }
    }
    return degrain_motion_search_candidate_cost_prefers(lowest, best) ? lowest : best;
}
#endif

// wide6 (offsetCount=6) / square8 (offsetCount=8) のrefineを1回行う。
// refine_prepare_offset_candidate + refine_evaluate_candidates と同じ判定・コスト式。
static inline degrain_motion_search_candidate_cost_t degrain_motion_search_sgblock_refine(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __local const degrain_motion_search_search_context_t *context,
    degrain_motion_search_candidate_cost_t best,
    const int offsetCount,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int lane,
    const int subgroupSize) {
#if DEGRAIN_MOTION_SEARCH_SGBLOCK == 2 && DEGRAIN_MOTION_SEARCH_SGBLOCK_WIDE_LOAD && DEGRAIN_PEL <= 1 && DEGRAIN_BLK_SIZE == 32
    {
        const int radius = (offsetCount == 6) ? 2 : 1;
        const int refBaseX = degrain_motion_search_ref_x(blockGridX, step, (int)best.pos_x);
        const int refBaseY = degrain_motion_search_ref_y(blockGridY, step, (int)best.pos_y);
        const int rowAlignedX4 = (refBaseX - radius) & ~3;
        if (subgroupSize == 16 && ((pitch & 3) == 0)
            && refBaseX >= radius && refBaseY >= radius
            && refBaseX + 32 + radius <= width && refBaseY + 32 + radius <= height
            && rowAlignedX4 + 40 <= pitch) {
            return degrain_motion_search_sgblock_refine_fused(
                sourceBlockPixels, referencePlane, context, best, offsetCount, pitch, refBaseX, refBaseY, lane);
        }
    }
#endif
    degrain_motion_search_candidate_cost_t candidateCosts[DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS];
    const int baseX = best.pos_x;
    const int baseY = best.pos_y;
    // コールドな端ブロック用フォールバックの完全展開を抑止し、命令キャッシュ溢れ(15K命令→~2K命令)を防ぐ。
    __attribute__((opencl_unroll_hint(1)))
    for (int i = 0; i < DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS; i++) {
        candidateCosts[i] = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
        if (i >= offsetCount) {
            continue;
        }
        const int2 offset = (offsetCount == 6) ? degrain_motion_search_refine_wide6_offset(i) : degrain_motion_search_refine_square_offset(i);
        const int motionOffsetX = baseX + offset.x;
        const int motionOffsetY = baseY + offset.y;
        const degrain_motion_search_candidate_t candidate = degrain_motion_search_make_candidate(motionOffsetX, motionOffsetY, 0u, 0u);
        const uint motionCost = degrain_motion_search_calc_motion_cost(candidate, baseX, baseY, context);
        // refine_prepare_offset_candidateと同じ条件で、評価する候補を決める。
        if (!degrain_motion_search_motion_inside_search_window(motionOffsetX, motionOffsetY, context) || motionCost >= best.score_primary) {
            continue;
        }
        // 候補をまとめて評価する形 (候補ごとの参照ポインタを配列に持つ) も試したが、レジスタが溢れて遅くなったため、1候補ずつ評価する。
        const uint sad = degrain_motion_search_sgblock_sad(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, width, height,
            blockGridX, blockGridY, step, motionOffsetX, motionOffsetY, lane, subgroupSize);
        candidateCosts[i].pos_x = (short)motionOffsetX;
        candidateCosts[i].pos_y = (short)motionOffsetY;
        candidateCosts[i].sad_metric = sad;
        candidateCosts[i].score_primary = motionCost + sad
            + degrain_motion_search_scaled_sad_penalty(sad, DEGRAIN_NEW_CANDIDATE_COST_SCALE * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE);
    }
    const degrain_motion_search_candidate_cost_t lowest = degrain_motion_search_sgblock_select_lowest(candidateCosts);
    return degrain_motion_search_candidate_cost_prefers(lowest, best) ? lowest : best;
}

// finalize_candidate_cost_parallel と同じ。分散・SADはいずれも整数の総和なので集約順序に依らない。
static inline int degrain_motion_search_sgblock_flat(
    __local const TypePixel *sourceBlockPixels, const int lane, const int subgroupSize) {
    const int count = DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE;
#if DEGRAIN_PIXEL_BYTES == 1 && DEGRAIN_BLK_SIZE <= 32 && (DEGRAIN_BLK_SIZE % 16) == 0
    // 8bitかつcount<=1024ならsum<=261120、sumSq<=66585600となり32bit uintに収まる。
    // 64bit ulong演算と1byteずつのSLM読込を避け、16byte単位の整列読込＋32bit集約にする。
    uint partialSum = 0u;
    uint partialSumSq = 0u;
    const int count16 = count >> 4;
    const __local uint4 *src16 = (const __local uint4 *)sourceBlockPixels;
    for (int i = lane; i < count16; i += subgroupSize) {
        const uchar16 v = as_uchar16(src16[i]);
        const ushort8 lo = convert_ushort8(v.lo);
        const ushort8 hi = convert_ushort8(v.hi);
        const ushort8 s8 = lo + hi;
        const ushort4 s4 = s8.lo + s8.hi;
        const ushort2 s2 = s4.lo + s4.hi;
        partialSum += (uint)s2.x + (uint)s2.y;
        const uint4 sqLo = convert_uint4(lo.lo * lo.lo) + convert_uint4(lo.hi * lo.hi);
        const uint4 sqHi = convert_uint4(hi.lo * hi.lo) + convert_uint4(hi.hi * hi.hi);
        const uint4 sq4 = sqLo + sqHi;
        partialSumSq += (sq4.x + sq4.y) + (sq4.z + sq4.w);
    }
    const long sum = (long)sub_group_reduce_add(partialSum);
    const long sumSq = (long)sub_group_reduce_add(partialSumSq);
#else
    ulong partialSum = 0;
    ulong partialSumSq = 0;
    for (int i = lane; i < count; i += subgroupSize) {
        const ulong value = (ulong)sourceBlockPixels[i];
        partialSum += value;
        partialSumSq += value * value;
    }
    const long sum = (long)sub_group_reduce_add(partialSum);
    const long sumSq = (long)sub_group_reduce_add(partialSumSq);
#endif
    const long mean = sum / count;
    const long varianceNumer = sumSq - mean * sum;
    const uint variance = (varianceNumer <= 0) ? 0u : (uint)(varianceNumer / count);
    return variance == 0u;
}

static inline degrain_motion_search_candidate_cost_t degrain_motion_search_sgblock_finalize(
    __local const TypePixel *sourceBlockPixels,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    degrain_motion_search_candidate_cost_t best,
    const int lane,
    const int subgroupSize) {
    best.score_primary = best.sad_metric;
    const int isFlat = degrain_motion_search_sgblock_flat(sourceBlockPixels, lane, subgroupSize);
    if (isFlat) {
        const uint sadZero = degrain_motion_search_sgblock_sad(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, width, height,
            blockGridX, blockGridY, step, 0, 0, lane, subgroupSize);
        best.pos_x = 0;
        best.pos_y = 0;
        best.sad_metric = sadZero;
        best.score_primary = sadZero;
    }
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
    if (isFlat) {
        best.score_primary |= DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
    }
#endif
    return best;
}

#if DEGRAIN_MOTION_SEARCH_SGBLOCK == 2 && DEGRAIN_MOTION_SEARCH_SGBLOCK_WIDE_LOAD && DEGRAIN_PEL <= 1 && DEGRAIN_BLK_SIZE == 32 && defined(DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG) && DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG == 16
// 32x32(1024B)の8bitブロックをSIMD16で処理する際、1レーンあたり4行x16B(uint4 x 4本=64B)を
// レジスタへ直接保持し、SLM 4KBとbarrier、およびループ内SLMロードをすべて排除して占有率を引き上げる。
#define DEGRAIN_MOTION_SEARCH_SGBLOCK_REG_SRC 1
#ifndef DEGRAIN_MOTION_SEARCH_SGBLOCK_COMPACT_REFINE
#define DEGRAIN_MOTION_SEARCH_SGBLOCK_COMPACT_REFINE 0
#endif

static inline void degrain_motion_search_sgblock_load_src_reg(
    __global const uchar *sourcePlane,
    const int pitch,
    const int width,
    const int height,
    const int sourceBaseX,
    const int sourceBaseY,
    const int lane,
    uint4 *s0, uint4 *s1, uint4 *s2, uint4 *s3) {
    const int x = (lane & 1) * 16;
    const int y0 = (lane >> 1) * 4;
    if (sourceBaseX + 32 <= width && sourceBaseY + 32 <= height) {
        const __global uchar *src = sourcePlane + (sourceBaseY + y0) * pitch + sourceBaseX + x;
        if (((sourceBaseX | pitch) & 15) == 0) {
            *s0 = *(const __global uint4 *)(src + 0 * pitch);
            *s1 = *(const __global uint4 *)(src + 1 * pitch);
            *s2 = *(const __global uint4 *)(src + 2 * pitch);
            *s3 = *(const __global uint4 *)(src + 3 * pitch);
        } else {
            *s0 = as_uint4(vload16(0, src + 0 * pitch));
            *s1 = as_uint4(vload16(0, src + 1 * pitch));
            *s2 = as_uint4(vload16(0, src + 2 * pitch));
            *s3 = as_uint4(vload16(0, src + 3 * pitch));
        }
        return;
    }
    uint4 rows[4];
    __attribute__((opencl_unroll_hint(1)))
    for (int r = 0; r < 4; r++) {
        uchar tmp[16];
        for (int dx = 0; dx < 16; dx++) {
            tmp[dx] = (uchar)degrain_pixel_load(sourcePlane, pitch, width, height, sourceBaseX + x + dx, sourceBaseY + y0 + r);
        }
        rows[r] = as_uint4((uchar16)(
            tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7],
            tmp[8], tmp[9], tmp[10], tmp[11], tmp[12], tmp[13], tmp[14], tmp[15]));
    }
    *s0 = rows[0]; *s1 = rows[1]; *s2 = rows[2]; *s3 = rows[3];
}

static inline void degrain_motion_search_sgblock_accum_flat_u4(const uint4 v4, uint *partialSum, uint *partialSumSq) {
    const uchar16 v = as_uchar16(v4);
    const ushort8 lo = convert_ushort8(v.lo);
    const ushort8 hi = convert_ushort8(v.hi);
    const ushort8 s8 = lo + hi;
    const ushort4 s4 = s8.lo + s8.hi;
    const ushort2 s2 = s4.lo + s4.hi;
    *partialSum += (uint)s2.x + (uint)s2.y;
    const uint4 sqLo = convert_uint4(lo.lo * lo.lo) + convert_uint4(lo.hi * lo.hi);
    const uint4 sqHi = convert_uint4(hi.lo * hi.lo) + convert_uint4(hi.hi * hi.hi);
    const uint4 sq4 = sqLo + sqHi;
    *partialSumSq += (sq4.x + sq4.y) + (sq4.z + sq4.w);
}

static inline int degrain_motion_search_sgblock_flat_reg(const uint4 s0, const uint4 s1, const uint4 s2, const uint4 s3) {
    uint partialSum = 0u;
    uint partialSumSq = 0u;
    degrain_motion_search_sgblock_accum_flat_u4(s0, &partialSum, &partialSumSq);
    degrain_motion_search_sgblock_accum_flat_u4(s1, &partialSum, &partialSumSq);
    degrain_motion_search_sgblock_accum_flat_u4(s2, &partialSum, &partialSumSq);
    degrain_motion_search_sgblock_accum_flat_u4(s3, &partialSum, &partialSumSq);
    const long sum = (long)sub_group_reduce_add(partialSum);
    const long sumSq = (long)sub_group_reduce_add(partialSumSq);
    const long mean = sum >> 10;
    const long varianceNumer = sumSq - mean * sum;
    const uint variance = (varianceNumer <= 0) ? 0u : (uint)(varianceNumer >> 10);
    return variance == 0u;
}

static inline void degrain_motion_search_sgblock_sad_accum_u4(ushort4 *sadVec, const uint4 src4, const uint4 ref4) {
    *sadVec += abs(convert_short4(as_uchar4(src4.x)) - convert_short4(as_uchar4(ref4.x)));
    *sadVec += abs(convert_short4(as_uchar4(src4.y)) - convert_short4(as_uchar4(ref4.y)));
    *sadVec += abs(convert_short4(as_uchar4(src4.z)) - convert_short4(as_uchar4(ref4.z)));
    *sadVec += abs(convert_short4(as_uchar4(src4.w)) - convert_short4(as_uchar4(ref4.w)));
}

static inline uint degrain_motion_search_sgblock_sad_mirror_row(
    const uint4 src4,
    __global const uchar *referencePlane,
    const int pitch,
    const int width,
    const int height,
    const int refX,
    const int refY) {
    const int ry = degrain_mirror_coord(refY, height);
    __global const uchar *row = referencePlane + ry * pitch;
    const uint words[4] = { src4.x, src4.y, src4.z, src4.w };
    uint sad = 0u;
    __attribute__((opencl_unroll_hint(1)))
    for (int w = 0; w < 4; w++) {
        const uchar4 sv = as_uchar4(words[w]);
        const int bx = refX + w * 4;
        sad += (uint)abs((int)sv.x - (int)row[degrain_mirror_coord(bx + 0, width)]);
        sad += (uint)abs((int)sv.y - (int)row[degrain_mirror_coord(bx + 1, width)]);
        sad += (uint)abs((int)sv.z - (int)row[degrain_mirror_coord(bx + 2, width)]);
        sad += (uint)abs((int)sv.w - (int)row[degrain_mirror_coord(bx + 3, width)]);
    }
    return sad;
}

static inline uint degrain_motion_search_sgblock_sad_reg(
    const uint4 s0, const uint4 s1, const uint4 s2, const uint4 s3,
    __global const uchar *referencePlane,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int motionOffsetX,
    const int motionOffsetY,
    const int lane) {
    const int referenceX = degrain_motion_search_ref_x(blockGridX, step, motionOffsetX);
    const int referenceY = degrain_motion_search_ref_y(blockGridY, step, motionOffsetY);
    const int x = (lane & 1) * 16;
    const int y0 = (lane >> 1) * 4;
    const int refX = referenceX + x;
    if (referenceX >= 0 && referenceX + 32 <= width) {
        const int yInterior = (referenceY >= 0 && referenceY + 32 <= height);
        const int ry0 = yInterior ? (referenceY + y0 + 0) : degrain_mirror_coord(referenceY + y0 + 0, height);
        const int ry1 = yInterior ? (referenceY + y0 + 1) : degrain_mirror_coord(referenceY + y0 + 1, height);
        const int ry2 = yInterior ? (referenceY + y0 + 2) : degrain_mirror_coord(referenceY + y0 + 2, height);
        const int ry3 = yInterior ? (referenceY + y0 + 3) : degrain_mirror_coord(referenceY + y0 + 3, height);
        const int byteOff4 = refX & 3;
        const int alignedX4 = refX & ~3;
        const int needBytes4 = (byteOff4 == 0) ? 16 : 20;
        if (((pitch & 3) == 0) && (alignedX4 + needBytes4 <= pitch)) {
            __global const uchar *refColBase = referencePlane + alignedX4;
            ushort4 sadVec = (ushort4)0;
            if (byteOff4 == 0) {
                degrain_motion_search_sgblock_sad_accum_u4(&sadVec, s0, vload4(0, (const __global uint *)(refColBase + ry0 * pitch)));
                degrain_motion_search_sgblock_sad_accum_u4(&sadVec, s1, vload4(0, (const __global uint *)(refColBase + ry1 * pitch)));
                degrain_motion_search_sgblock_sad_accum_u4(&sadVec, s2, vload4(0, (const __global uint *)(refColBase + ry2 * pitch)));
                degrain_motion_search_sgblock_sad_accum_u4(&sadVec, s3, vload4(0, (const __global uint *)(refColBase + ry3 * pitch)));
            } else {
                const uint bitShift = (uint)(byteOff4 * 8);
                const uint rShift = 32u - bitShift;
                #define DEGRAIN_LOAD_SHIFT_ACCUM(SRC_V, RY_VAL) do { \
                    const __global uint *_p = (const __global uint *)(refColBase + (RY_VAL) * pitch); \
                    const uint4 _r0 = vload4(0, _p); \
                    const uint _tail = _p[4]; \
                    const uint4 _ref4 = (uint4)( \
                        (_r0.x >> bitShift) | (_r0.y << rShift), \
                        (_r0.y >> bitShift) | (_r0.z << rShift), \
                        (_r0.z >> bitShift) | (_r0.w << rShift), \
                        (_r0.w >> bitShift) | (_tail << rShift)); \
                    degrain_motion_search_sgblock_sad_accum_u4(&sadVec, (SRC_V), _ref4); \
                } while (0)
                DEGRAIN_LOAD_SHIFT_ACCUM(s0, ry0);
                DEGRAIN_LOAD_SHIFT_ACCUM(s1, ry1);
                DEGRAIN_LOAD_SHIFT_ACCUM(s2, ry2);
                DEGRAIN_LOAD_SHIFT_ACCUM(s3, ry3);
                #undef DEGRAIN_LOAD_SHIFT_ACCUM
            }
            const uint sad = (uint)((ushort)(sadVec.x + sadVec.y) + (ushort)(sadVec.z + sadVec.w));
            return sub_group_reduce_add(sad);
        }
        __global const uchar *refCol = referencePlane + refX;
        uint sad = degrain_motion_search_sgblock_sad_u4(s0, as_uint4(vload16(0, refCol + ry0 * pitch)));
        sad += degrain_motion_search_sgblock_sad_u4(s1, as_uint4(vload16(0, refCol + ry1 * pitch)));
        sad += degrain_motion_search_sgblock_sad_u4(s2, as_uint4(vload16(0, refCol + ry2 * pitch)));
        sad += degrain_motion_search_sgblock_sad_u4(s3, as_uint4(vload16(0, refCol + ry3 * pitch)));
        return sub_group_reduce_add(sad);
    }
    uint sad = 0u;
    sad += degrain_motion_search_sgblock_sad_mirror_row(s0, referencePlane, pitch, width, height, refX, referenceY + y0 + 0);
    sad += degrain_motion_search_sgblock_sad_mirror_row(s1, referencePlane, pitch, width, height, refX, referenceY + y0 + 1);
    sad += degrain_motion_search_sgblock_sad_mirror_row(s2, referencePlane, pitch, width, height, refX, referenceY + y0 + 2);
    sad += degrain_motion_search_sgblock_sad_mirror_row(s3, referencePlane, pitch, width, height, refX, referenceY + y0 + 3);
    return sub_group_reduce_add(sad);
}

// 参照1行(18〜20バイト)を一度だけ負のshortへ展開して水平シフト版間で共有する。
// これによりshift_r1/r2/r3のビットシフト命令群と重複するmov(:ub->-:w)変換を排除する。
static inline uint degrain_motion_search_sgblock_sad_u4_nr(
    const uint4 src4,
    const short4 n0, const short4 n1, const short4 n2, const short4 n3) {
    ushort4 acc = abs(convert_short4(as_uchar4(src4.x)) + n0);
    acc += abs(convert_short4(as_uchar4(src4.y)) + n1);
    acc += abs(convert_short4(as_uchar4(src4.z)) + n2);
    acc += abs(convert_short4(as_uchar4(src4.w)) + n3);
    return (uint)((ushort)(acc.x + acc.y) + (ushort)(acc.z + acc.w));
}

// 左右端ブロック向けフォールバック: 行ry(ミラー済)の連続20バイトをXミラーで読み込みuint4+tailへパックする。
// コールドパス展開抑止で命令サイズを抑えつつ、private配列を使わずスカラー変数へ詰めてspillも防ぐ。
static inline void degrain_motion_search_sgblock_load_ref20_mirror(
    const __global uchar *refRow,
    const int width,
    const int startX,
    uint4 *outW,
    uint *outTail) {
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u;
    __attribute__((opencl_unroll_hint(1)))
    for (int i = 0; i < 5; i++) {
        const int bx = startX + i * 4;
        const uint v = as_uint((uchar4)(
            refRow[degrain_mirror_coord(bx + 0, width)],
            refRow[degrain_mirror_coord(bx + 1, width)],
            refRow[degrain_mirror_coord(bx + 2, width)],
            refRow[degrain_mirror_coord(bx + 3, width)]));
        if (i == 0) w0 = v;
        else if (i == 1) w1 = v;
        else if (i == 2) w2 = v;
        else if (i == 3) w3 = v;
        else w4 = v;
    }
    *outW = (uint4)(w0, w1, w2, w3);
    *outTail = w4;
}

static inline degrain_motion_search_candidate_cost_t degrain_motion_search_sgblock_refine_fused_reg(
    const uint4 s0, const uint4 s1, const uint4 s2, const uint4 s3,
    __global const uchar *referencePlane,
    __local const degrain_motion_search_search_context_t *context,
    degrain_motion_search_candidate_cost_t best,
    const int offsetCount,
    const int pitch,
    const int width,
    const int height,
    const int refBaseX,
    const int refBaseY,
    const int lane) {
    const int baseX = best.pos_x;
    const int baseY = best.pos_y;
    const uint mw = (uint)max(context->motionCostWeight, 0);
    const uint costA = (uint)(((ulong)mw * (ulong)((offsetCount == 6) ? 5 : 2) + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);
    const uint costB = (uint)(((ulong)mw * (ulong)((offsetCount == 6) ? 4 : 1) + DEGRAIN_MOTION_SEARCH_COST_ROUND) >> DEGRAIN_MOTION_SEARCH_COST_SHIFT);

    uint validMask = 0u;
    for (int i = 0; i < offsetCount; i++) {
        const int2 off = (offsetCount == 6) ? degrain_motion_search_refine_wide6_offset(i) : degrain_motion_search_refine_square_offset(i);
        const int mx = baseX + off.x;
        const int my = baseY + off.y;
        const uint mc = (offsetCount == 6)
            ? ((i == 2 || i == 3) ? costB : costA)
            : ((i == 0 || i == 2 || i == 5 || i == 7) ? costA : costB);
        if (degrain_motion_search_motion_inside_search_window(mx, my, context) && mc < best.score_primary) {
            validMask |= (1u << i);
        }
    }
    if (validMask == 0u) {
        return best;
    }

    const int laneHalf = lane & 1;
    const int y0 = (lane >> 1) * 4;
    const int radius = (offsetCount == 6) ? 2 : 1;
    const int rowAlignedX4 = (refBaseX - radius) & ~3;
    const int xInterior = ((pitch & 3) == 0)
        && (refBaseX >= radius) && (refBaseX + 32 + radius <= width)
        && (rowAlignedX4 + 40 <= pitch);
    const int yInterior = (refBaseY >= radius) && (refBaseY + 32 + radius <= height);
    const uint bitShift = (uint)(((refBaseX - radius) & 3) * 8);
    const uint rShift = 32u - bitShift;
    const __global uchar *refBaseAligned = referencePlane + rowAlignedX4;
    const int mirrorStartX = refBaseX - radius + laneHalf * 16;

    uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
#if DEGRAIN_MOTION_SEARCH_SGBLOCK_COMPACT_REFINE
    // Gen9等(128GRF環境)ではshort4の事前展開(c0..e3)が大幅なレジスタスピル(約5KB)を誘発するため、
    // uint4シフト＋sad_u4形式でライブレジスタを半減させてスピルを抑える。
    if (offsetCount == 6) {
        __attribute__((opencl_unroll_hint(1)))
        for (int k = 0; k < 8; k++) {
            const int rawY = refBaseY + y0 - 2 + k;
            const int ry = yInterior ? rawY : degrain_mirror_coord(rawY, height);
            uint4 w;
            uint tail;
            if (xInterior) {
                degrain_motion_search_sgblock_load_ref20(refBaseAligned + ry * pitch, bitShift, rShift, laneHalf, &w, &tail);
            } else {
                degrain_motion_search_sgblock_load_ref20_mirror(referencePlane + ry * pitch, width, mirrorStartX, &w, &tail);
            }
            const uint4 rM1 = degrain_motion_search_sgblock_shift_r1(w, tail);
            const uint4 rP1 = degrain_motion_search_sgblock_shift_r3(w, tail);
            const int km4 = k & 3;
            const uint4 sA = (km4 == 0) ? s0 : ((km4 == 1) ? s1 : ((km4 == 2) ? s2 : s3));
            const uint dM1 = degrain_motion_search_sgblock_sad_u4(sA, rM1);
            const uint dP1 = degrain_motion_search_sgblock_sad_u4(sA, rP1);
            if (k < 4) {
                a0 += dM1;
                a1 += dP1;
            } else {
                a4 += dM1;
                a5 += dP1;
            }
            if (k >= 2 && k < 6) {
                const uint4 sB = (k == 2) ? s0 : ((k == 3) ? s1 : ((k == 4) ? s2 : s3));
                const uint4 rP2 = (uint4)(w.y, w.z, w.w, tail);
                a2 += degrain_motion_search_sgblock_sad_u4(sB, w);
                a3 += degrain_motion_search_sgblock_sad_u4(sB, rP2);
            }
        }
    } else {
        __attribute__((opencl_unroll_hint(1)))
        for (int k = 0; k < 6; k++) {
            const int rawY = refBaseY + y0 - 1 + k;
            const int ry = yInterior ? rawY : degrain_mirror_coord(rawY, height);
            uint4 w;
            uint tail;
            if (xInterior) {
                degrain_motion_search_sgblock_load_ref20(refBaseAligned + ry * pitch, bitShift, rShift, laneHalf, &w, &tail);
            } else {
                degrain_motion_search_sgblock_load_ref20_mirror(referencePlane + ry * pitch, width, mirrorStartX, &w, &tail);
            }
            const uint4 r0 = degrain_motion_search_sgblock_shift_r1(w, tail);
            const uint4 rP1 = degrain_motion_search_sgblock_shift_r2(w, tail);
            if (k < 4) {
                const uint4 s = (k == 0) ? s0 : ((k == 1) ? s1 : ((k == 2) ? s2 : s3));
                a0 += degrain_motion_search_sgblock_sad_u4(s, w);
                a1 += degrain_motion_search_sgblock_sad_u4(s, r0);
                a2 += degrain_motion_search_sgblock_sad_u4(s, rP1);
            }
            if (k >= 1 && k < 5) {
                const uint4 s = (k == 1) ? s0 : ((k == 2) ? s1 : ((k == 3) ? s2 : s3));
                a3 += degrain_motion_search_sgblock_sad_u4(s, w);
                a4 += degrain_motion_search_sgblock_sad_u4(s, rP1);
            }
            if (k >= 2) {
                const uint4 s = (k == 2) ? s0 : ((k == 3) ? s1 : ((k == 4) ? s2 : s3));
                a5 += degrain_motion_search_sgblock_sad_u4(s, w);
                a6 += degrain_motion_search_sgblock_sad_u4(s, r0);
                a7 += degrain_motion_search_sgblock_sad_u4(s, rP1);
            }
        }
    }
#else
    if (offsetCount == 6) {
        __attribute__((opencl_unroll_hint(1)))
        for (int k = 0; k < 8; k++) {
            const int rawY = refBaseY + y0 - 2 + k;
            const int ry = yInterior ? rawY : degrain_mirror_coord(rawY, height);
            uint4 w;
            uint tail;
            if (xInterior) {
                degrain_motion_search_sgblock_load_ref20(refBaseAligned + ry * pitch, bitShift, rShift, laneHalf, &w, &tail);
            } else {
                degrain_motion_search_sgblock_load_ref20_mirror(referencePlane + ry * pitch, width, mirrorStartX, &w, &tail);
            }
            const short4 c0 = -convert_short4(as_uchar4(w.x));
            const short4 c1 = -convert_short4(as_uchar4(w.y));
            const short4 c2 = -convert_short4(as_uchar4(w.z));
            const short4 c3 = -convert_short4(as_uchar4(w.w));
            const short4 c4 = -convert_short4(as_uchar4(tail));
            const short4 m0 = (short4)(c0.y, c0.z, c0.w, c1.x);
            const short4 m1 = (short4)(c1.y, c1.z, c1.w, c2.x);
            const short4 m2 = (short4)(c2.y, c2.z, c2.w, c3.x);
            const short4 m3 = (short4)(c3.y, c3.z, c3.w, c4.x);
            const short4 p0 = (short4)(c0.w, c1.x, c1.y, c1.z);
            const short4 p1 = (short4)(c1.w, c2.x, c2.y, c2.z);
            const short4 p2 = (short4)(c2.w, c3.x, c3.y, c3.z);
            const short4 p3 = (short4)(c3.w, c4.x, c4.y, c4.z);
            // k<4とk>=4は同一のs[k&3]を使うため、SAD計算を1箇所に統合してコード肥大を防ぐ。
            const int km4 = k & 3;
            const uint4 sA = (km4 == 0) ? s0 : ((km4 == 1) ? s1 : ((km4 == 2) ? s2 : s3));
            const uint dM1 = degrain_motion_search_sgblock_sad_u4_nr(sA, m0, m1, m2, m3);
            const uint dP1 = degrain_motion_search_sgblock_sad_u4_nr(sA, p0, p1, p2, p3);
            if (k < 4) {
                a0 += dM1;
                a1 += dP1;
            } else {
                a4 += dM1;
                a5 += dP1;
            }
            if (k >= 2 && k < 6) {
                const uint4 sB = (k == 2) ? s0 : ((k == 3) ? s1 : ((k == 4) ? s2 : s3));
                a2 += degrain_motion_search_sgblock_sad_u4_nr(sB, c0, c1, c2, c3);
                a3 += degrain_motion_search_sgblock_sad_u4_nr(sB, c1, c2, c3, c4);
            }
        }
    } else {
        __attribute__((opencl_unroll_hint(1)))
        for (int k = 0; k < 6; k++) {
            const int rawY = refBaseY + y0 - 1 + k;
            const int ry = yInterior ? rawY : degrain_mirror_coord(rawY, height);
            uint4 w;
            uint tail;
            if (xInterior) {
                degrain_motion_search_sgblock_load_ref20(refBaseAligned + ry * pitch, bitShift, rShift, laneHalf, &w, &tail);
            } else {
                degrain_motion_search_sgblock_load_ref20_mirror(referencePlane + ry * pitch, width, mirrorStartX, &w, &tail);
            }
            const short4 c0 = -convert_short4(as_uchar4(w.x));
            const short4 c1 = -convert_short4(as_uchar4(w.y));
            const short4 c2 = -convert_short4(as_uchar4(w.z));
            const short4 c3 = -convert_short4(as_uchar4(w.w));
            const short2 c4 = -convert_short2(as_uchar4(tail).xy);
            const short4 d0 = (short4)(c0.y, c0.z, c0.w, c1.x);
            const short4 d1 = (short4)(c1.y, c1.z, c1.w, c2.x);
            const short4 d2 = (short4)(c2.y, c2.z, c2.w, c3.x);
            const short4 d3 = (short4)(c3.y, c3.z, c3.w, c4.x);
            const short4 e0 = (short4)(c0.z, c0.w, c1.x, c1.y);
            const short4 e1 = (short4)(c1.z, c1.w, c2.x, c2.y);
            const short4 e2 = (short4)(c2.z, c2.w, c3.x, c3.y);
            const short4 e3 = (short4)(c3.z, c3.w, c4.x, c4.y);
            if (k < 4) {
                const uint4 s = (k == 0) ? s0 : ((k == 1) ? s1 : ((k == 2) ? s2 : s3));
                a0 += degrain_motion_search_sgblock_sad_u4_nr(s, c0, c1, c2, c3);
                a1 += degrain_motion_search_sgblock_sad_u4_nr(s, d0, d1, d2, d3);
                a2 += degrain_motion_search_sgblock_sad_u4_nr(s, e0, e1, e2, e3);
            }
            if (k >= 1 && k < 5) {
                const uint4 s = (k == 1) ? s0 : ((k == 2) ? s1 : ((k == 3) ? s2 : s3));
                a3 += degrain_motion_search_sgblock_sad_u4_nr(s, c0, c1, c2, c3);
                a4 += degrain_motion_search_sgblock_sad_u4_nr(s, e0, e1, e2, e3);
            }
            if (k >= 2) {
                const uint4 s = (k == 2) ? s0 : ((k == 3) ? s1 : ((k == 4) ? s2 : s3));
                a5 += degrain_motion_search_sgblock_sad_u4_nr(s, c0, c1, c2, c3);
                a6 += degrain_motion_search_sgblock_sad_u4_nr(s, d0, d1, d2, d3);
                a7 += degrain_motion_search_sgblock_sad_u4_nr(s, e0, e1, e2, e3);
            }
        }
    }
#endif

    const uint sadVals[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
    degrain_motion_search_candidate_cost_t lowest = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        if (i >= offsetCount) continue;
        const uint totalSad = sub_group_reduce_add(sadVals[i]);
        if ((validMask & (1u << i)) == 0u) continue;
        const int2 off = (offsetCount == 6) ? degrain_motion_search_refine_wide6_offset(i) : degrain_motion_search_refine_square_offset(i);
        const uint mc = (offsetCount == 6)
            ? ((i == 2 || i == 3) ? costB : costA)
            : ((i == 0 || i == 2 || i == 5 || i == 7) ? costA : costB);
        const degrain_motion_search_candidate_cost_t cand = degrain_motion_search_make_candidate_cost(
            baseX + off.x, baseY + off.y, totalSad,
            mc + totalSad + degrain_motion_search_scaled_sad_penalty(totalSad, DEGRAIN_NEW_CANDIDATE_COST_SCALE * DEGRAIN_MOTION_SEARCH_COST_INPUT_SCALE));
        if (degrain_motion_search_candidate_cost_prefers(cand, lowest)) {
            lowest = cand;
        }
    }
    return degrain_motion_search_candidate_cost_prefers(lowest, best) ? lowest : best;
}

static inline degrain_motion_search_candidate_cost_t degrain_motion_search_sgblock_refine_reg(
    const uint4 s0, const uint4 s1, const uint4 s2, const uint4 s3,
    __global const uchar *referencePlane,
    __local const degrain_motion_search_search_context_t *context,
    degrain_motion_search_candidate_cost_t best,
    const int offsetCount,
    const int pitch,
    const int width,
    const int height,
    const int blockGridX,
    const int blockGridY,
    const int step,
    const int lane) {
    // 上下・左右端ブロックもすべて1パス融合refine_fused_regで処理し、
    // 端ブロックの8倍低速フォールバックとsad_regの重複インライン展開(レジスタスピル源)を撤廃する。
    const int refBaseX = degrain_motion_search_ref_x(blockGridX, step, (int)best.pos_x);
    const int refBaseY = degrain_motion_search_ref_y(blockGridY, step, (int)best.pos_y);
    return degrain_motion_search_sgblock_refine_fused_reg(
        s0, s1, s2, s3, referencePlane, context, best, offsetCount, pitch, width, height, refBaseX, refBaseY, lane);
}
#else
#define DEGRAIN_MOTION_SEARCH_SGBLOCK_REG_SRC 0
#endif

// 引数はkernel_degrain_mv_search_parallelと同じ。global sizeは
// (blockCount / (local size / subgroup幅) の切り上げ) * local size とすること。
__attribute__((reqd_work_group_size(DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE, 1, 1)))
#ifdef DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG
__attribute__((intel_reqd_sub_group_size(DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG)))
#endif
__kernel void kernel_degrain_mv_search_sgblock(
    __global const uchar *sourcePlane,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __global degrain_mv_internal_t *vectors,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step) {
#if !DEGRAIN_MOTION_SEARCH_SGBLOCK_REG_SRC
    __local TypePixel sourceBlockPixelsAll[DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS][DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE] __attribute__((aligned(16)));
#endif
    __local degrain_motion_search_search_context_t contextAll[DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS];

    const int subgroupId = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int subgroupSize = (int)get_sub_group_size();
    const int block = (int)get_group_id(0) * (int)get_num_sub_groups() + subgroupId;
    const int kernelWidth = degrain_motion_search_const_width(width);
    const int kernelHeight = degrain_motion_search_const_height(height);
    const int kernelBlocksX = degrain_motion_search_const_blocks_x(blocksX);
    const int kernelBlocksY = degrain_motion_search_const_blocks_y(blocksY);
    const int kernelStep = degrain_motion_search_const_step(step);
    // subgroup単位で一様な条件なので、work-groupのbarrierを使わない本カーネルでは早期returnしてよい。
    if (sourcePlane == 0 || referencePlane == 0 || kernelBlocksX <= 0 || kernelBlocksY <= 0 || block >= blockCount
        || subgroupId >= DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS) {
        return;
    }
    const int blockGridX = block % kernelBlocksX;
    const int blockGridY = block / kernelBlocksX;
    if (blockGridY >= kernelBlocksY) {
        return;
    }
    __local degrain_motion_search_search_context_t *context = &contextAll[subgroupId];

    const int sourceBaseX = blockGridX * kernelStep;
    const int sourceBaseY = blockGridY * kernelStep;
#if DEGRAIN_MOTION_SEARCH_SGBLOCK_REG_SRC
    uint4 s0, s1, s2, s3;
    degrain_motion_search_sgblock_load_src_reg(sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX, sourceBaseY, lane, &s0, &s1, &s2, &s3);
    const degrain_mv_internal_t initialSeed = vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)];
    if (lane == 0) {
        *context = degrain_motion_search_make_search_context(initialSeed, width, height, blockGridX, blockGridY, kernelStep);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    if (degrain_motion_search_sgblock_flat_reg(s0, s1, s2, s3)) {
        const uint sadZero = degrain_motion_search_sgblock_sad_reg(
            s0, s1, s2, s3, referencePlane, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, 0, 0, lane);
        if (lane == 0) {
            degrain_motion_search_candidate_cost_t flat;
            flat.pos_x = flat.pos_y = 0;
            flat.sad_metric = sadZero;
            flat.score_primary = sadZero;
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
            flat.score_primary |= DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
#endif
            vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)] =
                degrain_motion_search_candidate_cost_to_saved_vector(flat);
        }
        return;
    }

    // 初期3候補は配列を使わずレジスタ上で直接比較してprivateメモリへの退避を防ぐ。
    const degrain_motion_search_candidate_t c0 = degrain_motion_search_load_base_candidate(vectors, context, 0, planeBase, blockCount, block);
    const uint sad0 = degrain_motion_search_sgblock_sad_reg(
        s0, s1, s2, s3, referencePlane, pitch, kernelWidth, kernelHeight,
        blockGridX, blockGridY, kernelStep, c0.pos_x, c0.pos_y, lane);
    const uint score0 = sad0 + degrain_motion_search_scaled_sad_penalty(sad0, degrain_motion_search_initial_cost_scale(0));
    degrain_motion_search_candidate_cost_t best = degrain_motion_search_make_candidate_cost(c0.pos_x, c0.pos_y, sad0, score0);

    const degrain_motion_search_candidate_t c1 = degrain_motion_search_load_base_candidate(vectors, context, 1, planeBase, blockCount, block);
    const uint sad1 = (c1.pos_x == c0.pos_x && c1.pos_y == c0.pos_y)
        ? sad0
        : degrain_motion_search_sgblock_sad_reg(
            s0, s1, s2, s3, referencePlane, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, c1.pos_x, c1.pos_y, lane);
    const degrain_motion_search_candidate_cost_t cc1 = degrain_motion_search_make_candidate_cost(
        c1.pos_x, c1.pos_y, sad1, sad1 + degrain_motion_search_scaled_sad_penalty(sad1, degrain_motion_search_initial_cost_scale(1)));
    if (degrain_motion_search_candidate_cost_prefers(cc1, best)) {
        best = cc1;
    }

    const degrain_motion_search_candidate_t c2 = degrain_motion_search_load_base_candidate(vectors, context, 2, planeBase, blockCount, block);
    uint sad2;
    if (c2.pos_x == c0.pos_x && c2.pos_y == c0.pos_y) {
        sad2 = sad0;
    } else if (c2.pos_x == c1.pos_x && c2.pos_y == c1.pos_y) {
        sad2 = sad1;
    } else {
        sad2 = degrain_motion_search_sgblock_sad_reg(
            s0, s1, s2, s3, referencePlane, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, c2.pos_x, c2.pos_y, lane);
    }
    const degrain_motion_search_candidate_cost_t cc2 = degrain_motion_search_make_candidate_cost(
        c2.pos_x, c2.pos_y, sad2, sad2 + degrain_motion_search_scaled_sad_penalty(sad2, degrain_motion_search_initial_cost_scale(2)));
    if (degrain_motion_search_candidate_cost_prefers(cc2, best)) {
        best = cc2;
    }

#if DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD >= 0
    const int skipFullSearch = (DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD == 0)
        ? (best.sad_metric == 0u)
        : (best.sad_metric < (uint)DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD);
#else
    const int skipFullSearch = 0;
#endif
    if (!skipFullSearch) {
#if DEGRAIN_SEARCH_PARAM >= 2
        best = degrain_motion_search_sgblock_refine_reg(
            s0, s1, s2, s3, referencePlane, context, best, 6, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, lane);
#endif
        best = degrain_motion_search_sgblock_refine_reg(
            s0, s1, s2, s3, referencePlane, context, best, 8, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, lane);
    }

    best.score_primary = best.sad_metric;
    if (lane == 0) {
        vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)] =
            degrain_motion_search_candidate_cost_to_saved_vector(best);
    }
#else
    __local TypePixel *sourceBlockPixels = sourceBlockPixelsAll[subgroupId];
#if DEGRAIN_MOTION_SEARCH_SGBLOCK_WIDE_LOAD
    // フレーム内のブロックはSAD計算と同じ16画素単位でローカルメモリに転送する。
    if (sourceBaseX + DEGRAIN_BLK_SIZE <= kernelWidth && sourceBaseY + DEGRAIN_BLK_SIZE <= kernelHeight) {
        const int chunksPerRow = DEGRAIN_BLK_SIZE / 16;
        const __global uchar *source = sourcePlane + sourceBaseY * pitch + sourceBaseX;
        if (((sourceBaseX | pitch) & 15) == 0) {
            __local uint4 *dst16 = (__local uint4 *)sourceBlockPixels;
            for (int i = lane; i < DEGRAIN_BLK_SIZE * chunksPerRow; i += subgroupSize) {
                const int x = (i % chunksPerRow) * 16;
                const int y = i / chunksPerRow;
                dst16[i] = *(const __global uint4 *)(source + y * pitch + x);
            }
        } else {
            __local uint4 *dst16 = (__local uint4 *)sourceBlockPixels;
            for (int i = lane; i < DEGRAIN_BLK_SIZE * chunksPerRow; i += subgroupSize) {
                const int x = (i % chunksPerRow) * 16;
                const int y = i / chunksPerRow;
                dst16[i] = as_uint4(vload16(0, source + y * pitch + x));
            }
        }
    } else
#endif
    {
        for (int i = lane; i < DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE; i += subgroupSize) {
            const int x = i % DEGRAIN_BLK_SIZE;
            const int y = i / DEGRAIN_BLK_SIZE;
            sourceBlockPixels[i] = (TypePixel)degrain_pixel_load(sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX + x, sourceBaseY + y);
        }
    }
    const degrain_mv_internal_t initialSeed = vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)];
    if (lane == 0) {
        *context = degrain_motion_search_make_search_context(initialSeed, width, height, blockGridX, blockGridY, kernelStep);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    // 分散ゼロなら探索結果は必ずゼロベクトルになる。後段に渡す平坦フラグも維持する。
    if (degrain_motion_search_sgblock_flat(sourceBlockPixels, lane, subgroupSize)) {
        const uint sadZero = degrain_motion_search_sgblock_sad(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, 0, 0, lane, subgroupSize);
        if (lane == 0) {
            degrain_motion_search_candidate_cost_t flat;
            flat.pos_x = flat.pos_y = 0;
            flat.sad_metric = sadZero;
            flat.score_primary = sadZero;
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
            flat.score_primary |= DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
#endif
            vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)] =
                degrain_motion_search_candidate_cost_to_saved_vector(flat);
        }
        return;
    }

    // 初期候補 (zero / frame average / seed)。重複する候補は先に評価した同一位置のSADを使う。
    degrain_motion_search_candidate_t candidate[DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES];
    degrain_motion_search_candidate_cost_t candidateCosts[DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS];
    for (int i = 0; i < DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS; i++) {
        candidateCosts[i] = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
    __attribute__((opencl_unroll_hint(1)))
    for (int c = 0; c < DEGRAIN_MOTION_SEARCH_SEARCH_CANDIDATES; c++) {
        candidate[c] = degrain_motion_search_load_base_candidate(vectors, context, c, planeBase, blockCount, block);
        int canonical = c;
        for (int i = 0; i < c; i++) {
            if (candidate[i].pos_x == candidate[c].pos_x && candidate[i].pos_y == candidate[c].pos_y) {
                canonical = i;
                break;
            }
        }
        const uint sad = (canonical == c)
            ? degrain_motion_search_sgblock_sad(
                sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, kernelWidth, kernelHeight,
                blockGridX, blockGridY, kernelStep, candidate[c].pos_x, candidate[c].pos_y, lane, subgroupSize)
            : candidateCosts[canonical].sad_metric;
        candidateCosts[c].pos_x = candidate[c].pos_x;
        candidateCosts[c].pos_y = candidate[c].pos_y;
        candidateCosts[c].sad_metric = sad;
        candidateCosts[c].score_primary = sad + degrain_motion_search_scaled_sad_penalty(sad, degrain_motion_search_initial_cost_scale(c));
    }
    degrain_motion_search_candidate_cost_t best = degrain_motion_search_sgblock_select_lowest(candidateCosts);

#if DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD >= 0
    const int skipFullSearch = (DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD == 0)
        ? (best.sad_metric == 0u)
        : (best.sad_metric < (uint)DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD);
#else
    const int skipFullSearch = 0;
#endif
    if (!skipFullSearch) {
#if DEGRAIN_SEARCH_PARAM >= 2
        best = degrain_motion_search_sgblock_refine(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, best, 6, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, lane, subgroupSize);
#endif
        best = degrain_motion_search_sgblock_refine(
            sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, best, 8, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, lane, subgroupSize);
    }

    best.score_primary = best.sad_metric;
    if (lane == 0) {
        vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)] =
            degrain_motion_search_candidate_cost_to_saved_vector(best);
    }
#endif
}

#if DEGRAIN_MOTION_SEARCH_SGBLOCK_REG_SRC && DEGRAIN_SEARCH_PARAM >= 2
// Gen9等(128GRF環境)向け2分割探索の前半: flat判定 + 初期3候補 + hex6のみを実行する。
// hex6とsquare8を別カーネルに分離してライブレジスタとインライン展開を抑え、レジスタスピルを大幅削減する。
__attribute__((reqd_work_group_size(DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE, 1, 1)))
#ifdef DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG
__attribute__((intel_reqd_sub_group_size(DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG)))
#endif
__kernel void kernel_degrain_mv_search_init_hex6_sgblock(
    __global const uchar *sourcePlane,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __global degrain_mv_internal_t *vectors,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step) {
    __local degrain_motion_search_search_context_t contextAll[DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS];

    const int subgroupId = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int block = (int)get_group_id(0) * (int)get_num_sub_groups() + subgroupId;
    const int kernelWidth = degrain_motion_search_const_width(width);
    const int kernelHeight = degrain_motion_search_const_height(height);
    const int kernelBlocksX = degrain_motion_search_const_blocks_x(blocksX);
    const int kernelBlocksY = degrain_motion_search_const_blocks_y(blocksY);
    const int kernelStep = degrain_motion_search_const_step(step);
    if (sourcePlane == 0 || referencePlane == 0 || kernelBlocksX <= 0 || kernelBlocksY <= 0 || block >= blockCount
        || subgroupId >= DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS) {
        return;
    }
    const int blockGridX = block % kernelBlocksX;
    const int blockGridY = block / kernelBlocksX;
    if (blockGridY >= kernelBlocksY) {
        return;
    }
    __local degrain_motion_search_search_context_t *context = &contextAll[subgroupId];

    const int sourceBaseX = blockGridX * kernelStep;
    const int sourceBaseY = blockGridY * kernelStep;
    uint4 s0, s1, s2, s3;
    degrain_motion_search_sgblock_load_src_reg(sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX, sourceBaseY, lane, &s0, &s1, &s2, &s3);
    const degrain_mv_internal_t initialSeed = vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)];
    if (lane == 0) {
        *context = degrain_motion_search_make_search_context(initialSeed, width, height, blockGridX, blockGridY, kernelStep);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    const int isFlat = degrain_motion_search_sgblock_flat_reg(s0, s1, s2, s3);
    const int numCand = isFlat ? 1 : 3;
    int px0 = 0, py0 = 0, px1 = 0, py1 = 0;
    uint sad0 = 0u, sad1 = 0u;
    degrain_motion_search_candidate_cost_t best = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);

    // flat時のzero評価と初期3候補評価を1ループにまとめ、sad_regのインライン展開を1箇所に絞る。
    __attribute__((opencl_unroll_hint(1)))
    for (int c = 0; c < numCand; c++) {
        int mx = 0;
        int my = 0;
        if (!isFlat) {
            const degrain_motion_search_candidate_t cand = degrain_motion_search_load_base_candidate(vectors, context, c, planeBase, blockCount, block);
            mx = cand.pos_x;
            my = cand.pos_y;
        }
        uint sad;
        if (c == 1 && mx == px0 && my == py0) {
            sad = sad0;
        } else if (c == 2 && mx == px0 && my == py0) {
            sad = sad0;
        } else if (c == 2 && mx == px1 && my == py1) {
            sad = sad1;
        } else {
            sad = degrain_motion_search_sgblock_sad_reg(
                s0, s1, s2, s3, referencePlane, pitch, kernelWidth, kernelHeight,
                blockGridX, blockGridY, kernelStep, mx, my, lane);
        }
        if (c == 0) {
            px0 = mx; py0 = my; sad0 = sad;
        } else if (c == 1) {
            px1 = mx; py1 = my; sad1 = sad;
        }
        if (isFlat) {
            best.pos_x = 0;
            best.pos_y = 0;
            best.sad_metric = sad;
            best.score_primary = sad | DEGRAIN_MOTION_SEARCH_DONE_FLAG;
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
            best.score_primary |= DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
#endif
        } else {
            const degrain_motion_search_candidate_cost_t cc = degrain_motion_search_make_candidate_cost(
                mx, my, sad, sad + degrain_motion_search_scaled_sad_penalty(sad, degrain_motion_search_initial_cost_scale(c)));
            if (c == 0 || degrain_motion_search_candidate_cost_prefers(cc, best)) {
                best = cc;
            }
        }
    }

    if (isFlat) {
        if (lane == 0) {
            vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)] =
                degrain_motion_search_candidate_cost_to_saved_vector(best);
        }
        return;
    }

#if DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD >= 0
    const int skipFullSearch = (DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD == 0)
        ? (best.sad_metric == 0u)
        : (best.sad_metric < (uint)DEGRAIN_MOTION_SEARCH_EARLY_SAD_THRESHOLD);
#else
    const int skipFullSearch = 0;
#endif
    if (skipFullSearch) {
        best.score_primary = best.sad_metric | DEGRAIN_MOTION_SEARCH_DONE_FLAG;
        if (lane == 0) {
            vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)] =
                degrain_motion_search_candidate_cost_to_saved_vector(best);
        }
        return;
    }

    best = degrain_motion_search_sgblock_refine_reg(
        s0, s1, s2, s3, referencePlane, context, best, 6, pitch, kernelWidth, kernelHeight,
        blockGridX, blockGridY, kernelStep, lane);
    if (lane == 0) {
        vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)] =
            degrain_motion_search_candidate_cost_to_saved_vector(best);
    }
}

// Gen9等向け2分割探索の後半: square8のみを実行し、writeToFinal=1ならvectorsFinalへ直接書き出す。
// DONE_FLAG付きのflat/早期終了ブロックはソースをロードせず即座に確定値を書き出す。
__attribute__((reqd_work_group_size(DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE, 1, 1)))
#ifdef DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG
__attribute__((intel_reqd_sub_group_size(DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG)))
#endif
__kernel void kernel_degrain_mv_search_refine8_sgblock(
    __global const uchar *sourcePlane,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __global degrain_mv_internal_t *vectors,
    __global const degrain_mv_internal_t *vectorsPrev,
    __global degrain_mv_internal_t *vectorsFinal,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int finalBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step,
    const int writeToFinal) {
    __local degrain_motion_search_search_context_t contextAll[DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS];

    const int subgroupId = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int block = (int)get_group_id(0) * (int)get_num_sub_groups() + subgroupId;
    const int kernelWidth = degrain_motion_search_const_width(width);
    const int kernelHeight = degrain_motion_search_const_height(height);
    const int kernelBlocksX = degrain_motion_search_const_blocks_x(blocksX);
    const int kernelBlocksY = degrain_motion_search_const_blocks_y(blocksY);
    const int kernelStep = degrain_motion_search_const_step(step);
    if (sourcePlane == 0 || referencePlane == 0 || kernelBlocksX <= 0 || kernelBlocksY <= 0 || block >= blockCount
        || subgroupId >= DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS) {
        return;
    }
    const int blockGridX = block % kernelBlocksX;
    const int blockGridY = block / kernelBlocksX;
    if (blockGridY >= kernelBlocksY) {
        return;
    }

    const int curIdx = degrain_motion_search_vec_current_index(planeBase, blockCount, block);
    const degrain_motion_search_saved_vector_t baseVector = vectors[curIdx];
    if ((baseVector.score_primary & DEGRAIN_MOTION_SEARCH_DONE_FLAG) != 0u) {
        if (lane == 0) {
            degrain_motion_search_saved_vector_t outVec = baseVector;
            outVec.score_primary &= ~DEGRAIN_MOTION_SEARCH_DONE_FLAG;
            if (writeToFinal) {
                vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] = outVec;
            } else {
                vectors[curIdx] = outVec;
            }
        }
        return;
    }

    __local degrain_motion_search_search_context_t *context = &contextAll[subgroupId];
    const int sourceBaseX = blockGridX * kernelStep;
    const int sourceBaseY = blockGridY * kernelStep;
    uint4 s0, s1, s2, s3;
    degrain_motion_search_sgblock_load_src_reg(sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX, sourceBaseY, lane, &s0, &s1, &s2, &s3);
    const degrain_mv_internal_t initialSeed =
        vectorsPrev[degrain_motion_search_vec_prev_index(planeBase, blockCount, block)];
    if (lane == 0) {
        *context = degrain_motion_search_make_search_context(initialSeed, width, height, blockGridX, blockGridY, kernelStep);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    degrain_motion_search_candidate_cost_t best;
    best.pos_x = baseVector.pos_x;
    best.pos_y = baseVector.pos_y;
    best.sad_metric = baseVector.sad_metric;
    best.score_primary = baseVector.score_primary;

    best = degrain_motion_search_sgblock_refine_reg(
        s0, s1, s2, s3, referencePlane, context, best, 8, pitch, kernelWidth, kernelHeight,
        blockGridX, blockGridY, kernelStep, lane);
    best.score_primary = best.sad_metric;
    if (lane == 0) {
        const degrain_motion_search_saved_vector_t outVec = degrain_motion_search_candidate_cost_to_saved_vector(best);
        if (writeToFinal) {
            vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] = outVec;
        } else {
            vectors[curIdx] = outVec;
        }
    }
}
#endif

// 1 subgroup = 1 block で spatial refine を行う版 (kernel_degrain_mv_spatial_refine とビット一致)。
// 256スレッド×約18回workgroup barrierの旧経路を置き換え、barrier 0回 + 16byte整列uint4ロードで処理する。
__attribute__((reqd_work_group_size(DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE, 1, 1)))
#ifdef DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG
__attribute__((intel_reqd_sub_group_size(DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG)))
#endif
__kernel void kernel_degrain_mv_spatial_refine_sgblock(
    __global const uchar *sourcePlane,
    __global const uchar *referencePlane,
    __global const uchar *subpelPlanes,
    const int subpelPlaneStride,
    __global const degrain_mv_internal_t *vectors,
    __global const degrain_mv_internal_t *vectorsPrev,
    __global degrain_mv_internal_t *vectorsFinal,
    const int pitch,
    const int width,
    const int height,
    const int planeBase,
    const int finalBase,
    const int blockCount,
    const int blocksX,
    const int blocksY,
    const int step) {
#if !DEGRAIN_MOTION_SEARCH_SGBLOCK_REG_SRC
    __local TypePixel sourceBlockPixelsAll[DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS][DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE] __attribute__((aligned(16)));
#endif
    __local degrain_motion_search_search_context_t contextAll[DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS];

    const int subgroupId = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int subgroupSize = (int)get_sub_group_size();
    const int block = (int)get_group_id(0) * (int)get_num_sub_groups() + subgroupId;
    const int kernelWidth = degrain_motion_search_const_width(width);
    const int kernelHeight = degrain_motion_search_const_height(height);
    const int kernelBlocksX = degrain_motion_search_const_blocks_x(blocksX);
    const int kernelBlocksY = degrain_motion_search_const_blocks_y(blocksY);
    const int kernelStep = degrain_motion_search_const_step(step);
    if (sourcePlane == 0 || referencePlane == 0 || kernelBlocksX <= 0 || kernelBlocksY <= 0 || block >= blockCount
        || subgroupId >= DEGRAIN_MOTION_SEARCH_SGBLOCK_MAX_BLOCKS) {
        return;
    }
    const int blockGridX = block % kernelBlocksX;
    const int blockGridY = block / kernelBlocksX;
    if (blockGridY >= kernelBlocksY) {
        return;
    }

    const degrain_motion_search_saved_vector_t baseVector =
        vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block)];
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
    if ((baseVector.score_primary & DEGRAIN_MOTION_SEARCH_FLAT_FLAG) != 0u) {
        if (lane == 0) {
            vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] = baseVector;
        }
        return;
    }
#endif
#if DEGRAIN_MOTION_SPATIAL_EARLY_SAD_THRESHOLD >= 0
    const int skipSpatialRefine = (DEGRAIN_MOTION_SPATIAL_EARLY_SAD_THRESHOLD == 0)
        ? (baseVector.sad_metric == 0u)
        : (baseVector.sad_metric < (uint)DEGRAIN_MOTION_SPATIAL_EARLY_SAD_THRESHOLD);
    if (skipSpatialRefine) {
        if (lane == 0) {
            vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] = baseVector;
        }
        return;
    }
#endif

    __local degrain_motion_search_search_context_t *context = &contextAll[subgroupId];
    const int sourceBaseX = blockGridX * kernelStep;
    const int sourceBaseY = blockGridY * kernelStep;
#if DEGRAIN_MOTION_SEARCH_SGBLOCK_REG_SRC
    uint4 s0, s1, s2, s3;
    degrain_motion_search_sgblock_load_src_reg(sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX, sourceBaseY, lane, &s0, &s1, &s2, &s3);
    const degrain_mv_internal_t initialSeed =
        vectorsPrev[degrain_motion_search_vec_prev_index(planeBase, blockCount, block)];
    if (lane == 0) {
        *context = degrain_motion_search_make_search_context(initialSeed, width, height, blockGridX, blockGridY, kernelStep);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    degrain_motion_search_saved_vector_t baseWithoutFlatFlag = baseVector;
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
    baseWithoutFlatFlag.score_primary &= ~DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
#endif
    degrain_motion_search_candidate_cost_t best;
    best.pos_x = baseVector.pos_x;
    best.pos_y = baseVector.pos_y;
    best.sad_metric = baseVector.sad_metric;
    best.score_primary = baseWithoutFlatFlag.score_primary;

    degrain_motion_search_candidate_t candidate[5];
    candidate[0] = degrain_motion_search_constrain_candidate(
        degrain_motion_search_saved_vector_to_spatial_candidate(baseWithoutFlatFlag), context);
    const int reusePreviousSad = DEGRAIN_MOTION_SEARCH_SPATIAL_REUSE_PREVIOUS_SAD
        && candidate[0].pos_x == baseVector.pos_x
        && candidate[0].pos_y == baseVector.pos_y;
    candidate[1] = (blockGridX > 0)
        ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block - 1)]), context)
        : candidate[0];
    candidate[2] = (blockGridY > 0)
        ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block - kernelBlocksX)]), context)
        : candidate[0];
    candidate[3] = (blockGridX + 1 < kernelBlocksX && blockGridY + 1 < kernelBlocksY)
        ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block + kernelBlocksX + 1)]), context)
        : candidate[0];
    candidate[4].pos_x = (short)degrain_motion_search_median_of_three(candidate[1].pos_x, candidate[2].pos_x, candidate[3].pos_x);
    candidate[4].pos_y = (short)degrain_motion_search_median_of_three(candidate[1].pos_y, candidate[2].pos_y, candidate[3].pos_y);
    candidate[4].sad_metric = 0u;
    candidate[4].score_primary = 0u;

    uint candSads[5];
    degrain_motion_search_candidate_cost_t lowest = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    __attribute__((opencl_unroll_hint(1)))
    for (int c = 0; c < 5; c++) {
        int canonical = c;
        for (int i = 0; i < c; i++) {
            if (candidate[i].pos_x == candidate[c].pos_x && candidate[i].pos_y == candidate[c].pos_y) {
                canonical = i;
                break;
            }
        }
        uint sad;
        if (canonical != c) {
            sad = candSads[canonical];
        } else if (c == 0 && reusePreviousSad) {
            sad = best.sad_metric;
        } else {
            sad = degrain_motion_search_sgblock_sad_reg(
                s0, s1, s2, s3, referencePlane, pitch, kernelWidth, kernelHeight,
                blockGridX, blockGridY, kernelStep, candidate[c].pos_x, candidate[c].pos_y, lane);
        }
        candSads[c] = sad;
        uint cost = sad;
        if (c > 0) {
            cost += degrain_motion_search_calc_motion_cost(candidate[c], initialSeed.pos_x, initialSeed.pos_y, context);
        } else {
            cost = min(best.score_primary, sad);
        }
        const degrain_motion_search_candidate_cost_t cc = degrain_motion_search_make_candidate_cost(
            candidate[c].pos_x, candidate[c].pos_y, sad, cost);
        if (degrain_motion_search_candidate_cost_prefers(cc, lowest)) {
            lowest = cc;
        }
    }
    if (degrain_motion_search_candidate_cost_prefers(lowest, best)) {
        best = lowest;
    }

    best = degrain_motion_search_sgblock_refine_reg(
        s0, s1, s2, s3, referencePlane, context, best, 8, pitch, kernelWidth, kernelHeight,
        blockGridX, blockGridY, kernelStep, lane);

#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
    best.score_primary = best.sad_metric;
#else
    best.score_primary = best.sad_metric;
    if (degrain_motion_search_sgblock_flat_reg(s0, s1, s2, s3)) {
        const uint sadZero = degrain_motion_search_sgblock_sad_reg(
            s0, s1, s2, s3, referencePlane, pitch, kernelWidth, kernelHeight,
            blockGridX, blockGridY, kernelStep, 0, 0, lane);
        best.pos_x = 0;
        best.pos_y = 0;
        best.sad_metric = sadZero;
        best.score_primary = sadZero;
    }
#endif
    if (lane == 0) {
        vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] =
            degrain_motion_search_candidate_cost_to_saved_vector(best);
    }
#else
    __local TypePixel *sourceBlockPixels = sourceBlockPixelsAll[subgroupId];
#if DEGRAIN_MOTION_SEARCH_SGBLOCK_WIDE_LOAD
    if (sourceBaseX + DEGRAIN_BLK_SIZE <= kernelWidth && sourceBaseY + DEGRAIN_BLK_SIZE <= kernelHeight) {
        const int chunksPerRow = DEGRAIN_BLK_SIZE / 16;
        const __global uchar *source = sourcePlane + sourceBaseY * pitch + sourceBaseX;
        __local uint4 *dst16 = (__local uint4 *)sourceBlockPixels;
        if (((sourceBaseX | pitch) & 15) == 0) {
            for (int i = lane; i < DEGRAIN_BLK_SIZE * chunksPerRow; i += subgroupSize) {
                const int x = (i % chunksPerRow) * 16;
                const int y = i / chunksPerRow;
                dst16[i] = *(const __global uint4 *)(source + y * pitch + x);
            }
        } else {
            for (int i = lane; i < DEGRAIN_BLK_SIZE * chunksPerRow; i += subgroupSize) {
                const int x = (i % chunksPerRow) * 16;
                const int y = i / chunksPerRow;
                dst16[i] = as_uint4(vload16(0, source + y * pitch + x));
            }
        }
    } else
#endif
    {
        for (int i = lane; i < DEGRAIN_BLK_SIZE * DEGRAIN_BLK_SIZE; i += subgroupSize) {
            const int x = i % DEGRAIN_BLK_SIZE;
            const int y = i / DEGRAIN_BLK_SIZE;
            sourceBlockPixels[i] = (TypePixel)degrain_pixel_load(sourcePlane, pitch, kernelWidth, kernelHeight, sourceBaseX + x, sourceBaseY + y);
        }
    }

    const degrain_mv_internal_t initialSeed =
        vectorsPrev[degrain_motion_search_vec_prev_index(planeBase, blockCount, block)];
    if (lane == 0) {
        *context = degrain_motion_search_make_search_context(initialSeed, width, height, blockGridX, blockGridY, kernelStep);
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    degrain_motion_search_saved_vector_t baseWithoutFlatFlag = baseVector;
#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
    baseWithoutFlatFlag.score_primary &= ~DEGRAIN_MOTION_SEARCH_FLAT_FLAG;
#endif
    degrain_motion_search_candidate_cost_t best;
    best.pos_x = baseVector.pos_x;
    best.pos_y = baseVector.pos_y;
    best.sad_metric = baseVector.sad_metric;
    best.score_primary = baseWithoutFlatFlag.score_primary;

    degrain_motion_search_candidate_t candidate[5];
    candidate[0] = degrain_motion_search_constrain_candidate(
        degrain_motion_search_saved_vector_to_spatial_candidate(baseWithoutFlatFlag), context);
    const int reusePreviousSad = DEGRAIN_MOTION_SEARCH_SPATIAL_REUSE_PREVIOUS_SAD
        && candidate[0].pos_x == baseVector.pos_x
        && candidate[0].pos_y == baseVector.pos_y;
    candidate[1] = (blockGridX > 0)
        ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block - 1)]), context)
        : candidate[0];
    candidate[2] = (blockGridY > 0)
        ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block - kernelBlocksX)]), context)
        : candidate[0];
    candidate[3] = (blockGridX + 1 < kernelBlocksX && blockGridY + 1 < kernelBlocksY)
        ? degrain_motion_search_constrain_candidate(degrain_motion_search_saved_vector_to_spatial_candidate(vectors[degrain_motion_search_vec_current_index(planeBase, blockCount, block + kernelBlocksX + 1)]), context)
        : candidate[0];
    candidate[4].pos_x = (short)degrain_motion_search_median_of_three(candidate[1].pos_x, candidate[2].pos_x, candidate[3].pos_x);
    candidate[4].pos_y = (short)degrain_motion_search_median_of_three(candidate[1].pos_y, candidate[2].pos_y, candidate[3].pos_y);
    candidate[4].sad_metric = 0u;
    candidate[4].score_primary = 0u;

    degrain_motion_search_candidate_cost_t candidateCosts[DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS];
    for (int i = 0; i < DEGRAIN_MOTION_SEARCH_MAX_CANDIDATE_GROUPS; i++) {
        candidateCosts[i] = degrain_motion_search_make_candidate_cost(0, 0, 0u, DEGRAIN_MOTION_SEARCH_LARGE_COST);
    }
    __attribute__((opencl_unroll_hint(1)))
    for (int c = 0; c < 5; c++) {
        int canonical = c;
        for (int i = 0; i < c; i++) {
            if (candidate[i].pos_x == candidate[c].pos_x && candidate[i].pos_y == candidate[c].pos_y) {
                canonical = i;
                break;
            }
        }
        uint sad;
        if (canonical != c) {
            sad = candidateCosts[canonical].sad_metric;
        } else if (c == 0 && reusePreviousSad) {
            sad = best.sad_metric;
        } else {
            sad = degrain_motion_search_sgblock_sad(
                sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, kernelWidth, kernelHeight,
                blockGridX, blockGridY, kernelStep, candidate[c].pos_x, candidate[c].pos_y, lane, subgroupSize);
        }
        uint cost = sad;
        if (c > 0) {
            cost += degrain_motion_search_calc_motion_cost(candidate[c], initialSeed.pos_x, initialSeed.pos_y, context);
        } else {
            cost = min(best.score_primary, sad);
        }
        candidateCosts[c].pos_x = candidate[c].pos_x;
        candidateCosts[c].pos_y = candidate[c].pos_y;
        candidateCosts[c].sad_metric = sad;
        candidateCosts[c].score_primary = cost;
    }
    const degrain_motion_search_candidate_cost_t lowest = degrain_motion_search_sgblock_select_lowest(candidateCosts);
    if (degrain_motion_search_candidate_cost_prefers(lowest, best)) {
        best = lowest;
    }

    best = degrain_motion_search_sgblock_refine(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, context, best, 8, pitch, kernelWidth, kernelHeight,
        blockGridX, blockGridY, kernelStep, lane, subgroupSize);

#if DEGRAIN_MOTION_SEARCH_PASS_FLAT_FLAG
    // 上記早期リターンにより非フラット確定のため、分散計算を省略できる。
    best.score_primary = best.sad_metric;
#else
    best = degrain_motion_search_sgblock_finalize(
        sourceBlockPixels, referencePlane, subpelPlanes, subpelPlaneStride, pitch, kernelWidth, kernelHeight,
        blockGridX, blockGridY, kernelStep, best, lane, subgroupSize);
#endif
    if (lane == 0) {
        vectorsFinal[degrain_motion_search_vec_final_index(finalBase, blockCount, block)] =
            degrain_motion_search_candidate_cost_to_saved_vector(best);
    }
#endif
}
#endif // DEGRAIN_MOTION_SEARCH_SGBLOCK


#endif
