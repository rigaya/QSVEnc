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

static inline int degrain_render_const_block_size(const int blockSize) {
#if defined(DEGRAIN_BLOCK_SIZE)
    return DEGRAIN_BLOCK_SIZE;
#else
    return blockSize;
#endif
}

static inline int degrain_render_const_overlap(const int overlap) {
#if defined(DEGRAIN_OVERLAP)
    return DEGRAIN_OVERLAP;
#else
    return overlap;
#endif
}

static inline int degrain_render_const_step(const int step) {
#if defined(DEGRAIN_STEP)
    return DEGRAIN_STEP;
#else
    return step;
#endif
}

static inline int degrain_render_const_blocks_x(const int blocksX) {
#if defined(DEGRAIN_BLOCKS_X)
    return DEGRAIN_BLOCKS_X;
#else
    return blocksX;
#endif
}

static inline int degrain_render_const_blocks_y(const int blocksY) {
#if defined(DEGRAIN_BLOCKS_Y)
    return DEGRAIN_BLOCKS_Y;
#else
    return blocksY;
#endif
}

static inline int degrain_render_scale_covered(const int covered, const int scale) {
    const int rshift = degrain_plane_scale_rshift(scale);
    return (covered + ((1 << rshift) - 1)) >> rshift;
}

static inline int degrain_render_scale_floor(const int value, const int scale) {
    return value >> degrain_plane_scale_rshift(scale);
}

static inline int degrain_render_const_covered_width(const int coveredWidth, const int scaleX) {
#if defined(DEGRAIN_COVERED_WIDTH)
    return degrain_render_scale_covered(DEGRAIN_COVERED_WIDTH, scaleX);
#else
    return coveredWidth;
#endif
}

static inline int degrain_render_const_covered_height(const int coveredHeight, const int scaleY) {
#if defined(DEGRAIN_COVERED_HEIGHT)
    return degrain_render_scale_covered(DEGRAIN_COVERED_HEIGHT, scaleY);
#else
    return coveredHeight;
#endif
}

__kernel void kernel_degrain_build_temporal_mix_plan(
    __global float *temporalMixPlan,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    __global const float *temporalMixPrior,
    const int blockCount,
    const uint thsad,
    __global const uint *disableMaskPtr) {
    const int block = (int)get_global_id(0);
    if (block >= blockCount) {
        return;
    }
    const uint disableMask = disableMaskPtr[0];

    const float sourceConfidenceRaw = degrain_temporal_mix_prior_center(temporalMixPrior);
    float referenceConfidenceRaw[DEGRAIN_REFS];
    float confidenceTotal = sourceConfidenceRaw;
    for (int referenceDirection = 0; referenceDirection < DEGRAIN_REFS; referenceDirection++) {
        const float temporalMixPriorRef = degrain_temporal_mix_prior_ref(temporalMixPrior, referenceDirection);
        referenceConfidenceRaw[referenceDirection] = degrain_reference_mix_affinity(mv, sad, block, referenceDirection, thsad, degrain_ref_direction_disabled(disableMask, referenceDirection)) * temporalMixPriorRef;
        confidenceTotal += referenceConfidenceRaw[referenceDirection];
    }

    float referenceMixTotal = 0.0f;
    const float invTotal = (confidenceTotal > 0.0f) ? (1.0f / confidenceTotal) : 0.0f;
    const int planOffset = degrain_temporal_mix_plan_offset(block);
    for (int referenceDirection = 0; referenceDirection < DEGRAIN_REFS; referenceDirection++) {
        float referenceMixNorm = 0.0f;
        if (referenceConfidenceRaw[referenceDirection] > 0.0f) {
            referenceMixNorm = referenceConfidenceRaw[referenceDirection] * invTotal;
            referenceMixTotal += referenceMixNorm;
        }
        temporalMixPlan[planOffset + 1 + referenceDirection] = referenceMixNorm;
    }
    const float sourceMixNorm = max(1.0f - referenceMixTotal, 0.0f);
    temporalMixPlan[planOffset] = sourceMixNorm;
}

// degrain_degrain_block_sampleと同じ式で、ブロックごとの混合重み (src, 参照ごと) を求める。
// plan[block*(DEGRAIN_REFS+1)] = srcの重み、以降は参照ごとの重み (信頼度0以下の参照は0)。
__kernel void kernel_degrain_build_mix_plan_exact(
    __global float *mixPlan,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    __global const float *temporalMixPrior,
    const int blockCount,
    const uint thsad,
    __global const uint *disableMaskPtr) {
    const int block = (int)get_global_id(0);
    if (block >= blockCount) {
        return;
    }
    const uint disableMask = disableMaskPtr[0];
    const float sourceConfidenceRaw = degrain_temporal_mix_prior_center(temporalMixPrior);
    float referenceConfidenceRaw[DEGRAIN_REFS];
    float confidenceTotal = sourceConfidenceRaw;
    for (int referenceDirection = 0; referenceDirection < DEGRAIN_REFS; referenceDirection++) {
        const float temporalMixPriorRef = degrain_temporal_mix_prior_ref(temporalMixPrior, referenceDirection);
        referenceConfidenceRaw[referenceDirection] = degrain_reference_mix_affinity(mv, sad, block, referenceDirection, thsad, degrain_ref_direction_disabled(disableMask, referenceDirection)) * temporalMixPriorRef;
        confidenceTotal += referenceConfidenceRaw[referenceDirection];
    }
    const float invTotal = (confidenceTotal > 0.0f) ? (1.0f / confidenceTotal) : 0.0f;
    const int planOffset = block * (DEGRAIN_REFS + 1);
    mixPlan[planOffset] = sourceConfidenceRaw * invTotal;
    for (int referenceDirection = 0; referenceDirection < DEGRAIN_REFS; referenceDirection++) {
        mixPlan[planOffset + 1 + referenceDirection] = (referenceConfidenceRaw[referenceDirection] > 0.0f)
            ? referenceConfidenceRaw[referenceDirection] * invTotal : 0.0f;
    }
}

__kernel void kernel_degrain_scene_change_count(
    __global uint *sceneChangeCounts,
    __global const degrain_sad_t *sad,
    const int blockCount,
    const int temporalDirections,
    const uint thscd1,
    const uint baseDisableMask) {
    const int idx = (int)get_global_id(0);
    const int total = blockCount * temporalDirections;
#ifdef cl_khr_subgroups
    if (temporalDirections == 2) {
        uint hit0 = 0u;
        uint hit1 = 0u;
        if (idx < total) {
            const int refDirection = idx & 1;
            if (((baseDisableMask >> refDirection) & 1u) == 0u && sad[idx].sad > thscd1) {
                hit0 = (refDirection == 0) ? 1u : 0u;
                hit1 = (refDirection == 1) ? 1u : 0u;
            }
        }
        const uint sum0 = sub_group_reduce_add(hit0);
        const uint sum1 = sub_group_reduce_add(hit1);
        if (get_sub_group_local_id() == 0) {
            if (sum0 > 0u) atomic_add((volatile __global unsigned int *)&sceneChangeCounts[0], sum0);
            if (sum1 > 0u) atomic_add((volatile __global unsigned int *)&sceneChangeCounts[1], sum1);
        }
        return;
    }
#endif
    if (idx >= total) {
        return;
    }
    const int refDirection = idx % temporalDirections;
    if (((baseDisableMask >> refDirection) & 1u) != 0u) {
        return;
    }
    if (sad[idx].sad > thscd1) {
        atomic_inc((volatile __global unsigned int *)&sceneChangeCounts[refDirection]);
    }
}

__kernel void kernel_degrain_scene_change_mask(
    __global uint *disableMaskPtr,
    __global uint *sceneChangeCounts,
    const int temporalDirections,
    const uint baseDisableMask,
    const uint thscd2) {
    uint disableMask = baseDisableMask;
    for (int refDirection = 0; refDirection < temporalDirections; refDirection++) {
        const uint cnt = sceneChangeCounts[refDirection];
        // 次フレーム向けに自己ゼロクリアすることで毎フレームのclEnqueueFillBufferを不要にする。
        sceneChangeCounts[refDirection] = 0u;
        if (cnt > thscd2) {
            disableMask |= (1u << refDirection);
        }
    }
    disableMaskPtr[0] = disableMask;
}

__kernel void kernel_degrain_overlap_plane(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *ref0,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    __global const uchar *refBackward2,
    __global const uchar *refForward2,
    __global const uchar *refBackward3,
    __global const uchar *refForward3,
    __global const uchar *refBackward4,
    __global const uchar *refForward4,
    __global const uchar *refBackward5,
    __global const uchar *refForward5,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    __global const float *temporalMixPrior,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const int modeType,
    const int refDirection,
    const uint thsad,
    __global const uint *disableMaskPtr) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const uint disableMask = disableMaskPtr[0];

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
    const int fallback = degrain_pixel_load(cur, cur_pitch, width, height, x, y);
    const int scaleX = degrain_plane_scale_x(planeScaleX);
    const int scaleY = degrain_plane_scale_y(planeScaleY);
    const int renderBlockSize = degrain_render_const_block_size(blockSize);
    const int renderOverlap = degrain_render_const_overlap(overlap);
    const int renderStep = degrain_render_const_step(step);
    const int renderBlocksX = degrain_render_const_blocks_x(blocksX);
    const int renderBlocksY = degrain_render_const_blocks_y(blocksY);
    const int renderCoveredWidth = degrain_render_const_covered_width(coveredWidth, scaleX);
    const int renderCoveredHeight = degrain_render_const_covered_height(coveredHeight, scaleY);
    if (!degrain_is_covered_pixel(x, y, renderCoveredWidth, renderCoveredHeight)) {
        dst[y * dstPitch + x] = degrain_clamp_pixel(fallback);
        return;
    }

    const int planeBlockSizeX = max(degrain_render_scale_floor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrain_render_scale_floor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrain_render_scale_floor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrain_render_scale_floor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrain_render_scale_floor(renderStep, scaleX), 1);
    const int planeStepY = max(degrain_render_scale_floor(renderStep, scaleY), 1);
    const int primaryBlockX = min(x / planeStepX, renderBlocksX - 1);
    const int primaryBlockY = min(y / planeStepY, renderBlocksY - 1);
    const int usePrevBlockX = planeOverlapX > 0 && primaryBlockX > 0 && x < degrain_block_origin(primaryBlockX, planeStepX) + planeOverlapX;
    const int usePrevBlockY = planeOverlapY > 0 && primaryBlockY > 0 && y < degrain_block_origin(primaryBlockY, planeStepY) + planeOverlapY;
    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    degrain_window_accum_t sampleSum = degrain_window_accum_zero();
    degrain_window_accum_t weightSum = degrain_window_accum_zero();
    int sampleCount = 0;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int baseY = degrain_block_origin(blockY, planeStepY);
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int baseX = degrain_block_origin(blockX, planeStepX);
            const int localX = x - baseX;
            const int localY = y - baseY;
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY) {
                continue;
            }
            const float windowWeight = degrain_window_factor_rect_2d(
                x, y,
                baseX, baseY,
                planeBlockSizeX, planeBlockSizeY,
                planeOverlapX, planeOverlapY,
                blockX, blockY,
                renderBlocksX, renderBlocksY);

            const int block = blockY * renderBlocksX + blockX;
            int sample = degrain_pixel_load(cur, cur_pitch, width, height, x, y);
            if (modeType == DEGRAIN_MODE_COMPB || modeType == DEGRAIN_MODE_COMPF) {
                if (refDirection < DEGRAIN_REFS
                    && (((modeType == DEGRAIN_MODE_COMPB) && ((refDirection & 1) == 0))
                        || ((modeType == DEGRAIN_MODE_COMPF) && ((refDirection & 1) == 1)))) {
                    __global const uchar *ref = degrain_ref_plane_ptr_same_pitch(
                        refBackward1, refForward1,
                        refBackward2, refForward2,
                        refBackward3, refForward3,
                        refBackward4, refForward4,
                        refBackward5, refForward5,
                        refDirection);
                    sample = degrain_compensate_block_sample(
                        ref0, ref, cur_pitch,
                        width, height,
                        mv, sad,
                        block, refDirection, thsad, degrain_ref_direction_disabled(disableMask, refDirection),
                        planeScaleX, planeScaleY,
                        x, y);
                }
            } else {
                sample = degrain_degrain_block_sample(
                    cur, cur_pitch,
                    refBackward1, refForward1,
                    refBackward2, refForward2,
                    refBackward3, refForward3,
                    refBackward4, refForward4,
                    refBackward5, refForward5,
                    width, height,
                    mv, sad,
                    block, thsad,
                    disableMask,
                    temporalMixPrior,
                    planeScaleX, planeScaleY,
                    x, y);
            }
            degrain_accumulate_windowed_sample(&sampleSum, &weightSum, sample, windowWeight);
            sampleCount++;
        }
    }

    const int result = (sampleCount > 0) ? degrain_finalize_windowed_sample(sampleSum, weightSum, fallback) : fallback;
    dst[y * dstPitch + x] = degrain_clamp_pixel(result);
}

static inline void degrain_compensate_overlap_plane_ramp_generic(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *ref0,
    __global const uchar *ref,
    const int refDirection,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const uint thsad,
    const uint disableMask,
    __global const float *windowRamp,
    const int originX,
    const int originY,
    const int compactTopLeftBorder) {
    const int globalX = (int)get_global_id(0);
    const int globalY = (int)get_global_id(1);
    int x = originX + globalX;
    int y = originY + globalY;
    if (compactTopLeftBorder) {
        if (originX <= 0 || originY <= 0) {
            return;
        }
        const int compactScaleX = degrain_plane_scale_x(planeScaleX);
        const int compactScaleY = degrain_plane_scale_y(planeScaleY);
        const int compactStep = degrain_render_const_step(step);
        const int compactBlocksX = degrain_render_const_blocks_x(blocksX);
        const int compactBlocksY = degrain_render_const_blocks_y(blocksY);
        const int compactPlaneStepX = max(degrain_render_scale_floor(compactStep, compactScaleX), 1);
        const int compactPlaneStepY = max(degrain_render_scale_floor(compactStep, compactScaleY), 1);
        const int interiorEndX = min(width, compactBlocksX * compactPlaneStepX);
        const int interiorEndY = min(height, compactBlocksY * compactPlaneStepY);
        const int lowerHeight = max(height - originY, 0);
        const int rightBorderWidth = max(width - interiorEndX, 0);
        const int bottomBorderWidth = max(interiorEndX - originX, 0);
        const int borderIndex = globalX;
        const int topBorderPixels = width * originY;
        const int leftBorderPixels = originX * lowerHeight;
        const int rightBorderPixels = rightBorderWidth * lowerHeight;
        if (borderIndex < topBorderPixels) {
            x = borderIndex % width;
            y = borderIndex / width;
        } else if (borderIndex < topBorderPixels + leftBorderPixels) {
            const int leftBorderIndex = borderIndex - topBorderPixels;
            x = leftBorderIndex % originX;
            y = originY + leftBorderIndex / originX;
        } else if (borderIndex < topBorderPixels + leftBorderPixels + rightBorderPixels) {
            const int rightBorderIndex = borderIndex - topBorderPixels - leftBorderPixels;
            x = interiorEndX + rightBorderIndex % rightBorderWidth;
            y = originY + rightBorderIndex / rightBorderWidth;
        } else {
            const int bottomBorderIndex = borderIndex - topBorderPixels - leftBorderPixels - rightBorderPixels;
            if (bottomBorderWidth <= 0) {
                return;
            }
            x = originX + bottomBorderIndex % bottomBorderWidth;
            y = interiorEndY + bottomBorderIndex / bottomBorderWidth;
        }
    }
    if (x >= width || y >= height) {
        return;
    }

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
    const int fallback = degrain_pixel_load(cur, cur_pitch, width, height, x, y);
    const int scaleX = degrain_plane_scale_x(planeScaleX);
    const int scaleY = degrain_plane_scale_y(planeScaleY);
    const int renderBlockSize = degrain_render_const_block_size(blockSize);
    const int renderOverlap = degrain_render_const_overlap(overlap);
    const int renderStep = degrain_render_const_step(step);
    const int renderBlocksX = degrain_render_const_blocks_x(blocksX);
    const int renderBlocksY = degrain_render_const_blocks_y(blocksY);
    const int renderCoveredWidth = degrain_render_const_covered_width(coveredWidth, scaleX);
    const int renderCoveredHeight = degrain_render_const_covered_height(coveredHeight, scaleY);
    if (!degrain_is_covered_pixel(x, y, renderCoveredWidth, renderCoveredHeight)) {
        dst[y * dstPitch + x] = degrain_clamp_pixel(fallback);
        return;
    }

    const int planeBlockSizeX = max(degrain_render_scale_floor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrain_render_scale_floor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrain_render_scale_floor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrain_render_scale_floor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrain_render_scale_floor(renderStep, scaleX), 1);
    const int planeStepY = max(degrain_render_scale_floor(renderStep, scaleY), 1);
    // local=(16,16) かつ planeStep=planeOverlap=16 かつ group_id < blocks の場合は
    // ブロック番号と usePrevBlock の両方が workgroup 内で一様になるため、
    // mv/mixPlan のロードをスカラー化でき分岐発散も解消できる。
    const bool uniformBlock16X = (!compactTopLeftBorder && originX == 0 && planeStepX == 16 && planeOverlapX == 16
        && get_local_size(0) == 16 && (int)get_group_id(0) < renderBlocksX);
    const bool uniformBlock16Y = (!compactTopLeftBorder && originY == 0 && planeStepY == 16 && planeOverlapY == 16
        && get_local_size(1) == 16 && (int)get_group_id(1) < renderBlocksY);
    const int primaryBlockX = uniformBlock16X
        ? (int)get_group_id(0)
        : min((int)((uint)x / (uint)planeStepX), renderBlocksX - 1);
    const int primaryBlockY = uniformBlock16Y
        ? (int)get_group_id(1)
        : min((int)((uint)y / (uint)planeStepY), renderBlocksY - 1);
    const int primaryBaseX = degrain_block_origin(primaryBlockX, planeStepX);
    const int primaryBaseY = degrain_block_origin(primaryBlockY, planeStepY);
    const int primaryLocalX = x - primaryBaseX;
    const int primaryLocalY = y - primaryBaseY;
    const int primaryBlock = primaryBlockY * renderBlocksX + primaryBlockX;
    const int usePrevBlockX = uniformBlock16X
        ? (primaryBlockX > 0)
        : (planeOverlapX > 0 && primaryBlockX > 0 && primaryLocalX < planeOverlapX);
    const int usePrevBlockY = uniformBlock16Y
        ? (primaryBlockY > 0)
        : (planeOverlapY > 0 && primaryBlockY > 0 && primaryLocalY < planeOverlapY);
    const float wxPrev = usePrevBlockX ? windowRamp[primaryLocalX] : 0.0f;
    const float wyPrev = usePrevBlockY ? windowRamp[planeOverlapX + primaryLocalY] : 0.0f;
    const float wx[2] = { 1.0f - wxPrev, wxPrev };
    const float wy[2] = { 1.0f - wyPrev, wyPrev };

    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int localXs[2] = { primaryLocalX, primaryLocalX + planeStepX };
    const int localYs[2] = { primaryLocalY, primaryLocalY + planeStepY };
    const int blockRows[2] = { primaryBlock, primaryBlock - renderBlocksX };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;
    const int directionDisabled = degrain_ref_direction_disabled(disableMask, refDirection);

    float sampleSum = 0.0f;
    float weightSum = 0.0f;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int localY = localYs[byIndex];
        const int blockRow = blockRows[byIndex];
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int localX = localXs[bxIndex];
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY
                || blockX < 0 || blockX >= renderBlocksX || blockY < 0 || blockY >= renderBlocksY) {
                continue;
            }
            const int block = blockRow - bxIndex;
            const int sample = degrain_compensate_block_sample(
                ref0, ref, cur_pitch,
                width, height,
                mv, sad,
                block, refDirection, thsad, directionDisabled,
                planeScaleX, planeScaleY,
                x, y);
            degrain_accumulate_weighted_sample_fp32(&sampleSum, &weightSum, sample, wx[bxIndex] * wy[byIndex]);
        }
    }

    const int result = degrain_finalize_weighted_sample_fp32(sampleSum, weightSum, fallback);
    dst[y * dstPitch + x] = degrain_clamp_pixel(result);
}

__kernel void kernel_degrain_compensate_overlap_plane_ramp(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *ref0,
    __global const uchar *ref,
    const int refDirection,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const uint thsad,
    __global const uint *disableMaskPtr,
    __global const float *windowRamp) {
    const uint disableMask = disableMaskPtr[0];
    degrain_compensate_overlap_plane_ramp_generic(
        dst, dst_pitch,
        cur, cur_pitch,
        ref0, ref, refDirection,
        width, height,
        mv, sad,
        blocksX, blocksY,
        blockSize, overlap, step,
        coveredWidth, coveredHeight,
        planeScaleX, planeScaleY,
        thsad, disableMask,
        windowRamp,
        0, 0, 0);
}

__kernel void kernel_degrain_degrain_overlap_plane(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    __global const uchar *refBackward2,
    __global const uchar *refForward2,
    __global const uchar *refBackward3,
    __global const uchar *refForward3,
    __global const uchar *refBackward4,
    __global const uchar *refForward4,
    __global const uchar *refBackward5,
    __global const uchar *refForward5,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    __global const float *temporalMixPrior,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const uint thsad,
    __global const uint *disableMaskPtr) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const uint disableMask = disableMaskPtr[0];

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
    const int fallback = degrain_pixel_load(cur, cur_pitch, width, height, x, y);
    const int scaleX = degrain_plane_scale_x(planeScaleX);
    const int scaleY = degrain_plane_scale_y(planeScaleY);
    const int renderBlockSize = degrain_render_const_block_size(blockSize);
    const int renderOverlap = degrain_render_const_overlap(overlap);
    const int renderStep = degrain_render_const_step(step);
    const int renderBlocksX = degrain_render_const_blocks_x(blocksX);
    const int renderBlocksY = degrain_render_const_blocks_y(blocksY);
    const int renderCoveredWidth = degrain_render_const_covered_width(coveredWidth, scaleX);
    const int renderCoveredHeight = degrain_render_const_covered_height(coveredHeight, scaleY);
    if (!degrain_is_covered_pixel(x, y, renderCoveredWidth, renderCoveredHeight)) {
        dst[y * dstPitch + x] = degrain_clamp_pixel(fallback);
        return;
    }

    const int planeBlockSizeX = max(degrain_render_scale_floor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrain_render_scale_floor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrain_render_scale_floor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrain_render_scale_floor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrain_render_scale_floor(renderStep, scaleX), 1);
    const int planeStepY = max(degrain_render_scale_floor(renderStep, scaleY), 1);
    const int primaryBlockX = min(x / planeStepX, renderBlocksX - 1);
    const int primaryBlockY = min(y / planeStepY, renderBlocksY - 1);
    const int usePrevBlockX = planeOverlapX > 0 && primaryBlockX > 0 && x < degrain_block_origin(primaryBlockX, planeStepX) + planeOverlapX;
    const int usePrevBlockY = planeOverlapY > 0 && primaryBlockY > 0 && y < degrain_block_origin(primaryBlockY, planeStepY) + planeOverlapY;
    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    degrain_window_accum_t sampleSum = degrain_window_accum_zero();
    degrain_window_accum_t weightSum = degrain_window_accum_zero();
    int sampleCount = 0;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int baseY = degrain_block_origin(blockY, planeStepY);
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int baseX = degrain_block_origin(blockX, planeStepX);
            const int localX = x - baseX;
            const int localY = y - baseY;
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY) {
                continue;
            }
            const float windowWeight = degrain_window_factor_rect_2d(
                x, y,
                baseX, baseY,
                planeBlockSizeX, planeBlockSizeY,
                planeOverlapX, planeOverlapY,
                blockX, blockY,
                renderBlocksX, renderBlocksY);

            const int block = blockY * renderBlocksX + blockX;
            int sample = degrain_pixel_load(cur, cur_pitch, width, height, x, y);
            sample = degrain_degrain_block_sample(
                cur, cur_pitch,
                refBackward1, refForward1,
                refBackward2, refForward2,
                refBackward3, refForward3,
                refBackward4, refForward4,
                refBackward5, refForward5,
                width, height,
                mv, sad,
                block, thsad,
                disableMask,
                temporalMixPrior,
                planeScaleX, planeScaleY,
                x, y);
            degrain_accumulate_windowed_sample(&sampleSum, &weightSum, sample, windowWeight);
            sampleCount++;
        }
    }

    const int result = (sampleCount > 0) ? degrain_finalize_windowed_sample(sampleSum, weightSum, fallback) : fallback;
    dst[y * dstPitch + x] = degrain_clamp_pixel(result);
}

static inline void degrain_degrain_overlap_plane_preweighted_ramp_generic(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    __global const uchar *refBackward2,
    __global const uchar *refForward2,
    __global const uchar *refBackward3,
    __global const uchar *refForward3,
    __global const uchar *refBackward4,
    __global const uchar *refForward4,
    __global const uchar *refBackward5,
    __global const uchar *refForward5,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    __global const float *windowRamp,
    __global const float *temporalMixPlan,
    const int originX,
    const int originY,
    const int compactTopLeftBorder) {
    const int globalX = (int)get_global_id(0);
    const int globalY = (int)get_global_id(1);
    int x = originX + globalX;
    int y = originY + globalY;
    if (compactTopLeftBorder) {
        if (originX <= 0 || originY <= 0) {
            return;
        }
        const int compactScaleX = degrain_plane_scale_x(planeScaleX);
        const int compactScaleY = degrain_plane_scale_y(planeScaleY);
        const int compactStep = degrain_render_const_step(step);
        const int compactBlocksX = degrain_render_const_blocks_x(blocksX);
        const int compactBlocksY = degrain_render_const_blocks_y(blocksY);
        const int compactPlaneStepX = max(degrain_render_scale_floor(compactStep, compactScaleX), 1);
        const int compactPlaneStepY = max(degrain_render_scale_floor(compactStep, compactScaleY), 1);
        const int interiorEndX = min(width, compactBlocksX * compactPlaneStepX);
        const int interiorEndY = min(height, compactBlocksY * compactPlaneStepY);
        const int lowerHeight = max(height - originY, 0);
        const int rightBorderWidth = max(width - interiorEndX, 0);
        const int bottomBorderWidth = max(interiorEndX - originX, 0);
        const int borderIndex = globalX;
        const int topBorderPixels = width * originY;
        const int leftBorderPixels = originX * lowerHeight;
        const int rightBorderPixels = rightBorderWidth * lowerHeight;
        if (borderIndex < topBorderPixels) {
            x = borderIndex % width;
            y = borderIndex / width;
        } else if (borderIndex < topBorderPixels + leftBorderPixels) {
            const int leftBorderIndex = borderIndex - topBorderPixels;
            x = leftBorderIndex % originX;
            y = originY + leftBorderIndex / originX;
        } else if (borderIndex < topBorderPixels + leftBorderPixels + rightBorderPixels) {
            const int rightBorderIndex = borderIndex - topBorderPixels - leftBorderPixels;
            x = interiorEndX + rightBorderIndex % rightBorderWidth;
            y = originY + rightBorderIndex / rightBorderWidth;
        } else {
            const int bottomBorderIndex = borderIndex - topBorderPixels - leftBorderPixels - rightBorderPixels;
            if (bottomBorderWidth <= 0) {
                return;
            }
            x = originX + bottomBorderIndex % bottomBorderWidth;
            y = interiorEndY + bottomBorderIndex / bottomBorderWidth;
        }
    }
    if (x >= width || y >= height) {
        return;
    }

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
    const int fallback = degrain_pixel_load(cur, cur_pitch, width, height, x, y);
    const int scaleX = degrain_plane_scale_x(planeScaleX);
    const int scaleY = degrain_plane_scale_y(planeScaleY);
    const int renderBlockSize = degrain_render_const_block_size(blockSize);
    const int renderOverlap = degrain_render_const_overlap(overlap);
    const int renderStep = degrain_render_const_step(step);
    const int renderBlocksX = degrain_render_const_blocks_x(blocksX);
    const int renderBlocksY = degrain_render_const_blocks_y(blocksY);
    const int renderCoveredWidth = degrain_render_const_covered_width(coveredWidth, scaleX);
    const int renderCoveredHeight = degrain_render_const_covered_height(coveredHeight, scaleY);
    if (!degrain_is_covered_pixel(x, y, renderCoveredWidth, renderCoveredHeight)) {
        dst[y * dstPitch + x] = degrain_clamp_pixel(fallback);
        return;
    }

    const int planeBlockSizeX = max(degrain_render_scale_floor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrain_render_scale_floor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrain_render_scale_floor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrain_render_scale_floor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrain_render_scale_floor(renderStep, scaleX), 1);
    const int planeStepY = max(degrain_render_scale_floor(renderStep, scaleY), 1);
    // local=(16,16) かつ planeStep=planeOverlap=16 かつ group_id < blocks の場合は
    // ブロック番号と usePrevBlock の両方が workgroup 内で一様になるため、
    // mv/mixPlan のロードをスカラー化でき分岐発散も解消できる。
    const bool uniformBlock16X = (!compactTopLeftBorder && originX == 0 && planeStepX == 16 && planeOverlapX == 16
        && get_local_size(0) == 16 && (int)get_group_id(0) < renderBlocksX);
    const bool uniformBlock16Y = (!compactTopLeftBorder && originY == 0 && planeStepY == 16 && planeOverlapY == 16
        && get_local_size(1) == 16 && (int)get_group_id(1) < renderBlocksY);
    const int primaryBlockX = uniformBlock16X
        ? (int)get_group_id(0)
        : min((int)((uint)x / (uint)planeStepX), renderBlocksX - 1);
    const int primaryBlockY = uniformBlock16Y
        ? (int)get_group_id(1)
        : min((int)((uint)y / (uint)planeStepY), renderBlocksY - 1);
    const int primaryBaseX = degrain_block_origin(primaryBlockX, planeStepX);
    const int primaryBaseY = degrain_block_origin(primaryBlockY, planeStepY);
    const int primaryLocalX = x - primaryBaseX;
    const int primaryLocalY = y - primaryBaseY;
    const int primaryBlock = primaryBlockY * renderBlocksX + primaryBlockX;
    const int usePrevBlockX = uniformBlock16X
        ? (primaryBlockX > 0)
        : (planeOverlapX > 0 && primaryBlockX > 0 && primaryLocalX < planeOverlapX);
    const int usePrevBlockY = uniformBlock16Y
        ? (primaryBlockY > 0)
        : (planeOverlapY > 0 && primaryBlockY > 0 && primaryLocalY < planeOverlapY);
    const float wxPrev = usePrevBlockX ? windowRamp[primaryLocalX] : 0.0f;
    const float wyPrev = usePrevBlockY ? windowRamp[planeOverlapX + primaryLocalY] : 0.0f;
    const float wx[2] = { 1.0f - wxPrev, wxPrev };
    const float wy[2] = { 1.0f - wyPrev, wyPrev };

    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int localXs[2] = { primaryLocalX, primaryLocalX + planeStepX };
    const int localYs[2] = { primaryLocalY, primaryLocalY + planeStepY };
    const int blockRows[2] = { primaryBlock, primaryBlock - renderBlocksX };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    float sampleSum = 0.0f;
    float weightSum = 0.0f;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int localY = localYs[byIndex];
        const int blockRow = blockRows[byIndex];
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int localX = localXs[bxIndex];
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY
                || blockX < 0 || blockX >= renderBlocksX || blockY < 0 || blockY >= renderBlocksY) {
                continue;
            }
            const int block = blockRow - bxIndex;
            const int sample = degrain_apply_temporal_mix_plan_same_pitch(
                cur, cur_pitch,
                refBackward1, refForward1,
                refBackward2, refForward2,
                refBackward3, refForward3,
                refBackward4, refForward4,
                refBackward5, refForward5,
                width, height,
                mv, block, temporalMixPlan,
                planeScaleX, planeScaleY,
                x, y);
            degrain_accumulate_weighted_sample_fp32(&sampleSum, &weightSum, sample, wx[bxIndex] * wy[byIndex]);
        }
    }

    const int result = degrain_finalize_weighted_sample_fp32(sampleSum, weightSum, fallback);
    dst[y * dstPitch + x] = degrain_clamp_pixel(result);
}

__kernel void kernel_degrain_degrain_overlap_plane_preweighted_ramp(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    __global const uchar *refBackward2,
    __global const uchar *refForward2,
    __global const uchar *refBackward3,
    __global const uchar *refForward3,
    __global const uchar *refBackward4,
    __global const uchar *refForward4,
    __global const uchar *refBackward5,
    __global const uchar *refForward5,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    __global const float *windowRamp,
    __global const float *temporalMixPlan) {
    degrain_degrain_overlap_plane_preweighted_ramp_generic(
        dst, dst_pitch,
        cur, cur_pitch,
        refBackward1, refForward1,
        refBackward2, refForward2,
        refBackward3, refForward3,
        refBackward4, refForward4,
        refBackward5, refForward5,
        width, height,
        mv,
        blocksX, blocksY,
        blockSize, overlap, step,
        coveredWidth, coveredHeight,
        planeScaleX, planeScaleY,
        windowRamp, temporalMixPlan,
        0, 0, 0);
}

static inline void degrain_degrain_overlap_plane_ramp_generic(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    __global const uchar *refBackward2,
    __global const uchar *refForward2,
    __global const uchar *refBackward3,
    __global const uchar *refForward3,
    __global const uchar *refBackward4,
    __global const uchar *refForward4,
    __global const uchar *refBackward5,
    __global const uchar *refForward5,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    __global const float *temporalMixPrior,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    __global const float *windowRamp,
    const uint thsad,
    const uint disableMask,
    const int originX,
    const int originY,
    const int compactTopLeftBorder,
    const int useMixPlan,
    __global const float *mixPlan) {
    const int globalX = (int)get_global_id(0);
    const int globalY = (int)get_global_id(1);
    int x = originX + globalX;
    int y = originY + globalY;
    if (compactTopLeftBorder) {
        if (originX <= 0 || originY <= 0) {
            return;
        }
        const int compactScaleX = degrain_plane_scale_x(planeScaleX);
        const int compactScaleY = degrain_plane_scale_y(planeScaleY);
        const int compactStep = degrain_render_const_step(step);
        const int compactBlocksX = degrain_render_const_blocks_x(blocksX);
        const int compactBlocksY = degrain_render_const_blocks_y(blocksY);
        const int compactPlaneStepX = max(degrain_render_scale_floor(compactStep, compactScaleX), 1);
        const int compactPlaneStepY = max(degrain_render_scale_floor(compactStep, compactScaleY), 1);
        const int interiorEndX = min(width, compactBlocksX * compactPlaneStepX);
        const int interiorEndY = min(height, compactBlocksY * compactPlaneStepY);
        const int lowerHeight = max(height - originY, 0);
        const int rightBorderWidth = max(width - interiorEndX, 0);
        const int bottomBorderWidth = max(interiorEndX - originX, 0);
        const int borderIndex = globalX;
        const int topBorderPixels = width * originY;
        const int leftBorderPixels = originX * lowerHeight;
        const int rightBorderPixels = rightBorderWidth * lowerHeight;
        if (borderIndex < topBorderPixels) {
            x = borderIndex % width;
            y = borderIndex / width;
        } else if (borderIndex < topBorderPixels + leftBorderPixels) {
            const int leftBorderIndex = borderIndex - topBorderPixels;
            x = leftBorderIndex % originX;
            y = originY + leftBorderIndex / originX;
        } else if (borderIndex < topBorderPixels + leftBorderPixels + rightBorderPixels) {
            const int rightBorderIndex = borderIndex - topBorderPixels - leftBorderPixels;
            x = interiorEndX + rightBorderIndex % rightBorderWidth;
            y = originY + rightBorderIndex / rightBorderWidth;
        } else {
            const int bottomBorderIndex = borderIndex - topBorderPixels - leftBorderPixels - rightBorderPixels;
            if (bottomBorderWidth <= 0) {
                return;
            }
            x = originX + bottomBorderIndex % bottomBorderWidth;
            y = interiorEndY + bottomBorderIndex / bottomBorderWidth;
        }
    }
    if (x >= width || y >= height) {
        return;
    }

    const int dstPitch = dst_pitch / (int)sizeof(TypePixel);
    const int fallback = degrain_pixel_load(cur, cur_pitch, width, height, x, y);
    const int scaleX = degrain_plane_scale_x(planeScaleX);
    const int scaleY = degrain_plane_scale_y(planeScaleY);
    const int renderBlockSize = degrain_render_const_block_size(blockSize);
    const int renderOverlap = degrain_render_const_overlap(overlap);
    const int renderStep = degrain_render_const_step(step);
    const int renderBlocksX = degrain_render_const_blocks_x(blocksX);
    const int renderBlocksY = degrain_render_const_blocks_y(blocksY);
    const int renderCoveredWidth = degrain_render_const_covered_width(coveredWidth, scaleX);
    const int renderCoveredHeight = degrain_render_const_covered_height(coveredHeight, scaleY);
    if (!degrain_is_covered_pixel(x, y, renderCoveredWidth, renderCoveredHeight)) {
        dst[y * dstPitch + x] = degrain_clamp_pixel(fallback);
        return;
    }

    const int planeBlockSizeX = max(degrain_render_scale_floor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrain_render_scale_floor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrain_render_scale_floor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrain_render_scale_floor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrain_render_scale_floor(renderStep, scaleX), 1);
    const int planeStepY = max(degrain_render_scale_floor(renderStep, scaleY), 1);
    // local=(16,16) かつ planeStep=planeOverlap=16 かつ group_id < blocks の場合は
    // ブロック番号と usePrevBlock の両方が workgroup 内で一様になるため、
    // mv/mixPlan のロードをスカラー化でき分岐発散も解消できる。
    const bool uniformBlock16X = (!compactTopLeftBorder && originX == 0 && planeStepX == 16 && planeOverlapX == 16
        && get_local_size(0) == 16 && (int)get_group_id(0) < renderBlocksX);
    const bool uniformBlock16Y = (!compactTopLeftBorder && originY == 0 && planeStepY == 16 && planeOverlapY == 16
        && get_local_size(1) == 16 && (int)get_group_id(1) < renderBlocksY);
    const int primaryBlockX = uniformBlock16X
        ? (int)get_group_id(0)
        : min((int)((uint)x / (uint)planeStepX), renderBlocksX - 1);
    const int primaryBlockY = uniformBlock16Y
        ? (int)get_group_id(1)
        : min((int)((uint)y / (uint)planeStepY), renderBlocksY - 1);
    const int primaryBaseX = degrain_block_origin(primaryBlockX, planeStepX);
    const int primaryBaseY = degrain_block_origin(primaryBlockY, planeStepY);
    const int primaryLocalX = x - primaryBaseX;
    const int primaryLocalY = y - primaryBaseY;
    const int primaryBlock = primaryBlockY * renderBlocksX + primaryBlockX;
    const int usePrevBlockX = uniformBlock16X
        ? (primaryBlockX > 0)
        : (planeOverlapX > 0 && primaryBlockX > 0 && primaryLocalX < planeOverlapX);
    const int usePrevBlockY = uniformBlock16Y
        ? (primaryBlockY > 0)
        : (planeOverlapY > 0 && primaryBlockY > 0 && primaryLocalY < planeOverlapY);
    const float wxPrev = usePrevBlockX ? windowRamp[primaryLocalX] : 0.0f;
    const float wyPrev = usePrevBlockY ? windowRamp[planeOverlapX + primaryLocalY] : 0.0f;
    const float wx[2] = { 1.0f - wxPrev, wxPrev };
    const float wy[2] = { 1.0f - wyPrev, wyPrev };

    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int localXs[2] = { primaryLocalX, primaryLocalX + planeStepX };
    const int localYs[2] = { primaryLocalY, primaryLocalY + planeStepY };
    const int blockRows[2] = { primaryBlock, primaryBlock - renderBlocksX };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    float sampleSum = 0.0f;
    float weightSum = 0.0f;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int localY = localYs[byIndex];
        const int blockRow = blockRows[byIndex];
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int localX = localXs[bxIndex];
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY
                || blockX < 0 || blockX >= renderBlocksX || blockY < 0 || blockY >= renderBlocksY) {
                continue;
            }
            const int block = blockRow - bxIndex;
            // useMixPlan をコンパイル時定数で渡すことで _plan 版から sad 参照経路を完全に除去する。
            const int sample = useMixPlan
                ? degrain_degrain_block_sample_plan_cur(
                    fallback, cur_pitch,
                    refBackward1, refForward1,
                    refBackward2, refForward2,
                    refBackward3, refForward3,
                    refBackward4, refForward4,
                    refBackward5, refForward5,
                    width, height,
                    mv, block, mixPlan,
                    scaleX, scaleY,
                    x, y)
                : degrain_degrain_block_sample(
                    cur, cur_pitch,
                    refBackward1, refForward1,
                    refBackward2, refForward2,
                    refBackward3, refForward3,
                    refBackward4, refForward4,
                    refBackward5, refForward5,
                    width, height,
                    mv, sad, block, thsad, disableMask,
                    temporalMixPrior,
                    scaleX, scaleY,
                    x, y);
            degrain_accumulate_weighted_sample_fp32(&sampleSum, &weightSum, sample, wx[bxIndex] * wy[byIndex]);
        }
    }

    const int result = degrain_finalize_weighted_sample_fp32(sampleSum, weightSum, fallback);
    dst[y * dstPitch + x] = degrain_clamp_pixel(result);
}

__kernel void kernel_degrain_degrain_overlap_plane_ramp(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    __global const uchar *refBackward2,
    __global const uchar *refForward2,
    __global const uchar *refBackward3,
    __global const uchar *refForward3,
    __global const uchar *refBackward4,
    __global const uchar *refForward4,
    __global const uchar *refBackward5,
    __global const uchar *refForward5,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    __global const float *temporalMixPrior,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    __global const float *windowRamp,
    const uint thsad,
    __global const uint *disableMaskPtr) {
    const uint disableMask = disableMaskPtr[0];
    degrain_degrain_overlap_plane_ramp_generic(
        dst, dst_pitch,
        cur, cur_pitch,
        refBackward1, refForward1,
        refBackward2, refForward2,
        refBackward3, refForward3,
        refBackward4, refForward4,
        refBackward5, refForward5,
        width, height,
        mv, sad, temporalMixPrior,
        blocksX, blocksY,
        blockSize, overlap, step,
        coveredWidth, coveredHeight,
        planeScaleX, planeScaleY,
        windowRamp, thsad, disableMask,
        0, 0, 0, 0, (__global const float *)0);
}

// 8bit / refs==2 / pel<=1 / blockSize==32 / overlap==16 / step==16 / scale==1 向け高速パス:
// local=(4,16) で16x16重複タイルを64スレッド(1スレッド横4画素)で処理し、
// 4重複ブロックの MV/mixPlan/windowRamp を SLM へ1回だけキャッシュしつつ、
// 同一MVを持つ参照画素ロードを最大4ブロック間で共有する (演算・丸め順序は従来版と完全一致)。
#if DEGRAIN_REFS == 2 && DEGRAIN_PEL <= 1
static inline uchar4 degrain_load_u8x4_mirror(
    __global const uchar *ref,
    const int pitch,
    const int width,
    const int height,
    const int x,
    const int y) {
    const int ry = degrain_mirror_coord(y, height);
    __global const uchar *row = ref + ry * pitch;
    if (x >= 0 && x <= width - 4) {
        // xは4の倍数+dxのため、(x&3)は同一MVのworkgroup内で一様になり分岐発散しない。
        // uchar*へのvload4が1Bロード4回へ展開されるのを防ぎ、4B整列uintロードへ置換する。
        const int ax = x & ~3;
        const int sh = (x & 3) << 3;
        const __global uint *p = (const __global uint *)(row + ax);
        if (sh == 0) {
            return as_uchar4(p[0]);
        }
        if (ax + 8 <= pitch) {
            const uint2 w = vload2(0, p);
            return as_uchar4((w.x >> sh) | (w.y << (32 - sh)));
        }
        return vload4(0, row + x);
    }
    return (uchar4)(
        row[degrain_mirror_coord(x + 0, width)],
        row[degrain_mirror_coord(x + 1, width)],
        row[degrain_mirror_coord(x + 2, width)],
        row[degrain_mirror_coord(x + 3, width)]);
}
#endif

__attribute__((reqd_work_group_size(4, 16, 1)))
#ifdef cl_intel_required_subgroup_size
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void kernel_degrain_degrain_overlap_plane_ramp_plan_u8x4(
    __global uchar *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    const int blocksX,
    const int blocksY,
    const int coveredWidth,
    const int coveredHeight,
    __global const float *windowRamp,
    __global const float *mixPlan) {
#if DEGRAIN_REFS == 2 && DEGRAIN_PEL <= 1
    // 1WG=16x64タイル(縦4つの16x16 MVブロック)とし、1サブグループ(16スレッド)=1 MVブロックに対応させる。
    // これによりWG数・barrier数・windowRamp読込を1/4、縦隣接ブロックのmixPlan/mv重複読込を削減し、
    // 同一サブグループ内のMV分岐発散をゼロにする。
    __local float lSrcW[5][2];
    __local float lRefW[5][2][2];
    __local short lDx[5][2][2];
    __local short lDy[5][2][2];
    __local float lRampX[16];
    __local float lRampY[16];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int lid = ly * 4 + lx;
    const int gx = (int)get_group_id(0);
    const int gyGroup = (int)get_group_id(1);
    const int renderBlocksX = degrain_render_const_blocks_x(blocksX);
    const int renderBlocksY = degrain_render_const_blocks_y(blocksY);
    const int renderCoveredWidth = degrain_render_const_covered_width(coveredWidth, 1);
    const int renderCoveredHeight = degrain_render_const_covered_height(coveredHeight, 1);

    if (lid < 10) {
        const int r = lid >> 1;
        const int bx = lid & 1;
        const int blkX = gx - bx;
        const int blkY = gyGroup * 4 - 1 + r;
        float sw = 1.0f, rw0 = 0.0f, rw1 = 0.0f;
        short dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
        if (blkX >= 0 && blkX < renderBlocksX && blkY >= 0 && blkY < renderBlocksY) {
            const int blk = blkY * renderBlocksX + blkX;
            const int pOff = blk * 3;
            sw = mixPlan[pOff + 0];
            rw0 = mixPlan[pOff + 1];
            rw1 = mixPlan[pOff + 2];
            if (rw0 > 0.0f) {
                const degrain_mv_t m0 = mv[blk * 2 + 0];
                dx0 = m0.dx;
                dy0 = m0.dy;
            }
            if (rw1 > 0.0f) {
                const degrain_mv_t m1 = mv[blk * 2 + 1];
                dx1 = m1.dx;
                dy1 = m1.dy;
            }
        }
        lSrcW[r][bx] = sw;
        lRefW[r][bx][0] = rw0;
        lRefW[r][bx][1] = rw1;
        lDx[r][bx][0] = dx0;
        lDy[r][bx][0] = dy0;
        lDx[r][bx][1] = dx1;
        lDy[r][bx][1] = dy1;
    }
    if (lid < 16) {
        lRampX[lid] = windowRamp[lid];
        lRampY[lid] = windowRamp[16 + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int subY = ly >> 2;
    const int rowGroup = ly & 3;
    const int gy = gyGroup * 4 + subY;
    const int x = gx * 16 + lx * 4;
    const int yBase = gy * 16 + rowGroup * 4;

    const bool fastUniform = (gx < renderBlocksX) && (gy < renderBlocksY)
        && ((gx * 16 + 16) <= min(width, renderCoveredWidth))
        && ((gy * 16 + 16) <= min(height, renderCoveredHeight));
    if (fastUniform) {
        const int usePrevX = (gx > 0);
        const int usePrevY = (gy > 0);
        const int blockCountX = usePrevX ? 2 : 1;
        const int blockCountY = usePrevY ? 2 : 1;
        const int rCur = subY + 1;
        const int rPrv = subY;

        // 各参照方向でアクティブな全ブロックの (dx, dy) が一致するか判定し、一致時はロードを1回に統合する。
        // レジスタ圧迫によるSIMD8落ちを防ぐため、ブロック係数はSLMから直接参照する。
        int anyRef0 = 0, sameMV0 = 1, sharedDx0 = 0, sharedDy0 = 0;
        int anyRef1 = 0, sameMV1 = 1, sharedDx1 = 0, sharedDy1 = 0;
        const float sw0 = lSrcW[rCur][0];
        const float rw0_0 = lRefW[rCur][0][0];
        const float rw1_0 = lRefW[rCur][0][1];
        int sameMix = 1;
        for (int by = 0; by < blockCountY; by++) {
            const int rIdx = (by == 0) ? rCur : rPrv;
            for (int bx = 0; bx < blockCountX; bx++) {
                const float sw = lSrcW[rIdx][bx];
                const float rw0 = lRefW[rIdx][bx][0];
                const float rw1 = lRefW[rIdx][bx][1];
                if (sw != sw0 || rw0 != rw0_0 || rw1 != rw1_0) {
                    sameMix = 0;
                }
                if (rw0 > 0.0f) {
                    const int dx = (int)lDx[rIdx][bx][0];
                    const int dy = (int)lDy[rIdx][bx][0];
                    if (!anyRef0) {
                        anyRef0 = 1;
                        sharedDx0 = dx;
                        sharedDy0 = dy;
                    } else if (dx != sharedDx0 || dy != sharedDy0) {
                        sameMV0 = 0;
                    }
                }
                if (rw1 > 0.0f) {
                    const int dx = (int)lDx[rIdx][bx][1];
                    const int dy = (int)lDy[rIdx][bx][1];
                    if (!anyRef1) {
                        anyRef1 = 1;
                        sharedDx1 = dx;
                        sharedDy1 = dy;
                    } else if (dx != sharedDx1 || dy != sharedDy1) {
                        sameMV1 = 0;
                    }
                }
            }
        }

        if (sameMV0 && sameMV1 && !anyRef0 && !anyRef1 && sameMix && sw0 == 1.0f) {
            #pragma unroll
            for (int row = 0; row < 4; row++) {
                const int y = yBase + row;
                *((__global uint *)(dst + y * dst_pitch + x)) = *((__global const uint *)(cur + y * cur_pitch + x));
            }
            return;
        }

        const float4 wxPrev = usePrevX
            ? (float4)(lRampX[lx * 4 + 0], lRampX[lx * 4 + 1], lRampX[lx * 4 + 2], lRampX[lx * 4 + 3])
            : (float4)0.0f;
        const float4 wx0 = (float4)1.0f - wxPrev;

        // degrain_load_u8x4_mirrorのインライン展開を4箇所に抑え、SIMD16を維持する。
#if __OPENCL_C_VERSION__ >= 200
        __attribute__((opencl_unroll_hint(1)))
#endif
        for (int row = 0; row < 4; row++) {
            const int y = yBase + row;
            const int localY = rowGroup * 4 + row;
            const uint curU = *((__global const uint *)(cur + y * cur_pitch + x));
            uint sharedR0U = 0u;
            if (anyRef0 && sameMV0) {
                sharedR0U = as_uint(degrain_load_u8x4_mirror(refBackward1, cur_pitch, width, height, x + sharedDx0, y + sharedDy0));
            }
            uint sharedR1U = 0u;
            if (anyRef1 && sameMV1) {
                sharedR1U = as_uint(degrain_load_u8x4_mirror(refForward1, cur_pitch, width, height, x + sharedDx1, y + sharedDy1));
            }

            if (sameMV0 && sameMV1) {
                const float4 curF = convert_float4(as_uchar4(curU));
                const float4 sharedR0 = convert_float4(as_uchar4(sharedR0U));
                const float4 sharedR1 = convert_float4(as_uchar4(sharedR1U));
                if (sameMix) {
                    // 4ブロックの混合重みが全一致なら4ブロックとも同じ整数値に丸められるため、
                    // オーバーラップ加重平均とweightSum除算を省略してもbit-exactになる。
                    const float4 mixed = fma(sharedR1, (float4)rw1_0, fma(sharedR0, (float4)rw0_0, curF * sw0));
                    *((__global uint *)(dst + y * dst_pitch + x)) = as_uint(convert_uchar4(clamp(convert_int4_rte(mixed), (int4)0, (int4)255)));
                    continue;
                }
                const float wyPrev = usePrevY ? lRampY[localY] : 0.0f;
                const float wy0 = 1.0f - wyPrev;
                float4 sampleSum = (float4)0.0f;
                float4 weightSum = (float4)0.0f;
                // 4ブロック同時展開とprivate配列(wy[2])によるレジスタスピルを避け、逐次累積する。
#if __OPENCL_C_VERSION__ >= 200
                __attribute__((opencl_unroll_hint(1)))
#endif
                for (int by = 0; by < blockCountY; by++) {
                    const int rIdx = (by == 0) ? rCur : rPrv;
                    const float wyVal = (by == 0) ? wy0 : wyPrev;
#if __OPENCL_C_VERSION__ >= 200
                    __attribute__((opencl_unroll_hint(1)))
#endif
                    for (int bx = 0; bx < blockCountX; bx++) {
                        const float4 mixed = fma(sharedR1, (float4)lRefW[rIdx][bx][1], fma(sharedR0, (float4)lRefW[rIdx][bx][0], curF * lSrcW[rIdx][bx]));
                        const int4 sampleI = clamp(convert_int4_rte(mixed), (int4)0, (int4)255);
                        const float4 w = ((bx == 0) ? wx0 : wxPrev) * wyVal;
                        sampleSum = fma(convert_float4(sampleI), w, sampleSum);
                        weightSum += w;
                    }
                }
                const int4 finalI = convert_int4_rte(sampleSum / weightSum);
                *((__global uint *)(dst + y * dst_pitch + x)) = as_uint(convert_uchar4(clamp(finalI, (int4)0, (int4)255)));
                continue;
            }

            const float wyPrev = usePrevY ? lRampY[localY] : 0.0f;
            const float wy0 = 1.0f - wyPrev;
            float4 sampleSum = (float4)0.0f;
            float4 weightSum = (float4)0.0f;
#if __OPENCL_C_VERSION__ >= 200
            __attribute__((opencl_unroll_hint(1)))
#endif
            for (int by = 0; by < blockCountY; by++) {
                const int rIdx = (by == 0) ? rCur : rPrv;
                const float wyVal = (by == 0) ? wy0 : wyPrev;
#if __OPENCL_C_VERSION__ >= 200
                __attribute__((opencl_unroll_hint(1)))
#endif
                for (int bx = 0; bx < blockCountX; bx++) {
                    float4 mixed = convert_float4(as_uchar4(curU)) * lSrcW[rIdx][bx];
                    const float rw0 = lRefW[rIdx][bx][0];
                    if (rw0 > 0.0f) {
                        const uchar4 r0U = sameMV0 ? as_uchar4(sharedR0U)
                            : degrain_load_u8x4_mirror(refBackward1, cur_pitch, width, height, x + (int)lDx[rIdx][bx][0], y + (int)lDy[rIdx][bx][0]);
                        mixed = fma(convert_float4(r0U), (float4)rw0, mixed);
                    }
                    const float rw1 = lRefW[rIdx][bx][1];
                    if (rw1 > 0.0f) {
                        const uchar4 r1U = sameMV1 ? as_uchar4(sharedR1U)
                            : degrain_load_u8x4_mirror(refForward1, cur_pitch, width, height, x + (int)lDx[rIdx][bx][1], y + (int)lDy[rIdx][bx][1]);
                        mixed = fma(convert_float4(r1U), (float4)rw1, mixed);
                    }
                    const int4 sampleI = clamp(convert_int4_rte(mixed), (int4)0, (int4)255);
                    const float4 w = ((bx == 0) ? wx0 : wxPrev) * wyVal;
                    sampleSum = fma(convert_float4(sampleI), w, sampleSum);
                    weightSum += w;
                }
            }
            const int4 finalI = convert_int4_rte(sampleSum / weightSum);
            *((__global uint *)(dst + y * dst_pitch + x)) = as_uint(convert_uchar4(clamp(finalI, (int4)0, (int4)255)));
        }
        return;
    }

    // 右端・下端など非一様タイルのみ画素単位で厳密フォールバック
    const int baseX = gx * 16 + lx * 4;
#if __OPENCL_C_VERSION__ >= 200
    __attribute__((opencl_unroll_hint(1)))
#endif
    for (int row = 0; row < 4; row++) {
        const int y = yBase + row;
        if (y >= height) {
            break;
        }
#if __OPENCL_C_VERSION__ >= 200
        __attribute__((opencl_unroll_hint(1)))
#endif
        for (int px = 0; px < 4; px++) {
            const int pxCoord = baseX + px;
            if (pxCoord >= width) {
                break;
            }
            const int fallback = (int)cur[y * cur_pitch + pxCoord];
            if (!degrain_is_covered_pixel(pxCoord, y, renderCoveredWidth, renderCoveredHeight)) {
                dst[y * dst_pitch + pxCoord] = (uchar)fallback;
                continue;
            }
            const int primaryBlockX = min(pxCoord >> 4, renderBlocksX - 1);
            const int primaryBlockY = min(y >> 4, renderBlocksY - 1);
            const int primaryLocalX = pxCoord - (primaryBlockX << 4);
            const int primaryLocalY = y - (primaryBlockY << 4);
            const int primaryBlock = primaryBlockY * renderBlocksX + primaryBlockX;
            const int usePrevBlockX = (primaryBlockX > 0 && primaryLocalX < 16);
            const int usePrevBlockY = (primaryBlockY > 0 && primaryLocalY < 16);
            const float wxPrev = usePrevBlockX ? windowRamp[primaryLocalX] : 0.0f;
            const float wyPrev = usePrevBlockY ? windowRamp[16 + primaryLocalY] : 0.0f;
            const float wx0S = 1.0f - wxPrev;
            const float wy0S = 1.0f - wyPrev;
            const int blockCountX = usePrevBlockX ? 2 : 1;
            const int blockCountY = usePrevBlockY ? 2 : 1;
            float sampleSum = 0.0f;
            float weightSum = 0.0f;
#if __OPENCL_C_VERSION__ >= 200
            __attribute__((opencl_unroll_hint(1)))
#endif
            for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
                const int localY = primaryLocalY + byIndex * 16;
                const int blockY = primaryBlockY - byIndex;
                const int blockRow = primaryBlock - byIndex * renderBlocksX;
                const float wyS = (byIndex == 0) ? wy0S : wyPrev;
#if __OPENCL_C_VERSION__ >= 200
                __attribute__((opencl_unroll_hint(1)))
#endif
                for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
                    const int localX = primaryLocalX + bxIndex * 16;
                    const int blockX = primaryBlockX - bxIndex;
                    if (localX < 0 || localX >= 32 || localY < 0 || localY >= 32
                        || blockX < 0 || blockX >= renderBlocksX || blockY < 0 || blockY >= renderBlocksY) {
                        continue;
                    }
                    const int block = blockRow - bxIndex;
                    const int pOff = block * 3;
                    float mixedValue = (float)fallback * mixPlan[pOff];
                    const float rw0 = mixPlan[pOff + 1];
                    if (rw0 > 0.0f) {
                        const degrain_mv_t m0 = mv[block * 2 + 0];
                        const int rx = degrain_mirror_coord(pxCoord + (int)m0.dx, width);
                        const int ry = degrain_mirror_coord(y + (int)m0.dy, height);
                        mixedValue = fma((float)refBackward1[ry * cur_pitch + rx], rw0, mixedValue);
                    }
                    const float rw1 = mixPlan[pOff + 2];
                    if (rw1 > 0.0f) {
                        const degrain_mv_t m1 = mv[block * 2 + 1];
                        const int rx = degrain_mirror_coord(pxCoord + (int)m1.dx, width);
                        const int ry = degrain_mirror_coord(y + (int)m1.dy, height);
                        mixedValue = fma((float)refForward1[ry * cur_pitch + rx], rw1, mixedValue);
                    }
                    const int sample = clamp(convert_int_rte(mixedValue), 0, 255);
                    degrain_accumulate_weighted_sample_fp32(&sampleSum, &weightSum, sample, ((bxIndex == 0) ? wx0S : wxPrev) * wyS);
                }
            }
            const int result = degrain_finalize_weighted_sample_fp32(sampleSum, weightSum, fallback);
            dst[y * dst_pitch + pxCoord] = (uchar)clamp(result, 0, 255);
        }
    }
#endif
}

// 混合重みを前計算 (kernel_degrain_build_mix_plan_exact) して使う版。引数は末尾のmixPlan以外同じ。
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void kernel_degrain_degrain_overlap_plane_ramp_plan(
    __global TypePixel *dst,
    const int dst_pitch,
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    __global const uchar *refBackward2,
    __global const uchar *refForward2,
    __global const uchar *refBackward3,
    __global const uchar *refForward3,
    __global const uchar *refBackward4,
    __global const uchar *refForward4,
    __global const uchar *refBackward5,
    __global const uchar *refForward5,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    __global const float *temporalMixPrior,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    __global const float *windowRamp,
    const uint thsad,
    __global const uint *disableMaskPtr,
    __global const float *mixPlan) {
    degrain_degrain_overlap_plane_ramp_generic(
        dst, dst_pitch,
        cur, cur_pitch,
        refBackward1, refForward1,
        refBackward2, refForward2,
        refBackward3, refForward3,
        refBackward4, refForward4,
        refBackward5, refForward5,
        width, height,
        mv, sad, temporalMixPrior,
        blocksX, blocksY,
        blockSize, overlap, step,
        coveredWidth, coveredHeight,
        planeScaleX, planeScaleY,
        windowRamp, thsad, 0u,
        0, 0, 0, 1, mixPlan);
}

__kernel void kernel_degrain_pixel_trace(
    __global const uchar *cur,
    const int cur_pitch,
    __global const uchar *refBackward1,
    __global const uchar *refForward1,
    __global const uchar *refBackward2,
    __global const uchar *refForward2,
    __global const uchar *refBackward3,
    __global const uchar *refForward3,
    __global const uchar *refBackward4,
    __global const uchar *refForward4,
    __global const uchar *refBackward5,
    __global const uchar *refForward5,
    const int width,
    const int height,
    __global const degrain_mv_t *mv,
    __global const degrain_sad_t *sad,
    __global const float *temporalMixPrior,
    const int blocksX,
    const int blocksY,
    const int blockSize,
    const int overlap,
    const int step,
    const int coveredWidth,
    const int coveredHeight,
    const int planeScaleX,
    const int planeScaleY,
    const uint thsad,
    __global const uint *disableMaskPtr,
    const int targetX,
    const int targetY,
    __global int *trace) {
    const int x = clamp(targetX, 0, max(width - 1, 0));
    const int y = clamp(targetY, 0, max(height - 1, 0));
    const uint disableMask = disableMaskPtr[0];
    const int fallback = degrain_pixel_load(cur, cur_pitch, width, height, x, y);
    const int scaleX = degrain_plane_scale_x(planeScaleX);
    const int scaleY = degrain_plane_scale_y(planeScaleY);
    const int renderBlockSize = degrain_render_const_block_size(blockSize);
    const int renderOverlap = degrain_render_const_overlap(overlap);
    const int renderStep = degrain_render_const_step(step);
    const int renderBlocksX = degrain_render_const_blocks_x(blocksX);
    const int renderBlocksY = degrain_render_const_blocks_y(blocksY);
    const int renderCoveredWidth = degrain_render_const_covered_width(coveredWidth, scaleX);
    const int renderCoveredHeight = degrain_render_const_covered_height(coveredHeight, scaleY);
    const int covered = degrain_is_covered_pixel(x, y, renderCoveredWidth, renderCoveredHeight);

    const int planeBlockSizeX = max(degrain_render_scale_floor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(degrain_render_scale_floor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(degrain_render_scale_floor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(degrain_render_scale_floor(renderOverlap, scaleY), 0);
    const int planeStepX = max(degrain_render_scale_floor(renderStep, scaleX), 1);
    const int planeStepY = max(degrain_render_scale_floor(renderStep, scaleY), 1);
    const int primaryBlockX = min(x / planeStepX, renderBlocksX - 1);
    const int primaryBlockY = min(y / planeStepY, renderBlocksY - 1);
    const int usePrevBlockX = planeOverlapX > 0 && primaryBlockX > 0 && x < degrain_block_origin(primaryBlockX, planeStepX) + planeOverlapX;
    const int usePrevBlockY = planeOverlapY > 0 && primaryBlockY > 0 && y < degrain_block_origin(primaryBlockY, planeStepY) + planeOverlapY;
    const int blockXs[2] = { primaryBlockX, primaryBlockX - 1 };
    const int blockYs[2] = { primaryBlockY, primaryBlockY - 1 };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;

    degrain_window_accum_t sampleSum = degrain_window_accum_zero();
    degrain_window_accum_t weightSum = degrain_window_accum_zero();
    int sampleCount = 0;
    int record = 0;
    for (int i = 0; i < 256; i++) {
        trace[i] = 0;
    }

    if (covered) {
        for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
            const int blockY = blockYs[byIndex];
            const int baseY = degrain_block_origin(blockY, planeStepY);
            for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
                const int blockX = blockXs[bxIndex];
                const int baseX = degrain_block_origin(blockX, planeStepX);
                const int localX = x - baseX;
                const int localY = y - baseY;
                if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY) {
                    continue;
                }
                const float windowWeight = degrain_window_factor_rect_2d(
                    x, y,
                    baseX, baseY,
                    planeBlockSizeX, planeBlockSizeY,
                    planeOverlapX, planeOverlapY,
                    blockX, blockY,
                    renderBlocksX, renderBlocksY);

                const int block = blockY * renderBlocksX + blockX;
                const int srcSample = fallback;
                const float sourceConfidenceRaw = degrain_temporal_mix_prior_center(temporalMixPrior);
                float referenceConfidenceRaw[DEGRAIN_REFS];
                int referenceSample[DEGRAIN_REFS];
                int referenceValid[DEGRAIN_REFS];
                float confidenceTotal = sourceConfidenceRaw;
                for (int referenceDirection = 0; referenceDirection < DEGRAIN_REFS; referenceDirection++) {
                    const float temporalMixPriorRef = degrain_temporal_mix_prior_ref(temporalMixPrior, referenceDirection);
                    referenceValid[referenceDirection] = degrain_reference_is_valid(mv, sad, block, referenceDirection, thsad, degrain_ref_direction_disabled(disableMask, referenceDirection));
                    referenceConfidenceRaw[referenceDirection] = degrain_reference_mix_affinity(mv, sad, block, referenceDirection, thsad, degrain_ref_direction_disabled(disableMask, referenceDirection)) * temporalMixPriorRef;
                    confidenceTotal += referenceConfidenceRaw[referenceDirection];
                    referenceSample[referenceDirection] = 0;
                }
                const float invTotal = (confidenceTotal > 0.0f) ? (1.0f / confidenceTotal) : 0.0f;
                float mixedValue = (float)srcSample * (sourceConfidenceRaw * invTotal);
                float referenceMixTotal = 0.0f;
                float referenceMixNorm[DEGRAIN_REFS];
                for (int referenceDirection = 0; referenceDirection < DEGRAIN_REFS; referenceDirection++) {
                    referenceMixNorm[referenceDirection] = (referenceConfidenceRaw[referenceDirection] > 0.0f) ? (referenceConfidenceRaw[referenceDirection] * invTotal) : 0.0f;
                    referenceMixTotal += referenceMixNorm[referenceDirection];
                    if (referenceMixNorm[referenceDirection] <= 0.0f) {
                        continue;
                    }
                    __global const uchar *referencePlane = degrain_ref_plane_ptr_same_pitch(
                        refBackward1, refForward1,
                        refBackward2, refForward2,
                        refBackward3, refForward3,
                        refBackward4, refForward4,
                        refBackward5, refForward5,
                        referenceDirection);
                    referenceSample[referenceDirection] = degrain_compensated_sample(referencePlane, cur_pitch, width, height, mv, block, referenceDirection, planeScaleX, planeScaleY, x, y);
                    mixedValue = fma((float)referenceSample[referenceDirection], referenceMixNorm[referenceDirection], mixedValue);
                }
                const float sourceMixNorm = sourceConfidenceRaw * invTotal;
                const int sample = degrain_clamp_pixel(convert_int_rte(mixedValue));
                const int contribution = degrain_windowed_sample_contribution(sample, windowWeight);
                degrain_accumulate_windowed_sample(&sampleSum, &weightSum, sample, windowWeight);
                sampleCount++;

                if (record < 4) {
                    const int out = 32 + record * 48;
                    trace[out + 0] = blockX;
                    trace[out + 1] = blockY;
                    trace[out + 2] = block;
                    trace[out + 3] = baseX;
                    trace[out + 4] = baseY;
                    trace[out + 5] = x - baseX;
                    trace[out + 6] = y - baseY;
                    trace[out + 7] = degrain_trace_float_to_q8(windowWeight);
                    trace[out + 8] = srcSample;
                    trace[out + 9] = sample;
                    trace[out + 10] = contribution;
                    trace[out + 11] = degrain_trace_float_to_q8(sourceMixNorm);
                    trace[out + 12] = degrain_trace_float_to_q8(referenceMixTotal);
                    trace[out + 13] = degrain_trace_float_to_q8(confidenceTotal);
                    trace[out + 14] = degrain_trace_float_to_q8(degrain_temporal_mix_prior_center(temporalMixPrior));
                    for (int refDirection = 0; refDirection < min(DEGRAIN_REFS, 4); refDirection++) {
                        const int traceOffset = out + 15 + refDirection * 6;
                        const int motionIndex = degrain_ref_index(block, refDirection);
                        trace[traceOffset + 0] = degrain_trace_float_to_q8(referenceMixNorm[refDirection]);
                        trace[traceOffset + 1] = referenceSample[refDirection];
                        trace[traceOffset + 2] = (int)mv[motionIndex].dx;
                        trace[traceOffset + 3] = (int)mv[motionIndex].dy;
                        trace[traceOffset + 4] = (int)sad[motionIndex].sad;
                        trace[traceOffset + 5] = referenceValid[refDirection];
                    }
                    record++;
                }
            }
        }
    }

    const int result = (covered && sampleCount > 0) ? degrain_finalize_windowed_sample(sampleSum, weightSum, fallback) : fallback;
    trace[0] = 0x4d435054;
    trace[1] = x;
    trace[2] = y;
    trace[3] = width;
    trace[4] = height;
    trace[5] = fallback;
    trace[6] = covered;
    trace[7] = scaleX;
    trace[8] = scaleY;
    trace[9] = planeBlockSizeX;
    trace[10] = planeBlockSizeY;
    trace[11] = planeOverlapX;
    trace[12] = planeOverlapY;
    trace[13] = planeStepX;
    trace[14] = primaryBlockX;
    trace[15] = primaryBlockY;
    trace[16] = blockCountX;
    trace[17] = blockCountY;
    trace[18] = degrain_trace_window_accum(sampleSum);
    trace[19] = sampleCount;
    trace[20] = result;
    trace[21] = (int)thsad;
    trace[22] = (int)disableMask;
    trace[23] = renderBlocksX;
    trace[24] = renderBlocksY;
    trace[25] = record;
}
