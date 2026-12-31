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

#ifndef RGY_FILTER_DEGRAIN_MOTION_SEARCH_INTERPOLATE_CL
#define RGY_FILTER_DEGRAIN_MOTION_SEARCH_INTERPOLATE_CL

// pel=2用: 4位相のサブペルプレーン (0=整数, 1=H半ペル, 2=V半ペル, 3=HV半ペル) を
// 事前計算する。各値は degrain_pixel_load_pel_mirror がオンザフライで計算する値と
// 同一 (同じ補間関数を同じ座標で呼ぶ) なので、SAD側の参照はビット一致のまま。
__kernel void kernel_degrain_mv_build_subpel_planes(
    __global const uchar *src,
    const int pitch,
    __global uchar *dst,
    const int planeStride,
    const int width,
    const int height) {
#if DEGRAIN_PEL == 2 && DEGRAIN_PIXEL_BYTES == 1
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }
    const int xPel = x * DEGRAIN_PEL;
    const int yPel = y * DEGRAIN_PEL;
    const int p0 = degrain_pixel_load_pel_mirror(src, pitch, width, height, xPel + 0, yPel + 0);
    const int p1 = degrain_pixel_load_pel_mirror(src, pitch, width, height, xPel + 1, yPel + 0);
    const int p2 = degrain_pixel_load_pel_mirror(src, pitch, width, height, xPel + 0, yPel + 1);
    const int p3 = degrain_pixel_load_pel_mirror(src, pitch, width, height, xPel + 1, yPel + 1);
    const int idx = y * pitch + x;
    dst[idx] = (uchar)clamp(p0, 0, 255);
    dst[(size_t)planeStride + idx] = (uchar)clamp(p1, 0, 255);
    dst[(size_t)planeStride * 2 + idx] = (uchar)clamp(p2, 0, 255);
    dst[(size_t)planeStride * 3 + idx] = (uchar)clamp(p3, 0, 255);
#else
    (void)src; (void)pitch; (void)dst; (void)planeStride; (void)width; (void)height;
#endif
}

// level1(coarse)ベクトルをlevel0(fine)へ展開しつつ、各方向(group_id(1))のWG0でZERO/GLOBALアンカー初期化も
// 同時に完了させる(seed_anchor_vectors / level1 export_sad / seed_global_from_coarse を1回へ融合)。
// 2次元起動(global_y = refs)により複数参照方向を1回のカーネル起動でまとめて処理できる。
__attribute__((reqd_work_group_size(DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE, 1, 1)))
__kernel void kernel_degrain_mv_expand_coarse_vectors(
    __global const degrain_mv_internal_t *srcVectorsFinal,
    __global degrain_mv_internal_t *dstVectors,
    __global degrain_mv_internal_t *dstVectorsPrev,
    __global uint *dstSads,
    const int srcFinalBase,
    const int dstPlaneBase,
    const int dstSadBase,
    const int srcBlockCount,
    const int dstBlockCount,
    const int srcBlocksX,
    const int srcBlocksY,
    const int dstBlocksX,
    const int seedGlobal) {
#ifdef cl_khr_subgroups
    __local long sumX[DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE / 8];
    __local long sumY[DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE / 8];
#else
    __local long sumX[DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE];
    __local long sumY[DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE];
#endif
    const int dir = (int)get_group_id(1);
    const int dirSrcFinalBase = srcFinalBase + dir * srcBlockCount;
    const int dirDstPlaneBase = dstPlaneBase + dir * (2 + dstBlockCount);
    const int dirDstSadBase = dstSadBase + dir * dstBlockCount;
    const int block = (int)get_global_id(0);
    if (block < dstBlockCount) {
        const int dstX = block % dstBlocksX;
        const int dstY = block / dstBlocksX;
        const int srcX = min(dstX >> 1, srcBlocksX - 1);
        const int srcY = min(dstY >> 1, srcBlocksY - 1);
        const int srcBlock = srcY * srcBlocksX + srcX;
        degrain_mv_internal_t vec = srcVectorsFinal[degrain_motion_search_vec_final_index(dirSrcFinalBase, srcBlockCount, srcBlock)];
        vec.pos_x <<= 1;
        vec.pos_y <<= 1;
        // level1 export_sad省略時もFLAT_FLAG等が残らないようscore_primaryを正規化する。
        vec.score_primary = vec.sad_metric;
        dstVectors[degrain_motion_search_vec_current_index(dirDstPlaneBase, dstBlockCount, block)] = vec;
        if (dstVectorsPrev) {
            dstVectorsPrev[degrain_motion_search_vec_prev_index(dirDstPlaneBase, dstBlockCount, block)] = vec;
        }
        if (dstSads) {
            dstSads[dirDstSadBase + block] = vec.sad_metric;
        }
    }

    if (get_group_id(0) == 0) {
        const int tid = (int)get_local_id(0);
        if (tid == 0) {
            dstVectors[degrain_motion_search_vec_zero_index(dirDstPlaneBase)] = degrain_motion_search_make_vector(0, 0, 0u, 0u);
        }
        if (seedGlobal && srcBlockCount > 0) {
            long sx = 0, sy = 0;
            for (int i = tid; i < srcBlockCount; i += DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE) {
                const degrain_mv_internal_t vec = srcVectorsFinal[degrain_motion_search_vec_final_index(dirSrcFinalBase, srcBlockCount, i)];
                sx += vec.pos_x;
                sy += vec.pos_y;
            }
#ifdef cl_khr_subgroups
            const long sgX = sub_group_reduce_add(sx);
            const long sgY = sub_group_reduce_add(sy);
            const int sgId = (int)get_sub_group_id();
            const int numSg = (int)get_num_sub_groups();
            if (get_sub_group_local_id() == 0) {
                sumX[sgId] = sgX;
                sumY[sgId] = sgY;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (tid == 0) {
                long totalX = 0, totalY = 0;
                for (int s = 0; s < numSg; s++) {
                    totalX += sumX[s];
                    totalY += sumY[s];
                }
                const long roundHalf = (long)srcBlockCount >> 1;
                const long scaledSumX = totalX * 2;
                const long scaledSumY = totalY * 2;
                const long avgX = (scaledSumX >= 0) ? (scaledSumX + roundHalf) / srcBlockCount : -((-scaledSumX + roundHalf) / srcBlockCount);
                const long avgY = (scaledSumY >= 0) ? (scaledSumY + roundHalf) / srcBlockCount : -((-scaledSumY + roundHalf) / srcBlockCount);
                const int globalX = (int)clamp(avgX, (long)-32768, (long)32767);
                const int globalY = (int)clamp(avgY, (long)-32768, (long)32767);
                dstVectors[degrain_motion_search_vec_global_index(dirDstPlaneBase)] = degrain_motion_search_make_vector(
                    globalX, globalY, 0u, 0u);
            }
#else
            sumX[tid] = sx;
            sumY[tid] = sy;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int stride = DEGRAIN_MOTION_SEARCH_GLOBAL_REDUCE_SIZE >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    sumX[tid] += sumX[tid + stride];
                    sumY[tid] += sumY[tid + stride];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (tid == 0) {
                const long roundHalf = (long)srcBlockCount >> 1;
                const long scaledSumX = sumX[0] * 2;
                const long scaledSumY = sumY[0] * 2;
                const long avgX = (scaledSumX >= 0) ? (scaledSumX + roundHalf) / srcBlockCount : -((-scaledSumX + roundHalf) / srcBlockCount);
                const long avgY = (scaledSumY >= 0) ? (scaledSumY + roundHalf) / srcBlockCount : -((-scaledSumY + roundHalf) / srcBlockCount);
                const int globalX = (int)clamp(avgX, (long)-32768, (long)32767);
                const int globalY = (int)clamp(avgY, (long)-32768, (long)32767);
                dstVectors[degrain_motion_search_vec_global_index(dirDstPlaneBase)] = degrain_motion_search_make_vector(
                    globalX, globalY, 0u, 0u);
            }
#endif
        } else if (tid == 0) {
            dstVectors[degrain_motion_search_vec_global_index(dirDstPlaneBase)] = degrain_motion_search_make_vector(0, 0, 0u, 0u);
        }
    }
}

#endif
