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

#ifndef bit_depth
#define bit_depth 8
#endif

static inline Type kfm_max_value(void) {
#if bit_depth > 8
    return (Type)((1 << bit_depth) - 1);
#else
    return (Type)255;
#endif
}

static inline Type kfm_to_type_sat(const int v) {
#if bit_depth > 8
    return convert_ushort_sat(v);
#else
    return convert_uchar_sat(v);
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

static inline int kfm_div_floor_pow2(const int v, const int shift) {
    const int div = 1 << shift;
    const int q = v / div;
    return q - ((v < 0 && q * div != v) ? 1 : 0);
}

static inline int kfm_temporal_avg3(const int a, const int b, const int c) {
    return (a + b + c) / 3;
}

static inline uchar kfm_load_u8_zero_low(
    const __global uchar *src,
    const int pitch,
    const int x,
    const int y) {
    return (x < 0 || y < 0) ? (uchar)0 : src[y * pitch + x];
}

static inline uchar kfm_load_u8_max_extend_rb(
    const __global uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int x,
    const int y) {
    const int hx0 = (x == 0 && width > 1) ? 1 : x;
    const int hx1 = (x > 0 && x < width - 1) ? x + 1 : hx0;
    const int hy0 = (y == 0 && height > 1) ? 1 : y;
    const int hy1 = (y > 0 && y < height - 1) ? y + 1 : hy0;
    const uchar v00 = src[hy0 * pitch + hx0];
    const uchar v10 = src[hy0 * pitch + hx1];
    const uchar v01 = src[hy1 * pitch + hx0];
    const uchar v11 = src[hy1 * pitch + hx1];
    return max(max(v00, v10), max(v01, v11));
}

__kernel void kernel_kfm_mask(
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

__kernel void kernel_kfm_switch_flag(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const int threshold,
    const int setValue) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int v = (int)kfm_load_pixel(src, srcPitch, x, y);
    kfm_store_pixel(dst, dstPitch, x, y, (v >= threshold) ? kfm_to_type_sat(setValue) : (Type)0);
}

__kernel void kernel_kfm_contains_combe_init(
    __global uint *count) {
    if (get_global_id(0) == 0) {
        count[0] = 0;
    }
}

__kernel void kernel_kfm_contains_combe_count(
    const __global uchar *mask,
    const int maskPitch,
    __global uint *count,
    const int width,
    const int height,
    const int threshold) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    // Applied after Crop(0, 6, 0, -6)
    if (y >= 6 && y < height - 6 && (int)kfm_load_pixel(mask, maskPitch, x, y) >= threshold) {
        atomic_inc((volatile __global unsigned int *)count);
    }
}

__kernel void kernel_kfm_combe_mask(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const int threshold) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int v = (int)kfm_load_pixel(src, srcPitch, x, y);
    kfm_store_pixel(dst, dstPitch, x, y, (v >= threshold) ? kfm_max_value() : (Type)0);
}

__kernel void kernel_kfm_switch_flag_min(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *superY,
    const int superYPitch,
    const __global uchar *superUV,
    const int superUVPitch,
    const int flagWidth,
    const int flagHeight,
    const int innerWidth,
    const int innerHeight,
    const int thY,
    const int thC,
    const int hasUV) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= flagWidth || y >= flagHeight) return;

    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2) {
        dst[y * dstPitch + x] = (uchar)0;
        return;
    }

    const int ix = x - 4;
    const int iy = y - 2;
    const int sx0 = (ix << 2) - 2;
    const int sx1 = ix << 2;
    const int sy0 = (iy << 1) - 1;
    const int sy1 = iy << 1;
    const int ysum =
        (int)kfm_load_u8_zero_low(superY, superYPitch, sx0, sy0)
      + (int)kfm_load_u8_zero_low(superY, superYPitch, sx1, sy0)
      + (int)kfm_load_u8_zero_low(superY, superYPitch, sx0, sy1)
      + (int)kfm_load_u8_zero_low(superY, superYPitch, sx1, sy1);
    int cmax = 0;
    if (hasUV && ix > 0 && iy > 0) {
        const int ux = ix << 2;
        const int uy = iy;
        cmax = max((int)superUV[uy * superUVPitch + ux + 0], (int)superUV[uy * superUVPitch + ux + 1]);
    }
    dst[y * dstPitch + x] = (((ysum + 2) >> 2) >= thY || cmax >= thC) ? (uchar)128 : (uchar)0;
}

__kernel void kernel_kfm_switch_flag_extract_min(
    __global uchar *dstY,
    const int dstYPitch,
    __global uchar *dstC,
    const int dstCPitch,
    const __global uchar *superPrevY,
    const __global uchar *superY,
    const __global uchar *superNextY,
    const int superYPitch,
    const __global uchar *superPrevUV,
    const __global uchar *superUV,
    const __global uchar *superNextUV,
    const int superUVPitch,
    const int flagWidth,
    const int flagHeight,
    const int innerWidth,
    const int innerHeight,
    const int hasUV) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= flagWidth || y >= flagHeight) return;

    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2) {
        dstY[y * dstYPitch + x] = (uchar)0;
        dstC[y * dstCPitch + x] = (uchar)0;
        return;
    }

    const int ix = x - 4;
    const int iy = y - 2;
    const int sx0 = (ix << 2) - 2;
    const int sx1 = ix << 2;
    const int sy0 = (iy << 1) - 1;
    const int sy1 = iy << 1;
    const int ysum =
        kfm_temporal_avg3((int)kfm_load_u8_zero_low(superPrevY, superYPitch, sx0, sy0), (int)kfm_load_u8_zero_low(superY, superYPitch, sx0, sy0), (int)kfm_load_u8_zero_low(superNextY, superYPitch, sx0, sy0))
      + kfm_temporal_avg3((int)kfm_load_u8_zero_low(superPrevY, superYPitch, sx1, sy0), (int)kfm_load_u8_zero_low(superY, superYPitch, sx1, sy0), (int)kfm_load_u8_zero_low(superNextY, superYPitch, sx1, sy0))
      + kfm_temporal_avg3((int)kfm_load_u8_zero_low(superPrevY, superYPitch, sx0, sy1), (int)kfm_load_u8_zero_low(superY, superYPitch, sx0, sy1), (int)kfm_load_u8_zero_low(superNextY, superYPitch, sx0, sy1))
      + kfm_temporal_avg3((int)kfm_load_u8_zero_low(superPrevY, superYPitch, sx1, sy1), (int)kfm_load_u8_zero_low(superY, superYPitch, sx1, sy1), (int)kfm_load_u8_zero_low(superNextY, superYPitch, sx1, sy1));
    int cmax = 0;
    if (hasUV && ix > 0 && iy > 0) {
        const int ux = ix << 2;
        const int uy = iy;
        cmax = max(
            kfm_temporal_avg3((int)superPrevUV[uy * superUVPitch + ux + 0], (int)superUV[uy * superUVPitch + ux + 0], (int)superNextUV[uy * superUVPitch + ux + 0]),
            kfm_temporal_avg3((int)superPrevUV[uy * superUVPitch + ux + 1], (int)superUV[uy * superUVPitch + ux + 1], (int)superNextUV[uy * superUVPitch + ux + 1]));
    }
    dstY[y * dstYPitch + x] = (uchar)((ysum + 2) >> 2);
    dstC[y * dstCPitch + x] = (uchar)cmax;
}

__kernel void kernel_kfm_switch_flag_combe_min(
    __global uchar *dstY,
    const int dstYPitch,
    __global uchar *dstC,
    const int dstCPitch,
    const __global uchar *superPrevY,
    const __global uchar *superY,
    const __global uchar *superNextY,
    const int superYPitch,
    const __global uchar *superPrevUV,
    const __global uchar *superUV,
    const __global uchar *superNextUV,
    const int superUVPitch,
    const __global uchar *superPrevV,
    const __global uchar *superV,
    const __global uchar *superNextV,
    const int superVPitch,
    const int combeWidth,
    const int combeHeight,
    const int combeCWidth,
    const int combeCHeight,
    const int hasUV,
    const int interleavedUV) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x < combeWidth && y < combeHeight) {
        const int sx = x << 1;
        dstY[y * dstYPitch + x] = (uchar)kfm_temporal_avg3(
            (int)superPrevY[y * superYPitch + sx],
            (int)superY[y * superYPitch + sx],
            (int)superNextY[y * superYPitch + sx]);
    }

    if (x < combeCWidth && y < combeCHeight) {
        int cmax = 0;
        if (hasUV) {
            const int ux = interleavedUV ? (x << 2) : (x << 1);
            const int uy = y;
            const int u = kfm_temporal_avg3(
                (int)superPrevUV[uy * superUVPitch + ux],
                (int)superUV[uy * superUVPitch + ux],
                (int)superNextUV[uy * superUVPitch + ux]);
            const int v = kfm_temporal_avg3(
                (int)superPrevV[uy * superVPitch + (interleavedUV ? (ux + 1) : ux)],
                (int)superV[uy * superVPitch + (interleavedUV ? (ux + 1) : ux)],
                (int)superNextV[uy * superVPitch + (interleavedUV ? (ux + 1) : ux)]);
            cmax = max(u, v);
        }
        dstC[y * dstCPitch + x] = (uchar)cmax;
    }
}

__kernel void kernel_kfm_switch_flag_extend_h_min(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const int offsetX,
    const int offsetY) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int px = x + offsetX;
    const int py = y + offsetY;
    uchar v;
    if (x == width - 1) {
        v = src[py * srcPitch + px];
    } else if (x == 0) {
        v = src[py * srcPitch + px + 1];
    } else {
        v = max(src[py * srcPitch + px], src[py * srcPitch + px + 1]);
    }
    dst[py * dstPitch + px] = v;
}

__kernel void kernel_kfm_switch_flag_extend_v_min(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height,
    const int offsetX,
    const int offsetY) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int px = x + offsetX;
    const int py = y + offsetY;
    uchar v;
    if (y == height - 1) {
        v = src[py * srcPitch + px];
    } else if (y == 0) {
        v = src[(py + 1) * srcPitch + px];
    } else {
        v = max(src[py * srcPitch + px], src[(py + 1) * srcPitch + px]);
    }
    dst[py * dstPitch + px] = v;
}

__kernel void kernel_kfm_switch_flag_from_combe_min(
    __global uchar *dstY,
    const int dstYPitch,
    __global uchar *dstC,
    const int dstCPitch,
    const __global uchar *combeY,
    const int combeYPitch,
    const __global uchar *combeC,
    const int combeCPitch,
    const int flagWidth,
    const int flagHeight,
    const int innerWidth,
    const int innerHeight,
    const int combeWidth,
    const int combeHeight,
    const int combeCWidth,
    const int combeCHeight) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= flagWidth || y >= flagHeight) return;

    const int ix = x - 4;
    const int iy = y - 2;
    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2 || ix == 0 || iy == 0) {
        dstY[y * dstYPitch + x] = (uchar)0;
        dstC[y * dstCPitch + x] = (uchar)0;
        return;
    }

    const int cx0 = (ix << 1) - 1;
    const int cx1 = ix << 1;
    const int cy0 = (iy << 1) - 1;
    const int cy1 = iy << 1;
    const int ysum =
        ((cx0 < 0 || cy0 < 0 || cx0 >= combeWidth || cy0 >= combeHeight) ? 0 : (int)kfm_load_u8_max_extend_rb(combeY, combeYPitch, combeWidth, combeHeight, cx0, cy0))
      + ((cx1 < 0 || cy0 < 0 || cx1 >= combeWidth || cy0 >= combeHeight) ? 0 : (int)kfm_load_u8_max_extend_rb(combeY, combeYPitch, combeWidth, combeHeight, cx1, cy0))
      + ((cx0 < 0 || cy1 < 0 || cx0 >= combeWidth || cy1 >= combeHeight) ? 0 : (int)kfm_load_u8_max_extend_rb(combeY, combeYPitch, combeWidth, combeHeight, cx0, cy1))
      + ((cx1 < 0 || cy1 < 0 || cx1 >= combeWidth || cy1 >= combeHeight) ? 0 : (int)kfm_load_u8_max_extend_rb(combeY, combeYPitch, combeWidth, combeHeight, cx1, cy1));
    dstY[y * dstYPitch + x] = (uchar)((ysum + 2) >> 2);
    dstC[y * dstCPitch + x] = (ix < combeCWidth && iy < combeCHeight) ? combeC[iy * combeCPitch + ix] : (uchar)0;
}

__kernel void kernel_kfm_switch_flag_box3x3_min(
    __global uchar *dstY, __global uchar *dstC,
    const __global uchar *srcY, const __global uchar *srcC,
    const int pitch,
    const int width,
    const int height,
    const int innerWidth,
    const int innerHeight) {
    __global uchar *dst = get_global_id(2) == 0 ? dstY : dstC;
    const __global uchar *src = get_global_id(2) == 0 ? srcY : srcC;
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2) {
        dst[y * pitch + x] = (uchar)0;
        return;
    }

    int sum = 0;
    for (int dy = -1; dy <= 1; dy++) {
        const int sy = y + dy;
        for (int dx = -1; dx <= 1; dx++) {
            const int sx = x + dx;
            sum += (sx < 0 || sy < 0 || sx >= width || sy >= height) ? 0 : (int)src[sy * pitch + sx];
        }
    }
    dst[y * pitch + x] = (uchar)min(sum >> 2, 255);
}

__kernel void kernel_kfm_switch_flag_binary_min(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *srcY,
    const int srcYPitch,
    const __global uchar *srcC,
    const int srcCPitch,
    const int width,
    const int height,
    const int innerWidth,
    const int innerHeight,
    const int thY,
    const int thC) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2) {
        dst[y * dstPitch + x] = (uchar)0;
        return;
    }

    const int yv = (int)srcY[y * srcYPitch + x];
    const int cv = (int)srcC[y * srcCPitch + x];
    dst[y * dstPitch + x] = (yv >= thY || cv >= thC) ? (uchar)128 : (uchar)0;
}

__kernel void kernel_kfm_switch_flag_binary_extend_hv_min(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *srcY,
    const int srcYPitch,
    const __global uchar *srcC,
    const int srcCPitch,
    const int width,
    const int height,
    const int innerWidth,
    const int innerHeight,
    const int thY,
    const int thC) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2) {
        dst[y * dstPitch + x] = (uchar)0;
        return;
    }

    const int ix = x - 4;
    const int iy = y - 2;
    const int hx0 = (ix == 0 && innerWidth > 1) ? 1 : ix;
    const int hx1 = (ix > 0 && ix < innerWidth - 1) ? ix + 1 : hx0;
    const int hy0 = (iy == 0 && innerHeight > 1) ? 1 : iy;
    const int hy1 = (iy > 0 && iy < innerHeight - 1) ? iy + 1 : hy0;
    const int px0 = hx0 + 4;
    const int px1 = hx1 + 4;
    const int py0 = hy0 + 2;
    const int py1 = hy1 + 2;

    const int ymax = max(
        max((int)srcY[py0 * srcYPitch + px0], (int)srcY[py0 * srcYPitch + px1]),
        max((int)srcY[py1 * srcYPitch + px0], (int)srcY[py1 * srcYPitch + px1]));
    const int cmax = max(
        max((int)srcC[py0 * srcCPitch + px0], (int)srcC[py0 * srcCPitch + px1]),
        max((int)srcC[py1 * srcCPitch + px0], (int)srcC[py1 * srcCPitch + px1]));
    dst[y * dstPitch + x] = (ymax >= thY || cmax >= thC) ? (uchar)128 : (uchar)0;
}

static inline int kfm_switch_combe_y_from_super(
    const __global uchar *superPrevY,
    const __global uchar *superY,
    const __global uchar *superNextY,
    const int superYPitch,
    const int combeWidth,
    const int combeHeight,
    const int px,
    const int py) {
    if (px < 0 || py < 0 || px >= combeWidth || py >= combeHeight) {
        return 0;
    }
    const int off = py * superYPitch + (px << 1);
    return kfm_temporal_avg3((int)superPrevY[off], (int)superY[off], (int)superNextY[off]);
}

// combe_min + from_combe_min + contains_combe_init を1カーネルへ融合する。
// 中間combeY/combeCへの書き出し・読み戻しと3回のカーネル起動を1起動へ統合する。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_kfm_switch_flag_from_super_min(
    __global uchar *restrict dstY,
    const int dstYPitch,
    __global uchar *restrict dstC,
    const int dstCPitch,
    __global uint *restrict count,
    const __global uchar *superPrevY,
    const __global uchar *superY,
    const __global uchar *superNextY,
    const int superYPitch,
    const __global uchar *superPrevUV,
    const __global uchar *superUV,
    const __global uchar *superNextUV,
    const int superUVPitch,
    const __global uchar *superPrevV,
    const __global uchar *superV,
    const __global uchar *superNextV,
    const int superVPitch,
    const int flagWidth,
    const int flagHeight,
    const int innerWidth,
    const int innerHeight,
    const int combeWidth,
    const int combeHeight,
    const int combeCWidth,
    const int combeCHeight,
    const int hasUV,
    const int interleavedUV) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x == 0 && y == 0 && count != 0) {
        count[0] = 0u;
    }
    if (x >= flagWidth || y >= flagHeight) {
        return;
    }

    const int ix = x - 4;
    const int iy = y - 2;
    if (x < 4 || y < 2 || x >= innerWidth + 4 || y >= innerHeight + 2 || ix == 0 || iy == 0) {
        dstY[y * dstYPitch + x] = (uchar)0;
        dstC[y * dstCPitch + x] = (uchar)0;
        return;
    }

    // ix>=1, iy>=1 より cx0>=1, cy0>=1。max_extend_rbが参照する最大3x3点を1回ずつ計算して共有する。
    const int cx0 = (ix << 1) - 1;
    const int cx1 = ix << 1;
    const int cy0 = (iy << 1) - 1;
    const int cy1 = iy << 1;

    uint v00, v10, v20, v01, v11, v21, v02, v12, v22;
    if (cx1 + 1 < combeWidth && cy1 + 1 < combeHeight && ((superYPitch & 3) == 0)) {
        // 内部領域では4B整列のuintロード(ix-1, ix)で横3点(4*ix-2, 4*ix, 4*ix+2)を一括取得し、
        // SWAR加算と乗算シフト((s*21846)>>16 == s/3, 0<=s<=765)で1B散在ロードと整数除算を排除する。
        const int pitch4 = superYPitch >> 2;
        const __global uint *pP0 = (const __global uint *)superPrevY + cy0 * pitch4 + ix;
        const __global uint *pC0 = (const __global uint *)superY + cy0 * pitch4 + ix;
        const __global uint *pN0 = (const __global uint *)superNextY + cy0 * pitch4 + ix;
        {
            const uint aP = pP0[-1], bP = pP0[0];
            const uint aC = pC0[-1], bC = pC0[0];
            const uint aN = pN0[-1], bN = pN0[0];
            const uint s0 = ((aP >> 16) & 0xFFu) + ((aC >> 16) & 0xFFu) + ((aN >> 16) & 0xFFu);
            const uint s12 = (bP & 0x00FF00FFu) + (bC & 0x00FF00FFu) + (bN & 0x00FF00FFu);
            v00 = (s0 * 21846u) >> 16;
            v10 = ((s12 & 0xFFFFu) * 21846u) >> 16;
            v20 = ((s12 >> 16) * 21846u) >> 16;
        }
        pP0 += pitch4; pC0 += pitch4; pN0 += pitch4;
        {
            const uint aP = pP0[-1], bP = pP0[0];
            const uint aC = pC0[-1], bC = pC0[0];
            const uint aN = pN0[-1], bN = pN0[0];
            const uint s0 = ((aP >> 16) & 0xFFu) + ((aC >> 16) & 0xFFu) + ((aN >> 16) & 0xFFu);
            const uint s12 = (bP & 0x00FF00FFu) + (bC & 0x00FF00FFu) + (bN & 0x00FF00FFu);
            v01 = (s0 * 21846u) >> 16;
            v11 = ((s12 & 0xFFFFu) * 21846u) >> 16;
            v21 = ((s12 >> 16) * 21846u) >> 16;
        }
        pP0 += pitch4; pC0 += pitch4; pN0 += pitch4;
        {
            const uint aP = pP0[-1], bP = pP0[0];
            const uint aC = pC0[-1], bC = pC0[0];
            const uint aN = pN0[-1], bN = pN0[0];
            const uint s0 = ((aP >> 16) & 0xFFu) + ((aC >> 16) & 0xFFu) + ((aN >> 16) & 0xFFu);
            const uint s12 = (bP & 0x00FF00FFu) + (bC & 0x00FF00FFu) + (bN & 0x00FF00FFu);
            v02 = (s0 * 21846u) >> 16;
            v12 = ((s12 & 0xFFFFu) * 21846u) >> 16;
            v22 = ((s12 >> 16) * 21846u) >> 16;
        }
        const uint t0 = max(v00, v01), t1 = max(v10, v11), t2 = max(v20, v21);
        const uint b0 = max(v01, v02), b1 = max(v11, v12), b2 = max(v21, v22);
        const uint m00 = max(t0, t1);
        const uint m10 = max(t1, t2);
        const uint m01 = max(b0, b1);
        const uint m11 = max(b1, b2);
        dstY[y * dstYPitch + x] = (uchar)((m00 + m10 + m01 + m11 + 2u) >> 2);
    } else {
        const int px0 = cx0;
        const int px1 = min(cx1, combeWidth - 1);
        const int px2 = min(cx1 + 1, combeWidth - 1);
        const int py0 = cy0;
        const int py1 = min(cy1, combeHeight - 1);
        const int py2 = min(cy1 + 1, combeHeight - 1);

        const int iv00 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px0, py0);
        const int iv10 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px1, py0);
        const int iv20 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px2, py0);
        const int iv01 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px0, py1);
        const int iv11 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px1, py1);
        const int iv21 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px2, py1);
        const int iv02 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px0, py2);
        const int iv12 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px1, py2);
        const int iv22 = kfm_switch_combe_y_from_super(superPrevY, superY, superNextY, superYPitch, combeWidth, combeHeight, px2, py2);

        const int m00 = (cx0 < combeWidth && cy0 < combeHeight) ? max(max(iv00, iv10), max(iv01, iv11)) : 0;
        const int m10 = (cx1 < combeWidth && cy0 < combeHeight) ? max(max(iv10, iv20), max(iv11, iv21)) : 0;
        const int m01 = (cx0 < combeWidth && cy1 < combeHeight) ? max(max(iv01, iv11), max(iv02, iv12)) : 0;
        const int m11 = (cx1 < combeWidth && cy1 < combeHeight) ? max(max(iv11, iv21), max(iv12, iv22)) : 0;
        dstY[y * dstYPitch + x] = (uchar)((m00 + m10 + m01 + m11 + 2) >> 2);
    }

    uint cmax = 0u;
    if (hasUV && ix < combeCWidth && iy < combeCHeight) {
        const int ux = interleavedUV ? (ix << 2) : (ix << 1);
        const int vx = interleavedUV ? (ux + 1) : ux;
        const uint su = (uint)superPrevUV[iy * superUVPitch + ux]
            + (uint)superUV[iy * superUVPitch + ux]
            + (uint)superNextUV[iy * superUVPitch + ux];
        const uint sv = (uint)superPrevV[iy * superVPitch + vx]
            + (uint)superV[iy * superVPitch + vx]
            + (uint)superNextV[iy * superVPitch + vx];
        cmax = (max(su, sv) * 21846u) >> 16;
    }
    dstC[y * dstCPitch + x] = (uchar)cmax;
}

// box3x3(pass1) + box3x3(pass2) + binary_extend_hv_min + contains_combe_count を1カーネルへ融合する。
// 16x16 WGで出力10x10タイル(左/上halo 2, 右/下halo 3)を2KB SLM上で完結させる。
// Yを下位16bit・Cを上位16bitへパックしたuintピンポンSLMにより、9点加算をSWAR並列化して
// SLMロード・演算を半減し、ダブルbarrierと8段ツリーリダクションを廃止してbarrierを14回→4回へ削減する。
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void kernel_kfm_switch_flag_box2_binary_extend_count_min(
    __global uchar *restrict dst,
    const int dstPitch,
    __global uint *restrict count,
    const __global uchar *srcY,
    const __global uchar *srcC,
    const int srcPitch,
    const int width,
    const int height,
    const int innerWidth,
    const int innerHeight,
    const int thY,
    const int thC) {
    __local uint tile0[16][16];
    __local uint tile1[16][16];
    __local uint wgSum;

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int gx = (int)get_group_id(0) * 10 + lx - 2;
    const int gy = (int)get_group_id(1) * 10 + ly - 2;
    const int inBounds = (gx >= 0 && gx < width && gy >= 0 && gy < height);
    const int inInner = (gx >= 4 && gy >= 2 && gx < innerWidth + 4 && gy < innerHeight + 2);

    if (lx == 0 && ly == 0) {
        wgSum = 0u;
    }
    tile0[ly][lx] = inBounds
        ? ((uint)srcY[gy * srcPitch + gx] | ((uint)srcC[gy * srcPitch + gx] << 16))
        : 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    // pass 1: box3x3 (半径1、有効範囲 [1..14]x[1..14])。Y/C最大合計2295<65536のためSWAR桁上がりなし。
    uint b1 = 0u;
    if (lx >= 1 && lx <= 14 && ly >= 1 && ly <= 14 && inInner) {
        const uint s =
            tile0[ly - 1][lx - 1] + tile0[ly - 1][lx] + tile0[ly - 1][lx + 1] +
            tile0[ly    ][lx - 1] + tile0[ly    ][lx] + tile0[ly    ][lx + 1] +
            tile0[ly + 1][lx - 1] + tile0[ly + 1][lx] + tile0[ly + 1][lx + 1];
        const uint b1Y = min((s & 0xFFFFu) >> 2, 255u);
        const uint b1C = min((s >> 16) >> 2, 255u);
        b1 = b1Y | (b1C << 16);
    }
    tile1[ly][lx] = b1;
    barrier(CLK_LOCAL_MEM_FENCE);

    // pass 2: box3x3 (半径1、有効範囲 [2..13]x[2..13])
    uint b2 = 0u;
    if (lx >= 2 && lx <= 13 && ly >= 2 && ly <= 13 && inInner) {
        const uint s =
            tile1[ly - 1][lx - 1] + tile1[ly - 1][lx] + tile1[ly - 1][lx + 1] +
            tile1[ly    ][lx - 1] + tile1[ly    ][lx] + tile1[ly    ][lx + 1] +
            tile1[ly + 1][lx - 1] + tile1[ly + 1][lx] + tile1[ly + 1][lx + 1];
        const uint b2Y = min((s & 0xFFFFu) >> 2, 255u);
        const uint b2C = min((s >> 16) >> 2, 255u);
        b2 = b2Y | (b2C << 16);
    }
    tile0[ly][lx] = b2;
    barrier(CLK_LOCAL_MEM_FENCE);

    // pass 3: binary_extend_hv_min + contains_combe_count (出力範囲 [2..11]x[2..11])
    if (lx >= 2 && lx <= 11 && ly >= 2 && ly <= 11 && inBounds) {
        uchar outVal = (uchar)0;
        if (inInner) {
            const int ix = gx - 4;
            const int iy = gy - 2;
            const int dx0 = (ix == 0 && innerWidth > 1) ? 1 : 0;
            const int dx1 = (ix > 0 && ix < innerWidth - 1) ? 1 : dx0;
            const int dy0 = (iy == 0 && innerHeight > 1) ? 1 : 0;
            const int dy1 = (iy > 0 && iy < innerHeight - 1) ? 1 : dy0;
            const uint p00 = tile0[ly + dy0][lx + dx0];
            const uint p01 = tile0[ly + dy0][lx + dx1];
            const uint p10 = tile0[ly + dy1][lx + dx0];
            const uint p11 = tile0[ly + dy1][lx + dx1];
            const uint ymax = max(max(p00 & 0xFFFFu, p01 & 0xFFFFu), max(p10 & 0xFFFFu, p11 & 0xFFFFu));
            const uint cmax = max(max(p00 >> 16, p01 >> 16), max(p10 >> 16, p11 >> 16));
            outVal = ((int)ymax >= thY || (int)cmax >= thC) ? (uchar)128 : (uchar)0;
        }
        dst[gy * dstPitch + gx] = outVal;
        if (gy >= 6 && gy < height - 6 && outVal >= (uchar)128) {
            atomic_inc(&wgSum);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lx == 0 && ly == 0 && wgSum > 0u) {
        atomic_add((volatile __global uint *)count, wgSum);
    }
}

__kernel void kernel_kfm_copy_u8_buffer_to_plane(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *src,
    const int srcPitch,
    const int width,
    const int height) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    dst[y * dstPitch + x] = src[y * srcPitch + x];
}

__kernel void kernel_kfm_contains_combe_mark(
    __global uchar *dst,
    const int dstPitch,
    const __global uint *count) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= 4 || y >= 1) return;
    dst[y * dstPitch + x] = (count[0] != 0) ? (uchar)255 : (uchar)0;
}

__kernel void kernel_kfm_combe_mask_resize_min(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *flag,
    const int flagPitch,
    const int width,
    const int height,
    const int srcStep,
    const int srcOffset,
    const int xShift,
    const int yShift) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int sx = x * srcStep + srcOffset;
    const int fx = (x >> xShift) + 4;
    const int fy = (y >> yShift) + 2;
    const Type v = (flag[fy * flagPitch + fx] != 0) ? kfm_max_value() : (Type)0;
    kfm_store_pixel(dst, dstPitch, sx, y, v);
}

__kernel void kernel_kfm_combe_mask_resize_bilinear_min(
    __global uchar *dst,
    const int dstPitch,
    const __global uchar *flag,
    const int flagPitch,
    const int width,
    const int height,
    const int srcStep,
    const int srcOffset,
    const int scaleX,
    const int shiftX,
    const int scaleY,
    const int shiftY,
    const int innerWidth,
    const int innerHeight) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;

    const int halfX = scaleX >> 1;
    const int halfY = scaleY >> 1;
    const int x0 = kfm_div_floor_pow2(x - halfX, shiftX);
    const int y0 = kfm_div_floor_pow2(y - halfY, shiftY);
    const int c0x = ((x0 + 1) << shiftX) - (x - halfX);
    const int c1x = scaleX - c0x;
    const int c0y = ((y0 + 1) << shiftY) - (y - halfY);
    const int c1y = scaleY - c0y;
    const int fx0 = clamp(x0, 0, innerWidth - 1) + 4;
    const int fx1 = clamp(x0 + 1, 0, innerWidth - 1) + 4;
    const int fy0 = clamp(y0, 0, innerHeight - 1) + 2;
    const int fy1 = clamp(y0 + 1, 0, innerHeight - 1) + 2;

    const int h0 = ((int)flag[fy0 * flagPitch + fx0] * c0x + (int)flag[fy0 * flagPitch + fx1] * c1x + halfX) >> shiftX;
    const int h1 = ((int)flag[fy1 * flagPitch + fx0] * c0x + (int)flag[fy1 * flagPitch + fx1] * c1x + halfX) >> shiftX;
    const int v = (h0 * c0y + h1 * c1y + halfY) >> shiftY;
    kfm_store_pixel(dst, dstPitch, x * srcStep + srcOffset, y, kfm_to_type_sat(v));
}
