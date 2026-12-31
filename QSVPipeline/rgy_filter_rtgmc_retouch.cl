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
#if defined(RTGMC_RETOUCH_INTEL_SG16) && RTGMC_RETOUCH_INTEL_SG16
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

#if __OPENCL_C_VERSION__ >= 200
#define RTGMC_NO_UNROLL __attribute__((opencl_unroll_hint(1)))
#else
#define RTGMC_NO_UNROLL
#endif

static inline int read_pix_clamped(
    const __global uchar *src, int x, int y,
    const int pitch, const int width, const int height
) {
    x = clamp(x, 0, width - 1);
    y = clamp(y, 0, height - 1);
    return (int)(*(const __global Type *)(src + y * pitch + x * (int)sizeof(Type)));
}

static inline void write_pix(
    __global uchar *dst, int x, int y, const int pitch, const int value
) {
    *(__global Type *)(dst + y * pitch + x * (int)sizeof(Type)) = (Type)clamp(value, 0, max_val);
}

typedef struct {
    short dx;
    short dy;
    ushort sad;
    ushort refdir;
    uint flags;
    uint reserved;
} rtgmc_degrain_mv_t;

typedef struct {
    uint sad;
    uint srcAvg;
    uint refAvg;
    uint reserved;
} rtgmc_degrain_sad_t;

static inline Type rtgmc_degrain_clamp_pixel(const int value) {
    return (Type)clamp(value, 0, max_val);
}

static inline int rtgmc_degrain_floor_rshift_signed(const int value, const int rshift) {
    if (rshift <= 0) {
        return value;
    }
    return value >= 0
        ? value >> rshift
        : -(((-value) + (1 << rshift) - 1) >> rshift);
}

static inline int rtgmc_degrain_round_rshift_signed(const int value, const int rshift) {
    if (rshift <= 0) {
        return value;
    }
    return value >= 0
        ? (value + (1 << (rshift - 1))) >> rshift
        : -(((-value) + (1 << (rshift - 1))) >> rshift);
}

static inline int rtgmc_degrain_pel_rshift(const int pel) {
    return pel == 4 ? 2 : (pel == 2 ? 1 : 0);
}

static inline int rtgmc_degrain_floor_div_pel(const int value, const int pel) {
    return pel <= 1 ? value : rtgmc_degrain_floor_rshift_signed(value, rtgmc_degrain_pel_rshift(pel));
}

static inline int rtgmc_degrain_floor_mod_pel(const int value, const int base, const int pel) {
    return value - (base << rtgmc_degrain_pel_rshift(pel));
}

static inline int rtgmc_degrain_plane_scale_rshift(const int planeScale) {
    return planeScale > 1 ? 1 : 0;
}

static inline int rtgmc_degrain_mirror_coord(const int value, const int size) {
    const int reflectedLow = max(value, -value - 1);
    const int reflectedHigh = min(reflectedLow, 2 * size - 1 - value);
    return clamp(reflectedHigh, 0, size - 1);
}

static inline int rtgmc_degrain_pixel_load(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int x,
    const int y) {
    const int px = clamp(x, 0, width - 1);
    const int py = clamp(y, 0, height - 1);
    return (int)(*(__global const Type *)(src + py * pitch + px * (int)sizeof(Type)));
}

static inline int rtgmc_degrain_pixel_load_unchecked(
    __global const uchar *src,
    const int pitch,
    const int x,
    const int y) {
    return (int)(*(__global const Type *)(src + y * pitch + x * (int)sizeof(Type)));
}

static inline int rtgmc_degrain_pixel_load_mirror(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int x,
    const int y) {
    const int px = rtgmc_degrain_mirror_coord(x, width);
    const int py = rtgmc_degrain_mirror_coord(y, height);
    return (int)(*(__global const Type *)(src + py * pitch + px * (int)sizeof(Type)));
}

static inline int rtgmc_degrain_interp_halfpel_wiener_v(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY) {
    const int s0 = rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, baseY - 2);
    const int s1 = rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, baseY - 1);
    const int s2 = rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, baseY);
    const int s3 = rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, baseY + 1);
    const int s4 = rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, baseY + 2);
    const int s5 = rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, baseY + 3);
    const int sum = s0 + 5 * (-s1 + (s2 << 2) + (s3 << 2) - s4) + s5;
    return rtgmc_degrain_clamp_pixel((sum + 16) >> 5);
}

static inline int rtgmc_degrain_interp_halfpel_wiener_h_from_samples(
    const int s0,
    const int s1,
    const int s2,
    const int s3,
    const int s4,
    const int s5) {
    const int sum = s0 + 5 * (-s1 + (s2 << 2) + (s3 << 2) - s4) + s5;
    return rtgmc_degrain_clamp_pixel((sum + 16) >> 5);
}

static inline int rtgmc_degrain_interp_halfpel_wiener_h(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY) {
    return rtgmc_degrain_interp_halfpel_wiener_h_from_samples(
        rtgmc_degrain_pixel_load(src, pitch, width, height, baseX - 2, baseY),
        rtgmc_degrain_pixel_load(src, pitch, width, height, baseX - 1, baseY),
        rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, baseY),
        rtgmc_degrain_pixel_load(src, pitch, width, height, baseX + 1, baseY),
        rtgmc_degrain_pixel_load(src, pitch, width, height, baseX + 2, baseY),
        rtgmc_degrain_pixel_load(src, pitch, width, height, baseX + 3, baseY));
}

static inline int rtgmc_degrain_interp_halfpel_wiener_hv(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY) {
    return rtgmc_degrain_interp_halfpel_wiener_h_from_samples(
        rtgmc_degrain_interp_halfpel_wiener_v(src, pitch, width, height, baseX - 2, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v(src, pitch, width, height, baseX - 1, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v(src, pitch, width, height, baseX, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v(src, pitch, width, height, baseX + 1, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v(src, pitch, width, height, baseX + 2, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v(src, pitch, width, height, baseX + 3, baseY));
}

static inline int rtgmc_degrain_interp_halfpel_wiener_v_mirror(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY) {
    const int sum =
        rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, baseY - 2)
        - 5 *
            (rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, baseY - 1)
            + 4 * rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, baseY)
            + 4 * rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, baseY + 1)
            - rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, baseY + 2))
        + rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, baseY + 3);
    return rtgmc_degrain_clamp_pixel((sum + 16) >> 5);
}

static inline int rtgmc_degrain_interp_halfpel_wiener_h_mirror(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY) {
    return rtgmc_degrain_interp_halfpel_wiener_h_from_samples(
        rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX - 2, baseY),
        rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX - 1, baseY),
        rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, baseY),
        rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + 1, baseY),
        rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + 2, baseY),
        rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + 3, baseY));
}

static inline int rtgmc_degrain_interp_halfpel_wiener_hv_mirror(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY) {
    return rtgmc_degrain_interp_halfpel_wiener_h_from_samples(
        rtgmc_degrain_interp_halfpel_wiener_v_mirror(src, pitch, width, height, baseX - 2, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v_mirror(src, pitch, width, height, baseX - 1, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v_mirror(src, pitch, width, height, baseX, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v_mirror(src, pitch, width, height, baseX + 1, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v_mirror(src, pitch, width, height, baseX + 2, baseY),
        rtgmc_degrain_interp_halfpel_wiener_v_mirror(src, pitch, width, height, baseX + 3, baseY));
}

static inline int rtgmc_degrain_interp_halfpel_weighted(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY,
    const int fracX,
    const int fracY,
    const int interpMode) {
    if (interpMode == 2) {
        if (fracX != 0 && fracY != 0) {
            return rtgmc_degrain_interp_halfpel_wiener_hv(src, pitch, width, height, baseX, baseY);
        }
        if (fracX != 0) {
            return rtgmc_degrain_interp_halfpel_wiener_h(src, pitch, width, height, baseX, baseY);
        }
        if (fracY != 0) {
            return rtgmc_degrain_interp_halfpel_wiener_v(src, pitch, width, height, baseX, baseY);
        }
    }

    const int offsets[4] = { -1, 0, 1, 2 };
    int weightsX[4] = { 0, 1, 0, 0 };
    int weightsY[4] = { 0, 1, 0, 0 };
    int denomXShift = 0;
    int denomYShift = 0;

    if (fracX != 0) {
        if (interpMode == 2) {
            weightsX[0] = -1; weightsX[1] = 9; weightsX[2] = 9; weightsX[3] = -1;
            denomXShift = 4;
        } else {
            weightsX[0] = 1; weightsX[1] = 3; weightsX[2] = 3; weightsX[3] = 1;
            denomXShift = 3;
        }
    }
    if (fracY != 0) {
        if (interpMode == 2) {
            weightsY[0] = -1; weightsY[1] = 9; weightsY[2] = 9; weightsY[3] = -1;
            denomYShift = 4;
        } else {
            weightsY[0] = 1; weightsY[1] = 3; weightsY[2] = 3; weightsY[3] = 1;
            denomYShift = 3;
        }
    }

    int sum = 0;
    for (int iy = 0; iy < 4; iy++) {
        if (weightsY[iy] == 0) {
            continue;
        }
        for (int ix = 0; ix < 4; ix++) {
            if (weightsX[ix] == 0) {
                continue;
            }
            const int sample = rtgmc_degrain_pixel_load(src, pitch, width, height, baseX + offsets[ix], baseY + offsets[iy]);
            sum += sample * weightsX[ix] * weightsY[iy];
        }
    }
    return rtgmc_degrain_clamp_pixel(rtgmc_degrain_round_rshift_signed(sum, denomXShift + denomYShift));
}

static inline int rtgmc_degrain_interp_halfpel_weighted_mirror(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY,
    const int fracX,
    const int fracY,
    const int interpMode) {
    if (interpMode == 2) {
        if (fracX != 0 && fracY != 0) {
            return rtgmc_degrain_interp_halfpel_wiener_hv_mirror(src, pitch, width, height, baseX, baseY);
        }
        if (fracX != 0) {
            return rtgmc_degrain_interp_halfpel_wiener_h_mirror(src, pitch, width, height, baseX, baseY);
        }
        if (fracY != 0) {
            return rtgmc_degrain_interp_halfpel_wiener_v_mirror(src, pitch, width, height, baseX, baseY);
        }
    }

    const int offsets[4] = { -1, 0, 1, 2 };
    int weightsX[4] = { 0, 1, 0, 0 };
    int weightsY[4] = { 0, 1, 0, 0 };
    int denomXShift = 0;
    int denomYShift = 0;

    if (fracX != 0) {
        if (interpMode == 2) {
            weightsX[0] = -1; weightsX[1] = 9; weightsX[2] = 9; weightsX[3] = -1;
            denomXShift = 4;
        } else {
            weightsX[0] = 1; weightsX[1] = 3; weightsX[2] = 3; weightsX[3] = 1;
            denomXShift = 3;
        }
    }
    if (fracY != 0) {
        if (interpMode == 2) {
            weightsY[0] = -1; weightsY[1] = 9; weightsY[2] = 9; weightsY[3] = -1;
            denomYShift = 4;
        } else {
            weightsY[0] = 1; weightsY[1] = 3; weightsY[2] = 3; weightsY[3] = 1;
            denomYShift = 3;
        }
    }

    int sum = 0;
    for (int iy = 0; iy < 4; iy++) {
        if (weightsY[iy] == 0) {
            continue;
        }
        for (int ix = 0; ix < 4; ix++) {
            if (weightsX[ix] == 0) {
                continue;
            }
            const int sample = rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + offsets[ix], baseY + offsets[iy]);
            sum += sample * weightsX[ix] * weightsY[iy];
        }
    }
    return rtgmc_degrain_clamp_pixel(rtgmc_degrain_round_rshift_signed(sum, denomXShift + denomYShift));
}

static inline int rtgmc_degrain_interp_halfpel_from_samples(
    const int s0,
    const int s1,
    const int s2,
    const int s3,
    const int s4,
    const int s5,
    const int interpMode) {
    if (interpMode == 2) {
        return rtgmc_degrain_interp_halfpel_wiener_h_from_samples(s0, s1, s2, s3, s4, s5);
    }
    const int sum = s1 + 3 * s2 + 3 * s3 + s4;
    return rtgmc_degrain_clamp_pixel((sum + 4) >> 3);
}

static inline int rtgmc_degrain_interp_pel4_h(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int y,
    const int fracX,
    const int interpMode) {
    if (fracX == 0) {
        return rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, y);
    }

    const int halfPix = (interpMode == 2)
        ? rtgmc_degrain_interp_halfpel_wiener_h(src, pitch, width, height, baseX, y)
        : rtgmc_degrain_interp_halfpel_from_samples(
            rtgmc_degrain_pixel_load(src, pitch, width, height, baseX - 2, y),
            rtgmc_degrain_pixel_load(src, pitch, width, height, baseX - 1, y),
            rtgmc_degrain_pixel_load(src, pitch, width, height, baseX, y),
            rtgmc_degrain_pixel_load(src, pitch, width, height, baseX + 1, y),
            rtgmc_degrain_pixel_load(src, pitch, width, height, baseX + 2, y),
            rtgmc_degrain_pixel_load(src, pitch, width, height, baseX + 3, y),
            interpMode);
    if (fracX == 2) {
        return halfPix;
    }

    const int side = rtgmc_degrain_pixel_load(src, pitch, width, height, baseX + (fracX > 2 ? 1 : 0), y);
    return (side + halfPix + 1) >> 1;
}

static inline int rtgmc_degrain_interp_pel4(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY,
    const int fracX,
    const int fracY,
    const int interpMode) {
    if ((fracX & 1) == 0 && (fracY & 1) == 0) {
        return rtgmc_degrain_interp_halfpel_weighted(src, pitch, width, height, baseX, baseY, fracX >> 1, fracY >> 1, interpMode);
    }
    if (fracY == 0) {
        return rtgmc_degrain_interp_pel4_h(src, pitch, width, height, baseX, baseY, fracX, interpMode);
    }

    const int halfPix = rtgmc_degrain_interp_halfpel_from_samples(
        rtgmc_degrain_interp_pel4_h(src, pitch, width, height, baseX, baseY - 2, fracX, interpMode),
        rtgmc_degrain_interp_pel4_h(src, pitch, width, height, baseX, baseY - 1, fracX, interpMode),
        rtgmc_degrain_interp_pel4_h(src, pitch, width, height, baseX, baseY,     fracX, interpMode),
        rtgmc_degrain_interp_pel4_h(src, pitch, width, height, baseX, baseY + 1, fracX, interpMode),
        rtgmc_degrain_interp_pel4_h(src, pitch, width, height, baseX, baseY + 2, fracX, interpMode),
        rtgmc_degrain_interp_pel4_h(src, pitch, width, height, baseX, baseY + 3, fracX, interpMode),
        interpMode);
    if (fracY == 2) {
        return halfPix;
    }

    const int side = rtgmc_degrain_interp_pel4_h(src, pitch, width, height, baseX, baseY + (fracY > 2 ? 1 : 0), fracX, interpMode);
    return (side + halfPix + 1) >> 1;
}

static inline int rtgmc_degrain_interp_pel4_h_mirror(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int y,
    const int fracX,
    const int interpMode) {
    if (fracX == 0) {
        return rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, y);
    }

    const int halfPix = (interpMode == 2)
        ? rtgmc_degrain_interp_halfpel_wiener_h_mirror(src, pitch, width, height, baseX, y)
        : rtgmc_degrain_interp_halfpel_from_samples(
            rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX - 2, y),
            rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX - 1, y),
            rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, y),
            rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + 1, y),
            rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + 2, y),
            rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + 3, y),
            interpMode);
    if (fracX == 2) {
        return halfPix;
    }

    const int side = rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + (fracX > 2 ? 1 : 0), y);
    return (side + halfPix + 1) >> 1;
}

static inline int rtgmc_degrain_interp_pel4_mirror(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int baseX,
    const int baseY,
    const int fracX,
    const int fracY,
    const int interpMode) {
    if ((fracX & 1) == 0 && (fracY & 1) == 0) {
        return rtgmc_degrain_interp_halfpel_weighted_mirror(src, pitch, width, height, baseX, baseY, fracX >> 1, fracY >> 1, interpMode);
    }
    if (fracY == 0) {
        return rtgmc_degrain_interp_pel4_h_mirror(src, pitch, width, height, baseX, baseY, fracX, interpMode);
    }

    const int halfPix = rtgmc_degrain_interp_halfpel_from_samples(
        rtgmc_degrain_interp_pel4_h_mirror(src, pitch, width, height, baseX, baseY - 2, fracX, interpMode),
        rtgmc_degrain_interp_pel4_h_mirror(src, pitch, width, height, baseX, baseY - 1, fracX, interpMode),
        rtgmc_degrain_interp_pel4_h_mirror(src, pitch, width, height, baseX, baseY,     fracX, interpMode),
        rtgmc_degrain_interp_pel4_h_mirror(src, pitch, width, height, baseX, baseY + 1, fracX, interpMode),
        rtgmc_degrain_interp_pel4_h_mirror(src, pitch, width, height, baseX, baseY + 2, fracX, interpMode),
        rtgmc_degrain_interp_pel4_h_mirror(src, pitch, width, height, baseX, baseY + 3, fracX, interpMode),
        interpMode);
    if (fracY == 2) {
        return halfPix;
    }

    const int side = rtgmc_degrain_interp_pel4_h_mirror(src, pitch, width, height, baseX, baseY + (fracY > 2 ? 1 : 0), fracX, interpMode);
    return (side + halfPix + 1) >> 1;
}

static inline int rtgmc_degrain_pixel_load_pel_mirror(
    __global const uchar *src,
    const int pitch,
    const int width,
    const int height,
    const int xPel,
    const int yPel,
    const int pel,
    const int subpelInterp) {
    if (pel <= 1) {
        return rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, xPel, yPel);
    }

    const int baseX = rtgmc_degrain_floor_div_pel(xPel, pel);
    const int baseY = rtgmc_degrain_floor_div_pel(yPel, pel);
    const int fracX = rtgmc_degrain_floor_mod_pel(xPel, baseX, pel);
    const int fracY = rtgmc_degrain_floor_mod_pel(yPel, baseY, pel);
    if (fracX == 0 && fracY == 0) {
        return rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX, baseY);
    }

    if (pel == 2 && subpelInterp >= 1) {
        return rtgmc_degrain_interp_halfpel_weighted_mirror(src, pitch, width, height, baseX, baseY, fracX, fracY, subpelInterp);
    }
    if (pel == 4 && subpelInterp >= 1) {
        return rtgmc_degrain_interp_pel4_mirror(src, pitch, width, height, baseX, baseY, fracX, fracY, subpelInterp);
    }

    const int p00 = rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX,     baseY);
    const int p10 = rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + 1, baseY);
    const int p01 = rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX,     baseY + 1);
    const int p11 = rtgmc_degrain_pixel_load_mirror(src, pitch, width, height, baseX + 1, baseY + 1);
    const int invX = pel - fracX;
    const int invY = pel - fracY;
    const int value = p00 * invX * invY
        + p10 * fracX * invY
        + p01 * invX * fracY
        + p11 * fracX * fracY;
    return rtgmc_degrain_round_rshift_signed(value, rtgmc_degrain_pel_rshift(pel) << 1);
}

static inline int rtgmc_degrain_compensated_sample(
    __global const uchar *ref,
    const int refPitch,
    const int width,
    const int height,
    __global const rtgmc_degrain_mv_t *mv,
    const int block,
    const int refDirection,
    const int refs,
    const int planeScaleX,
    const int planeScaleY,
    const int x,
    const int y,
    const int pel,
    const int subpelInterp) {
    const int clampedRefDirection = clamp(refDirection, 0, refs - 1);
    const int index = block * refs + clampedRefDirection;
    const rtgmc_degrain_mv_t motion = mv[index];
    const int scaledDx = rtgmc_degrain_floor_rshift_signed((int)motion.dx, rtgmc_degrain_plane_scale_rshift(max(planeScaleX, 1)));
    const int scaledDy = rtgmc_degrain_floor_rshift_signed((int)motion.dy, rtgmc_degrain_plane_scale_rshift(max(planeScaleY, 1)));
    if (pel <= 1) {
        const int sampleX = x + scaledDx;
        const int sampleY = y + scaledDy;
        if ((uint)sampleX < (uint)width && (uint)sampleY < (uint)height) {
            return rtgmc_degrain_pixel_load_unchecked(ref, refPitch, sampleX, sampleY);
        }
        return rtgmc_degrain_pixel_load_mirror(ref, refPitch, width, height, sampleX, sampleY);
    }
    return rtgmc_degrain_pixel_load_pel_mirror(
        ref, refPitch, width, height,
        x * pel + scaledDx,
        y * pel + scaledDy,
        pel, subpelInterp);
}

static inline int rtgmc_degrain_ref_direction_disabled(const uint disableMask, const int refDirection) {
    return ((disableMask >> refDirection) & 1u) != 0u;
}

static inline int rtgmc_degrain_reference_is_valid(
    __global const rtgmc_degrain_mv_t *mv,
    __global const rtgmc_degrain_sad_t *sad,
    const int block,
    const int refDirection,
    const int refs,
    const uint thsad,
    const int directionDisabled) {
    if (directionDisabled) {
        return 0;
    }
    const int clampedRefDirection = clamp(refDirection, 0, refs - 1);
    const int index = block * refs + clampedRefDirection;
    return ((int)mv[index].refdir == clampedRefDirection) && (sad[index].sad < thsad);
}

static inline int rtgmc_degrain_compensate_block_sample_cur(
    const int fallback,
    __global const uchar *ref,
    const int pitch,
    const int width,
    const int height,
    __global const rtgmc_degrain_mv_t *mv,
    __global const rtgmc_degrain_sad_t *sad,
    const int block,
    const int refDirection,
    const int refs,
    const uint thsad,
    const int directionDisabled,
    const int planeScaleX,
    const int planeScaleY,
    const int x,
    const int y,
    const int pel,
    const int subpelInterp) {
    if (directionDisabled) {
        return fallback;
    }
    const int clampedRefDirection = clamp(refDirection, 0, refs - 1);
    const int index = block * refs + clampedRefDirection;
    const rtgmc_degrain_mv_t motion = mv[index];
    if (((int)motion.refdir != clampedRefDirection) || (sad[index].sad >= thsad)) {
        return fallback;
    }
    const int scaledDx = rtgmc_degrain_floor_rshift_signed((int)motion.dx, rtgmc_degrain_plane_scale_rshift(max(planeScaleX, 1)));
    const int scaledDy = rtgmc_degrain_floor_rshift_signed((int)motion.dy, rtgmc_degrain_plane_scale_rshift(max(planeScaleY, 1)));
    if (pel <= 1) {
        const int sampleX = x + scaledDx;
        const int sampleY = y + scaledDy;
        if ((uint)sampleX < (uint)width && (uint)sampleY < (uint)height) {
            return rtgmc_degrain_pixel_load_unchecked(ref, pitch, sampleX, sampleY);
        }
        return rtgmc_degrain_pixel_load_mirror(ref, pitch, width, height, sampleX, sampleY);
    }
    return rtgmc_degrain_pixel_load_pel_mirror(
        ref, pitch, width, height,
        x * pel + scaledDx,
        y * pel + scaledDy,
        pel, subpelInterp);
}

static inline int rtgmc_degrain_compensate_block_sample(
    __global const uchar *ref0,
    __global const uchar *ref,
    const int pitch,
    const int width,
    const int height,
    __global const rtgmc_degrain_mv_t *mv,
    __global const rtgmc_degrain_sad_t *sad,
    const int block,
    const int refDirection,
    const int refs,
    const uint thsad,
    const int directionDisabled,
    const int planeScaleX,
    const int planeScaleY,
    const int x,
    const int y,
    const int pel,
    const int subpelInterp) {
    const int useReference = rtgmc_degrain_reference_is_valid(mv, sad, block, refDirection, refs, thsad, directionDisabled);
    return useReference
        ? rtgmc_degrain_compensated_sample(ref, pitch, width, height, mv, block, refDirection, refs, planeScaleX, planeScaleY, x, y, pel, subpelInterp)
        : rtgmc_degrain_pixel_load(ref0, pitch, width, height, x, y);
}

static inline int rtgmc_degrain_scale_floor(const int value, const int scale) {
    return value / max(scale, 1);
}

static inline int rtgmc_degrain_block_origin(const int block, const int step) {
    return block * max(step, 1);
}

static inline int rtgmc_degrain_is_covered_pixel(
    const int x,
    const int y,
    const int coveredWidth,
    const int coveredHeight) {
    return x < coveredWidth && y < coveredHeight;
}

static inline void rtgmc_degrain_accumulate_weighted_sample_fp32(
    __private float *sampleSum,
    __private float *weightSum,
    const int sample,
    const float weight) {
    if (weight > 0.0f) {
        *sampleSum = fma((float)sample, weight, *sampleSum);
        *weightSum += weight;
    }
}

static inline int rtgmc_degrain_finalize_weighted_sample_fp32(
    const float sampleSum,
    const float weightSum,
    const int fallback) {
    return (weightSum > 0.0f) ? convert_int_rte(sampleSum / weightSum) : fallback;
}

static inline int rtgmc_degrain_compensate_overlap_pixel_value(
    __global const uchar *cur,
    const int curPitch,
    __global const uchar *ref0,
    __global const uchar *ref,
    const int refDirection,
    const int width,
    const int height,
    __global const rtgmc_degrain_mv_t *mv,
    __global const rtgmc_degrain_sad_t *sad,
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
    const int x,
    const int y,
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int fallback = rtgmc_degrain_pixel_load(cur, curPitch, width, height, x, y);
    const int scaleX = max(planeScaleX, 1);
    const int scaleY = max(planeScaleY, 1);
    const int renderBlockSize = blockSize;
    const int renderOverlap = overlap;
    const int renderStep = step;
    const int renderBlocksX = blocksX;
    const int renderBlocksY = blocksY;
    const int renderCoveredWidth = coveredWidth;
    const int renderCoveredHeight = coveredHeight;
    if (!rtgmc_degrain_is_covered_pixel(x, y, renderCoveredWidth, renderCoveredHeight)) {
        return fallback;
    }

    const int planeBlockSizeX = max(rtgmc_degrain_scale_floor(renderBlockSize, scaleX), 1);
    const int planeBlockSizeY = max(rtgmc_degrain_scale_floor(renderBlockSize, scaleY), 1);
    const int planeOverlapX = max(rtgmc_degrain_scale_floor(renderOverlap, scaleX), 0);
    const int planeOverlapY = max(rtgmc_degrain_scale_floor(renderOverlap, scaleY), 0);
    const int planeStepX = max(rtgmc_degrain_scale_floor(renderStep, scaleX), 1);
    const int planeStepY = max(rtgmc_degrain_scale_floor(renderStep, scaleY), 1);
    const int primaryBlockX = min(x / planeStepX, renderBlocksX - 1);
    const int primaryBlockY = min(y / planeStepY, renderBlocksY - 1);
    const int primaryBaseX = rtgmc_degrain_block_origin(primaryBlockX, planeStepX);
    const int primaryBaseY = rtgmc_degrain_block_origin(primaryBlockY, planeStepY);
    const int primaryLocalX = x - primaryBaseX;
    const int primaryLocalY = y - primaryBaseY;
    const int primaryBlock = primaryBlockY * renderBlocksX + primaryBlockX;
    const int usePrevBlockX = planeOverlapX > 0 && primaryBlockX > 0 && primaryLocalX < planeOverlapX;
    const int usePrevBlockY = planeOverlapY > 0 && primaryBlockY > 0 && primaryLocalY < planeOverlapY;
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
    const int directionDisabled = rtgmc_degrain_ref_direction_disabled(disableMask, refDirection);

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
            const int sample = rtgmc_degrain_compensate_block_sample(
                ref0, ref, curPitch,
                width, height,
                mv, sad,
                block, refDirection, refs, thsad, directionDisabled,
                planeScaleX, planeScaleY,
                x, y,
                pel, subpelInterp);
            rtgmc_degrain_accumulate_weighted_sample_fp32(&sampleSum, &weightSum, sample, wx[bxIndex] * wy[byIndex]);
        }
    }

    return rtgmc_degrain_finalize_weighted_sample_fp32(sampleSum, weightSum, fallback);
}

// rtgmc_degrain_compensate_overlap_pixel_valueを前後2方向まとめて求める版。
// ブロック位置・重ね合わせの重み・ブロック範囲の判定は方向に依らないので1回だけ計算し、
// 方向ごとの加算 (ブロックの順序とfma) と最後の除算は元の関数と同じに保つので、結果は一致する。
static inline int2 rtgmc_degrain_compensate_overlap_pixel_value_pair(
    __global const uchar *cur,
    const int curPitch,
    __global const uchar *refBack,
    __global const uchar *refForw,
    const int refDirectionBack,
    const int refDirectionForw,
    const int width,
    const int height,
    __global const rtgmc_degrain_mv_t *mv,
    __global const rtgmc_degrain_sad_t *sad,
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
    const int x,
    const int y,
    const int refs,
    const int pel,
    const int subpelInterp) {
    const int fallback = rtgmc_degrain_pixel_load(cur, curPitch, width, height, x, y);
    const int scaleX = max(planeScaleX, 1);
    const int scaleY = max(planeScaleY, 1);
    if (!rtgmc_degrain_is_covered_pixel(x, y, coveredWidth, coveredHeight)) {
        return (int2)(fallback, fallback);
    }

    const int planeBlockSizeX = max(rtgmc_degrain_scale_floor(blockSize, scaleX), 1);
    const int planeBlockSizeY = max(rtgmc_degrain_scale_floor(blockSize, scaleY), 1);
    const int planeOverlapX = max(rtgmc_degrain_scale_floor(overlap, scaleX), 0);
    const int planeOverlapY = max(rtgmc_degrain_scale_floor(overlap, scaleY), 0);
    const int planeStepX = max(rtgmc_degrain_scale_floor(step, scaleX), 1);
    const int planeStepY = max(rtgmc_degrain_scale_floor(step, scaleY), 1);
    const bool uniformBlock16X = (planeStepX == 16 && planeOverlapX == 16
        && get_local_size(0) == 16 && (int)get_group_id(0) < blocksX);
    const bool uniformBlock16Y = (planeStepY == 16 && planeOverlapY == 16
        && get_local_size(1) == 16 && (int)get_group_id(1) < blocksY);
    const int primaryBlockX = uniformBlock16X
        ? (int)get_group_id(0)
        : min((int)((uint)x / (uint)planeStepX), blocksX - 1);
    const int primaryBlockY = uniformBlock16Y
        ? (int)get_group_id(1)
        : min((int)((uint)y / (uint)planeStepY), blocksY - 1);
    const int primaryBaseX = rtgmc_degrain_block_origin(primaryBlockX, planeStepX);
    const int primaryBaseY = rtgmc_degrain_block_origin(primaryBlockY, planeStepY);
    const int primaryLocalX = x - primaryBaseX;
    const int primaryLocalY = y - primaryBaseY;
    const int primaryBlock = primaryBlockY * blocksX + primaryBlockX;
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
    const int blockRows[2] = { primaryBlock, primaryBlock - blocksX };
    const int blockCountX = usePrevBlockX ? 2 : 1;
    const int blockCountY = usePrevBlockY ? 2 : 1;
    const int directionDisabledBack = rtgmc_degrain_ref_direction_disabled(disableMask, refDirectionBack);
    const int directionDisabledForw = rtgmc_degrain_ref_direction_disabled(disableMask, refDirectionForw);

    float sampleSumBack = 0.0f;
    float weightSumBack = 0.0f;
    float sampleSumForw = 0.0f;
    float weightSumForw = 0.0f;
    for (int byIndex = 0; byIndex < blockCountY; byIndex++) {
        const int blockY = blockYs[byIndex];
        const int localY = localYs[byIndex];
        const int blockRow = blockRows[byIndex];
        for (int bxIndex = 0; bxIndex < blockCountX; bxIndex++) {
            const int blockX = blockXs[bxIndex];
            const int localX = localXs[bxIndex];
            if (localX < 0 || localX >= planeBlockSizeX || localY < 0 || localY >= planeBlockSizeY
                || blockX < 0 || blockX >= blocksX || blockY < 0 || blockY >= blocksY) {
                continue;
            }
            const int block = blockRow - bxIndex;
            const float weight = wx[bxIndex] * wy[byIndex];
            const int sampleBack = rtgmc_degrain_compensate_block_sample_cur(
                fallback, refBack, curPitch, width, height, mv, sad,
                block, refDirectionBack, refs, thsad, directionDisabledBack,
                scaleX, scaleY, x, y, pel, subpelInterp);
            const int sampleForw = rtgmc_degrain_compensate_block_sample_cur(
                fallback, refForw, curPitch, width, height, mv, sad,
                block, refDirectionForw, refs, thsad, directionDisabledForw,
                scaleX, scaleY, x, y, pel, subpelInterp);
            rtgmc_degrain_accumulate_weighted_sample_fp32(&sampleSumBack, &weightSumBack, sampleBack, weight);
            rtgmc_degrain_accumulate_weighted_sample_fp32(&sampleSumForw, &weightSumForw, sampleForw, weight);
        }
    }
    return (int2)(
        rtgmc_degrain_finalize_weighted_sample_fp32(sampleSumBack, weightSumBack, fallback),
        rtgmc_degrain_finalize_weighted_sample_fp32(sampleSumForw, weightSumForw, fallback));
}

static inline int rtgmc_retouch_median3(const int a, const int b, const int c) {
    const int lo = min(a, b);
    const int hi = max(a, b);
    return max(lo, min(hi, c));
}

static inline void rtgmc_retouch_sort2(int *a, int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = lo;
    *b = hi;
}

static inline void rtgmc_retouch_sort2_desc(int *a, int *b) {
    const int lo = min(*a, *b);
    const int hi = max(*a, *b);
    *a = hi;
    *b = lo;
}

// Batcher's Bitonic Sort (1968), 8 elements / 24 comparisons / depth 6.
static inline void rtgmc_retouch_sort8(__private int *v) {
    rtgmc_retouch_sort2     (&v[0], &v[1]); rtgmc_retouch_sort2_desc(&v[2], &v[3]); rtgmc_retouch_sort2     (&v[4], &v[5]); rtgmc_retouch_sort2_desc(&v[6], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[2]); rtgmc_retouch_sort2     (&v[1], &v[3]); rtgmc_retouch_sort2_desc(&v[4], &v[6]); rtgmc_retouch_sort2_desc(&v[5], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[1]); rtgmc_retouch_sort2     (&v[2], &v[3]); rtgmc_retouch_sort2_desc(&v[4], &v[5]); rtgmc_retouch_sort2_desc(&v[6], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[4]); rtgmc_retouch_sort2     (&v[1], &v[5]); rtgmc_retouch_sort2     (&v[2], &v[6]); rtgmc_retouch_sort2     (&v[3], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[2]); rtgmc_retouch_sort2     (&v[1], &v[3]); rtgmc_retouch_sort2     (&v[4], &v[6]); rtgmc_retouch_sort2     (&v[5], &v[7]);
    rtgmc_retouch_sort2     (&v[0], &v[1]); rtgmc_retouch_sort2     (&v[2], &v[3]); rtgmc_retouch_sort2     (&v[4], &v[5]); rtgmc_retouch_sort2     (&v[6], &v[7]);
}

static inline int rtgmc_retouch_detail_ref_vertical_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    const int pixCenter = read_pix_clamped(src, x, y, pitch, width, height);
    const int pixUpper = (y > 0) ? read_pix_clamped(src, x, y - 1, pitch, width, height) : pixCenter;
    const int pixLower = (y + 1 < height) ? read_pix_clamped(src, x, y + 1, pitch, width, height) : pixCenter;
    const int triadSum = pixUpper + pixCenter + pixLower;
    const int pairLowerMin = min(pixUpper, pixCenter);
    const int pairLowerMax = max(pixUpper, pixCenter);
    const int triadMedian = max(pairLowerMin, min(pairLowerMax, pixLower));
    return (triadSum - triadMedian + 1) >> 1;
}

static inline int rtgmc_retouch_removegrain12_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return read_pix_clamped(src, x, y, pitch, width, height);
    }
    const int p00 = read_pix_clamped(src, x - 1, y - 1, pitch, width, height);
    const int p10 = read_pix_clamped(src, x,     y - 1, pitch, width, height);
    const int p20 = read_pix_clamped(src, x + 1, y - 1, pitch, width, height);
    const int p01 = read_pix_clamped(src, x - 1, y,     pitch, width, height);
    const int p11 = read_pix_clamped(src, x,     y,     pitch, width, height);
    const int p21 = read_pix_clamped(src, x + 1, y,     pitch, width, height);
    const int p02 = read_pix_clamped(src, x - 1, y + 1, pitch, width, height);
    const int p12 = read_pix_clamped(src, x,     y + 1, pitch, width, height);
    const int p22 = read_pix_clamped(src, x + 1, y + 1, pitch, width, height);
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

static inline int rtgmc_retouch_removegrain_smooth_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    return rtgmc_retouch_removegrain12_value(src, x, y, pitch, width, height);
}

static inline int rtgmc_retouch_verticalcleaner1_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    if (y <= 0 || y >= height - 1) {
        return read_pix_clamped(src, x, y, pitch, width, height);
    }
    const int top = read_pix_clamped(src, x, y - 1, pitch, width, height);
    const int center = read_pix_clamped(src, x, y, pitch, width, height);
    const int bottom = read_pix_clamped(src, x, y + 1, pitch, width, height);
    return rtgmc_retouch_median3(top, center, bottom);
}

static inline int rtgmc_retouch_blur10h_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height
) {
    const int center = read_pix_clamped(src, x, y, pitch, width, height);
    const int left = (x > 0) ? read_pix_clamped(src, x - 1, y, pitch, width, height) : center;
    const int right = (x + 1 < width) ? read_pix_clamped(src, x + 1, y, pitch, width, height) : center;
    return (left + 2 * center + right + 2) >> 2;
}

static inline int rtgmc_retouch_precise_clamp_value(const int src, const int ref) {
    if (src < ref) {
        return min(src + 1, max_val);
    }
    if (src > ref) {
        return max(src - 1, 0);
    }
    return src;
}

static inline int rtgmc_retouch_make_diff_value(const int a, const int b) {
    return clamp(a - b + range_half, 0, max_val);
}

static inline int rtgmc_retouch_add_diff_value(const int src, const int diff) {
    return clamp(src + diff - range_half, 0, max_val);
}

static inline int rtgmc_retouch_round_clamp(const float value) {
    return (int)(clamp(value, 0.0f, (float)max_val) + 0.5f);
}

static inline void rtgmc_retouch_ref_ring_minmax(
    const __global uchar *ref,
    const int x, const int y,
    const int refPitch,
    const int width, const int height,
    __private int *minv,
    __private int *maxv
) {
#pragma unroll
    for (int dy = -1; dy <= 1; dy++) {
#pragma unroll
        for (int dx = -1; dx <= 1; dx++) {
            if (dx != 0 || dy != 0) {
                const int sample = read_pix_clamped(ref, x + dx, y + dy, refPitch, width, height);
                *minv = min(*minv, sample);
                *maxv = max(*maxv, sample);
            }
        }
    }
}

static inline void rtgmc_retouch_collect_ref_ring(
    __private int *dst,
    const __global uchar *ref,
    const int x, const int y,
    const int refPitch,
    const int width, const int height
) {
    int count = 0;
#pragma unroll
    for (int dy = -1; dy <= 1; dy++) {
#pragma unroll
        for (int dx = -1; dx <= 1; dx++) {
            if (dx != 0 || dy != 0) {
                dst[count++] = read_pix_clamped(ref, x + dx, y + dy, refPitch, width, height);
            }
        }
    }
}

static inline int rtgmc_retouch_repair_mode1_value(
    const __global uchar *src, const __global uchar *ref,
    const int x, const int y,
    const int srcPitch, const int refPitch,
    const int width, const int height
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return read_pix_clamped(src, x, y, srcPitch, width, height);
    }
    const int s = read_pix_clamped(src, x, y, srcPitch, width, height);
    int minv = s;
    int maxv = s;
    rtgmc_retouch_ref_ring_minmax(ref, x, y, refPitch, width, height, &minv, &maxv);
    return clamp(s, minv, maxv);
}

static inline int rtgmc_retouch_repair_mode12_value(
    const __global uchar *src, const __global uchar *ref,
    const int x, const int y,
    const int srcPitch, const int refPitch,
    const int width, const int height
) {
    const int s = read_pix_clamped(src, x, y, srcPitch, width, height);
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        return s;
    }
    int v[8];
    rtgmc_retouch_collect_ref_ring(v, ref, x, y, refPitch, width, height);
    rtgmc_retouch_sort8(v);
    const int c = read_pix_clamped(ref, x, y, refPitch, width, height);
    const int lo = min(v[1], c);
    const int hi = max(v[6], c);
    return clamp(s, lo, hi);
}

static inline int rtgmc_retouch_removegrain12_diff_value(
    const __global uchar *src, const int srcPitch,
    const __global uchar *base, const int basePitch,
    const int x, const int y, const int width, const int height
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_retouch_make_diff_value(
            read_pix_clamped(src, x, y, srcPitch, width, height),
            read_pix_clamped(base, x, y, basePitch, width, height));
    }
    const int p00 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x - 1, y - 1, srcPitch, width, height),
        read_pix_clamped(base, x - 1, y - 1, basePitch, width, height));
    const int p10 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x, y - 1, srcPitch, width, height),
        read_pix_clamped(base, x, y - 1, basePitch, width, height));
    const int p20 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x + 1, y - 1, srcPitch, width, height),
        read_pix_clamped(base, x + 1, y - 1, basePitch, width, height));
    const int p01 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x - 1, y, srcPitch, width, height),
        read_pix_clamped(base, x - 1, y, basePitch, width, height));
    const int p11 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x, y, srcPitch, width, height),
        read_pix_clamped(base, x, y, basePitch, width, height));
    const int p21 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x + 1, y, srcPitch, width, height),
        read_pix_clamped(base, x + 1, y, basePitch, width, height));
    const int p02 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x - 1, y + 1, srcPitch, width, height),
        read_pix_clamped(base, x - 1, y + 1, basePitch, width, height));
    const int p12 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x, y + 1, srcPitch, width, height),
        read_pix_clamped(base, x, y + 1, basePitch, width, height));
    const int p22 = rtgmc_retouch_make_diff_value(
        read_pix_clamped(src, x + 1, y + 1, srcPitch, width, height),
        read_pix_clamped(base, x + 1, y + 1, basePitch, width, height));
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

static inline int rtgmc_retouch_detail_ref_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height,
    const int precise
) {
    const int detailRef = rtgmc_retouch_detail_ref_vertical_value(src, x, y, pitch, width, height);
    if (precise == 0) {
        return detailRef;
    }
    const int srcPix = read_pix_clamped(src, x, y, pitch, width, height);
    return rtgmc_retouch_precise_clamp_value(detailRef, srcPix);
}

// 縦3画素の整数丸めを保ちながら、隣接3列をレジスタ上でまとめて処理する。
static inline int3 rtgmc_retouch_detail_ref_triad3(
    const int3 upper, const int3 center, const int3 lower, const int precise
) {
    const int3 median = max(min(upper, center), min(max(upper, center), lower));
    int3 value = (upper + center + lower - median + 1) >> 1;
    if (precise != 0) {
        value = clamp(value + ((value < center) & 1) - ((value > center) & 1), 0, max_val);
    }
    return value;
}

static inline int rtgmc_retouch_detail_ref_blur_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height,
    const int precise
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_retouch_detail_ref_value(src, x, y, pitch, width, height, precise);
    }
    if (y >= 2 && y < height - 2) {
        // 9点の縦近傍に重複する読出しを5行×3列にまとめる。端の行は従来の処理を使う。
        const int3 r0 = convert_int3(vload3(0, (const __global Type *)(src + (y - 2) * pitch) + x - 1));
        const int3 r1 = convert_int3(vload3(0, (const __global Type *)(src + (y - 1) * pitch) + x - 1));
        const int3 r2 = convert_int3(vload3(0, (const __global Type *)(src + y * pitch) + x - 1));
        const int3 r3 = convert_int3(vload3(0, (const __global Type *)(src + (y + 1) * pitch) + x - 1));
        const int3 r4 = convert_int3(vload3(0, (const __global Type *)(src + (y + 2) * pitch) + x - 1));
        const int3 p0 = rtgmc_retouch_detail_ref_triad3(r0, r1, r2, precise);
        const int3 p1 = rtgmc_retouch_detail_ref_triad3(r1, r2, r3, precise);
        const int3 p2 = rtgmc_retouch_detail_ref_triad3(r2, r3, r4, precise);
        const int3 sum = p0 + 2 * p1 + p2;
        return (sum.s0 + 2 * sum.s1 + sum.s2 + 8) >> 4;
    }
    const int p00 = rtgmc_retouch_detail_ref_value(src, x - 1, y - 1, pitch, width, height, precise);
    const int p10 = rtgmc_retouch_detail_ref_value(src, x,     y - 1, pitch, width, height, precise);
    const int p20 = rtgmc_retouch_detail_ref_value(src, x + 1, y - 1, pitch, width, height, precise);
    const int p01 = rtgmc_retouch_detail_ref_value(src, x - 1, y,     pitch, width, height, precise);
    const int p11 = rtgmc_retouch_detail_ref_value(src, x,     y,     pitch, width, height, precise);
    const int p21 = rtgmc_retouch_detail_ref_value(src, x + 1, y,     pitch, width, height, precise);
    const int p02 = rtgmc_retouch_detail_ref_value(src, x - 1, y + 1, pitch, width, height, precise);
    const int p12 = rtgmc_retouch_detail_ref_value(src, x,     y + 1, pitch, width, height, precise);
    const int p22 = rtgmc_retouch_detail_ref_value(src, x + 1, y + 1, pitch, width, height, precise);
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

static inline int rtgmc_retouch_stronger_non_neutral(const int candidate, const int baseline) {
    const int candidateOffset = candidate - range_half;
    const int baselineOffset = baseline - range_half;
    return (abs(candidateOffset) > abs(baselineOffset)) ? candidate : range_half;
}

static inline int rtgmc_retouch_vertical_balance_delta_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height,
    const float edgeNarrowingGain
) {
    const int srcPix = read_pix_clamped(src, x, y, pitch, width, height);
    const int cleaned = rtgmc_retouch_verticalcleaner1_value(src, x, y, pitch, width, height);
    const float value = fma((float)(cleaned - srcPix), edgeNarrowingGain, (float)range_half);
    return rtgmc_retouch_round_clamp(value);
}

static inline int rtgmc_retouch_horizontal_balance_delta_value(
    const __global uchar *src, int x, int y,
    const int pitch, const int width, const int height,
    const float edgeNarrowingGain
) {
    x = clamp(x, 0, width - 1);
    y = clamp(y, 0, height - 1);
    const int center = rtgmc_retouch_vertical_balance_delta_value(src, x, y, pitch, width, height, edgeNarrowingGain);
    const int left = (x > 0)
        ? rtgmc_retouch_vertical_balance_delta_value(src, x - 1, y, pitch, width, height, edgeNarrowingGain)
        : center;
    const int right = (x + 1 < width)
        ? rtgmc_retouch_vertical_balance_delta_value(src, x + 1, y, pitch, width, height, edgeNarrowingGain)
        : center;
    return (left + 2 * center + right + 2) >> 2;
}

static inline int rtgmc_retouch_area_balance_delta_value(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height,
    const float edgeNarrowingGain
) {
    if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
        return rtgmc_retouch_horizontal_balance_delta_value(src, x, y, pitch, width, height, edgeNarrowingGain);
    }
    const int p00 = rtgmc_retouch_horizontal_balance_delta_value(src, x - 1, y - 1, pitch, width, height, edgeNarrowingGain);
    const int p10 = rtgmc_retouch_horizontal_balance_delta_value(src, x,     y - 1, pitch, width, height, edgeNarrowingGain);
    const int p20 = rtgmc_retouch_horizontal_balance_delta_value(src, x + 1, y - 1, pitch, width, height, edgeNarrowingGain);
    const int p01 = rtgmc_retouch_horizontal_balance_delta_value(src, x - 1, y,     pitch, width, height, edgeNarrowingGain);
    const int p11 = rtgmc_retouch_horizontal_balance_delta_value(src, x,     y,     pitch, width, height, edgeNarrowingGain);
    const int p21 = rtgmc_retouch_horizontal_balance_delta_value(src, x + 1, y,     pitch, width, height, edgeNarrowingGain);
    const int p02 = rtgmc_retouch_horizontal_balance_delta_value(src, x - 1, y + 1, pitch, width, height, edgeNarrowingGain);
    const int p12 = rtgmc_retouch_horizontal_balance_delta_value(src, x,     y + 1, pitch, width, height, edgeNarrowingGain);
    const int p22 = rtgmc_retouch_horizontal_balance_delta_value(src, x + 1, y + 1, pitch, width, height, edgeNarrowingGain);
    const int sum =
        p00 + 2 * p10 + p20 +
        2 * p01 + 4 * p11 + 2 * p21 +
        p02 + 2 * p12 + p22;
    return (sum + 8) >> 4;
}

static inline int rtgmc_retouch_temporal_detail_guard_value(
    const int srcPix,
    const __global uchar *ref,
    const __global uchar *motionBack,
    const __global uchar *motionForw,
    const int x, const int y,
    const int refPitch, const int motionBackPitch, const int motionForwPitch,
    const int width, const int height,
    const int sovs
) {
    const int refPix = read_pix_clamped(ref, x, y, refPitch, width, height);
    const int motionBackPix = read_pix_clamped(motionBack, x, y, motionBackPitch, width, height);
    const int motionForwPix = read_pix_clamped(motionForw, x, y, motionForwPitch, width, height);
    const int lower = min(refPix, min(motionBackPix, motionForwPix)) - sovs;
    const int upper = max(refPix, max(motionBackPix, motionForwPix)) + sovs;
    return clamp(srcPix, max(0, lower), min(max_val, upper));
}

static inline int rtgmc_retouch_temporal_detail_guard_value_inline_comp(
    const int srcPix,
    const __global uchar *ref,
    const int x, const int y,
    const int refPitch,
    const int width, const int height,
    const __global uchar *compCur,
    const int compCurPitch,
    const __global uchar *compRefBack,
    const __global uchar *compRefForw,
    const int compRefDirBack,
    const int compRefDirForw,
    const __global rtgmc_degrain_mv_t *compMv,
    const __global rtgmc_degrain_sad_t *compSad,
    const int compBlocksX,
    const int compBlocksY,
    const int compBlockSize,
    const int compOverlap,
    const int compStep,
    const int compCoveredWidth,
    const int compCoveredHeight,
    const int compPlaneScaleX,
    const int compPlaneScaleY,
    const uint compThsad,
    const uint compDisableMask,
    const __global float *compWindowRamp,
    const int compWidth,
    const int compHeight,
    const int compRefs,
    const int compPel,
    const int compSubpelInterp,
    const int sovs
) {
    const int refPix = read_pix_clamped(ref, x, y, refPitch, width, height);
    const int2 motionPix = rtgmc_degrain_compensate_overlap_pixel_value_pair(
        compCur, compCurPitch,
        compRefBack, compRefForw,
        compRefDirBack, compRefDirForw,
        compWidth, compHeight,
        compMv, compSad,
        compBlocksX, compBlocksY,
        compBlockSize, compOverlap, compStep,
        compCoveredWidth, compCoveredHeight,
        compPlaneScaleX, compPlaneScaleY,
        compThsad, compDisableMask,
        compWindowRamp,
        x, y,
        compRefs, compPel, compSubpelInterp);
    const int motionBackPix = motionPix.x;
    const int motionForwPix = motionPix.y;
    const int lower = min(refPix, min(motionBackPix, motionForwPix)) - sovs;
    const int upper = max(refPix, max(motionBackPix, motionForwPix)) + sovs;
    return clamp(srcPix, max(0, lower), min(max_val, upper));
}

static inline int rtgmc_retouch_spatial_min(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height,
    const int radius
) {
    int value = max_val;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            value = min(value, read_pix_clamped(src, x + dx, y + dy, pitch, width, height));
        }
    }
    return value;
}

static inline int rtgmc_retouch_spatial_max(
    const __global uchar *src, const int x, const int y,
    const int pitch, const int width, const int height,
    const int radius
) {
    int value = 0;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            value = max(value, read_pix_clamped(src, x + dx, y + dy, pitch, width, height));
        }
    }
    return value;
}

__kernel void kernel_rtgmc_retouch_copy(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height));
}

__kernel void kernel_rtgmc_retouch_repair1(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict ref, const int refPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        rtgmc_retouch_repair_mode1_value((const __global uchar *)src, (const __global uchar *)ref, ix, iy, srcPitch, refPitch, width, height));
}

__kernel void kernel_rtgmc_retouch_repair12(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict ref, const int refPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        rtgmc_retouch_repair_mode12_value((const __global uchar *)src, (const __global uchar *)ref, ix, iy, srcPitch, refPitch, width, height));
}

__kernel void kernel_rtgmc_retouch_removegrain12(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        rtgmc_retouch_removegrain12_value((const __global uchar *)src, ix, iy, srcPitch, width, height));
}

__kernel void kernel_rtgmc_retouch_removegrain11(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        rtgmc_retouch_removegrain12_value((const __global uchar *)src, ix, iy, srcPitch, width, height));
}

__kernel void kernel_rtgmc_retouch_detail_ref_vertical(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        rtgmc_retouch_detail_ref_vertical_value((const __global uchar *)src, ix, iy, srcPitch, width, height));
}

__kernel void kernel_rtgmc_retouch_precise_clamp(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict ref, const int refPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int refPix = read_pix_clamped((const __global uchar *)ref, ix, iy, refPitch, width, height);
    write_pix((__global uchar *)dst, ix, iy, dstPitch, rtgmc_retouch_precise_clamp_value(srcPix, refPix));
}

__kernel void kernel_rtgmc_retouch_detail_boost(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict blur, const int blurPitch,
    const int width, const int height,
    const float detailGain
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int blurPix = read_pix_clamped((const __global uchar *)blur, ix, iy, blurPitch, width, height);
    const float value = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
    write_pix((__global uchar *)dst, ix, iy, dstPitch, rtgmc_retouch_round_clamp(value));
}

__kernel void kernel_rtgmc_retouch_detail_boost_fused(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height,
    const int smode,
    const int precise,
    const float detailGain
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int blurPix = (smode == 2)
        ? rtgmc_retouch_detail_ref_blur_value((const __global uchar *)src, ix, iy, srcPitch, width, height, precise)
        : rtgmc_retouch_removegrain12_value((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const float value = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
    write_pix((__global uchar *)dst, ix, iy, dstPitch, rtgmc_retouch_round_clamp(value));
}

// kernel_rtgmc_retouch_detail_boost_fused (smode 2) のタイル版。
// 元の実装は画素ごとに5行x3列を読み、縦3画素の値 (detail_ref) を3x3ぶん作り直していた。
// ここではwork-groupが出力タイル (64x16) を担当し、halo (上下左右1) を含むdetail_refを1回だけ求めてlocal memoryに置き、
// 3x3の二項平均をそこから作る。detail_refは端の処理も含めてrtgmc_retouch_detail_ref_valueと同じで、
// 内部の高速経路 (rtgmc_retouch_detail_ref_triad3) とも同じ値になるので、出力は一致する。
#define RTGMC_RETOUCH_TILE_W 64
#define RTGMC_RETOUCH_TILE_H 16
#define RTGMC_RETOUCH_TILE_LOCAL_Y 4
__attribute__((reqd_work_group_size(RTGMC_RETOUCH_TILE_W, RTGMC_RETOUCH_TILE_LOCAL_Y, 1)))
__kernel void kernel_rtgmc_retouch_detail_boost_ref_blur_tile(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height,
    const int precise,
    const float detailGain
) {
    __local int detailRef[RTGMC_RETOUCH_TILE_H + 2][RTGMC_RETOUCH_TILE_W + 2];
    const int lx = get_local_id(0);
    const int ly = get_local_id(1);
    const int x0 = get_group_id(0) * RTGMC_RETOUCH_TILE_W;
    const int y0 = get_group_id(1) * RTGMC_RETOUCH_TILE_H;
    const __global uchar *srcPtr = (const __global uchar *)src;
    // 内部タイルでは各lyが連続4行(端lyは5行)を縦3行のレジスタスライディングウィンドウで計算し、
    // 重複グローバル読出しと境界clampを排除しつつ、2段目で使うsrcPixもレジスタに保持する。
    const bool interior = (x0 >= 1) && (x0 + RTGMC_RETOUCH_TILE_W < width)
        && (y0 >= 2) && (y0 + RTGMC_RETOUCH_TILE_H + 1 < height);
    if (interior) {
        const int iyBegin = (ly == 0) ? 0 : (ly * 4 + 1);
        const int iyEnd = (ly == 3) ? (RTGMC_RETOUCH_TILE_H + 2) : (ly * 4 + 5);
        int srcSaved[4];
        const int x = x0 + lx;
        // メイン64列 (ix = lx+1, sx = x0 + lx = x) は 2段目用の srcSaved を同時保存する
        {
            const __global Type *colBase = (const __global Type *)(srcPtr + x * (int)sizeof(Type));
            const int pitchT = srcPitch / (int)sizeof(Type);
            int rPrev = (int)colBase[(y0 - 2 + iyBegin) * pitchT];
            int rCur  = (int)colBase[(y0 - 1 + iyBegin) * pitchT];
            for (int iy = iyBegin; iy < iyEnd; iy++) {
                const int rNext = (int)colBase[(y0 + iy) * pitchT];
                const int triadMedian = max(min(rPrev, rCur), min(max(rPrev, rCur), rNext));
                int dref = (rPrev + rCur + rNext - triadMedian + 1) >> 1;
                if (precise != 0) {
                    dref = rtgmc_retouch_precise_clamp_value(dref, rCur);
                }
                detailRef[iy][lx + 1] = dref;
                const int outRow = iy - 1 - ly * 4;
                if ((uint)outRow < 4u) {
                    srcSaved[outRow] = rCur;
                }
                rPrev = rCur;
                rCur = rNext;
            }
        }
        // 左右halo 2列 (lx==0 -> ix=0 (sx=x0-1), lx==1 -> ix=65 (sx=x0+64))
        if (lx < 2) {
            const int ix = (lx == 0) ? 0 : (RTGMC_RETOUCH_TILE_W + 1);
            const int sx = x0 - 1 + ix;
            const __global Type *colBase = (const __global Type *)(srcPtr + sx * (int)sizeof(Type));
            const int pitchT = srcPitch / (int)sizeof(Type);
            int rPrev = (int)colBase[(y0 - 2 + iyBegin) * pitchT];
            int rCur  = (int)colBase[(y0 - 1 + iyBegin) * pitchT];
            for (int iy = iyBegin; iy < iyEnd; iy++) {
                const int rNext = (int)colBase[(y0 + iy) * pitchT];
                const int triadMedian = max(min(rPrev, rCur), min(max(rPrev, rCur), rNext));
                int dref = (rPrev + rCur + rNext - triadMedian + 1) >> 1;
                if (precise != 0) {
                    dref = rtgmc_retouch_precise_clamp_value(dref, rCur);
                }
                detailRef[iy][ix] = dref;
                rPrev = rCur;
                rCur = rNext;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int outBase = ly * 4;
        // 縦方向に隣接する4行で水平[1,2,1]和をスライディング再利用し、SLM読出しを36回→18回へ半減する。
        int h0 = detailRef[outBase + 0][lx] + 2 * detailRef[outBase + 0][lx + 1] + detailRef[outBase + 0][lx + 2];
        int h1 = detailRef[outBase + 1][lx] + 2 * detailRef[outBase + 1][lx + 1] + detailRef[outBase + 1][lx + 2];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int iy = outBase + k;
            const int y = y0 + iy;
            const int h2 = detailRef[iy + 2][lx] + 2 * detailRef[iy + 2][lx + 1] + detailRef[iy + 2][lx + 2];
            const int srcPix = srcSaved[k];
            const int blurPix = (h0 + 2 * h1 + h2 + 8) >> 4;
            const float value = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
            write_pix((__global uchar *)dst, x, y, dstPitch, rtgmc_retouch_round_clamp(value));
            h0 = h1;
            h1 = h2;
        }
        return;
    }

    // detailRef[iy][ix] = detail_ref (x0-1+ix, y0-1+iy)。座標のclampは関数内で行う。
    for (int iy = ly; iy < RTGMC_RETOUCH_TILE_H + 2; iy += RTGMC_RETOUCH_TILE_LOCAL_Y) {
        for (int ix = lx; ix < RTGMC_RETOUCH_TILE_W + 2; ix += RTGMC_RETOUCH_TILE_W) {
            detailRef[iy][ix] = rtgmc_retouch_detail_ref_value(srcPtr, x0 - 1 + ix, y0 - 1 + iy, srcPitch, width, height, precise);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int x = x0 + lx;
    if (x >= width) {
        return;
    }
    for (int iy = ly; iy < RTGMC_RETOUCH_TILE_H; iy += RTGMC_RETOUCH_TILE_LOCAL_Y) {
        const int y = y0 + iy;
        if (y >= height) {
            break;
        }
        const int srcPix = read_pix_clamped(srcPtr, x, y, srcPitch, width, height);
        int blurPix;
        if (x <= 0 || y <= 0 || x >= width - 1 || y >= height - 1) {
            blurPix = detailRef[iy + 1][lx + 1];
        } else {
            const int sum =
                detailRef[iy][lx] + 2 * detailRef[iy][lx + 1] + detailRef[iy][lx + 2] +
                2 * detailRef[iy + 1][lx] + 4 * detailRef[iy + 1][lx + 1] + 2 * detailRef[iy + 1][lx + 2] +
                detailRef[iy + 2][lx] + 2 * detailRef[iy + 2][lx + 1] + detailRef[iy + 2][lx + 2];
            blurPix = (sum + 8) >> 4;
        }
        const float value = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
        write_pix((__global uchar *)dst, x, y, dstPitch, rtgmc_retouch_round_clamp(value));
    }
}

#if bit_depth <= 8
#define RTGMC_RETOUCH_TILE_U8X4_W 120
#define RTGMC_RETOUCH_TILE_U8X4_H 16
#define RTGMC_RETOUCH_TILE_U8X4_LOCAL_X 32
#define RTGMC_RETOUCH_TILE_U8X4_LOCAL_Y 4

static inline uchar4 rtgmc_retouch_detail_ref_u4(
    const uchar4 rPrev, const uchar4 rCur, const uchar4 rNext, const int precise
) {
    const ushort4 p = convert_ushort4(rPrev);
    const ushort4 c = convert_ushort4(rCur);
    const ushort4 n = convert_ushort4(rNext);
    const ushort4 med = max(min(p, c), min(max(p, c), n));
    uchar4 res = convert_uchar4((p + c + n - med + (ushort4)1) >> (ushort4)1);
    if (precise != 0) {
        const uchar4 orig = res;
        res = select(res, orig + (uchar4)1, convert_uchar4(orig < rCur));
        res = select(res, orig - (uchar4)1, convert_uchar4(orig > rCur));
    }
    return res;
}

static inline ushort4 rtgmc_retouch_h121_u4(const uint prevU, const uint curU, const uint nextU) {
    const uchar4 prev = as_uchar4(prevU);
    const uchar4 cur  = as_uchar4(curU);
    const uchar4 next = as_uchar4(nextU);
    const uchar4 pL = (uchar4)(prev.w, cur.x, cur.y, cur.z);
    const uchar4 pR = (uchar4)(cur.y, cur.z, cur.w, next.x);
    return convert_ushort4(pL) + (convert_ushort4(cur) << (ushort4)1) + convert_ushort4(pR);
}

// 8bit向け4画素並列 detail_boost_ref_blur_tile (出力120x16, work-group 32x4 = 128スレッド):
// 32レーン x 4画素 = 128画素 (左halo4B + 出力120B + 右halo4B) を1パスで4B整列uintロードし、
// 従来版の左右halo遊休パス (if (lx < 2) で62/64スレッドアイドル) と1バイト細粒度アクセスを解消する。
// SLMもuchar4パック uint[18][32] = 2,304B のみに圧縮しつつ、srcSavedをレジスタで直接2段目へ引き継ぐ。
__attribute__((reqd_work_group_size(RTGMC_RETOUCH_TILE_U8X4_LOCAL_X, RTGMC_RETOUCH_TILE_U8X4_LOCAL_Y, 1)))
__kernel void kernel_rtgmc_retouch_detail_boost_ref_blur_tile_u8x4(
    __global uchar *restrict dst, const int dstPitch,
    const __global uchar *restrict src, const int srcPitch,
    const int width, const int height,
    const int precise,
    const float detailGain
) {
    __local uint detailRef[RTGMC_RETOUCH_TILE_U8X4_H + 2][RTGMC_RETOUCH_TILE_U8X4_LOCAL_X];
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int x0 = (int)get_group_id(0) * RTGMC_RETOUCH_TILE_U8X4_W;
    const int y0 = (int)get_group_id(1) * RTGMC_RETOUCH_TILE_U8X4_H;

    const int interior = (x0 >= 4) && (x0 + RTGMC_RETOUCH_TILE_U8X4_W + 4 <= width)
        && (y0 >= 2) && (y0 + RTGMC_RETOUCH_TILE_U8X4_H + 1 < height)
        && (((srcPitch | dstPitch) & 3) == 0);

    if (interior) {
        const int iyBegin = (ly == 0) ? 0 : (ly * 4 + 1);
        const int iyEnd = (ly == 3) ? (RTGMC_RETOUCH_TILE_U8X4_H + 2) : (ly * 4 + 5);
        uchar4 srcSaved[4];
        const int wx = (x0 >> 2) - 1 + lx;
        const int srcPitch4 = srcPitch >> 2;
        const __global uint *colBase = (const __global uint *)src + wx;
        uchar4 rPrev = as_uchar4(colBase[(y0 - 2 + iyBegin) * srcPitch4]);
        uchar4 rCur  = as_uchar4(colBase[(y0 - 1 + iyBegin) * srcPitch4]);
        for (int iy = iyBegin; iy < iyEnd; iy++) {
            const uchar4 rNext = as_uchar4(colBase[(y0 + iy) * srcPitch4]);
            detailRef[iy][lx] = as_uint(rtgmc_retouch_detail_ref_u4(rPrev, rCur, rNext, precise));
            const int outRow = iy - 1 - ly * 4;
            if ((uint)outRow < 4u) {
                srcSaved[outRow] = rCur;
            }
            rPrev = rCur;
            rCur = rNext;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lx >= 1 && lx <= 30) {
            const int outBase = ly * 4;
            const int dstPitch4 = dstPitch >> 2;
            __global uint *dstCol = (__global uint *)dst + (x0 >> 2) + (lx - 1);
            ushort4 h0 = rtgmc_retouch_h121_u4(detailRef[outBase + 0][lx - 1], detailRef[outBase + 0][lx], detailRef[outBase + 0][lx + 1]);
            ushort4 h1 = rtgmc_retouch_h121_u4(detailRef[outBase + 1][lx - 1], detailRef[outBase + 1][lx], detailRef[outBase + 1][lx + 1]);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int iy = outBase + k;
                const ushort4 h2 = rtgmc_retouch_h121_u4(detailRef[iy + 2][lx - 1], detailRef[iy + 2][lx], detailRef[iy + 2][lx + 1]);
                const int4 blurPix = convert_int4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4);
                const int4 srcI = convert_int4(srcSaved[k]);
                const float4 val = convert_float4(srcI) + convert_float4(srcI - blurPix) * detailGain;
                const uchar4 outU = convert_uchar4(convert_int4(clamp(val, (float4)0.0f, (float4)255.0f) + (float4)0.5f));
                dstCol[(y0 + iy) * dstPitch4] = as_uint(outU);
                h0 = h1;
                h1 = h2;
            }
        }
        return;
    }

    // 端タイル用フォールバック
    const int xBase = x0 - 4 + lx * 4;
    for (int iy = ly; iy < RTGMC_RETOUCH_TILE_U8X4_H + 2; iy += RTGMC_RETOUCH_TILE_U8X4_LOCAL_Y) {
        const int sy = y0 - 1 + iy;
        const uchar4 dref = (uchar4)(
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 0, sy, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 1, sy, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 2, sy, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 3, sy, srcPitch, width, height, precise));
        detailRef[iy][lx] = as_uint(dref);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lx >= 1 && lx <= 30) {
        const int x = x0 + (lx - 1) * 4;
        if (x >= width) return;
        for (int iy = ly; iy < RTGMC_RETOUCH_TILE_U8X4_H; iy += RTGMC_RETOUCH_TILE_U8X4_LOCAL_Y) {
            const int y = y0 + iy;
            if (y >= height) break;
            const ushort4 h0 = rtgmc_retouch_h121_u4(detailRef[iy + 0][lx - 1], detailRef[iy + 0][lx], detailRef[iy + 0][lx + 1]);
            const ushort4 h1 = rtgmc_retouch_h121_u4(detailRef[iy + 1][lx - 1], detailRef[iy + 1][lx], detailRef[iy + 1][lx + 1]);
            const ushort4 h2 = rtgmc_retouch_h121_u4(detailRef[iy + 2][lx - 1], detailRef[iy + 2][lx], detailRef[iy + 2][lx + 1]);
            const uchar4 blurAll = convert_uchar4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4);
            const uchar4 centerRef = as_uchar4(detailRef[iy + 1][lx]);
            const uint blurPacked = as_uint(blurAll);
            const uint refPacked = as_uint(centerRef);
            for (int c = 0; c < 4 && x + c < width; c++) {
                const int px = x + c;
                const int srcPix = (int)src[y * srcPitch + px];
                const int blurPix = (int)((((px <= 0 || y <= 0 || px >= width - 1 || y >= height - 1) ? refPacked : blurPacked) >> (c * 8)) & 0xFFu);
                const float val = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
                dst[y * dstPitch + px] = (uchar)clamp((int)(clamp(val, 0.0f, 255.0f) + 0.5f), 0, 255);
            }
        }
    }
}

// 8bit色差U/V向け: detail_boost_ref_blur_tile_u8x4 + limit_temporal_u8x4 の4起動を1カーネルへ完全融合。
// 中間フレームの書出・読戻を全廃し、起動回数も4->1に削減する。
__attribute__((reqd_work_group_size(RTGMC_RETOUCH_TILE_U8X4_LOCAL_X, RTGMC_RETOUCH_TILE_U8X4_LOCAL_Y, 1)))
__kernel void kernel_rtgmc_retouch_detail_boost_limit_temporal_uv_u8x4(
    __global uchar *restrict dstU, const int dstPitchU,
    __global uchar *restrict dstV, const int dstPitchV,
    const __global uchar *restrict srcU, const int srcPitchU,
    const __global uchar *restrict srcV, const int srcPitchV,
    const __global uchar *restrict refU, const int refPitchU,
    const __global uchar *restrict refV, const int refPitchV,
    const __global uchar *restrict mbU, const int mbPitchU,
    const __global uchar *restrict mbV, const int mbPitchV,
    const __global uchar *restrict mfU, const int mfPitchU,
    const __global uchar *restrict mfV, const int mfPitchV,
    const int width, const int height,
    const int tilesY,
    const int precise,
    const float detailGain,
    const int sovs
) {
    __local uint detailRef[RTGMC_RETOUCH_TILE_U8X4_H + 2][RTGMC_RETOUCH_TILE_U8X4_LOCAL_X];
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int x0 = (int)get_group_id(0) * RTGMC_RETOUCH_TILE_U8X4_W;
    const int gyRaw = (int)get_group_id(1);
    const bool isV = (gyRaw >= tilesY);
    const int y0 = (isV ? (gyRaw - tilesY) : gyRaw) * RTGMC_RETOUCH_TILE_U8X4_H;

    __global uchar *dst = isV ? dstV : dstU;
    const int dstPitch = isV ? dstPitchV : dstPitchU;
    const __global uchar *src = isV ? srcV : srcU;
    const int srcPitch = isV ? srcPitchV : srcPitchU;
    const __global uchar *ref = isV ? refV : refU;
    const int refPitch = isV ? refPitchV : refPitchU;
    const __global uchar *mb = isV ? mbV : mbU;
    const int mbPitch = isV ? mbPitchV : mbPitchU;
    const __global uchar *mf = isV ? mfV : mfU;
    const int mfPitch = isV ? mfPitchV : mfPitchU;
    const bool sameRefOnly = (mb == ref) && (mf == ref);
    const uchar4 sovs4 = (uchar4)(uchar)sovs;

    const int interior = (x0 >= 4) && (x0 + RTGMC_RETOUCH_TILE_U8X4_W + 4 <= width)
        && (y0 >= 2) && (y0 + RTGMC_RETOUCH_TILE_U8X4_H + 1 < height)
        && (((srcPitch | dstPitch | refPitch | mbPitch | mfPitch) & 3) == 0);

    if (interior) {
        const int iyBegin = (ly == 0) ? 0 : (ly * 4 + 1);
        const int iyEnd = (ly == 3) ? (RTGMC_RETOUCH_TILE_U8X4_H + 2) : (ly * 4 + 5);
        // 動的添字によるprivateメモリスピルを避けるため4行分をスカラで保持する。
        uint srcS0 = 0u, srcS1 = 0u, srcS2 = 0u, srcS3 = 0u;
        const int wx = (x0 >> 2) - 1 + lx;
        const int srcPitch4 = srcPitch >> 2;
        const __global uint *colBase = (const __global uint *)src + wx;
        uchar4 rPrev = as_uchar4(colBase[(y0 - 2 + iyBegin) * srcPitch4]);
        uchar4 rCur  = as_uchar4(colBase[(y0 - 1 + iyBegin) * srcPitch4]);
        for (int iy = iyBegin; iy < iyEnd; iy++) {
            const uchar4 rNext = as_uchar4(colBase[(y0 + iy) * srcPitch4]);
            detailRef[iy][lx] = as_uint(rtgmc_retouch_detail_ref_u4(rPrev, rCur, rNext, precise));
            const int outRow = iy - 1 - ly * 4;
            if (outRow == 0) srcS0 = as_uint(rCur);
            else if (outRow == 1) srcS1 = as_uint(rCur);
            else if (outRow == 2) srcS2 = as_uint(rCur);
            else if (outRow == 3) srcS3 = as_uint(rCur);
            rPrev = rCur;
            rCur = rNext;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lx >= 1 && lx <= 30) {
            const int outBase = ly * 4;
            const int wxOut = (x0 >> 2) + (lx - 1);
            const int dstPitch4 = dstPitch >> 2;
            const int refPitch4 = refPitch >> 2;
            const int mbPitch4 = mbPitch >> 2;
            const int mfPitch4 = mfPitch >> 2;
            __global uint *dstCol = (__global uint *)dst + wxOut;
            const __global uint *refCol = (const __global uint *)ref + wxOut;
            const __global uint *mbCol = (const __global uint *)mb + wxOut;
            const __global uint *mfCol = (const __global uint *)mf + wxOut;
            ushort4 h0 = rtgmc_retouch_h121_u4(detailRef[outBase + 0][lx - 1], detailRef[outBase + 0][lx], detailRef[outBase + 0][lx + 1]);
            ushort4 h1 = rtgmc_retouch_h121_u4(detailRef[outBase + 1][lx - 1], detailRef[outBase + 1][lx], detailRef[outBase + 1][lx + 1]);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int iy = outBase + k;
                const int y = y0 + iy;
                const ushort4 h2 = rtgmc_retouch_h121_u4(detailRef[iy + 2][lx - 1], detailRef[iy + 2][lx], detailRef[iy + 2][lx + 1]);
                const int4 blurPix = convert_int4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4);
                const uint srcPacked = (k == 0) ? srcS0 : ((k == 1) ? srcS1 : ((k == 2) ? srcS2 : srcS3));
                const int4 srcI = convert_int4(as_uchar4(srcPacked));
                const float4 val = convert_float4(srcI) + convert_float4(srcI - blurPix) * detailGain;
                const uchar4 boosted = convert_uchar4(convert_int4(clamp(val, (float4)0.0f, (float4)255.0f) + (float4)0.5f));
                const uchar4 r = as_uchar4(refCol[y * refPitch4]);
                uchar4 mn = r, mx = r;
                if (!sameRefOnly) {
                    const uchar4 b = as_uchar4(mbCol[y * mbPitch4]);
                    const uchar4 f = as_uchar4(mfCol[y * mfPitch4]);
                    mn = min(r, min(b, f));
                    mx = max(r, max(b, f));
                }
                const uchar4 lo = sub_sat(mn, sovs4);
                const uchar4 hi = add_sat(mx, sovs4);
                dstCol[y * dstPitch4] = as_uint(clamp(boosted, lo, hi));
                h0 = h1;
                h1 = h2;
            }
        }
        return;
    }

    // 端タイル用フォールバック
    const int xBase = x0 - 4 + lx * 4;
    for (int iy = ly; iy < RTGMC_RETOUCH_TILE_U8X4_H + 2; iy += RTGMC_RETOUCH_TILE_U8X4_LOCAL_Y) {
        const int sy = y0 - 1 + iy;
        const uchar4 dref = (uchar4)(
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 0, sy, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 1, sy, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 2, sy, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 3, sy, srcPitch, width, height, precise));
        detailRef[iy][lx] = as_uint(dref);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lx >= 1 && lx <= 30) {
        const int x = x0 + (lx - 1) * 4;
        if (x >= width) return;
        for (int iy = ly; iy < RTGMC_RETOUCH_TILE_U8X4_H; iy += RTGMC_RETOUCH_TILE_U8X4_LOCAL_Y) {
            const int y = y0 + iy;
            if (y >= height) break;
            const ushort4 h0 = rtgmc_retouch_h121_u4(detailRef[iy + 0][lx - 1], detailRef[iy + 0][lx], detailRef[iy + 0][lx + 1]);
            const ushort4 h1 = rtgmc_retouch_h121_u4(detailRef[iy + 1][lx - 1], detailRef[iy + 1][lx], detailRef[iy + 1][lx + 1]);
            const ushort4 h2 = rtgmc_retouch_h121_u4(detailRef[iy + 2][lx - 1], detailRef[iy + 2][lx], detailRef[iy + 2][lx + 1]);
            const uchar4 blurAll = convert_uchar4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4);
            const uchar4 centerRef = as_uchar4(detailRef[iy + 1][lx]);
            const uint blurPacked = as_uint(blurAll);
            const uint refPacked = as_uint(centerRef);
            for (int c = 0; c < 4 && x + c < width; c++) {
                const int px = x + c;
                const int srcPix = (int)src[y * srcPitch + px];
                const int blurPix = (int)((((px <= 0 || y <= 0 || px >= width - 1 || y >= height - 1) ? refPacked : blurPacked) >> (c * 8)) & 0xFFu);
                const float val = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
                const int boosted = clamp((int)(clamp(val, 0.0f, 255.0f) + 0.5f), 0, 255);
                const int r = (int)ref[y * refPitch + px];
                const int b = sameRefOnly ? r : (int)mb[y * mbPitch + px];
                const int f = sameRefOnly ? r : (int)mf[y * mfPitch + px];
                const int lo = max(0, min(r, min(b, f)) - sovs);
                const int hi = min(255, max(r, max(b, f)) + sovs);
                dst[y * dstPitch + px] = (uchar)clamp(boosted, lo, hi);
            }
        }
    }
}

#if defined(RTGMC_RETOUCH_INTEL_SG16) && RTGMC_RETOUCH_INTEL_SG16
// 実行時ポインタ選択によるstateless(a64)化を防ぐため、U/V各プレーンを静的ポインタで直接アクセスするヘルパ。
static inline void rtgmc_retouch_detail_boost_limit_temporal_plane_u8x4_sg16(
    __global uchar *restrict dst, const int dstPitch,
    const __global uchar *restrict src, const int srcPitch,
    const __global uchar *restrict ref, const int refPitch,
    const __global uchar *restrict mb, const int mbPitch,
    const __global uchar *restrict mf, const int mfPitch,
    const int width, const int height,
    const int lx, const int x0, const int yBase,
    const int precise,
    const float detailGain,
    const int sovs
) {
    const bool sameRefOnly = (mb == ref) && (mf == ref);
    const uchar4 sovs4 = (uchar4)(uchar)sovs;

    const int interior = (x0 >= 4) && (x0 + 60 <= width)
        && (yBase >= 2) && (yBase + 5 < height)
        && (((srcPitch | dstPitch | refPitch | mbPitch | mfPitch) & 3) == 0);

    if (interior) {
        const int wx = (x0 >> 2) - 1 + lx;
        const int srcPitch4 = srcPitch >> 2;
        const __global uint *colBase = (const __global uint *)src + wx;
        const int dstPitch4 = dstPitch >> 2;
        const int refPitch4 = refPitch >> 2;
        const int mbPitch4 = mbPitch >> 2;
        const int mfPitch4 = mfPitch >> 2;
        __global uint *dstCol = (__global uint *)dst + wx;
        const __global uint *refCol = (const __global uint *)ref + wx;
        const __global uint *mbCol = (const __global uint *)mb + wx;
        const __global uint *mfCol = (const __global uint *)mf + wx;

        uchar4 rPrev = as_uchar4(colBase[(yBase - 2) * srcPitch4]);
        uchar4 rCur  = as_uchar4(colBase[(yBase - 1) * srcPitch4]);
        uchar4 rNext = as_uchar4(colBase[(yBase + 0) * srcPitch4]);
        uint d = as_uint(rtgmc_retouch_detail_ref_u4(rPrev, rCur, rNext, precise));
        ushort4 h0 = rtgmc_retouch_h121_u4(
            intel_sub_group_shuffle_up(d, d, 1u), d, intel_sub_group_shuffle_down(d, d, 1u));
        rPrev = rCur;
        rCur = rNext;

        rNext = as_uchar4(colBase[(yBase + 1) * srcPitch4]);
        d = as_uint(rtgmc_retouch_detail_ref_u4(rPrev, rCur, rNext, precise));
        ushort4 h1 = rtgmc_retouch_h121_u4(
            intel_sub_group_shuffle_up(d, d, 1u), d, intel_sub_group_shuffle_down(d, d, 1u));
        uchar4 srcCur = rCur;
        rPrev = rCur;
        rCur = rNext;

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int y = yBase + k;
            rNext = as_uchar4(colBase[(y + 2) * srcPitch4]);
            d = as_uint(rtgmc_retouch_detail_ref_u4(rPrev, rCur, rNext, precise));
            const ushort4 h2 = rtgmc_retouch_h121_u4(
                intel_sub_group_shuffle_up(d, d, 1u), d, intel_sub_group_shuffle_down(d, d, 1u));
            if (lx >= 1 && lx <= 14) {
                const int4 blurPix = convert_int4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4);
                const int4 srcI = convert_int4(srcCur);
                const float4 val = convert_float4(srcI) + convert_float4(srcI - blurPix) * detailGain;
                const uchar4 boosted = convert_uchar4(convert_int4(clamp(val, (float4)0.0f, (float4)255.0f) + (float4)0.5f));
                const uchar4 r = as_uchar4(refCol[y * refPitch4]);
                uchar4 mn = r, mx = r;
                if (!sameRefOnly) {
                    const uchar4 b = as_uchar4(mbCol[y * mbPitch4]);
                    const uchar4 f = as_uchar4(mfCol[y * mfPitch4]);
                    mn = min(r, min(b, f));
                    mx = max(r, max(b, f));
                }
                const uchar4 lo = sub_sat(mn, sovs4);
                const uchar4 hi = add_sat(mx, sovs4);
                dstCol[y * dstPitch4] = as_uint(clamp(boosted, lo, hi));
            }
            srcCur = rCur;
            rPrev = rCur;
            rCur = rNext;
            h0 = h1;
            h1 = h2;
        }
        return;
    }

    // 端タイル用フォールバック (SLM=0B・barrier=0回のまま全レーンでshuffleを安全に実行)
    const int xBase = x0 - 4 + lx * 4;
    uint dPrev;
    ushort4 h0, h1;
    {
        const int sy0 = yBase - 1;
        const uint d0 = as_uint((uchar4)(
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 0, sy0, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 1, sy0, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 2, sy0, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 3, sy0, srcPitch, width, height, precise)));
        h0 = rtgmc_retouch_h121_u4(
            intel_sub_group_shuffle_up(d0, d0, 1u), d0, intel_sub_group_shuffle_down(d0, d0, 1u));
        const int sy1 = yBase;
        const uint d1 = as_uint((uchar4)(
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 0, sy1, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 1, sy1, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 2, sy1, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 3, sy1, srcPitch, width, height, precise)));
        h1 = rtgmc_retouch_h121_u4(
            intel_sub_group_shuffle_up(d1, d1, 1u), d1, intel_sub_group_shuffle_down(d1, d1, 1u));
        dPrev = d1;
    }
    RTGMC_NO_UNROLL
    for (int k = 0; k < 4; k++) {
        const int y = yBase + k;
        const int sy2 = y + 1;
        const uint d2 = as_uint((uchar4)(
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 0, sy2, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 1, sy2, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 2, sy2, srcPitch, width, height, precise),
            (uchar)rtgmc_retouch_detail_ref_value(src, xBase + 3, sy2, srcPitch, width, height, precise)));
        const ushort4 h2 = rtgmc_retouch_h121_u4(
            intel_sub_group_shuffle_up(d2, d2, 1u), d2, intel_sub_group_shuffle_down(d2, d2, 1u));
        if (lx >= 1 && lx <= 14 && y < height) {
            const int x = xBase;
            if (x < width) {
                const uint blurPacked = as_uint(convert_uchar4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4));
                const uint refPacked = dPrev;
                RTGMC_NO_UNROLL
                for (int c = 0; c < 4 && x + c < width; c++) {
                    const int px = x + c;
                    const int srcPix = (int)src[y * srcPitch + px];
                    const int blurPix = (int)((((px <= 0 || y <= 0 || px >= width - 1 || y >= height - 1) ? refPacked : blurPacked) >> (c * 8)) & 0xFFu);
                    const float val = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
                    const int boosted = clamp((int)(clamp(val, 0.0f, 255.0f) + 0.5f), 0, 255);
                    const int r = (int)ref[y * refPitch + px];
                    const int b = sameRefOnly ? r : (int)mb[y * mbPitch + px];
                    const int f = sameRefOnly ? r : (int)mf[y * mfPitch + px];
                    const int lo = max(0, min(r, min(b, f)) - sovs);
                    const int hi = min(255, max(r, max(b, f)) + sovs);
                    dst[y * dstPitch + px] = (uchar)clamp(boosted, lo, hi);
                }
            }
        }
        dPrev = d2;
        h0 = h1;
        h1 = h2;
    }
}

// Intel SIMD16向け: SLM=0B・barrier=0回でUV 56x32タイルを完全レジスタパイプライン処理する。
// 縦方向はrPrev/rCur/rNextのスライディング、横方向はintel_sub_group_shuffle_up/downでh121を即時計算する。
__attribute__((reqd_work_group_size(16, 8, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void kernel_rtgmc_retouch_detail_boost_limit_temporal_uv_u8x4_sg16(
    __global uchar *restrict dstU, const int dstPitchU,
    __global uchar *restrict dstV, const int dstPitchV,
    const __global uchar *restrict srcU, const int srcPitchU,
    const __global uchar *restrict srcV, const int srcPitchV,
    const __global uchar *restrict refU, const int refPitchU,
    const __global uchar *restrict refV, const int refPitchV,
    const __global uchar *restrict mbU, const int mbPitchU,
    const __global uchar *restrict mbV, const int mbPitchV,
    const __global uchar *restrict mfU, const int mfPitchU,
    const __global uchar *restrict mfV, const int mfPitchV,
    const int width, const int height,
    const int tilesY,
    const int precise,
    const float detailGain,
    const int sovs
) {
    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int x0 = (int)get_group_id(0) * 56;
    const int gyRaw = (int)get_group_id(1);
    const bool isV = (gyRaw >= tilesY);
    const int y0 = (isV ? (gyRaw - tilesY) : gyRaw) * 32;
    const int yBase = y0 + ly * 4;

    if (!isV) {
        rtgmc_retouch_detail_boost_limit_temporal_plane_u8x4_sg16(
            dstU, dstPitchU, srcU, srcPitchU, refU, refPitchU, mbU, mbPitchU, mfU, mfPitchU,
            width, height, lx, x0, yBase, precise, detailGain, sovs);
    } else {
        rtgmc_retouch_detail_boost_limit_temporal_plane_u8x4_sg16(
            dstV, dstPitchV, srcV, srcPitchV, refV, refPitchV, mbV, mbPitchV, mfV, mfPitchV,
            width, height, lx, x0, yBase, precise, detailGain, sovs);
    }
}
#endif
#endif

__kernel void kernel_rtgmc_retouch_detail_boost_edge_narrow_fused(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height,
    const int smode,
    const int precise,
    const float detailGain,
    const float edgeNarrowingGain
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int blurPix = (smode == 2)
        ? rtgmc_retouch_detail_ref_blur_value((const __global uchar *)src, ix, iy, srcPitch, width, height, precise)
        : rtgmc_retouch_removegrain12_value((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const float boosted = (float)srcPix + (float)(srcPix - blurPix) * detailGain;
    const int boostedPix = rtgmc_retouch_round_clamp(boosted);
    const int centerDiff = rtgmc_retouch_horizontal_balance_delta_value((const __global uchar *)src, ix, iy, srcPitch, width, height, edgeNarrowingGain);
    const int smoothDiff = rtgmc_retouch_area_balance_delta_value((const __global uchar *)src, ix, iy, srcPitch, width, height, edgeNarrowingGain);
    const int correction = rtgmc_retouch_stronger_non_neutral(smoothDiff, centerDiff);
    write_pix((__global uchar *)dst, ix, iy, dstPitch, rtgmc_retouch_add_diff_value(boostedPix, correction));
}

__kernel void kernel_rtgmc_retouch_edge_narrow_delta(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height,
    const float edgeNarrowingGain
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        rtgmc_retouch_vertical_balance_delta_value((const __global uchar *)src, ix, iy, srcPitch, width, height, edgeNarrowingGain));
}

__kernel void kernel_rtgmc_retouch_blur_h(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        rtgmc_retouch_blur10h_value((const __global uchar *)src, ix, iy, srcPitch, width, height));
}

__kernel void kernel_rtgmc_retouch_edge_narrow_guard_delta(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int rgPix = rtgmc_retouch_removegrain_smooth_value((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int value = rtgmc_retouch_stronger_non_neutral(rgPix, srcPix);
    write_pix((__global uchar *)dst, ix, iy, dstPitch, value);
}

__kernel void kernel_rtgmc_retouch_edge_narrow_guard_delta11(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int rgPix = rtgmc_retouch_removegrain_smooth_value((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int value = rtgmc_retouch_stronger_non_neutral(rgPix, srcPix);
    write_pix((__global uchar *)dst, ix, iy, dstPitch, value);
}

__kernel void kernel_rtgmc_retouch_adddiff(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict diff, const int diffPitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int diffPix = read_pix_clamped((const __global uchar *)diff, ix, iy, diffPitch, width, height);
    write_pix((__global uchar *)dst, ix, iy, dstPitch, rtgmc_retouch_add_diff_value(srcPix, diffPix));
}

__kernel void kernel_rtgmc_retouch_edge_narrow_fused(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict base, const int basePitch,
    const int width, const int height,
    const float edgeNarrowingGain
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int centerDiff = rtgmc_retouch_horizontal_balance_delta_value((const __global uchar *)base, ix, iy, basePitch, width, height, edgeNarrowingGain);
    const int smoothDiff = rtgmc_retouch_area_balance_delta_value((const __global uchar *)base, ix, iy, basePitch, width, height, edgeNarrowingGain);
    const int correction = rtgmc_retouch_stronger_non_neutral(smoothDiff, centerDiff);
    write_pix((__global uchar *)dst, ix, iy, dstPitch, rtgmc_retouch_add_diff_value(srcPix, correction));
}

__kernel void kernel_rtgmc_retouch_make_delta(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict base, const int basePitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    const int srcPix = read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int basePix = read_pix_clamped((const __global uchar *)base, ix, iy, basePitch, width, height);
    write_pix((__global uchar *)dst, ix, iy, dstPitch, rtgmc_retouch_make_diff_value(srcPix, basePix));
}

__kernel void kernel_rtgmc_retouch_smooth_delta_fused(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict base, const int basePitch,
    const int width, const int height
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;
    write_pix((__global uchar *)dst, ix, iy, dstPitch,
        rtgmc_retouch_removegrain12_diff_value((const __global uchar *)src, srcPitch,
            (const __global uchar *)base, basePitch, ix, iy, width, height));
}

#if bit_depth <= 8
// 8bit時間方向リミット専用の4画素一括処理カーネル (出力はkernel_rtgmc_retouch_limitと完全一致)。
__kernel void kernel_rtgmc_retouch_limit_temporal_u8x4(
    __global uchar *restrict dst, const int dstPitch,
    const __global uchar *restrict src, const int srcPitch,
    const __global uchar *restrict ref, const int refPitch,
    const __global uchar *restrict motionBack, const int motionBackPitch,
    const __global uchar *restrict motionForw, const int motionForwPitch,
    const int width, const int height,
    const int sovs
) {
    const int ix = (int)get_global_id(0) * 4;
    const int iy = (int)get_global_id(1);
    if (ix >= width || iy >= height) return;
    if (ix + 3 < width) {
        const int4 s = convert_int4(as_uchar4(*(const __global uint *)(src + iy * srcPitch + ix)));
        const int4 r = convert_int4(as_uchar4(*(const __global uint *)(ref + iy * refPitch + ix)));
        const int4 mb = convert_int4(as_uchar4(*(const __global uint *)(motionBack + iy * motionBackPitch + ix)));
        const int4 mf = convert_int4(as_uchar4(*(const __global uint *)(motionForw + iy * motionForwPitch + ix)));
        const int4 lo = max((int4)0, min(r, min(mb, mf)) - (int4)sovs);
        const int4 hi = min((int4)255, max(r, max(mb, mf)) + (int4)sovs);
        *((__global uint *)(dst + iy * dstPitch + ix)) = as_uint(convert_uchar4(clamp(s, lo, hi)));
    } else {
        for (int px = 0; px < 4 && ix + px < width; px++) {
            const int x = ix + px;
            const int s = (int)src[iy * srcPitch + x];
            const int r = (int)ref[iy * refPitch + x];
            const int mb = (int)motionBack[iy * motionBackPitch + x];
            const int mf = (int)motionForw[iy * motionForwPitch + x];
            const int lo = max(0, min(r, min(mb, mf)) - sovs);
            const int hi = min(255, max(r, max(mb, mf)) + sovs);
            dst[iy * dstPitch + x] = (uchar)clamp(s, lo, hi);
        }
    }
}
#endif

__kernel void kernel_rtgmc_retouch_limit(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict base, const int basePitch,
    const __global Type *restrict ref, const int refPitch,
    const __global Type *restrict motionBack, const int motionBackPitch,
    const __global Type *restrict motionForw, const int motionForwPitch,
    const int width, const int height,
    const int slmode,
    const int slrad,
    const int sovs,
    const float limit_strength,
    const int use_temporal_limit
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
    if (ix >= width || iy >= height) return;

    float value = (float)read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    if ((slmode == 2 || slmode == 4) && use_temporal_limit != 0) {
        value = (float)rtgmc_retouch_temporal_detail_guard_value(
            rtgmc_retouch_round_clamp(value),
            (const __global uchar *)ref,
            (const __global uchar *)motionBack,
            (const __global uchar *)motionForw,
            ix, iy,
            refPitch, motionBackPitch, motionForwPitch,
            width, height,
            sovs);
    } else if (slmode == 1 || slmode == 2 || slmode == 4 || limit_strength > 0.0f) {
        const int radius = clamp(slrad, 1, 3);
        const float localMin = (float)max(0, rtgmc_retouch_spatial_min((const __global uchar *)base, ix, iy, basePitch, width, height, radius) - sovs);
        const float localMax = (float)min(max_val, rtgmc_retouch_spatial_max((const __global uchar *)base, ix, iy, basePitch, width, height, radius) + sovs);
        const float limited = clamp(value, localMin, localMax);
        const float strength = (slmode == 1 || slmode == 2) ? 1.0f : clamp(limit_strength, 0.0f, 1.0f);
        value = value + (limited - value) * strength;
    }
    write_pix((__global uchar *)dst, ix, iy, dstPitch, rtgmc_retouch_round_clamp(value));
}

// 動き補償パラメータのビルド時特殊化。ホストが実際の値を -D で与えると定数として畳み込まれ、
// 1画素あたり十数回あった実行時整数除算 (x / step, value / scale 等) が消える (Arc A310で約-34%)。
// 未定義なら従来どおりカーネル引数を使う。計算式は同一なので結果は変わらない。
#ifndef RTGMC_COMP_BLOCK_SIZE
#define RTGMC_COMP_BLOCK_SIZE compBlockSize
#endif
#ifndef RTGMC_COMP_OVERLAP
#define RTGMC_COMP_OVERLAP compOverlap
#endif
#ifndef RTGMC_COMP_STEP
#define RTGMC_COMP_STEP compStep
#endif
#ifndef RTGMC_COMP_PLANE_SCALE_X
#define RTGMC_COMP_PLANE_SCALE_X compPlaneScaleX
#endif
#ifndef RTGMC_COMP_PLANE_SCALE_Y
#define RTGMC_COMP_PLANE_SCALE_Y compPlaneScaleY
#endif
#ifndef RTGMC_COMP_REFS
#define RTGMC_COMP_REFS compRefs
#endif
#ifndef RTGMC_COMP_PEL
#define RTGMC_COMP_PEL compPel
#endif

#if defined(RTGMC_COMP_STEP) && (RTGMC_COMP_STEP == 16) && defined(RTGMC_COMP_PLANE_SCALE_X) && (RTGMC_COMP_PLANE_SCALE_X == 1) && defined(RTGMC_COMP_PLANE_SCALE_Y) && (RTGMC_COMP_PLANE_SCALE_Y == 1)
static inline int rtgmc_degrain_sample_ref_pel1(
    const __global uchar *refPtr,
    const int pitch,
    const int width,
    const int height,
    const int x,
    const int y,
    const int dx,
    const int dy) {
    const int sx = x + dx;
    const int sy = y + dy;
    if ((uint)sx < (uint)width && (uint)sy < (uint)height) {
        return rtgmc_degrain_pixel_load_unchecked(refPtr, pitch, sx, sy);
    }
    return rtgmc_degrain_pixel_load_mirror(refPtr, pitch, width, height, sx, sy);
}
#endif
#if bit_depth <= 8 && defined(RTGMC_COMP_STEP) && (RTGMC_COMP_STEP == 16) && defined(RTGMC_COMP_OVERLAP) && (RTGMC_COMP_OVERLAP == 16) \
    && defined(RTGMC_COMP_BLOCK_SIZE) && (RTGMC_COMP_BLOCK_SIZE == 32) \
    && defined(RTGMC_COMP_PLANE_SCALE_X) && (RTGMC_COMP_PLANE_SCALE_X == 1) \
    && defined(RTGMC_COMP_PLANE_SCALE_Y) && (RTGMC_COMP_PLANE_SCALE_Y == 1) \
    && defined(RTGMC_COMP_PEL) && (RTGMC_COMP_PEL <= 1)
static inline int4 rtgmc_degrain_sample_ref4_pel1(
    const __global uchar *refPtr,
    const int pitch,
    const int width,
    const int height,
    const int x,
    const int y,
    const int dx,
    const int dy) {
    const int sx = x + dx;
    const int sy = rtgmc_degrain_mirror_coord(y + dy, height);
    const __global uchar *row = refPtr + sy * pitch;
    if (sx >= 0 && sx <= width - 4) {
        return convert_int4(vload4(0, row + sx));
    }
    return (int4)(
        (int)row[rtgmc_degrain_mirror_coord(sx + 0, width)],
        (int)row[rtgmc_degrain_mirror_coord(sx + 1, width)],
        (int)row[rtgmc_degrain_mirror_coord(sx + 2, width)],
        (int)row[rtgmc_degrain_mirror_coord(sx + 3, width)]);
}

// 8bit / pel<=1 / step==16 / overlap==16 / blockSize==32 / scale==1 向け分離4画素高速版:
// 巨大な pel=2/4 Wiener フォールバックを別カーネル化して命令数を約1/10へ削減しつつ、
// local=(4,16) で16x16重複タイルを横4画素一括ロード/ストアで処理する (出力完全一致)。
__attribute__((reqd_work_group_size(4, 16, 1)))
__kernel void kernel_rtgmc_retouch_limit_inline_comp_u8x4(
    __global uchar *restrict dst, const int dstPitch,
    const __global uchar *restrict src, const int srcPitch,
    const __global uchar *restrict ref, const int refPitch,
    const __global uchar *compCur,
    const int compCurPitch,
    const __global uchar *compRefBack,
    const __global uchar *compRefForw,
    const int compRefDirBack,
    const int compRefDirForw,
    const __global rtgmc_degrain_mv_t *compMv,
    const __global rtgmc_degrain_sad_t *compSad,
    const int compBlocksX,
    const int compBlocksY,
    const int compCoveredWidth,
    const int compCoveredHeight,
    const uint compThsad,
    const uint compDisableMask,
    const __global float *compWindowRamp,
    const int compWidth,
    const int compHeight,
    const int width, const int height,
    const int sovs
) {
    __local int blkValid[2][4];
    __local int blkDx[2][4];
    __local int blkDy[2][4];
    __local float rampX[16];
    __local float rampY[16];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int lid = ly * 4 + lx;
    const int gx = (int)get_group_id(0);
    const int gy = (int)get_group_id(1);
    const int ix = gx * 16 + lx * 4;
    const int iy = gy * 16 + ly;

    const int fastUniform = (gx < compBlocksX) && (gy < compBlocksY)
        && ((gx * 16 + 16) <= min(min(width, compWidth), compCoveredWidth))
        && ((gy * 16 + 16) <= min(min(height, compHeight), compCoveredHeight));
    if (fastUniform) {
        const int usePrevX = (gx > 0);
        const int usePrevY = (gy > 0);
        const int blockCountX = usePrevX ? 2 : 1;
        const int blockCountY = usePrevY ? 2 : 1;
        const int primaryBlock = gy * compBlocksX + gx;

        if (lid < 8) {
            const int d = lid >> 2;
            const int k = lid & 3;
            const int bx = k & 1;
            const int by = k >> 1;
            int valid = 0, dx = 0, dy = 0;
            if (bx < blockCountX && by < blockCountY) {
                const int refDirRaw = (d == 0) ? compRefDirBack : compRefDirForw;
                if (!rtgmc_degrain_ref_direction_disabled(compDisableMask, refDirRaw)) {
                    const int clampedDir = clamp(refDirRaw, 0, RTGMC_COMP_REFS - 1);
                    const int blk = primaryBlock - by * compBlocksX - bx;
                    const int idx = blk * RTGMC_COMP_REFS + clampedDir;
                    const rtgmc_degrain_mv_t motion = compMv[idx];
                    if ((int)motion.refdir == clampedDir && compSad[idx].sad < compThsad) {
                        valid = 1;
                        dx = (int)motion.dx;
                        dy = (int)motion.dy;
                    }
                }
            }
            blkValid[d][k] = valid;
            blkDx[d][k] = dx;
            blkDy[d][k] = dy;
        }
        if (lid < 16) {
            rampX[lid] = compWindowRamp[lid];
            rampY[lid] = compWindowRamp[16 + lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int vB0 = blkValid[0][0], dxB0 = blkDx[0][0], dyB0 = blkDy[0][0];
        int sameBack = 1;
        if (usePrevX && (blkValid[0][1] != vB0 || blkDx[0][1] != dxB0 || blkDy[0][1] != dyB0)) sameBack = 0;
        if (usePrevY && (blkValid[0][2] != vB0 || blkDx[0][2] != dxB0 || blkDy[0][2] != dyB0)) sameBack = 0;
        if (usePrevX && usePrevY && (blkValid[0][3] != vB0 || blkDx[0][3] != dxB0 || blkDy[0][3] != dyB0)) sameBack = 0;

        const int vF0 = blkValid[1][0], dxF0 = blkDx[1][0], dyF0 = blkDy[1][0];
        int sameForw = 1;
        if (usePrevX && (blkValid[1][1] != vF0 || blkDx[1][1] != dxF0 || blkDy[1][1] != dyF0)) sameForw = 0;
        if (usePrevY && (blkValid[1][2] != vF0 || blkDx[1][2] != dxF0 || blkDy[1][2] != dyF0)) sameForw = 0;
        if (usePrevX && usePrevY && (blkValid[1][3] != vF0 || blkDx[1][3] != dxF0 || blkDy[1][3] != dyF0)) sameForw = 0;

        const int needFallback = (!sameBack || !vB0) || (!sameForw || !vF0);
        const int4 fallback = needFallback
            ? convert_int4(as_uchar4(*(const __global uint *)(compCur + iy * compCurPitch + ix)))
            : (int4)0;

        int4 motionBackPix;
        int4 motionForwPix;
        if (sameBack && sameForw) {
            motionBackPix = vB0
                ? rtgmc_degrain_sample_ref4_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, dxB0, dyB0)
                : fallback;
            motionForwPix = vF0
                ? rtgmc_degrain_sample_ref4_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, dxF0, dyF0)
                : fallback;
        } else {
            const float4 wxPrev = usePrevX
                ? (float4)(rampX[lx * 4 + 0], rampX[lx * 4 + 1], rampX[lx * 4 + 2], rampX[lx * 4 + 3])
                : (float4)0.0f;
            const float4 wx0 = (float4)1.0f - wxPrev;
            const float wyPrev = usePrevY ? rampY[ly] : 0.0f;
            const float wy[2] = { 1.0f - wyPrev, wyPrev };

            if (sameBack) {
                motionBackPix = vB0
                    ? rtgmc_degrain_sample_ref4_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, dxB0, dyB0)
                    : fallback;
            } else {
                float4 sumB = (float4)0.0f, wsumB = (float4)0.0f;
                RTGMC_NO_UNROLL
                for (int by = 0; by < blockCountY; by++) {
                    for (int bx = 0; bx < blockCountX; bx++) {
                        const int k = by * 2 + bx;
                        const int4 s = blkValid[0][k]
                            ? rtgmc_degrain_sample_ref4_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, blkDx[0][k], blkDy[0][k])
                            : fallback;
                        const float4 w = ((bx == 0) ? wx0 : wxPrev) * wy[by];
                        const int4 wPos = isgreater(w, (float4)0.0f);
                        sumB = select(sumB, fma(convert_float4(s), w, sumB), wPos);
                        wsumB = select(wsumB, wsumB + w, wPos);
                    }
                }
                motionBackPix = select(fallback, convert_int4_rte(sumB / wsumB), isgreater(wsumB, (float4)0.0f));
            }

            if (sameForw) {
                motionForwPix = vF0
                    ? rtgmc_degrain_sample_ref4_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, dxF0, dyF0)
                    : fallback;
            } else {
                float4 sumF = (float4)0.0f, wsumF = (float4)0.0f;
                RTGMC_NO_UNROLL
                for (int by = 0; by < blockCountY; by++) {
                    for (int bx = 0; bx < blockCountX; bx++) {
                        const int k = by * 2 + bx;
                        const int4 s = blkValid[1][k]
                            ? rtgmc_degrain_sample_ref4_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, blkDx[1][k], blkDy[1][k])
                            : fallback;
                        const float4 w = ((bx == 0) ? wx0 : wxPrev) * wy[by];
                        const int4 wPos = isgreater(w, (float4)0.0f);
                        sumF = select(sumF, fma(convert_float4(s), w, sumF), wPos);
                        wsumF = select(wsumF, wsumF + w, wPos);
                    }
                }
                motionForwPix = select(fallback, convert_int4_rte(sumF / wsumF), isgreater(wsumF, (float4)0.0f));
            }
        }

        const int4 srcPix = convert_int4(as_uchar4(*(const __global uint *)(src + iy * srcPitch + ix)));
        const int4 refPix = convert_int4(as_uchar4(*(const __global uint *)(ref + iy * refPitch + ix)));
        const int4 lower = max((int4)0, min(refPix, min(motionBackPix, motionForwPix)) - (int4)sovs);
        const int4 upper = min((int4)255, max(refPix, max(motionBackPix, motionForwPix)) + (int4)sovs);
        *((__global uint *)(dst + iy * dstPitch + ix)) = as_uint(convert_uchar4(clamp(srcPix, lower, upper)));
        return;
    }

    if (iy >= height) return;
    // コールドな端タイル用フォールバックの展開を抑止し、カーネル命令数を削減する。
    RTGMC_NO_UNROLL
    for (int px = 0; px < 4; px++) {
        const int x = ix + px;
        if (x >= width) break;
        const int srcPix = (int)src[iy * srcPitch + x];
        const int refPix = (int)ref[iy * refPitch + x];
        const int fallback = (int)compCur[clamp(iy, 0, compHeight - 1) * compCurPitch + clamp(x, 0, compWidth - 1)];
        int motionBackPix = fallback;
        int motionForwPix = fallback;
        if (x < compCoveredWidth && iy < compCoveredHeight) {
            const int primaryBlockX = min(x >> 4, compBlocksX - 1);
            const int primaryBlockY = min(iy >> 4, compBlocksY - 1);
            const int primaryLocalX = x - (primaryBlockX << 4);
            const int primaryLocalY = iy - (primaryBlockY << 4);
            const int primaryBlock = primaryBlockY * compBlocksX + primaryBlockX;
            const int usePrevX = (primaryBlockX > 0 && primaryLocalX < 16);
            const int usePrevY = (primaryBlockY > 0 && primaryLocalY < 16);
            const float wxPrev = usePrevX ? compWindowRamp[primaryLocalX] : 0.0f;
            const float wyPrev = usePrevY ? compWindowRamp[16 + primaryLocalY] : 0.0f;
            const float wxArr[2] = { 1.0f - wxPrev, wxPrev };
            const float wyArr[2] = { 1.0f - wyPrev, wyPrev };
            const int bCntX = usePrevX ? 2 : 1;
            const int bCntY = usePrevY ? 2 : 1;
            const int backDisabled = rtgmc_degrain_ref_direction_disabled(compDisableMask, compRefDirBack);
            const int forwDisabled = rtgmc_degrain_ref_direction_disabled(compDisableMask, compRefDirForw);
            const int clampedBack = clamp(compRefDirBack, 0, RTGMC_COMP_REFS - 1);
            const int clampedForw = clamp(compRefDirForw, 0, RTGMC_COMP_REFS - 1);
            float sumB = 0.0f, wsumB = 0.0f, sumF = 0.0f, wsumF = 0.0f;
            for (int by = 0; by < bCntY; by++) {
                const int localY = primaryLocalY + by * 16;
                const int blockY = primaryBlockY - by;
                const int blockRow = primaryBlock - by * compBlocksX;
                for (int bx = 0; bx < bCntX; bx++) {
                    const int localX = primaryLocalX + bx * 16;
                    const int blockX = primaryBlockX - bx;
                    if (localX < 0 || localX >= 32 || localY < 0 || localY >= 32
                        || blockX < 0 || blockX >= compBlocksX || blockY < 0 || blockY >= compBlocksY) {
                        continue;
                    }
                    const int blk = blockRow - bx;
                    const float w = wxArr[bx] * wyArr[by];
                    int sB = fallback;
                    if (!backDisabled) {
                        const int idx = blk * RTGMC_COMP_REFS + clampedBack;
                        const rtgmc_degrain_mv_t m = compMv[idx];
                        if ((int)m.refdir == clampedBack && compSad[idx].sad < compThsad) {
                            sB = rtgmc_degrain_sample_ref_pel1(compRefBack, compCurPitch, compWidth, compHeight, x, iy, (int)m.dx, (int)m.dy);
                        }
                    }
                    int sF = fallback;
                    if (!forwDisabled) {
                        const int idx = blk * RTGMC_COMP_REFS + clampedForw;
                        const rtgmc_degrain_mv_t m = compMv[idx];
                        if ((int)m.refdir == clampedForw && compSad[idx].sad < compThsad) {
                            sF = rtgmc_degrain_sample_ref_pel1(compRefForw, compCurPitch, compWidth, compHeight, x, iy, (int)m.dx, (int)m.dy);
                        }
                    }
                    rtgmc_degrain_accumulate_weighted_sample_fp32(&sumB, &wsumB, sB, w);
                    rtgmc_degrain_accumulate_weighted_sample_fp32(&sumF, &wsumF, sF, w);
                }
            }
            motionBackPix = rtgmc_degrain_finalize_weighted_sample_fp32(sumB, wsumB, fallback);
            motionForwPix = rtgmc_degrain_finalize_weighted_sample_fp32(sumF, wsumF, fallback);
        }
        const int lower = max(0, min(refPix, min(motionBackPix, motionForwPix)) - sovs);
        const int upper = min(255, max(refPix, max(motionBackPix, motionForwPix)) + sovs);
        dst[iy * dstPitch + x] = (uchar)clamp(srcPix, lower, upper);
    }
}

// 8bit Yプレーン向け: detail_boost_ref_blur_tile_u8x4 + limit_inline_comp_u8x4 の完全融合カーネル。
// local=(4,16) で縦4つの16x16 MVブロック (= 16x64 出力タイル) を1回で処理する:
// 1) 1サブグループ(16スレッド) = 1 MVブロックに一致させ、sameBack/sameForw分岐を完全一様化
// 2) 各スレッドが縦4行をスライディング処理し、detailRef計算のソース読込とh121演算を半減
// 3) detailRef[66][6] (1,584B) + 縦5x横2の共有MVブロック (240B) + ramp (128B) = 1,952B SLMを単一barrierで共有
__attribute__((reqd_work_group_size(4, 16, 1)))
#if defined(RTGMC_RETOUCH_REQD_SG16) && RTGMC_RETOUCH_REQD_SG16
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void kernel_rtgmc_retouch_detail_boost_limit_inline_comp_u8x4(
    __global uchar *restrict dst, const int dstPitch,
    const __global uchar *restrict src, const int srcPitch,
    const __global uchar *restrict ref, const int refPitch,
    const __global uchar *compCur,
    const int compCurPitch,
    const __global uchar *compRefBack,
    const __global uchar *compRefForw,
    const int compRefDirBack,
    const int compRefDirForw,
    const __global rtgmc_degrain_mv_t *compMv,
    const __global rtgmc_degrain_sad_t *compSad,
    const int compBlocksX,
    const int compBlocksY,
    const int compCoveredWidth,
    const int compCoveredHeight,
    const uint compThsad,
    const uint compDisableMask,
    const __global float *compWindowRamp,
    const int compWidth,
    const int compHeight,
    const int width, const int height,
    const int precise,
    const float detailGain,
    const int sovs
) {
    __local uint detailRef[66][6];
    __local int blkValid[2][5][2];
    __local int blkDx[2][5][2];
    __local int blkDy[2][5][2];
    __local float rampX[16];
    __local float rampY[16];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int lid = ly * 4 + lx;
    const int gx = (int)get_group_id(0);
    const int gyGroup = (int)get_group_id(1);
    const int x0 = gx * 16;
    const int y0 = gyGroup * 64;
    const int ix = x0 + lx * 4;
    const int iyOutBase = ly * 4;

    // 1) detailRef[66][6] を縦スライディングで生成 (srcはL1キャッシュに残るためレジスタ温存優先で再保存しない)
    const int interiorBoost = (x0 >= 4) && (x0 + 20 <= width)
        && (y0 >= 2) && (y0 + 65 < height)
        && ((srcPitch & 3) == 0);
    if (interiorBoost) {
        const int iyBegin = (ly == 0) ? 0 : (ly * 4 + 1);
        const int iyEnd = (ly == 15) ? 66 : (ly * 4 + 5);
        const int srcPitch4 = srcPitch >> 2;
        {
            const __global uint *colBase = (const __global uint *)src + (x0 >> 2) + lx;
            uchar4 rPrev = as_uchar4(colBase[(y0 - 2 + iyBegin) * srcPitch4]);
            uchar4 rCur  = as_uchar4(colBase[(y0 - 1 + iyBegin) * srcPitch4]);
            RTGMC_NO_UNROLL
            for (int row = iyBegin; row < iyEnd; row++) {
                const uchar4 rNext = as_uchar4(colBase[(y0 + row) * srcPitch4]);
                detailRef[row][lx + 1] = as_uint(rtgmc_retouch_detail_ref_u4(rPrev, rCur, rNext, precise));
                rPrev = rCur;
                rCur = rNext;
            }
        }
        if (lx < 2) {
            const int col = (lx == 0) ? 0 : 5;
            const __global uint *colBase = (const __global uint *)src + (x0 >> 2) - 1 + col;
            uchar4 rPrev = as_uchar4(colBase[(y0 - 2 + iyBegin) * srcPitch4]);
            uchar4 rCur  = as_uchar4(colBase[(y0 - 1 + iyBegin) * srcPitch4]);
            RTGMC_NO_UNROLL
            for (int row = iyBegin; row < iyEnd; row++) {
                const uchar4 rNext = as_uchar4(colBase[(y0 + row) * srcPitch4]);
                detailRef[row][col] = as_uint(rtgmc_retouch_detail_ref_u4(rPrev, rCur, rNext, precise));
                rPrev = rCur;
                rCur = rNext;
            }
        }
    } else {
        RTGMC_NO_UNROLL
        for (int i = lid; i < 396; i += 64) {
            const int row = (i * 10923) >> 16; // exact i / 6 for 0..395
            const int col = i - row * 6;
            const int sxBase = x0 - 4 + col * 4;
            const int sy = y0 - 1 + row;
            const uchar4 dref = (uchar4)(
                (uchar)rtgmc_retouch_detail_ref_value(src, sxBase + 0, sy, srcPitch, width, height, precise),
                (uchar)rtgmc_retouch_detail_ref_value(src, sxBase + 1, sy, srcPitch, width, height, precise),
                (uchar)rtgmc_retouch_detail_ref_value(src, sxBase + 2, sy, srcPitch, width, height, precise),
                (uchar)rtgmc_retouch_detail_ref_value(src, sxBase + 3, sy, srcPitch, width, height, precise));
            detailRef[row][col] = as_uint(dref);
        }
    }

    // 2) 縦4MVブロックが参照する 5x2 ブロックのMV/SADとwindowRampをSLMへ一括ロード
    if (lid < 20) {
        const int d = (lid >= 10) ? 1 : 0;
        const int rem = lid - d * 10;
        const int r = rem >> 1;
        const int bx = rem & 1;
        const int blkX = gx - bx;
        const int blkY = gyGroup * 4 - 1 + r;
        int valid = 0, dx = 0, dy = 0;
        if (blkX >= 0 && blkX < compBlocksX && blkY >= 0 && blkY < compBlocksY) {
            const int refDirRaw = (d == 0) ? compRefDirBack : compRefDirForw;
            if (!rtgmc_degrain_ref_direction_disabled(compDisableMask, refDirRaw)) {
                const int clampedDir = clamp(refDirRaw, 0, RTGMC_COMP_REFS - 1);
                const int blk = blkY * compBlocksX + blkX;
                const int idx = blk * RTGMC_COMP_REFS + clampedDir;
                const rtgmc_degrain_mv_t motion = compMv[idx];
                if ((int)motion.refdir == clampedDir && compSad[idx].sad < compThsad) {
                    valid = 1;
                    dx = (int)motion.dx;
                    dy = (int)motion.dy;
                }
            }
        }
        blkValid[d][r][bx] = valid;
        blkDx[d][r][bx] = dx;
        blkDy[d][r][bx] = dy;
    }
    if (lid < 16) {
        rampX[lid] = compWindowRamp[lid];
        rampY[lid] = compWindowRamp[16 + lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int subY = ly >> 2;
    const int rowGroup = ly & 3;
    const int gy = gyGroup * 4 + subY;
    const int col = lx + 1;
    const int fastUniform = (gx < compBlocksX) && (gy < compBlocksY)
        && ((x0 + 16) <= min(min(width, compWidth), compCoveredWidth))
        && ((gy * 16 + 16) <= min(min(height, compHeight), compCoveredHeight));

    if (fastUniform) {
        const int usePrevX = (gx > 0);
        const int usePrevY = (gy > 0);
        const int blockCountX = usePrevX ? 2 : 1;
        const int blockCountY = usePrevY ? 2 : 1;
        const int rCur = subY + 1;
        const int rPrv = subY;

        const int vB0 = blkValid[0][rCur][0], dxB0 = blkDx[0][rCur][0], dyB0 = blkDy[0][rCur][0];
        int sameBack = 1;
        if (usePrevX && (blkValid[0][rCur][1] != vB0 || blkDx[0][rCur][1] != dxB0 || blkDy[0][rCur][1] != dyB0)) sameBack = 0;
        if (usePrevY && (blkValid[0][rPrv][0] != vB0 || blkDx[0][rPrv][0] != dxB0 || blkDy[0][rPrv][0] != dyB0)) sameBack = 0;
        if (usePrevX && usePrevY && (blkValid[0][rPrv][1] != vB0 || blkDx[0][rPrv][1] != dxB0 || blkDy[0][rPrv][1] != dyB0)) sameBack = 0;

        const int vF0 = blkValid[1][rCur][0], dxF0 = blkDx[1][rCur][0], dyF0 = blkDy[1][rCur][0];
        int sameForw = 1;
        if (usePrevX && (blkValid[1][rCur][1] != vF0 || blkDx[1][rCur][1] != dxF0 || blkDy[1][rCur][1] != dyF0)) sameForw = 0;
        if (usePrevY && (blkValid[1][rPrv][0] != vF0 || blkDx[1][rPrv][0] != dxF0 || blkDy[1][rPrv][0] != dyF0)) sameForw = 0;
        if (usePrevX && usePrevY && (blkValid[1][rPrv][1] != vF0 || blkDx[1][rPrv][1] != dxF0 || blkDy[1][rPrv][1] != dyF0)) sameForw = 0;

        const int needFallback = (!sameBack || !vB0) || (!sameForw || !vF0);
        ushort4 h0 = rtgmc_retouch_h121_u4(detailRef[iyOutBase + 0][col - 1], detailRef[iyOutBase + 0][col], detailRef[iyOutBase + 0][col + 1]);
        ushort4 h1 = rtgmc_retouch_h121_u4(detailRef[iyOutBase + 1][col - 1], detailRef[iyOutBase + 1][col], detailRef[iyOutBase + 1][col + 1]);

        // sameBack && sameForw の高速パスをループ外で分離し、重み付き混合のレジスタとライブ区間を重ねない。
        if (sameBack && sameForw) {
            RTGMC_NO_UNROLL
            for (int k = 0; k < 4; k++) {
                const int row = iyOutBase + k;
                const int iy = y0 + row;
                const ushort4 h2 = rtgmc_retouch_h121_u4(detailRef[row + 2][col - 1], detailRef[row + 2][col], detailRef[row + 2][col + 1]);
                int4 blurPix = convert_int4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4);
                if (!interiorBoost && (iy == 0 || iy == height - 1 || ix == 0 || ix + 3 >= width - 1)) {
                    const int4 cRef = convert_int4(as_uchar4(detailRef[row + 1][col]));
                    if (iy == 0 || iy == height - 1) {
                        blurPix = cRef;
                    } else {
                        if (ix == 0) blurPix.x = cRef.x;
                        if (ix + 3 == width - 1) blurPix.w = cRef.w;
                    }
                }
                const int4 srcI = convert_int4(as_uchar4(*(const __global uint *)(src + iy * srcPitch + ix)));
                const float4 boostF = convert_float4(srcI) + convert_float4(srcI - blurPix) * detailGain;
                const int4 boosted = convert_int4(clamp(boostF, (float4)0.0f, (float4)255.0f) + (float4)0.5f);

                const int4 fallback = needFallback
                    ? convert_int4(as_uchar4(*(const __global uint *)(compCur + iy * compCurPitch + ix)))
                    : (int4)0;
                const int4 motionBackPix = vB0
                    ? rtgmc_degrain_sample_ref4_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, dxB0, dyB0)
                    : fallback;
                const int4 motionForwPix = vF0
                    ? rtgmc_degrain_sample_ref4_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, dxF0, dyF0)
                    : fallback;
                const int4 refPix = convert_int4(as_uchar4(*(const __global uint *)(ref + iy * refPitch + ix)));
                const int4 lower = max((int4)0, min(refPix, min(motionBackPix, motionForwPix)) - (int4)sovs);
                const int4 upper = min((int4)255, max(refPix, max(motionBackPix, motionForwPix)) + (int4)sovs);
                *((__global uint *)(dst + iy * dstPitch + ix)) = as_uint(convert_uchar4(clamp(boosted, lower, upper)));
                h0 = h1;
                h1 = h2;
            }
            return;
        }

        const float4 wxPrev = usePrevX
            ? (float4)(rampX[lx * 4 + 0], rampX[lx * 4 + 1], rampX[lx * 4 + 2], rampX[lx * 4 + 3])
            : (float4)0.0f;
        const float4 wx0 = (float4)1.0f - wxPrev;
        RTGMC_NO_UNROLL
        for (int k = 0; k < 4; k++) {
            const int row = iyOutBase + k;
            const int iy = y0 + row;

            const uint fallbackU = needFallback
                ? (*(const __global uint *)(compCur + iy * compCurPitch + ix))
                : 0u;
            const int4 fallback = convert_int4(as_uchar4(fallbackU));
            const float wyPrev = usePrevY ? rampY[rowGroup * 4 + k] : 0.0f;
            const float wy0 = 1.0f - wyPrev;

            uint motionBackU;
            if (sameBack) {
                const int4 mb = vB0
                    ? rtgmc_degrain_sample_ref4_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, dxB0, dyB0)
                    : fallback;
                motionBackU = as_uint(convert_uchar4_sat(mb));
            } else {
                float4 sumB = (float4)0.0f, wsumB = (float4)0.0f;
                RTGMC_NO_UNROLL
                for (int by = 0; by < blockCountY; by++) {
                    const int rIdx = rCur - by;
                    const float wyVal = (by == 0) ? wy0 : wyPrev;
                    for (int bx = 0; bx < blockCountX; bx++) {
                        const int4 s = blkValid[0][rIdx][bx]
                            ? rtgmc_degrain_sample_ref4_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, blkDx[0][rIdx][bx], blkDy[0][rIdx][bx])
                            : fallback;
                        const float4 w = ((bx == 0) ? wx0 : wxPrev) * wyVal;
                        const int4 wPos = isgreater(w, (float4)0.0f);
                        sumB = select(sumB, fma(convert_float4(s), w, sumB), wPos);
                        wsumB = select(wsumB, wsumB + w, wPos);
                    }
                }
                const int4 mb = select(fallback, convert_int4_rte(sumB / wsumB), isgreater(wsumB, (float4)0.0f));
                motionBackU = as_uint(convert_uchar4_sat(mb));
            }

            int4 motionForwPix;
            if (sameForw) {
                motionForwPix = vF0
                    ? rtgmc_degrain_sample_ref4_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, dxF0, dyF0)
                    : fallback;
            } else {
                float4 sumF = (float4)0.0f, wsumF = (float4)0.0f;
                RTGMC_NO_UNROLL
                for (int by = 0; by < blockCountY; by++) {
                    const int rIdx = rCur - by;
                    const float wyVal = (by == 0) ? wy0 : wyPrev;
                    for (int bx = 0; bx < blockCountX; bx++) {
                        const int4 s = blkValid[1][rIdx][bx]
                            ? rtgmc_degrain_sample_ref4_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, blkDx[1][rIdx][bx], blkDy[1][rIdx][bx])
                            : fallback;
                        const float4 w = ((bx == 0) ? wx0 : wxPrev) * wyVal;
                        const int4 wPos = isgreater(w, (float4)0.0f);
                        sumF = select(sumF, fma(convert_float4(s), w, sumF), wPos);
                        wsumF = select(wsumF, wsumF + w, wPos);
                    }
                }
                motionForwPix = select(fallback, convert_int4_rte(sumF / wsumF), isgreater(wsumF, (float4)0.0f));
            }

            // boostedの算出を動き補償後へ移し、sumB/sumFとライブ区間を重ねないことでVGPR圧を下げる。
            const ushort4 h2 = rtgmc_retouch_h121_u4(detailRef[row + 2][col - 1], detailRef[row + 2][col], detailRef[row + 2][col + 1]);
            int4 blurPix = convert_int4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4);
            if (!interiorBoost && (iy == 0 || iy == height - 1 || ix == 0 || ix + 3 >= width - 1)) {
                const int4 cRef = convert_int4(as_uchar4(detailRef[row + 1][col]));
                if (iy == 0 || iy == height - 1) {
                    blurPix = cRef;
                } else {
                    if (ix == 0) blurPix.x = cRef.x;
                    if (ix + 3 == width - 1) blurPix.w = cRef.w;
                }
            }
            const int4 srcI = convert_int4(as_uchar4(*(const __global uint *)(src + iy * srcPitch + ix)));
            const float4 boostF = convert_float4(srcI) + convert_float4(srcI - blurPix) * detailGain;
            const int4 boosted = convert_int4(clamp(boostF, (float4)0.0f, (float4)255.0f) + (float4)0.5f);

            const int4 motionBackPix = convert_int4(as_uchar4(motionBackU));
            const int4 refPix = convert_int4(as_uchar4(*(const __global uint *)(ref + iy * refPitch + ix)));
            const int4 lower = max((int4)0, min(refPix, min(motionBackPix, motionForwPix)) - (int4)sovs);
            const int4 upper = min((int4)255, max(refPix, max(motionBackPix, motionForwPix)) + (int4)sovs);
            *((__global uint *)(dst + iy * dstPitch + ix)) = as_uint(convert_uchar4(clamp(boosted, lower, upper)));
            h0 = h1;
            h1 = h2;
        }
        return;
    }

    // 端タイル用フォールバック
    RTGMC_NO_UNROLL
    for (int k = 0; k < 4; k++) {
        const int row = iyOutBase + k;
        const int iy = y0 + row;
        if (iy >= height) break;
        const ushort4 h0 = rtgmc_retouch_h121_u4(detailRef[row + 0][col - 1], detailRef[row + 0][col], detailRef[row + 0][col + 1]);
        const ushort4 h1 = rtgmc_retouch_h121_u4(detailRef[row + 1][col - 1], detailRef[row + 1][col], detailRef[row + 1][col + 1]);
        const ushort4 h2 = rtgmc_retouch_h121_u4(detailRef[row + 2][col - 1], detailRef[row + 2][col], detailRef[row + 2][col + 1]);
        const uchar4 blurAll = convert_uchar4((h0 + (h1 << (ushort4)1) + h2 + (ushort4)8) >> (ushort4)4);
        const uchar4 centerRef = as_uchar4(detailRef[row + 1][col]);
        // RTGMC_NO_UNROLL内での動的配列参照によるprivateメモリスピルを防ぐためビットシフトで取り出す。
        const uint blurPacked = as_uint(blurAll);
        const uint refPacked = as_uint(centerRef);

        RTGMC_NO_UNROLL
        for (int px = 0; px < 4; px++) {
            const int x = ix + px;
            if (x >= width) break;
            const int srcOrig = (int)src[iy * srcPitch + x];
            const int blurPix = (int)((((x <= 0 || iy <= 0 || x >= width - 1 || iy >= height - 1) ? refPacked : blurPacked) >> (px * 8)) & 0xFFu);
            const float val = (float)srcOrig + (float)(srcOrig - blurPix) * detailGain;
            const int srcPix = clamp((int)(clamp(val, 0.0f, 255.0f) + 0.5f), 0, 255);
            const int refPix = (int)ref[iy * refPitch + x];
            const int fallback = (int)compCur[clamp(iy, 0, compHeight - 1) * compCurPitch + clamp(x, 0, compWidth - 1)];
            int motionBackPix = fallback;
            int motionForwPix = fallback;
            if (x < compCoveredWidth && iy < compCoveredHeight) {
                const int primaryBlockX = min(x >> 4, compBlocksX - 1);
                const int primaryBlockY = min(iy >> 4, compBlocksY - 1);
                const int primaryLocalX = x - (primaryBlockX << 4);
                const int primaryLocalY = iy - (primaryBlockY << 4);
                const int primaryBlock = primaryBlockY * compBlocksX + primaryBlockX;
                const int usePrevX = (primaryBlockX > 0 && primaryLocalX < 16);
                const int usePrevY = (primaryBlockY > 0 && primaryLocalY < 16);
                const float wxPrev = usePrevX ? compWindowRamp[primaryLocalX] : 0.0f;
                const float wyPrev = usePrevY ? compWindowRamp[16 + primaryLocalY] : 0.0f;
                const float wx0S = 1.0f - wxPrev;
                const float wy0S = 1.0f - wyPrev;
                const int bCntX = usePrevX ? 2 : 1;
                const int bCntY = usePrevY ? 2 : 1;
                const int backDisabled = rtgmc_degrain_ref_direction_disabled(compDisableMask, compRefDirBack);
                const int forwDisabled = rtgmc_degrain_ref_direction_disabled(compDisableMask, compRefDirForw);
                const int clampedBack = clamp(compRefDirBack, 0, RTGMC_COMP_REFS - 1);
                const int clampedForw = clamp(compRefDirForw, 0, RTGMC_COMP_REFS - 1);
                float sumB = 0.0f, wsumB = 0.0f, sumF = 0.0f, wsumF = 0.0f;
                RTGMC_NO_UNROLL
                for (int by = 0; by < bCntY; by++) {
                    const int localY = primaryLocalY + by * 16;
                    const int blockY = primaryBlockY - by;
                    const int blockRow = primaryBlock - by * compBlocksX;
                    const float wyS = (by == 0) ? wy0S : wyPrev;
                    RTGMC_NO_UNROLL
                    for (int bx = 0; bx < bCntX; bx++) {
                        const int localX = primaryLocalX + bx * 16;
                        const int blockX = primaryBlockX - bx;
                        if (localX < 0 || localX >= 32 || localY < 0 || localY >= 32
                            || blockX < 0 || blockX >= compBlocksX || blockY < 0 || blockY >= compBlocksY) {
                            continue;
                        }
                        const int blk = blockRow - bx;
                        const float w = ((bx == 0) ? wx0S : wxPrev) * wyS;
                        int sB = fallback;
                        if (!backDisabled) {
                            const int idx = blk * RTGMC_COMP_REFS + clampedBack;
                            const rtgmc_degrain_mv_t m = compMv[idx];
                            if ((int)m.refdir == clampedBack && compSad[idx].sad < compThsad) {
                                sB = rtgmc_degrain_sample_ref_pel1(compRefBack, compCurPitch, compWidth, compHeight, x, iy, (int)m.dx, (int)m.dy);
                            }
                        }
                        int sF = fallback;
                        if (!forwDisabled) {
                            const int idx = blk * RTGMC_COMP_REFS + clampedForw;
                            const rtgmc_degrain_mv_t m = compMv[idx];
                            if ((int)m.refdir == clampedForw && compSad[idx].sad < compThsad) {
                                sF = rtgmc_degrain_sample_ref_pel1(compRefForw, compCurPitch, compWidth, compHeight, x, iy, (int)m.dx, (int)m.dy);
                            }
                        }
                        rtgmc_degrain_accumulate_weighted_sample_fp32(&sumB, &wsumB, sB, w);
                        rtgmc_degrain_accumulate_weighted_sample_fp32(&sumF, &wsumF, sF, w);
                    }
                }
                motionBackPix = rtgmc_degrain_finalize_weighted_sample_fp32(sumB, wsumB, fallback);
                motionForwPix = rtgmc_degrain_finalize_weighted_sample_fp32(sumF, wsumF, fallback);
            }
            const int lower = max(0, min(refPix, min(motionBackPix, motionForwPix)) - sovs);
            const int upper = min(255, max(refPix, max(motionBackPix, motionForwPix)) + sovs);
            dst[iy * dstPitch + x] = (uchar)clamp(srcPix, lower, upper);
        }
    }
}
#endif

#if defined(RTGMC_COMP_STEP) && (RTGMC_COMP_STEP == 16) && defined(RTGMC_COMP_PLANE_SCALE_X) && (RTGMC_COMP_PLANE_SCALE_X == 1) && defined(RTGMC_COMP_PLANE_SCALE_Y) && (RTGMC_COMP_PLANE_SCALE_Y == 1)
__attribute__((reqd_work_group_size(16, 16, 1)))
#endif
__kernel void kernel_rtgmc_retouch_limit_inline_comp(
    __global Type *restrict dst, const int dstPitch,
    const __global Type *restrict src, const int srcPitch,
    const __global Type *restrict ref, const int refPitch,
    const __global uchar *compCur,
    const int compCurPitch,
    const __global uchar *compRefBack,
    const __global uchar *compRefForw,
    const int compRefDirBack,
    const int compRefDirForw,
    const __global rtgmc_degrain_mv_t *compMv,
    const __global rtgmc_degrain_sad_t *compSad,
    const int compBlocksX,
    const int compBlocksY,
    const int compBlockSize,
    const int compOverlap,
    const int compStep,
    const int compCoveredWidth,
    const int compCoveredHeight,
    const int compPlaneScaleX,
    const int compPlaneScaleY,
    const uint compThsad,
    const uint compDisableMask,
    const __global float *compWindowRamp,
    const int compWidth,
    const int compHeight,
    const int compRefs,
    const int compPel,
    const int compSubpelInterp,
    const int width, const int height,
    const int sovs
) {
    const int ix = get_global_id(0);
    const int iy = get_global_id(1);
#if defined(RTGMC_COMP_STEP) && (RTGMC_COMP_STEP == 16) && defined(RTGMC_COMP_OVERLAP) && (RTGMC_COMP_OVERLAP == 16) \
    && defined(RTGMC_COMP_BLOCK_SIZE) && (RTGMC_COMP_BLOCK_SIZE == 32) \
    && defined(RTGMC_COMP_PLANE_SCALE_X) && (RTGMC_COMP_PLANE_SCALE_X == 1) \
    && defined(RTGMC_COMP_PLANE_SCALE_Y) && (RTGMC_COMP_PLANE_SCALE_Y == 1) \
    && defined(RTGMC_COMP_PEL) && (RTGMC_COMP_PEL <= 1)
    // 16x16 workgroup 内の全スレッドは同一の最大4重複ブロックを共有するため、
    // MV/SAD と windowRamp を workgroup で1回だけ SLM へキャッシュする。
    // さらに全有効重複ブロックの (valid, dx, dy) が一致する方向は単一参照ロードに畳み込む。
    __local int blkValid[2][4];
    __local int blkDx[2][4];
    __local int blkDy[2][4];
    __local float rampX[16];
    __local float rampY[16];

    const int gx = (int)get_group_id(0);
    const int gy = (int)get_group_id(1);
    const int fastUniform = (gx < compBlocksX) && (gy < compBlocksY)
        && ((gx * 16 + 16) <= min(min(width, compWidth), compCoveredWidth))
        && ((gy * 16 + 16) <= min(min(height, compHeight), compCoveredHeight));
    if (fastUniform) {
        const int lx = (int)get_local_id(0);
        const int ly = (int)get_local_id(1);
        const int lid = ly * 16 + lx;
        const int usePrevX = (gx > 0);
        const int usePrevY = (gy > 0);
        const int blockCountX = usePrevX ? 2 : 1;
        const int blockCountY = usePrevY ? 2 : 1;
        const int primaryBlock = gy * compBlocksX + gx;

        if (lid < 8) {
            const int d = lid >> 2;
            const int k = lid & 3;
            const int bx = k & 1;
            const int by = k >> 1;
            int valid = 0;
            int dx = 0;
            int dy = 0;
            if (bx < blockCountX && by < blockCountY) {
                const int refDirRaw = (d == 0) ? compRefDirBack : compRefDirForw;
                if (!rtgmc_degrain_ref_direction_disabled(compDisableMask, refDirRaw)) {
                    const int clampedDir = clamp(refDirRaw, 0, RTGMC_COMP_REFS - 1);
                    const int blk = primaryBlock - by * compBlocksX - bx;
                    const int idx = blk * RTGMC_COMP_REFS + clampedDir;
                    const rtgmc_degrain_mv_t motion = compMv[idx];
                    if ((int)motion.refdir == clampedDir && compSad[idx].sad < compThsad) {
                        valid = 1;
                        dx = (int)motion.dx;
                        dy = (int)motion.dy;
                    }
                }
            }
            blkValid[d][k] = valid;
            blkDx[d][k] = dx;
            blkDy[d][k] = dy;
        }
        if (lid < 16) {
            rampX[lid] = compWindowRamp[lid];
            rampY[lid] = compWindowRamp[16 + lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int vB0 = blkValid[0][0], dxB0 = blkDx[0][0], dyB0 = blkDy[0][0];
        int sameBack = 1;
        if (usePrevX && (blkValid[0][1] != vB0 || blkDx[0][1] != dxB0 || blkDy[0][1] != dyB0)) sameBack = 0;
        if (usePrevY && (blkValid[0][2] != vB0 || blkDx[0][2] != dxB0 || blkDy[0][2] != dyB0)) sameBack = 0;
        if (usePrevX && usePrevY && (blkValid[0][3] != vB0 || blkDx[0][3] != dxB0 || blkDy[0][3] != dyB0)) sameBack = 0;

        const int vF0 = blkValid[1][0], dxF0 = blkDx[1][0], dyF0 = blkDy[1][0];
        int sameForw = 1;
        if (usePrevX && (blkValid[1][1] != vF0 || blkDx[1][1] != dxF0 || blkDy[1][1] != dyF0)) sameForw = 0;
        if (usePrevY && (blkValid[1][2] != vF0 || blkDx[1][2] != dxF0 || blkDy[1][2] != dyF0)) sameForw = 0;
        if (usePrevX && usePrevY && (blkValid[1][3] != vF0 || blkDx[1][3] != dxF0 || blkDy[1][3] != dyF0)) sameForw = 0;

        const int needFallback = (!sameBack || !vB0) || (!sameForw || !vF0);
        const int fallback = needFallback ? rtgmc_degrain_pixel_load_unchecked(compCur, compCurPitch, ix, iy) : 0;

        int motionBackPix;
        int motionForwPix;
        if (sameBack && sameForw) {
            motionBackPix = vB0
                ? rtgmc_degrain_sample_ref_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, dxB0, dyB0)
                : fallback;
            motionForwPix = vF0
                ? rtgmc_degrain_sample_ref_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, dxF0, dyF0)
                : fallback;
        } else {
            const float wxPrev = usePrevX ? rampX[lx] : 0.0f;
            const float wyPrev = usePrevY ? rampY[ly] : 0.0f;
            const float wx[2] = { 1.0f - wxPrev, wxPrev };
            const float wy[2] = { 1.0f - wyPrev, wyPrev };

            if (sameBack) {
                motionBackPix = vB0
                    ? rtgmc_degrain_sample_ref_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, dxB0, dyB0)
                    : fallback;
            } else {
                float sumB = 0.0f, wsumB = 0.0f;
                for (int by = 0; by < blockCountY; by++) {
                    for (int bx = 0; bx < blockCountX; bx++) {
                        const int k = by * 2 + bx;
                        const int s = blkValid[0][k]
                            ? rtgmc_degrain_sample_ref_pel1(compRefBack, compCurPitch, compWidth, compHeight, ix, iy, blkDx[0][k], blkDy[0][k])
                            : fallback;
                        rtgmc_degrain_accumulate_weighted_sample_fp32(&sumB, &wsumB, s, wx[bx] * wy[by]);
                    }
                }
                motionBackPix = rtgmc_degrain_finalize_weighted_sample_fp32(sumB, wsumB, fallback);
            }

            if (sameForw) {
                motionForwPix = vF0
                    ? rtgmc_degrain_sample_ref_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, dxF0, dyF0)
                    : fallback;
            } else {
                float sumF = 0.0f, wsumF = 0.0f;
                for (int by = 0; by < blockCountY; by++) {
                    for (int bx = 0; bx < blockCountX; bx++) {
                        const int k = by * 2 + bx;
                        const int s = blkValid[1][k]
                            ? rtgmc_degrain_sample_ref_pel1(compRefForw, compCurPitch, compWidth, compHeight, ix, iy, blkDx[1][k], blkDy[1][k])
                            : fallback;
                        rtgmc_degrain_accumulate_weighted_sample_fp32(&sumF, &wsumF, s, wx[bx] * wy[by]);
                    }
                }
                motionForwPix = rtgmc_degrain_finalize_weighted_sample_fp32(sumF, wsumF, fallback);
            }
        }

        const int srcPix = (int)(*(__global const Type *)((const __global uchar *)src + iy * srcPitch + ix * (int)sizeof(Type)));
        const int refPix = (int)(*(__global const Type *)((const __global uchar *)ref + iy * refPitch + ix * (int)sizeof(Type)));
        const int lower = min(refPix, min(motionBackPix, motionForwPix)) - sovs;
        const int upper = max(refPix, max(motionBackPix, motionForwPix)) + sovs;
        write_pix((__global uchar *)dst, ix, iy, dstPitch, clamp(srcPix, max(0, lower), min(max_val, upper)));
        return;
    }
#endif
    if (ix >= width || iy >= height) return;

    const float value = (float)read_pix_clamped((const __global uchar *)src, ix, iy, srcPitch, width, height);
    const int result = rtgmc_retouch_temporal_detail_guard_value_inline_comp(
        rtgmc_retouch_round_clamp(value),
        (const __global uchar *)ref,
        ix, iy,
        refPitch,
        width, height,
        compCur, compCurPitch,
        compRefBack, compRefForw,
        compRefDirBack, compRefDirForw,
        compMv, compSad,
        compBlocksX, compBlocksY,
        RTGMC_COMP_BLOCK_SIZE, RTGMC_COMP_OVERLAP, RTGMC_COMP_STEP,
        compCoveredWidth, compCoveredHeight,
        RTGMC_COMP_PLANE_SCALE_X, RTGMC_COMP_PLANE_SCALE_Y,
        compThsad, compDisableMask,
        compWindowRamp,
        compWidth, compHeight,
        RTGMC_COMP_REFS, RTGMC_COMP_PEL, compSubpelInterp,
        sovs);
    write_pix((__global uchar *)dst, ix, iy, dstPitch, result);
}
