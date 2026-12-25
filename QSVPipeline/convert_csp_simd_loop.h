#pragma once

// 端数は最後のブロックを行末に揃えて再処理する。重複部分を同じ値で上書きできる変換に限る。
// 1ブロックに満たない行だけは巻き戻せないため、小幅用の処理に渡す。
template<int step, typename Block, typename ShortRow>
static RGY_FORCEINLINE void csp_simd_loop(int width, Block block, ShortRow shortRow) {
    static_assert(step > 0);
    if (width < step) {
        shortRow();
        return;
    }
    int x = 0;
    for (; x <= width - step; x += step) {
        block(x);
    }
    if (x < width) {
        block(width - step);
    }
}

// 1ブロック未満の深度変換は命令セットによらず同じ式を使う。
template<int depth, typename Dst, typename Src>
static RGY_FORCEINLINE void csp_short_plane(Dst *dst, const Src *src, int width) {
    for (int x = 0; x < width; x++) {
        dst[x] = (Dst)conv_bit_depth_<sizeof(Dst) * 8, depth, 0>(src[x]);
    }
}

template<int depth, typename Dst, typename Src>
static RGY_FORCEINLINE void csp_yv12_short_uv(Dst *dst, const Src *u, const Src *v, int width) {
    for (int x = 0; x < width; x += 2) {
        dst[x] = (Dst)conv_bit_depth_<sizeof(Dst) * 8, depth, 0>(u[x >> 1]);
        dst[x + 1] = (Dst)conv_bit_depth_<sizeof(Dst) * 8, depth, 0>(v[x >> 1]);
    }
}

// YUY2の2行を変換する。インターレースでは同一フィールドの2行を3対1または1対3で合成する。
static RGY_FORCEINLINE void csp_short_yuy2(uint8_t *dst, uint8_t *uv, const uint8_t *src, int srcPitch, int dstPitch, int width, int weight) {
    for (int x = 0; x < width; x++) {
        dst[x] = src[2 * x];
        dst[dstPitch + x] = src[srcPitch + 2 * x];
        uv[x] = (uint8_t)((src[2 * x + 1] * weight + src[srcPitch + 2 * x + 1] * (4 - weight) + 2) >> 2);
    }
}

template<int depth, typename Src, typename Dst>
static RGY_FORCEINLINE void csp_short_444_packed(Dst *dst, const Src *y, const Src *u, const Src *v, int width) {
    for (int x = 0; x < width; x++) {
        if constexpr (sizeof(Dst) == 4) {
            dst[x] = (conv_bit_depth_<10, depth, 0>(v[x]) << 20)
                   | (conv_bit_depth_<10, depth, 0>(y[x]) << 10) | conv_bit_depth_<10, depth, 0>(u[x]);
        } else {
            dst[4 * x + 0] = (uint8_t)conv_bit_depth_<8, depth, 0>(v[x]);
            dst[4 * x + 1] = (uint8_t)conv_bit_depth_<8, depth, 0>(u[x]);
            dst[4 * x + 2] = (uint8_t)conv_bit_depth_<8, depth, 0>(y[x]);
            dst[4 * x + 3] = 0;
        }
    }
}
