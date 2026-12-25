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

// 1ブロック未満のYV12変換は命令セットによらず同じ式を使う。
template<int depth, typename Dst, typename Src>
static RGY_FORCEINLINE void csp_yv12_short_y(Dst *dst, const Src *src, int width) {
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
