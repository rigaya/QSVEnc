// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc by rigaya
// -----------------------------------------------------------------------------------------
// The MIT License
//
// Copyright (c) 2011-2016 rigaya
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
#if defined(_M_IX86) || defined(_M_X64) || defined(__x86_64)
#include <immintrin.h>
#include <type_traits>
#include "rgy_simd.h"
#include "convert_csp.h"
#include "convert_csp_simd_loop.h"

// 16ビットのレーン上で、輝度と色差に同じ丸めと飽和を適用する。
template<int from, int to>
static RGY_FORCEINLINE __m512i change_depth(__m512i v) {
    if constexpr (from > to) {
        const auto rounded = _mm512_adds_epu16(v, _mm512_set1_epi16(1 << (from - to - 1)));
        const auto shifted = _mm512_srli_epi16(rounded, from - to);
        if constexpr (from == 16) return shifted;
        else return _mm512_min_epu16(shifted, _mm512_set1_epi16((1 << to) - 1));
    } else {
        return _mm512_slli_epi16(v, to - from);
    }
}

template<int from, int to, typename Src>
static RGY_FORCEINLINE __m512i load_plane(const Src *ptr) {
    if constexpr (from == 8) {
        return change_depth<from, to>(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)ptr)));
    } else {
        return change_depth<from, to>(_mm512_loadu_si512(ptr));
    }
}

template<typename Dst>
static RGY_FORCEINLINE void store_plane(Dst *ptr, __m512i v) {
    if constexpr (sizeof(Dst) == 1) _mm256_storeu_si256((__m256i *)ptr, _mm512_cvtepi16_epi8(v));
    else _mm512_storeu_si512(ptr, v);
}

template<int from, int to>
static void convert_plane(void *dst, const void *src, int dstPitch, int srcPitch, int left, int w, const THREAD_Y_RANGE& range) {
    using Src = std::conditional_t<from == 8, uint8_t, uint16_t>;
    using Dst = std::conditional_t<to == 8, uint8_t, uint16_t>;
    for (int y = 0; y < range.len; y++) {
        const auto in = (const Src *)((const uint8_t *)src + (range.start_src + y) * srcPitch) + left;
        auto out = (Dst *)((uint8_t *)dst + (range.start_dst + y) * dstPitch);
        if constexpr (from == to) {
            memcpy(out, in, w * sizeof(Src));
        } else {
            csp_simd_loop<32>(w, [&](int x) {
                store_plane(out + x, load_plane<from, to>(in + x));
            }, [&]() {
                for (int x = 0; x < w; x++) out[x] = (Dst)conv_bit_depth_<to, from, 0>(in[x]);
            });
        }
    }
}

template<int depth, bool p010, bool uvOnly = false>
void convert_yv12_avx512(void **dst, const void **src, int width, int srcPitch, int uvPitch, int dstPitch, int dstUVPitch, int height, int, int id, int threads, int *crop) {
    using Src = std::conditional_t<depth == 8, uint8_t, uint16_t>;
    using Dst = std::conditional_t<p010, uint16_t, uint8_t>;
    const int w = width - crop[0] - crop[2];
    if constexpr (!uvOnly) {
        const auto yr = thread_y_range(crop[1], height - crop[3], id, threads);
        convert_plane<depth, p010 ? 16 : 8>(dst[0], src[0], dstPitch, srcPitch, crop[0], w, yr);
    }
    const auto cr = thread_y_range(crop[1] / 2, (height - crop[3]) / 2, id, threads);
    for (int y = 0; y < cr.len; y++) {
        const auto offset = (cr.start_src + y) * uvPitch;
        const auto u = (const Src *)((const uint8_t *)src[1] + offset) + crop[0] / 2;
        const auto v = (const Src *)((const uint8_t *)src[2] + offset) + crop[0] / 2;
        auto out = (Dst *)((uint8_t *)dst[1] + (cr.start_dst + y) * dstUVPitch);
        csp_simd_loop<64>(w, [&](int x) {
            const auto a = load_plane<depth, p010 ? 16 : 8>(u + x / 2);
            const auto b = load_plane<depth, p010 ? 16 : 8>(v + x / 2);
            if constexpr (p010) {
                // 128ビット境界を越えてUVを交互に並べる。
                const auto idx = _mm512_set_epi16(47,15,46,14,45,13,44,12,43,11,42,10,41,9,40,8,
                    39,7,38,6,37,5,36,4,35,3,34,2,33,1,32,0);
                _mm512_storeu_si512(out + x, _mm512_permutex2var_epi16(a, idx, b));
                _mm512_storeu_si512(out + x + 32, _mm512_permutex2var_epi16(a, _mm512_add_epi16(idx, _mm512_set1_epi16(16)), b));
            } else {
                _mm512_storeu_si512(out + x, _mm512_or_si512(a, _mm512_slli_epi16(b, 8)));
            }
        }, [&]() { csp_yv12_short_uv<depth>(out, u, v, w); });
    }
}

template<int inDepth, int outDepth, bool split>
void convert_nv12_avx512(void **dst, const void **src, int width, int srcPitch, int uvPitch, int dstPitch, int dstUVPitch, int height, int, int id, int threads, int *crop) {
    using Src = std::conditional_t<inDepth == 8, uint8_t, uint16_t>;
    using Dst = std::conditional_t<outDepth == 8, uint8_t, uint16_t>;
    const int w = width - crop[0] - crop[2];
    const auto yr = thread_y_range(crop[1], height - crop[3], id, threads);
    const auto cr = thread_y_range(crop[1] / 2, (height - crop[3]) / 2, id, threads);
    convert_plane<inDepth, outDepth>(dst[0], src[0], dstPitch, srcPitch, crop[0], w, yr);
    if constexpr (!split) {
        convert_plane<inDepth, outDepth>(dst[1], src[1], dstUVPitch, uvPitch, crop[0], w, cr);
    } else {
        for (int y = 0; y < cr.len; y++) {
            const auto in = (const Src *)((const uint8_t *)src[1] + (cr.start_src + y) * uvPitch) + crop[0];
            const auto offset = (cr.start_dst + y) * dstUVPitch;
            auto u = (Dst *)((uint8_t *)dst[1] + offset);
            auto v = (Dst *)((uint8_t *)dst[2] + offset);
            csp_simd_loop<32>(w / 2, [&](int x) {
                const auto uv = in + 2 * x;
                __m512i a, b;
                if constexpr (inDepth == 8) {
                    const auto pairs = _mm512_loadu_si512(uv);
                    a = _mm512_and_si512(pairs, _mm512_set1_epi16(255));
                    b = _mm512_srli_epi16(pairs, 8);
                } else {
                    // 2本のレジスタから偶数番目のUと奇数番目のVをそれぞれ取り出す。
                    const auto lo = _mm512_loadu_si512(uv);
                    const auto hi = _mm512_loadu_si512(uv + 32);
                    const auto idx = _mm512_set_epi16(62,60,58,56,54,52,50,48,46,44,42,40,38,36,34,32,
                        30,28,26,24,22,20,18,16,14,12,10,8,6,4,2,0);
                    a = _mm512_permutex2var_epi16(lo, idx, hi);
                    b = _mm512_permutex2var_epi16(lo, _mm512_add_epi16(idx, _mm512_set1_epi16(1)), hi);
                }
                store_plane(u + x, change_depth<inDepth, outDepth>(a));
                store_plane(v + x, change_depth<inDepth, outDepth>(b));
            }, [&]() { split_short_uv<outDepth>(in, u, v, w / 2); });
        }
    }
}

#define INSTANTIATE(...) template void __VA_ARGS__(void **, const void **, int, int, int, int, int, int, int, int, int, int *);
INSTANTIATE(convert_nv12_avx512<8, 16, false>)
INSTANTIATE(convert_nv12_avx512<16, 8, false>)
INSTANTIATE(convert_yv12_avx512<8, false>)
INSTANTIATE(convert_yv12_avx512<8, false, true>)
INSTANTIATE(convert_yv12_avx512<8, true>)
INSTANTIATE(convert_yv12_avx512<16, false>)
INSTANTIATE(convert_yv12_avx512<14, false>)
INSTANTIATE(convert_yv12_avx512<12, false>)
INSTANTIATE(convert_yv12_avx512<10, false>)
INSTANTIATE(convert_yv12_avx512<9, false>)
INSTANTIATE(convert_yv12_avx512<16, true>)
INSTANTIATE(convert_yv12_avx512<14, true>)
INSTANTIATE(convert_yv12_avx512<12, true>)
INSTANTIATE(convert_yv12_avx512<10, true>)
INSTANTIATE(convert_yv12_avx512<9, true>)
INSTANTIATE(convert_nv12_avx512<8, 8, true>)
INSTANTIATE(convert_nv12_avx512<8, 16, true>)
INSTANTIATE(convert_nv12_avx512<8, 14, true>)
INSTANTIATE(convert_nv12_avx512<8, 12, true>)
INSTANTIATE(convert_nv12_avx512<8, 10, true>)
INSTANTIATE(convert_nv12_avx512<8, 9, true>)
INSTANTIATE(convert_nv12_avx512<16, 8, true>)
INSTANTIATE(convert_nv12_avx512<16, 16, true>)
INSTANTIATE(convert_nv12_avx512<16, 14, true>)
INSTANTIATE(convert_nv12_avx512<16, 12, true>)
INSTANTIATE(convert_nv12_avx512<16, 10, true>)
INSTANTIATE(convert_nv12_avx512<16, 9, true>)
#undef INSTANTIATE
#endif
