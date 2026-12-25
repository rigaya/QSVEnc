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

// 32画素を16ビットのレーンに展開し、輝度と色差で丸めと飽和を共通化する。
template<int depth, bool p010, typename Src>
static RGY_FORCEINLINE __m512i load_yv12(const Src *ptr) {
    if constexpr (depth == 8) {
        const auto v = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)ptr));
        return p010 ? _mm512_slli_epi16(v, 8) : v;
    } else {
        const auto v = _mm512_loadu_si512(ptr);
        if constexpr (p010) {
            return _mm512_slli_epi16(v, 16 - depth);
        } else {
            const auto rounded = _mm512_adds_epu16(v, _mm512_set1_epi16(1 << (depth - 9)));
            return _mm512_min_epu16(_mm512_srli_epi16(rounded, depth - 8), _mm512_set1_epi16(255));
        }
    }
}

template<int depth, bool p010>
void convert_yv12_avx512(void **dst, const void **src, int width, int srcPitch, int uvPitch, int dstPitch, int dstUVPitch, int height, int, int id, int threads, int *crop) {
    using Src = std::conditional_t<depth == 8, uint8_t, uint16_t>;
    using Dst = std::conditional_t<p010, uint16_t, uint8_t>;
    const int w = width - crop[0] - crop[2];
    const auto yr = thread_y_range(crop[1], height - crop[3], id, threads);
    for (int y = 0; y < yr.len; y++) {
        const auto in = (const Src *)((const uint8_t *)src[0] + (yr.start_src + y) * srcPitch) + crop[0];
        auto out = (Dst *)((uint8_t *)dst[0] + (yr.start_dst + y) * dstPitch);
        if constexpr (depth == 8 && !p010) {
            memcpy(out, in, w);
        } else {
            csp_simd_loop<32>(w, [&](int x) {
                const auto v = load_yv12<depth, p010>(in + x);
                if constexpr (p010) _mm512_storeu_si512(out + x, v);
                else _mm256_storeu_si256((__m256i *)(out + x), _mm512_cvtepi16_epi8(v));
            }, [&]() { csp_short_plane<depth>(out, in, w); });
        }
    }
    const auto cr = thread_y_range(crop[1] / 2, (height - crop[3]) / 2, id, threads);
    for (int y = 0; y < cr.len; y++) {
        const auto offset = (cr.start_src + y) * uvPitch;
        const auto u = (const Src *)((const uint8_t *)src[1] + offset) + crop[0] / 2;
        const auto v = (const Src *)((const uint8_t *)src[2] + offset) + crop[0] / 2;
        auto out = (Dst *)((uint8_t *)dst[1] + (cr.start_dst + y) * dstUVPitch);
        csp_simd_loop<64>(w, [&](int x) {
            const auto a = load_yv12<depth, p010>(u + x / 2);
            const auto b = load_yv12<depth, p010>(v + x / 2);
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

#define INSTANTIATE(depth, p010) template void convert_yv12_avx512<depth, p010>(void **, const void **, int, int, int, int, int, int, int, int, int, int *);
INSTANTIATE(8, false)
INSTANTIATE(8, true)
INSTANTIATE(9, false)
INSTANTIATE(9, true)
INSTANTIATE(10, false)
INSTANTIATE(10, true)
INSTANTIATE(12, false)
INSTANTIATE(12, true)
INSTANTIATE(14, false)
INSTANTIATE(14, true)
INSTANTIATE(16, false)
INSTANTIATE(16, true)
#undef INSTANTIATE
#endif
