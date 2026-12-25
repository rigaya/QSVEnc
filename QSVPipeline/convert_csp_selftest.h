#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>
#include "convert_csp.h"

namespace csp_selftest {

struct Case {
    int width, left, right, top, bottom, padding, threads;
};

// 先頭スレッドだけでも次の担当範囲への書き込みを検出できるよう、各担当を独立に検査する。
static bool check420(const ConvertCSP& simd, const ConvertCSP& scalar, const Case& c, int field) {
    const bool planarSrc = simd.csp_from != RGY_CSP_NV12 && simd.csp_from != RGY_CSP_P010;
    const int depth = RGY_CSP_BIT_DEPTH[simd.csp_from];
    const int srcBytes = depth > 8 ? 2 : 1;
    const int dstBytes = simd.csp_to == RGY_CSP_P010 ? 2 : 1;
    const int width = c.width + c.left + c.right;
    constexpr int outHeight = 36;
    const int height = outHeight + c.top + c.bottom;
    const int pitch = c.width * dstBytes + c.padding;
    int crop[] = { c.left, c.top, c.right, c.bottom };
    constexpr int guard = 1024;
    constexpr uint8_t sentinel = 0xcd;
    using Buffer = std::vector<uint8_t>;
    std::array<Buffer, 3> input;
    const void *src[3] = {};
    for (int p = 0; p < (planarSrc ? 3 : 2); p++) {
        const int samples = width * height / (p ? (planarSrc ? 4 : 2) : 1);
        input[p].resize(samples * srcBytes + guard);
        const unsigned mask = (1u << depth) - 1;
        for (int i = 0; i < samples; i++) {
            const unsigned v = i % 17 == 0 ? mask : i % 17 == 1 ? 0 : ((i * 7919u + p * 353u) & mask);
            if (srcBytes == 1) input[p][i] = (uint8_t)v;
            else ((uint16_t *)input[p].data())[i] = (uint16_t)v;
        }
        src[p] = input[p].data();
    }
    const auto original = input;
    using Output = std::array<Buffer, 2>;
    Output reference = { Buffer(2 * guard + pitch * outHeight, 0), Buffer(2 * guard + pitch * (outHeight / 2), 0) };
    auto run = [&](funcConvertCSP func, Output& out, int id, int threads) {
        void *dst[] = { out[0].data() + guard, out[1].data() + guard };
        func(dst, src, width, width * srcBytes, width * srcBytes / (planarSrc ? 2 : 1), pitch, pitch, height, outHeight, id, threads, crop);
    };
    run(scalar.func[field], reference, 0, 1);
    for (int id = 0; id < c.threads; id++) {
        Output expected, actual;
        for (int p = 0; p < 2; p++) {
            expected[p].assign(reference[p].size(), sentinel);
            actual[p] = expected[p];
            if (simd.uv_only && p == 0) continue;
            const auto range = thread_y_range(0, outHeight >> p, id, c.threads);
            for (int y = range.start_dst; y < range.start_dst + range.len; y++) {
                const int offset = guard + y * pitch;
                memcpy(expected[p].data() + offset, reference[p].data() + offset, c.width * dstBytes);
            }
        }
        run(simd.func[field], actual, id, c.threads);
        if (input != original) {
            _ftprintf(stderr, _T("入力バッファが変更されました。\n"));
            return false;
        }
        for (int p = 0; p < 2; p++) {
            if (expected[p] == actual[p]) continue;
            const int i = (int)(std::mismatch(expected[p].begin(), expected[p].end(), actual[p].begin()).first - expected[p].begin());
            const int offset = i - guard;
            _ftprintf(stderr, _T("幅=%d crop=%d,%d,%d,%d pitch=%d 担当=%d/%d %s 行=%d 行内バイト=%d 期待=%02x 実際=%02x\n"),
                width, c.left, c.top, c.right, c.bottom, pitch, id, c.threads, p ? _T("UV") : _T("Y"), offset / pitch, offset % pitch, expected[p][i], actual[p][i]);
            return false;
        }
    }
    return true;
}

static int run() {
    size_t count = 0;
    const auto list = get_convert_csp_list(count);
    const auto available = get_availableSIMD();
    int tested = 0, failed = 0;
    for (size_t i = 0; i < count; i++) {
        const auto& entry = list[i];
        if (entry.simd == RGY_SIMD::NONE || (available & entry.simd) != entry.simd) continue;
        const auto from = entry.csp_from;
        if (from != RGY_CSP_NV12 && from != RGY_CSP_P010 && from != RGY_CSP_YV12 && !(from >= RGY_CSP_YV12_09 && from <= RGY_CSP_YV12_16)) continue;
        if (entry.csp_to != RGY_CSP_P010 && entry.csp_to != RGY_CSP_NV12) continue;
        // UVのみの実装も全成分版のスカラー出力を参照し、Yは番兵値のままか調べる。
        const auto scalar = get_convert_csp_func(from, entry.csp_to, false, RGY_SIMD::NONE);
        bool ok = scalar != nullptr;
        for (int field = 0; ok && field < 2; field++) {
            if (field && entry.func[0] == entry.func[1] && scalar->func[0] == scalar->func[1]) continue;
            auto check = [&](Case c) {
                if (ok) ok = check420(entry, *scalar, c, field);
            };
            check({ 1456, 232, 232, 0, 0, 32, 4 });
            check({ 1440, 240, 240, 0, 0, 0, 4 });
            for (int w = 2; w <= 130; w += 2) {
                check({ w, 0, 0, 0, 0, 0, 1 });
                check({ w, 2, 0, 4, 0, 2, 3 });
                check({ w, 0, 6, 0, 4, 128, 4 });
            }
        }
        tested++;
        failed += !ok;
        _ftprintf(stderr, _T("%s %s→%s %s%s\n"), ok ? _T("OK") : _T("NG"), RGY_CSP_NAMES[from],
            RGY_CSP_NAMES[entry.csp_to], get_simd_str(entry.simd), entry.uv_only ? _T(" UVのみ") : _T(""));
    }
    _ftprintf(stderr, _T("420系→NV12/P010 検査=%d 失敗=%d\n"), tested, failed);
    return tested && !failed ? 1 : -1;
}
}
