// -----------------------------------------------------------------------------------------
// QSVEnc/VCEEnc/rkmppenc by rigaya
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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <vector>
#include "rgy_filter_crop_selftest.h"
#include "rgy_version.h"

#if ENABLE_OPENCL

#include "rgy_filter_cl.h"
#include "rgy_log.h"
#include "rgy_opencl.h"
#include "rgy_osdep.h"
#include "rgy_simd.h"
#include "convert_csp.h"

namespace {

// 成分1つ分の格納位置。入力生成と比較で同じ定義を使う。
struct Component {
    int plane;             // 物理的な面番号(RGYFrameInfo::ptrの添字)
    const TCHAR *name;
    int offset, step;      // 行内のバイト位置と画素間隔
    int bytes;             // 読み書きの単位(1,2,4)
    int shift, bits;       // 有効ビット。差はこの単位で求める
    int padShift, padBits; // この成分が占めるビット。有効ビット以外の差は別に報告する
    int width, height;
    bool unused;           // 成分全体が未使用(packed YUVのA)
    bool packedAlpha;      // packed RGBの4番目。入力にアルファがなければ未使用
};

struct Layout {
    int planes = 0;
    std::array<int, RGY_MAX_PLANES> rowBytes = {};
    std::array<int, RGY_MAX_PLANES> height = {};
    std::vector<Component> comps;
};

static bool isPacked(const RGY_CSP csp) {
    return csp == RGY_CSP_VUYA || csp == RGY_CSP_VUYA_16 || csp == RGY_CSP_Y410 || csp == RGY_CSP_Y416
        || RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_RGB_PACKED;
}

static bool isPackedRGB24(const RGY_CSP csp) {
    return csp == RGY_CSP_RGB24 || csp == RGY_CSP_BGR24 || csp == RGY_CSP_BGR24R;
}

static bool isSemiPlanar(const RGY_CSP csp) {
    return csp == RGY_CSP_NV12 || csp == RGY_CSP_P010 || csp == RGY_CSP_NV16 || csp == RGY_CSP_P210 || csp == RGY_CSP_NV24;
}

static bool isGBR(const RGY_CSP csp) {
    return csp == RGY_CSP_GBR || csp == RGY_CSP_GBRA || csp == RGY_CSP_GBR_16 || csp == RGY_CSP_GBRA_16;
}

// packed形式の1画素のバイト数。
static int packedPixelBytes(const RGY_CSP csp) {
    const int sample = (RGY_CSP_BIT_DEPTH[csp] + 7) / 8;
    if (csp == RGY_CSP_Y410) return 4;
    return sample * (isPackedRGB24(csp) ? 3 : 4);
}

// YC48はQSVEncCのCPU表にないので対象外。
static Layout getLayout(const RGY_CSP csp, const int width, const int height) {
    Layout layout;
    // 面の並び(GBR等の入れ替え)はgetPlaneに従う。ポインタ値を面番号の目印にする。
    RGYFrameInfo info(width, height, csp, RGY_CSP_BIT_DEPTH[csp]);
    layout.planes = RGY_CSP_PLANES[csp];
    for (int i = 0; i < layout.planes; i++) {
        info.ptr[i] = reinterpret_cast<uint8_t *>((size_t)i + 1);
    }
    const int depth = RGY_CSP_BIT_DEPTH[csp];
    const int sample = (depth + 7) / 8;
    // P010/P210は、丸めない(outShiftを使わない)経路では16bitとして扱うので、下位ビットも含めて生成・比較する。
    const auto add = [&](int plane, const TCHAR *name, int offset, int step, int w, int h) {
        layout.comps.push_back({ plane, name, offset, step, sample, 0, depth, 0, sample * 8, w, h, false, false });
    };
    const auto addPlane = [&](const RGY_PLANE logical, const int rowBytes) {
        const auto plane = getPlane(&info, logical);
        const int idx = (int)reinterpret_cast<size_t>(plane.ptr[0]) - 1;
        layout.rowBytes[idx] = rowBytes;
        layout.height[idx] = plane.height;
        return std::make_pair(idx, plane);
    };
    if (isPacked(csp)) {
        const int pixelBytes = packedPixelBytes(csp);
        const auto p = addPlane(RGY_PLANE_Y, width * pixelBytes);
        if (csp == RGY_CSP_Y410) {
            const TCHAR *names[] = { _T("U"), _T("Y"), _T("V"), _T("A") };
            for (int i = 0; i < 4; i++) {
                const int fieldBits = i < 3 ? 10 : 2;
                layout.comps.push_back({ p.first, names[i], 0, 4, 4, i * 10, fieldBits, i * 10, fieldBits, width, height, i == 3, false });
            }
        } else {
            const TCHAR *vuya[] = { _T("V"), _T("U"), _T("Y"), _T("A") };
            const TCHAR *y416[] = { _T("U"), _T("Y"), _T("V"), _T("A") };
            const TCHAR *rgb[] = { _T("C0"), _T("C1"), _T("C2"), _T("C3") }; // packed RGBは行内のバイト位置で示す
            const bool isRGB = RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_RGB_PACKED;
            const auto names = isRGB ? rgb : csp == RGY_CSP_Y416 ? y416 : vuya;
            for (int i = 0; i < pixelBytes / sample; i++) {
                add(p.first, names[i], i * sample, pixelBytes, width, height);
                layout.comps.back().unused = !isRGB && i == 3;
                layout.comps.back().packedAlpha = isRGB && i == 3;
            }
        }
    } else if (csp == RGY_CSP_YUY2 || csp == RGY_CSP_UYVY) {
        const auto p = addPlane(RGY_PLANE_Y, width * 2);
        const int y = csp == RGY_CSP_YUY2 ? 0 : 1;
        add(p.first, _T("Y"), y, 2, width, height);
        add(p.first, _T("U"), 1 - y, 4, width / 2, height);
        add(p.first, _T("V"), 3 - y, 4, width / 2, height);
    } else if (isSemiPlanar(csp)) {
        // NV24の色差面は幅方向が間引かれないので、行幅はY面の2倍になる。
        const int chromaWidth = csp == RGY_CSP_NV24 ? width : width / 2;
        const auto y = addPlane(RGY_PLANE_Y, width * sample);
        const auto c = addPlane(RGY_PLANE_C, chromaWidth * 2 * sample);
        add(y.first, _T("Y"), 0, sample, width, height);
        add(c.first, _T("U"), 0, sample * 2, chromaWidth, c.second.height);
        add(c.first, _T("V"), sample, sample * 2, chromaWidth, c.second.height);
    } else {
        const bool rgb = RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_RGB;
        const TCHAR *rgbNames[] = { _T("R"), _T("G"), _T("B"), _T("A") };
        const TCHAR *yuvNames[] = { _T("Y"), _T("U"), _T("V"), _T("A") };
        for (int i = 0; i < layout.planes; i++) {
            const auto plane = getPlane(&info, (RGY_PLANE)i);
            const auto p = addPlane((RGY_PLANE)i, plane.width * sample);
            add(p.first, rgb ? rgbNames[i] : yuvNames[i], 0, sample, p.second.width, p.second.height);
        }
    }
    return layout;
}

struct AlignedDeleter {
    void operator()(uint8_t *ptr) const { _aligned_free(ptr); }
};

static constexpr uint8_t GUARD_VALUE = 0xcd;
static constexpr int HOST_GUARD_BYTES = 256; // 領域の前後の番兵。面の先頭の64バイト境界を崩さない大きさにする
static constexpr int GUARD_ROWS = 4;         // 面の後ろに置く番兵の行数

// CPUメモリ上のフレーム。pitchは行幅より大きくし、SIMD版の行末アクセス用の余白を持たせる。
// gapRowsが0の場合は面を隙間なく並べる。convert_cspの一部(UYVY→NV12等)はdst[1]を使わず、
// Y面の直後(pitch×高さの位置)に色差面があるものとして書き込むため。
struct HostFrame {
    RGYFrameInfo info;
    Layout layout;
    std::unique_ptr<uint8_t, AlignedDeleter> buf;
    size_t bufSize = 0;

    bool alloc(const RGY_CSP csp, const int width, const int height, const uint8_t fill, const int gapRows = 0) {
        info = RGYFrameInfo(width, height, csp, RGY_CSP_BIT_DEPTH[csp], RGY_PICSTRUCT_FRAME, RGY_MEM_TYPE_CPU);
        layout = getLayout(csp, width, height);
        size_t size = HOST_GUARD_BYTES * 2;
        for (int i = 0; i < layout.planes; i++) {
            info.pitch[i] = ALIGN(layout.rowBytes[i] + 64, 64);
            size += (size_t)info.pitch[i] * (layout.height[i] + gapRows);
        }
        buf.reset((uint8_t *)_aligned_malloc(size, 64));
        if (!buf) return false;
        bufSize = size;
        memset(buf.get(), fill, size);
        size_t offset = HOST_GUARD_BYTES;
        for (int i = 0; i < layout.planes; i++) {
            info.ptr[i] = buf.get() + offset;
            offset += (size_t)info.pitch[i] * (layout.height[i] + gapRows);
        }
        return true;
    }
    // 番兵で埋めて確保した出力について、有効な行幅の外が書き換えられていないかを調べる。
    bool checkGuard(tstring& mes) const {
        std::vector<std::pair<size_t, size_t>> valid; // 有効領域の[開始,終了)。面の順なのでアドレス順
        for (int i = 0; i < layout.planes; i++) {
            for (int y = 0; y < layout.height[i]; y++) {
                const size_t start = (size_t)(info.ptr[i] - buf.get()) + (size_t)y * info.pitch[i];
                valid.push_back({ start, start + layout.rowBytes[i] });
            }
        }
        valid.push_back({ bufSize, bufSize });
        size_t pos = 0;
        for (const auto& range : valid) {
            for (; pos < range.first; pos++) {
                if (buf.get()[pos] == GUARD_VALUE) continue;
                int plane = -1;
                for (int i = 0; i < layout.planes; i++) {
                    if (buf.get() + pos >= info.ptr[i]) plane = i;
                }
                if (plane < 0) {
                    mes += strsprintf(_T(" [先頭面の手前 %lldバイト]"), (long long)(HOST_GUARD_BYTES - pos));
                } else {
                    const size_t offset = buf.get() + pos - info.ptr[plane];
                    mes += strsprintf(_T(" [面%d 行%lld 行内%lld (行幅%d pitch%d 高さ%d)]"), plane, (long long)(offset / info.pitch[plane]),
                        (long long)(offset % info.pitch[plane]), layout.rowBytes[plane], info.pitch[plane], layout.height[plane]);
                }
                return false;
            }
            pos = std::max(pos, range.second);
        }
        return true;
    }
    uint32_t read(const Component& c, const int x, const int y) const {
        const uint8_t *ptr = info.ptr[c.plane] + (size_t)y * info.pitch[c.plane] + (size_t)x * c.step + c.offset;
        uint32_t value = 0;
        memcpy(&value, ptr, c.bytes);
        return value;
    }
    void write(const Component& c, const int x, const int y, const uint32_t value) {
        uint8_t *ptr = info.ptr[c.plane] + (size_t)y * info.pitch[c.plane] + (size_t)x * c.step + c.offset;
        memcpy(ptr, &value, c.bytes);
    }
};

static uint32_t bitMask(const int bits) {
    return bits >= 32 ? 0xffffffffu : (1u << bits) - 1;
}

// 固定シードで再現可能な入力を作る。乱数だけでは補間差が丸め差と区別しにくいので、
// 境界値と滑らかなグラデーションの領域を混ぜる。cropされる領域にも同様に値を入れる。
static void fillInput(HostFrame& frame) {
    uint32_t seed = 0x64327u;
    const auto random = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 12;
    };
    for (int ic = 0; ic < (int)frame.layout.comps.size(); ic++) {
        const auto& c = frame.layout.comps[ic];
        const uint32_t maxVal = bitMask(c.bits);
        const uint32_t mid = (maxVal + 1) >> 1;
        const uint32_t edges[] = { 0, maxVal, mid - 1, mid, std::min(mid + 1, maxVal) };
        for (int y = 0; y < c.height; y++) {
            for (int x = 0; x < c.width; x++) {
                uint32_t v = 0;
                switch ((x / 48 + y / 24) % 3) {
                case 0:  v = random() & maxVal; break;
                case 1:  v = edges[random() % _countof(edges)]; break;
                default: v = (uint32_t)(x * 2 + y * 3 + ic * 37) & maxVal; break;
                }
                // bit fieldは同じ32bit語に順に重ねるので、最初の成分で語全体を初期化する。
                const uint32_t prev = c.shift == 0 || c.bytes < 4 ? 0 : frame.read(c, x, y) & ~(maxVal << c.shift);
                frame.write(c, x, y, prev | (v << c.shift));
            }
        }
    }
}

// 値が大きいほど重い分類。ペアの代表値には最も重いものを使う。
enum class Result { OK, UNSUP_GPU, UNSUP_CPU, PADBIT, DIFF1, NG, ERR, COUNT };
static const TCHAR *RESULT_NAMES[] = { _T("OK"), _T("UNSUP-GPU"), _T("UNSUP-CPU"), _T("PADBIT"), _T("DIFF1"), _T("NG"), _T("ERR") };
using Counts = std::array<int, (size_t)Result::COUNT>;

// 出力の有効領域だけを成分ごとに比較する。差は有効ビットの単位で求め、
// それ以外のビットの差はPADBITとして区別する。
static Result compareFrames(const HostFrame& expect, const HostFrame& actual, const bool srcHasAlpha, tstring& mes) {
    Result result = Result::OK;
    // 全行が一致する場合は成分ごとの比較を省く(網羅の大半を占める)。
    bool same = true;
    for (int i = 0; same && i < expect.layout.planes; i++) {
        for (int y = 0; same && y < expect.layout.height[i]; y++) {
            same = memcmp(expect.info.ptr[i] + (size_t)y * expect.info.pitch[i],
                actual.info.ptr[i] + (size_t)y * actual.info.pitch[i], expect.layout.rowBytes[i]) == 0;
        }
    }
    if (same) return result;
    for (const auto& c : expect.layout.comps) {
        const bool unused = c.unused || (c.packedAlpha && !srcHasAlpha);
        const uint32_t mask = bitMask(c.bits);
        const uint32_t padMask = (bitMask(c.padBits) << c.padShift) & ~(unused ? 0u : mask << c.shift);
        int64_t count = 0, padCount = 0;
        uint32_t maxDiff = 0, firstExpect = 0, firstActual = 0, padExpect = 0, padActual = 0;
        int firstX = 0, firstY = 0, padX = 0, padY = 0;
        for (int y = 0; y < c.height; y++) {
            for (int x = 0; x < c.width; x++) {
                const uint32_t rawExpect = expect.read(c, x, y);
                const uint32_t rawActual = actual.read(c, x, y);
                if ((rawExpect ^ rawActual) & padMask) {
                    if (padCount++ == 0) {
                        padX = x; padY = y; padExpect = rawExpect & padMask; padActual = rawActual & padMask;
                    }
                }
                const uint32_t e = (rawExpect >> c.shift) & mask;
                const uint32_t a = (rawActual >> c.shift) & mask;
                if (unused || e == a) continue;
                if (count++ == 0) {
                    firstX = x; firstY = y; firstExpect = e; firstActual = a;
                }
                maxDiff = std::max(maxDiff, e > a ? e - a : a - e);
            }
        }
        if (count > 0) {
            mes += strsprintf(_T(" [%s 不一致=%lld 最大差=%u 最初=(%d,%d) 期待=%u 実際=%u]"),
                c.name, (long long)count, maxDiff, firstX, firstY, firstExpect, firstActual);
            result = std::max(result, maxDiff <= 1 ? Result::DIFF1 : Result::NG);
        }
        if (padCount > 0) {
            mes += strsprintf(_T(" [%s 未使用ビット不一致=%lld 最初=(%d,%d) 期待=0x%x 実際=0x%x]"),
                c.name, (long long)padCount, padX, padY, padExpect, padActual);
            result = std::max(result, Result::PADBIT);
        }
    }
    return result;
}

// 転送はcopyFrameを使わず、面ごとのバイト幅を指定して直接行う。
// copyFrameは行幅を画素数×成分バイト数で求めるため、packed形式では行の一部しか転送できない。
static RGY_ERR transferFrame(RGYOpenCLQueue& queue, const RGYFrameInfo& dev, HostFrame& host, const bool upload) {
    const size_t origin[3] = { 0, 0, 0 };
    for (int i = 0; i < host.layout.planes; i++) {
        const size_t region[3] = { (size_t)host.layout.rowBytes[i], (size_t)host.layout.height[i], 1 };
        const auto err = upload
            ? clEnqueueWriteBufferRect(queue.get(), (cl_mem)dev.ptr[i], CL_TRUE, origin, origin, region,
                dev.pitch[i], 0, host.info.pitch[i], 0, host.info.ptr[i], 0, nullptr, nullptr)
            : clEnqueueReadBufferRect(queue.get(), (cl_mem)dev.ptr[i], CL_TRUE, origin, origin, region,
                dev.pitch[i], 0, host.info.pitch[i], 0, host.info.ptr[i], 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            return err_cl_to_rgy(err);
        }
    }
    return err_cl_to_rgy(clFinish(queue.get()));
}

struct Size {
    int width, height;
};

// GPU側の入力と出力のメモリ種別。imageはQSVのinteropと同じ正規化image。
enum class MemMode { BUF_BUF, IMG_BUF, BUF_IMG, IMG_IMG, COUNT };
static const TCHAR *MEM_NAMES[] = { _T("buf>buf"), _T("img>buf"), _T("buf>img"), _T("img>img") };
static bool imageInput(const MemMode mem) { return mem == MemMode::IMG_BUF || mem == MemMode::IMG_IMG; }
static bool imageOutput(const MemMode mem) { return mem == MemMode::BUF_IMG || mem == MemMode::IMG_IMG; }

struct ConvCase {
    RGY_CSP from, to;
    Size size;
    sInputCrop crop;
    int interlace;
    MemMode mem;
};

struct Options {
    RGY_CSP from = RGY_CSP_NA, to = RGY_CSP_NA;
    Size size = { 0, 0 };
    bool useCrop = false;
    sInputCrop crop = initCrop();
    tstring mem;       // 未指定の場合はlevelごとの組み合わせを使う
    tstring interlace; // 同上
    bool unevenPitch = false; // GPU側の面ごとにpitchを変える
    RGY_SIMD simd = RGY_SIMD::SIMD_ALL;
    bool full = false; // 全解像度×全cropを回す
    bool verbose = false;
};

// RGY_CSP_NAMES("yv12(10bit)"等)に加え、enum名の後ろ("YV12_10","VUYA_16"等)も受け付ける。
static RGY_CSP parseCsp(const tstring& name) {
    const auto normalize = [](const tstring& str) {
        tstring out = tolowercase(str);
        for (const auto& [from, to] : { std::make_pair(_T("vuya"), _T("ayuv444")), std::make_pair(_T("("), _T("_")),
                                        std::make_pair(_T("bit)"), _T("")), std::make_pair(_T("_09"), _T("_9")) }) {
            out = str_replace(out, from, to);
        }
        return out;
    };
    for (int i = RGY_CSP_NA + 1; i < RGY_CSP_COUNT; i++) {
        if (normalize(name) == normalize(RGY_CSP_NAMES[i])) return (RGY_CSP)i;
    }
    return RGY_CSP_NA;
}

static bool parseOptions(const tstring& options, Options& prm) {
    for (size_t pos = 0; pos < options.size();) {
        const auto end = options.find(_T(','), pos);
        const auto opt = options.substr(pos, end == tstring::npos ? tstring::npos : end - pos);
        const auto eq = opt.find(_T('='));
        const auto key = opt.substr(0, eq);
        const auto value = eq == tstring::npos ? tstring() : opt.substr(eq + 1);
        bool valid = false;
        int parsed = 0; // %nで末尾まで読めたことを確認する
        if (key == _T("from")) {
            valid = (prm.from = parseCsp(value)) != RGY_CSP_NA;
        } else if (key == _T("to")) {
            valid = (prm.to = parseCsp(value)) != RGY_CSP_NA;
        } else if (key == _T("size")) {
            valid = _stscanf_s(value.c_str(), _T("%dx%d%n"), &prm.size.width, &prm.size.height, &parsed) == 2
                && parsed == (int)value.length() && prm.size.width > 0 && prm.size.height > 0;
        } else if (key == _T("crop")) {
            auto& e = prm.crop.e;
            valid = prm.useCrop = _stscanf_s(value.c_str(), _T("%d:%d:%d:%d%n"), &e.left, &e.up, &e.right, &e.bottom, &parsed) == 4
                && parsed == (int)value.length() && e.left >= 0 && e.up >= 0 && e.right >= 0 && e.bottom >= 0;
        } else if (key == _T("mem")) {
            prm.mem = value;
            valid = value == _T("buffer") || value == _T("image") || value == _T("all");
        } else if (key == _T("interlace")) {
            prm.interlace = value;
            valid = value == _T("0") || value == _T("1") || value == _T("all");
        } else if (key == _T("pitch")) {
            valid = value == _T("default") || value == _T("uneven");
            prm.unevenPitch = value == _T("uneven");
        } else if (key == _T("level")) {
            valid = value == _T("default") || value == _T("full");
            prm.full = value == _T("full");
        } else if (key == _T("simd")) {
            valid = value == _T("none");
            prm.simd = RGY_SIMD::NONE;
        } else if (key == _T("verbose")) {
            valid = value == _T("0") || value == _T("1");
            prm.verbose = value == _T("1");
        }
        if (!valid) {
            _ftprintf(stderr, _T("無効な検査条件 %s\n"), opt.c_str());
            return false;
        }
        if (end == tstring::npos) break;
        pos = end + 1;
    }
    return true;
}

// 420/422の面は偶数サイズのみ扱う。インタレの420は各フィールドの色差行が必要なので高さは4の倍数とする。
static bool sizeValid(const RGY_CSP csp, const Size& size, const int interlace = 0) {
    const auto chroma = RGY_CSP_CHROMA_FORMAT[csp];
    if (chroma == RGY_CHROMAFMT_YUV420) return (size.width & 1) == 0 && size.height % (interlace ? 4 : 2) == 0;
    if (chroma == RGY_CHROMAFMT_YUV422) return (size.width & 1) == 0;
    return true;
}

// 出力バッファを番兵で埋め、有効な高さより後ろにGUARD_ROWS行の番兵を置いて作り直す。
// unevenの場合は面ごとにpitchも変える。解放はRGYCLFrameのデストラクタが行う。
static bool makeGuardedBuffer(const RGYOpenCLContext& cl, RGYOpenCLQueue& queue, RGYCLFrame& frame, const bool uneven) {
    for (int i = 0; i < RGY_CSP_PLANES[frame.frame.csp]; i++) {
        const int pitch = frame.frame.pitch[i] + (uneven ? 256 * i : 0);
        const size_t size = (size_t)pitch * (getPlane(&frame.frame, (RGY_PLANE)i).height + GUARD_ROWS);
        cl_int err = CL_SUCCESS;
        cl_mem mem = clCreateBuffer(cl.context(), CL_MEM_READ_WRITE, size, nullptr, &err);
        if (err != CL_SUCCESS) return false;
        clReleaseMemObject((cl_mem)frame.frame.ptr[i]);
        frame.frame.ptr[i] = (uint8_t *)mem;
        frame.frame.pitch[i] = pitch;
        if (clEnqueueFillBuffer(queue.get(), mem, &GUARD_VALUE, 1, 0, size, 0, nullptr, nullptr) != CL_SUCCESS) return false;
    }
    return clFinish(queue.get()) == CL_SUCCESS;
}

// 有効な高さより後ろの番兵が残っているかを調べる。pitch内の余白はGPUが書いてよいので対象にしない。
static RGY_ERR checkGpuGuard(RGYOpenCLQueue& queue, const RGYFrameInfo& dev, bool& ok, tstring& mes) {
    ok = true;
    for (int i = 0; i < RGY_CSP_PLANES[dev.csp]; i++) {
        const int height = getPlane(&dev, (RGY_PLANE)i).height;
        std::vector<uint8_t> tail((size_t)dev.pitch[i] * GUARD_ROWS);
        const auto err = clEnqueueReadBuffer(queue.get(), (cl_mem)dev.ptr[i], CL_TRUE, (size_t)dev.pitch[i] * height, tail.size(), tail.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) return err_cl_to_rgy(err);
        const auto it = std::find_if(tail.begin(), tail.end(), [](const uint8_t v) { return v != GUARD_VALUE; });
        if (it != tail.end()) {
            const size_t offset = it - tail.begin();
            mes += strsprintf(_T(" [面%d 行%lld 行内%lld (pitch%d 高さ%d)]"), i, (long long)(height + offset / dev.pitch[i]),
                (long long)(offset % dev.pitch[i]), dev.pitch[i], height);
            ok = false;
        }
    }
    return RGY_ERR_NONE;
}

// 面のpitchを取り違えるカーネルを検出するため、第2面以降のバッファをpitchの異なるものに作り直す。
// 解放はRGYCLFrameのデストラクタが行う。
static bool makePitchUneven(const RGYOpenCLContext& cl, RGYCLFrame& frame) {
    for (int i = 1; i < RGY_CSP_PLANES[frame.frame.csp]; i++) {
        const int pitch = frame.frame.pitch[i] + 256 * i;
        cl_int err = CL_SUCCESS;
        cl_mem mem = clCreateBuffer(cl.context(), CL_MEM_READ_WRITE, (size_t)pitch * getPlane(&frame.frame, (RGY_PLANE)i).height, nullptr, &err);
        if (err != CL_SUCCESS) return false;
        clReleaseMemObject((cl_mem)frame.frame.ptr[i]);
        frame.frame.ptr[i] = (uint8_t *)mem;
        frame.frame.pitch[i] = pitch;
    }
    return true;
}

// imageで比較できる形式。NV12/P010以外のUV interleaved形式は、copyFrameがimageの色差面を扱えないため対象外。
static bool imageSupported(const RGY_CSP csp) {
    if (isPacked(csp) || csp == RGY_CSP_YUY2 || csp == RGY_CSP_UYVY || csp == RGY_CSP_Y210 || csp == RGY_CSP_Y216) return false;
    return !isSemiPlanar(csp) || csp == RGY_CSP_NV12 || csp == RGY_CSP_P010;
}

// bufferと同じ構成の正規化imageを作る(bufferとは別のメモリ)。
// NV12/P010の色差面は、interop(D3D11/VAのsurface)と同じ「UVの2ch・幅半分」とする。
static std::unique_ptr<RGYCLFrame> createImage(RGYOpenCLContext& cl, const RGYFrameInfo& buffer) {
    RGYFrameInfo image = buffer;
    image.mem_type = RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED;
    for (int i = 0; i < RGY_MAX_PLANES; i++) image.ptr[i] = nullptr;
    auto frame = std::make_unique<RGYCLFrame>(image, CL_MEM_READ_WRITE);
    for (int i = 0; i < RGY_CSP_PLANES[buffer.csp]; i++) {
        const auto plane = getPlane(&buffer, (RGY_PLANE)i);
        const bool interleaved = i == 1 && isSemiPlanar(buffer.csp);
        cl_mem mem = nullptr;
        if (cl.createImageFromPlane(mem, nullptr, RGY_CSP_BIT_DEPTH[buffer.csp], interleaved ? CL_RG : CL_R, true, 0,
            interleaved ? plane.width / 2 : plane.width, plane.height, CL_MEM_READ_WRITE) != RGY_ERR_NONE) {
            return nullptr;
        }
        frame->frame.ptr[i] = (uint8_t *)mem;
    }
    return frame;
}

// bufferとimageの間のコピー。行幅はcopyFrameが扱う。
static RGY_ERR copyDevFrame(RGYOpenCLContext& cl, RGYFrameInfo& dst, const RGYFrameInfo& src) {
    const auto err = cl.copyFrame(&dst, &src);
    return err != RGY_ERR_NONE ? err : err_cl_to_rgy(clFinish(cl.queue().get()));
}

class CropCspSelftest {
public:
    CropCspSelftest(const Options& prm) : m_prm(prm), m_log(std::make_shared<RGYLog>(nullptr, RGY_LOG_WARN)),
        // 未対応の組み合わせはフィルタがエラーを出力するので、分類結果と重複しないようverbose時だけ表示する。
        m_filterLog(std::make_shared<RGYLog>(nullptr, prm.verbose ? RGY_LOG_WARN : RGY_LOG_QUIET)), m_cl() {};

    // 各エンコーダの通常パイプラインのinteropなし経路と同じplatformを選んでcontextを作る。
    bool initOpenCL() {
        RGYOpenCL cl(m_log);
#if ENCODER_QSV
        auto platforms = cl.getPlatforms("Intel");
#elif ENCODER_VCEENC
        auto platforms = cl.getPlatforms("AMD");
#else
        auto platforms = cl.getPlatforms(); // rkmppencはベンダを絞らない。
#endif
        for (auto& platform : platforms) {
            if (platform->createDeviceList(CL_DEVICE_TYPE_GPU) != CL_SUCCESS || platform->devs().size() == 0) continue;
            platform->setDev(platform->devs()[0]);
            auto context = std::make_shared<RGYOpenCLContext>(platform, 0, m_log);
            if (context->createContext(0) != CL_SUCCESS) return false;
            m_cl = context;
            _ftprintf(stderr, _T("OpenCLデバイス: %s\n"), char_to_tstring(platform->dev(0).info().name).c_str());
            return true;
        }
        return false;
    }

    // 同一csp・crop無のH2D→D2Hが入力と一致することを確認し、転送経路の問題を比較結果から切り離す。
    Result roundTrip(const RGY_CSP csp, const Size& size, const bool image) {
        HostFrame input, output;
        tstring mes;
        Result result = Result::ERR;
        if (!input.alloc(csp, size.width, size.height, 0xa5) || !output.alloc(csp, size.width, size.height, 0xcd)) {
            mes = _T(" CPUメモリの確保に失敗");
        } else {
            fillInput(input);
            auto dev = m_cl->createFrameBuffer(size.width, size.height, csp, RGY_CSP_BIT_DEPTH[csp]);
            RGY_ERR err = dev ? RGY_ERR_NONE : RGY_ERR_MEMORY_ALLOC;
            if (err == RGY_ERR_NONE) err = transferFrame(m_cl->queue(), dev->frame, input, true);
            if (image && err == RGY_ERR_NONE) {
                // buffer→image→別のbufferの経路が値を変えないことを確認する。
                auto img = createImage(*m_cl, dev->frame);
                auto back = m_cl->createFrameBuffer(size.width, size.height, csp, RGY_CSP_BIT_DEPTH[csp]);
                err = img && back ? copyDevFrame(*m_cl, img->frame, dev->frame) : RGY_ERR_MEMORY_ALLOC;
                if (err == RGY_ERR_NONE) err = copyDevFrame(*m_cl, back->frame, img->frame);
                if (err == RGY_ERR_NONE) err = transferFrame(m_cl->queue(), back->frame, output, false);
            } else if (err == RGY_ERR_NONE) {
                err = transferFrame(m_cl->queue(), dev->frame, output, false);
            }
            if (err != RGY_ERR_NONE) {
                mes = strsprintf(_T(" %s"), get_err_mes(err));
            } else {
                result = compareFrames(input, output, true, mes);
            }
        }
        report(result, strsprintf(_T("往復%s %s %dx%d"), image ? _T("(image)") : _T(""), RGY_CSP_NAMES[csp], size.width, size.height), mes);
        return result;
    }

    Result compare(const ConvCase& c) {
        tstring mes, overrunCpu, overrunGpu;
        const auto result = compareRun(c, mes, overrunCpu, overrunGpu);
        const auto& e = c.crop.e;
        const auto name = strsprintf(_T("比較 %s -> %s %dx%d crop=%d:%d:%d:%d mem=%s interlace=%d"), RGY_CSP_NAMES[c.from], RGY_CSP_NAMES[c.to],
            c.size.width, c.size.height, e.left, e.up, e.right, e.bottom, MEM_NAMES[(int)c.mem], c.interlace);
        // 網羅数が多いので、同じペア・同じ分類の詳細は最初の数件だけ表示する。
        const int shown = m_shown[{ c.from, c.to, result, c.mem, c.interlace }]++;
        if (m_prm.verbose || shown < 3) {
            report(result, name, mes);
        }
        if (!overrunCpu.empty()) {
            if (m_prm.verbose || m_shownOverrun[{ c.from, c.to, 0 }]++ < 3) {
                _ftprintf(stderr, _T("OVERRUN-CPU %s%s\n"), name.c_str(), overrunCpu.c_str());
            }
            m_overrunCpu++;
        }
        if (!overrunGpu.empty()) {
            if (m_prm.verbose || m_shownOverrun[{ c.from, c.to, 1 }]++ < 3) {
                _ftprintf(stderr, _T("OVERRUN-GPU %s%s\n"), name.c_str(), overrunGpu.c_str());
            }
            m_overrunGpu++;
        }
        return result;
    }
    int overrunCpu() const { return m_overrunCpu; }
    int overrunGpu() const { return m_overrunGpu; }

private:
    void report(const Result result, const tstring& name, const tstring& mes) const {
        if (result != Result::OK || m_prm.verbose) {
            _ftprintf(stderr, _T("%-9s %s%s\n"), RESULT_NAMES[(int)result], name.c_str(), mes.c_str());
        }
    }

    // フィルタが明示的に断った場合だけを未対応とする。run_filterはcopyFrameの失敗等をINVALID_PARAMで返すので、
    // 実行段のINVALID_PARAMは実行失敗として扱う。未対応の形式の多くはinitではなく実行段でUNSUPPORTEDになる。
    static Result errorResult(const RGY_ERR err, const bool initStage) {
        return err == RGY_ERR_UNSUPPORTED || (initStage && err == RGY_ERR_INVALID_PARAM) ? Result::UNSUP_GPU : Result::ERR;
    }

    // CPU関数に渡す面の順序を実際の呼び出し元に合わせる。
    // 出力側は各リーダーともRGYFrame::ptrArray(getPlaneの論理順)を渡す。
    // GBR系の入力元はrgy_input_avcodec.cppだけで、AVFrame::dataのG,B,R順をそのまま渡す。
    // GBR系の出力(GBR→GBR等)は面を順にコピーするだけの関数なので、出力側も同じ順にする。
    static void planePointers(const HostFrame& frame, void *ptr[RGY_MAX_PLANES], const bool gbrOrder) {
        for (int i = 0; i < RGY_MAX_PLANES; i++) {
            ptr[i] = getPlane(&frame.info, (RGY_PLANE)i).ptr[0];
        }
        if (gbrOrder) {
            void *r = ptr[0];
            ptr[0] = ptr[1];
            ptr[1] = ptr[2];
            ptr[2] = r;
        }
    }

    // 同じ入力形式・解像度のケースが続く間は、生成した入力と転送済みのGPUバッファを使い回す。
    RGY_ERR prepareInput(const RGY_CSP csp, const Size& size, tstring& mes) {
        if (m_dev && m_input.info.csp == csp && m_input.info.width == size.width && m_input.info.height == size.height) {
            return RGY_ERR_NONE;
        }
        m_devImg.reset();
        m_dev.reset();
        if (!m_input.alloc(csp, size.width, size.height, 0xa5)) {
            mes = _T(" CPUメモリの確保に失敗");
            return RGY_ERR_MEMORY_ALLOC;
        }
        fillInput(m_input);
        auto dev = m_cl->createFrameBuffer(size.width, size.height, csp, RGY_CSP_BIT_DEPTH[csp]);
        if (!dev) {
            mes = _T(" GPUバッファの確保に失敗");
            return RGY_ERR_MEMORY_ALLOC;
        }
        // createFrameBufferは一部の形式(NV24の色差面)の行幅を確保できないので、転送せずに未対応とする。
        for (int i = 0; i < m_input.layout.planes; i++) {
            if (dev->frame.pitch[i] < m_input.layout.rowBytes[i]) {
                mes = _T(" createFrameBufferが入力の行幅を確保できない");
                return RGY_ERR_UNSUPPORTED;
            }
        }
        if (m_prm.unevenPitch && !makePitchUneven(*m_cl, *dev)) {
            mes = _T(" GPUバッファの確保に失敗");
            return RGY_ERR_MEMORY_ALLOC;
        }
        const auto err = transferFrame(m_cl->queue(), dev->frame, m_input, true);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" H2D: %s"), get_err_mes(err));
            return err;
        }
        m_dev = std::move(dev);
        return RGY_ERR_NONE;
    }

    Result compareRun(const ConvCase& c, tstring& mes, tstring& overrunCpu, tstring& overrunGpu) {
        const auto conv = get_convert_csp_func(c.from, c.to, false, m_prm.simd);
        if (!conv || !conv->func[c.interlace]) return Result::UNSUP_CPU;

        // imageはpacked形式に対応していない。
        if ((imageInput(c.mem) && !imageSupported(c.from)) || (imageOutput(c.mem) && !imageSupported(c.to))) {
            mes = _T(" imageで比較できない形式");
            return Result::UNSUP_GPU;
        }

        const int outWidth = c.size.width - c.crop.e.left - c.crop.e.right;
        const int outHeight = c.size.height - c.crop.e.up - c.crop.e.bottom;
        const auto inputErr = prepareInput(c.from, c.size, mes);
        if (inputErr != RGY_ERR_NONE) {
            return inputErr == RGY_ERR_UNSUPPORTED ? Result::UNSUP_GPU : Result::ERR;
        }
        const HostFrame& input = m_input;
        // packed 4:2:2を入力とする関数はdst[1]を使わないので、面を詰めて確保する。
        const int gapRows = c.from == RGY_CSP_YUY2 || c.from == RGY_CSP_UYVY ? 0 : GUARD_ROWS;
        HostFrame cpuOut, gpuOut;
        if (!cpuOut.alloc(c.to, outWidth, outHeight, GUARD_VALUE, gapRows)
            || !gpuOut.alloc(c.to, outWidth, outHeight, GUARD_VALUE)) {
            mes = _T(" CPUメモリの確保に失敗");
            return Result::ERR;
        }

        // CPU側はスレッド分割せずに直接呼ぶ(分割の正しさは--check-cspで検査する)。
        void *dst[RGY_MAX_PLANES] = {};
        void *src[RGY_MAX_PLANES] = {};
        planePointers(input, src, isGBR(c.from));
        planePointers(cpuOut, dst, isGBR(c.to));
        int crop[4] = { c.crop.e.left, c.crop.e.up, c.crop.e.right, c.crop.e.bottom };
        conv->func[c.interlace](dst, (const void **)src, c.size.width,
            input.info.pitch[0], getPlane(&input.info, RGY_PLANE_C).pitch[0],
            cpuOut.info.pitch[0], getPlane(&cpuOut.info, RGY_PLANE_C).pitch[0],
            c.size.height, outHeight, 0, 1, crop);
        // パイプラインのRGYConvertCSP::runと同じ条件・面のオフセットでアルファを写す。
        if (const auto alpha = get_copy_alpha_func(c.from, c.to); alpha) {
            const int dstPlaneOffset = RGY_CSP_PLANES[c.to] - 1;
            const int srcPlaneOffset = RGY_CSP_PLANES[c.from] - 1;
            alpha(dst + dstPlaneOffset, (const void **)src + srcPlaneOffset, c.size.width,
                input.info.pitch[0], getPlane(&input.info, RGY_PLANE_C).pitch[0],
                cpuOut.info.pitch[0], getPlane(&cpuOut.info, RGY_PLANE_C).pitch[0],
                c.size.height, outHeight, 0, 1, crop);
        }
        cpuOut.checkGuard(overrunCpu);

        auto dstCheck = m_cl->createFrameBuffer(outWidth, outHeight, c.to, RGY_CSP_BIT_DEPTH[c.to]);
        if (!dstCheck) {
            mes = _T(" GPUバッファの確保に失敗");
            return Result::ERR;
        }
        for (int i = 0; i < gpuOut.layout.planes; i++) {
            if (dstCheck->frame.pitch[i] < gpuOut.layout.rowBytes[i]) {
                mes = _T(" createFrameBufferが出力の行幅を確保できない");
                return Result::UNSUP_GPU;
            }
        }
        if (!makeGuardedBuffer(*m_cl, m_cl->queue(), *dstCheck, m_prm.unevenPitch)) {
            mes = _T(" GPUバッファの確保に失敗");
            return Result::ERR;
        }

        if (imageInput(c.mem) && !m_devImg) {
            auto image = createImage(*m_cl, m_dev->frame);
            if (!image || copyDevFrame(*m_cl, image->frame, m_dev->frame) != RGY_ERR_NONE) {
                mes = _T(" 入力imageの作成に失敗");
                return Result::ERR;
            }
            m_devImg = std::move(image);
        }
        RGYFrameInfo& srcFrame = imageInput(c.mem) ? m_devImg->frame : m_dev->frame;
        srcFrame.picstruct = c.interlace ? RGY_PICSTRUCT_FRAME_TFF : RGY_PICSTRUCT_FRAME;
        std::unique_ptr<RGYCLFrame> dstImage;
        if (imageOutput(c.mem)) {
            dstImage = createImage(*m_cl, dstCheck->frame);
            // 書き残しを検出できるよう、番兵で埋めたbufferの内容を写しておく。
            if (!dstImage || copyDevFrame(*m_cl, dstImage->frame, dstCheck->frame) != RGY_ERR_NONE) {
                mes = _T(" 出力imageの作成に失敗");
                return Result::ERR;
            }
        }
        RGYFrameInfo *dstFrame = dstImage ? &dstImage->frame : &dstCheck->frame;

        RGYFilterCspCrop filter(m_cl);
        auto param = std::make_shared<RGYFilterParamCrop>();
        param->frameIn = srcFrame;
        param->frameOut = srcFrame;
        param->frameOut.mem_type = dstFrame->mem_type;
        param->frameOut.csp = c.to;
        param->frameOut.bitdepth = RGY_CSP_BIT_DEPTH[c.to];
        param->crop = c.crop;
        param->bOutOverwrite = false;
        auto err = filter.init(param, m_filterLog);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" init: %s"), get_err_mes(err));
            return errorResult(err, true);
        }
        // 範囲外への書き込みを調べるため、フィルタ内部のバッファではなく番兵付きのバッファへ出力させる。
        RGYFrameInfo *outputs[1] = { dstFrame };
        int outputNum = 0;
        err = filter.filter(&srcFrame, outputs, &outputNum, m_cl->queue());
        if (err != RGY_ERR_NONE) {
            m_cl->queue().finish(); // 途中まで投入されたカーネルの完了を待ってからバッファを解放する
            mes = strsprintf(_T(" filter: %s"), get_err_mes(err));
            return errorResult(err, false);
        }
        if (outputNum != 1 || !outputs[0] || outputs[0]->width != outWidth || outputs[0]->height != outHeight || outputs[0]->csp != c.to) {
            mes = _T(" フィルタの出力仕様が想定と異なる");
            return Result::ERR;
        }
        if (dstImage) {
            err = copyDevFrame(*m_cl, dstCheck->frame, dstImage->frame);
            if (err == RGY_ERR_NONE) err = transferFrame(m_cl->queue(), dstCheck->frame, gpuOut, false);
        } else {
            err = transferFrame(m_cl->queue(), *outputs[0], gpuOut, false);
        }
        bool guardOk = true;
        if (err == RGY_ERR_NONE) err = checkGpuGuard(m_cl->queue(), dstCheck->frame, guardOk, overrunGpu);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" D2H: %s"), get_err_mes(err));
            return Result::ERR;
        }
        const bool srcHasAlpha = rgy_csp_has_alpha(c.from)
            || (RGY_CSP_CHROMA_FORMAT[c.from] == RGY_CHROMAFMT_RGB_PACKED && !isPackedRGB24(c.from));
        const auto result = compareFrames(cpuOut, gpuOut, srcHasAlpha, mes);
        if (result != Result::OK || m_prm.verbose) {
            mes = strsprintf(_T(" (CPU=%s)"), get_simd_str(conv->simd)) + mes;
        }
        return result;
    }

    Options m_prm;
    std::shared_ptr<RGYLog> m_log;
    std::shared_ptr<RGYLog> m_filterLog;
    std::shared_ptr<RGYOpenCLContext> m_cl;
    HostFrame m_input;                 // 直前のケースの入力
    std::unique_ptr<RGYCLFrame> m_dev; // m_inputを転送済みのGPUバッファ(m_clより先に解放されるよう後に宣言する)
    std::unique_ptr<RGYCLFrame> m_devImg; // m_devと同じ内容のimage(必要になったときに作る)
    std::map<std::tuple<RGY_CSP, RGY_CSP, Result, MemMode, int>, int> m_shown;
    std::map<std::tuple<RGY_CSP, RGY_CSP, int>, int> m_shownOverrun;
    int m_overrunCpu = 0;
    int m_overrunGpu = 0;
};

static tstring countsStr(const Counts& counts) {
    tstring str;
    for (int i = 0; i < (int)Result::COUNT; i++) {
        str += strsprintf(_T(" %s=%d"), RESULT_NAMES[i], counts[i]);
    }
    return str;
}

// CPU側(convert_csp)が仕様として扱えるcropか。YUV420/422入力は横が偶数のみ、
// YUV420入力は縦も偶数のみ(インタレ時は4の倍数のみ)。
bool isCropSupportedByCpu(const RGY_CSP csp, const sInputCrop& crop, const int interlace) {
    const auto chroma = RGY_CSP_CHROMA_FORMAT[csp];
    if (chroma != RGY_CHROMAFMT_YUV420 && chroma != RGY_CHROMAFMT_YUV422) return true;
    if (crop.e.left % 2 || crop.e.right % 2) return false;
    if (chroma == RGY_CHROMAFMT_YUV422) return true;
    const int verticalUnit = (interlace) ? 4 : 2;
    return crop.e.up % verticalUnit == 0 && crop.e.bottom % verticalUnit == 0;
}

static sInputCrop makeCrop(const int left, const int up, const int right, const int bottom) {
    auto crop = initCrop();
    crop.e.left = left; crop.e.up = up; crop.e.right = right; crop.e.bottom = bottom;
    return crop;
}

struct Shape {
    Size size;
    sInputCrop crop;
};

// 網羅するcrop。先頭は「なし」。
static const std::vector<sInputCrop>& allCrops() {
    static const std::vector<sInputCrop> crops = {
        makeCrop(0, 0, 0, 0),
        makeCrop(2, 2, 2, 2), makeCrop(8, 4, 8, 4),                                                   // 偶数・対称
        makeCrop(232, 0, 232, 0), makeCrop(0, 2, 0, 6), makeCrop(16, 0, 0, 0), makeCrop(0, 0, 2, 0),  // 非対称
        makeCrop(6, 2, 10, 2),                                                                        // 4の倍数でない偶数
        makeCrop(1, 1, 1, 1), makeCrop(1, 0, 0, 0), makeCrop(0, 1, 0, 1),                             // 奇数
    };
    return crops;
}

// level=fullで使う解像度(4Kは対象ペアを限るので別に扱う)。
static const std::vector<Size>& allSizes() {
    static const std::vector<Size> sizes = {
        { 1920, 1080 }, { 1280, 720 }, { 720, 480 }, { 1440, 1080 },  // 標準
        { 1918, 1078 }, { 1366, 768 }, { 1442, 1082 }, { 722, 482 },  // 2で割れるが4で割れない
        { 1922, 1080 }, { 1886, 1080 }, { 130, 66 },                  // SIMD端数
        { 2, 2 }, { 6, 4 }, { 34, 18 },                               // 極小
        { 1919, 1079 }, { 1, 1 }, { 3, 5 }, { 129, 65 },              // 奇数
    };
    return sizes;
}

// 既定の網羅範囲。全ペアを1分程度で回せるよう、大きい解像度は少数にして、cropの網羅は小さい解像度で行う。
static std::vector<Shape> defaultShapes() {
    const auto& crops = allCrops();
    std::vector<Shape> shapes = {
        { { 1920, 1080 }, crops[0] }, { { 1920, 1080 }, makeCrop(232, 0, 232, 0) },
        { { 1918, 1078 }, crops[0] }, { { 1918, 1078 }, makeCrop(6, 2, 10, 2) },
    };
    for (const auto& size : { Size{ 130, 66 }, Size{ 34, 18 }, Size{ 129, 65 }, Size{ 6, 4 } }) {
        for (const auto& crop : crops) shapes.push_back({ size, crop });
    }
    for (const auto& size : { Size{ 2, 2 }, Size{ 1, 1 }, Size{ 3, 5 } }) {
        shapes.push_back({ size, crops[0] });
    }
    return shapes;
}

// 4Kを回す主要ペア(4:2:0のplanar/semi-planar入力→NV12/P010/YUV444系)。
static bool isMajorPair(const RGY_CSP from, const RGY_CSP to) {
    return RGY_CSP_CHROMA_FORMAT[from] == RGY_CHROMAFMT_YUV420
        && (to == RGY_CSP_NV12 || to == RGY_CSP_P010
            || (RGY_CSP_CHROMA_FORMAT[to] == RGY_CHROMAFMT_YUV444 && !isPacked(to)));
}

// インタレで追加するサイズとcrop。420は高さと上下のcropが4の倍数のものしか使えないため。
static const std::vector<Size>& interlaceSizes() {
    static const std::vector<Size> sizes = { { 130, 68 }, { 34, 20 }, { 18, 8 } };
    return sizes;
}

static const std::vector<sInputCrop>& interlaceCrops() {
    static const std::vector<sInputCrop> crops = { makeCrop(2, 4, 2, 4), makeCrop(0, 4, 0, 8), makeCrop(6, 4, 10, 0) };
    return crops;
}

// 実行する条件の組。interlaceとmemごとに解像度とcropの組を持つ。
struct Pass {
    int interlace;
    MemMode mem;
    std::vector<Shape> shapes;
};

static std::vector<Shape> crossShapes(const std::vector<Size>& sizes, const std::vector<sInputCrop>& crops) {
    std::vector<Shape> shapes;
    for (const auto& size : sizes) {
        for (const auto& crop : crops) shapes.push_back({ size, crop });
    }
    return shapes;
}

// level=fullの条件。progressiveのbufferは解像度とcropの全組み合わせを回す。
// インタレとimageは全組み合わせだと30分近くかかるので、小さい解像度と代表的なcropに絞る(full全体で5分程度)。
static std::vector<Shape> fullShapes(const int interlace, const MemMode mem) {
    const bool image = mem != MemMode::BUF_BUF;
    if (!interlace && !image) return crossShapes(allSizes(), allCrops());
    const auto none = makeCrop(0, 0, 0, 0);
    std::vector<Shape> shapes;
    if (interlace && !image) {
        auto crops = interlaceCrops();
        crops.insert(crops.end(), { none, makeCrop(8, 4, 8, 4), makeCrop(232, 0, 232, 0), makeCrop(16, 0, 0, 0),
            makeCrop(0, 0, 2, 0), makeCrop(1, 1, 1, 1) });
        shapes = crossShapes({ { 130, 68 }, { 34, 20 }, { 18, 8 }, { 6, 4 } }, crops);
        shapes.push_back({ { 1920, 1080 }, none });
        shapes.push_back({ { 1920, 1080 }, makeCrop(232, 0, 232, 0) });
    } else if (interlace) {
        shapes = crossShapes({ { 130, 68 }, { 34, 20 } }, { none, makeCrop(2, 4, 2, 4), makeCrop(6, 4, 10, 0) });
        shapes.push_back({ { 6, 4 }, none });
    } else {
        shapes = crossShapes({ { 130, 66 }, { 34, 18 }, { 6, 4 } },
            { none, makeCrop(2, 2, 2, 2), makeCrop(6, 2, 10, 2), makeCrop(1, 1, 1, 1) });
        shapes.push_back({ { 1920, 1080 }, none });
    }
    return shapes;
}

// 既定で回す条件。buffer・progressiveを中心に、インタレとimageは小さい解像度の部分集合にする。
static std::vector<Shape> defaultShapes(const int interlace, const MemMode mem) {
    const bool image = mem != MemMode::BUF_BUF;
    if (!interlace && !image) return defaultShapes();
    const auto none = makeCrop(0, 0, 0, 0);
    if (interlace && !image) {
        std::vector<Shape> shapes = { { { 1920, 1080 }, none }, { { 6, 4 }, none }, { { 34, 20 }, none }, { { 34, 20 }, makeCrop(2, 4, 2, 4) } };
        for (const auto& crop : interlaceCrops()) shapes.push_back({ { 130, 68 }, crop });
        shapes.push_back({ { 130, 68 }, none });
        shapes.push_back({ { 130, 68 }, makeCrop(1, 1, 1, 1) });
        return shapes;
    }
    if (interlace) {
        return { { { 130, 68 }, none }, { { 130, 68 }, makeCrop(2, 4, 2, 4) } };
    }
    return { { { 1920, 1080 }, none }, { { 130, 66 }, none }, { { 130, 66 }, makeCrop(2, 2, 2, 2) },
        { { 130, 66 }, makeCrop(6, 2, 10, 2) }, { { 130, 66 }, makeCrop(1, 1, 1, 1) } };
}

static int run(const tstring& options) {
    const auto startTime = std::chrono::steady_clock::now();
    Options prm;
    if (!parseOptions(options, prm)) return -1;

    // GPUの入力になりうる形式(F32を除く)。
    static const RGY_CSP gpuCsps[] = {
        RGY_CSP_NV12, RGY_CSP_P010,
        RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16,
        RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16,
        RGY_CSP_VUYA, RGY_CSP_VUYA_16, RGY_CSP_Y410, RGY_CSP_Y416,
        RGY_CSP_RGB, RGY_CSP_RGBA, RGY_CSP_GBR, RGY_CSP_GBRA,
        RGY_CSP_RGB_16, RGY_CSP_RGBA_16, RGY_CSP_GBR_16, RGY_CSP_GBRA_16, RGY_CSP_BGR_16, RGY_CSP_BGRA_16,
        RGY_CSP_RGB32, RGY_CSP_BGR32, RGY_CSP_BGR32R, RGY_CSP_ARGB32, RGY_CSP_ABGR32, RGY_CSP_RBGA32,
    };
    // CPU表の(from,to)をSIMD違いをまとめて列挙する。GPUが扱えない形式も結果に残す。
    std::vector<std::pair<RGY_CSP, RGY_CSP>> pairs;
    size_t listCount = 0;
    const auto list = get_convert_csp_list(listCount);
    for (size_t i = 0; i < listCount; i++) {
        const auto pair = std::make_pair(list[i].csp_from, list[i].csp_to);
        if (!list[i].uv_only && std::find(pairs.begin(), pairs.end(), pair) == pairs.end()) {
            pairs.push_back(pair);
        }
    }
    // size/cropを指定した場合は、指定しない側を一覧すべてと組み合わせる。mem/interlaceの指定は組を絞る。
    std::vector<Pass> passes;
    for (int interlace = 0; interlace < 2; interlace++) {
        if (!prm.interlace.empty() && prm.interlace != _T("all") && prm.interlace != (interlace ? _T("1") : _T("0"))) continue;
        for (int imem = 0; imem < (int)MemMode::COUNT; imem++) {
            const auto mem = (MemMode)imem;
            if (!prm.mem.empty() && prm.mem != _T("all") && (prm.mem == _T("image")) != (mem != MemMode::BUF_BUF)) continue;
            Pass pass = { interlace, mem, {} };
            if (prm.size.width > 0 || prm.useCrop) {
                std::vector<Size> sizes = { prm.size };
                if (prm.size.width == 0) {
                    sizes = allSizes();
                    if (interlace) sizes.insert(sizes.end(), interlaceSizes().begin(), interlaceSizes().end());
                    if (!prm.full) sizes = { { 1920, 1080 }, { 1918, 1078 }, { 130, 66 }, { 130, 68 }, { 34, 18 }, { 34, 20 }, { 129, 65 }, { 2, 2 }, { 6, 4 }, { 1, 1 }, { 3, 5 } };
                }
                auto crops = prm.useCrop ? std::vector<sInputCrop>{ prm.crop } : allCrops();
                if (interlace && !prm.useCrop) crops.insert(crops.end(), interlaceCrops().begin(), interlaceCrops().end());
                for (const auto& size : sizes) {
                    for (const auto& crop : crops) pass.shapes.push_back({ size, crop });
                }
            } else {
                pass.shapes = prm.full ? fullShapes(interlace, mem) : defaultShapes(interlace, mem);
            }
            passes.push_back(std::move(pass));
        }
    }
    std::vector<Shape> shapes4K; // 主要ペアのprogressiveのbufferだけで回す
    if (prm.full && prm.size.width == 0 && !prm.useCrop) {
        for (const auto& crop : { makeCrop(0, 0, 0, 0), makeCrop(2, 2, 2, 2), makeCrop(232, 0, 232, 0) }) {
            shapes4K.push_back({ { 3840, 2160 }, crop });
        }
        for (auto& pass : passes) {
            if (pass.mem == MemMode::BUF_BUF && !pass.interlace) pass.shapes.insert(pass.shapes.end(), shapes4K.begin(), shapes4K.end());
        }
    }

    // 往復検査は(形式,解像度,image経路か)ごとに1回行う。
    struct RoundTrip {
        RGY_CSP csp;
        Size size;
        bool image;
    };
    std::vector<RoundTrip> roundTrips;
    for (const auto csp : gpuCsps) {
        // from/to指定時は、指定された形式の往復だけを行う。
        if ((prm.from != RGY_CSP_NA || prm.to != RGY_CSP_NA) && csp != prm.from && csp != prm.to) continue;
        for (const auto& pass : passes) {
            const bool image = pass.mem != MemMode::BUF_BUF;
            if (image && !imageSupported(csp)) continue;
            for (const auto& shape : pass.shapes) {
                const auto& size = shape.size;
                const bool added = std::any_of(roundTrips.begin(), roundTrips.end(), [&](const auto& r) {
                    return r.csp == csp && r.image == image && r.size.width == size.width && r.size.height == size.height; });
                if (!added && sizeValid(csp, size)) roundTrips.push_back({ csp, size, image });
            }
        }
    }
    std::vector<ConvCase> cases;
    int skipped = 0; // CPU側の仕様外のcropで比較しなかった件数
    for (const auto& pair : pairs) {
        if ((prm.from != RGY_CSP_NA && pair.first != prm.from) || (prm.to != RGY_CSP_NA && pair.second != prm.to)) continue;
        for (const auto& pass : passes) {
            for (const auto& shape : pass.shapes) {
                const auto& size = shape.size;
                const auto& crop = shape.crop;
                if (size.width == 3840 && !isMajorPair(pair.first, pair.second) && prm.size.width == 0) continue;
                const Size out = { size.width - crop.e.left - crop.e.right, size.height - crop.e.up - crop.e.bottom };
                if (out.width <= 0 || out.height <= 0
                    || !sizeValid(pair.first, size, pass.interlace) || !sizeValid(pair.second, out, pass.interlace)) continue;
                if (!isCropSupportedByCpu(pair.first, crop, pass.interlace)) {
                    skipped++;
                    continue;
                }
                cases.push_back({ pair.first, pair.second, size, crop, pass.interlace, pass.mem });
            }
        }
    }
    // 入力の生成と転送を使い回せるよう、入力形式と解像度が同じケースを続けて実行する。
    std::stable_sort(cases.begin(), cases.end(), [](const ConvCase& a, const ConvCase& b) {
        return std::make_tuple(a.from, a.size.width, a.size.height) < std::make_tuple(b.from, b.size.width, b.size.height);
    });
    // 条件の指定で比較対象がなくなった場合は、何も検査せずに成功扱いしない。
    if (cases.empty() && skipped == 0) {
        _ftprintf(stderr, _T("指定条件に該当する比較ケースがありません。\n"));
        return -1;
    }

    CropCspSelftest test(prm);
    if (!test.initOpenCL()) {
        _ftprintf(stderr, _T("GPUのOpenCL初期化に失敗しました。\n"));
        return -1;
    }

    Counts roundCounts = {};
    for (const auto& r : roundTrips) {
        roundCounts[(int)test.roundTrip(r.csp, r.size, r.image)]++;
    }
    _ftprintf(stderr, _T("往復検査 %d件:%s\n"), (int)roundTrips.size(), countsStr(roundCounts).c_str());

    // 集計は(mem, interlace)の組ごとに行う。
    using Group = std::pair<int, int>; // (interlace, mem)
    Counts total = {};
    std::map<Group, Counts> groupCounts;
    std::map<Group, std::map<std::pair<RGY_CSP, RGY_CSP>, Counts>> pairCounts;
    std::vector<std::pair<RGY_CSP, RGY_CSP>> comparedPairs;
    std::map<tstring, int> failedSizes, failedCrops; // 不一致の解像度・crop別の件数
    for (const auto& c : cases) {
        const int result = (int)test.compare(c);
        const Group group = { c.interlace, (int)c.mem };
        const auto pair = std::make_pair(c.from, c.to);
        total[result]++;
        groupCounts[group][result]++;
        pairCounts[group][pair][result]++;
        if (std::find(comparedPairs.begin(), comparedPairs.end(), pair) == comparedPairs.end()) comparedPairs.push_back(pair);
        if (result >= (int)Result::PADBIT) {
            failedSizes[strsprintf(_T("%dx%d"), c.size.width, c.size.height)]++;
            failedCrops[strsprintf(_T("%d:%d:%d:%d"), c.crop.e.left, c.crop.e.up, c.crop.e.right, c.crop.e.bottom)]++;
        }
    }
    for (const auto& [group, counts] : groupCounts) {
        const auto label = strsprintf(_T("mem=%s interlace=%d"), MEM_NAMES[group.second], group.first);
        const auto& byPair = pairCounts[group];
        // 不一致のあるペアは内訳を表示する。
        for (const auto& pair : pairs) {
            const auto it = byPair.find(pair);
            if (it == byPair.end()) continue;
            tstring str;
            bool failedPair = false;
            for (int i = 0; i < (int)Result::COUNT; i++) {
                if (!it->second[i]) continue;
                str += strsprintf(_T(" %s=%d"), RESULT_NAMES[i], it->second[i]);
                failedPair |= i >= (int)Result::PADBIT;
            }
            if (failedPair || prm.verbose) {
                _ftprintf(stderr, _T("  %s -> %s %s:%s\n"), RGY_CSP_NAMES[pair.first], RGY_CSP_NAMES[pair.second], label.c_str(), str.c_str());
            }
        }
        // 各ペアは最も重い分類に1回だけ載せる。
        for (int i = 0; i < (int)Result::COUNT; i++) {
            tstring str;
            int count = 0;
            for (const auto& pair : pairs) {
                const auto it = byPair.find(pair);
                if (it == byPair.end()) continue;
                int worst = 0;
                for (int j = 0; j < (int)Result::COUNT; j++) {
                    if (it->second[j]) worst = j;
                }
                if (worst != i) continue;
                str += strsprintf(_T(" %s>%s"), RGY_CSP_NAMES[pair.first], RGY_CSP_NAMES[pair.second]);
                count++;
            }
            if (i >= (int)Result::PADBIT && count) {
                _ftprintf(stderr, _T("%s %sのペア(%d):%s\n"), label.c_str(), RESULT_NAMES[i], count, str.c_str());
            }
        }
        _ftprintf(stderr, _T("%s 集計:%s\n"), label.c_str(), countsStr(counts).c_str());
    }
    for (const auto& [label, counts] : { std::make_pair(_T("解像度"), &failedSizes), std::make_pair(_T("crop"), &failedCrops) }) {
        if (counts->empty()) continue;
        tstring str;
        for (const auto& [key, count] : *counts) str += strsprintf(_T(" %s=%d"), key.c_str(), count);
        _ftprintf(stderr, _T("不一致の%s別:%s\n"), label, str.c_str());
    }
    _ftprintf(stderr, _T("CPU/GPU比較 %dペア %d件:%s\n"), (int)comparedPairs.size(), (int)cases.size(), countsStr(total).c_str());
    _ftprintf(stderr, _T("範囲外書き込み: CPU=%d件 GPU=%d件\n"), test.overrunCpu(), test.overrunGpu());

    const auto failed = [](const Counts& counts) {
        return counts[(int)Result::PADBIT] + counts[(int)Result::DIFF1] + counts[(int)Result::NG] + counts[(int)Result::ERR];
    };
    // 往復は対象形式がすべて扱える前提。比較の未対応は失敗にしないが、1件も一致確認できなければ失敗とする。
    const bool success = roundCounts[(int)Result::OK] == (int)roundTrips.size() && failed(total) == 0 && (cases.empty() || total[(int)Result::OK] > 0)
        && test.overrunCpu() == 0 && test.overrunGpu() == 0;
    if (skipped) _ftprintf(stderr, _T("仕様上比較しないcropの条件: %d件\n"), skipped);
    _ftprintf(stderr, _T("level=%s 所要時間 %.1f秒\n"), prm.full ? _T("full") : _T("default"),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count());
    _ftprintf(stderr, _T("check-cropcsp: %s\n"), success ? _T("成功") : _T("失敗"));
    return success ? 1 : -1;
}

} // namespace

int rgy_cropcsp_selftest_run(const tstring& options) {
    return run(options);
}

#else //#if ENABLE_OPENCL

int rgy_cropcsp_selftest_run([[maybe_unused]] const tstring& options) {
    _ftprintf(stderr, _T("このビルドはOpenCL無効のため、check-cropcspは未対応です。\n"));
    return -1;
}

#endif //#if ENABLE_OPENCL
