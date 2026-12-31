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
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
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
        for (int i = 0; i < std::min(layout.planes, 3); i++) {
            const auto plane = getPlane(&info, (RGY_PLANE)i);
            const auto p = addPlane((RGY_PLANE)i, plane.width * sample);
            add(p.first, rgb ? rgbNames[i] : yuvNames[i], 0, sample, p.second.width, p.second.height);
        }
        if (layout.planes == 4) {
            // A面は末尾でY面と同じ大きさ。GBRA_16はrgy_csp_alpha_baseに無くgetPlane(RGY_PLANE_A)がnullを返すので直接指定する。
            layout.rowBytes[3] = width * sample;
            layout.height[3] = height;
            add(3, rgb ? rgbNames[3] : yuvNames[3], 0, sample, width, height);
        }
    }
    return layout;
}

struct AlignedDeleter {
    void operator()(uint8_t *ptr) const { _aligned_free(ptr); }
};

// CPUメモリ上のフレーム。pitchは行幅より大きくし、SIMD版の行末アクセス用の余白を持たせる。
// 面は1つの領域に隙間なく並べる。convert_cspの一部(UYVY→NV12等)はdst[1]を使わず、
// Y面の直後(pitch×高さの位置)に色差面があるものとして書き込むため。
struct HostFrame {
    RGYFrameInfo info;
    Layout layout;
    std::unique_ptr<uint8_t, AlignedDeleter> buf;

    bool alloc(const RGY_CSP csp, const int width, const int height, const uint8_t fill) {
        info = RGYFrameInfo(width, height, csp, RGY_CSP_BIT_DEPTH[csp], RGY_PICSTRUCT_FRAME, RGY_MEM_TYPE_CPU);
        layout = getLayout(csp, width, height);
        size_t size = 0;
        for (int i = 0; i < layout.planes; i++) {
            info.pitch[i] = ALIGN(layout.rowBytes[i] + 64, 64);
            size += (size_t)info.pitch[i] * layout.height[i];
        }
        size += 256;
        buf.reset((uint8_t *)_aligned_malloc(size, 64));
        if (!buf) return false;
        memset(buf.get(), fill, size);
        size_t offset = 0;
        for (int i = 0; i < layout.planes; i++) {
            info.ptr[i] = buf.get() + offset;
            offset += (size_t)info.pitch[i] * layout.height[i];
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

struct ConvCase {
    RGY_CSP from, to;
    Size size;
    sInputCrop crop;
    int interlace;
};

struct Options {
    RGY_CSP from = RGY_CSP_NA, to = RGY_CSP_NA;
    Size size = { 0, 0 };
    bool useCrop = false;
    sInputCrop crop = initCrop();
    tstring mem = _T("buffer");
    tstring interlace = _T("0");
    bool unevenPitch = false; // GPU側の面ごとにpitchを変える
    RGY_SIMD simd = RGY_SIMD::SIMD_ALL;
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

// 420/422の面は偶数サイズのみ扱う。
static bool sizeValid(const RGY_CSP csp, const Size& size) {
    const auto chroma = RGY_CSP_CHROMA_FORMAT[csp];
    if (chroma == RGY_CHROMAFMT_YUV420) return (size.width & 1) == 0 && (size.height & 1) == 0;
    if (chroma == RGY_CHROMAFMT_YUV422) return (size.width & 1) == 0;
    return true;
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

class CropCspSelftest {
public:
    CropCspSelftest(const Options& prm) : m_prm(prm), m_log(std::make_shared<RGYLog>(nullptr, RGY_LOG_WARN)),
        // 未対応の組み合わせはフィルタがエラーを出力するので、分類結果と重複しないようverbose時だけ表示する。
        m_filterLog(std::make_shared<RGYLog>(nullptr, prm.verbose ? RGY_LOG_WARN : RGY_LOG_QUIET)), m_cl() {};

    // パイプラインのinteropなし経路と同じ手順でIntel GPUのcontextを作る。
    bool initOpenCL() {
        RGYOpenCL cl(m_log);
        for (auto& platform : cl.getPlatforms("Intel")) {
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
    Result roundTrip(const RGY_CSP csp, const Size& size) {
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
            if (err == RGY_ERR_NONE) err = transferFrame(m_cl->queue(), dev->frame, output, false);
            if (err != RGY_ERR_NONE) {
                mes = strsprintf(_T(" %s"), get_err_mes(err));
            } else {
                result = compareFrames(input, output, true, mes);
            }
        }
        report(result, strsprintf(_T("往復 %s %dx%d"), RGY_CSP_NAMES[csp], size.width, size.height), mes);
        return result;
    }

    Result compare(const ConvCase& c) {
        tstring mes;
        const auto result = compareRun(c, mes);
        const auto& e = c.crop.e;
        report(result, strsprintf(_T("比較 %s -> %s %dx%d crop=%d:%d:%d:%d"), RGY_CSP_NAMES[c.from], RGY_CSP_NAMES[c.to],
            c.size.width, c.size.height, e.left, e.up, e.right, e.bottom), mes);
        return result;
    }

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
        if (frame.layout.planes == 4) ptr[3] = frame.info.ptr[3];
        if (gbrOrder) {
            void *r = ptr[0];
            ptr[0] = ptr[1];
            ptr[1] = ptr[2];
            ptr[2] = r;
        }
    }

    Result compareRun(const ConvCase& c, tstring& mes) {
        const auto conv = get_convert_csp_func(c.from, c.to, false, m_prm.simd);
        if (!conv || !conv->func[c.interlace]) return Result::UNSUP_CPU;

        const int outWidth = c.size.width - c.crop.e.left - c.crop.e.right;
        const int outHeight = c.size.height - c.crop.e.up - c.crop.e.bottom;
        HostFrame input, cpuOut, gpuOut;
        if (!input.alloc(c.from, c.size.width, c.size.height, 0xa5)
            || !cpuOut.alloc(c.to, outWidth, outHeight, 0xcd)
            || !gpuOut.alloc(c.to, outWidth, outHeight, 0xcd)) {
            mes = _T(" CPUメモリの確保に失敗");
            return Result::ERR;
        }
        fillInput(input);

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
            const int dstPlaneOffset = RGY_CSP_PLANES[c.from] - 1;
            const int srcPlaneOffset = RGY_CSP_PLANES[c.to] - 1;
            alpha(dst + dstPlaneOffset, (const void **)src + srcPlaneOffset, c.size.width,
                input.info.pitch[0], getPlane(&input.info, RGY_PLANE_C).pitch[0],
                cpuOut.info.pitch[0], getPlane(&cpuOut.info, RGY_PLANE_C).pitch[0],
                c.size.height, outHeight, 0, 1, crop);
        }

        auto dev = m_cl->createFrameBuffer(c.size.width, c.size.height, c.from, RGY_CSP_BIT_DEPTH[c.from]);
        auto dstCheck = m_cl->createFrameBuffer(outWidth, outHeight, c.to, RGY_CSP_BIT_DEPTH[c.to]);
        if (!dev || !dstCheck) {
            mes = _T(" GPUバッファの確保に失敗");
            return Result::ERR;
        }
        // createFrameBufferは一部の形式(NV24の色差面)の行幅を確保できないので、転送せずに未対応とする。
        for (int i = 0; i < input.layout.planes; i++) {
            if (dev->frame.pitch[i] < input.layout.rowBytes[i]) {
                mes = _T(" createFrameBufferが入力の行幅を確保できない");
                return Result::UNSUP_GPU;
            }
        }
        for (int i = 0; i < gpuOut.layout.planes; i++) {
            if (dstCheck->frame.pitch[i] < gpuOut.layout.rowBytes[i]) {
                mes = _T(" createFrameBufferが出力の行幅を確保できない");
                return Result::UNSUP_GPU;
            }
        }
        if (m_prm.unevenPitch && (!makePitchUneven(*m_cl, *dev) || !makePitchUneven(*m_cl, *dstCheck))) {
            mes = _T(" GPUバッファの確保に失敗");
            return Result::ERR;
        }
        dev->frame.picstruct = RGY_PICSTRUCT_FRAME;
        auto err = transferFrame(m_cl->queue(), dev->frame, input, true);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" H2D: %s"), get_err_mes(err));
            return Result::ERR;
        }

        RGYFilterCspCrop filter(m_cl);
        auto param = std::make_shared<RGYFilterParamCrop>();
        param->frameIn = dev->frame;
        param->frameOut = dev->frame;
        param->frameOut.csp = c.to;
        param->frameOut.bitdepth = RGY_CSP_BIT_DEPTH[c.to];
        param->crop = c.crop;
        param->bOutOverwrite = false;
        err = filter.init(param, m_filterLog);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" init: %s"), get_err_mes(err));
            return errorResult(err, true);
        }
        // pitchを変える場合は、フィルタ内部のバッファではなく作り直したバッファへ出力させる。
        RGYFrameInfo *outputs[1] = { m_prm.unevenPitch ? &dstCheck->frame : nullptr };
        int outputNum = 0;
        err = filter.filter(&dev->frame, outputs, &outputNum, m_cl->queue());
        if (err != RGY_ERR_NONE) {
            m_cl->queue().finish(); // 途中まで投入されたカーネルの完了を待ってからバッファを解放する
            mes = strsprintf(_T(" filter: %s"), get_err_mes(err));
            return errorResult(err, false);
        }
        if (outputNum != 1 || !outputs[0] || outputs[0]->width != outWidth || outputs[0]->height != outHeight || outputs[0]->csp != c.to) {
            mes = _T(" フィルタの出力仕様が想定と異なる");
            return Result::ERR;
        }
        err = transferFrame(m_cl->queue(), *outputs[0], gpuOut, false);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" D2H: %s"), get_err_mes(err));
            return Result::ERR;
        }
        const bool srcHasAlpha = rgy_csp_has_alpha(c.from) || c.from == RGY_CSP_GBRA_16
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

static int run(const tstring& options) {
    Options prm;
    if (!parseOptions(options, prm)) return -1;
    if (prm.mem != _T("buffer") || prm.interlace != _T("0")) {
        _ftprintf(stderr, _T("mem=image/all、interlace=1/allは未実装です。\n"));
        return -1;
    }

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
    std::vector<Size> sizes = { { 1920, 1080 }, { 1918, 1078 } };
    std::vector<sInputCrop> crops;
    for (const auto& e : { std::array<int, 4>{ 0, 0, 0, 0 }, std::array<int, 4>{ 2, 2, 2, 2 },
                           std::array<int, 4>{ 232, 0, 232, 0 }, std::array<int, 4>{ 6, 2, 10, 2 } }) {
        auto crop = initCrop();
        crop.e.left = e[0]; crop.e.up = e[1]; crop.e.right = e[2]; crop.e.bottom = e[3];
        crops.push_back(crop);
    }
    if (prm.size.width > 0) sizes = { prm.size };
    if (prm.useCrop) crops = { prm.crop };

    std::vector<std::pair<RGY_CSP, Size>> roundTrips;
    for (const auto csp : gpuCsps) {
        // from/to指定時は、指定された形式の往復だけを行う。
        if ((prm.from != RGY_CSP_NA || prm.to != RGY_CSP_NA) && csp != prm.from && csp != prm.to) continue;
        for (const auto& size : sizes) {
            if (sizeValid(csp, size)) roundTrips.push_back({ csp, size });
        }
    }
    std::vector<ConvCase> cases;
    int skipped = 0; // CPU側の仕様外のcropで比較しなかった(ペア,crop)の数
    for (const auto& pair : pairs) {
        if ((prm.from != RGY_CSP_NA && pair.first != prm.from) || (prm.to != RGY_CSP_NA && pair.second != prm.to)) continue;
        // crop指定がない場合、crop違いの比較はNV12のcopyだけで行う。
        const bool allCrops = prm.useCrop || (pair.first == RGY_CSP_NV12 && pair.second == RGY_CSP_NV12);
        for (const auto& size : sizes) {
            for (int icrop = 0; icrop < (allCrops ? (int)crops.size() : 1); icrop++) {
                const auto& crop = crops[icrop];
                if (!isCropSupportedByCpu(pair.first, crop, 0)) {
                    if (&size == &sizes.front()) { // 解像度に依存しないので1回だけ表示する。
                        _ftprintf(stderr, _T("SKIP      比較 %s -> %s crop=%d:%d:%d:%d 仕様上比較しない\n"),
                            RGY_CSP_NAMES[pair.first], RGY_CSP_NAMES[pair.second], crop.e.left, crop.e.up, crop.e.right, crop.e.bottom);
                        skipped++;
                    }
                    continue;
                }
                const Size out = { size.width - crop.e.left - crop.e.right, size.height - crop.e.up - crop.e.bottom };
                if (out.width <= 0 || out.height <= 0 || !sizeValid(pair.first, size) || !sizeValid(pair.second, out)) continue;
                cases.push_back({ pair.first, pair.second, size, crop, 0 });
            }
        }
    }
    // 条件の指定で比較対象がなくなった場合は、何も検査せずに成功扱いしない。
    if (cases.empty() && skipped == 0) {
        _ftprintf(stderr, _T("指定条件に該当する比較ケースがありません。\n"));
        return -1;
    }

    CropCspSelftest test(prm);
    if (!test.initOpenCL()) {
        _ftprintf(stderr, _T("Intel GPUのOpenCL初期化に失敗しました。\n"));
        return -1;
    }

    Counts roundCounts = {};
    for (const auto& r : roundTrips) {
        roundCounts[(int)test.roundTrip(r.first, r.second)]++;
    }
    _ftprintf(stderr, _T("往復検査 %d件:%s\n"), (int)roundTrips.size(), countsStr(roundCounts).c_str());

    Counts total = {};
    std::map<std::pair<RGY_CSP, RGY_CSP>, Counts> pairCounts;
    for (const auto& c : cases) {
        const int result = (int)test.compare(c);
        total[result]++;
        pairCounts[{ c.from, c.to }][result]++;
    }
    for (const auto& pair : pairs) {
        const auto it = pairCounts.find(pair);
        if (it == pairCounts.end()) continue;
        tstring str;
        for (int i = 0; i < (int)Result::COUNT; i++) {
            if (it->second[i]) str += strsprintf(_T(" %s=%d"), RESULT_NAMES[i], it->second[i]);
        }
        _ftprintf(stderr, _T("  %s -> %s buffer interlace=0:%s\n"), RGY_CSP_NAMES[pair.first], RGY_CSP_NAMES[pair.second], str.c_str());
    }
    // 各ペアは最も重い分類に1回だけ載せる。
    for (int i = 0; i < (int)Result::COUNT; i++) {
        tstring str;
        int count = 0;
        for (const auto& pair : pairs) {
            const auto it = pairCounts.find(pair);
            if (it == pairCounts.end()) continue;
            int worst = 0;
            for (int j = 0; j < (int)Result::COUNT; j++) {
                if (it->second[j]) worst = j;
            }
            if (worst != i) continue;
            str += strsprintf(_T(" %s>%s"), RGY_CSP_NAMES[pair.first], RGY_CSP_NAMES[pair.second]);
            count++;
        }
        _ftprintf(stderr, _T("%sのペア(%d):%s\n"), RESULT_NAMES[i], count, str.c_str());
    }
    _ftprintf(stderr, _T("CPU/GPU比較 %dペア %d件:%s\n"), (int)pairCounts.size(), (int)cases.size(), countsStr(total).c_str());

    const auto failed = [](const Counts& counts) {
        return counts[(int)Result::PADBIT] + counts[(int)Result::DIFF1] + counts[(int)Result::NG] + counts[(int)Result::ERR];
    };
    // 往復は対象形式がすべて扱える前提。比較の未対応は失敗にしないが、1件も一致確認できなければ失敗とする。
    const bool success = roundCounts[(int)Result::OK] == (int)roundTrips.size() && failed(total) == 0 && (cases.empty() || total[(int)Result::OK] > 0);
    if (skipped) _ftprintf(stderr, _T("仕様上比較しない条件: %d件\n"), skipped);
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
