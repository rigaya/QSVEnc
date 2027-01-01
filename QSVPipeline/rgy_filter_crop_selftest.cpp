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
#include <cstdint>
#include <memory>
#include <vector>
#include "rgy_filter_crop_selftest.h"
#include "rgy_version.h"

#if ENABLE_OPENCL

// OpenCL版の実装。入力生成・CPU変換・比較・ケース列挙はrgy_filter_crop_selftest_common側。
#include "rgy_filter_crop_selftest_common.h"
#include "rgy_filter_cl.h"
#include "rgy_log.h"
#include "rgy_opencl.h"

namespace {

using namespace rgy_cropcsp_selftest;

// 転送はcopyFrameを使わず、面ごとのバイト幅を指定して直接行う。
// copyFrameは行幅を画素数×成分バイト数で求めるため、packed形式では行の一部しか転送できない。
static RGY_ERR transferFrame(RGYOpenCLQueue& queue, const RGYFrameInfo& dev, const HostFrame& host, const bool upload) {
    const size_t origin[3] = { 0, 0, 0 };
    for (int i = 0; i < host.layout.planes; i++) {
        const size_t region[3] = { (size_t)host.layout.rowBytes[i], (size_t)host.layout.height[i], 1 };
        // 読み戻し先をGPUと同じpitchに揃えた場合は、行ごとの詰め直しを避ける。
        cl_int err;
        if (!upload && dev.pitch[i] == host.info.pitch[i]) {
            err = clEnqueueReadBuffer(queue.get(), (cl_mem)dev.ptr[i], CL_FALSE, 0,
                (size_t)dev.pitch[i] * host.layout.height[i], host.info.ptr[i], 0, nullptr, nullptr);
        } else if (upload) {
            err = clEnqueueWriteBufferRect(queue.get(), (cl_mem)dev.ptr[i], CL_FALSE, origin, origin, region,
                dev.pitch[i], 0, host.info.pitch[i], 0, host.info.ptr[i], 0, nullptr, nullptr);
        } else {
            err = clEnqueueReadBufferRect(queue.get(), (cl_mem)dev.ptr[i], CL_FALSE, origin, origin, region,
                dev.pitch[i], 0, host.info.pitch[i], 0, host.info.ptr[i], 0, nullptr, nullptr);
        }
        if (err != CL_SUCCESS) {
            // 先に投入した面がホスト領域を使い終わるまで待つ。
            clFinish(queue.get());
            return err_cl_to_rgy(err);
        }
    }
    return err_cl_to_rgy(clFinish(queue.get()));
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
    // 同じ順序保証付きキューに後続のフィルタと読み戻しを投入する。
    return true;
}

// 有効な高さより後ろの番兵が残っているかを調べる。pitch内の余白はGPUが書いてよいので対象にしない。
static RGY_ERR checkGpuGuard(RGYOpenCLQueue& queue, const RGYFrameInfo& dev, bool& ok, tstring& mes) {
    ok = true;
    for (int i = 0; i < RGY_CSP_PLANES[dev.csp]; i++) {
        const int height = getPlane(&dev, (RGY_PLANE)i).height;
        std::vector<uint8_t> tail((size_t)dev.pitch[i] * GUARD_ROWS);
        const auto err = clEnqueueReadBuffer(queue.get(), (cl_mem)dev.ptr[i], CL_TRUE, (size_t)dev.pitch[i] * height, tail.size(), tail.data(), 0, nullptr, nullptr);
        if (err != CL_SUCCESS) return err_cl_to_rgy(err);
        if (!checkGuardTail(tail, i, dev.pitch[i], height, mes)) ok = false;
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
static bool imageSupportedCL(const RGY_CSP csp) {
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
    // 後続の転送でまとめて完了を待つ。
    return cl.copyFrame(&dst, &src);
}

class CropCspBackendCL : public CropCspBackend {
public:
    virtual const TCHAR *apiName() const override { return _T("OpenCL"); }
    virtual bool hasImage() const override { return true; }
    virtual bool imageSupported(const RGY_CSP csp) const override { return imageSupportedCL(csp); }
    // full rangeを反映するのは、planar RGBと420の間のカーネルだけ(RGB32等のpackedはlimited固定)。
    virtual bool fullRangeSupported(const RGY_CSP from, const RGY_CSP to) const override {
        const auto fromChroma = RGY_CSP_CHROMA_FORMAT[from];
        const auto toChroma = RGY_CSP_CHROMA_FORMAT[to];
        return (fromChroma == RGY_CHROMAFMT_YUV420 && toChroma == RGY_CHROMAFMT_RGB)
            || (fromChroma == RGY_CHROMAFMT_RGB && toChroma == RGY_CHROMAFMT_YUV420);
    }

    // 各エンコーダの通常パイプラインのinteropなし経路と同じplatformを選んでcontextを作る。
    virtual bool init(const bool verbose) override {
        m_log = std::make_shared<RGYLog>(nullptr, RGY_LOG_WARN);
        // 未対応の組み合わせはフィルタがエラーを出力するので、分類結果と重複しないようverbose時だけ表示する。
        m_filterLog = std::make_shared<RGYLog>(nullptr, verbose ? RGY_LOG_WARN : RGY_LOG_QUIET);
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

    virtual RGY_ERR roundTrip(const HostFrame& input, HostFrame& output, const bool image) override {
        const int width = input.info.width, height = input.info.height;
        const auto csp = input.info.csp;
        auto dev = m_cl->createFrameBuffer(width, height, csp, RGY_CSP_BIT_DEPTH[csp]);
        RGY_ERR err = dev ? RGY_ERR_NONE : RGY_ERR_MEMORY_ALLOC;
        if (err == RGY_ERR_NONE) err = transferFrame(m_cl->queue(), dev->frame, input, true);
        if (image && err == RGY_ERR_NONE) {
            // buffer→image→別のbufferの経路が値を変えないことを確認する。
            auto img = createImage(*m_cl, dev->frame);
            auto back = m_cl->createFrameBuffer(width, height, csp, RGY_CSP_BIT_DEPTH[csp]);
            err = img && back ? copyDevFrame(*m_cl, img->frame, dev->frame) : RGY_ERR_MEMORY_ALLOC;
            if (err == RGY_ERR_NONE) err = copyDevFrame(*m_cl, back->frame, img->frame);
            if (err == RGY_ERR_NONE) err = transferFrame(m_cl->queue(), back->frame, output, false);
        } else if (err == RGY_ERR_NONE) {
            err = transferFrame(m_cl->queue(), dev->frame, output, false);
        }
        return err;
    }

    virtual RGY_ERR setInput(const HostFrame& input, const bool unevenPitch, tstring& mes) override {
        m_devImg.reset();
        m_dev.reset();
        const auto csp = input.info.csp;
        auto dev = m_cl->createFrameBuffer(input.info.width, input.info.height, csp, RGY_CSP_BIT_DEPTH[csp]);
        if (!dev) {
            mes = _T(" GPUバッファの確保に失敗");
            return RGY_ERR_MEMORY_ALLOC;
        }
        // createFrameBufferは一部の形式(NV24の色差面)の行幅を確保できないので、転送せずに未対応とする。
        for (int i = 0; i < input.layout.planes; i++) {
            if (dev->frame.pitch[i] < input.layout.rowBytes[i]) {
                mes = _T(" createFrameBufferが入力の行幅を確保できない");
                return RGY_ERR_UNSUPPORTED;
            }
        }
        if (unevenPitch && !makePitchUneven(*m_cl, *dev)) {
            mes = _T(" GPUバッファの確保に失敗");
            return RGY_ERR_MEMORY_ALLOC;
        }
        const auto err = transferFrame(m_cl->queue(), dev->frame, input, true);
        if (err != RGY_ERR_NONE) {
            mes = strsprintf(_T(" H2D: %s"), get_err_mes(err));
            return err;
        }
        m_dev = std::move(dev);
        return RGY_ERR_NONE;
    }

    virtual RGY_ERR allocOutput(const RGY_CSP csp, const int width, const int height, const Layout& layout, const bool unevenPitch, tstring& mes) override {
        m_filter.reset();
        m_dstImage.reset();
        m_dst = m_cl->createFrameBuffer(width, height, csp, RGY_CSP_BIT_DEPTH[csp]);
        if (!m_dst) {
            mes = _T(" GPUバッファの確保に失敗");
            return RGY_ERR_MEMORY_ALLOC;
        }
        for (int i = 0; i < layout.planes; i++) {
            if (m_dst->frame.pitch[i] < layout.rowBytes[i]) {
                mes = _T(" createFrameBufferが出力の行幅を確保できない");
                return RGY_ERR_UNSUPPORTED;
            }
        }
        if (!makeGuardedBuffer(*m_cl, m_cl->queue(), *m_dst, unevenPitch)) {
            mes = _T(" GPUバッファの確保に失敗");
            return RGY_ERR_MEMORY_ALLOC;
        }
        return RGY_ERR_NONE;
    }

    virtual RGY_ERR runFilter(const RGY_CSP csp, const sInputCrop& crop, const int interlace, const MemMode mem, const ColorSpec& color, FilterStage& stage, tstring& mes) override {
        stage = FilterStage::Other;
        if (imageInput(mem) && !m_devImg) {
            auto image = createImage(*m_cl, m_dev->frame);
            if (!image || copyDevFrame(*m_cl, image->frame, m_dev->frame) != RGY_ERR_NONE) {
                mes = _T(" 入力imageの作成に失敗");
                return RGY_ERR_UNKNOWN;
            }
            m_devImg = std::move(image);
        }
        RGYFrameInfo& srcFrame = imageInput(mem) ? m_devImg->frame : m_dev->frame;
        srcFrame.picstruct = interlace ? RGY_PICSTRUCT_FRAME_TFF : RGY_PICSTRUCT_FRAME;
        if (imageOutput(mem)) {
            m_dstImage = createImage(*m_cl, m_dst->frame);
            // 書き残しを検出できるよう、番兵で埋めたbufferの内容を写しておく。
            if (!m_dstImage || copyDevFrame(*m_cl, m_dstImage->frame, m_dst->frame) != RGY_ERR_NONE) {
                mes = _T(" 出力imageの作成に失敗");
                return RGY_ERR_UNKNOWN;
            }
        }
        RGYFrameInfo *dstFrame = m_dstImage ? &m_dstImage->frame : &m_dst->frame;

        m_filter = std::make_unique<RGYFilterCspCrop>(m_cl);
        auto param = std::make_shared<RGYFilterParamCrop>();
        param->frameIn = srcFrame;
        param->frameOut = srcFrame;
        param->frameOut.mem_type = dstFrame->mem_type;
        param->frameOut.csp = csp;
        param->frameOut.bitdepth = RGY_CSP_BIT_DEPTH[csp];
        param->crop = crop;
        param->matrix = color.matrix;
        param->colorrange = color.range;
        param->bOutOverwrite = false;
        stage = FilterStage::Init;
        auto err = m_filter->init(param, m_filterLog);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        // 範囲外への書き込みを調べるため、フィルタ内部のバッファではなく番兵付きのバッファへ出力させる。
        RGYFrameInfo *outputs[1] = { dstFrame };
        int outputNum = 0;
        stage = FilterStage::Run;
        err = m_filter->filter(&srcFrame, outputs, &outputNum, m_cl->queue());
        if (err != RGY_ERR_NONE) {
            m_cl->queue().finish(); // 途中まで投入されたカーネルの完了を待ってからバッファを解放する
            return err;
        }
        stage = FilterStage::Other;
        const int outWidth = srcFrame.width - crop.e.left - crop.e.right;
        const int outHeight = srcFrame.height - crop.e.up - crop.e.bottom;
        if (outputNum != 1 || !outputs[0] || outputs[0]->width != outWidth || outputs[0]->height != outHeight || outputs[0]->csp != csp) {
            mes = _T(" フィルタの出力仕様が想定と異なる");
            return RGY_ERR_UNKNOWN;
        }
        m_output = outputs[0];
        return RGY_ERR_NONE;
    }

    virtual const int *downloadPitch() const override {
        return m_dst->frame.pitch;
    }

    virtual RGY_ERR download(HostFrame& host) override {
        if (!m_dstImage) {
            return transferFrame(m_cl->queue(), *m_output, host, false);
        }
        const auto err = copyDevFrame(*m_cl, m_dst->frame, m_dstImage->frame);
        return err != RGY_ERR_NONE ? err : transferFrame(m_cl->queue(), m_dst->frame, host, false);
    }

    virtual RGY_ERR checkOutputGuard(bool& ok, tstring& mes) override {
        return checkGpuGuard(m_cl->queue(), m_dst->frame, ok, mes);
    }

private:
    std::shared_ptr<RGYLog> m_log;
    std::shared_ptr<RGYLog> m_filterLog;
    // 以下のメンバはm_clより先に解放されるよう後に宣言する。
    std::shared_ptr<RGYOpenCLContext> m_cl;
    std::unique_ptr<RGYCLFrame> m_dev;      // setInputで転送済みのGPUバッファ
    std::unique_ptr<RGYCLFrame> m_devImg;   // m_devと同じ内容のimage(必要になったときに作る)
    std::unique_ptr<RGYCLFrame> m_dst;      // 番兵付きの出力buffer
    std::unique_ptr<RGYCLFrame> m_dstImage; // imageへ出力する場合の出力先
    std::unique_ptr<RGYFilterCspCrop> m_filter;
    RGYFrameInfo *m_output = nullptr;       // フィルタが返した出力
};

} // namespace

int rgy_cropcsp_selftest_run(const tstring& options) {
    CropCspBackendCL backend;
    return rgy_cropcsp_selftest::run(options, backend);
}

#else //#if ENABLE_OPENCL

int rgy_cropcsp_selftest_run([[maybe_unused]] const tstring& options) {
    _ftprintf(stderr, _T("このビルドはOpenCL無効のため、check-cropcspは未対応です。\n"));
    return -1;
}

#endif //#if ENABLE_OPENCL
