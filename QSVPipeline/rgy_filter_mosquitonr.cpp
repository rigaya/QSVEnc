// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc/VCEEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2014-2016 rigaya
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

#include "rgy_filter_mosquitonr.h"

static constexpr int MOSQUITONR_BLOCK_X = 32;
static constexpr int MOSQUITONR_BLOCK_Y = 8;

RGYFilterMosquitoNR::RGYFilterMosquitoNR(shared_ptr<RGYOpenCLContext> context) : RGYFilter(context) {
    m_name = _T("mosquitonr");
}

RGYFilterMosquitoNR::~RGYFilterMosquitoNR() {
    close();
}

RGY_ERR RGYFilterMosquitoNR::init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<RGYFilterParamMosquitoNR>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (!prm->mosquitonr.valid()) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid mosquitonr parameters.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const auto& frame = prm->frameIn;
    const auto format = RGY_CSP_CHROMA_FORMAT[frame.csp];
    if (format != RGY_CHROMAFMT_MONOCHROME
        && (RGY_CSP_PLANES[frame.csp] < 3
            || (format != RGY_CHROMAFMT_YUV420 && format != RGY_CHROMAFMT_YUV422 && format != RGY_CHROMAFMT_YUV444))) {
        AddMessage(RGY_LOG_ERROR, _T("Unsupported color format: %s.\n"), RGY_CSP_NAMES[frame.csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    const int planes = prm->mosquitonr.chroma ? std::min<int>(3, RGY_CSP_PLANES[frame.csp]) : 1;
    for (int i = 0; i < planes; i++) {
        const auto plane = getPlane(&frame, (RGY_PLANE)i);
        if (plane.width < 4 || plane.height < 4) {
            AddMessage(RGY_LOG_ERROR, _T("Plane %d must be at least 4x4 pixels.\n"), i);
            return RGY_ERR_INVALID_PARAM;
        }
    }

    // 前段で生成された下位ビットも保持するため、格納深度のまま演算する。
    const int depth = RGY_CSP_BIT_DEPTH[frame.csp];
    if (depth < 8 || depth > 16) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid bit depth %d for %s.\n"), depth, RGY_CSP_NAMES[frame.csp]);
        return RGY_ERR_INVALID_PARAM;
    }
    const auto prev = std::dynamic_pointer_cast<RGYFilterParamMosquitoNR>(m_param);
    if (!m_program.get() || !prev || RGY_CSP_BIT_DEPTH[prev->frameIn.csp] != depth
        || prev->mosquitonr.radius != prm->mosquitonr.radius) {
        const auto options = strsprintf("-D Type=%s -D bit_depth=%d -D radius=%d -D BLOCK_X=%d -D BLOCK_Y=%d",
            depth > 8 ? "ushort" : "uchar", depth, prm->mosquitonr.radius, MOSQUITONR_BLOCK_X, MOSQUITONR_BLOCK_Y);
        m_program.set(m_cl->buildResourceAsync(_T("RGY_FILTER_MOSQUITONR_CL"), _T("EXE_DATA"), options.c_str()));
    }

    // 色差の処理にも輝度用の領域を再利用する。奇数寸法では低域が高域より1要素多い。
    const size_t width = frame.width;
    const size_t height = frame.height;
    const size_t lowWidth = (width + 1) / 2;
    const size_t lowHeight = (height + 1) / 2;
    const auto allocate = [this](std::unique_ptr<RGYCLBuf>& buffer, size_t count) {
        const size_t bytes = count * sizeof(int32_t);
        if (!buffer || buffer->size() < bytes) {
            buffer = m_cl->createBuffer(bytes);
        }
        return buffer != nullptr;
    };
    if (!allocate(m_smoothed, width * height)
        || !allocate(m_originalVerticalLow, width * lowHeight)
        || !allocate(m_smoothedVerticalLow, width * lowHeight)
        || !allocate(m_smoothedVerticalHigh, width * (height / 2))
        || !allocate(m_mixedLow, lowWidth * lowHeight)
        || !allocate(m_horizontalHigh, (width / 2) * lowHeight)
        || !allocate(m_restoredVerticalLow, width * lowHeight)) {
        AddMessage(RGY_LOG_ERROR, _T("Failed to allocate intermediate buffers.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    auto err = AllocFrameBuf(prm->frameOut, 1);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(err));
        return RGY_ERR_MEMORY_ALLOC;
    }
    for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }

    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterMosquitoNR::procPlane(RGYFrameInfo& dst, const RGYFrameInfo& src, const VppMosquitoNR& settings,
    RGYOpenCLQueue& queue, const std::vector<RGYOpenCLEvent>& wait_events, RGYOpenCLEvent *event) {
    const RGYWorkSize local(MOSQUITONR_BLOCK_X, MOSQUITONR_BLOCK_Y);
    const RGYWorkSize full(src.width, src.height);
    const bool direct = settings.restore == 0;
    auto err = m_program.get()->kernel("kernel_mosquitonr_smooth").config(queue, local, full, wait_events, direct ? event : nullptr).launch(
        (cl_mem)src.ptr[0], src.pitch[0], src.width, src.height, settings.strength,
        (int)direct, (cl_mem)dst.ptr[0], dst.pitch[0], m_smoothed->mem());
    if (err != RGY_ERR_NONE || direct) {
        return err;
    }

    // 同一キューで順に処理し、最後の縦合成でプレーンの完了を通知する。
    const int lowHeight = (src.height + 1) / 2;
    const RGYWorkSize vertical(src.width, lowHeight);
    const RGYWorkSize horizontal((src.width + 1) / 2, lowHeight);
    err = m_program.get()->kernel("kernel_mosquitonr_vertical_forward").config(queue, local, vertical).launch(
        (cl_mem)src.ptr[0], src.pitch[0], src.width, src.height, m_smoothed->mem(),
        m_originalVerticalLow->mem(), m_smoothedVerticalLow->mem(), m_smoothedVerticalHigh->mem());
    if (err != RGY_ERR_NONE) {
        return err;
    }
    err = m_program.get()->kernel("kernel_mosquitonr_horizontal_forward_mix").config(queue, local, horizontal).launch(
        m_originalVerticalLow->mem(), m_smoothedVerticalLow->mem(), src.width, lowHeight, settings.restore,
        m_mixedLow->mem(), m_horizontalHigh->mem());
    if (err != RGY_ERR_NONE) {
        return err;
    }
    err = m_program.get()->kernel("kernel_mosquitonr_horizontal_inverse").config(queue, local, vertical).launch(
        m_mixedLow->mem(), m_horizontalHigh->mem(), src.width, lowHeight, m_restoredVerticalLow->mem());
    if (err != RGY_ERR_NONE) {
        return err;
    }
    return m_program.get()->kernel("kernel_mosquitonr_vertical_inverse_output").config(queue, local, full, {}, event).launch(
        m_restoredVerticalLow->mem(), m_smoothedVerticalHigh->mem(), src.width, src.height, (cl_mem)dst.ptr[0], dst.pitch[0]);
}

RGY_ERR RGYFilterMosquitoNR::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (pInputFrame->ptr[0] == nullptr) {
        return RGY_ERR_NONE;
    }

    *pOutputFrameNum = 1;
    if (ppOutputFrames[0] == nullptr) {
        auto pOutFrame = m_frameBuf[0].get();
        ppOutputFrames[0] = &pOutFrame->frame;
    }
    ppOutputFrames[0]->picstruct = pInputFrame->picstruct;
    if (!m_program.get()) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build RGY_FILTER_MOSQUITONR_CL\n"));
        return RGY_ERR_OPENCL_CRUSH;
    }
    const auto memcpyKind = getMemcpyKind(pInputFrame->mem_type, ppOutputFrames[0]->mem_type);
    if (memcpyKind != RGYCLMemcpyD2D) {
        AddMessage(RGY_LOG_ERROR, _T("only supported on device memory.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (m_param->frameOut.csp != m_param->frameIn.csp) {
        AddMessage(RGY_LOG_ERROR, _T("csp does not match.\n"));
        return RGY_ERR_UNSUPPORTED;
    }

    const auto& settings = static_cast<const RGYFilterParamMosquitoNR&>(*m_param).mosquitonr;
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    for (int i = 0; i < planes; i++) {
        auto dst = getPlane(ppOutputFrames[0], (RGY_PLANE)i);
        auto src = getPlane(pInputFrame, (RGY_PLANE)i);
        auto planeEvent = i == planes - 1 ? event : nullptr;
        RGY_ERR err = RGY_ERR_NONE;
        if (settings.strength == 0 || (i != 0 && (!settings.chroma || i >= 3))) {
            err = m_cl->copyPlane(&dst, &src, nullptr, queue, wait_events, planeEvent);
        } else {
            err = procPlane(dst, src, settings, queue, wait_events, planeEvent);
        }
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("Failed to process plane %d: %s.\n"), i, get_err_mes(err));
            return err;
        }
    }
    return RGY_ERR_NONE;
}

void RGYFilterMosquitoNR::close() {
    m_frameBuf.clear();
    m_smoothed.reset();
    m_originalVerticalLow.reset();
    m_smoothedVerticalLow.reset();
    m_smoothedVerticalHigh.reset();
    m_mixedLow.reset();
    m_horizontalHigh.reset();
    m_restoredVerticalLow.reset();
    m_program.clear();
    m_cl.reset();
}
