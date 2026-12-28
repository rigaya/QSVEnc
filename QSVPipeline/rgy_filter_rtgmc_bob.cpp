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

#include <algorithm>
#include "convert_csp.h"
#include "rgy_filter_rtgmc_bob.h"
#include "rgy_filter_rtgmc_common.h"

static const int RTGMC_BOB_BLOCK_X = 32;
static const int RTGMC_BOB_BLOCK_Y = 8;

tstring RGYFilterParamRtgmcBob::print() const {
    const TCHAR *orderStr = _T("auto");
    if (order == RGYRtgmcBobFieldOrder::TFF) {
        orderStr = _T("tff");
    } else if (order == RGYRtgmcBobFieldOrder::BFF) {
        orderStr = _T("bff");
    }
    return strsprintf(_T("rtgmc-bob: order=%s"), orderStr);
}

RGYFilterRtgmcBob::RGYFilterRtgmcBob(shared_ptr<RGYOpenCLContext> context) :
    RGYFilter(context),
    m_rtgmcBob(),
    m_buildOptions(),
    m_outputFramePool(),
    m_lastOutFrames(),
    m_lastOutFrameInfos(),
    m_defaultTff(true) {
    m_name = _T("rtgmc-bob");
}

RGYFilterRtgmcBob::~RGYFilterRtgmcBob() {
    close();
}

RGY_ERR RGYFilterRtgmcBob::checkParam(const std::shared_ptr<RGYFilterParamRtgmcBob> prm) {
    if (prm->frameOut.height <= 0 || prm->frameOut.width <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->frameOut.csp == RGY_CSP_NA || RGY_CSP_PLANES[prm->frameOut.csp] <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid colorspace.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcBob::init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmcBob>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    auto sts = checkParam(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    prm->frameOut.picstruct = RGY_PICSTRUCT_FRAME;
    m_pathThrough = FILTER_PATHTHROUGH_NONE;
    pParam->baseFps *= 2;

    auto prmPrev = std::dynamic_pointer_cast<RGYFilterParamRtgmcBob>(m_param);
    if (!prmPrev
        || RGY_CSP_BIT_DEPTH[prmPrev->frameOut.csp] != RGY_CSP_BIT_DEPTH[pParam->frameOut.csp]) {
        const int bitDepth = RGY_CSP_BIT_DEPTH[prm->frameOut.csp];
        const int maxVal = (1 << bitDepth) - 1;
        m_buildOptions = strsprintf("-D Type=%s -D bit_depth=%d -D max_val=%d -D rtgmc_bob_block_x=%d -D rtgmc_bob_block_y=%d",
            bitDepth > 8 ? "ushort" : "uchar",
            bitDepth, maxVal,
            RTGMC_BOB_BLOCK_X, RTGMC_BOB_BLOCK_Y);
        AddMessage(RGY_LOG_DEBUG, _T("Starting async build for RGY_FILTER_RTGMC_BOB_CL: %s\n"),
            char_to_tstring(m_buildOptions).c_str());
        m_rtgmcBob.set(m_cl->buildResourceAsync(_T("RGY_FILTER_RTGMC_BOB_CL"), _T("EXE_DATA"), m_buildOptions.c_str()));
    }

    if (!m_outputFramePool) {
        m_outputFramePool = std::make_shared<RGYCLSharedFramePool>(m_cl);
    }
    auto probeFrame = m_cl->createFrameBuffer(prm->frameOut);
    if (!probeFrame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory for rtgmc-bob.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    for (int i = 0; i < RGY_CSP_PLANES[probeFrame->frame.csp]; i++) {
        prm->frameOut.pitch[i] = probeFrame->frame.pitch[i];
    }
    m_outputFramePool->recycle(probeFrame.release());

    m_defaultTff = (prm->frameIn.picstruct & RGY_PICSTRUCT_BFF) == 0;
    setFilterInfo(prm->print() + _T("\n                         auto-order-fallback=") + (m_defaultTff ? _T("tff") : _T("bff")));
    m_param = prm;
    return RGY_ERR_NONE;
}

bool RGYFilterRtgmcBob::getInputTff(const RGYFrameInfo *frame) const {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmcBob>(m_param);
    if (!prm) {
        return m_defaultTff;
    }
    if (prm->order == RGYRtgmcBobFieldOrder::TFF) {
        return true;
    }
    if (prm->order == RGYRtgmcBobFieldOrder::BFF) {
        return false;
    }
    if (frame) {
        if (frame->picstruct & RGY_PICSTRUCT_BFF) {
            return false;
        }
        if (frame->picstruct & RGY_PICSTRUCT_TFF) {
            return true;
        }
    }
    return m_defaultTff;
}

RGY_ERR RGYFilterRtgmcBob::processFrame(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, const int preservedParity,
    const int phaseQuarter,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    const char *kernelName = "kernel_rtgmc_bob";
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    if (RGY_CSP_BIT_DEPTH[pInputFrame->csp] <= 8 && planes == 3) {
        const auto dstY = getPlane(pOutputFrame, RGY_PLANE_Y);
        const auto dstU = getPlane(pOutputFrame, RGY_PLANE_U);
        const auto dstV = getPlane(pOutputFrame, RGY_PLANE_V);
        const auto srcY = getPlane(pInputFrame, RGY_PLANE_Y);
        const auto srcU = getPlane(pInputFrame, RGY_PLANE_U);
        const auto srcV = getPlane(pInputFrame, RGY_PLANE_V);
        const bool canBob420 = dstY.width == dstU.width * 2 && dstY.height == dstU.height * 2
            && dstU.width == dstV.width && dstU.height == dstV.height
            && dstU.width >= 16 && (dstU.width & 15) == 0 && (dstU.height & 1) == 0
            && dstU.pitch[0] == dstV.pitch[0] && srcU.pitch[0] == srcV.pitch[0]
            && ((dstY.pitch[0] | dstU.pitch[0] | srcY.pitch[0] | srcU.pitch[0]) & 15) == 0;
        if (canBob420) {
            const int widthY16 = dstY.width >> 4;
            const int pair2HY = ((dstY.height >> 1) + 1) >> 1;
            const int pair2HUV = ((dstU.height >> 1) + 1) >> 1;
            RGYWorkSize local(16, 8);
            RGYWorkSize global(widthY16, pair2HY + pair2HUV);
            auto err = m_rtgmcBob.get()->kernel("kernel_rtgmc_bob_420_u8x16").config(queue, local, global, wait_events, event).launch(
                (cl_mem)dstY.ptr[0], (cl_mem)dstU.ptr[0], (cl_mem)dstV.ptr[0],
                dstY.pitch[0], dstU.pitch[0],
                (cl_mem)srcY.ptr[0], (cl_mem)srcU.ptr[0], (cl_mem)srcV.ptr[0],
                srcY.pitch[0], srcU.pitch[0],
                widthY16, dstY.height,
                preservedParity, phaseQuarter);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_rtgmc_bob_420_u8x16: %s.\n"), get_err_mes(err));
            }
            return err;
        }
    }
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dstPlane = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto srcPlane = getPlane(pInputFrame, (RGY_PLANE)iplane);

        RGYWorkSize local(RTGMC_BOB_BLOCK_X, RTGMC_BOB_BLOCK_Y);
        RGYWorkSize global((dstPlane.width + 3) >> 2, dstPlane.height);
        const auto &waitHere = (iplane == 0) ? wait_events : std::vector<RGYOpenCLEvent>();
        auto err = m_rtgmcBob.get()->kernel(kernelName).config(queue, local, global, waitHere, (iplane == planes - 1) ? event : nullptr).launch(
            (cl_mem)dstPlane.ptr[0], dstPlane.pitch[0],
            (cl_mem)srcPlane.ptr[0], srcPlane.pitch[0],
            dstPlane.width, dstPlane.height,
            preservedParity,
            phaseQuarter);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s (plane %d): %s.\n"),
                char_to_tstring(kernelName).c_str(), iplane, get_err_mes(err));
            return err;
        }
    }
    return RGY_ERR_NONE;
}

void RGYFilterRtgmcBob::setBobTimestamp(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames) {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmcBob>(m_param);
    auto frameDuration = pInputFrame->duration;
    if (frameDuration == 0 && prm && prm->timebase.is_valid()) {
        frameDuration = (decltype(frameDuration))((prm->timebase.inv() / prm->baseFps * 2).qdouble() + 0.5);
    }
    ppOutputFrames[0]->timestamp = pInputFrame->timestamp;
    ppOutputFrames[0]->duration = (frameDuration + 1) / 2;
    ppOutputFrames[1]->timestamp = ppOutputFrames[0]->timestamp + ppOutputFrames[0]->duration;
    ppOutputFrames[1]->duration = frameDuration - ppOutputFrames[0]->duration;
    ppOutputFrames[0]->inputFrameId = pInputFrame->inputFrameId;
    ppOutputFrames[1]->inputFrameId = pInputFrame->inputFrameId;
}

RGY_ERR RGYFilterRtgmcBob::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames,
    int *pOutputFrameNum, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events,
    RGYOpenCLEvent *event) {
    *pOutputFrameNum = 0;
    ppOutputFrames[0] = nullptr;
    ppOutputFrames[1] = nullptr;

    if (!pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    if (!m_rtgmcBob.get()) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build/load RGY_FILTER_RTGMC_BOB_CL (options: %s).\n"),
            char_to_tstring(m_buildOptions).c_str());
        return RGY_ERR_OPENCL_CRUSH;
    }

    const bool inputTff = getInputTff(pInputFrame);
    const int firstFieldParity = inputTff ? 0 : 1;
    const int secondFieldParity = inputTff ? 1 : 0;
    const int firstFieldPhaseQuarter = (firstFieldParity == 0) ? +1 : -1;
    const int secondFieldPhaseQuarter = (secondFieldParity == 0) ? +1 : -1;

    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmcBob>(m_param);
    if (!prm || !m_outputFramePool) {
        return RGY_ERR_NULL_PTR;
    }
    // 共有フレームプールから独立バッファを取得し、RGYFrameDataRtgmcFrameRefを添付することで
    // 後段のrtgmc_search_prefilter.cacheのフレーム丸ごとコピーをゼロコピー化する。
    RGYFrameInfo outReq = prm->frameOut;
    outReq.ptr[0] = pInputFrame->ptr[0];
    std::array<std::shared_ptr<RGYCLFrame>, 2> outFrames;
    for (int i = 0; i < 2; i++) {
        outFrames[i] = m_outputFramePool->acquire(outReq);
        if (!outFrames[i]) {
            AddMessage(RGY_LOG_ERROR, _T("failed to acquire output frame from pool in rtgmc-bob.\n"));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }

    auto err = processFrame(&outFrames[0]->frame, pInputFrame, firstFieldParity, firstFieldPhaseQuarter, queue, wait_events, nullptr);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    err = processFrame(&outFrames[1]->frame, pInputFrame, secondFieldParity, secondFieldPhaseQuarter, queue, {}, event);
    if (err != RGY_ERR_NONE) {
        return err;
    }

    for (int i = 0; i < 2; i++) {
        m_lastOutFrames[i] = outFrames[i];
        auto &outInfo = m_lastOutFrameInfos[i];
        outInfo = outFrames[i]->frame;
        outInfo.picstruct = RGY_PICSTRUCT_FRAME;
        outInfo.flags = RGY_FRAME_FLAG_NONE;
        outInfo.dataList = pInputFrame->dataList;
        // 上流ソース用の古いFrameRefを引き継がないように除外してから自身の所有権参照を添付する。
        outInfo.dataList.erase(std::remove_if(outInfo.dataList.begin(), outInfo.dataList.end(), [](const std::shared_ptr<RGYFrameData> &data) {
            return std::dynamic_pointer_cast<RGYFrameDataRtgmcFrameRef>(data) != nullptr;
        }), outInfo.dataList.end());
        outInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(outFrames[i]));
        ppOutputFrames[i] = &outInfo;
    }
    *pOutputFrameNum = 2;
    setBobTimestamp(pInputFrame, ppOutputFrames);
    return RGY_ERR_NONE;
}

void RGYFilterRtgmcBob::close() {
    m_rtgmcBob.clear();
    m_buildOptions.clear();
    m_lastOutFrames[0].reset();
    m_lastOutFrames[1].reset();
    m_outputFramePool.reset();
    m_frameBuf.clear();
    m_cl.reset();
}
