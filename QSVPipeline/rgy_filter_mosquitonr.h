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

#pragma once

#include "rgy_filter_cl.h"
#include "rgy_prm.h"

class RGYFilterParamMosquitoNR : public RGYFilterParam {
public:
    VppMosquitoNR mosquitonr;
    RGYFilterParamMosquitoNR() : mosquitonr() {};
    virtual ~RGYFilterParamMosquitoNR() {};
    virtual tstring print() const override { return mosquitonr.print(); };
};

class RGYFilterMosquitoNR : public RGYFilter {
public:
    RGYFilterMosquitoNR(shared_ptr<RGYOpenCLContext> context);
    virtual ~RGYFilterMosquitoNR();
    virtual RGY_ERR init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) override;
protected:
    virtual RGY_ERR run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) override;
    virtual void close() override;

    RGY_ERR procPlane(RGYFrameInfo& dst, const RGYFrameInfo& src, const VppMosquitoNR& settings,
        RGYOpenCLQueue& queue, const std::vector<RGYOpenCLEvent>& wait_events, RGYOpenCLEvent *event);

    RGYOpenCLProgramAsync m_program;
    std::unique_ptr<RGYCLBuf> m_smoothed;
    std::unique_ptr<RGYCLBuf> m_originalVerticalLow;
    std::unique_ptr<RGYCLBuf> m_smoothedVerticalLow;
    std::unique_ptr<RGYCLBuf> m_smoothedVerticalHigh;
    std::unique_ptr<RGYCLBuf> m_mixedLow;
    std::unique_ptr<RGYCLBuf> m_horizontalHigh;
    std::unique_ptr<RGYCLBuf> m_restoredVerticalLow;
};
