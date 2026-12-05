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

#include <array>
#include <deque>
#include "rgy_filter_cl.h"

class RGYFilterParamAutoLevels : public RGYFilterParam {
public:
    VppAutoLevels autolevels;
    VideoVUIInfo vui;
    int sampleBitDepth = 0;

    tstring print() const override { return autolevels.print(); }
};

class RGYFilterAutoLevels : public RGYFilter {
public:
    RGYFilterAutoLevels(shared_ptr<RGYOpenCLContext> context);
    ~RGYFilterAutoLevels() override;
    RGY_ERR init(shared_ptr<RGYFilterParam> param, shared_ptr<RGYLog> log) override;
    void resetTemporalState() override;

protected:
    RGY_ERR run_filter(const RGYFrameInfo *input, RGYFrameInfo **outputs, int *outputCount,
                       RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &waitEvents,
                       RGYOpenCLEvent *event) override;
    void close() override;

private:
    static constexpr int STATS_READBACK_LAG = 2;

    struct FrameSlot {
        std::unique_ptr<RGYCLFrame> image;
        std::vector<cl_uint> histogram;
        RGYOpenCLEvent readDone;
    };

    struct LutSlot {
        std::unique_ptr<RGYCLBuf> buffer;
        std::vector<cl_ushort> values;
        RGYOpenCLEvent writeDone;
    };

    struct FrameStats {
        int min;
        int max;
        double mean;
        bool sceneStart;
    };

    FrameSlot &slot(int64_t frame) { return m_frames[frame % m_frames.size()]; }
    const FrameStats &stats(int64_t frame) const { return m_stats[frame - m_statsStart]; }
    RGY_ERR enqueueStats(const RGYFrameInfo *input, RGYOpenCLQueue &queue,
                         const std::vector<RGYOpenCLEvent> &waitEvents, RGYOpenCLEvent *event);
    RGY_ERR resolveStats(int64_t last);
    void makeLut(int64_t first, int64_t last, std::vector<cl_ushort> &values);
    RGY_ERR applyLut(RGYFrameInfo *dst, const RGYFrameInfo *src, LutSlot &lut, RGYOpenCLQueue &queue, RGYOpenCLEvent *event);

    RGYOpenCLProgramAsync m_program;
    std::string m_buildOptions;
    std::vector<FrameSlot> m_frames;
    std::deque<FrameStats> m_stats;
    std::unique_ptr<RGYCLBuf> m_histogram;
    std::array<LutSlot, STATS_READBACK_LAG + 2> m_luts;

    int64_t m_inputCount = 0;
    int64_t m_outputCount = 0;
    int64_t m_statsStart = 0;
    int m_bitDepth = 0;
    int m_binShift = 0;
    int m_bins = 0;
    int m_max = 0;
    int m_left = 0;
    int m_top = 0;
    int m_width = 0;
    int m_height = 0;
    int m_sceneThreshold = 0;
    int m_pixelThreshold = 0;
    int m_minRange = 0;
    int m_inputLow = -1;
    int m_inputHigh = -1;
    int m_outputLow = 0;
    int m_outputHigh = 0;
};
