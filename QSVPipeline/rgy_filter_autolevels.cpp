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

#include "rgy_filter_autolevels.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

namespace {
bool supportsAutoLevels(RGY_CSP csp) {
    const auto chroma = RGY_CSP_CHROMA_FORMAT[csp];
    const auto planes = RGY_CSP_PLANES[csp];
    return !rgy_csp_has_alpha(csp)
        && (chroma == RGY_CHROMAFMT_YUV420 || chroma == RGY_CHROMAFMT_YUV422 || chroma == RGY_CHROMAFMT_YUV444)
        && (planes == 3 || csp == RGY_CSP_NV12 || csp == RGY_CSP_P010
            || csp == RGY_CSP_NV16 || csp == RGY_CSP_P210);
}
}

RGYFilterAutoLevels::RGYFilterAutoLevels(shared_ptr<RGYOpenCLContext> context) :
    RGYFilter(context) {
    m_name = _T("autolevels");
    m_pathThrough = FILTER_PATHTHROUGH_NONE;
}

RGYFilterAutoLevels::~RGYFilterAutoLevels() {
    close();
}

RGY_ERR RGYFilterAutoLevels::init(shared_ptr<RGYFilterParam> param, shared_ptr<RGYLog> log) {
    m_pLog = log;
    auto prm = std::dynamic_pointer_cast<RGYFilterParamAutoLevels>(param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    const auto &input = prm->frameIn;
    const auto &p = prm->autolevels;
    const int storageBitDepth = RGY_CSP_BIT_DEPTH[input.csp];
    // P010経路では10bitの信号が16bitのOpenCLバッファに格納される。
    const int bitDepth = prm->sampleBitDepth > 0 ? prm->sampleBitDepth : storageBitDepth;
    if (!supportsAutoLevels(input.csp) || bitDepth < 8 || storageBitDepth < bitDepth || storageBitDepth > 16
        || input.mem_type != RGY_MEM_TYPE_GPU) {
        AddMessage(RGY_LOG_ERROR, _T("autolevels requires planar or semiplanar 8–16 bit YUV in OpenCL buffers: %s.\n"), RGY_CSP_NAMES[input.csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    const auto inRange = [](double value, double low, double high) { return value >= low && value <= high; };
    const auto validLevel = [&](int value) { return inRange(value, -1, 255); };
    if (p.radius < 0 || p.radius > (std::numeric_limits<int>::max)() - 2
        || p.scene_thresh < 0 || p.scene_thresh > 255 || p.sc2_thresh < 0 || p.sc2_thresh > 256
        || !(p.sc2_perc >= 0.0 && p.sc2_perc < 100.0)
        || !inRange(p.ignore_low, 0.0, 0.45) || !inRange(p.ignore_high, 0.0, 0.45)
        || !std::isfinite(p.gamma) || p.gamma <= 0.0 || !(p.midpoint > 0.0 && p.midpoint < 1.0)
        || !inRange(p.gammax, 1.0, 10.0) || (p.gammin != -1.0 && !inRange(p.gammin, 0.1, 1.0))
        || (p.min_range != 0 && !inRange(p.min_range, 64, 128))
        || p.border < 0 || p.border_l < 0 || p.border_r < 0 || p.border_t < 0 || p.border_b < 0
        || !validLevel(p.input_low) || !validLevel(p.input_high)
        || !validLevel(p.output_low) || !validLevel(p.output_high)
        || (p.input_low >= 0 && p.input_high >= 0 && p.input_low >= p.input_high)) {
        AddMessage(RGY_LOG_ERROR, _T("invalid autolevels parameters.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const int left = std::max(p.border, p.border_l);
    const int right = std::max(p.border, p.border_r);
    const int top = std::max(p.border, p.border_t);
    const int bottom = std::max(p.border, p.border_b);
    if (left >= input.width || right >= input.width - left
        || top >= input.height || bottom >= input.height - top) {
        AddMessage(RGY_LOG_ERROR, _T("autolevels borders must leave a nonempty luma region.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    resetTemporalState();
    m_frames.clear();
    m_histogram.reset();
    m_bitDepth = bitDepth;
    m_binShift = std::max(0, bitDepth - 12);
    m_bins = 1 << (bitDepth - m_binShift);
    m_max = (1 << bitDepth) - 1;
    m_left = left;
    m_top = top;
    m_width = input.width - left - right;
    m_height = input.height - top - bottom;
    if ((uint64_t)m_width * m_height > (std::numeric_limits<cl_uint>::max)()) {
        return RGY_ERR_INVALID_PARAM;
    }
    const bool fullRange = prm->vui.colorrange == RGY_COLORRANGE_FULL;
    const auto scale = [&](int value) {
        if (value < 0) {
            return value;
        }
        return fullRange ? (value * m_max + 127) / 255 : value << (bitDepth - 8);
    };
    m_sceneThreshold = scale(p.scene_thresh);
    m_pixelThreshold = scale(p.sc2_thresh);
    m_minRange = scale(p.min_range);
    m_inputLow = scale(p.input_low);
    m_inputHigh = scale(p.input_high);
    m_outputLow = scale(p.output_low >= 0 ? p.output_low : (fullRange ? 0 : 16));
    m_outputHigh = scale(p.output_high >= 0 ? p.output_high : (fullRange ? 255 : 235));
    if (prm->vui.transfer == RGY_TRANSFER_ST2084 || prm->vui.transfer == RGY_TRANSFER_ARIB_B67) {
        AddMessage(RGY_LOG_WARN, _T("autolevels applies SDR level adjustment to PQ/HLG input.\n"));
    }

    const auto options = strsprintf("-D Type=%s -D BINS=%d -D BIN_SHIFT=%d -D MAX_VALUE=%d -D SAMPLE_SHIFT=%d",
        storageBitDepth > 8 ? "ushort" : "uchar", m_bins, m_binShift, m_max, storageBitDepth - bitDepth);
    if (options != m_buildOptions) {
        m_program.set(m_cl->buildResourceAsync(_T("RGY_FILTER_AUTOLEVELS_CL"), _T("EXE_DATA"), options.c_str()));
        m_buildOptions = options;
    }
    prm->frameOut = input;
    prm->bOutOverwrite = false;
    const auto err = AllocFrameBuf(prm->frameOut, 1);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    for (int plane = 0; plane < RGY_CSP_PLANES[input.csp]; plane++) {
        prm->frameOut.pitch[plane] = m_frameBuf[0]->frame.pitch[plane];
    }

    try {
        const size_t histogramSize = m_bins + 1;
        const size_t lutSize = 2 * (m_max + 1);
        m_histogram = m_cl->createBuffer(histogramSize * sizeof(cl_uint));
        if (!m_histogram) {
            return RGY_ERR_MEMORY_ALLOC;
        }
        for (auto &lut : m_luts) {
            lut.buffer = m_cl->createBuffer(lutSize * sizeof(cl_ushort), CL_MEM_READ_ONLY);
            if (!lut.buffer) {
                return RGY_ERR_MEMORY_ALLOC;
            }
            lut.values.resize(lutSize);
        }
    } catch (const std::bad_alloc &) {
        return RGY_ERR_MEMORY_ALLOC;
    }
    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterAutoLevels::enqueueStats(const RGYFrameInfo *input, RGYOpenCLQueue &queue,
                                         const std::vector<RGYOpenCLEvent> &waitEvents, RGYOpenCLEvent *event) {
    const auto &p = static_cast<const RGYFilterParamAutoLevels &>(*m_param).autolevels;
    // 短い入力でも半径分を先払いせず、入力到着順に必要な画像だけを確保する。
    if ((size_t)m_inputCount == m_frames.size() && m_frames.size() < (size_t)p.radius + STATS_READBACK_LAG + 2) {
        auto image = m_cl->createFrameBuffer(*input);
        if (!image) {
            return RGY_ERR_MEMORY_ALLOC;
        }
        try {
            m_frames.push_back({ std::move(image), std::vector<cl_uint>(m_bins + 1), RGYOpenCLEvent() });
        } catch (const std::bad_alloc &) {
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    auto &current = slot(m_inputCount);
    auto &cached = current.image->frame;
    const auto &prev = m_inputCount > 0 ? slot(m_inputCount - 1).image->frame : cached;
    // キュー内の順序でコピー、初期化、集計、読み戻しをつなぐ。
    auto err = m_cl->copyFrame(&cached, input, nullptr, queue, waitEvents, nullptr, RGYFrameCopyMode::FRAME, "autolevels.cache");
    if (err != RGY_ERR_NONE) {
        return err;
    }
    copyFramePropWithoutRes(&cached, input);
    const cl_uint zero = 0;
    err = m_cl->setBuf(&zero, sizeof(zero), current.histogram.size() * sizeof(cl_uint), m_histogram.get(), queue);
    if (err != RGY_ERR_NONE) {
        return err;
    }

    const int comparePrev = m_inputCount > 0 && p.sc2_thresh < 256;
    err = m_program.get()->kernel("autolevels_stats")
        .config(queue, RGYWorkSize(32, 8), RGYWorkSize((m_width + 3LL) / 4, m_height))
        .launch((cl_mem)cached.ptr[0], cached.pitch[0], (cl_mem)prev.ptr[0], prev.pitch[0],
            m_left, m_top, m_width, m_height, comparePrev, m_pixelThreshold, m_histogram->mem());
    if (err != RGY_ERR_NONE) {
        return err;
    }
    const auto clerr = clEnqueueReadBuffer(queue.get(), m_histogram->mem(), CL_FALSE, 0,
        current.histogram.size() * sizeof(cl_uint), current.histogram.data(), 0, nullptr, current.readDone.reset_ptr());
    if (clerr != CL_SUCCESS) {
        return err_cl_to_rgy(clerr);
    }
    if (event) {
        *event = current.readDone;
    }
    m_inputCount++;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterAutoLevels::resolveStats(int64_t last) {
    const auto &p = static_cast<const RGYFilterParamAutoLevels &>(*m_param).autolevels;
    const auto pixels = (uint64_t)m_width * m_height;
    const auto ignoreLow = (uint64_t)std::floor(pixels * p.ignore_low);
    const auto ignoreHigh = (uint64_t)std::floor(pixels * p.ignore_high);
    for (int64_t frame = m_statsStart + (int64_t)m_stats.size(); frame <= last; frame++) {
        auto &current = slot(frame);
        const auto err = current.readDone.wait();
        if (err != RGY_ERR_NONE) {
            return err;
        }
        current.readDone.reset();

        const auto &hist = current.histogram;
        int low = 0, high = m_bins - 1;
        uint64_t count = 0;
        while ((count += hist[low]) <= ignoreLow) {
            low++;
        }
        count = 0;
        while ((count += hist[high]) <= ignoreHigh) {
            high--;
        }

        uint64_t samples = 0, sum = 0;
        for (int bin = low; bin <= high; bin++) {
            samples += hist[bin];
            sum += (uint64_t)hist[bin] * (bin << m_binShift);
        }
        FrameStats result{ low << m_binShift, high << m_binShift, (double)sum / samples, false };
        if (frame > 0) {
            const auto &prev = m_stats.back();
            result.sceneStart = (std::abs(prev.min - result.min) >= m_sceneThreshold
                || std::abs(prev.max - result.max) >= m_sceneThreshold
                || std::abs(prev.mean - result.mean) >= 0.5 * m_sceneThreshold)
                && (p.sc2_thresh == 256 || 100.0 * hist[m_bins] / pixels > p.sc2_perc);
        }
        m_stats.push_back(result);
    }
    return RGY_ERR_NONE;
}

void RGYFilterAutoLevels::makeLut(int64_t first, int64_t last, std::vector<cl_ushort> &values) {
    const auto &p = static_cast<const RGYFilterParamAutoLevels &>(*m_param).autolevels;
    for (int64_t frame = m_outputCount; frame > first; frame--) {
        if (stats(frame).sceneStart) {
            first = frame;
            break;
        }
    }
    for (int64_t frame = m_outputCount + 1; frame <= last; frame++) {
        if (stats(frame).sceneStart) {
            last = frame - 1;
            break;
        }
    }
    double lo = 0.0, hi = 0.0, mean = 0.0;
    for (int64_t frame = first; frame <= last; frame++) {
        const auto &s = stats(frame);
        lo += s.min;
        hi += s.max;
        mean += s.mean;
    }
    const auto count = (double)(last - first + 1);
    lo = m_inputLow >= 0 ? m_inputLow : (p.autolevel ? lo / count : 0.0);
    hi = m_inputHigh >= 0 ? m_inputHigh : (p.autolevel ? hi / count : m_max);
    double gamma = p.gamma;
    const int shift = m_bitDepth - 8;
    if (p.autogamma) {
        const auto meanNorm = clamp(mean / count, (double)(1 << shift), (double)(254 << shift)) / m_max;
        gamma = clamp(std::log(meanNorm) / std::log(p.midpoint), 0.1, 10.0);
        gamma = clamp(gamma, p.gammin < 0.0 ? 1.0 / p.gammax : p.gammin, p.gammax);
    }
    const auto &current = stats(m_outputCount);
    const int range = current.max - current.min;
    if (range < m_minRange) {
        const double f = (double)range / m_minRange;
        if (m_inputLow < 0) {
            lo *= f;
        }
        if (m_inputHigh < 0) {
            hi = m_max - (m_max - hi) * f;
        }
        gamma = (gamma - 1.0) * f + 1.0;
    }
    const int low = (int)std::lround(lo);
    const int high = (int)std::lround(hi);
    const int inputRange = std::max(1, std::abs(high - low));
    const int direction = high < low ? -1 : 1;
    const int outputRange = m_outputHigh - m_outputLow;
    const int chromaMid = 128 << shift;
    const double inverseGamma = 1.0 / gamma;
    // 線形変換では整数の有理数を丸め、端数がちょうど0.5のときも浮動小数点の誤差を避ける。
    const auto roundRatio = [inputRange](int64_t numerator) {
        const int64_t rounded = (std::abs(numerator) + inputRange / 2) / inputRange;
        return numerator < 0 ? -rounded : rounded;
    };
    auto *chroma = values.data() + m_max + 1;
    for (int x = 0; x <= m_max; x++) {
        const int level = clamp(direction * (x - low), 0, inputRange);
        if (gamma == 1.0) {
            values[x] = (cl_ushort)roundRatio((int64_t)level * outputRange + (int64_t)m_outputLow * inputRange);
        } else {
            const double normalized = (double)level / inputRange;
            const double luma = level == 0 || level == inputRange ? normalized : std::pow(normalized, inverseGamma);
            values[x] = (cl_ushort)clamp(std::lround(luma * outputRange + m_outputLow), 0L, (long)m_max);
        }
        const int64_t difference = roundRatio((int64_t)(x - chromaMid) * outputRange * direction);
        chroma[x] = (cl_ushort)std::clamp<int64_t>(difference + chromaMid, 0, m_max);
    }
}

RGY_ERR RGYFilterAutoLevels::applyLut(RGYFrameInfo *dst, const RGYFrameInfo *src, LutSlot &lut,
                                     RGYOpenCLQueue &queue, RGYOpenCLEvent *event) {
    // IN ORDERキューなので同じ面の前回の適用後にデバイス側のLUTを書き換える。
    const auto clerr = clEnqueueWriteBuffer(queue.get(), lut.buffer->mem(), CL_FALSE, 0,
        lut.values.size() * sizeof(cl_ushort), lut.values.data(), 0, nullptr, lut.writeDone.reset_ptr());
    if (clerr != CL_SUCCESS) {
        return err_cl_to_rgy(clerr);
    }
    const int planes = RGY_CSP_PLANES[src->csp];
    const auto srcU = getPlane(src, RGY_PLANE_U);
    const auto dstU = getPlane(dst, RGY_PLANE_U);
    const auto srcV = planes == 3 ? getPlane(src, RGY_PLANE_V) : srcU;
    const auto dstV = planes == 3 ? getPlane(dst, RGY_PLANE_V) : dstU;
    return m_program.get()->kernel("autolevels_apply")
        .config(queue, RGYWorkSize(32, 8, 1), RGYWorkSize(src->width, src->height, planes), event)
        .launch((cl_mem)dst->ptr[0], dst->pitch[0], (cl_mem)src->ptr[0], src->pitch[0],
            (cl_mem)dstU.ptr[0], dstU.pitch[0], (cl_mem)srcU.ptr[0], srcU.pitch[0],
            (cl_mem)dstV.ptr[0], dstV.pitch[0], (cl_mem)srcV.ptr[0], srcV.pitch[0],
            src->width, src->height, srcU.width, srcU.height, lut.buffer->mem());
}

RGY_ERR RGYFilterAutoLevels::run_filter(const RGYFrameInfo *input, RGYFrameInfo **outputs, int *outputCount,
                                       RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &waitEvents,
                                       RGYOpenCLEvent *event) {
    *outputCount = 0;
    if (!m_program.get()) {
        return RGY_ERR_OPENCL_CRUSH;
    }
    const auto &prm = static_cast<const RGYFilterParamAutoLevels &>(*m_param);
    const int radius = prm.autolevels.radius;
    const bool draining = !input || !input->ptr[0];
    if (!draining) {
        if (cmpFrameInfoCspResolution(input, &prm.frameIn)) {
            AddMessage(RGY_LOG_ERROR, _T("autolevels input format changed without reinitialization.\n"));
            return RGY_ERR_INVALID_VIDEO_PARAM;
        }
        const auto err = enqueueStats(input, queue, waitEvents, event);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        // 統計の窓は据え置き、読み戻しに着手したばかりのフレームをここで待たない。
        if (m_inputCount - m_outputCount <= radius + STATS_READBACK_LAG) {
            return RGY_ERR_NONE;
        }
    } else if (m_outputCount == m_inputCount) {
        return RGY_ERR_NONE;
    }

    const int64_t first = std::max<int64_t>(0, m_outputCount - radius);
    const int64_t last = std::min(m_inputCount - 1, m_outputCount + radius);
    auto err = resolveStats(last);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    auto &lut = m_luts[(size_t)m_outputCount % m_luts.size()];
    if (lut.writeDone()) {
        // この面を再利用するときだけ、ホスト側のLUTが転送済みであることを確認する。
        err = lut.writeDone.wait();
        if (err != RGY_ERR_NONE) {
            return err;
        }
    }
    makeLut(first, last, lut.values);
    auto &src = slot(m_outputCount).image->frame;
    auto *dst = outputs[0] ? outputs[0] : &m_frameBuf[0]->frame;
    err = applyLut(dst, &src, lut, queue, event);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    copyFramePropWithoutRes(dst, &src);
    src.dataList.clear();
    outputs[0] = dst;
    *outputCount = 1;
    m_outputCount++;

    // 次フレームの窓の左端と、シーン判定に使う直前の統計を残す。
    const int64_t keepFrom = std::min(m_outputCount - radius, last);
    while (m_statsStart < keepFrom) {
        m_stats.pop_front();
        m_statsStart++;
    }
    return RGY_ERR_NONE;
}

void RGYFilterAutoLevels::resetTemporalState() {
    for (auto &frame : m_frames) {
        if (frame.readDone()) {
            frame.readDone.wait();
            frame.readDone.reset();
        }
        frame.image->frame.dataList.clear();
    }
    for (auto &lut : m_luts) {
        if (lut.writeDone()) {
            lut.writeDone.wait();
            lut.writeDone.reset();
        }
    }
    m_stats.clear();
    m_statsStart = m_inputCount = m_outputCount = 0;
}

void RGYFilterAutoLevels::close() {
    resetTemporalState();
    m_frames.clear();
    m_frameBuf.clear();
    m_histogram.reset();
    for (auto &lut : m_luts) {
        lut.buffer.reset();
        lut.values.clear();
    }
}
