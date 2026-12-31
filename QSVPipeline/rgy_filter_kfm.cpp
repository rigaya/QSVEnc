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

#include "rgy_filter_kfm.h"
#include "rgy_filter_rtgmc.h"
#include "rgy_filter_degrain.h"
#include "rgy_filesystem.h"
#include "rgy_opencl_perf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <exception>
#include <limits>

static const std::array<const TCHAR *, 7> KFM_RESOURCE_NAMES = {
    _T("RGY_FILTER_KFM_PAD_CL"),
    _T("RGY_FILTER_KFM_STATIC_CL"),
    _T("RGY_FILTER_KFM_ANALYZE_CL"),
    _T("RGY_FILTER_KFM_RENDER_CL"),
    _T("RGY_FILTER_KFM_MASK_CL"),
    _T("RGY_FILTER_KFM_SWITCH_CL"),
    _T("RGY_FILTER_KFM_UCF_CL"),
};

enum KfmProgramIndex {
    KFM_PROG_PAD = 0,
    KFM_PROG_STATIC,
    KFM_PROG_ANALYZE,
    KFM_PROG_RENDER,
    KFM_PROG_MASK,
    KFM_PROG_SWITCH,
    KFM_PROG_UCF,
};

namespace {
static constexpr int KFM_SOURCE_VPAD = 4;
static constexpr int KFM_FMCOUNT_PAIRS = 9;
static constexpr int KFM_FMCOUNT_COUNT = KFM_FMCOUNT_PAIRS * 2;
static constexpr int KFM_FMCOUNT_SOURCE_FRAMES = KFM_FMCOUNT_PAIRS + 2;
static constexpr int KFM_FMCOUNT_ASYNC_DELAY_CYCLES = 1;
static constexpr int KFM_THRESH_MOVE_Y = 20;
static constexpr int KFM_THRESH_SHIMA_Y = 12;
static constexpr int KFM_THRESH_MOVE_C = 24;
static constexpr int KFM_THRESH_SHIMA_C = 16;
static constexpr int KFM_CLEAN_THRESH_Y = 10;
static constexpr int KFM_CLEAN_THRESH_C = 8;
static constexpr int KFM_REMOVE_COMBE_THRESH_Y = 6;
static constexpr int KFM_REMOVE_COMBE_THRESH_C = 6;
static constexpr int KFM_SWITCH_FLAG_THRESH_Y = 60;
static constexpr int KFM_SWITCH_FLAG_THRESH_C = 80;
static constexpr int KFM_REALTIMEPLUS_SOURCE_CACHE_MARGIN = 64;
static constexpr int KFM_REALTIMEPLUS_DEINT60_CACHE_MARGIN = KFM_REALTIMEPLUS_SOURCE_CACHE_MARGIN * 2;
static constexpr int KFM_VFR_SOURCE_TRIM_LOOKBEHIND = 8;
static constexpr int KFM_VFR_DEINT60_TRIM_LOOKBEHIND = 16;
static constexpr int KFM_MAX_OUTPUT_FRAMES = 16;
static constexpr int KFM_UCF_NOISE_LIMIT_NMIN = 1;
static constexpr int KFM_UCF_NOISE_LIMIT_RANGE = 128;
static constexpr int KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY = 2;
// UCFレーンの出力遅延を補う先読みsource数。
static constexpr int KFM_UCF_LANE_FEED_LOOKAHEAD = 2;
// UCFの需要駆動RTGMCが短い巻き戻しを行える余裕を残す。
// 512フレーム保持は1080iで数GBの常駐を招くため、realtime+の履歴余裕2個分に抑える。
static constexpr int KFM_UCF_LAZY_SOURCE_CACHE_MARGIN = KFM_REALTIMEPLUS_SOURCE_CACHE_MARGIN * 2;
static constexpr size_t KFM_CLEAN_SUPER_CACHE_SIZE = 32;
static constexpr size_t KFM_MASK_PREFETCH_DEPTH = 12;
static constexpr size_t KFM_MASK_PREFETCH_CACHE_MAX = 24;
static constexpr double KFM_UCF_GAUSS_P = 2.5;
static constexpr double KFM_UCF_GAUSS_CROP_EPS = 0.0001;

static int64_t kfmProfileNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

template<typename TStats, typename TCounter>
class KfmProfileScope {
public:
    KfmProfileScope(TStats& stats, TCounter& counter, int items = 0)
        : m_stats(stats), m_counter(counter), m_startNs(stats.enabled ? kfmProfileNowNs() : 0), m_items(items) {};
    ~KfmProfileScope() {
        if (m_startNs > 0) {
            m_counter.add(kfmProfileNowNs() - m_startNs, m_items);
        }
    }
private:
    TStats& m_stats;
    TCounter& m_counter;
    int64_t m_startNs;
    int m_items;
};

static void resetKfmFrameState(RGYFrameInfo& frame) {
    frame.timestamp = 0;
    frame.duration = 0;
    frame.picstruct = RGY_PICSTRUCT_UNKNOWN;
    frame.flags = RGY_FRAME_FLAG_NONE;
    frame.inputFrameId = -1;
    frame.dataList.clear();
}

static double kfmUcfGaussValue(const double value, const double p) {
    const auto param = std::min(std::max(p, 0.1), 100.0);
    return std::pow(2.0, -(param * 0.1) * value * value);
}

static int kfmFrameParity(const RGYFrameInfo *frame) {
    return (frame && (frame->picstruct & RGY_PICSTRUCT_BFF)) ? 0 : 1;
}

static int kfmFloorDiv2(const int value) {
    const int q = value / 2;
    return q - ((value < 0 && (value & 1)) ? 1 : 0);
}

static bool kfmCspHasInterleavedUV(const RGY_CSP csp) {
    return csp == RGY_CSP_NV12 || csp == RGY_CSP_P010
        || csp == RGY_CSP_NV16 || csp == RGY_CSP_P210;
}

static const char *kfmUcfKernelName(VppKfmMode mode) {
    switch (mode) {
    case VppKfmMode::P60:
        return "kernel_kfm_ucf_60";
    case VppKfmMode::P24:
        return "kernel_kfm_ucf_24";
    case VppKfmMode::VFR:
    default:
        return "kernel_kfm_ucf_param";
    }
}

static RGYFrameInfo *kfmDebugStageFrame(VppKfmDebugStage stage, RGYFrameInfo *switchFlag, RGYFrameInfo *containsCombe, RGYFrameInfo *combeMask) {
    switch (stage) {
    case VppKfmDebugStage::SwitchFlag:
        return switchFlag;
    case VppKfmDebugStage::ContainsCombe:
        return containsCombe;
    case VppKfmDebugStage::CombeMask:
        return combeMask;
    case VppKfmDebugStage::None:
    default:
        return nullptr;
    }
}

static int kfmDepthScale(RGY_CSP csp) {
    return 1 << std::max(0, RGY_CSP_BIT_DEPTH[csp] - 8);
}

static int kfmPow2Shift(int scale) {
    if (scale <= 0 || (scale & (scale - 1)) != 0) {
        return -1;
    }
    int shift = 0;
    while ((1 << shift) < scale) {
        shift++;
    }
    return shift;
}

static bool kfmDeint60BranchEnabled() {
    const char *env = std::getenv("QSVENC_KFM_ENABLE_DEINT60_BRANCH");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
}

static bool kfmForceEagerRtgmc() {
    const char *env = std::getenv("QSVENC_KFM_FORCE_EAGER_RTGMC");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static bool kfmDisableCCDuration() {
    const char *env = std::getenv("QSVENC_KFM_DISABLE_CC_DURATION");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static bool kfmUcfNoGaussForTest() {
    const char *env = std::getenv("QSVENC_KFM_UCF_NO_GAUSS");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

static void kfmEraseRtgmcSearchLumaFrameData(RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    // RTGMC search luma is a shared_ptr side-data to a pooled frame. KFM keeps
    // source/UCF work frames in caches, so carrying it here prevents pool reuse.
    frame->dataList.erase(std::remove_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return data && data->dataType() == RGY_FRAME_DATA_RTGMC_SEARCH_LUMA;
    }), frame->dataList.end());
}

static bool kfmUseFusedFMCount() {
    const char *env = std::getenv("QSVENC_KFM_FMCOUNT_FUSED");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUseFusedSwitchFlagBinaryExtend() {
    const char *env = std::getenv("QSVENC_KFM_SWITCH_FLAG_BINARY_EXTEND_FUSED");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUseFusedCleanSuper() {
    const char *env = std::getenv("QSVENC_KFM_CLEAN_SUPER_FUSED");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUseCleanSuperCache() {
    const char *env = std::getenv("QSVENC_KFM_CLEAN_SUPER_CACHE");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUseLazyCombeMask() {
    const char *env = std::getenv("QSVENC_KFM_LAZY_COMBE_MASK");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static bool kfmUseFusedUcfPreprocess() {
    const char *env = std::getenv("QSVENC_KFM_UCF_PREPROCESS_FUSED");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    return _stricmp(env, "0") != 0 && _stricmp(env, "false") != 0 && _stricmp(env, "off") != 0;
}

static std::string kfmStageDumpName(const char *stage) {
    std::string name = (stage && stage[0]) ? stage : "stage";
    for (auto& c : name) {
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            c = '_';
        }
    }
    return name + ".y4m";
}

struct KfmUcfCalcDumpInfo {
    const char *classification;
    double fieldDiff;
    double diff;
};

static double kfmUcfCalcNoiseDiff(const RGYKFM::UCFNoiseMeta& meta, const RGYKFM::DecombUCFParam& param,
    const RGYKFM::NoiseResult *result0, const RGYKFM::NoiseResult *result1, bool second) {
    const double noisepixels = static_cast<double>(meta.noisew) * meta.noiseh;
    const double noisepixelsUV = static_cast<double>(meta.noiseUVw) * meta.noiseUVh * 2.0;

    const double noise_t_y = (second ? result0[0].noise1 : result0[0].noise0) / noisepixels;
    const double noise_t_uv = (second ? result0[1].noise1 : result0[1].noise0) / noisepixelsUV;
    const double noise_b_y = (second ? result1[0].noise0 : result0[0].noise1) / noisepixels;
    const double noise_b_uv = (second ? result1[1].noise0 : result0[1].noise1) / noisepixelsUV;
    const double diff1_y = noise_t_y - noise_b_y;
    const double diff1_uv = noise_t_uv - noise_b_uv;

    double diff1 = 0.0;
    if (param.chroma == 0) {
        diff1 = diff1_y;
    } else if (param.chroma == 1) {
        diff1 = diff1_uv;
    } else {
        diff1 = (diff1_y + diff1_uv) / 2.0;
    }

    const double absdiff1 = std::abs(diff1);
    return absdiff1 < 1.8 ? diff1 * 10.0
        : absdiff1 < 5.0 ? diff1 * 5.0 + (diff1 / absdiff1) * 9.0
        : absdiff1 < 10.0 ? diff1 * 2.0 + (diff1 / absdiff1) * 24.0
        : diff1 + (diff1 / absdiff1) * 34.0;
}

static KfmUcfCalcDumpInfo kfmUcfCalcDumpInfo(const RGYKFM::UCFNoiseMeta& meta, const RGYKFM::NoiseResult *result0,
    const RGYKFM::NoiseResult *result1, bool second) {
    RGYKFM::DecombUCFParam param;
    const auto classification = RGYKFM::CalcDecombUCF(&meta, &param, result0, result1, second);
    const double pixels = static_cast<double>(meta.srcw) * meta.srch;
    const double fieldDiff = (second
        ? static_cast<double>(result0[0].diff1 + result0[1].diff1)
        : static_cast<double>(result0[0].diff0 + result0[1].diff0)) / (6.0 * pixels) * 100.0;
    return { RGYKFM::decombUCFResultToString(classification), fieldDiff, kfmUcfCalcNoiseDiff(meta, param, result0, result1, second) };
}
}

tstring RGYFilterParamKfm::print() const {
    return kfm.print();
}

RGYFilterKfm::RGYFilterKfm(shared_ptr<RGYOpenCLContext> context) :
    RGYFilter(context),
    m_programs(),
    m_rtgmc(),
    m_deint60Rtgmc(),
    m_before60Rtgmc(),
    m_after60Rtgmc(),
    m_nrFilter(),
    m_analyzer(),
    m_kfmFramePool(),
    m_kfmSourceSlotFree(),
    m_kfmSourceSlotRetired(),
    m_sourceCache(),
    m_deint60Lane(),
    m_before60Lane(),
    m_after60Lane(),
    m_ucfNoiseCache(),
    m_pendingUcfNoiseResults(),
    m_fmCountBufPool(),
    m_ucfNoiseResultBufPool(),
    m_ucfNoisePartialBuf(),
    m_ucfNoisePartialEvent(),
    m_activeUcfNoiseBatch(),
    m_ucfNoiseBatchBufPool(),
    m_ucfNoiseResultCache(),
    m_pendingUcfNoiseDump(),
    m_staticFlag(),
    m_staticFlagCacheKey(),
    m_staticFlagCacheEvent(),
    m_staticFlagCacheValid(false),
    m_staticWorkFrames(),
    m_analyzeFlags(),
    m_pendingFMCounts(),
    m_previousFMCounts(),
    m_previousFMCountCycle(-1),
    m_pendingVfrOutputs(),
    m_telecineSuperRaw(),
    m_telecineSuperFrames(),
    m_telecineSuperNeighborFrames(),
    m_cleanSuperCache(),
    m_cleanSuperCacheGeneration(0),
    m_switchFlagFrames(),
    m_containsCombeFrames(),
    m_combeMaskFrames(),
    m_patchCombeFrames(),
    m_ucfNoiseFieldFrames(),
    m_ucfNoiseGaussTmpFrames(),
    m_ucfNoiseGaussFrames(),
    m_ucfNoiseGaussVert(),
    m_ucfNoiseGaussHori(),
    m_switchFlagWork(),
    m_switchFlagWorkEvent(),
    m_containsCombeCount(),
    m_containsCombeCountUnmapEvent(),
    m_fpResult(nullptr),
    m_fpFMCount(nullptr),
    m_fpTimecode(nullptr),
    m_fpSwitchDuration(nullptr),
    m_switchDurationNext60(0),
    m_fpFrameInfo(nullptr),
    m_fpContainsCombe(nullptr),
    m_fpUcfNoise(nullptr),
    m_switchDurationPath(),
    m_switchTimecodePath(),
    m_stageDumpDir(),
    m_lastAnalyzeResult(),
    m_analyzerOutputResults(),
    m_analyzerMark60pCommitted(0),
    m_analyzerMark60pState(true),
    m_hasLastAnalyzeResult(false),
    m_analyzerFinalized(false),
    m_switchTimingDumped(false),
    m_analyzeSourceFrames(0),
    m_nextAnalyzeCycle(0),
    m_nextFMCountSubmitCycle(0),
    m_nextFMCountDumpFrame(0),
    m_cachedSourceFrames(0),
    m_nextSwitchN60(0),
    m_nextSwitchPts(0),
    m_switchPtsOffset(0),
    m_rffPrevSourceIndex(-1),
    m_rffPrevInputPts(-1),
    m_rffPrevFlags(RGY_FRAME_FLAG_NONE),
    m_rffAnchorOutputPts(0),
    m_rffRunIndex(0),
    m_rffLastOutputPts(-1),
    m_p24InputOriginPts(-1),
    m_p24InputEndPts(-1),
    m_p60LastProcessedSourceIndex(-1),
    m_p60LastRffSourceIndex(-1),
    m_p60LastRtgmcSourceIndex(-1),
    m_p60RtgmcFieldInSource(0),
    m_hasLastSwitchTiming(false),
    m_lastSwitchStart60(0),
    m_lastSwitchDuration60(0),
    m_lastSwitchStart120(0),
    m_lastSwitchIsFrame24(false),
    m_switchSingleFrameN60(),
    m_stageDumpFrameCounts(),
    m_stageDumpFrameIndices(),
    m_stageDumpTargetFrames(),
    m_nextTelecine24Frame(0),
    m_nextTelecine24Pts(0),
    m_telecine24OutputDurations(),
    m_telecineSuperBufferIndex(0),
    m_maskBranchBufferIndex(0),
    m_patchCombeBufferIndex(0),
    m_stageDumpMaxFrames(0),
    m_timecodeFrameIndex(0),
    m_outputBufferIndex(0),
    m_workFrameBuf(),
    m_workBufferIndex(0) {
    m_name = _T("kfm");
}

RGYFilterKfm::~RGYFilterKfm() {
    close();
}

RGYFilterKfm::KfmRtgmcLane::KfmRtgmcLane() :
    m_owner(nullptr),
    m_rtgmc(nullptr),
    m_stage(nullptr),
    m_cacheLabel(nullptr),
    m_dumpStaticFlag(false),
    m_cache(),
    m_intermediateGenerations(),
    m_submittedFrames(0),
    m_nextFeedSourceIndex(-1),
    m_nextOutputN60(0),
    m_hotUntilSourceIndex(-1),
    m_cacheFloorN60(0),
    m_feedCount(0),
    m_cacheCopyEvent() {
}

void RGYFilterKfm::KfmRtgmcLane::init(RGYFilterKfm *owner, RGYFilterRtgmc *rtgmc, const char *stage, const TCHAR *cacheLabel, bool dumpStaticFlag) {
    m_owner = owner;
    m_rtgmc = rtgmc;
    m_stage = stage;
    m_cacheLabel = cacheLabel;
    m_dumpStaticFlag = dumpStaticFlag;
    reset();
}

void RGYFilterKfm::KfmRtgmcLane::clear() {
    m_cache.clear();
    m_intermediateGenerations.clear();
    m_submittedFrames = 0;
    m_cacheCopyEvent = RGYOpenCLEvent();
}

void RGYFilterKfm::KfmRtgmcLane::reset() {
    clear();
    m_nextFeedSourceIndex = -1;
    m_nextOutputN60 = 0;
    m_hotUntilSourceIndex = -1;
    m_cacheFloorN60 = 0;
    m_feedCount = 0;
    m_resetCounts.fill(0);
}

RGY_ERR RGYFilterKfm::KfmRtgmcLane::feed(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, int *cachedFrames) {
    if (cachedFrames) {
        *cachedFrames = 0;
    }
    if (!m_rtgmc) {
        return RGY_ERR_NONE;
    }

    int rtgmcOutNum = 0;
    RGYFrameInfo *rtgmcOutFrames[8] = { 0 };
    RGYOpenCLEvent rtgmcEvent;
    if (frame && frame->ptr[0]) {
        m_feedCount++;
    }
    auto sts = m_rtgmc->filter(const_cast<RGYFrameInfo *>(frame), rtgmcOutFrames, &rtgmcOutNum, queue, wait_events, &rtgmcEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    // 通常投入・解析のみ・drainのいずれでも、遅れて出た中間データを元のsourceへ登録する。
    if (m_owner && m_rtgmc == m_owner->m_deint60Rtgmc.get()) {
        m_owner->captureDeint60Intermediates();
    }

    std::vector<RGYOpenCLEvent> cacheWaitEvents;
    if (rtgmcEvent() != nullptr) {
        cacheWaitEvents.push_back(rtgmcEvent);
    }
    for (int i = 0; i < rtgmcOutNum; i++) {
        RGYOpenCLEvent cacheEvent;
        sts = cacheFrame(rtgmcOutFrames[i], queue, cacheWaitEvents, &cacheEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (cacheEvent() != nullptr) {
            m_cacheCopyEvent = cacheEvent;
        }
        if (cachedFrames) {
            (*cachedFrames)++;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::KfmRtgmcLane::drain(RGYOpenCLQueue &queue, int maxDrainIterations, int *cachedFrames) {
    if (cachedFrames) {
        *cachedFrames = 0;
    }
    if (!m_rtgmc) {
        return RGY_ERR_NONE;
    }
    for (int iter = 0; !m_rtgmc->drainComplete(); iter++) {
        if (iter >= maxDrainIterations) {
            m_owner->AddMessage(RGY_LOG_ERROR, _T("KFM %s RTGMC drain did not complete after %d iterations.\n"), char_to_tstring(m_stage).c_str(), maxDrainIterations);
            return RGY_ERR_INVALID_CALL;
        }
        int drainedFrames = 0;
        auto sts = feed(nullptr, queue, {}, &drainedFrames);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (cachedFrames) {
            *cachedFrames += drainedFrames;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::KfmRtgmcLane::drainTo(int n60end, RGYOpenCLQueue &queue) {
    if (!m_rtgmc) {
        return RGY_ERR_NONE;
    }
    const auto maxDrainIterations = std::max(256, m_owner ? m_owner->m_cachedSourceFrames * 4 + 256 : 256);
    for (int iter = 0; m_nextOutputN60 < n60end && !m_rtgmc->drainComplete(); iter++) {
        if (iter >= maxDrainIterations) {
            m_owner->AddMessage(RGY_LOG_ERROR, _T("KFM %s RTGMC demand drain did not reach n60=%d after %d iterations.\n"),
                char_to_tstring(m_stage).c_str(), n60end, maxDrainIterations);
            return RGY_ERR_INVALID_CALL;
        }
        auto sts = feed(nullptr, queue, {});
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_nextOutputN60 = m_submittedFrames;
    }
    return (m_nextOutputN60 >= n60end) ? RGY_ERR_NONE : RGY_ERR_MORE_DATA;
}

RGY_ERR RGYFilterKfm::KfmRtgmcLane::ensureRange(int n60begin, int n60end, RGYOpenCLQueue &queue) {
    if (!m_rtgmc || n60begin >= n60end) {
        return RGY_ERR_NONE;
    }
    n60begin = std::max(0, n60begin);
    n60end = std::max(n60begin, n60end);

    int firstMissingN60 = -1;
    for (int n60 = n60begin; n60 < n60end; n60++) {
        if (!find(n60, nullptr)) {
            firstMissingN60 = n60;
            break;
        }
    }
    if (firstMissingN60 < 0) {
        return RGY_ERR_NONE;
    }

    const int sourceBegin = n60begin >> 1;
    const bool cold = m_nextFeedSourceIndex < 0;
    // 欠けている最初のフレームが現在の出力位置より先 (末尾欠けのみ) なら
    // 巻き戻し不要で前進 feed のキャッチアップで埋まる。MORE_DATA 後の
    // リトライをフル reset 扱いにすると、source 到着待ちのたびに
    // re-priming が走ってしまう。
    const bool rewind = m_nextOutputN60 > firstMissingN60;
    // 注意: 「feed 位置が要求開始 source を越えている」ことは reset 理由にしない。
    // RTGMC はパイプライン遅延を持つため feed は出力より常に先行する。出力は
    // feed 順に必ず生成されるので、出力位置が要求以前なら前進 feed で到達できる。
    const bool feedPastRequest = false;
    const bool nextFeedTrimmed = !cold && m_owner && m_nextFeedSourceIndex < m_owner->m_cachedSourceFrames && !m_owner->findSourceByIndexExact(m_nextFeedSourceIndex);
    // 前方の需要は「現在位置からのキャッチアップ feed」と「reset + priming」の
    // 安い方を選ぶ。hot 窓超過を一律 reset にすると、60p サイクルが頻出する
    // コンテンツで数フレームの前進のたびに re-priming が走り大幅に遅くなる。
    const int sourceEndFeed = (n60end - 1) >> 1;
    const int catchupCost = !cold ? std::max(0, sourceEndFeed - m_nextFeedSourceIndex + 1) : INT_MAX;
    const int resetCost = sourceEndFeed - std::max(0, sourceBegin - (m_rtgmc ? m_rtgmc->requiredPrimingSourceFrames() : 0)) + 1;
    const bool farJump = !cold && catchupCost > resetCost;
    if (cold || rewind || feedPastRequest || farJump || nextFeedTrimmed) {
        m_resetCounts[cold ? 0 : (rewind ? 1 : (feedPastRequest ? 2 : (farJump ? 3 : 4)))]++;
        m_rtgmc->resetTemporalState();
        m_cache.clear();
        m_cacheCopyEvent = RGYOpenCLEvent();
        const int primingFrames = m_rtgmc->requiredPrimingSourceFrames();
        const int primeStart = std::max(0, sourceBegin - primingFrames);
        m_nextFeedSourceIndex = primeStart;
        m_submittedFrames = primeStart * 2;
        m_nextOutputN60 = m_submittedFrames;
        m_hotUntilSourceIndex = -1;
    }

    m_cacheFloorN60 = n60begin;
    while (m_nextOutputN60 < n60end) {
        if (!m_owner) {
            return RGY_ERR_INVALID_CALL;
        }
        if (m_nextFeedSourceIndex >= m_owner->m_cachedSourceFrames) {
            if (m_owner->m_analyzerFinalized) {
                return drainTo(n60end, queue);
            }
            return RGY_ERR_MORE_DATA;
        }
        const auto *source = m_owner->findSourceByIndexExact(m_nextFeedSourceIndex);
        if (!source || !source->frame || !source->frame->frame.ptr[0]) {
            if (m_owner->m_analyzerFinalized) {
                return drainTo(n60end, queue);
            }
            return RGY_ERR_MORE_DATA;
        }
        std::vector<RGYOpenCLEvent> waitEvents;
        if (source->event() != nullptr) {
            waitEvents.push_back(source->event);
        }
        uint64_t intermediateGeneration = 0;
        if (sharedDeint60AnalysisLane()) {
            auto ensureSts = m_owner->ensureDeint60IntermediateForSource(source->sourceIndex, queue);
            if (ensureSts != RGY_ERR_NONE) {
                return ensureSts;
            }
            if (!m_owner->pushDeint60Intermediates(m_rtgmc, source->sourceIndex, &intermediateGeneration)) {
                m_owner->AddMessage(RGY_LOG_WARN, _T("KFM %s RTGMC skipped sourceIndex=%d because deint60 intermediates were not ready.\n"),
                    char_to_tstring(m_stage).c_str(), source->sourceIndex);
                return RGY_ERR_MORE_DATA;
            }
        }
        // source->frameの所有権参照を一時RGYFrameInfoへ添付し、rtgmc.source_cacheのフレームコピーを省略する。
        RGYFrameInfo srcInfo = source->frame->frame;
        srcInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(source->frame));
        auto sts = feed(&srcInfo, queue, waitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (sharedDeint60AnalysisLane()) {
            markIntermediateGeneration(source->sourceIndex, intermediateGeneration);
        }
        m_nextFeedSourceIndex++;
        m_nextOutputN60 = m_submittedFrames;
    }
    m_hotUntilSourceIndex = std::max(m_hotUntilSourceIndex, m_nextFeedSourceIndex + HOT_KEEP_SOURCE_FRAMES - 1);
    return RGY_ERR_NONE;
}

// UCFのbefore60/after60に渡す中間データだけを、deint60で[sourceBegin, sourceEnd)について作る。
// 解析段のみを実行し(RGYFilterRtgmc::setAnalysisOnly)、捨てるだけのdeint60の最終段(TR1以降)を省く。
// 必要なsourceがそろわない場合は何もせずに戻り、呼び出し元の従来経路(ensureDeint60IntermediateForSource)に任せる。
RGY_ERR RGYFilterKfm::KfmRtgmcLane::feedIntermediatesOnly(int sourceBegin, int sourceEnd, RGYOpenCLQueue &queue) {
    if (!m_rtgmc || !m_owner || sourceBegin >= sourceEnd) {
        return RGY_ERR_NONE;
    }
    const int primeStart = std::max(0, sourceBegin - m_rtgmc->requiredAnalysisPrimingSourceFrames());
    for (int sourceIndex = primeStart; sourceIndex < sourceEnd; sourceIndex++) {
        const auto *source = m_owner->findSourceByIndexExact(sourceIndex);
        if (!source || !source->frame || !source->frame->frame.ptr[0]) {
            return RGY_ERR_NONE;
        }
    }
    // 解析段とUCFレーンの遅延分まで投入し、末尾の中間データを通常経路で作り直すのを防ぐ。
    int feedEnd = sourceEnd;
    while (feedEnd < sourceEnd + KFM_UCF_LANE_FEED_LOOKAHEAD + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY) {
        const auto *source = m_owner->findSourceByIndexExact(feedEnd);
        if (!source || !source->frame || !source->frame->frame.ptr[0]) {
            break;
        }
        feedEnd++;
    }
    m_rtgmc->resetTemporalState();
    m_rtgmc->setAnalysisOnly(true);
    auto sts = RGY_ERR_NONE;
    for (int sourceIndex = primeStart; sourceIndex < feedEnd && sts == RGY_ERR_NONE; sourceIndex++) {
        const auto *source = m_owner->findSourceByIndexExact(sourceIndex);
        std::vector<RGYOpenCLEvent> waitEvents;
        if (source->event() != nullptr) {
            waitEvents.push_back(source->event);
        }
        // source->frameの所有権参照を一時RGYFrameInfoへ添付し、rtgmc.source_cacheのフレームコピーを省略する。
        RGYFrameInfo srcInfo = source->frame->frame;
        srcInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(source->frame));
        sts = feed(&srcInfo, queue, waitEvents);
    }
    m_rtgmc->setAnalysisOnly(false);
    // TR1以降の時間方向の状態が不連続になったので、次にdeint60の出力が必要になったらcoldから作り直させる。
    m_nextFeedSourceIndex = -1;
    m_hotUntilSourceIndex = -1;
    return sts;
}

RGY_ERR RGYFilterKfm::KfmRtgmcLane::feedHot(RGYOpenCLQueue &queue) {
    if (!m_rtgmc || !m_owner || m_nextFeedSourceIndex < 0 || m_nextFeedSourceIndex > m_hotUntilSourceIndex) {
        return RGY_ERR_NONE;
    }
    const auto *source = m_owner->findSourceByIndexExact(m_nextFeedSourceIndex);
    if (!source || !source->frame || !source->frame->frame.ptr[0]) {
        return RGY_ERR_NONE;
    }
    std::vector<RGYOpenCLEvent> waitEvents;
    if (source->event() != nullptr) {
        waitEvents.push_back(source->event);
    }
    uint64_t intermediateGeneration = 0;
    if (sharedDeint60AnalysisLane()) {
        auto ensureSts = m_owner->ensureDeint60IntermediateForSource(source->sourceIndex, queue);
        if (ensureSts != RGY_ERR_NONE) {
            return RGY_ERR_NONE;
        }
        if (!m_owner->pushDeint60Intermediates(m_rtgmc, source->sourceIndex, &intermediateGeneration)) {
            m_owner->AddMessage(RGY_LOG_WARN, _T("KFM %s RTGMC hot feed stopped at sourceIndex=%d because deint60 intermediates were not ready.\n"),
                char_to_tstring(m_stage).c_str(), source->sourceIndex);
            return RGY_ERR_NONE;
        }
    }
    // source->frameの所有権参照を一時RGYFrameInfoへ添付し、rtgmc.source_cacheのフレームコピーを省略する。
    RGYFrameInfo srcInfo = source->frame->frame;
    srcInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(source->frame));
    auto sts = feed(&srcInfo, queue, waitEvents);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (sharedDeint60AnalysisLane()) {
        markIntermediateGeneration(source->sourceIndex, intermediateGeneration);
    }
    m_nextFeedSourceIndex++;
    m_nextOutputN60 = m_submittedFrames;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::KfmRtgmcLane::cacheFrame(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    if (!m_owner || !m_stage || !m_stage[0] || !m_cacheLabel || !m_owner->m_staticFlag) {
        return RGY_ERR_INVALID_CALL;
    }

    if (m_owner && (m_rtgmc == m_owner->m_before60Rtgmc.get() || m_rtgmc == m_owner->m_after60Rtgmc.get()) && frame->inputFrameId >= 0) {
        // trim後の入力番号は内部のsourceIndexと異なり、複数区間では途中でも飛ぶ。
        const auto *source = m_owner->findSourceByFrame(frame);
        if (!source) {
            m_owner->AddMessage(RGY_LOG_ERROR, _T("KFM UCFの元フレームが見つかりません: inputFrameId=%d。\n"), frame->inputFrameId);
            return RGY_ERR_INVALID_CALL;
        }
        const int frameN60Base = source->sourceIndex * 2;
        if (m_submittedFrames < frameN60Base || m_submittedFrames > frameN60Base + 1) {
            m_submittedFrames = frameN60Base;
        }
    }

    KfmCachedDeint60 entry;
    entry.n60 = m_submittedFrames++;
    if (entry.n60 < m_cacheFloorN60) {
        return RGY_ERR_NONE;
    }
    entry.inputFrameId = frame->inputFrameId;
    entry.timestamp = frame->timestamp;
    entry.duration = frame->duration;
    entry.frame = m_owner->acquireKfmFrame(*frame, m_cacheLabel);
    if (!entry.frame) {
        return RGY_ERR_MEMORY_ALLOC;
    }

    auto mergeWaitEvents = wait_events;
    const int sourceIndex = entry.n60 >> 1;
    const auto *source = m_owner->findSourceByIndexExact(sourceIndex);
    if (!source) {
        m_owner->AddMessage(RGY_LOG_ERROR, _T("KFM source frame is missing for %s output n60=%d, sourceIndex=%d, inputFrameId=%d.\n"),
            char_to_tstring(m_stage).c_str(), entry.n60, sourceIndex, frame->inputFrameId);
        return RGY_ERR_INVALID_CALL;
    }
    if (source->event() != nullptr) {
        mergeWaitEvents.push_back(source->event);
    }

    const auto rawStage = m_dumpStaticFlag ? std::string("rtgmc60-raw") : (std::string(m_stage) + "-raw");
    auto sts = m_owner->dumpStageFrame(rawStage.c_str(), frame, entry.n60, queue, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    RGYOpenCLEvent staticEvent;
    sts = m_owner->analyzeStaticFlag(source->sourceIndex, queue, mergeWaitEvents, &staticEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (staticEvent() != nullptr) {
        mergeWaitEvents.push_back(staticEvent);
    }
    if (m_dumpStaticFlag) {
        sts = m_owner->dumpStageFrame("static-flag", &m_owner->m_staticFlag->frame, sourceIndex, queue,
            (staticEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ staticEvent } : mergeWaitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    sts = m_owner->mergeStatic(&entry.frame->frame, frame, &source->frame->frame, queue, mergeWaitEvents, &entry.event);
    if (sts != RGY_ERR_NONE) {
        m_owner->AddMessage(RGY_LOG_ERROR, _T("failed to merge/cache KFM %s frame: %s.\n"), char_to_tstring(m_stage).c_str(), get_err_mes(sts));
        return sts;
    }
    if (event && entry.event() != nullptr) {
        *event = entry.event;
    }
    m_owner->writeFrameInfoDump(m_stage, &entry.frame->frame);
    sts = m_owner->dumpStageFrame(m_stage, &entry.frame->frame, entry.n60, queue,
        (entry.event() != nullptr) ? std::vector<RGYOpenCLEvent>{ entry.event } : std::vector<RGYOpenCLEvent>());
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    m_cache.push_back(std::move(entry));
    m_owner->trimDeint60Cache(m_cache);
    return RGY_ERR_NONE;
}

const RGYFilterKfm::KfmCachedDeint60 *RGYFilterKfm::KfmRtgmcLane::find(int n60, std::vector<RGYOpenCLEvent> *wait_events) const {
    for (auto it = m_cache.rbegin(); it != m_cache.rend(); ++it) {
        if (it->n60 == n60) {
            if (wait_events && it->event() != nullptr) {
                wait_events->push_back(it->event);
            }
            return &(*it);
        }
    }
    return nullptr;
}

void RGYFilterKfm::KfmRtgmcLane::trim(int n60floor, size_t cacheLimit) {
    while (!m_cache.empty() && m_cache.front().n60 < n60floor) {
        m_cache.pop_front();
    }
    while (m_cache.size() > cacheLimit && !m_cache.empty()) {
        m_cache.pop_front();
    }
}

int RGYFilterKfm::KfmRtgmcLane::requiredPrimingSourceFrames() const {
    return m_rtgmc ? m_rtgmc->requiredPrimingSourceFrames() : 0;
}

bool RGYFilterKfm::KfmRtgmcLane::sharedDeint60AnalysisLane() const {
    return m_owner && (m_rtgmc == m_owner->m_before60Rtgmc.get() || m_rtgmc == m_owner->m_after60Rtgmc.get());
}

void RGYFilterKfm::KfmRtgmcLane::markIntermediateGeneration(int sourceIndex, uint64_t generation) {
    if (sourceIndex < 0) {
        return;
    }
    for (auto& entry : m_intermediateGenerations) {
        if (entry.first == sourceIndex) {
            entry.second = generation;
            return;
        }
    }
    m_intermediateGenerations.push_back(std::make_pair(sourceIndex, generation));
    while (!m_intermediateGenerations.empty() && m_intermediateGenerations.front().first + HOT_KEEP_SOURCE_FRAMES * 4 < m_nextFeedSourceIndex) {
        m_intermediateGenerations.pop_front();
    }
}

void RGYFilterKfm::KfmRtgmcLane::rewindIfIntermediateChanged(int sourceIndex, uint64_t generation) {
    if (!m_rtgmc || sourceIndex < 0) {
        return;
    }
    const auto used = std::find_if(m_intermediateGenerations.begin(), m_intermediateGenerations.end(), [sourceIndex](const std::pair<int, uint64_t>& entry) {
        return entry.first == sourceIndex;
    });
    if (used == m_intermediateGenerations.end() || used->second == generation) {
        return;
    }
    const int rewindN60 = sourceIndex * 2;
    const bool hasGeneratedRange = std::any_of(m_cache.begin(), m_cache.end(), [rewindN60](const KfmCachedDeint60& entry) {
        return entry.n60 >= rewindN60;
    }) || m_nextFeedSourceIndex > sourceIndex;
    if (!hasGeneratedRange) {
        used->second = generation;
        return;
    }

    m_rtgmc->resetTemporalState();
    for (auto it = m_cache.begin(); it != m_cache.end();) {
        if (it->n60 >= rewindN60) {
            it = m_cache.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = m_intermediateGenerations.begin(); it != m_intermediateGenerations.end();) {
        if (it->first >= sourceIndex) {
            it = m_intermediateGenerations.erase(it);
        } else {
            ++it;
        }
    }
    const int primeStart = std::max(0, sourceIndex - requiredPrimingSourceFrames());
    m_nextFeedSourceIndex = primeStart;
    m_submittedFrames = primeStart * 2;
    m_nextOutputN60 = m_submittedFrames;
    m_hotUntilSourceIndex = -1;
}

RGY_ERR RGYFilterKfm::loadPrograms(const RGYFilterParamKfm& prm) {
    const auto bitDepth = RGY_CSP_BIT_DEPTH[prm.frameOut.csp];
    const auto options = strsprintf("-D Type=%s -D bit_depth=%d",
        bitDepth > 8 ? "ushort" : "uchar",
        bitDepth);
    const auto subgroupSupport = m_cl->platform()->checkSubGroupSupport(m_cl->queue().devid());
    const auto dev = RGYOpenCLDevice(m_cl->queue().devid());
    const auto devInfo = dev.info();
    const bool hasIntelSubgroups = (subgroupSupport == RGYOpenCLSubGroupSupport::INTEL_EXT)
        || dev.checkExtension("cl_intel_subgroups");
    const bool hasIntelReqdSg = dev.checkExtension("cl_intel_required_subgroup_size");
    // Gen9/Gen11等の128GRF世代ではSLM 4KBと3回barrierの負荷が大きいためSIMD16+2ブロック融合版が
    // 約19%高速化するが、Xe以降の256GRF世代(Arc A310等)ではUVのWG並列度低下で逆効果になるため世代で使い分ける。
    const bool isIntelGen11OrOlder = (devInfo.vendor_id == 0x8086 && devInfo.ip_version_intel > 0 && (devInfo.ip_version_intel >> 22) < 12);
    const bool isIntelXeOrNewer = (devInfo.vendor_id == 0x8086 && devInfo.ip_version_intel > 0 && (devInfo.ip_version_intel >> 22) >= 12);
    m_analyzeIntelSg16 = (bitDepth == 8) && hasIntelSubgroups && hasIntelReqdSg && isIntelGen11OrOlder;
    m_analyzeIntelSg16Fused420 = (bitDepth == 8) && hasIntelSubgroups && hasIntelReqdSg && devInfo.vendor_id == 0x8086;
    m_analyzeAmdSg.reset();
    int amdSg = 0;
#if ENCODER_VCEENC
    if (!m_analyzeIntelSg16 && !m_analyzeIntelSg16Fused420 && bitDepth == 8 && devInfo.vendor_id == 0x1002
        && (subgroupSupport == RGYOpenCLSubGroupSupport::STD20KHR || subgroupSupport == RGYOpenCLSubGroupSupport::STD22)
        && (devInfo.wavefront_width_amd == 32 || devInfo.wavefront_width_amd == 64)) {
        amdSg = devInfo.wavefront_width_amd;
    }
#endif
    for (size_t i = 0; i < KFM_RESOURCE_NAMES.size(); ++i) {
        auto programOptions = options;
        if (i == KFM_PROG_UCF) {
            // C 1.2ではcl_khr_subgroupsのマクロだけではIntel拡張を検出できない。
            if (subgroupSupport == RGYOpenCLSubGroupSupport::INTEL_EXT) {
                programOptions += " -D KFM_UCF_SUBGROUP=2";
            } else if (subgroupSupport == RGYOpenCLSubGroupSupport::STD20KHR
                || subgroupSupport == RGYOpenCLSubGroupSupport::STD22) {
                programOptions += " -cl-std=CL2.0 -D KFM_UCF_SUBGROUP=1";
            }
            // Xe以降では静的ポインタ分岐によるBTI化がa64 stateless削減で大きく効くが、
            // Gen9等ではコードサイズ増によるI-cache悪化が大きいため世代で切り替える。
            if (isIntelXeOrNewer) {
                programOptions += " -D KFM_UCF_PREPROCESS_BTI=1";
            }
        } else if (i == KFM_PROG_ANALYZE && (m_analyzeIntelSg16 || m_analyzeIntelSg16Fused420)) {
            programOptions += " -D KFM_ANALYZE_SUBGROUP=2";
        } else if (i == KFM_PROG_ANALYZE && amdSg > 0) {
            programOptions += strsprintf(" -cl-std=CL2.0 -D KFM_ANALYZE_AMD_SG=%d", amdSg);
            // 再初期化後に古いビルドが完了しても、別のプログラムの判定結果を書き換えないようにする。
            auto verifiedSg = std::make_shared<int>(0);
            m_analyzeAmdSg = verifiedSg;
            m_programs[i].set(m_cl->threadPool()->enqueue([
                cl = m_cl, log = m_pLog, baseOptions = options, programOptions, amdSg, verifiedSg]() {
                auto program = cl->buildResource(KFM_RESOURCE_NAMES[KFM_PROG_ANALYZE], _T("EXE_DATA"), programOptions);
                if (program) {
                    // 隣接列の共有と行ごとの集計は、1行がちょうど1サブグループに対応する場合のみ成立する。
                    const RGYWorkSize local(amdSg, 128 / amdSg);
                    // コンパイラがAMD組み込み関数に未対応なら汎用版のみが生成される。
                    auto kernel = program->kernel("kernel_kfm_analyze_count_cmflags_clean_amd", true);
                    if (kernel.get() && kernel.get()->get()) {
                        const auto launch = kernel.config(cl->queue(), local, local);
                        if (launch.subGroupSize() == (size_t)amdSg && launch.subGroupCount() == (size_t)(128 / amdSg)) {
                            *verifiedSg = amdSg;
                            return program;
                        }
                    }
                    // 同じプログラムに汎用版も含まれるため、幅が合わない場合はそのまま汎用版を使う。
                    if (log) {
                        log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP, _T("kfm: AMD解析の実行幅%dを確認できないため汎用版を使用します。\n"), amdSg);
                    }
                    return program;
                }
                if (log) {
                    log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP, _T("kfm: AMD解析のビルドに失敗したため汎用版を再ビルドします。\n"));
                }
                return cl->buildResource(KFM_RESOURCE_NAMES[KFM_PROG_ANALYZE], _T("EXE_DATA"), baseOptions);
            }));
            continue;
        }
        if (i == KFM_PROG_UCF && programOptions != options) {
            m_programs[i].set(m_cl->threadPool()->enqueue([
                cl = m_cl, log = m_pLog, baseOptions = options, subgroupOptions = programOptions]() {
                auto program = cl->buildResource(_T("RGY_FILTER_KFM_UCF_CL"), _T("EXE_DATA"), subgroupOptions);
                if (program) {
                    const RGYWorkSize local(32, 8);
                    // analyze_partialの部分和配列は1ワークグループあたり32サブグループ分。
                    const auto launch = program->kernel("kernel_kfm_ucf_analyze_partial").config(cl->queue(), local, local);
                    const auto subgroupCount = launch.subGroupCount();
                    if (subgroupCount > 0 && subgroupCount <= 32) {
                        if (log) {
                            log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP,
                                _T("kfm: UCFノイズ集計はsubgroup経路を選択 (SG %d、%d群)。\n"), (int)launch.subGroupSize(), (int)subgroupCount);
                        }
                        return program;
                    }
                    if (log) {
                        log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP,
                            _T("kfm: UCFのsubgroup数(%d)が不明または上限外のためlocal集計版を再ビルドする。\n"), (int)subgroupCount);
                    }
                } else if (log) {
                    log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP,
                        _T("kfm: UCFのsubgroupビルドに失敗したためlocal集計版を再ビルドする。\n"));
                }
                program = cl->buildResource(_T("RGY_FILTER_KFM_UCF_CL"), _T("EXE_DATA"), baseOptions);
                if (program && log) {
                    log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP,
                        _T("kfm: UCFノイズ集計はlocal経路へフォールバックした。\n"));
                }
                return program;
            }));
        } else {
            if (i == KFM_PROG_UCF) {
                AddMessage(RGY_LOG_DEBUG, _T("UCFノイズ集計はlocal経路を選択。\n"));
            }
            m_programs[i].set(m_cl->buildResourceAsync(KFM_RESOURCE_NAMES[i], _T("EXE_DATA"), programOptions.c_str()));
        }
    }
    return RGY_ERR_NONE;
}

std::shared_ptr<RGYCLFrame> RGYFilterKfm::acquireKfmFrame(const RGYFrameInfo& info, const TCHAR *label, cl_mem_flags flags) {
    if (!m_kfmFramePool) {
        m_kfmFramePool = std::make_shared<RGYCLSharedFramePool>(m_cl);
    }
    auto frame = m_kfmFramePool->acquire(info, flags);
    if (!frame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s frame.\n"), label ? label : _T("cache"));
        return frame;
    }
    resetKfmFrameState(frame->frame);
    return frame;
}

std::shared_ptr<RGYFilterKfm::KfmSourceSlot> RGYFilterKfm::acquireKfmSourceSlot(const RGYFrameInfo& sourceInfo, cl_mem_flags flags) {
    collectRetiredKfmSourceSlots();
    auto matchSlot = [&sourceInfo, flags](const std::shared_ptr<KfmSourceSlot>& slot) {
        return slot && slot->sourceFrame && slot->paddedFrame
            && !cmpFrameInfoCspResolution(&slot->sourceFrame->frame, &sourceInfo)
            && slot->sourceFrame->frame.bitdepth == sourceInfo.bitdepth
            && slot->flags == flags;
    };
    auto pooled = std::find_if(m_kfmSourceSlotFree.begin(), m_kfmSourceSlotFree.end(), matchSlot);
    if (pooled != m_kfmSourceSlotFree.end()) {
        auto slot = std::move(*pooled);
        m_kfmSourceSlotFree.erase(pooled);
        slot->readyEvent.reset();
        slot->cleanReady.reset();
        resetKfmFrameState(slot->sourceFrame->frame);
        resetKfmFrameState(slot->paddedFrame->frame);
        return slot;
    }

    auto paddedInfo = sourceInfo;
    paddedInfo.height += KFM_SOURCE_VPAD * 2;
    std::shared_ptr<RGYCLFrame> paddedFrame(m_cl->createFrameBuffer(paddedInfo, flags).release());
    if (!paddedFrame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM padded source cache frame.\n"));
        return nullptr;
    }

    RGYFrameInfo viewInfo = sourceInfo;
    viewInfo.mem_type = RGY_MEM_TYPE_GPU;
    for (int i = 0; i < _countof(viewInfo.ptr); i++) {
        viewInfo.ptr[i] = nullptr;
        viewInfo.pitch[i] = 0;
    }

    const auto memBaseAlignBits = m_cl && m_cl->platform()
        ? std::max(1, m_cl->platform()->dev(0).info().mem_base_addr_align)
        : 8;
    const size_t memBaseAlignBytes = std::max<size_t>(1, (memBaseAlignBits + 7) / 8);
    const int planes = RGY_CSP_PLANES[sourceInfo.csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto parent = getPlane(&paddedFrame->frame, (RGY_PLANE)iplane);
        const auto view = getPlane(&sourceInfo, (RGY_PLANE)iplane);
        const int vpad = (parent.height - view.height) >> 1;
        if (parent.width != view.width || parent.height != view.height + vpad * 2 || vpad <= 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM source slot plane size (plane %d, src %dx%d, padded %dx%d).\n"),
                iplane, view.width, view.height, parent.width, parent.height);
            return nullptr;
        }
        const size_t origin = (size_t)parent.pitch[0] * vpad;
        const size_t size = (size_t)parent.pitch[0] * view.height;
        if ((origin % memBaseAlignBytes) != 0) {
            AddMessage(RGY_LOG_ERROR, _T("KFM source sub-buffer offset is not aligned (plane %d, offset %zu, align %zu).\n"),
                iplane, origin, memBaseAlignBytes);
            return nullptr;
        }

        cl_buffer_region region = { origin, size };
        cl_int clerr = CL_SUCCESS;
        cl_mem subbuf = clCreateSubBuffer((cl_mem)parent.ptr[0], flags, CL_BUFFER_CREATE_TYPE_REGION, &region, &clerr);
        if (clerr != CL_SUCCESS) {
            AddMessage(RGY_LOG_ERROR, _T("failed to create KFM source sub-buffer (plane %d): %s.\n"), iplane, cl_errmes(clerr));
            for (int j = 0; j < iplane; j++) {
                if (viewInfo.ptr[j]) {
                    clReleaseMemObject((cl_mem)viewInfo.ptr[j]);
                    viewInfo.ptr[j] = nullptr;
                }
            }
            return nullptr;
        }
        viewInfo.ptr[iplane] = (uint8_t *)subbuf;
        viewInfo.pitch[iplane] = parent.pitch[0];
    }

    auto sourceFrame = std::shared_ptr<RGYCLFrame>(
        new RGYCLFrame(viewInfo, flags),
        [paddedKeepAlive = paddedFrame](RGYCLFrame *frame) {
            delete frame;
        });

    auto slot = std::make_shared<KfmSourceSlot>();
    slot->paddedFrame = paddedFrame;
    slot->sourceFrame = sourceFrame;
    slot->flags = flags;
    resetKfmFrameState(slot->sourceFrame->frame);
    resetKfmFrameState(slot->paddedFrame->frame);
    return slot;
}

void RGYFilterKfm::retireKfmSourceSlot(std::shared_ptr<KfmSourceSlot>&& slot, RGYOpenCLQueue &queue) {
    if (!slot) {
        return;
    }
    slot->readyEvent.reset();
    // 同一のインオーダーキューでは投入済みの読み込みを待つマーカーを省略できる。
    // RTGMCが後から読み込む可能性は残るため、どの経路でも参照の解放を確認してから再利用する。
    if (queue.get() != m_cl->queue().get() || !queue.isInOrder()) {
        if (queue.getmarker(slot->readyEvent) != RGY_ERR_NONE) {
            slot->readyEvent.reset();
            if (queue.finish() != RGY_ERR_NONE) {
                return;
            }
        }
    }
    m_kfmSourceSlotRetired.emplace_back(std::move(slot));
}

void RGYFilterKfm::collectRetiredKfmSourceSlots() {
    for (auto it = m_kfmSourceSlotRetired.begin(); it != m_kfmSourceSlotRetired.end();) {
        auto& slot = *it;
        bool complete = false;
        // KfmCachedSourceを破棄し、ゼロコピー参照もなくなった時点でメタデータを解放する。
        if (slot->sourceFrame.use_count() == 1 && slot->readyEvent.isComplete(complete) == RGY_ERR_NONE && complete) {
            slot->sourceFrame->frame.dataList.clear();
            slot->paddedFrame->frame.dataList.clear();
            slot->readyEvent.reset();
            m_kfmSourceSlotFree.emplace_back(std::move(slot));
            it = m_kfmSourceSlotRetired.erase(it);
        } else {
            ++it;
        }
    }
}

void RGYFilterKfm::trimFreeKfmSourceSlots() {
}

void RGYFilterKfm::clearKfmSourceSlotPool(bool wait) {
    if (wait) {
        for (auto& slot : m_kfmSourceSlotRetired) {
            if (slot && slot->readyEvent() != nullptr) {
                slot->readyEvent.wait();
                slot->readyEvent.reset();
            }
        }
    }
    m_kfmSourceSlotRetired.clear();
    m_kfmSourceSlotFree.clear();
    m_cleanSlab.reset();
    m_cleanSlabUsed = 0;
}

void RGYFilterKfm::trimSourceCache(RGYOpenCLQueue &queue) {
    m_branchNrStats.maxSource = std::max(m_branchNrStats.maxSource, m_sourceCache.size());
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    const int nrFloor = prm && branchNrEnabled(*prm)
        ? branchNrSourceFloor() : std::numeric_limits<int>::max();
    const auto trimFloor = std::min(sourceCacheTrimFloor(), nrFloor);
    while (!m_sourceCache.empty() && m_sourceCache.front().sourceIndex < trimFloor) {
        retireKfmSourceSlot(std::move(m_sourceCache.front().slot), queue);
        m_sourceCache.pop_front();
    }
    if (prm && prm->kfm.mode == VppKfmMode::P24 && !branchNrEnabled(*prm)) {
        collectRetiredKfmSourceSlots();
        return;
    }
    const auto cacheLimit = sourceCacheLimit();
    // NR窓とUCF primingのsourceを守りつつ、不要な古いsourceには保持上限を適用する。
    while (m_sourceCache.size() > cacheLimit && !m_sourceCache.empty()
        && m_sourceCache.front().sourceIndex < nrFloor) {
        retireKfmSourceSlot(std::move(m_sourceCache.front().slot), queue);
        m_sourceCache.pop_front();
    }
    collectRetiredKfmSourceSlots();
}

void RGYFilterKfm::trimDeint60Cache(std::deque<KfmCachedDeint60>& cache) {
    const auto trimFloor = deint60CacheTrimFloor();
    while (!cache.empty() && cache.front().n60 < trimFloor) {
        cache.pop_front();
    }
    const auto cacheLimit = deint60CacheLimit();
    while (cache.size() > cacheLimit && !cache.empty()) {
        cache.pop_front();
    }
}

RGY_ERR RGYFilterKfm::allocWorkFrameBuf(const RGYFrameInfo& frame, int frames) {
    if ((int)m_workFrameBuf.size() == frames
        && !m_workFrameBuf.empty()
        && !cmpFrameInfoCspResolution(&m_workFrameBuf[0]->frame, &frame)
        && RGY_CSP_BIT_DEPTH[m_workFrameBuf[0]->frame.csp] == RGY_CSP_BIT_DEPTH[frame.csp]) {
        bool valid = true;
        for (const auto& work : m_workFrameBuf) {
            if (!work) {
                valid = false;
                break;
            }
            for (int iplane = 0; iplane < RGY_CSP_PLANES[work->frame.csp]; iplane++) {
                if (work->frame.ptr[iplane] == nullptr) {
                    valid = false;
                    break;
                }
            }
            if (!valid) {
                break;
            }
        }
        if (valid) {
            m_workBufferIndex = 0;
            return RGY_ERR_NONE;
        }
    }
    m_workFrameBuf.clear();
    for (int i = 0; i < frames; i++) {
        auto work = m_cl->createFrameBuffer(frame);
        if (!work) {
            m_workFrameBuf.clear();
            return RGY_ERR_MEMORY_ALLOC;
        }
        m_workFrameBuf.push_back(std::move(work));
    }
    m_workBufferIndex = 0;
    return RGY_ERR_NONE;
}

RGYFrameInfo *RGYFilterKfm::nextOutputFrame() {
    if (m_frameBuf.empty()) {
        return nullptr;
    }
    auto out = &m_frameBuf[m_outputBufferIndex]->frame;
    m_outputBufferIndex = (m_outputBufferIndex + 1) % (int)m_frameBuf.size();
    return out;
}

RGYFrameInfo *RGYFilterKfm::nextWorkFrame() {
    if (m_workFrameBuf.empty()) {
        return nullptr;
    }
    auto out = &m_workFrameBuf[m_workBufferIndex]->frame;
    m_workBufferIndex = (m_workBufferIndex + 1) % (int)m_workFrameBuf.size();
    return out;
}

RGY_ERR RGYFilterKfm::initAnalyzer(const RGYFilterParamKfm& prm) {
    invalidateStaticFlagCache();
    if (m_cl && !m_pendingUcfNoiseResults.empty()) {
        auto sts = resolveAllUcfNoiseResults(m_cl->queue());
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    flushUcfNoiseResultDump();
    RGYKFM::KFMAnalyzeParam analyzeParam;
    analyzeParam.pastCycles = prm.kfm.pastCycles;
    m_analyzer = std::make_unique<RGYKFM::KFMAnalyze>(analyzeParam);
    m_kfmProfile = KfmProfileStats();
    m_kfmProfile.enabled = std::getenv("QSVENC_KFM_PROFILE") || std::getenv("RGY_KFM_PROFILE");
    m_analyzeSourceFrames = 0;
    m_nextAnalyzeCycle = 0;
    m_nextFMCountSubmitCycle = 0;
    m_nextFMCountDumpFrame = 0;
    m_cachedSourceFrames = 0;
    m_timecodeFrameIndex = 0;
    m_hasLastAnalyzeResult = false;
    m_analyzerFinalized = false;
    m_switchTimingDumped = false;
    if (m_fpSwitchDuration) {
        fclose(m_fpSwitchDuration);
        m_fpSwitchDuration = nullptr;
    }
    m_switchDurationNext60 = 0;
    m_switchDurationPath.clear();
    m_switchTimecodePath.clear();
    m_stageDumpDir.clear();
    m_analyzerOutputResults.clear();
    m_analyzerMark60pCommitted = 0;
    m_analyzerMark60pState = true;
    m_switchSingleFrameN60.clear();
    m_stageDumpFrameCounts.clear();
    m_stageDumpFrameIndices.clear();
    auto clearFMCountSts = clearPendingFMCounts();
    m_fmCountBufPool.clear();
    if (clearFMCountSts != RGY_ERR_NONE) {
        return clearFMCountSts;
    }
    m_nextSwitchN60 = 0;
    m_nextSwitchPts = 0;
    m_switchPtsOffset = 0;
    resetRffTiming();
    m_p24InputOriginPts = -1;
    m_p24InputEndPts = -1;
    m_p60LastProcessedSourceIndex = -1;
    m_p60LastRffSourceIndex = -1;
    m_p60LastRtgmcSourceIndex = -1;
    m_p60RtgmcFieldInSource = 0;
    m_hasLastSwitchTiming = false;
    m_lastSwitchStart60 = 0;
    m_lastSwitchDuration60 = 0;
    m_lastSwitchStart120 = 0;
    m_lastSwitchIsFrame24 = false;
    m_nextTelecine24Frame = 0;
    m_nextTelecine24Pts = 0;
    m_telecine24OutputDurations.clear();
    m_telecineSuperBufferIndex = 0;
    m_cleanSuperCache.clear();
    m_cleanSuperCacheGeneration = 0;
    clearMaskPrefetchQueue(m_cl ? &m_cl->queue() : nullptr);
    m_maskBranchBufferIndex = 0;
    m_patchCombeBufferIndex = 0;
    m_stageDumpMaxFrames = 0;
    m_deint60Lane.reset();
    m_before60Lane.reset();
    m_after60Lane.reset();
    m_ucfNoiseCache.clear();
    m_pendingUcfNoiseResults.clear();
    m_ucfNoiseResultBufPool.clear();
    m_ucfNoisePartialBuf.reset();
    m_ucfNoisePartialEvent.reset();
    m_activeUcfNoiseBatch.reset();
    m_ucfNoiseBatchBufPool.clear();
    m_ucfNoiseResultCache.clear();
    m_pendingUcfNoiseDump = KfmUcfNoiseDumpRecord();

    if (m_fpResult) {
        fclose(m_fpResult);
        m_fpResult = nullptr;
    }
    if (m_fpFMCount) {
        fclose(m_fpFMCount);
        m_fpFMCount = nullptr;
    }
    if (m_fpTimecode) {
        fclose(m_fpTimecode);
        m_fpTimecode = nullptr;
    }
    if (m_fpFrameInfo) {
        fclose(m_fpFrameInfo);
        m_fpFrameInfo = nullptr;
    }
    if (m_fpContainsCombe) {
        fclose(m_fpContainsCombe);
        m_fpContainsCombe = nullptr;
    }
    if (m_fpUcfNoise) {
        fclose(m_fpUcfNoise);
        m_fpUcfNoise = nullptr;
    }
    if (prm.kfm.timecode.length() > 0) {
        if (prm.kfm.mode == VppKfmMode::P24 || prm.kfm.mode == VppKfmMode::VFR) {
            m_switchDurationPath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".duration.txt");
        }
        if (_tfopen_s(&m_fpTimecode, prm.kfm.timecode.c_str(), _T("wb")) != 0 || m_fpTimecode == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM timecode dump file \"%s\".\n"), prm.kfm.timecode.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        fprintf(m_fpTimecode, "# timecode format v2\n");
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM timecode dump file \"%s\".\n"), prm.kfm.timecode.c_str());
    }
    if (prm.kfm.debug && prm.kfm.timecode.length() > 0) {
        const auto resultPath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".result.dat");
        if (_tfopen_s(&m_fpResult, resultPath.c_str(), _T("wb")) != 0 || m_fpResult == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM result dump file \"%s\".\n"), resultPath.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM result dump file \"%s\".\n"), resultPath.c_str());

        const auto fmCountPath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".fmcount.dat");
        if (_tfopen_s(&m_fpFMCount, fmCountPath.c_str(), _T("wb")) != 0 || m_fpFMCount == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM FMCount dump file \"%s\".\n"), fmCountPath.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM FMCount dump file \"%s\".\n"), fmCountPath.c_str());

        const auto frameInfoPath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".frameinfo.tsv");
        if (_tfopen_s(&m_fpFrameInfo, frameInfoPath.c_str(), _T("w")) != 0 || m_fpFrameInfo == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM frame info dump file \"%s\".\n"), frameInfoPath.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        fprintf(m_fpFrameInfo, "#stage\tidx\tinputFrameId\ttimestamp\tduration\ttime_ms\tduration_ms\twidth\theight\tcsp\tpicstruct\tflags\tpattern\tis60p\tscore\tcost\treliability\tkfm_n60\tkfm_n24\tkfm_baseType\tkfm_sourceStart\tkfm_numSourceFrames\tkfm_duration60\tkfm_duration120\tkfm_pattern\tkfm_cost\n");
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM frame info dump file \"%s\".\n"), frameInfoPath.c_str());

        const auto containsCombePath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".contains_combe.tsv");
        if (_tfopen_s(&m_fpContainsCombe, containsCombePath.c_str(), _T("w")) != 0 || m_fpContainsCombe == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("failed to open KFM contains-combe dump file \"%s\".\n"), containsCombePath.c_str());
            return RGY_ERR_FILE_OPEN;
        }
        fprintf(m_fpContainsCombe, "#stage\tidx\tn60\tn24\tbaseType\tsourceStart\tnumSourceFrames\tduration60\tduration120\tcontainsCombeCount\tdurationApplied\tpattern\tcost\n");
        AddMessage(RGY_LOG_DEBUG, _T("opened KFM contains-combe dump file \"%s\".\n"), containsCombePath.c_str());

        if (prm.kfm.ucf) {
            const auto ucfNoisePath = PathRemoveExtensionS(prm.kfm.timecode) + _T(".ucfnoise.tsv");
            if (_tfopen_s(&m_fpUcfNoise, ucfNoisePath.c_str(), _T("w")) != 0 || m_fpUcfNoise == nullptr) {
                AddMessage(RGY_LOG_ERROR, _T("failed to open KFM UCF noise dump file \"%s\".\n"), ucfNoisePath.c_str());
                return RGY_ERR_FILE_OPEN;
            }
            fprintf(m_fpUcfNoise, "frame\tplane\tnoise0\tnoise1\tnoiseR0\tnoiseR1\tdiff0\tdiff1\tclass0\tclass1\tfield_diff0\tfield_diff1\tdiff0_calc\tdiff1_calc\n");
            AddMessage(RGY_LOG_DEBUG, _T("opened KFM UCF noise dump file \"%s\".\n"), ucfNoisePath.c_str());
        }
    }
    return RGY_ERR_NONE;
}

void RGYFilterKfm::initStageDumpConfig(const RGYFilterParamKfm& prm) {
    UNREFERENCED_PARAMETER(prm);
    m_stageDumpDir.clear();
    m_stageDumpMaxFrames = 0;
    m_stageDumpFrameCounts.clear();
    m_stageDumpFrameIndices.clear();
    m_stageDumpTargetFrames.clear();

    const char *dumpDir = std::getenv("QSVENC_KFM_DUMP_DIR");
    if (dumpDir == nullptr || dumpDir[0] == '\0') {
        return;
    }
    m_stageDumpDir = dumpDir;
    if (!CreateDirectoryRecursive(m_stageDumpDir.c_str())) {
        AddMessage(RGY_LOG_ERROR, _T("failed to create KFM stage dump directory \"%s\".\n"),
            char_to_tstring(m_stageDumpDir).c_str());
        m_stageDumpDir.clear();
        return;
    }

    const char *maxFrames = std::getenv("QSVENC_KFM_DUMP_MAX_FRAMES");
    if (maxFrames != nullptr && maxFrames[0] != '\0') {
        char *endptr = nullptr;
        const auto value = std::strtol(maxFrames, &endptr, 10);
        if (endptr != maxFrames) {
            m_stageDumpMaxFrames = (int)std::min<long>(std::max<long>(0, value), std::numeric_limits<int>::max());
        }
    }
    const char *frameList = std::getenv("QSVENC_KFM_DUMP_FRAME_LIST");
    if (frameList != nullptr && frameList[0] != '\0') {
        const char *p = frameList;
        while (*p != '\0') {
            char *endptr = nullptr;
            const auto value = std::strtol(p, &endptr, 10);
            if (endptr != p && value >= 0 && value <= std::numeric_limits<int>::max()) {
                m_stageDumpTargetFrames.insert((int)value);
            }
            p = endptr;
            while (*p == ',' || *p == ';' || *p == ':' || *p == ' ' || *p == '\t') {
                p++;
            }
            if (endptr == p && *p != '\0') {
                p++;
            }
        }
    }
    AddMessage(RGY_LOG_DEBUG, _T("enabled KFM stage dump directory \"%s\", max frames %d, target frames %zu.\n"),
        char_to_tstring(m_stageDumpDir).c_str(), m_stageDumpMaxFrames, m_stageDumpTargetFrames.size());
}

bool RGYFilterKfm::stageDumpRequested(int frame24Index) const {
    return !m_stageDumpDir.empty()
        && ((m_stageDumpMaxFrames > 0 && frame24Index < m_stageDumpMaxFrames)
            || m_stageDumpTargetFrames.find(frame24Index) != m_stageDumpTargetFrames.end());
}

RGY_ERR RGYFilterKfm::dumpStageFrame(const char *stage, const RGYFrameInfo *frame, int frame24Index,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!stage || !frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    const std::string stageKey(stage);
    auto& frameCount = m_stageDumpFrameCounts[stageKey];
    const int dumpIndex = (frame24Index >= 0) ? frame24Index : frameCount;
    if (!stageDumpRequested(dumpIndex)) {
        return RGY_ERR_NONE;
    }
    auto *dumpedFrameIndices = (frame24Index >= 0) ? &m_stageDumpFrameIndices[stageKey] : nullptr;
    if (dumpedFrameIndices && dumpedFrameIndices->find(frame24Index) != dumpedFrameIndices->end()) {
        return RGY_ERR_NONE;
    }
    const int bitdepth = RGY_CSP_BIT_DEPTH[frame->csp];
    const bool isYuv420 = RGY_CSP_CHROMA_FORMAT[frame->csp] == RGY_CHROMAFMT_YUV420;
    const bool isMono = RGY_CSP_PLANES[frame->csp] == 1 || RGY_CSP_CHROMA_FORMAT[frame->csp] == RGY_CHROMAFMT_MONOCHROME;
    if (bitdepth > 8 || (!isYuv420 && !isMono)) {
        if (frameCount == 0) {
            AddMessage(RGY_LOG_WARN, _T("KFM stage dump skipped for unsupported csp %s at stage %s.\n"),
                RGY_CSP_NAMES[frame->csp], char_to_tstring(stage).c_str());
        }
        return RGY_ERR_NONE;
    }

    const auto planeY = getPlane(frame, RGY_PLANE_Y);
    if (!planeY.ptr[0] || planeY.width <= 0 || planeY.height <= 0) {
        return RGY_ERR_NONE;
    }
    std::vector<uint8_t> hostY((size_t)planeY.width * planeY.height);
    RGYFrameInfo hostPlaneY(planeY.width, planeY.height, RGY_CSP_Y8, 8, frame->picstruct, RGY_MEM_TYPE_CPU);
    hostPlaneY.ptr[0] = hostY.data();
    hostPlaneY.pitch[0] = planeY.width;
    RGYOpenCLEvent readYEvent;
    auto sts = m_cl->copyPlane(&hostPlaneY, &planeY, nullptr, queue, wait_events, &readYEvent);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to read KFM stage dump Y plane (%s): %s.\n"),
            char_to_tstring(stage).c_str(), get_err_mes(sts));
        return sts;
    }
    sts = readYEvent.wait();
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM stage dump Y plane (%s): %s.\n"),
            char_to_tstring(stage).c_str(), get_err_mes(sts));
        return sts;
    }

    const int chromaWidth = (hostPlaneY.width + 1) >> 1;
    const int chromaHeight = (hostPlaneY.height + 1) >> 1;
    std::vector<uint8_t> hostU((size_t)chromaWidth * chromaHeight, 128);
    std::vector<uint8_t> hostV((size_t)chromaWidth * chromaHeight, 128);
    if (isYuv420 && !isMono) {
        if (kfmCspHasInterleavedUV(frame->csp)) {
            const auto planeUV = getPlane(frame, RGY_PLANE_U);
            if (planeUV.ptr[0]) {
                std::vector<uint8_t> hostUV((size_t)planeUV.width * planeUV.height);
                RGYFrameInfo hostPlaneUV(planeUV.width, planeUV.height, RGY_CSP_Y8, 8, frame->picstruct, RGY_MEM_TYPE_CPU);
                hostPlaneUV.ptr[0] = hostUV.data();
                hostPlaneUV.pitch[0] = planeUV.width;
                RGYOpenCLEvent readUVEvent;
                sts = m_cl->copyPlane(&hostPlaneUV, &planeUV, nullptr, queue, {}, &readUVEvent);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to read KFM stage dump UV plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
                sts = readUVEvent.wait();
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM stage dump UV plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
                for (int y = 0; y < chromaHeight; y++) {
                    const auto *src = hostUV.data() + (size_t)y * hostPlaneUV.pitch[0];
                    auto *dstU = hostU.data() + (size_t)y * chromaWidth;
                    auto *dstV = hostV.data() + (size_t)y * chromaWidth;
                    for (int x = 0; x < chromaWidth; x++) {
                        dstU[x] = src[x * 2 + 0];
                        dstV[x] = src[x * 2 + 1];
                    }
                }
            }
        } else {
            const auto planeU = getPlane(frame, RGY_PLANE_U);
            const auto planeV = getPlane(frame, RGY_PLANE_V);
            if (planeU.ptr[0] && planeV.ptr[0] && planeU.width == chromaWidth && planeU.height == chromaHeight && planeV.width == chromaWidth && planeV.height == chromaHeight) {
                RGYFrameInfo hostPlaneU(chromaWidth, chromaHeight, RGY_CSP_Y8, 8, frame->picstruct, RGY_MEM_TYPE_CPU);
                RGYFrameInfo hostPlaneV(chromaWidth, chromaHeight, RGY_CSP_Y8, 8, frame->picstruct, RGY_MEM_TYPE_CPU);
                hostPlaneU.ptr[0] = hostU.data();
                hostPlaneV.ptr[0] = hostV.data();
                hostPlaneU.pitch[0] = chromaWidth;
                hostPlaneV.pitch[0] = chromaWidth;
                RGYOpenCLEvent readUEvent;
                sts = m_cl->copyPlane(&hostPlaneU, &planeU, nullptr, queue, {}, &readUEvent);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to read KFM stage dump U plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
                sts = readUEvent.wait();
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM stage dump U plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
                RGYOpenCLEvent readVEvent;
                sts = m_cl->copyPlane(&hostPlaneV, &planeV, nullptr, queue, {}, &readVEvent);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to read KFM stage dump V plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
                sts = readVEvent.wait();
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM stage dump V plane (%s): %s.\n"),
                        char_to_tstring(stage).c_str(), get_err_mes(sts));
                    return sts;
                }
            }
        }
    }

    const auto path = PathCombineS(m_stageDumpDir, kfmStageDumpName(stage));
    std::ofstream dump(path, std::ios::out | std::ios::binary | (frameCount == 0 ? std::ios::trunc : std::ios::app));
    if (!dump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to open KFM stage dump \"%s\".\n"), char_to_tstring(path).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    if (frameCount == 0) {
        dump << "YUV4MPEG2 W" << hostPlaneY.width << " H" << hostPlaneY.height << " F30000:1001 Ip A0:0 "
             << (isMono ? "Cmono" : "C420jpeg") << "\n";
    }
    dump << "FRAME\n";
    for (int y = 0; y < hostPlaneY.height; y++) {
        dump.write(reinterpret_cast<const char *>(hostPlaneY.ptr[0] + (size_t)y * hostPlaneY.pitch[0]), hostPlaneY.width);
    }
    if (!isMono) {
        dump.write(reinterpret_cast<const char *>(hostU.data()), hostU.size());
        dump.write(reinterpret_cast<const char *>(hostV.data()), hostV.size());
    }
    if (!dump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to write KFM stage dump \"%s\".\n"), char_to_tstring(path).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    frameCount++;
    if (dumpedFrameIndices) {
        dumpedFrameIndices->insert(frame24Index);
    }
    return RGY_ERR_NONE;
}

// KFMのプリセットと明示指定を共通に解決し、SADのスケーリングはDegrain側へ任せる。
static void kfmSetDegrainEarlySad(VppDegrain& degrain, const VppKfm& kfm) {
    static const int searchEarlySadByPreset[] = { 0, 0, 0, 0, 16, 32, 64, 64, 64, 64, 64 };
    static const int spatialEarlySadByPreset[] = { 0, 0, 0, 0, 16, 32, 64, 64, 64, 64, 64 };
    const int preset = clamp((int)kfm.preset, (int)VppRtgmcPreset::Placebo, (int)VppRtgmcPreset::Draft);
    degrain.searchEarlySad = (kfm.searchEarlySadOverride == FILTER_DEFAULT_KFM_SEARCH_EARLY_SAD_OVERRIDE)
        ? searchEarlySadByPreset[preset]
        : kfm.searchEarlySadOverride;
    degrain.spatialEarlySad = (kfm.spatialEarlySadOverride == FILTER_DEFAULT_KFM_SPATIAL_EARLY_SAD_OVERRIDE)
        ? spatialEarlySadByPreset[preset]
        : kfm.spatialEarlySadOverride;
}

RGY_ERR RGYFilterKfm::initRtgmc(const std::shared_ptr<RGYFilterParamKfm>& prm, std::unique_ptr<RGYFilterRtgmc>& rtgmc, bool updateOutputParam, int useFlag, bool sharedAnalysisMode) {
    auto rtgmcParam = std::make_shared<RGYFilterParamRtgmc>();
    rtgmcParam->rtgmc.enable = true;
    rtgmcParam->rtgmc.preset = prm->kfm.preset;
    apply_vpp_rtgmc_preset(rtgmcParam->rtgmc, prm->kfm.preset, rtgmcParam->rtgmc.tuning);
    for (auto *stagePrm : { &rtgmcParam->rtgmc.analyze, &rtgmcParam->rtgmc.tr1, &rtgmcParam->rtgmc.tr2 }) {
        kfmSetDegrainEarlySad(*stagePrm, prm->kfm);
    }
    if (useFlag > 0) {
        rtgmcParam->rtgmc.tr1.useFlag = useFlag;
        rtgmcParam->rtgmc.tr2.useFlag = useFlag;
        rtgmcParam->rtgmc.analyze.useFlag = useFlag;
    }
    rtgmcParam->frameIn = prm->frameIn;
    rtgmcParam->frameOut = prm->frameOut;
    rtgmcParam->baseFps = prm->baseFps;
    rtgmcParam->timebase = prm->timebase;
    rtgmcParam->bOutOverwrite = false;
    rtgmcParam->sharedAnalysisMode = sharedAnalysisMode;
    // リセット後の再確保を抑える。保持量はRTGMC側でバイト数でも制限する。
    rtgmcParam->ediPoolResetRetainFrames = 64;

    rtgmc = std::make_unique<RGYFilterRtgmc>(m_cl);
    auto sts = rtgmc->init(rtgmcParam, m_pLog);
    if (sts != RGY_ERR_NONE) {
        rtgmc.reset();
        return sts;
    }

    if (updateOutputParam) {
        prm->frameOut = rtgmcParam->frameOut;
        prm->baseFps = rtgmcParam->baseFps;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::initNrFilter(const std::shared_ptr<RGYFilterParamKfm>& prm) {
    m_nrFilter.reset();
    m_nrResults = {};
    m_nrRunLastIndex.fill(-1);
    for (auto& nr : m_nrBranches) nr.reset();
    for (auto& cache : m_nrBaseCache) cache.clear();
    for (auto& pool : m_nrBasePool) pool.clear();
    for (auto& work : m_nrBaseWork) work.reset();
    for (auto& work : m_nrSuperWork) work.reset();
    m_branchNrStats = {};
    for (auto& counts : m_nrMaskCounts) counts.clear();
    resetNrFilmPlan();
    // 参照実装の固定60p経路ではNRを適用しない。
    if (!prm->kfm.nr || prm->kfm.mode == VppKfmMode::P60) {
        return RGY_ERR_NONE;
    }

    auto nrParam = std::make_shared<RGYFilterParamDegrain>();
    nrParam->frameIn = prm->frameOut;
    nrParam->frameOut = prm->frameOut;
    nrParam->baseFps = prm->baseFps;
    nrParam->bOutOverwrite = false;
    nrParam->degrain.enable = true;
    nrParam->degrain.preset = VppDegrainPreset::Auto;
    nrParam->degrain.mode = VppDegrainMode::Degrain;
    nrParam->degrain.stage = VppDegrainStage::TR1;
    nrParam->degrain.delta = 1;
    nrParam->degrain.search = 4;
    nrParam->degrain.thsad = 300;
    nrParam->degrain.thsadc = 150;
    nrParam->degrain.thscd1 = 1600;
    nrParam->degrain.thscd2 = 130;
    nrParam->degrain.pel = 1;
    // 参照実装KFMDeint.avsiの nrblk = (Height(src) >= 720) ? 32 : 16 に合わせる。
    nrParam->degrain.blksize = (prm->frameIn.height >= 720) ? 32 : 16;
    nrParam->degrain.overlap = nrParam->degrain.blksize / 2;
    nrParam->degrain.levels = 2;
    nrParam->degrain.chroma = true;
    nrParam->degrain.binomial = 1;
    nrParam->degrain.tvRange = true;
    kfmSetDegrainEarlySad(nrParam->degrain, prm->kfm);

    if (branchNrEnabled(*prm)) {
        // resetして前・現・次の3枚だけを投入する有限窓。通常の16枚cacheは不要。
        nrParam->inputCacheSize = 3;
        nrParam->zeroCopyCache = true;
        const int count = prm->kfm.mode == VppKfmMode::VFR ? 2 : 1;
        for (int i = 0; i < count; i++) {
            m_nrBranches[i] = std::make_unique<RGYFilterDegrain>(m_cl);
            const auto sts = m_nrBranches[i]->init(std::make_shared<RGYFilterParamDegrain>(*nrParam), m_pLog);
            if (sts != RGY_ERR_NONE) return sts;
        }
        AddMessage(RGY_LOG_INFO, _T("KFM NR: 24p/30pの枝でUCF→NR→patchを適用（RFF原画はUCF/patchを省略）。\n"));
        return RGY_ERR_NONE;
    }
    auto nrFilter = std::make_unique<RGYFilterDegrain>(m_cl);
    auto sts = nrFilter->init(nrParam, m_pLog);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to initialize KFM NR Auto degrain(TR1) filter: %s.\n"), get_err_mes(sts));
        return sts;
    }
    // This is a Phase4 bridge: the reference applies NR to deint24/deint30 branches
    // before UCF/switch, while this nested filter denoises the final KFM stream.
    AddMessage(RGY_LOG_INFO, _T("--vpp-kfm nr=true is wired to degrain preset=auto,tr=1,blksize=%d,levels=2,binomial=true,search_early_sad=%d,spatial_early_sad=%d on the final KFM output stream.\n"),
        nrParam->degrain.blksize, nrParam->degrain.searchEarlySad, nrParam->degrain.spatialEarlySad);
    m_nrFilter = std::move(nrFilter);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    if (prm->frameOut.width <= 0 || prm->frameOut.height <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    // 実フレームだけでなく、後段フィルタと出力ヘッダへ渡す情報もプログレッシブにする。
    prm->frameOut.picstruct = RGY_PICSTRUCT_FRAME;

    if (prm->kfm.ucf) {
        AddMessage(RGY_LOG_INFO, _T("--vpp-kfm ucf=true enables the UCF debug field/crop noise pre-stage.\n"));
    }

    m_pathThrough = FILTER_PATHTHROUGH_NONE;
    if (prm->kfm.mode == VppKfmMode::P60) {
        auto prmPrev = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
        if (!prmPrev
            || cmpFrameInfoCspResolution(&prmPrev->frameOut, &prm->frameOut)
            || RGY_CSP_BIT_DEPTH[prmPrev->frameOut.csp] != RGY_CSP_BIT_DEPTH[prm->frameOut.csp]
            || prmPrev->kfm != prm->kfm) {
            auto sts = loadPrograms(*prm);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        auto sts = initRtgmc(prm, m_rtgmc, true);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_before60Rtgmc.reset();
        m_after60Rtgmc.reset();
        m_before60Lane.init(this, nullptr, "before60", _T("before60"), false);
        m_after60Lane.init(this, nullptr, "after60", _T("after60"), false);
        if (prm->kfm.ucf) {
            m_rtgmc->enableIntermediateCapture(true);
            sts = initRtgmc(prm, m_before60Rtgmc, false, 1, true);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            sts = initRtgmc(prm, m_after60Rtgmc, false, 2, true);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            auto sharedData = m_rtgmc->getSharedAnalysisData();
            m_before60Rtgmc->setSharedAnalysisData(sharedData);
            m_after60Rtgmc->setSharedAnalysisData(sharedData);
            m_before60Lane.init(this, m_before60Rtgmc.get(), "before60", _T("before60"), false);
            m_after60Lane.init(this, m_after60Rtgmc.get(), "after60", _T("after60"), false);
        }
        sts = initAnalyzer(*prm);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        initStageDumpConfig(*prm);
        sts = AllocFrameBuf(prm->frameOut, 16);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM output buffer: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
        sts = allocWorkFrameBuf(prm->frameOut, 16);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM work buffer: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
        for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
            prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
        }
        sts = initNrFilter(prm);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        invalidateStaticFlagCache();
        m_staticFlag = m_cl->createFrameBuffer(prm->frameOut);
        if (!m_staticFlag) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM static flag frame.\n"));
            return RGY_ERR_MEMORY_ALLOC;
        }
        for (auto& source : m_sourceCache) {
            retireKfmSourceSlot(std::move(source.slot), m_cl->queue());
        }
        m_sourceCache.clear();
        collectRetiredKfmSourceSlots();
        m_outputBufferIndex = 0;
        setFilterInfo(prm->print());
        m_param = prm;
        return RGY_ERR_NONE;
    }
    m_rtgmc.reset();
    m_deint60Rtgmc.reset();
    m_before60Rtgmc.reset();
    m_after60Rtgmc.reset();
    m_deint60Lane.init(this, nullptr, "deint60", _T("deint60 cache"), true);
    m_before60Lane.init(this, nullptr, "before60", _T("before60"), false);
    m_after60Lane.init(this, nullptr, "after60", _T("after60"), false);
    if (prm->kfm.mode == VppKfmMode::P24) {
        AddMessage(RGY_LOG_INFO, _T("--vpp-kfm mode=24 uses the Phase3 24p render bring-up path.\n"));
    } else if (prm->kfm.mode == VppKfmMode::VFR) {
        AddMessage(RGY_LOG_DEBUG, _T("--vpp-kfm mode=%s uses the Phase3 VFR scheduler with 24p/30p render bring-up.\n"),
            get_cx_desc(list_vpp_kfm_mode, (int)prm->kfm.mode));
    } else {
        AddMessage(RGY_LOG_WARN, _T("--vpp-kfm mode=%s is using the Phase3 source-timeline fallback; IVTC render decisions are analyzed but image selection is not fully wired yet.\n"),
            get_cx_desc(list_vpp_kfm_mode, (int)prm->kfm.mode));
    }

    auto prmPrev = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prmPrev
        || cmpFrameInfoCspResolution(&prmPrev->frameOut, &prm->frameOut)
        || RGY_CSP_BIT_DEPTH[prmPrev->frameOut.csp] != RGY_CSP_BIT_DEPTH[prm->frameOut.csp]
        || prmPrev->kfm != prm->kfm) {
        auto sts = loadPrograms(*prm);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }

    const bool needTelecineWorkFrames = prm->kfm.mode == VppKfmMode::P24
        || prm->kfm.mode == VppKfmMode::VFR;
    const int workFrameBufCount = needTelecineWorkFrames ? (prm->kfm.ucf ? 16 : 8) : 1;
    // VFRの遅延出力が予約する1枚を、同一呼び出しで返す出力枠とは別に確保する。
    const int outputFrameBufCount = needTelecineWorkFrames ? workFrameBufCount + 1 : workFrameBufCount;
    auto sts = AllocFrameBuf(prm->frameOut, outputFrameBufCount);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(sts));
        return RGY_ERR_MEMORY_ALLOC;
    }
    if (needTelecineWorkFrames) {
        sts = allocWorkFrameBuf(prm->frameOut, workFrameBufCount);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM work buffer: %s.\n"), get_err_mes(sts));
            return RGY_ERR_MEMORY_ALLOC;
        }
    } else {
        m_workFrameBuf.clear();
        m_workBufferIndex = 0;
    }
    if (prm->kfm.mode == VppKfmMode::VFR
        || (prm->kfm.mode == VppKfmMode::P24 && kfmDeint60BranchEnabled())) {
        sts = initRtgmc(prm, m_deint60Rtgmc, false);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        invalidateStaticFlagCache();
        m_staticFlag = m_cl->createFrameBuffer(prm->frameOut);
        if (!m_staticFlag) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM static flag frame.\n"));
            return RGY_ERR_MEMORY_ALLOC;
        }
        m_deint60Lane.init(this, m_deint60Rtgmc.get(), "deint60", _T("deint60 cache"), true);
    }
    if (prm->kfm.ucf) {
        RGYFilterRtgmc::RtgmcSharedAnalysisData sharedData;
        bool useSharedAnalysisMode = false;
        if (m_deint60Rtgmc) {
            sharedData = m_deint60Rtgmc->getSharedAnalysisData();
            useSharedAnalysisMode = sharedData.analyzeFilter != nullptr;
            if (useSharedAnalysisMode) {
                m_deint60Rtgmc->enableIntermediateCapture(true);
            }
        }
        sts = initRtgmc(prm, m_before60Rtgmc, false, 1, useSharedAnalysisMode);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = initRtgmc(prm, m_after60Rtgmc, false, 2, useSharedAnalysisMode);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (useSharedAnalysisMode) {
            m_before60Rtgmc->setSharedAnalysisData(sharedData);
            m_after60Rtgmc->setSharedAnalysisData(sharedData);
        }
        m_before60Lane.init(this, m_before60Rtgmc.get(), "before60", _T("before60"), false);
        m_after60Lane.init(this, m_after60Rtgmc.get(), "after60", _T("after60"), false);
        if (!m_staticFlag) {
            invalidateStaticFlagCache();
            m_staticFlag = m_cl->createFrameBuffer(prm->frameOut);
            if (!m_staticFlag) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM static flag frame.\n"));
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
    }
    sts = initAnalyzer(*prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    initStageDumpConfig(*prm);
    for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }
    sts = initNrFilter(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (prm->kfm.mode == VppKfmMode::VFR) {
        prm->baseFps *= 2;
    } else if (prm->kfm.mode == VppKfmMode::P24) {
        prm->baseFps *= rgy_rational<int>(4, 5);
    }

    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

int RGYFilterKfm::requiredOutputFrames() const {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm) {
        return 0;
    }
    switch (prm->kfm.mode) {
    case VppKfmMode::VFR:
    case VppKfmMode::P24:
        return 16;
    default:
        return 0;
    }
}

RGY_ERR RGYFilterKfm::padSourceFrame(RGYFrameInfo *pPaddedFrame, const RGYFrameInfo *pSourceFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event, bool sourceInPaddedFrame) {
    if (!pPaddedFrame || !pSourceFrame || !m_programs[KFM_PROG_PAD].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    if (pPaddedFrame->csp != pSourceFrame->csp || pPaddedFrame->width != pSourceFrame->width) {
        return RGY_ERR_INVALID_PARAM;
    }

    const auto planes = RGY_CSP_PLANES[pPaddedFrame->csp];
    RGYOpenCLEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dst = getPlane(pPaddedFrame, (RGY_PLANE)iplane);
        const auto src = getPlane(pSourceFrame, (RGY_PLANE)iplane);
        const int vpad = (dst.height - src.height) >> 1;
        if (dst.width != src.width || dst.height != src.height + vpad * 2 || vpad <= 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM padded source plane size (plane %d, src %dx%d, dst %dx%d).\n"),
                iplane, src.width, src.height, dst.width, dst.height);
            return RGY_ERR_INVALID_PARAM;
        }

        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        RGYWorkSize local(32, 8);
        const char *kernelName = sourceInPaddedFrame ? "kernel_kfm_padv_inplace" : "kernel_kfm_pad";
        const auto global = sourceInPaddedFrame ? RGYWorkSize(dst.width, vpad) : RGYWorkSize(dst.width, dst.height);
        auto kernel = m_programs[KFM_PROG_PAD].get()->kernel(kernelName).config(queue, local, global, waitHere, &planeEvent);
        auto err = sourceInPaddedFrame
            ? kernel.launch((cl_mem)dst.ptr[0], dst.pitch[0], dst.width, src.height, vpad)
            : kernel.launch((cl_mem)dst.ptr[0], dst.pitch[0], (cl_mem)src.ptr[0], src.pitch[0], dst.width, src.height, vpad);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s (plane %d): %s.\n"), char_to_tstring(kernelName).c_str(), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pPaddedFrame, pSourceFrame);
    kfmEraseRtgmcSearchLumaFrameData(pPaddedFrame);
    pPaddedFrame->picstruct = RGY_PICSTRUCT_FRAME;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::cacheSourceFrame(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    KfmCachedSource entry;
    entry.sourceIndex = m_cachedSourceFrames++;
    entry.inputFrameId = frame->inputFrameId;
    entry.timestamp = frame->timestamp;
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (prm && prm->kfm.mode == VppKfmMode::P24 && frame->timestamp >= 0) {
        if (m_p24InputOriginPts < 0) {
            m_p24InputOriginPts = frame->timestamp;
            // P24のCFR時計も入力の原点にそろえ、seek後の絶対PTSを失わないようにする。
            // 通常の0原点では従来と同じ値になり、slot番号と解析用indexは相対値のまま保つ。
            m_nextSwitchPts = m_p24InputOriginPts;
            m_nextTelecine24Pts = m_p24InputOriginPts;
        }
        m_p24InputEndPts = std::max(m_p24InputEndPts, frame->timestamp + rffInputDuration(frame->flags));
    }
    entry.slot = acquireKfmSourceSlot(*frame, CL_MEM_READ_WRITE);
    if (!entry.slot || !entry.slot->sourceFrame || !entry.slot->paddedFrame) {
        return RGY_ERR_MEMORY_ALLOC;
    }
    entry.frame = entry.slot->sourceFrame;
    entry.paddedFrame = entry.slot->paddedFrame;
    auto& padded = entry.paddedFrame->frame;
    const bool copyPad = frame->csp == RGY_CSP_YV12 && frame->mem_type == RGY_MEM_TYPE_GPU
        && !frame->singleAlloc && !padded.singleAlloc && frame->height >= KFM_SOURCE_VPAD
        && !(frame->width & 31) && !(frame->height & 1) && m_programs[KFM_PROG_PAD].get()
        && !((frame->pitch[0] | frame->pitch[1] | frame->pitch[2] | padded.pitch[0] | padded.pitch[1] | padded.pitch[2]) & 15);
    auto sts = RGY_ERR_NONE;
    if (copyPad) {
        sts = m_programs[KFM_PROG_PAD].get()->kernel("kernel_kfm_copy_pad").config(queue, RGYWorkSize(32, 8),
            RGYWorkSize(frame->width / 16, frame->height * 3 / 2), wait_events, &entry.event).launch(
            (cl_mem)padded.ptr[0], (cl_mem)padded.ptr[1], (cl_mem)padded.ptr[2], padded.pitch[0], padded.pitch[1], padded.pitch[2],
            (cl_mem)frame->ptr[0], (cl_mem)frame->ptr[1], (cl_mem)frame->ptr[2], frame->pitch[0], frame->pitch[1], frame->pitch[2],
            frame->width / 16, frame->height, KFM_SOURCE_VPAD);
    } else {
        sts = m_cl->copyFrame(&entry.frame->frame, frame, nullptr, queue, wait_events, &entry.event, RGYFrameCopyMode::FRAME, "kfm.source_cache");
    }
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to cache KFM source frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    copyFramePropWithoutRes(&entry.frame->frame, frame);
    kfmEraseRtgmcSearchLumaFrameData(&entry.frame->frame);
    m_sourceCache.push_back(std::move(entry));
    auto& cachedEntry = m_sourceCache.back();

    sts = analyzeAvailableSource(false, queue);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    if (copyPad) {
        cachedEntry.paddedEvent = cachedEntry.event;
        copyFramePropWithoutRes(&padded, &cachedEntry.frame->frame);
        padded.picstruct = RGY_PICSTRUCT_FRAME;
    } else {
        auto padWaitEvents = wait_events;
        if (cachedEntry.event() != nullptr) {
            padWaitEvents.push_back(cachedEntry.event);
        }
        sts = padSourceFrame(&cachedEntry.paddedFrame->frame, &cachedEntry.frame->frame, queue, padWaitEvents, &cachedEntry.paddedEvent, true);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to pad KFM source frame: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }
    writeFrameInfoDump("source-pad", &cachedEntry.paddedFrame->frame);

    trimSourceCache(queue);
    if (prm && branchNrEnabled(*prm) && m_sourceCache.size() > sourceCacheLimit()) {
        AddMessage(RGY_LOG_ERROR, _T("KFM NRのsource保持上限を超過。必要なsourceを破棄せず停止する。\n"));
        return RGY_ERR_INVALID_CALL;
    }
    writeFrameInfoDump("source", frame);
    return RGY_ERR_NONE;
}

size_t RGYFilterKfm::sourceCacheLimit() const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm) {
        return 16;
    }
    if (prm->kfm.timing == VppKfmTiming::Strict) {
        return std::numeric_limits<size_t>::max();
    }
    const size_t nrMargin = branchNrEnabled(*prm) ? 5 : 0;
    if (prm->kfm.timing == VppKfmTiming::RealtimePlus) {
        return std::max<size_t>(16, static_cast<size_t>(std::max(0, prm->kfm.pastCycles)) * 5 + KFM_REALTIMEPLUS_SOURCE_CACHE_MARGIN) + nrMargin;
    }
    if (lazyDeint60Enabled(*prm) && m_deint60Rtgmc) {
        // Lazy deint60 emits RTGMC outputs after its internal temporal delay.
        // Keep enough source frames for the delayed static-merge lookup.
        return 32 + nrMargin;
    }
    return 16 + nrMargin;
}

size_t RGYFilterKfm::deint60CacheLimit() const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || !m_deint60Rtgmc) {
        return 32;
    }
    if (lazyDeint60Enabled(*prm)) {
        return 32;
    }
    if (prm->kfm.timing == VppKfmTiming::Strict) {
        return std::numeric_limits<size_t>::max();
    }
    if (prm->kfm.timing == VppKfmTiming::RealtimePlus) {
        return std::max<size_t>(32, static_cast<size_t>(std::max(0, prm->kfm.pastCycles)) * 10 + KFM_REALTIMEPLUS_DEINT60_CACHE_MARGIN);
    }
    return 32;
}

int RGYFilterKfm::sourceCacheTrimFloor() const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm) {
        return 0;
    }
    int trimFloor = 0;
    if (prm->kfm.mode == VppKfmMode::VFR) {
        if (m_nextSwitchN60 <= 0) {
            return 0;
        }
        int lazyLookbehind = 0;
        if (lazyDeint60Enabled(*prm) && m_deint60Rtgmc) {
            lazyLookbehind = m_deint60Rtgmc->requiredPrimingSourceFrames();
            if (prm->kfm.ucf && (m_before60Rtgmc || m_after60Rtgmc)) {
                lazyLookbehind += std::max(m_before60Lane.requiredPrimingSourceFrames(), m_after60Lane.requiredPrimingSourceFrames())
                    + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY + 4 + KFM_UCF_LAZY_SOURCE_CACHE_MARGIN;
            }
        }
        trimFloor = std::max(0, (m_nextSwitchN60 >> 1) - KFM_VFR_SOURCE_TRIM_LOOKBEHIND - lazyLookbehind);
    } else if (prm->kfm.mode == VppKfmMode::P24) {
        if (m_nextSwitchN60 <= 0) {
            return 0;
        }
        // RFF直通では解析24p番号とsource位置が一致しないため、実際に消費したsource位置を基準にする。
        // UCF置換ではbefore60/after60レーンのprimingに加え、その区間のdeint60中間データを作るための
        // deint60のprimingも遡って必要になる。VFRと同様にその分を残さないと、必要なsourceが先に破棄され、
        // ensureUcfRtgmcRangeがMORE_DATAのままreset(trimmed)を繰り返して出力が終端まで止まる。
        int lazyLookbehind = 0;
        if (lazyDeint60Enabled(*prm) && m_deint60Rtgmc && prm->kfm.ucf && (m_before60Rtgmc || m_after60Rtgmc)) {
            lazyLookbehind = m_deint60Rtgmc->requiredPrimingSourceFrames()
                + std::max(m_before60Lane.requiredPrimingSourceFrames(), m_after60Lane.requiredPrimingSourceFrames())
                + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY + 4;
        }
        trimFloor = std::max(0, (m_nextSwitchN60 >> 1) - KFM_VFR_SOURCE_TRIM_LOOKBEHIND - lazyLookbehind);
    } else if (prm->kfm.mode == VppKfmMode::P60) {
        int lookbehind = KFM_VFR_SOURCE_TRIM_LOOKBEHIND;
        if (prm->kfm.ucf && (m_before60Rtgmc || m_after60Rtgmc)) {
            lookbehind += std::max(m_before60Lane.requiredPrimingSourceFrames(), m_after60Lane.requiredPrimingSourceFrames())
                + KFM_UCF_SHARED_ANALYSIS_SOURCE_DELAY + 4;
        }
        // RFFでは1 sourceから3枚出るため、60p出力番号ではなく処理済みsource位置を基準にする。
        trimFloor = std::max(0, m_p60LastProcessedSourceIndex - lookbehind);
    } else {
        return 0;
    }
    for (const auto& pending : m_pendingUcfNoiseResults) {
        if (pending.sourceIndex >= 0) {
            trimFloor = std::min(trimFloor, pending.sourceIndex);
        }
    }
    if (m_ucfNoiseCache.size() >= 3) {
        for (const auto& noise : m_ucfNoiseCache) {
            if (noise.fieldIndex >= 0) {
                trimFloor = std::min(trimFloor, noise.fieldIndex >> 1);
            }
        }
    }
    // 24p jの最古参照はmin(5*(j/4), floor((Fj-1)/2))（parity sourceとsuperの前source）。
    // Fj=10*(j/4)+fieldStart、fieldStart=-1..8。k→k-1の後退はcycle境界で最大5 source。
    // 30pは1 sourceだけ後退する。既存のUCF/RTGMC primingを再加算せず、この差分だけ残す。
    if (branchNrEnabled(*prm)) trimFloor = std::max(0, trimFloor - 5);
    return trimFloor;
}

int RGYFilterKfm::deint60CacheTrimFloor() const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm) {
        return 0;
    }
    if (prm->kfm.mode == VppKfmMode::VFR) {
        if (m_nextSwitchN60 <= 0) {
            return 0;
        }
        return std::max(0, m_nextSwitchN60 - KFM_VFR_DEINT60_TRIM_LOOKBEHIND);
    }
    if (prm->kfm.mode == VppKfmMode::P24) {
        if (m_nextSwitchN60 <= 0) {
            return 0;
        }
        return std::max(0, m_nextSwitchN60 - KFM_VFR_DEINT60_TRIM_LOOKBEHIND);
    }
    if (prm->kfm.mode == VppKfmMode::P60) {
        const int nominalN60 = m_p60LastProcessedSourceIndex * 2 + std::min(m_p60RtgmcFieldInSource, 1);
        return std::max(0, nominalN60 - KFM_VFR_DEINT60_TRIM_LOOKBEHIND);
    }
    return 0;
}

bool RGYFilterKfm::lazyDeint60Enabled(const RGYFilterParamKfm& prm) const {
    return (prm.kfm.mode == VppKfmMode::VFR || prm.kfm.mode == VppKfmMode::P24) && !kfmForceEagerRtgmc();
}

RGY_ERR RGYFilterKfm::runDeint60Branch(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, int *cachedFrames) {
    return m_deint60Lane.feed(frame, queue, wait_events, cachedFrames);
}

RGY_ERR RGYFilterKfm::drainDeint60Branch(RGYOpenCLQueue &queue, int *cachedFrames) {
    const auto maxDrainIterations = std::max(256, m_cachedSourceFrames * 4 + 256);
    return m_deint60Lane.drain(queue, maxDrainIterations, cachedFrames);
}

RGY_ERR RGYFilterKfm::runUcfRtgmcBranches(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!m_before60Rtgmc && !m_after60Rtgmc) {
        return runUcfNoiseAnalysisFromSource(frame, queue, wait_events);
    }
    if (!frame || !frame->ptr[0]) {
        auto sts = drainUcfRtgmcBranch(m_before60Lane, queue);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = drainUcfRtgmcBranch(m_after60Lane, queue);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        return runUcfNoiseAnalysisFromSource(frame, queue, wait_events);
    }

    auto sts = runUcfRtgmcBranch(m_before60Lane, frame, queue, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = runUcfRtgmcBranch(m_after60Lane, frame, queue, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    return runUcfNoiseAnalysisFromSource(frame, queue, wait_events);
}

RGY_ERR RGYFilterKfm::runUcfNoiseAnalysisFromSource(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || !frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    auto sts = RGY_ERR_NONE;
    const int sourceIndex = m_sourceCache.empty() ? m_cachedSourceFrames - 1 : m_sourceCache.back().sourceIndex;
    if (kfmUseFusedUcfPreprocess() && !kfmUcfNoGaussForTest()
        && !stageDumpRequested(sourceIndex * 2 + 0) && !stageDumpRequested(sourceIndex * 2 + 1)) {
        bool handled = false;
        sts = runUcfNoisePreprocessBothFromSource(frame, sourceIndex, queue, wait_events, &handled);
        if (sts != RGY_ERR_NONE || handled) {
            return sts;
        }
    }
    for (int parity = 0; parity < 2; parity++) {
        const int fieldIndex = sourceIndex * 2 + parity;
        const bool useFusedUcfPreprocess = kfmUseFusedUcfPreprocess() && !stageDumpRequested(fieldIndex);
        if (useFusedUcfPreprocess && !kfmUcfNoGaussForTest()) {
            sts = runUcfNoisePreprocessFromSource(frame, fieldIndex, parity, queue, wait_events);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            continue;
        }
        RGYFrameInfo *gaussFrame = nullptr;
        RGYOpenCLEvent gaussEvent;
        RGYFrameInfo *fieldFrame = nullptr;
        RGYOpenCLEvent fieldEvent;
        sts = prepareUcfNoiseFieldCropFrame(&fieldFrame, sourceIndex, parity, frame, queue, wait_events, &fieldEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        std::vector<RGYOpenCLEvent> gaussWaitEvents;
        if (fieldEvent() != nullptr) {
            gaussWaitEvents.push_back(fieldEvent);
        }
        if (kfmUcfNoGaussForTest()) {
            gaussFrame = fieldFrame;
            gaussEvent = fieldEvent;
            writeFrameInfoDump("ucf-noise-gauss", gaussFrame);
            sts = dumpStageFrame("ucf-noise-gauss", gaussFrame, fieldIndex, queue, gaussWaitEvents);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        } else {
            sts = prepareUcfNoiseGaussFrame(&gaussFrame, parity, fieldFrame, queue, gaussWaitEvents, &gaussEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        std::vector<RGYOpenCLEvent> deintWaitEvents;
        if (gaussEvent() != nullptr) {
            deintWaitEvents.push_back(gaussEvent);
        }
        sts = runUcfNoiseLimitStage(*prm, fieldFrame, gaussFrame, fieldIndex, queue, deintWaitEvents);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::ensureUcfRtgmcRange(KfmUcfLaneType laneType, int n60begin, int n60end, RGYOpenCLQueue &queue) {
    if (laneType == KFM_UCF_LANE_NONE || n60begin >= n60end) {
        return RGY_ERR_NONE;
    }
    // eager (FORCE_EAGER or non-lazy) では intake で全フレーム feed 済みのため ensure 不要。
    // ここで ensureRange を呼ぶと進行中の eager パイプラインを resetTemporalState で
    // 破壊して再 priming が発生する (長尺の eager 実行で性能劣化と出力差の原因になる)。
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || !lazyDeint60Enabled(*prm)) {
        return RGY_ERR_NONE;
    }
    auto *lane = (laneType == KFM_UCF_LANE_BEFORE) ? &m_before60Lane : &m_after60Lane;
    if (!m_deint60Rtgmc || (laneType == KFM_UCF_LANE_BEFORE && !m_before60Rtgmc) || (laneType == KFM_UCF_LANE_AFTER && !m_after60Rtgmc)) {
        return RGY_ERR_NONE;
    }
    const int sourceBegin = std::max(0, n60begin) >> 1;
    const int primeStart = std::max(0, sourceBegin - lane->requiredPrimingSourceFrames());
    // ensureRangeが必要な出力まで投入するので、after60だけを余分に先回りしない。
    const int sourceEnd = std::max(primeStart, divCeil(std::max(0, n60end), 2));
    if (!m_analyzerFinalized && m_cachedSourceFrames < sourceEnd) {
        return RGY_ERR_MORE_DATA;
    }
    for (int sourceIndex = primeStart; sourceIndex < sourceEnd; sourceIndex++) {
        if (!hasDeint60Intermediate(sourceIndex)) {
            // 足りない中間データは、まず解析段だけのdeint60でまとめて作る (できなければ下の従来経路)。
            auto sts = m_deint60Lane.feedIntermediatesOnly(sourceIndex, sourceEnd, queue);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            break;
        }
    }
    for (int sourceIndex = primeStart; sourceIndex < sourceEnd; sourceIndex++) {
        if (hasDeint60Intermediate(sourceIndex)) {
            continue;
        }
        auto sts = ensureDeint60IntermediateForSource(sourceIndex, queue);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (!hasDeint60Intermediate(sourceIndex)) {
            AddMessage(RGY_LOG_WARN, _T("KFM UCF RTGMC could not prepare deint60 intermediates for sourceIndex=%d.\n"),
                sourceIndex);
            return RGY_ERR_MORE_DATA;
        }
    }
    auto sts = lane->ensureRange(n60begin, n60end, queue);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    for (int n60 = n60begin; n60 < n60end; n60++) {
        if (!lane->find(n60, nullptr)) {
            return RGY_ERR_MORE_DATA;
        }
    }
    return RGY_ERR_NONE;
}

void RGYFilterKfm::captureDeint60Intermediates() {
    if (!m_deint60Rtgmc) {
        return;
    }
    // QSV入力はduration=0の場合があるため、bobと同じfps/timebaseから元の時間幅を補完する。
    // RTGMCのbaseFpsは初期化時にbob後の2倍fpsへ更新されている。
    const auto rtgmcPrm = dynamic_cast<const RGYFilterParamRtgmc *>(m_deint60Rtgmc->GetFilterParam());
    const int64_t defaultSourceDuration = rtgmcPrm && rtgmcPrm->timebase.is_valid() && rtgmcPrm->baseFps.is_valid()
        ? std::max<int64_t>(1, (int64_t)((rtgmcPrm->timebase.inv() / rtgmcPrm->baseFps * 2).qdouble() + 0.5))
        : 1;
    // 解析段の遅延があるため、今feedしたsource番号と出力された中間データの番号は一致しない。
    // bobが保持する入力identityから元のsourceを特定し、別のfeedで出る2フィールドも同じ組へ追加する。
    for (const auto& captured : m_deint60Rtgmc->getCapturedIntermediates()) {
        const auto& info = captured.frameInfo;
        const auto source = std::find_if(m_sourceCache.begin(), m_sourceCache.end(), [&info, defaultSourceDuration](const KfmCachedSource& entry) {
            // forcecfrで同じIDの入力が複製される場合も、元の時間区間で区別する。
            return (info.inputFrameId < 0 || entry.inputFrameId == info.inputFrameId)
                && entry.frame && entry.timestamp <= info.timestamp
                && info.timestamp < entry.timestamp + std::max<int64_t>(1, entry.frame->frame.duration == 0 ? defaultSourceDuration : entry.frame->frame.duration);
        });
        if (source == m_sourceCache.end()) {
            continue;
        }
        auto group = std::find_if(m_deint60IntermediateQueue.begin(), m_deint60IntermediateQueue.end(), [&source](const KfmMainIntermediateGroup& entry) {
            return entry.sourceIndex == source->sourceIndex;
        });
        if (group == m_deint60IntermediateQueue.end()) {
            KfmMainIntermediateGroup entry;
            entry.sourceIndex = source->sourceIndex;
            entry.generation = 1;
            m_deint60IntermediateQueue.push_back(std::move(entry));
            group = std::prev(m_deint60IntermediateQueue.end());
        }
        // 再解析で同じフィールドが出た場合は、既存データと世代を維持して不要な巻き戻しを防ぐ。
        const auto duplicate = std::find_if(group->intermediates.begin(), group->intermediates.end(), [&info](const RGYFilterRtgmc::RtgmcCapturedIntermediate& entry) {
            return entry.frameInfo.inputFrameId == info.inputFrameId && entry.frameInfo.timestamp == info.timestamp;
        });
        if (duplicate == group->intermediates.end()) {
            group->intermediates.push_back(captured);
            std::sort(group->intermediates.begin(), group->intermediates.end(), [](const RGYFilterRtgmc::RtgmcCapturedIntermediate& a, const RGYFilterRtgmc::RtgmcCapturedIntermediate& b) {
                return a.frameInfo.timestamp < b.frameInfo.timestamp;
            });
        }
    }
    m_deint60Rtgmc->clearCapturedIntermediates();
    trimDeint60Intermediates();
}

bool RGYFilterKfm::hasDeint60Intermediate(int sourceIndex, uint64_t *generation) const {
    if (generation) {
        *generation = 0;
    }
    if (sourceIndex < 0) {
        return false;
    }
    const auto it = std::find_if(m_deint60IntermediateQueue.begin(), m_deint60IntermediateQueue.end(), [sourceIndex](const KfmMainIntermediateGroup& group) {
        return group.sourceIndex == sourceIndex && group.intermediates.size() >= 2;
    });
    if (it == m_deint60IntermediateQueue.end()) {
        return false;
    }
    if (generation) {
        *generation = it->generation;
    }
    return true;
}

bool RGYFilterKfm::hasDeint60Intermediates(int sourceBegin, int sourceEnd) const {
    for (int sourceIndex = sourceBegin; sourceIndex < sourceEnd; sourceIndex++) {
        if (!hasDeint60Intermediate(sourceIndex)) {
            return false;
        }
    }
    return true;
}

RGY_ERR RGYFilterKfm::ensureDeint60IntermediateForSource(int sourceIndex, RGYOpenCLQueue &queue) {
    if (sourceIndex < 0) {
        return RGY_ERR_NONE;
    }
    if (hasDeint60Intermediate(sourceIndex)) {
        return RGY_ERR_NONE;
    }
    if (!m_deint60Rtgmc) {
        return RGY_ERR_MORE_DATA;
    }
    purgeDeint60Intermediates(sourceIndex, sourceIndex + 1);
    auto& deint60Cache = m_deint60Lane.cache();
    for (auto it = deint60Cache.begin(); it != deint60Cache.end();) {
        if (sourceIndex * 2 <= it->n60 && it->n60 < (sourceIndex + 1) * 2) {
            it = deint60Cache.erase(it);
        } else {
            ++it;
        }
    }
    auto sts = m_deint60Lane.ensureRange(sourceIndex * 2, (sourceIndex + 1) * 2, queue);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (!hasDeint60Intermediate(sourceIndex)) {
        AddMessage(RGY_LOG_WARN, _T("KFM UCF RTGMC could not prepare deint60 intermediates for sourceIndex=%d.\n"), sourceIndex);
        return RGY_ERR_MORE_DATA;
    }
    return RGY_ERR_NONE;
}

bool RGYFilterKfm::pushDeint60Intermediates(RGYFilterRtgmc *rtgmc, int sourceIndex, uint64_t *generation) {
    if (generation) {
        *generation = 0;
    }
    if (!rtgmc || sourceIndex < 0) {
        return false;
    }
    for (const auto& group : m_deint60IntermediateQueue) {
        if (group.sourceIndex == sourceIndex && !group.intermediates.empty()) {
            for (const auto& captured : group.intermediates) {
                rtgmc->pushIntermediateInput(captured);
            }
            if (generation) {
                *generation = group.generation;
            }
            return true;
        }
    }
    const TCHAR *stage = (rtgmc == m_before60Rtgmc.get()) ? _T("before60") : ((rtgmc == m_after60Rtgmc.get()) ? _T("after60") : _T("unknown"));
    AddMessage(RGY_LOG_WARN, _T("KFM %s RTGMC shared-analysis intermediates missing for sourceIndex=%d; feed postponed.\n"),
        stage, sourceIndex);
    return false;
}

void RGYFilterKfm::purgeDeint60Intermediates(int sourceBegin, int sourceEnd) {
    sourceBegin = std::max(0, sourceBegin);
    sourceEnd = std::max(sourceBegin, sourceEnd);
    for (auto it = m_deint60IntermediateQueue.begin(); it != m_deint60IntermediateQueue.end();) {
        if (sourceBegin <= it->sourceIndex && it->sourceIndex < sourceEnd) {
            m_before60Lane.rewindIfIntermediateChanged(it->sourceIndex, it->generation + 1);
            m_after60Lane.rewindIfIntermediateChanged(it->sourceIndex, it->generation + 1);
            it = m_deint60IntermediateQueue.erase(it);
        } else {
            ++it;
        }
    }
}

void RGYFilterKfm::trimDeint60Intermediates() {
    const int keepSourceFrames = std::max<int>(32, (int)sourceCacheLimit());
    while (!m_deint60IntermediateQueue.empty() && m_deint60IntermediateQueue.front().sourceIndex + keepSourceFrames < m_cachedSourceFrames) {
        m_deint60IntermediateQueue.pop_front();
    }
}

RGY_ERR RGYFilterKfm::runUcfRtgmcBranch(KfmRtgmcLane& lane, const RGYFrameInfo *frame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    return lane.feed(frame, queue, wait_events);
}

RGY_ERR RGYFilterKfm::drainUcfRtgmcBranch(KfmRtgmcLane& lane, RGYOpenCLQueue &queue) {
    const auto maxDrainIterations = std::max(256, m_cachedSourceFrames * 4 + 256);
    return lane.drain(queue, maxDrainIterations);
}

const RGYFrameInfo *RGYFilterKfm::findDeint60Frame(int n60, std::vector<RGYOpenCLEvent> *wait_events) const {
    const auto *entry = findCachedDeint60Frame(m_deint60Lane, n60, wait_events);
    return entry && entry->frame ? &entry->frame->frame : nullptr;
}

const RGYFilterKfm::KfmCachedDeint60 *RGYFilterKfm::findCachedDeint60Frame(const KfmRtgmcLane& lane, int n60, std::vector<RGYOpenCLEvent> *wait_events) const {
    return lane.find(n60, wait_events);
}

const RGYFilterKfm::KfmUcfNoiseDumpRecord *RGYFilterKfm::findUcfNoiseResult(int sourceIndex) const {
    for (auto it = m_ucfNoiseResultCache.rbegin(); it != m_ucfNoiseResultCache.rend(); ++it) {
        if (it->sourceIndex == sourceIndex) {
            return &(*it);
        }
    }
    return nullptr;
}

RGY_ERR RGYFilterKfm::copyUcfFrame(const RGYFilterParamKfm& prm, RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !pInputFrame || !m_programs[KFM_PROG_UCF].get()) {
        return RGY_ERR_INVALID_CALL;
    }

    const auto kernelName = kfmUcfKernelName(prm.kfm.mode);
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    RGYOpenCLEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto src = getPlane(pInputFrame, (RGY_PLANE)iplane);
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global(dst.width, dst.height);
        auto err = m_programs[KFM_PROG_UCF].get()->kernel(kernelName).config(queue, local, global, waitHere, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)src.ptr[0], src.pitch[0],
            dst.width, dst.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s (plane %d): %s.\n"), char_to_tstring(kernelName).c_str(), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pInputFrame);
    pOutputFrame->dataList = pInputFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pOutputFrame);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::createUcfGaussProgram(KfmUcfGaussProgram& program, int sourceSize, double cropSize, int targetSize, double p, bool transposeCoeff) {
    const double cropStart = 0.0;
    const double filterScale = (double)targetSize / cropSize;
    const double filterStep = std::min(filterScale, 1.0);
    const double filterSupport = 4.0 / filterStep;
    const int filterSize = (int)std::ceil(filterSupport * 2.0);
    if (sourceSize <= filterSupport || targetSize <= 0 || filterSize <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF gaussresize size source=%d target=%d filter=%d.\n"),
            sourceSize, targetSize, filterSize);
        return RGY_ERR_INVALID_PARAM;
    }

    std::vector<int> offset(targetSize);
    std::vector<float> coeff((size_t)targetSize * filterSize);
    double pos = (filterSize == 1) ? cropStart : cropStart + ((cropSize - targetSize) / (targetSize * 2.0));
    const double posStep = cropSize / targetSize;
    for (int i = 0; i < targetSize; i++) {
        int endPos = (int)(pos + filterSupport);
        if (endPos > sourceSize - 1) {
            endPos = sourceSize - 1;
        }
        int startPos = endPos - filterSize + 1;
        if (startPos < 0) {
            startPos = 0;
        }
        offset[i] = startPos;
        const double okPos = std::min(std::max(pos, 0.0), (double)(sourceSize - 1));
        double total = 0.0;
        for (int j = 0; j < filterSize; j++) {
            total += kfmUcfGaussValue((startPos + j - okPos) * filterStep, p);
        }
        if (total == 0.0) {
            total = 1.0;
        }
        double value = 0.0;
        for (int k = 0; k < filterSize; k++) {
            const double newValue = value + kfmUcfGaussValue((startPos + k - okPos) * filterStep, p) / total;
            coeff[(size_t)i * filterSize + k] = (float)(newValue - value);
            value = newValue;
        }
        pos += posStep;
    }
    program.sourceSize = sourceSize;
    program.targetSize = targetSize;
    program.filterSize = filterSize;
    program.offset = m_cl->copyDataToBuffer(offset.data(), offset.size() * sizeof(offset[0]), CL_MEM_READ_ONLY, m_cl->queue().get());
    program.coeff = m_cl->copyDataToBuffer(coeff.data(), coeff.size() * sizeof(coeff[0]), CL_MEM_READ_ONLY, m_cl->queue().get());
    program.coeffVec4.reset();
    if (transposeCoeff) {
        // 係数値は変えずtap別に並べ、連続する4出力分をまとめてロードする。
        const int coeffPitch = (targetSize + 3) & ~3;
        std::vector<float> coeffVec4((size_t)coeffPitch * filterSize);
        for (int tap = 0; tap < filterSize; tap++) {
            for (int x = 0; x < coeffPitch; x++) {
                coeffVec4[(size_t)tap * coeffPitch + x] = coeff[(size_t)std::min(x, targetSize - 1) * filterSize + tap];
            }
        }
        program.coeffVec4 = m_cl->copyDataToBuffer(coeffVec4.data(), coeffVec4.size() * sizeof(float), CL_MEM_READ_ONLY, m_cl->queue().get());
    }
    if (!program.offset || !program.offset->mem() || !program.coeff || !program.coeff->mem()
        || (transposeCoeff && (!program.coeffVec4 || !program.coeffVec4->mem()))) {
        AddMessage(RGY_LOG_ERROR, _T("failed to upload KFM UCF gaussresize coefficients.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::prepareUcfNoiseFieldCropFrame(RGYFrameInfo **ppFieldFrame, int sourceIndex, int parity, const RGYFrameInfo *pInputFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!ppFieldFrame || !pInputFrame || !pInputFrame->ptr[0] || !m_programs[KFM_PROG_UCF].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    *ppFieldFrame = nullptr;
    const int cropX = 4;
    const int cropY = 4;
    RGYFrameInfo fieldInfo = *pInputFrame;
    fieldInfo.width = pInputFrame->width - cropX * 2;
    fieldInfo.height = (pInputFrame->height >> 1) - cropY * 2;
    if (fieldInfo.width <= 0 || fieldInfo.height <= 0 || (fieldInfo.width & 1) || (fieldInfo.height & 1)) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF field/crop size from %dx%d.\n"), pInputFrame->width, pInputFrame->height);
        return RGY_ERR_INVALID_PARAM;
    }
    fieldInfo.picstruct = RGY_PICSTRUCT_FRAME;
    for (int i = 0; i < RGY_MAX_PLANES; i++) {
        fieldInfo.ptr[i] = nullptr;
        fieldInfo.pitch[i] = 0;
    }
    const int frameIndex = parity & 1;
    auto& fieldBuffer = m_ucfNoiseFieldFrames[frameIndex];
    if (!fieldBuffer
        || fieldBuffer->frame.width != fieldInfo.width
        || fieldBuffer->frame.height != fieldInfo.height
        || fieldBuffer->frame.csp != fieldInfo.csp) {
        fieldBuffer = m_cl->createFrameBuffer(fieldInfo);
        if (!fieldBuffer) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF field/crop frame.\n"));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }

    auto *pFieldFrame = &fieldBuffer->frame;
    const int fieldParity = parity & 1;
    const bool interleavedUV = kfmCspHasInterleavedUV(pInputFrame->csp);
    const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[pInputFrame->csp];
    const auto planes = RGY_CSP_PLANES[pFieldFrame->csp];
    RGYOpenCLEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto planeType = (RGY_PLANE)iplane;
        const auto dst = getPlane(pFieldFrame, planeType);
        const auto src = getPlane(pInputFrame, planeType);
        if (!dst.ptr[0] || !src.ptr[0]) {
            continue;
        }
        const bool chromaPlane = planeType != RGY_PLANE_Y && chromaFmt != RGY_CHROMAFMT_MONOCHROME;
        const int xShift = (chromaPlane && !interleavedUV
            && (chromaFmt == RGY_CHROMAFMT_YUV420 || chromaFmt == RGY_CHROMAFMT_YUV422)) ? 1 : 0;
        const int yShift = (chromaPlane && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
        const int srcXOffset = cropX >> xShift;
        const int srcYOffset = ((cropY >> yShift) << 1) + fieldParity;
        const int srcYStep = 2;
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        auto err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_field_crop").config(queue, RGYWorkSize(32, 8), RGYWorkSize(dst.width, dst.height), waitHere, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)src.ptr[0], src.pitch[0],
            dst.width, dst.height,
            srcXOffset, srcYOffset, srcYStep);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_field_crop (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }

    copyFramePropWithoutRes(pFieldFrame, pInputFrame);
    pFieldFrame->timestamp = pInputFrame->timestamp;
    pFieldFrame->duration = pInputFrame->duration;
    pFieldFrame->inputFrameId = pInputFrame->inputFrameId;
    pFieldFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pFieldFrame->flags = RGY_FRAME_FLAG_NONE;
    pFieldFrame->dataList = pInputFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pFieldFrame);
    writeFrameInfoDump("ucf-field", pFieldFrame);
    auto sts = dumpStageFrame("ucf-field", pFieldFrame, sourceIndex * 2 + fieldParity, queue,
        (prevEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    *ppFieldFrame = pFieldFrame;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::prepareUcfNoiseGaussFrame(RGYFrameInfo **ppGaussFrame, int parity, const RGYFrameInfo *pInputFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!ppGaussFrame || !pInputFrame || !pInputFrame->ptr[0] || !m_programs[KFM_PROG_UCF].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    *ppGaussFrame = nullptr;
    const int frameIndex = parity & 1;
    RGYFrameInfo gaussInfo = *pInputFrame;
    for (int i = 0; i < RGY_MAX_PLANES; i++) {
        gaussInfo.ptr[i] = nullptr;
        gaussInfo.pitch[i] = 0;
    }
    auto allocFrame = [&](std::unique_ptr<RGYCLFrame>& frame, const TCHAR *label) -> RGY_ERR {
        if (!frame
            || frame->frame.width != gaussInfo.width
            || frame->frame.height != gaussInfo.height
            || frame->frame.csp != gaussInfo.csp) {
            frame = m_cl->createFrameBuffer(gaussInfo);
            if (!frame) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF %s frame.\n"), label);
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
        return RGY_ERR_NONE;
    };
    auto sts = allocFrame(m_ucfNoiseGaussTmpFrames[frameIndex], _T("gauss temporary"));
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = allocFrame(m_ucfNoiseGaussFrames[frameIndex], _T("gauss output"));
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    auto *pTmpFrame = &m_ucfNoiseGaussTmpFrames[frameIndex]->frame;
    auto *pGaussFrame = &m_ucfNoiseGaussFrames[frameIndex]->frame;
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    const bool interleavedUV = kfmCspHasInterleavedUV(pInputFrame->csp);
    RGYOpenCLEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto src = getPlane(pInputFrame, (RGY_PLANE)iplane);
        const auto tmp = getPlane(pTmpFrame, (RGY_PLANE)iplane);
        const auto dst = getPlane(pGaussFrame, (RGY_PLANE)iplane);
        if (!src.ptr[0] || !tmp.ptr[0] || !dst.ptr[0]) {
            continue;
        }
        const int chromaIndex = (iplane == 0) ? 0 : 1;
        const bool interleavedUVPlane = interleavedUV && iplane != 0;
        const int srcWidthForGauss = interleavedUVPlane ? (src.width >> 1) : src.width;
        const int dstWidthForGauss = interleavedUVPlane ? (dst.width >> 1) : dst.width;
        const double cropWidth = (pInputFrame->width > 0)
            ? (double)srcWidthForGauss + KFM_UCF_GAUSS_CROP_EPS * (double)srcWidthForGauss / pInputFrame->width
            : (double)srcWidthForGauss + KFM_UCF_GAUSS_CROP_EPS;
        const double cropHeight = (pInputFrame->height > 0)
            ? (double)src.height + KFM_UCF_GAUSS_CROP_EPS * (double)src.height / pInputFrame->height
            : (double)src.height + KFM_UCF_GAUSS_CROP_EPS;
        auto& progV = m_ucfNoiseGaussVert[frameIndex][chromaIndex];
        auto& progH = m_ucfNoiseGaussHori[frameIndex][chromaIndex];
        if (!progV.offset || progV.sourceSize != src.height || progV.targetSize != dst.height) {
            sts = createUcfGaussProgram(progV, src.height, cropHeight, dst.height, KFM_UCF_GAUSS_P);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (!progH.offset || progH.sourceSize != srcWidthForGauss || progH.targetSize != dstWidthForGauss) {
            sts = createUcfGaussProgram(progH, srcWidthForGauss, cropWidth, dstWidthForGauss, KFM_UCF_GAUSS_P);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent evV;
        auto err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_gaussresize_v")
            .config(queue, RGYWorkSize(32, 8), RGYWorkSize(tmp.width, tmp.height), waitHere, &evV)
            .launch((cl_mem)tmp.ptr[0], tmp.pitch[0],
                (cl_mem)src.ptr[0], src.pitch[0],
                tmp.width, tmp.height,
                progV.offset->mem(), progV.coeff->mem(), progV.filterSize);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_gaussresize_v (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        RGYOpenCLEvent evH;
        if (interleavedUVPlane) {
            err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_gaussresize_h_uv_interleaved")
                .config(queue, RGYWorkSize(32, 8), RGYWorkSize(dst.width, dst.height), { evV }, &evH)
                .launch((cl_mem)dst.ptr[0], dst.pitch[0],
                    (cl_mem)tmp.ptr[0], tmp.pitch[0],
                    dst.width, dst.height, dstWidthForGauss,
                    progH.offset->mem(), progH.coeff->mem(), progH.filterSize);
        } else {
            err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_gaussresize_h")
                .config(queue, RGYWorkSize(32, 8), RGYWorkSize(dst.width, dst.height), { evV }, &evH)
                .launch((cl_mem)dst.ptr[0], dst.pitch[0],
                    (cl_mem)tmp.ptr[0], tmp.pitch[0],
                    dst.width, dst.height,
                    progH.offset->mem(), progH.coeff->mem(), progH.filterSize);
        }
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_gaussresize_h (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = evH;
    }

    copyFramePropWithoutRes(pGaussFrame, pInputFrame);
    pGaussFrame->timestamp = pInputFrame->timestamp;
    pGaussFrame->duration = pInputFrame->duration;
    pGaussFrame->inputFrameId = pInputFrame->inputFrameId;
    pGaussFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pGaussFrame->flags = RGY_FRAME_FLAG_NONE;
    pGaussFrame->dataList = pInputFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pGaussFrame);
    writeFrameInfoDump("ucf-noise-gauss", pGaussFrame);
    sts = dumpStageFrame("ucf-noise-gauss", pGaussFrame, m_timecodeFrameIndex * 2 + frameIndex, queue,
        (prevEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    *ppGaussFrame = pGaussFrame;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::runUcfNoisePreprocessFromSource(const RGYFrameInfo *pInputFrame, int fieldIndex, int parity,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!pInputFrame || !pInputFrame->ptr[0] || !m_programs[KFM_PROG_UCF].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    const int cropX = 4;
    const int cropY = 4;
    RGYFrameInfo fieldInfo = *pInputFrame;
    fieldInfo.width = pInputFrame->width - cropX * 2;
    fieldInfo.height = (pInputFrame->height >> 1) - cropY * 2;
    if (fieldInfo.width <= 0 || fieldInfo.height <= 0 || (fieldInfo.width & 1) || (fieldInfo.height & 1)) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF field/crop size from %dx%d.\n"), pInputFrame->width, pInputFrame->height);
        return RGY_ERR_INVALID_PARAM;
    }
    fieldInfo.picstruct = RGY_PICSTRUCT_FRAME;
    fieldInfo.flags = RGY_FRAME_FLAG_NONE;
    fieldInfo.inputFrameId = pInputFrame->inputFrameId;
    fieldInfo.timestamp = pInputFrame->timestamp;
    fieldInfo.duration = pInputFrame->duration;
    writeFrameInfoDump("ucf-field", &fieldInfo);

    const int frameIndex = parity & 1;
    KfmCachedUcfNoise entry;
    entry.fieldIndex = fieldIndex;
    entry.inputFrameId = pInputFrame->inputFrameId;
    entry.timestamp = pInputFrame->timestamp;
    entry.frame = acquireKfmFrame(fieldInfo, _T("UCF融合前処理"));
    if (!entry.frame) {
        return RGY_ERR_MEMORY_ALLOC;
    }
    auto sts = RGY_ERR_NONE;
    auto *pGaussFrame = &entry.frame->frame;
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    const bool interleavedUV = kfmCspHasInterleavedUV(pInputFrame->csp);
    const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[pInputFrame->csp];
    const int fieldParity = parity & 1;
    // 順序付きキューでは最後のプレーンの完了を待てば全プレーンの書き込みが完了している。
    cl_command_queue_properties properties = 0;
    const bool inOrder = clGetCommandQueueInfo(queue.get(), CL_QUEUE_PROPERTIES, sizeof(properties), &properties, nullptr) == CL_SUCCESS
        && !(properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE);
    int lastPlane = planes - 1;
    while (lastPlane > 0 && (!getPlane(pInputFrame, (RGY_PLANE)lastPlane).ptr[0]
        || !getPlane(pGaussFrame, (RGY_PLANE)lastPlane).ptr[0])) lastPlane--;
    RGYOpenCLEvent prevEvent;
    bool firstPlane = true;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto planeType = (RGY_PLANE)iplane;
        const auto src = getPlane(pInputFrame, planeType);
        const auto dst = getPlane(pGaussFrame, planeType);
        if (!src.ptr[0] || !dst.ptr[0]) {
            continue;
        }
        const bool chromaPlane = planeType != RGY_PLANE_Y && chromaFmt != RGY_CHROMAFMT_MONOCHROME;
        const int xShift = (chromaPlane && !interleavedUV
            && (chromaFmt == RGY_CHROMAFMT_YUV420 || chromaFmt == RGY_CHROMAFMT_YUV422)) ? 1 : 0;
        const int yShift = (chromaPlane && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
        const int srcXOffset = cropX >> xShift;
        const int srcYOffset = ((cropY >> yShift) << 1) + fieldParity;
        const int srcYStep = 2;
        const int chromaIndex = (iplane == 0) ? 0 : 1;
        const bool interleavedUVPlane = interleavedUV && iplane != 0;
        const int dstWidthForGauss = interleavedUVPlane ? (dst.width >> 1) : dst.width;
        const double cropWidth = (fieldInfo.width > 0)
            ? (double)dstWidthForGauss + KFM_UCF_GAUSS_CROP_EPS * (double)dstWidthForGauss / fieldInfo.width
            : (double)dstWidthForGauss + KFM_UCF_GAUSS_CROP_EPS;
        const double cropHeight = (fieldInfo.height > 0)
            ? (double)dst.height + KFM_UCF_GAUSS_CROP_EPS * (double)dst.height / fieldInfo.height
            : (double)dst.height + KFM_UCF_GAUSS_CROP_EPS;
        auto& progV = m_ucfNoiseGaussVert[frameIndex][chromaIndex];
        auto& progH = m_ucfNoiseGaussHori[frameIndex][chromaIndex];
        if (!progV.offset || progV.sourceSize != dst.height || progV.targetSize != dst.height) {
            sts = createUcfGaussProgram(progV, dst.height, cropHeight, dst.height, KFM_UCF_GAUSS_P);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (!progH.offset || !progH.coeffVec4 || progH.sourceSize != dstWidthForGauss || progH.targetSize != dstWidthForGauss) {
            sts = createUcfGaussProgram(progH, dstWidthForGauss, cropWidth, dstWidthForGauss, KFM_UCF_GAUSS_P, true);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        const auto waitHere = firstPlane
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        // 微小なcrop補正を含む既存テーブルとV/H各段の丸めを維持する。
        // 現在の等倍リサンプラーは9 tap。タイルの左右には8画素ずつ余裕を取る。
        if (progV.filterSize != 9 || progH.filterSize != 9) {
            return RGY_ERR_UNSUPPORTED;
        }
        RGYOpenCLEvent planeEvent;
        const bool useFast8 = (RGY_CSP_BIT_DEPTH[dst.csp] == 8) && !interleavedUVPlane
            && dst.width >= 9 && dst.height >= 9
            && progH.sourceSize == progH.targetSize;
        RGY_ERR err = RGY_ERR_NONE;
        if (useFast8) {
            err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_preprocess_fast8")
                .config(queue, RGYWorkSize(64, 1), RGYWorkSize(divCeil(dst.width, 240) * 64, divCeil(dst.height, 4)),
                    waitHere, (!inOrder || iplane == lastPlane) ? &planeEvent : nullptr)
                .launch((cl_mem)dst.ptr[0], dst.pitch[0], (cl_mem)src.ptr[0], src.pitch[0],
                    dst.width, dst.height, srcXOffset, srcYOffset, srcYStep,
                    progV.offset->mem(), progV.coeff->mem(),
                    progH.offset->mem(), progH.coeffVec4->mem(),
                    KFM_UCF_NOISE_LIMIT_NMIN, KFM_UCF_NOISE_LIMIT_RANGE);
        } else {
            err = m_programs[KFM_PROG_UCF].get()->kernel(interleavedUVPlane ? "kernel_kfm_ucf_preprocess_uv" : "kernel_kfm_ucf_preprocess")
                .config(queue, RGYWorkSize(32, 4), RGYWorkSize(divCeil(dst.width, 4), dst.height), waitHere, (!inOrder || iplane == lastPlane) ? &planeEvent : nullptr)
                .launch((cl_mem)dst.ptr[0], dst.pitch[0], (cl_mem)src.ptr[0], src.pitch[0],
                    dst.width, dst.height, srcXOffset, srcYOffset, srcYStep,
                    progV.offset->mem(), progV.coeff->mem(),
                    progH.offset->mem(), progH.coeffVec4->mem(),
                    KFM_UCF_NOISE_LIMIT_NMIN, KFM_UCF_NOISE_LIMIT_RANGE);
        }
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("UCF融合前処理に失敗 (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        firstPlane = false;
        prevEvent = planeEvent;
    }

    copyFramePropWithoutRes(pGaussFrame, &fieldInfo);
    pGaussFrame->dataList = pInputFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pGaussFrame);
    writeFrameInfoDump("ucf-noise-clip", pGaussFrame);
    entry.event = prevEvent;
    m_ucfNoiseCache.push_back(std::move(entry));
    while (m_ucfNoiseCache.size() > sourceCacheLimit()) {
        m_ucfNoiseCache.pop_front();
    }
    return analyzeUcfNoiseDebug(queue);
}

RGY_ERR RGYFilterKfm::runUcfNoisePreprocessBothFromSource(const RGYFrameInfo *pInputFrame, int sourceIndex,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, bool *handled) {
    if (handled) *handled = false;
    if (!pInputFrame || !pInputFrame->ptr[0] || !m_programs[KFM_PROG_UCF].get()) {
        return RGY_ERR_NONE;
    }
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    const bool interleavedUV = kfmCspHasInterleavedUV(pInputFrame->csp);
    const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[pInputFrame->csp];
    if (planes != 3 || interleavedUV || RGY_CSP_BIT_DEPTH[pInputFrame->csp] != 8 || chromaFmt == RGY_CHROMAFMT_MONOCHROME) {
        return RGY_ERR_NONE;
    }
    const int cropX = 4;
    const int cropY = 4;
    RGYFrameInfo fieldInfo = *pInputFrame;
    fieldInfo.width = pInputFrame->width - cropX * 2;
    fieldInfo.height = (pInputFrame->height >> 1) - cropY * 2;
    if (fieldInfo.width <= 0 || fieldInfo.height <= 0 || (fieldInfo.width & 1) || (fieldInfo.height & 1)) {
        return RGY_ERR_NONE;
    }
    fieldInfo.picstruct = RGY_PICSTRUCT_FRAME;
    fieldInfo.flags = RGY_FRAME_FLAG_NONE;
    fieldInfo.inputFrameId = pInputFrame->inputFrameId;
    fieldInfo.timestamp = pInputFrame->timestamp;
    fieldInfo.duration = pInputFrame->duration;

    KfmCachedUcfNoise entry0, entry1;
    entry0.fieldIndex = sourceIndex * 2 + 0;
    entry0.inputFrameId = pInputFrame->inputFrameId;
    entry0.timestamp = pInputFrame->timestamp;
    entry0.frame = acquireKfmFrame(fieldInfo, _T("UCF融合前処理0"));
    entry1.fieldIndex = sourceIndex * 2 + 1;
    entry1.inputFrameId = pInputFrame->inputFrameId;
    entry1.timestamp = pInputFrame->timestamp;
    entry1.frame = acquireKfmFrame(fieldInfo, _T("UCF融合前処理1"));
    if (!entry0.frame || !entry1.frame) {
        return RGY_ERR_MEMORY_ALLOC;
    }

    const auto srcY = getPlane(pInputFrame, RGY_PLANE_Y);
    const auto srcU = getPlane(pInputFrame, RGY_PLANE_U);
    const auto srcV = getPlane(pInputFrame, RGY_PLANE_V);
    const auto dstY0 = getPlane(&entry0.frame->frame, RGY_PLANE_Y);
    const auto dstU0 = getPlane(&entry0.frame->frame, RGY_PLANE_U);
    const auto dstV0 = getPlane(&entry0.frame->frame, RGY_PLANE_V);
    const auto dstY1 = getPlane(&entry1.frame->frame, RGY_PLANE_Y);
    const auto dstU1 = getPlane(&entry1.frame->frame, RGY_PLANE_U);
    const auto dstV1 = getPlane(&entry1.frame->frame, RGY_PLANE_V);
    if (!srcY.ptr[0] || !srcU.ptr[0] || !srcV.ptr[0]
        || !dstY0.ptr[0] || !dstU0.ptr[0] || !dstV0.ptr[0]
        || !dstY1.ptr[0] || !dstU1.ptr[0] || !dstV1.ptr[0]
        || srcU.pitch[0] != srcV.pitch[0]
        || dstY0.pitch[0] != dstY1.pitch[0]
        || dstU0.pitch[0] != dstV0.pitch[0]
        || dstU0.pitch[0] != dstU1.pitch[0]
        || dstU0.pitch[0] != dstV1.pitch[0]
        || dstY0.width < 9 || dstY0.height < 9
        || dstU0.width < 9 || dstU0.height < 9
        || dstU0.width != dstV0.width || dstU0.height != dstV0.height) {
        return RGY_ERR_NONE;
    }

    auto ensureProg = [&](int chromaIndex, int w, int h) -> RGY_ERR {
        const double cropW = (fieldInfo.width > 0)
            ? (double)w + KFM_UCF_GAUSS_CROP_EPS * (double)w / fieldInfo.width
            : (double)w + KFM_UCF_GAUSS_CROP_EPS;
        const double cropH = (fieldInfo.height > 0)
            ? (double)h + KFM_UCF_GAUSS_CROP_EPS * (double)h / fieldInfo.height
            : (double)h + KFM_UCF_GAUSS_CROP_EPS;
        auto& progV = m_ucfNoiseGaussVert[0][chromaIndex];
        auto& progH = m_ucfNoiseGaussHori[0][chromaIndex];
        if (!progV.offset || progV.sourceSize != h || progV.targetSize != h) {
            auto sts = createUcfGaussProgram(progV, h, cropH, h, KFM_UCF_GAUSS_P);
            if (sts != RGY_ERR_NONE) return sts;
        }
        if (!progH.offset || !progH.coeffVec4 || progH.sourceSize != w || progH.targetSize != w) {
            auto sts = createUcfGaussProgram(progH, w, cropW, w, KFM_UCF_GAUSS_P, true);
            if (sts != RGY_ERR_NONE) return sts;
        }
        return RGY_ERR_NONE;
    };
    auto sts = ensureProg(0, dstY0.width, dstY0.height);
    if (sts != RGY_ERR_NONE) return sts;
    sts = ensureProg(1, dstU0.width, dstU0.height);
    if (sts != RGY_ERR_NONE) return sts;

    const auto& progVY = m_ucfNoiseGaussVert[0][0];
    const auto& progHY = m_ucfNoiseGaussHori[0][0];
    const auto& progVUV = m_ucfNoiseGaussVert[0][1];
    const auto& progHUV = m_ucfNoiseGaussHori[0][1];
    if (progVY.filterSize != 9 || progHY.filterSize != 9 || progVUV.filterSize != 9 || progHUV.filterSize != 9
        || progHY.sourceSize != progHY.targetSize || progHUV.sourceSize != progHUV.targetSize) {
        return RGY_ERR_NONE;
    }

    const int xShiftUV = (chromaFmt == RGY_CHROMAFMT_YUV420 || chromaFmt == RGY_CHROMAFMT_YUV422) ? 1 : 0;
    const int yShiftUV = (chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
    const int srcXOffY = cropX;
    const int srcYOffY0 = cropY << 1;
    const int srcXOffUV = cropX >> xShiftUV;
    const int srcYOffUV0 = (cropY >> yShiftUV) << 1;
    const int groupsX_Y = divCeil(dstY0.width, 240);
    const int groupsY_Y = divCeil(dstY0.height, 4);
    const int groupsX_UV = divCeil(dstU0.width, 240);
    const int groupsY_UV = divCeil(dstU0.height, 4);
    const int gridX = std::max(groupsX_Y, groupsX_UV * 2);
    const int gridY = std::max(groupsY_Y, groupsY_UV * 2);

    RGYOpenCLEvent bothEvent;
    auto err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_preprocess_fast8_420_both")
        .config(queue, RGYWorkSize(64, 1, 1), RGYWorkSize(gridX * 64, gridY, 3), wait_events, &bothEvent)
        .launch(
            (cl_mem)dstY0.ptr[0], (cl_mem)dstU0.ptr[0], (cl_mem)dstV0.ptr[0],
            (cl_mem)dstY1.ptr[0], (cl_mem)dstU1.ptr[0], (cl_mem)dstV1.ptr[0],
            dstY0.pitch[0], dstU0.pitch[0],
            (cl_mem)srcY.ptr[0], (cl_mem)srcU.ptr[0], (cl_mem)srcV.ptr[0],
            srcY.pitch[0], srcU.pitch[0],
            dstY0.width, dstY0.height, dstU0.width, dstU0.height,
            srcXOffY, srcYOffY0, srcXOffUV, srcYOffUV0,
            progVY.offset->mem(), progVY.coeff->mem(),
            progHY.offset->mem(), progHY.coeffVec4->mem(),
            progVUV.offset->mem(), progVUV.coeff->mem(),
            progHUV.offset->mem(), progHUV.coeffVec4->mem(),
            groupsX_Y, groupsY_Y, groupsX_UV, groupsY_UV,
            KFM_UCF_NOISE_LIMIT_NMIN, KFM_UCF_NOISE_LIMIT_RANGE);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("UCF一括融合前処理に失敗: %s.\n"), get_err_mes(err));
        return err;
    }

    auto pushEntry = [&](KfmCachedUcfNoise& entry) {
        writeFrameInfoDump("ucf-field", &fieldInfo);
        copyFramePropWithoutRes(&entry.frame->frame, &fieldInfo);
        entry.frame->frame.dataList = pInputFrame->dataList;
        kfmEraseRtgmcSearchLumaFrameData(&entry.frame->frame);
        writeFrameInfoDump("ucf-noise-clip", &entry.frame->frame);
        entry.event = bothEvent;
        m_ucfNoiseCache.push_back(std::move(entry));
        while (m_ucfNoiseCache.size() > sourceCacheLimit()) {
            m_ucfNoiseCache.pop_front();
        }
    };
    pushEntry(entry0);
    sts = analyzeUcfNoiseDebug(queue);
    if (sts != RGY_ERR_NONE) return sts;
    pushEntry(entry1);
    sts = analyzeUcfNoiseDebug(queue);
    if (sts != RGY_ERR_NONE) return sts;

    if (handled) *handled = true;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::runUcfNoiseLimitStage(const RGYFilterParamKfm& prm, const RGYFrameInfo *pSrcFrame, const RGYFrameInfo *pNoiseFrame,
    int fieldIndex, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    (void)prm;
    if (!pSrcFrame || !pNoiseFrame || !pSrcFrame->ptr[0] || !pNoiseFrame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    if (!m_programs[KFM_PROG_UCF].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    if (pSrcFrame->width != pNoiseFrame->width || pSrcFrame->height != pNoiseFrame->height || pSrcFrame->csp != pNoiseFrame->csp) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF noise limit input pair (src %dx%d %s, noise %dx%d %s).\n"),
            pSrcFrame->width, pSrcFrame->height, RGY_CSP_NAMES[pSrcFrame->csp],
            pNoiseFrame->width, pNoiseFrame->height, RGY_CSP_NAMES[pNoiseFrame->csp]);
        return RGY_ERR_INVALID_PARAM;
    }
    KfmCachedUcfNoise entry;
    entry.fieldIndex = fieldIndex;
    entry.inputFrameId = pSrcFrame->inputFrameId;
    entry.timestamp = pSrcFrame->timestamp;
    entry.frame = acquireKfmFrame(*pSrcFrame, _T("UCF noise limit"));
    if (!entry.frame) {
        return RGY_ERR_MEMORY_ALLOC;
    }

    auto *pOutputFrame = &entry.frame->frame;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    RGYOpenCLEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto src = getPlane(pSrcFrame, (RGY_PLANE)iplane);
        const auto noise = getPlane(pNoiseFrame, (RGY_PLANE)iplane);
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        auto err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_noise_limit").config(queue, RGYWorkSize(32, 8), RGYWorkSize(dst.width, dst.height), waitHere, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)src.ptr[0], src.pitch[0],
            (cl_mem)noise.ptr[0], noise.pitch[0],
            dst.width, dst.height,
            KFM_UCF_NOISE_LIMIT_NMIN, KFM_UCF_NOISE_LIMIT_RANGE);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_noise_limit (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }

    copyFramePropWithoutRes(pOutputFrame, pSrcFrame);
    pOutputFrame->dataList = pSrcFrame->dataList;
    kfmEraseRtgmcSearchLumaFrameData(pOutputFrame);
    writeFrameInfoDump("ucf-noise-clip", pOutputFrame);
    auto sts = dumpStageFrame("ucf-noise-clip", pOutputFrame, fieldIndex, queue,
        (prevEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (prevEvent() != nullptr) {
        entry.event = prevEvent;
    }
    m_ucfNoiseCache.push_back(std::move(entry));
    while (m_ucfNoiseCache.size() > sourceCacheLimit()) {
        m_ucfNoiseCache.pop_front();
    }
    return analyzeUcfNoiseDebug(queue);
}

RGY_ERR RGYFilterKfm::analyzeUcfNoiseDebug(RGYOpenCLQueue &queue) {
    if (m_ucfNoiseCache.size() < 3) {
        return RGY_ERR_NONE;
    }
    while (m_ucfNoiseCache.size() >= 3) {
        const auto& noise0 = m_ucfNoiseCache[0];
        const auto& noise1 = m_ucfNoiseCache[1];
        const auto& noise2 = m_ucfNoiseCache[2];
        if (noise0.fieldIndex < 0 || (noise0.fieldIndex & 1) != 0
            || noise1.fieldIndex != noise0.fieldIndex + 1
            || noise2.fieldIndex != noise0.fieldIndex + 2) {
            m_ucfNoiseCache.pop_front();
            continue;
        }
        const int sourceIndex = noise0.fieldIndex >> 1;
        const auto *source0 = findSourceByIndexExact(sourceIndex);
        const auto *source1 = findSourceByIndexExact(sourceIndex + 1);
        if (!source0 || !source1 || !source0->paddedFrame || !source1->paddedFrame) {
            break;
        }
        auto sts = submitUcfNoiseResult(noise0, noise1, noise2, *source0, *source1, queue);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_ucfNoiseCache.pop_front();
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::submitUcfNoiseResult(const KfmCachedUcfNoise& noise0, const KfmCachedUcfNoise& noise1, const KfmCachedUcfNoise& noise2,
    const KfmCachedSource& source0, const KfmCachedSource& source1, RGYOpenCLQueue &queue) {
    if (!m_programs[KFM_PROG_UCF].get() || !noise0.frame || !noise1.frame || !noise2.frame || !source0.paddedFrame || !source1.paddedFrame) {
        return RGY_ERR_INVALID_CALL;
    }

    KfmPendingUcfNoiseResult pending;
    pending.sourceIndex = noise0.fieldIndex >> 1;
    pending.meta.srcw = source0.frame->frame.width;
    pending.meta.srch = source0.frame->frame.height;
    pending.meta.srcUVw = pending.meta.srcw >> 1;
    pending.meta.srcUVh = pending.meta.srch >> 1;
    const auto noiseY = getPlane(&noise0.frame->frame, RGY_PLANE_Y);
    const auto noiseUV = (RGY_CSP_PLANES[noise0.frame->frame.csp] > 1) ? getPlane(&noise0.frame->frame, RGY_PLANE_U) : RGYFrameInfo();
    pending.meta.noisew = noiseY.width;
    pending.meta.noiseh = noiseY.height;
    pending.meta.noiseUVw = noiseUV.ptr[0] ? (kfmCspHasInterleavedUV(noise0.frame->frame.csp) ? (noiseUV.width >> 1) : noiseUV.width) : 0;
    pending.meta.noiseUVh = noiseUV.ptr[0] ? noiseUV.height : 0;

    if (kfmUseFusedUcfPreprocess() && !stageDumpRequested(noise0.fieldIndex)) {
        return submitUcfNoiseResultFused(noise0, noise1, noise2, source0, source1, std::move(pending), queue);
    }

    std::vector<RGYOpenCLEvent> events;
    int partialCount = 0;
    const int localX = 32;
    const int localY = 8;
    const auto reservePartials = [&](int width4, int height) {
        return divCeil(width4, localX) * divCeil(height, localY);
    };
    const auto addPartialCount = [&](const RGYFrameInfo *frame, bool diff) {
        const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[frame->csp];
        const int planes = RGY_CSP_PLANES[frame->csp];
        for (int iplane = 0; iplane < planes; iplane++) {
            const auto plane = getPlane(frame, (RGY_PLANE)iplane);
            const int width4 = plane.width >> 2;
            const bool chromaPlane = iplane != 0 && chromaFmt != RGY_CHROMAFMT_MONOCHROME;
            const int yShift = (chromaPlane && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
            const int vpad = KFM_SOURCE_VPAD >> yShift;
            const int height = diff ? plane.height - vpad * 2 : plane.height;
            if (width4 > 0 && height > 0 && (plane.width & 3) == 0) {
                partialCount += reservePartials(width4, height);
            }
        }
    };
    addPartialCount(&noise0.frame->frame, false);
    addPartialCount(&source0.paddedFrame->frame, true);
    if (partialCount <= 0) {
        RGYKFM::NoiseResult results[2] = {};
        pushUcfNoiseResultDump(pending.sourceIndex, results, pending.meta);
        return RGY_ERR_NONE;
    }
    const size_t requiredBytes = sizeof(RGYKFM::NoiseResult) * (size_t)partialCount;
    pending.resultBuf = acquireUcfNoiseResultBuf(requiredBytes);
    if (!pending.resultBuf) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF noise result buffer.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }

    int offset = 0;
    const auto launchNoise = [&](RGY_PLANE planeType, int resultPlane, std::vector<RGYOpenCLEvent> waitEvents) -> RGY_ERR {
        const auto p0 = getPlane(&noise0.frame->frame, planeType);
        const auto p1 = getPlane(&noise1.frame->frame, planeType);
        const auto p2 = getPlane(&noise2.frame->frame, planeType);
        const int width4 = p0.width >> 2;
        if (!p0.ptr[0] || !p1.ptr[0] || !p2.ptr[0] || width4 <= 0 || p0.height <= 0 || (p0.width & 3) != 0) {
            return RGY_ERR_NONE;
        }
        if (p0.width != p1.width || p0.width != p2.width || p0.height != p1.height || p0.height != p2.height) {
            return RGY_ERR_INVALID_PARAM;
        }
        const int count = reservePartials(width4, p0.height);
        RGYOpenCLEvent event;
        auto err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_analyze_noise_partial").config(queue, RGYWorkSize(localX, localY), RGYWorkSize(width4, p0.height), waitEvents, &event).launch(
            (cl_mem)pending.resultBuf->mem(), offset,
            (cl_mem)p0.ptr[0], (cl_mem)p1.ptr[0], (cl_mem)p2.ptr[0], p0.pitch[0],
            width4, p0.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_analyze_noise_partial (plane %d): %s.\n"), (int)planeType, get_err_mes(err));
            return err;
        }
        pending.segments.push_back({ offset, count, resultPlane });
        offset += count;
        if (event() != nullptr) {
            events.push_back(event);
        }
        return RGY_ERR_NONE;
    };
    const auto launchDiff = [&](RGY_PLANE planeType, int resultPlane, std::vector<RGYOpenCLEvent> waitEvents) -> RGY_ERR {
        const auto p0 = getPlane(&source0.paddedFrame->frame, planeType);
        const auto p1 = getPlane(&source1.paddedFrame->frame, planeType);
        const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[source0.paddedFrame->frame.csp];
        const bool chromaPlane = planeType != RGY_PLANE_Y && chromaFmt != RGY_CHROMAFMT_MONOCHROME;
        const int yShift = (chromaPlane && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
        const int vpad = KFM_SOURCE_VPAD >> yShift;
        const int height = p0.height - vpad * 2;
        const int width4 = p0.width >> 2;
        if (!p0.ptr[0] || !p1.ptr[0] || width4 <= 0 || height <= 0 || (p0.width & 3) != 0) {
            return RGY_ERR_NONE;
        }
        if (p0.width != p1.width || p0.height != p1.height) {
            return RGY_ERR_INVALID_PARAM;
        }
        const int count = reservePartials(width4, height);
        RGYOpenCLEvent event;
        auto err = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_analyze_diff_partial").config(queue, RGYWorkSize(localX, localY), RGYWorkSize(width4, height), waitEvents, &event).launch(
            (cl_mem)pending.resultBuf->mem(), offset,
            (cl_mem)p0.ptr[0], (cl_mem)p1.ptr[0], p0.pitch[0],
            width4, height, vpad);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_ucf_analyze_diff_partial (plane %d): %s.\n"), (int)planeType, get_err_mes(err));
            return err;
        }
        pending.segments.push_back({ offset, count, resultPlane });
        offset += count;
        if (event() != nullptr) {
            events.push_back(event);
        }
        return RGY_ERR_NONE;
    };

    std::vector<RGYOpenCLEvent> noiseWaits;
    if (noise0.event() != nullptr) noiseWaits.push_back(noise0.event);
    if (noise1.event() != nullptr) noiseWaits.push_back(noise1.event);
    if (noise2.event() != nullptr) noiseWaits.push_back(noise2.event);
    auto sts = launchNoise(RGY_PLANE_Y, 0, noiseWaits);
    if (sts != RGY_ERR_NONE) return sts;
    const bool interleavedUV = kfmCspHasInterleavedUV(noise0.frame->frame.csp);
    if (interleavedUV) {
        sts = launchNoise(RGY_PLANE_U, 1, noiseWaits);
        if (sts != RGY_ERR_NONE) return sts;
    } else if (RGY_CSP_PLANES[noise0.frame->frame.csp] >= 3) {
        sts = launchNoise(RGY_PLANE_U, 1, noiseWaits);
        if (sts != RGY_ERR_NONE) return sts;
        sts = launchNoise(RGY_PLANE_V, 1, noiseWaits);
        if (sts != RGY_ERR_NONE) return sts;
    }

    std::vector<RGYOpenCLEvent> diffWaits;
    if (source0.paddedEvent() != nullptr) diffWaits.push_back(source0.paddedEvent);
    if (source1.paddedEvent() != nullptr) diffWaits.push_back(source1.paddedEvent);
    sts = launchDiff(RGY_PLANE_Y, 0, diffWaits);
    if (sts != RGY_ERR_NONE) return sts;
    if (interleavedUV) {
        sts = launchDiff(RGY_PLANE_U, 1, diffWaits);
        if (sts != RGY_ERR_NONE) return sts;
    } else if (RGY_CSP_PLANES[source0.paddedFrame->frame.csp] >= 3) {
        sts = launchDiff(RGY_PLANE_U, 1, diffWaits);
        if (sts != RGY_ERR_NONE) return sts;
        sts = launchDiff(RGY_PLANE_V, 1, diffWaits);
        if (sts != RGY_ERR_NONE) return sts;
    }

    sts = pending.resultBuf->queueMapBuffer(queue, CL_MAP_READ, events, RGY_CL_MAP_BLOCK_NONE, "kfm.ucf.noise.result");
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to map KFM UCF noise result buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }
    queue.flush();
    m_pendingUcfNoiseResults.push_back(std::move(pending));
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::submitUcfNoiseResultFused(const KfmCachedUcfNoise& noise0, const KfmCachedUcfNoise& noise1, const KfmCachedUcfNoise& noise2,
    const KfmCachedSource& source0, const KfmCachedSource& source1, KfmPendingUcfNoiseResult&& pending, RGYOpenCLQueue &queue) {
    const int localX = 32;
    const int localY = 8;
    const int planes = RGY_CSP_PLANES[noise0.frame->frame.csp];
    const bool pairRows = RGY_CSP_BIT_DEPTH[noise0.frame->frame.csp] <= 8;
    int partialCount = 0;
    for (int i = 0; i < planes; i++) {
        const auto n = getPlane(&noise0.frame->frame, (RGY_PLANE)i);
        const auto d = getPlane(&source0.paddedFrame->frame, (RGY_PLANE)i);
        const int workH = pairRows ? divCeil(d.height, 2) : d.height;
        partialCount += divCeil(divCeil(std::max(n.width, d.width) >> 2, 4), localX) * divCeil(workH, localY);
    }
    if (partialCount <= 0) {
        return RGY_ERR_INVALID_PARAM;
    }
    // 中間部分和バッファは前回reduce完了イベントに依存させて再利用し、毎フレームの確保・解放を避ける。
    const size_t partialBytes = sizeof(RGYKFM::NoiseResult) * (size_t)partialCount;
    if (!m_ucfNoisePartialBuf || m_ucfNoisePartialBuf->size() < partialBytes) {
        m_ucfNoisePartialBuf = m_cl->createBuffer(partialBytes, CL_MEM_READ_WRITE);
        m_ucfNoisePartialEvent.reset();
        if (!m_ucfNoisePartialBuf) {
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    // 結果バッファは最大CAPACITYフレーム分をバッチ化してALLOC_HOST_PTRで共有し、
    // 毎フレームのclEnqueueReadBufferによるホストブロックを排除する。
    if (!m_activeUcfNoiseBatch || m_activeUcfNoiseBatch->count >= KfmUcfNoiseResultBatch::CAPACITY) {
        auto batch = std::make_shared<KfmUcfNoiseResultBatch>();
        const size_t batchBytes = sizeof(RGYKFM::NoiseResult) * 2 * (size_t)KfmUcfNoiseResultBatch::CAPACITY;
        if (!m_ucfNoiseBatchBufPool.empty()) {
            batch->resultBuf = std::move(m_ucfNoiseBatchBufPool.front());
            m_ucfNoiseBatchBufPool.pop_front();
        } else {
            batch->resultBuf = m_cl->createBuffer(batchBytes, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR);
        }
        if (!batch->resultBuf) {
            return RGY_ERR_MEMORY_ALLOC;
        }
        // アトミック直接加算に備えてバッチ確保時に1回だけゼロクリアする(64フレームに1回)。
        const cl_uint zeroPattern = 0;
        const cl_int fillErr = clEnqueueFillBuffer(queue.get(), batch->resultBuf->mem(),
            &zeroPattern, sizeof(zeroPattern), 0, batchBytes, 0, nullptr, batch->zeroEvent.reset_ptr());
        if (fillErr != CL_SUCCESS) {
            return err_cl_to_rgy(fillErr);
        }
        m_activeUcfNoiseBatch = std::move(batch);
    }
    auto batch = m_activeUcfNoiseBatch;
    const int slot = batch->count;
    std::vector<RGYOpenCLEvent> waits;
    if (batch->zeroEvent() != nullptr) waits.push_back(batch->zeroEvent);
    if (noise0.event() != nullptr) waits.push_back(noise0.event);
    if (noise1.event() != nullptr) waits.push_back(noise1.event);
    if (noise2.event() != nullptr) waits.push_back(noise2.event);
    if (source0.paddedEvent() != nullptr) waits.push_back(source0.paddedEvent);
    if (source1.paddedEvent() != nullptr) waits.push_back(source1.paddedEvent);

    // 8bit 3プレーン平面形式ではY/U/Vを一括起動し、64bitアトミック直接加算でanalyze_reduceを省略する。
    if (pairRows && planes == 3) {
        const auto n0Y = getPlane(&noise0.frame->frame, RGY_PLANE_Y);
        const auto n1Y = getPlane(&noise1.frame->frame, RGY_PLANE_Y);
        const auto n2Y = getPlane(&noise2.frame->frame, RGY_PLANE_Y);
        const auto n0U = getPlane(&noise0.frame->frame, RGY_PLANE_U);
        const auto n1U = getPlane(&noise1.frame->frame, RGY_PLANE_U);
        const auto n2U = getPlane(&noise2.frame->frame, RGY_PLANE_U);
        const auto n0V = getPlane(&noise0.frame->frame, RGY_PLANE_V);
        const auto n1V = getPlane(&noise1.frame->frame, RGY_PLANE_V);
        const auto n2V = getPlane(&noise2.frame->frame, RGY_PLANE_V);
        const auto d0Y = getPlane(&source0.paddedFrame->frame, RGY_PLANE_Y);
        const auto d1Y = getPlane(&source1.paddedFrame->frame, RGY_PLANE_Y);
        const auto d0U = getPlane(&source0.paddedFrame->frame, RGY_PLANE_U);
        const auto d1U = getPlane(&source1.paddedFrame->frame, RGY_PLANE_U);
        const auto d0V = getPlane(&source0.paddedFrame->frame, RGY_PLANE_V);
        const auto d1V = getPlane(&source1.paddedFrame->frame, RGY_PLANE_V);
        const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[source0.paddedFrame->frame.csp];
        const int vpadY = KFM_SOURCE_VPAD;
        const int vpadUV = KFM_SOURCE_VPAD >> ((chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0);
        const int diffHY = d0Y.height - vpadY * 2;
        const int diffHUV = d0U.height - vpadUV * 2;
        const int noiseW4Y = ((n0Y.width & 3) == 0) ? (n0Y.width >> 2) : 0;
        const int diffW4Y = ((d0Y.width & 3) == 0) ? (d0Y.width >> 2) : 0;
        const int noiseW4UV = ((n0U.width & 3) == 0) ? (n0U.width >> 2) : 0;
        const int diffW4UV = ((d0U.width & 3) == 0) ? (d0U.width >> 2) : 0;
        const int w4Y = std::max(noiseW4Y, diffW4Y);
        const int hY = std::max(n0Y.height, diffHY);
        const int w4UV = std::max(noiseW4UV, diffW4UV);
        const int hUV = std::max(n0U.height, diffHUV);
        if (n0Y.ptr[0] && n1Y.ptr[0] && n2Y.ptr[0] && n0U.ptr[0] && n1U.ptr[0] && n2U.ptr[0] && n0V.ptr[0] && n1V.ptr[0] && n2V.ptr[0]
            && d0Y.ptr[0] && d1Y.ptr[0] && d0U.ptr[0] && d1U.ptr[0] && d0V.ptr[0] && d1V.ptr[0]
            && n0U.pitch[0] == n0V.pitch[0] && d0U.pitch[0] == d0V.pitch[0]
            && n0U.width == n0V.width && n0U.height == n0V.height
            && d0U.width == d0V.width && d0U.height == d0V.height
            && w4Y > 0 && hY > 0 && w4UV > 0 && hUV > 0) {
            const int gxY = divCeil(divCeil(w4Y, 4), localX);
            const int gyY = divCeil(divCeil(hY, 2), localY);
            const int cntY = gxY * gyY;
            const int gxUV = divCeil(divCeil(w4UV, 4), localX);
            const int gyUV = divCeil(divCeil(hUV, 2), localY);
            const int cntUV = gxUV * gyUV;
            const int totalGroups = cntY + cntUV * 2;
            RGYOpenCLEvent atomicEv;
            auto sts = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_analyze_420_atomic")
                .config(queue, RGYWorkSize(localX, localY), RGYWorkSize(totalGroups * localX, localY), waits, &atomicEv)
                .launch(batch->resultBuf->mem(), slot * 2,
                    (cl_mem)n0Y.ptr[0], (cl_mem)n1Y.ptr[0], (cl_mem)n2Y.ptr[0],
                    (cl_mem)n0U.ptr[0], (cl_mem)n1U.ptr[0], (cl_mem)n2U.ptr[0],
                    (cl_mem)n0V.ptr[0], (cl_mem)n1V.ptr[0], (cl_mem)n2V.ptr[0],
                    n0Y.pitch[0], n0U.pitch[0],
                    noiseW4Y, n0Y.height, noiseW4UV, n0U.height,
                    (cl_mem)d0Y.ptr[0], (cl_mem)d1Y.ptr[0],
                    (cl_mem)d0U.ptr[0], (cl_mem)d1U.ptr[0],
                    (cl_mem)d0V.ptr[0], (cl_mem)d1V.ptr[0],
                    d0Y.pitch[0], d0U.pitch[0],
                    diffW4Y, diffHY, vpadY,
                    diffW4UV, diffHUV, vpadUV,
                    gxY, cntY, gxUV, cntUV);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("UCF一括アトミック集計に失敗: %s.\n"), get_err_mes(sts));
                return sts;
            }
            batch->lastReduceEvent = atomicEv;
            batch->count = slot + 1;
            pending.batch = std::move(batch);
            pending.batchSlot = slot;
            m_pendingUcfNoiseResults.push_back(std::move(pending));
            return RGY_ERR_NONE;
        }
    }

    if (m_ucfNoisePartialEvent() != nullptr) waits.push_back(m_ucfNoisePartialEvent);
    int offset = 0;
    int lumaCount = 0;
    std::vector<RGYOpenCLEvent> events;
    for (int i = 0; i < planes; i++) {
        const auto plane = (RGY_PLANE)i;
        const auto n0 = getPlane(&noise0.frame->frame, plane);
        const auto n1 = getPlane(&noise1.frame->frame, plane);
        const auto n2 = getPlane(&noise2.frame->frame, plane);
        const auto d0 = getPlane(&source0.paddedFrame->frame, plane);
        const auto d1 = getPlane(&source1.paddedFrame->frame, plane);
        const auto chromaFmt = RGY_CSP_CHROMA_FORMAT[source0.paddedFrame->frame.csp];
        const int yShift = (i != 0 && chromaFmt == RGY_CHROMAFMT_YUV420) ? 1 : 0;
        const int vpad = KFM_SOURCE_VPAD >> yShift;
        const int height = d0.height - vpad * 2;
        if (!n0.ptr[0] || !n1.ptr[0] || !n2.ptr[0] || !d0.ptr[0] || !d1.ptr[0]
            || n0.width != n1.width || n0.width != n2.width || n0.height != n1.height || n0.height != n2.height
            || d0.width != d1.width || d0.height != d1.height) {
            return RGY_ERR_INVALID_PARAM;
        }
        // 元の部分集計と同じく4画素単位で扱えないplaneは寄与させない。
        const int noiseWidth4 = ((n0.width & 3) == 0) ? n0.width >> 2 : 0;
        const int diffWidth4 = ((d0.width & 3) == 0) ? d0.width >> 2 : 0;
        const int width4 = std::max(noiseWidth4, diffWidth4);
        const int workHeight = std::max(n0.height, height);
        if (width4 <= 0 || workHeight <= 0) {
            continue;
        }
        const int dispatchH = pairRows ? divCeil(workHeight, 2) : workHeight;
        const int count = divCeil(divCeil(width4, 4), localX) * divCeil(dispatchH, localY);
        RGYOpenCLEvent event;
        auto sts = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_analyze_partial")
            .config(queue, RGYWorkSize(localX, localY), RGYWorkSize(divCeil(width4, 4), dispatchH), waits, &event)
            .launch(m_ucfNoisePartialBuf->mem(), offset,
                (cl_mem)n0.ptr[0], (cl_mem)n1.ptr[0], (cl_mem)n2.ptr[0], n0.pitch[0], noiseWidth4, n0.height,
                (cl_mem)d0.ptr[0], (cl_mem)d1.ptr[0], d0.pitch[0], diffWidth4, height, vpad);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("UCF融合部分集計に失敗 (plane %d): %s.\n"), i, get_err_mes(sts));
            return sts;
        }
        offset += count;
        if (i == 0) lumaCount = count;
        events.push_back(event);
    }
    // YとUVを別のwork groupで最終集計し、バッチバッファのスロットへ書き込む。
    // 実際のCPU読み戻しはresolveUcfNoiseResultでバッチ単位にまとめて行う。
    RGYOpenCLEvent reduced;
    auto sts = m_programs[KFM_PROG_UCF].get()->kernel("kernel_kfm_ucf_analyze_reduce")
        .config(queue, RGYWorkSize(256), RGYWorkSize(512), events, &reduced)
        .launch(batch->resultBuf->mem(), slot * 2, m_ucfNoisePartialBuf->mem(), lumaCount, offset - lumaCount);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    m_ucfNoisePartialEvent = reduced;
    batch->lastReduceEvent = reduced;
    batch->count = slot + 1;
    pending.batch = std::move(batch);
    pending.batchSlot = slot;
    m_pendingUcfNoiseResults.push_back(std::move(pending));
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::resolveUcfNoiseResult(KfmPendingUcfNoiseResult& pending, RGYOpenCLQueue &queue) {
    if (pending.batch) {
        auto& batch = *pending.batch;
        if (!batch.resolved) {
            // 現在書き込み中のバッチを読み戻す場合は閉じて、次フレームから別バッファを使う。
            if (m_activeUcfNoiseBatch == pending.batch) {
                m_activeUcfNoiseBatch.reset();
            }
            if (!batch.resultBuf || batch.count <= 0) {
                return RGY_ERR_NULL_PTR;
            }
            std::vector<RGYOpenCLEvent> waitEvents;
            if (batch.lastReduceEvent() != nullptr) {
                waitEvents.push_back(batch.lastReduceEvent);
            }
            auto sts = batch.resultBuf->queueMapBuffer(queue, CL_MAP_READ, waitEvents, RGY_CL_MAP_BLOCK_ALL, "kfm.ucf.noise.batch");
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to map KFM UCF noise batch buffer: %s.\n"), get_err_mes(sts));
                return sts;
            }
            const auto *mapped = reinterpret_cast<const RGYKFM::NoiseResult *>(batch.resultBuf->mappedPtr());
            if (!mapped) {
                batch.resultBuf->unmapBuffer(queue);
                return RGY_ERR_NULL_PTR;
            }
            const size_t elemCount = (size_t)batch.count * 2;
            batch.hostResults.assign(mapped, mapped + elemCount);
            sts = batch.resultBuf->unmapBuffer(queue);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to unmap KFM UCF noise batch buffer: %s.\n"), get_err_mes(sts));
                return sts;
            }
            static constexpr size_t KFM_UCF_BATCH_POOL_MAX = 8;
            if (m_ucfNoiseBatchBufPool.size() < KFM_UCF_BATCH_POOL_MAX) {
                m_ucfNoiseBatchBufPool.push_back(std::move(batch.resultBuf));
            } else {
                batch.resultBuf.reset();
            }
            batch.lastReduceEvent.reset();
            batch.resolved = true;
        }
        const size_t idx = (size_t)pending.batchSlot * 2;
        if (pending.batchSlot < 0 || idx + 1 >= batch.hostResults.size()) {
            return RGY_ERR_INVALID_CALL;
        }
        RGYKFM::NoiseResult results[2] = { batch.hostResults[idx + 0], batch.hostResults[idx + 1] };
        pushUcfNoiseResultDump(pending.sourceIndex, results, pending.meta);
        pending.batch.reset();
        return RGY_ERR_NONE;
    }
    if (!pending.resultBuf) {
        return RGY_ERR_NULL_PTR;
    }
    RGYKFM::NoiseResult results[2] = {};
    if (pending.hostResults) {
        auto sts = pending.readEvent.wait();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM UCF noise result read event: %s.\n"), get_err_mes(sts));
            return sts;
        }
        results[0] = pending.hostResults[0];
        results[1] = pending.hostResults[1];
    } else {
        // unmap失敗後に終了処理から再度呼ばれても、破棄済みのマップを参照しない。
        if (!pending.resultBuf->isMapped()) return RGY_ERR_INVALID_CALL;
        auto sts = pending.resultBuf->mapEvent().wait();
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM UCF noise result map event: %s.\n"), get_err_mes(sts));
            return sts;
        }
        const auto *partials = reinterpret_cast<const RGYKFM::NoiseResult *>(pending.resultBuf->mappedPtr());
        if (!partials) {
            pending.resultBuf->unmapBuffer(queue);
            return RGY_ERR_NULL_PTR;
        }
        results[0] = {};
        results[1] = {};
        for (const auto& segment : pending.segments) {
            auto& result = results[segment.plane];
            for (int i = 0; i < segment.count; i++) {
                const auto& partial = partials[segment.offset + i];
                result.noise0 += partial.noise0;
                result.noise1 += partial.noise1;
                result.noiseR0 += partial.noiseR0;
                result.noiseR1 += partial.noiseR1;
                result.diff0 += partial.diff0;
                result.diff1 += partial.diff1;
            }
        }
        sts = pending.resultBuf->unmapBuffer(queue);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to unmap KFM UCF noise result buffer: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }
    pushUcfNoiseResultDump(pending.sourceIndex, results, pending.meta);
    releaseUcfNoiseResultBuf(std::move(pending.partialBuf));
    releaseUcfNoiseResultBuf(std::move(pending.resultBuf));
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::resolveUcfNoiseResults(int sourceIndex, RGYOpenCLQueue &queue) {
    while (!m_pendingUcfNoiseResults.empty() && m_pendingUcfNoiseResults.front().sourceIndex <= sourceIndex) {
        auto sts = resolveUcfNoiseResult(m_pendingUcfNoiseResults.front(), queue);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_pendingUcfNoiseResults.pop_front();
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::resolveAllUcfNoiseResults(RGYOpenCLQueue &queue) {
    while (!m_pendingUcfNoiseResults.empty()) {
        auto sts = resolveUcfNoiseResult(m_pendingUcfNoiseResults.front(), queue);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_pendingUcfNoiseResults.pop_front();
    }
    return RGY_ERR_NONE;
}

std::unique_ptr<RGYCLBuf> RGYFilterKfm::acquireUcfNoiseResultBuf(size_t requiredBytes, cl_mem_flags flags) {
    auto it = std::find_if(m_ucfNoiseResultBufPool.begin(), m_ucfNoiseResultBufPool.end(),
        [requiredBytes, flags](const std::unique_ptr<RGYCLBuf>& buf) {
            return buf && buf->size() == requiredBytes && buf->flags() == flags;
        });
    if (it != m_ucfNoiseResultBufPool.end()) {
        auto buf = std::move(*it);
        m_ucfNoiseResultBufPool.erase(it);
        return buf;
    }
    return m_cl->createBuffer(requiredBytes, flags);
}

std::unique_ptr<RGYCLBuf> RGYFilterKfm::acquireFMCountBuf(size_t requiredBytes) {
    auto it = std::find_if(m_fmCountBufPool.begin(), m_fmCountBufPool.end(),
        [requiredBytes](const std::unique_ptr<RGYCLBuf>& buf) { return buf && buf->size() == requiredBytes; });
    if (it != m_fmCountBufPool.end()) {
        auto buf = std::move(*it);
        m_fmCountBufPool.erase(it);
        return buf;
    }
    return m_cl->createBuffer(requiredBytes, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR);
}

void RGYFilterKfm::releaseFMCountBuf(std::unique_ptr<RGYCLBuf>&& buf) {
    if (!buf) {
        return;
    }
    static constexpr size_t KFM_FMCOUNT_BUF_POOL_MAX = KFM_FMCOUNT_PAIRS * 2;
    m_fmCountBufPool.push_back(std::move(buf));
    while (m_fmCountBufPool.size() > KFM_FMCOUNT_BUF_POOL_MAX) {
        m_fmCountBufPool.pop_front();
    }
}

void RGYFilterKfm::releaseUcfNoiseResultBuf(std::unique_ptr<RGYCLBuf>&& buf) {
    if (!buf) {
        return;
    }
    static constexpr size_t KFM_UCF_NOISE_RESULT_BUF_POOL_MAX = 16;
    m_ucfNoiseResultBufPool.push_back(std::move(buf));
    while (m_ucfNoiseResultBufPool.size() > KFM_UCF_NOISE_RESULT_BUF_POOL_MAX) {
        m_ucfNoiseResultBufPool.pop_front();
    }
}

// イベント待機の失敗だけでは、非同期転送がホストへの書き込みを終えたとは限らない。
// 負の実行状態も終了を示す。状態が不明な場合は読み戻しを発行したキューで待つ。
static bool kfmReadbackStopped(const RGYOpenCLEvent& event) {
    cl_int status = CL_QUEUED;
    if (clGetEventInfo(event(), CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr) == CL_SUCCESS && status <= CL_COMPLETE) {
        return true;
    }
    cl_command_queue queue = nullptr;
    return clGetEventInfo(event(), CL_EVENT_COMMAND_QUEUE, sizeof(queue), &queue, nullptr) == CL_SUCCESS
        && queue && clFinish(queue) == CL_SUCCESS;
}

RGY_ERR RGYFilterKfm::clearPendingFMCounts() {
    m_previousFMCounts = {};
    m_previousFMCountCycle = -1;
    if (m_pendingFMCounts.empty()) {
        return RGY_ERR_NONE;
    }

    RGY_ERR sts = RGY_ERR_NONE;
    for (auto& pending : m_pendingFMCounts) {
        RGY_ERR waitSts = RGY_ERR_NONE;
        if (pending.countBuf && pending.countBuf->isMapped()) {
            const auto evSts = pending.countBuf->mapEvent().wait();
            if (evSts != RGY_ERR_NONE) {
                waitSts = evSts;
            }
            const auto unmapSts = pending.countBuf->unmapBuffer();
            if (unmapSts != RGY_ERR_NONE && waitSts == RGY_ERR_NONE) {
                waitSts = unmapSts;
            }
        } else {
            for (auto& ev : pending.waitEvents) {
                if (ev() != nullptr) {
                    const auto evSts = ev.wait();
                    if (evSts != RGY_ERR_NONE && waitSts == RGY_ERR_NONE) {
                        waitSts = evSts;
                    }
                }
            }
        }
        if (waitSts == RGY_ERR_NONE) {
            releaseFMCountBuf(std::move(pending.countBuf));
        } else if (sts == RGY_ERR_NONE) {
            sts = waitSts;
        }
    }
    m_pendingFMCounts.clear();
    return sts;
}

void RGYFilterKfm::pushUcfNoiseResultDump(int sourceIndex, const RGYKFM::NoiseResult (&results)[2], const RGYKFM::UCFNoiseMeta& meta) {
    KfmUcfNoiseDumpRecord record;
    record.sourceIndex = sourceIndex;
    record.results[0] = results[0];
    record.results[1] = results[1];
    record.meta = meta;
    record.valid = true;

    m_ucfNoiseResultCache.push_back(record);
    auto neededByPending = [this](int sourceIndex) {
        for (const auto& pending : m_pendingUcfNoiseResults) {
            if (sourceIndex == pending.sourceIndex || sourceIndex == pending.sourceIndex + 1) {
                return true;
            }
        }
        return false;
    };
    while (m_ucfNoiseResultCache.size() > sourceCacheLimit() && !neededByPending(m_ucfNoiseResultCache.front().sourceIndex)) {
        m_ucfNoiseResultCache.pop_front();
    }

    if (m_fpUcfNoise) {
        if (m_pendingUcfNoiseDump.valid) {
            writeUcfNoiseResultDump(m_pendingUcfNoiseDump, &record);
        }
        m_pendingUcfNoiseDump = record;
    }
}

void RGYFilterKfm::writeUcfNoiseResultDump(const KfmUcfNoiseDumpRecord& record, const KfmUcfNoiseDumpRecord *nextRecord) {
    if (!m_fpUcfNoise) {
        return;
    }
    KfmUcfCalcDumpInfo calc0 = {};
    KfmUcfCalcDumpInfo calc1 = {};
    bool hasCalc0 = false;
    bool hasCalc1 = false;
    try {
        calc0 = kfmUcfCalcDumpInfo(record.meta, record.results, nullptr, false);
        hasCalc0 = true;
        if (nextRecord) {
            calc1 = kfmUcfCalcDumpInfo(record.meta, record.results, nextRecord->results, true);
            hasCalc1 = true;
        }
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_WARN, _T("failed to calculate KFM UCF classification dump for frame %d: %s.\n"), record.sourceIndex, char_to_tstring(e.what()).c_str());
    }
    static const char *planeNames[2] = { "Y", "UV" };
    for (int i = 0; i < 2; i++) {
        const auto& r = record.results[i];
        fprintf(m_fpUcfNoise, "%d\t%s\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%s\t%s\t",
            record.sourceIndex, planeNames[i],
            (unsigned long long)r.noise0,
            (unsigned long long)r.noise1,
            (unsigned long long)r.noiseR0,
            (unsigned long long)r.noiseR1,
            (unsigned long long)r.diff0,
            (unsigned long long)r.diff1,
            hasCalc0 ? calc0.classification : "",
            hasCalc1 ? calc1.classification : "");
        if (hasCalc0) {
            fprintf(m_fpUcfNoise, "%.12g", calc0.fieldDiff);
        }
        fprintf(m_fpUcfNoise, "\t");
        if (hasCalc1) {
            fprintf(m_fpUcfNoise, "%.12g", calc1.fieldDiff);
        }
        fprintf(m_fpUcfNoise, "\t");
        if (hasCalc0) {
            fprintf(m_fpUcfNoise, "%.12g", calc0.diff);
        }
        fprintf(m_fpUcfNoise, "\t");
        if (hasCalc1) {
            fprintf(m_fpUcfNoise, "%.12g", calc1.diff);
        }
        fprintf(m_fpUcfNoise, "\n");
    }
    fflush(m_fpUcfNoise);
}

void RGYFilterKfm::flushUcfNoiseResultDump() {
    if (m_pendingUcfNoiseDump.valid) {
        writeUcfNoiseResultDump(m_pendingUcfNoiseDump, nullptr);
        m_pendingUcfNoiseDump = KfmUcfNoiseDumpRecord();
    }
}

const RGYFrameInfo *RGYFilterKfm::selectUcfDecomb30Frame(int sourceIndex, const RGYFrameInfo *deint30, std::vector<RGYOpenCLEvent> *wait_events) const {
    if (!deint30 || sourceIndex < 0) {
        return deint30;
    }
    const auto selection = planUcfDecomb30Frame(sourceIndex);
    const KfmRtgmcLane *lane = nullptr;
    if (selection.lane == KFM_UCF_LANE_BEFORE) {
        lane = &m_before60Lane;
    } else if (selection.lane == KFM_UCF_LANE_AFTER) {
        lane = &m_after60Lane;
    }
    if (selection.type == KFM_UCF24_SELECT_FRAME && lane && selection.n60 >= 0) {
        const auto *entry = findCachedDeint60Frame(*lane, selection.n60, wait_events);
        return (entry && entry->frame && entry->frame->frame.ptr[0]) ? &entry->frame->frame : deint30;
    }
    return deint30;
}

RGYFilterKfm::KfmUcf24Selection RGYFilterKfm::planUcfDecomb30Frame(int sourceIndex) const {
    KfmUcf24Selection selection;
    if (sourceIndex < 0) {
        return selection;
    }
    const auto *noise = findUcfNoiseResult(sourceIndex);
    if (!noise || !noise->valid) {
        return selection;
    }

    RGYKFM::DecombUCFParam param;
    RGYKFM::DECOMB_UCF_RESULT result = RGYKFM::DECOMB_UCF_CLEAN_1;
    try {
        result = RGYKFM::CalcDecombUCF(&noise->meta, &param, noise->results, nullptr, false);
    } catch (...) {
        return selection;
    }

    const int n60 = sourceIndex * 2;
    if (result == RGYKFM::DECOMB_UCF_USE_0) {
        selection.type = KFM_UCF24_SELECT_FRAME;
        selection.lane = KFM_UCF_LANE_BEFORE;
        selection.n60 = n60;
        return selection;
    }
    if (result == RGYKFM::DECOMB_UCF_USE_1) {
        selection.type = KFM_UCF24_SELECT_FRAME;
        selection.lane = KFM_UCF_LANE_AFTER;
        selection.n60 = n60 + 1;
        return selection;
    }
    return selection;
}

bool RGYFilterKfm::getUcf60FieldDiff(int nstart, double (&diff)[4]) const {
    for (int i = 0; i < 4; i++) {
        const int n = nstart + i;
        const auto *noise = findUcfNoiseResult(n / 2);
        if (!noise || !noise->valid || noise->meta.srcw <= 0 || noise->meta.srch <= 0) {
            return false;
        }
        const double pixels = (double)noise->meta.srcw * noise->meta.srch;
        const uint64_t diffY = (n & 1) ? noise->results[0].diff1 : noise->results[0].diff0;
        const uint64_t diffUV = (n & 1) ? noise->results[1].diff1 : noise->results[1].diff0;
        diff[i] = (double)(diffY + diffUV) / (6.0 * pixels) * 100.0;
    }
    return true;
}

RGYFilterKfm::KfmUcf60Flag RGYFilterKfm::calcUcf60Flag(int n60) const {
    static const RGYKFM::DECOMB_UCF_RESULT replaceResults[2] = {
        RGYKFM::DECOMB_UCF_USE_0,
        RGYKFM::DECOMB_UCF_USE_1,
    };
    static constexpr double UCF60_SC_THRESH = 256.0;
    static constexpr double UCF60_DUP_THRESH = 2.5;

    RGYKFM::DecombUCFParam param;
    int useFrame = n60;
    bool isDirty = false;
    for (int i = 0; i < 2; i++) {
        const int n = n60 + i - 1;
        const auto *noise0 = findUcfNoiseResult(n / 2);
        const auto *noise1 = findUcfNoiseResult(n / 2 + 1);
        if (!noise0 || !noise0->valid || !noise1 || !noise1->valid) {
            continue;
        }

        RGYKFM::DECOMB_UCF_RESULT result = RGYKFM::DECOMB_UCF_CLEAN_1;
        try {
            result = RGYKFM::CalcDecombUCF(&noise0->meta, &param, noise0->results, noise1->results, (n & 1) != 0);
        } catch (...) {
            continue;
        }

        if (result == replaceResults[i]) {
            double diff[4] = {};
            if (i == 0) {
                if (getUcf60FieldDiff(n60 - 3, diff)) {
                    const double sc = diff[3] / (std::max(diff[0], diff[1]) + 0.0001);
                    if (sc > UCF60_DUP_THRESH && diff[3] > UCF60_SC_THRESH) {
                        useFrame = n60 - 1;
                    }
                }
            } else {
                if (getUcf60FieldDiff(n60 - 1, diff)) {
                    const double sc = diff[0] / (std::max(diff[2], diff[3]) + 0.0001);
                    if (sc > UCF60_DUP_THRESH && diff[0] > UCF60_SC_THRESH) {
                        useFrame = n60 + 1;
                    }
                }
            }
        } else if (result == RGYKFM::DECOMB_UCF_NOISY) {
            isDirty = true;
        }
    }

    if (useFrame == n60 && isDirty) {
        return KFM_UCF60_NR;
    }
    if (useFrame < n60) {
        return KFM_UCF60_PREV;
    }
    if (useFrame > n60) {
        return KFM_UCF60_NEXT;
    }
    return KFM_UCF60_NONE;
}

const RGYFilterKfm::KfmCachedDeint60 *RGYFilterKfm::selectUcfDecomb60Entry(int n60, const KfmCachedDeint60 *deint60, std::vector<RGYOpenCLEvent> *wait_events) const {
    if (!deint60 || n60 < 0) {
        return deint60;
    }
    const auto selection = planUcfDecomb60Frame(n60);
    const KfmRtgmcLane *lane = nullptr;
    if (selection.lane == KFM_UCF_LANE_BEFORE) {
        lane = &m_before60Lane;
    } else if (selection.lane == KFM_UCF_LANE_AFTER) {
        lane = &m_after60Lane;
    }
    if (lane && selection.n60 >= 0) {
        const auto *entry = findCachedDeint60Frame(*lane, selection.n60, wait_events);
        return (entry && entry->frame && entry->frame->frame.ptr[0]) ? entry : deint60;
    }
    return deint60;
}

const RGYFrameInfo *RGYFilterKfm::selectUcfDecomb60Frame(int n60, const RGYFrameInfo *deint60, std::vector<RGYOpenCLEvent> *wait_events) const {
    if (!deint60 || n60 < 0) {
        return deint60;
    }
    const auto selection = planUcfDecomb60Frame(n60);
    const KfmRtgmcLane *lane = nullptr;
    if (selection.lane == KFM_UCF_LANE_BEFORE) {
        lane = &m_before60Lane;
    } else if (selection.lane == KFM_UCF_LANE_AFTER) {
        lane = &m_after60Lane;
    }
    if (lane && selection.n60 >= 0) {
        const auto *entry = findCachedDeint60Frame(*lane, selection.n60, wait_events);
        return (entry && entry->frame && entry->frame->frame.ptr[0]) ? &entry->frame->frame : deint60;
    }
    return deint60;
}

RGYFilterKfm::KfmUcf60Selection RGYFilterKfm::planUcfDecomb60Frame(int n60) const {
    KfmUcf60Selection selection;
    if (n60 < 0) {
        return selection;
    }
    const auto centerFlag = calcUcf60Flag(n60);
    KfmUcf60Flag sideFlag = KFM_UCF60_NONE;
    for (int i = -1; i <= 1; i += 2) {
        const auto flag = calcUcf60Flag(n60 + i);
        if (flag == KFM_UCF60_PREV || flag == KFM_UCF60_NEXT) {
            if (i == -1) {
                sideFlag = KFM_UCF60_NEXT;
            } else {
                sideFlag = KFM_UCF60_PREV;
            }
        }
    }

    if (centerFlag == KFM_UCF60_PREV) {
        selection.lane = KFM_UCF_LANE_BEFORE;
        selection.n60 = n60 - 1;
    } else if (centerFlag == KFM_UCF60_NEXT) {
        selection.lane = KFM_UCF_LANE_AFTER;
        selection.n60 = n60 + 1;
    } else if (sideFlag == KFM_UCF60_PREV) {
        selection.lane = KFM_UCF_LANE_BEFORE;
        selection.n60 = n60;
    } else if (sideFlag == KFM_UCF60_NEXT) {
        selection.lane = KFM_UCF_LANE_AFTER;
        selection.n60 = n60;
    }
    return selection;
}

RGYFilterKfm::KfmUcf24Selection RGYFilterKfm::selectUcfDecomb24Frame(const RGYKFM::Frame24Info& frameInfo, const RGYFrameInfo *deint24, std::vector<RGYOpenCLEvent> *wait_events) const {
    auto selection = planUcfDecomb24Frame(frameInfo);
    selection.frame = deint24;
    if (selection.type != KFM_UCF24_SELECT_FRAME || selection.n60 < 0) {
        return selection;
    }
    const KfmRtgmcLane *lane = nullptr;
    if (selection.lane == KFM_UCF_LANE_BEFORE) {
        lane = &m_before60Lane;
    } else if (selection.lane == KFM_UCF_LANE_AFTER) {
        lane = &m_after60Lane;
    }
    if (lane) {
        const auto *entry = findCachedDeint60Frame(*lane, selection.n60, wait_events);
        if (entry && entry->frame && entry->frame->frame.ptr[0]) {
            selection.frame = &entry->frame->frame;
        }
    }
    return selection;
}

RGYFilterKfm::KfmUcf24Selection RGYFilterKfm::planUcfDecomb24Frame(const RGYKFM::Frame24Info& frameInfo) const {
    KfmUcf24Selection selection;
    if (frameInfo.numFields <= 0 || frameInfo.numFields > 6) {
        return selection;
    }

    bool cleanField[6] = { true, true, true, true, true, true };
    RGYKFM::DecombUCFParam param;
    for (int i = 0; i < frameInfo.numFields - 1; i++) {
        const int n60 = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex + i;
        const auto *noise0 = findUcfNoiseResult(n60 / 2);
        const auto *noise1 = findUcfNoiseResult(n60 / 2 + 1);
        if (!noise0 || !noise0->valid || !noise1 || !noise1->valid) {
            return selection;
        }

        RGYKFM::DECOMB_UCF_RESULT result = RGYKFM::DECOMB_UCF_CLEAN_1;
        try {
            result = RGYKFM::CalcDecombUCF(&noise0->meta, &param, noise0->results, noise1->results, (n60 & 1) != 0);
        } catch (...) {
            return selection;
        }

        if (result == RGYKFM::DECOMB_UCF_USE_0) {
            cleanField[i + 1] = false;
        } else if (result == RGYKFM::DECOMB_UCF_USE_1) {
            cleanField[i + 0] = false;
        } else if (result == RGYKFM::DECOMB_UCF_NOISY) {
            cleanField[i + 0] = false;
            cleanField[i + 1] = false;
        }
    }

    const bool hasDirty = std::find(cleanField, cleanField + frameInfo.numFields, false) != cleanField + frameInfo.numFields;
    if (!hasDirty) {
        return selection;
    }
    for (int i = 0; i < frameInfo.numFields - 1; i++) {
        if (cleanField[i] && cleanField[i + 1]) {
            selection.type = KFM_UCF24_SELECT_DWEAVE;
            selection.n60 = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex + i;
            selection.frame = nullptr;
            return selection;
        }
    }
    if (frameInfo.numFields <= 2) {
        const int n60start = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex;
        if (cleanField[0]) {
            selection.type = KFM_UCF24_SELECT_FRAME;
            selection.lane = KFM_UCF_LANE_BEFORE;
            selection.n60 = n60start;
            return selection;
        }
        if (cleanField[1]) {
            selection.type = KFM_UCF24_SELECT_FRAME;
            selection.lane = KFM_UCF_LANE_AFTER;
            selection.n60 = n60start + 1;
            return selection;
        }
    }
    return selection;
}

bool RGYFilterKfm::branchNrEnabled(const RGYFilterParamKfm& prm) const {
    return prm.kfm.nr && prm.kfm.debugStage == VppKfmDebugStage::None
        && (prm.kfm.mode == VppKfmMode::VFR || prm.kfm.mode == VppKfmMode::P24);
}

int RGYFilterKfm::branchNrSourceFloor() const {
    // 全21 pattern/4位相のk-1 baseで、現在n60/2から最古raw sourceへの後退は最大6枚。
    // 既存の基本lookbehind=8で覆い、隣接baseの追加5枚も残す。UCF primingは既存floorで扱う。
    return std::max(0, (m_nextSwitchN60 >> 1) - KFM_VFR_SOURCE_TRIM_LOOKBEHIND - 5);
}

RGY_ERR RGYFilterKfm::getNrBase(int branch, int index, bool drain, RGYOpenCLQueue& queue,
    std::shared_ptr<RGYCLFrame>& frame, RGYOpenCLEvent& event) {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || index < 0 || branch < 0 || branch > 1) return RGY_ERR_INVALID_PARAM;
    int imageIndex = index;
    bool rffImage = false;
    if (branch == 0 && prm->kfm.rff) {
        if (index < m_nrFilmOffset) return RGY_ERR_INVALID_CALL;
        if (index - m_nrFilmOffset >= (int)m_nrFilmImages.size()) return RGY_ERR_MORE_DATA;
        const auto plan = m_nrFilmImages[index - m_nrFilmOffset];
        imageIndex = plan.index;
        rffImage = plan.baseType == KFM_FRAME_RFF_24;
    }
    for (const auto& entry : m_nrBaseCache[branch]) {
        if (entry.index == index) {
            frame = entry.frame;
            event = entry.event;
            m_branchNrStats.baseHits++;
            return RGY_ERR_NONE;
        }
    }
    // cacheの所有権を外し、現在の窓がまだ参照していないbufferだけを再利用する。
    if (m_nrBaseCache[branch].size() >= 3) m_nrBaseCache[branch].pop_front();
    std::shared_ptr<RGYCLFrame> candidate;
    RGYOpenCLEvent reuseReady;
    for (auto& pooled : m_nrBasePool[branch]) {
        if (pooled.use_count() == 1) {
            candidate = pooled;
            // 前の窓による全readerはここより前に同じin-order queueへ投入済み。
            // markerを次のwriterにも待たせ、in-flightの読取りを上書きしない。
            const auto sts = queue.getmarker(reuseReady);
            if (sts != RGY_ERR_NONE) return sts;
            m_branchNrStats.baseReuses++;
            break;
        }
    }
    if (!candidate) {
        // cacheは前・現・次の3枚。ジャンプ時に現在窓の一時参照が残る最大2枚も許す。
        if (m_nrBasePool[branch].size() >= 5) return RGY_ERR_INVALID_CALL;
        candidate = std::shared_ptr<RGYCLFrame>(m_cl->createFrameBuffer(prm->frameOut));
        if (!candidate) return RGY_ERR_MEMORY_ALLOC;
        m_nrBasePool[branch].push_back(candidate);
        m_branchNrStats.baseAllocations++;
    }
    resetKfmFrameState(candidate->frame);
    auto allocate = [&](std::unique_ptr<RGYCLFrame>& target, bool super) -> RGY_ERR {
        if (!target) {
            auto info = prm->frameOut;
            if (super) { info.width = std::max(1, info.width >> 1); info.height = std::max(1, info.height >> 2); }
            target = m_cl->createFrameBuffer(info);
        }
        return target ? RGY_ERR_NONE : RGY_ERR_MEMORY_ALLOC;
    };
    for (auto& scratch : m_nrBaseWork) {
        const auto sts = allocate(scratch, false);
        if (sts != RGY_ERR_NONE) return sts;
    }
    auto sts = allocate(m_nrSuperWork[0], true);
    if (sts != RGY_ERR_NONE) return sts;
    auto raw = &m_nrBaseWork[0]->frame;
    std::vector<RGYOpenCLEvent> waits;
    if (reuseReady() != nullptr) waits.push_back(reuseReady);
    RGYOpenCLEvent ready;
    RGYKFM::Frame24Info film = {};
    if (branch == 0 && !rffImage) {
        const auto savedFrame = m_nextTelecine24Frame;
        const auto savedPts = m_nextTelecine24Pts;
        sts = renderTelecine24(raw, imageIndex, drain, queue, waits, &ready);
        m_nextTelecine24Frame = savedFrame;
        m_nextTelecine24Pts = savedPts;
        if (sts != RGY_ERR_NONE) return sts;
        if (ready() != nullptr) waits.push_back(ready);
        RGYFrameInfo *super = &m_nrSuperWork[0]->frame;
        RGYOpenCLEvent superEvent;
        sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, imageIndex, super, &super, drain, queue, waits, &superEvent);
        if (sts != RGY_ERR_NONE) return sts;
        if (superEvent() != nullptr) waits.push_back(superEvent);
        sts = removeCombe24(&candidate->frame, raw, super, imageIndex, queue, waits, &ready);
        if (sts != RGY_ERR_NONE) return sts;
        const auto& result = m_analyzerOutputResults[clamp(imageIndex / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
        film = m_analyzer->patterns().getFrame24(result.pattern, imageIndex);
    } else {
        const auto *source = findSourceByIndexExact(imageIndex);
        if (!source || !source->frame) return RGY_ERR_MORE_DATA;
        if (source->event() != nullptr) waits.push_back(source->event);
        sts = m_cl->copyFrame(&candidate->frame, &source->frame->frame, nullptr, queue, waits, &ready, RGYFrameCopyMode::FRAME, rffImage ? "kfm.nr.rff_source_to_base" : "kfm.nr.source30_to_base");
        if (sts != RGY_ERR_NONE) return sts;
        copyFramePropWithoutRes(&candidate->frame, &source->frame->frame);
    }
    if (prm->kfm.ucf && !rffImage) {
        const int noiseEnd = branch == 0 ? ((film.cycleIndex * 10 + film.fieldStartIndex + film.numFields - 2) >> 1) + 1 : index;
        sts = resolveUcfNoiseResults(noiseEnd, queue);
        if (sts != RGY_ERR_NONE) return sts;
        const auto selection = branch == 0 ? planUcfDecomb24Frame(film) : planUcfDecomb30Frame(index);
        if (selection.type == KFM_UCF24_SELECT_FRAME && selection.n60 >= 0) {
            sts = ensureUcfRtgmcRange(selection.lane, selection.n60, selection.n60 + 1, queue);
            if (sts != RGY_ERR_NONE) return sts;
        }
        waits.clear();
        if (ready() != nullptr) waits.push_back(ready);
        const RGYFrameInfo *selected = &candidate->frame;
        if (branch == 0) selected = selectUcfDecomb24Frame(film, &candidate->frame, &waits).frame;
        else selected = selectUcfDecomb30Frame(index, &candidate->frame, &waits);
        if (selection.type == KFM_UCF24_SELECT_FRAME && selected && selected != &candidate->frame) {
            sts = m_cl->copyFrame(&candidate->frame, selected, nullptr, queue, waits, &ready, RGYFrameCopyMode::FRAME, branch == 0 ? "kfm.nr.ucf24_to_base" : "kfm.nr.ucf30_to_base");
            if (sts != RGY_ERR_NONE) return sts;
        } else if (branch == 0 && selection.type == KFM_UCF24_SELECT_DWEAVE && selection.n60 >= 0) {
            // 元のrawはcandidateへ合成済み。同じscratchをDWEAVE用に再利用できる。
            auto weave = &m_nrBaseWork[0]->frame;
            sts = renderDoubleWeaveFrame(weave, selection.n60, 2, drain, queue, waits, &ready);
            if (sts != RGY_ERR_NONE) return sts;
            waits = { ready };
            auto super = &m_nrSuperWork[0]->frame;
            RGYOpenCLEvent superEvent;
            sts = renderCleanSuperFields(super, selection.n60, selection.n60, selection.n60 >> 1, selection.n60,
                drain, queue, waits, &superEvent);
            if (sts != RGY_ERR_NONE) return sts;
            waits.push_back(superEvent);
            sts = removeCombeFields(&candidate->frame, weave, super, selection.n60, 2, selection.n60,
                "nr-ucf24-dweave-remove-combe", queue, waits, &ready);
            if (sts != RGY_ERR_NONE) return sts;
        }
    }
    candidate->frame.picstruct = RGY_PICSTRUCT_FRAME;
    candidate->frame.flags = RGY_FRAME_FLAG_NONE;
    // 別の枝のMVや探索画像をNRへ持ち込まず、元映像の動的HDR情報だけを残す。
    auto& dataList = candidate->frame.dataList;
    dataList.erase(std::remove_if(dataList.begin(), dataList.end(), [](const auto& data) {
        return !data || (data->dataType() != RGY_FRAME_DATA_HDR10PLUS && data->dataType() != RGY_FRAME_DATA_DOVIRPU);
    }), dataList.end());
    candidate->frame.inputFrameId = index;
    if (branch == 0 && prm->kfm.rff) {
        candidate->frame.timestamp = rffFilmOffset(index);
        candidate->frame.duration = std::max<int64_t>(1, rffFilmOffset(index + 1) - rffFilmOffset(index));
    }
    if (rffImage) m_branchNrStats.rffBaseDraws++;
    m_nrBaseCache[branch].push_back({ index, candidate, ready });
    while (m_nrBaseCache[branch].size() > 3) m_nrBaseCache[branch].pop_front();
    frame = candidate;
    event = ready;
    m_branchNrStats.baseDraws++;
    return RGY_ERR_NONE;
}

void RGYFilterKfm::resetNrFilmPlan() {
    m_nrFilmImages.clear();
    m_nrFilmNormalKeys.clear();
    m_nrFilmRffKeys.clear();
    m_nrFilmOffset = 0;
    m_nrFilmRetiredNormal = m_nrFilmRetiredRff = m_nrFilmLastNormal = -1;
    m_nrFilmNormalCount = m_nrFilmRffCount = 0;
    m_nrFilmPeak = 0;
    m_nrFilmCursor = KfmNrFilmCursor();
}

int RGYFilterKfm::nrFilmImageKey(int baseType, int index) const {
    const auto& keys = baseType == KFM_FRAME_RFF_24 ? m_nrFilmRffKeys : m_nrFilmNormalKeys;
    const auto found = keys.find(index);
    return found != keys.end() ? found->second : -1;
}

void RGYFilterKfm::trimNrFilmPlan(int keepK) {
    // live n60から13 source前より古い画像だけを退役させる。現在窓の最大後退6 sourceを覆う。
    // floor直前の1画像は境界の前隣接として残し、resolve中は要求k-1も明示的に保護する。
    const int floor = branchNrSourceFloor();
    while (m_nrFilmImages.size() > 1
        && m_nrFilmImages[0].lastSource < floor && m_nrFilmImages[1].lastSource < floor
        && (keepK < 0 || m_nrFilmOffset < keepK)) {
        const auto old = m_nrFilmImages.front();
        const bool rff = old.baseType == KFM_FRAME_RFF_24;
        auto& keys = rff ? m_nrFilmRffKeys : m_nrFilmNormalKeys;
        auto& retired = rff ? m_nrFilmRetiredRff : m_nrFilmRetiredNormal;
        keys.erase(old.index);
        retired = std::max(retired, old.index);
        m_nrFilmImages.pop_front();
        m_nrFilmOffset++;
    }
}

RGY_ERR RGYFilterKfm::appendNrFilmImage(int baseType, int index, int keepK) {
    if (index < 0) return RGY_ERR_INVALID_PARAM;
    const bool rff = baseType == KFM_FRAME_RFF_24;
    auto& keys = rff ? m_nrFilmRffKeys : m_nrFilmNormalKeys;
    if (keys.find(index) != keys.end()) return RGY_ERR_NONE;
    // floorを越えて退役した物理画像への後退は、別kへの再登録で隠さず検出する。
    const int retired = rff ? m_nrFilmRetiredRff : m_nrFilmRetiredNormal;
    if (index <= retired) {
        AddMessage(RGY_LOG_ERROR, _T("NR filmの退役済み画像が再要求されました (type=%d, image=%d, retired=%d)。\n"), baseType, index, retired);
        return RGY_ERR_INVALID_CALL;
    }
    int lastSource = index;
    if (!rff) {
        if (!m_analyzer || m_analyzerOutputResults.empty()) return RGY_ERR_MORE_DATA;
        try {
            const auto& result = m_analyzerOutputResults[clamp(index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
            const auto info = m_analyzer->patterns().getFrame24(result.pattern, index);
            lastSource = std::max(0, (info.cycleIndex * 10 + info.fieldStartIndex + info.numFields - 1) >> 1);
        } catch (...) { return RGY_ERR_INVALID_CALL; }
        m_nrFilmLastNormal = std::max(m_nrFilmLastNormal, index);
        m_nrFilmNormalCount++;
    } else {
        m_nrFilmRffCount++;
    }
    keys[index] = m_nrFilmOffset + (int)m_nrFilmImages.size();
    m_nrFilmImages.push_back({ baseType, index, lastSource });
    trimNrFilmPlan(keepK);
    m_nrFilmPeak = std::max(m_nrFilmPeak, m_nrFilmImages.size());
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::appendNrFilmCoverage(const KfmSwitchTiming& timing, bool drain, int keepK) {
    if (!m_analyzer || m_analyzerOutputResults.empty()) return RGY_ERR_MORE_DATA;
    const int count = m_cachedSourceFrames / 5 * 4 + m_cachedSourceFrames % 5;
    const int begin = std::max(0, (timing.start60 / 10 - 1) * 4);
    const int end = std::min(count, ((timing.start60 + timing.duration60) / 10 + 2) * 4);
    std::vector<int> images;
    for (int j = begin; j < end; j++) {
        if (!drain && j / 4 >= (int)m_analyzerOutputResults.size()) continue;
        const auto& result = m_analyzerOutputResults[clamp(j / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
        try {
            const auto info = m_analyzer->patterns().getFrame24(result.pattern, j);
            const int first = info.cycleIndex * 10 + info.fieldStartIndex;
            const int total = m_cachedSourceFrames * 2;
            const int beginField = drain ? clamp(first, 0, std::max(0, total - 1)) : std::max(0, first);
            const int endField = drain ? clamp(first + info.numFields, beginField + 1, total) : std::max(beginField + 1, first + info.numFields);
            if (beginField < timing.start60 + timing.duration60 && endField > timing.start60) images.push_back(j);
        } catch (...) { return RGY_ERR_INVALID_CALL; }
    }
    // 選択n60がcanonical範囲を外れる位相でも、実画像のキーを近傍へ置き換えない。
    if (timing.baseType == KFM_FRAME_24) images.push_back(timing.frame24Index);
    std::sort(images.begin(), images.end());
    for (const int j : images) {
        const auto sts = appendNrFilmImage(KFM_FRAME_24, j, keepK);
        if (sts != RGY_ERR_NONE) return sts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::advanceNrFilmPlan(bool drain, RGYOpenCLQueue& queue, int keepK) {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || !m_analyzer) return RGY_ERR_INVALID_CALL;
    auto& cursor = m_nrFilmCursor;
    if (cursor.complete) return RGY_ERR_NONE;
    // timing導出は現在位置から最大3 fieldだけ過去を読む。再試行に必要な範囲だけ残す。
    cursor.singleFrames.erase(cursor.singleFrames.begin(), cursor.singleFrames.lower_bound(std::max(0, cursor.n60 - 3)));
    const int total = m_cachedSourceFrames * 2;
    const int available = drain ? total : std::min(total, (int)m_analyzerOutputResults.size() * 10);
    auto finish = [&]() -> RGY_ERR {
        // 未出力の通常末尾はfilmの隣接として残す。hold画像を足す処理ではない。
        if (m_cachedSourceFrames > 0 && (!isRffProgressiveSource(m_cachedSourceFrames - 1, true) || cursor.lastBaseType == KFM_FRAME_24)) {
            const int count = m_cachedSourceFrames / 5 * 4 + m_cachedSourceFrames % 5;
            // 最後のRFF原画より前へ未選択weaveを復活させない。末尾の通常領域だけを補完する。
            const int afterRffField = (cursor.lastRffSource + 1) * 2;
            const int begin = std::max(m_nrFilmLastNormal + 1, std::max(0, (afterRffField / 10 - 1) * 4));
            for (int j = begin; j < count; j++) {
                try {
                    const auto& result = m_analyzerOutputResults[clamp(j / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
                    const auto info = m_analyzer->patterns().getFrame24(result.pattern, j);
                    if (cursor.lastRffSource >= 0 && info.cycleIndex * 10 + info.fieldStartIndex < afterRffField) continue;
                } catch (...) { return RGY_ERR_INVALID_CALL; }
                const auto sts = appendNrFilmImage(KFM_FRAME_24, j, keepK);
                if (sts != RGY_ERR_NONE) return sts;
            }
        }
        cursor.n60 = total;
        cursor.complete = true;
        return RGY_ERR_NONE;
    };
    if (cursor.n60 >= available) {
        if (drain && cursor.n60 >= total) return finish();
        return RGY_ERR_MORE_DATA;
    }
    if (m_analyzerOutputResults.empty()) return RGY_ERR_MORE_DATA;
    if ((cursor.n60 & 1) == 0 && isRffProgressiveSource(cursor.n60 >> 1, drain)) {
        if (!drain && cursor.n60 + 2 >= available) return RGY_ERR_MORE_DATA;
        const auto sts = appendNrFilmImage(KFM_FRAME_RFF_24, cursor.n60 >> 1, keepK);
        if (sts != RGY_ERR_NONE) return sts;
        cursor.lastRffSource = cursor.n60 >> 1;
        cursor.lastBaseType = KFM_FRAME_RFF_24;
        cursor.n60 += 2;
        cursor.slot++;
        return RGY_ERR_NONE;
    }
    KfmSwitchTiming timing;
    if (prm->kfm.mode == VppKfmMode::VFR) {
        if (!deriveSwitchTimingAtWithSingleFrames(timing, cursor.n60, available, cursor.singleFrames)) return RGY_ERR_MORE_DATA;
        if (!drain && timing.start60 + timing.duration60 >= available) return RGY_ERR_MORE_DATA;
        if (timing.baseType == KFM_FRAME_24 || timing.baseType == KFM_FRAME_30) {
            cl_uint count = 0;
            const auto sts = prepareNrMask(timing.baseType == KFM_FRAME_24 ? 0 : 1,
                timing.baseType == KFM_FRAME_24 ? timing.frame24Index : timing.sourceIndex, drain, false, queue, count, nullptr, nullptr);
            if (sts != RGY_ERR_NONE) return sts;
            if (count > 0 && (switchSingleFrameDurationEnabled() || (kfmDeint60BranchEnabled() && m_deint60Rtgmc))) {
                for (int n = timing.start60; n < timing.start60 + timing.duration60; n++) {
                    cursor.singleFrames.insert(n);
                }
                m_branchNrStats.maxSinglePlan = std::max(m_branchNrStats.maxSinglePlan, cursor.singleFrames.size());
                timing.duration60 = 1;
                timing.duration120 = 2;
                timing.numSourceFrames = 1;
            }
        }
        const auto sts = appendNrFilmCoverage(timing, drain, keepK);
        if (sts != RGY_ERR_NONE) return sts;
        cursor.n60 += timing.duration60;
        cursor.lastBaseType = timing.baseType;
        return RGY_ERR_NONE;
    }
    const bool afterRff = cursor.lastRffSource >= 0 && cursor.n60 == (cursor.lastRffSource + 1) * 2;
    if (!deriveTelecine24TimingAt(timing, cursor.n60, available, afterRff)) {
        if (!drain) return RGY_ERR_MORE_DATA;
        try {
            const int j = (int)m_analyzerOutputResults.size() * 4;
            const auto info = m_analyzer->patterns().getFrame24(m_analyzerOutputResults.back().pattern, j);
            timing.start60 = cursor.n60;
            timing.frame24Index = j;
            timing.sourceIndex = (info.cycleIndex * 10 + info.fieldStartIndex) >> 1;
            timing.duration60 = available - cursor.n60;
            timing.baseType = KFM_FRAME_24;
        } catch (...) { return finish(); }
    }
    int nextRff = -1;
    for (int n = (cursor.n60 + 2) & ~1; n <= timing.start60 + timing.duration60; n += 2) {
        if (isRffProgressiveSource(n >> 1, drain)) { nextRff = n; break; }
    }
    if (nextRff >= 0) {
        const auto* source = findSourceByIndexExact(nextRff >> 1);
        const int64_t target = source && source->timestamp >= 0 ? p24SlotAtInputPts(source->timestamp) : cursor.slot + 1;
        if (cursor.slot >= target) { cursor.n60 = nextRff; return RGY_ERR_NONE; }
        if (nextRff < timing.start60 + timing.duration60 || target - cursor.slot > 1) {
            // 境界holdは画像列へ登録しない。私有slotだけ進め、同じ境界の補完をまとめる。
            cursor.slot = std::max<int64_t>(cursor.slot + 1, target);
            cursor.n60 = nextRff;
            return RGY_ERR_NONE;
        }
    }
    if (drain && nextRff < 0 && timing.start60 + timing.duration60 >= available
        && m_p24InputEndPts >= m_p24InputOriginPts && cursor.slot >= p24SlotAtInputPts(m_p24InputEndPts)) {
        return finish();
    }
    if (!drain && timing.start60 + timing.duration60 >= available) return RGY_ERR_MORE_DATA;
    // 通常領域の位相変更で出力されないcanonical jも、NRの隣接として残す。
    // RFF直後だけはafterRffでskipしたweaveを復活させず、最初の選択jから新しい通常領域を始める。
    const int begin = cursor.lastRffSource < 0 || cursor.lastBaseType == KFM_FRAME_24
        ? std::min(timing.frame24Index, m_nrFilmLastNormal + 1) : timing.frame24Index;
    for (int j = begin; j <= timing.frame24Index; j++) {
        const auto sts = appendNrFilmImage(KFM_FRAME_24, j, keepK);
        if (sts != RGY_ERR_NONE) return sts;
    }
    cursor.n60 += timing.duration60;
    cursor.lastBaseType = KFM_FRAME_24;
    cursor.slot++;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::ensureNrFilmPlanThrough(int n60, bool drain, RGYOpenCLQueue& queue) {
    trimNrFilmPlan();
    while (!m_nrFilmCursor.complete && m_nrFilmCursor.n60 <= n60) {
        const int beforeN60 = m_nrFilmCursor.n60;
        const int64_t beforeSlot = m_nrFilmCursor.slot;
        const auto sts = advanceNrFilmPlan(drain, queue);
        if (sts != RGY_ERR_NONE) return sts;
        // 成功はsource消費、境界slot補完、EOF確定のいずれか。入力長による固定回数制限は置かない。
        if (!m_nrFilmCursor.complete && m_nrFilmCursor.n60 <= beforeN60 && m_nrFilmCursor.slot <= beforeSlot) return RGY_ERR_INVALID_CALL;
        // 長い60p区間でもlive位置より古い潜在画像を溜め続けない。
        trimNrFilmPlan();
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::resolveNrFilmWindow(const KfmSwitchTiming& timing, bool drain, RGYOpenCLQueue& queue,
    int& index, int& length) {
    auto sts = ensureNrFilmPlanThrough(timing.start60, drain, queue);
    if (sts != RGY_ERR_NONE) return sts;
    const int image = timing.baseType == KFM_FRAME_RFF_24 ? timing.sourceIndex : timing.frame24Index;
    index = nrFilmImageKey(timing.baseType, image);
    if (index < 0) {
        AddMessage(RGY_LOG_ERROR, _T("NR film計画に画像キーがありません (type=%d, image=%d, n60=%d)。\n"), timing.baseType, image, timing.start60);
        return RGY_ERR_INVALID_CALL;
    }
    while (index + 1 >= m_nrFilmOffset + (int)m_nrFilmImages.size() && !m_nrFilmCursor.complete) {
        const int beforeN60 = m_nrFilmCursor.n60;
        const int64_t beforeSlot = m_nrFilmCursor.slot;
        sts = advanceNrFilmPlan(drain, queue, std::max(0, index - 1));
        if (sts != RGY_ERR_NONE) return sts;
        if (!m_nrFilmCursor.complete && m_nrFilmCursor.n60 <= beforeN60 && m_nrFilmCursor.slot <= beforeSlot) return RGY_ERR_INVALID_CALL;
    }
    length = m_nrFilmOffset + (int)m_nrFilmImages.size();
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::prepareNrMask(int branch, int index, bool drain, bool needMask, RGYOpenCLQueue& queue,
    cl_uint& count, RGYFrameInfo **mask, RGYOpenCLEvent *event) {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || branch < 0 || branch > 1 || index < 0) return RGY_ERR_INVALID_PARAM;
    count = 0;
    if (mask) *mask = nullptr;
    if (event) *event = RGYOpenCLEvent();
    const bool useCache = prm->kfm.rff;
    bool found = false;
    if (useCache) {
        for (const auto& entry : m_nrMaskCounts[branch]) {
            if (entry.index == index) { count = entry.count; found = true; break; }
        }
    }
    const bool forceFullMask = !kfmUseLazyCombeMask() || m_fpFrameInfo != nullptr || stageDumpRequested(index);
    const bool canPatch = kfmDeint60BranchEnabled() && m_deint60Rtgmc;
    if (found && (!needMask || (!forceFullMask && (!canPatch || count == 0)))) {
        if (needMask) m_kfmProfile.fullCombeMaskAvoided++;
        return RGY_ERR_NONE;
    }
    auto sts = RGY_ERR_NONE;
    const int length = branch == 0
        ? (prm->kfm.rff ? (int)m_analyzerOutputResults.size() * 4 : m_cachedSourceFrames / 5 * 4 + m_cachedSourceFrames % 5)
        : m_cachedSourceFrames;
    std::array<RGYFrameInfo *, 3> supers = {};
    std::vector<RGYOpenCLEvent> maskWaits;
    for (int i = 0; i < 3; i++) {
        const int neighbor = index + i - 1;
        if (neighbor < 0 || (drain && neighbor >= length && (i != 1 || !prm->kfm.rff))) continue;
        if (!m_nrSuperWork[i]) {
            auto info = prm->frameOut;
            info.width = std::max(1, info.width >> 1);
            info.height = std::max(1, info.height >> 2);
            m_nrSuperWork[i] = m_cl->createFrameBuffer(info);
            if (!m_nrSuperWork[i]) return RGY_ERR_MEMORY_ALLOC;
        }
        supers[i] = &m_nrSuperWork[i]->frame;
        RGYOpenCLEvent ready;
        sts = getCachedCleanSuper(branch == 0 ? KFM_CLEAN_SUPER_24 : KFM_CLEAN_SUPER_30,
            neighbor, supers[i], &supers[i], drain, queue, {}, &ready);
        if (sts != RGY_ERR_NONE) return sts;
        if (ready() != nullptr) maskWaits.push_back(ready);
    }
    if (!supers[1]) return RGY_ERR_INVALID_CALL;
    if (!supers[0]) supers[0] = supers[1];
    if (!supers[2]) supers[2] = supers[1];
    RGYFrameInfo *flag = nullptr, *contains = nullptr, *fullMask = nullptr;
    sts = ensureMaskBranchFrames(&flag, &contains, &fullMask, supers[1], branch == 0 ? _T("24p") : _T("30p"));
    if (sts != RGY_ERR_NONE) return sts;
    KfmContainsCombeReadback readback;
    RGYOpenCLEvent maskEvent;
    // 旧24/30p経路と同じく、patch不要ならfull maskを生成しない。診断出力時は従来どおり生成する。
    bool fullMaskGenerated = needMask && (forceFullMask || (found && count > 0 && canPatch));
    sts = renderMaskBranch(flag, contains, fullMask, supers[0], supers[1], supers[2],
        "nr-switch-flag", "nr-contains-combe", "nr-combe-mask", fullMaskGenerated, queue, maskWaits, &maskEvent, found ? nullptr : &readback);
    if (sts != RGY_ERR_NONE) return sts;
    if (!found) {
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.nrMaskWait);
        sts = queue.flush();
        if (sts != RGY_ERR_NONE) { resolveContainsCombeCount(readback, nullptr, queue); return sts; }
        sts = resolveContainsCombeCount(readback, &count, queue);
    }
    if (sts != RGY_ERR_NONE) return sts;
    if (useCache && !found) {
        m_nrMaskCounts[branch].push_back({ index, count });
        while (m_nrMaskCounts[branch].size() > 64) m_nrMaskCounts[branch].pop_front();
    }
    if (needMask && canPatch && count > 0 && !fullMaskGenerated) {
        RGYOpenCLEvent fullMaskEvent;
        sts = renderCombeMask(fullMask, flag, supers[1], "nr-combe-mask", queue, { maskEvent }, &fullMaskEvent);
        if (sts != RGY_ERR_NONE) return sts;
        maskEvent = fullMaskEvent;
        fullMaskGenerated = true;
    }
    if (needMask && !fullMaskGenerated) m_kfmProfile.fullCombeMaskAvoided++;
    if (mask && fullMaskGenerated) *mask = fullMask;
    if (event) *event = maskEvent;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderBranchNr(RGYFrameInfo **output, KfmSwitchTiming& timing, bool drain, bool fixed24,
    RGYOpenCLQueue& queue, RGYOpenCLEvent *event) {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || !output) return RGY_ERR_INVALID_PARAM;
    const int branch = timing.baseType == KFM_FRAME_24 || timing.baseType == KFM_FRAME_RFF_24 ? 0 : 1;
    const int imageIndex = timing.baseType == KFM_FRAME_24 ? timing.frame24Index : timing.sourceIndex;
    int index = imageIndex;
    int length = branch == 0 ? m_cachedSourceFrames / 5 * 4 + m_cachedSourceFrames % 5 : m_cachedSourceFrames;
    if (!m_nrBranches[branch]) return RGY_ERR_INVALID_CALL;
    if (branch == 0 && prm->kfm.rff) {
        const auto sts = resolveNrFilmWindow(timing, drain, queue, index, length);
        if (sts != RGY_ERR_NONE) return sts;
    } else if (index < 0 || index >= length || (!drain && index + 1 >= length)) {
        return RGY_ERR_MORE_DATA;
    }
    auto& result = m_nrResults[branch];
    if (!result.frame || result.index != index) {
        const bool continuous = m_nrRunLastIndex[branch] >= 0 && index == m_nrRunLastIndex[branch] + 1;
        // 借用したNR出力は次の同枝mutationで書き換わる。失敗時にも旧keyで返さない。
        result = {};
        m_nrRunLastIndex[branch] = -1;
        auto& nr = m_nrBranches[branch];
        if (!continuous) {
            // 旧zero-copy cacheがbaseをpinしたまま新しい3枚を確保しない。
            nr->resetTemporalState();
            m_branchNrStats.nrResets++;
        }
        std::array<std::shared_ptr<RGYCLFrame>, 3> bases;
        std::array<RGYOpenCLEvent, 3> ready;
        std::array<RGYFrameInfo, 3> inputViews;
        const int begin = continuous ? 2 : index > 0 ? 0 : 1;
        const int end = index + 1 < length ? 3 : 2;
        for (int i = begin; i < end; i++) {
            const auto beforeDraws = m_branchNrStats.baseDraws;
            const auto sts = getNrBase(branch, index + i - 1, drain, queue, bases[i], ready[i]);
            if (i != 1) m_branchNrStats.neighborDraws += m_branchNrStats.baseDraws - beforeDraws;
            if (sts != RGY_ERR_NONE) return sts;
            // base自身のdataListには付けず、cacheへの受渡しviewだけで所有者を渡す。
            inputViews[i] = bases[i]->frame;
            inputViews[i].dataList.push_back(std::make_shared<RGYFrameDataDegrainInputRef>(bases[i]));
        }
        if (continuous) {
            m_branchNrStats.continuousFeeds++;
        } else {
            for (int i = begin; i <= 1; i++) {
                const auto sts = nr->feedFrameOnly(&inputViews[i], queue, { ready[i] });
                if (sts != RGY_ERR_NONE) return sts;
            }
        }
        RGYFrameInfo *nrOutput[2] = {};
        int count = 0;
        RGYOpenCLEvent nrEvent;
        auto sts = nr->filter(end == 3 ? &inputViews[2] : nullptr, nrOutput, &count, queue,
            end == 3 ? std::vector<RGYOpenCLEvent>{ ready[2] } : std::vector<RGYOpenCLEvent>{}, &nrEvent);
        if (sts != RGY_ERR_NONE) return sts;
        if (count != 1 || !nrOutput[0] || nrOutput[0]->inputFrameId != index) return RGY_ERR_INVALID_CALL;
        // 同kはfilterを呼ばず保持される。workへの読取りは次filterの書込みより先に
        // 同じin-order queueへ投入するため、中間の所有画像へのコピーは不要。
        result.frame = nrOutput[0];
        result.event = nrEvent;
        result.index = index;
        m_nrRunLastIndex[branch] = index;
        m_branchNrStats.nrFrames++;
    } else {
        m_branchNrStats.resultHits++;
    }
    auto out = nextWorkFrame();
    if (!out) return RGY_ERR_INVALID_CALL;
    RGYOpenCLEvent outEvent;
    auto sts = m_cl->copyFrame(out, result.frame, nullptr, queue, { result.event }, &outEvent, RGYFrameCopyMode::FRAME, "kfm.nr.result_to_work");
    if (sts != RGY_ERR_NONE) return sts;
    copyFramePropWithoutRes(out, result.frame);
    // NR内部の連続kを外へ漏らさず、通常画像の識別番号を維持する。
    if (branch == 0) out->inputFrameId = imageIndex;
    if (timing.baseType == KFM_FRAME_RFF_24) {
        *output = out;
        if (event) *event = outEvent;
        return RGY_ERR_NONE;
    }
    RGYFrameInfo *mask = nullptr;
    RGYOpenCLEvent maskEvent;
    cl_uint count = 0;
    sts = prepareNrMask(branch, imageIndex, drain, true, queue, count, &mask, &maskEvent);
    if (sts != RGY_ERR_NONE) return sts;
    const bool patch = kfmDeint60BranchEnabled() && m_deint60Rtgmc && count > 0;
    int patchN60 = timing.start60;
    if (count > 0 && !fixed24 && (switchSingleFrameDurationEnabled() || (kfmDeint60BranchEnabled() && m_deint60Rtgmc))) {
        applyCombedSingleFrameDuration(timing);
    }
    if (patch && fixed24) {
        patchN60 = telecine24PatchN60(imageIndex);
    }
    if (patch && patchN60 >= 0) {
        sts = lazyDeint60Enabled(*prm) ? m_deint60Lane.ensureRange(patchN60, patchN60 + 1, queue) : RGY_ERR_NONE;
        if (sts != RGY_ERR_NONE) return sts;
        std::vector<RGYOpenCLEvent> waits{ outEvent, maskEvent };
        const auto *deint60 = findDeint60Frame(patchN60, &waits);
        if (!deint60) return RGY_ERR_MORE_DATA;
        auto patched = nextWorkFrame();
        if (!patched) return RGY_ERR_INVALID_CALL;
        sts = patchCombe(patched, out, deint60, mask, imageIndex, "nr-patch-combe", queue, waits, &outEvent);
        if (sts != RGY_ERR_NONE) return sts;
        out = patched;
    }
    *output = out;
    if (event) *event = outEvent;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::runNrFilter(RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!ppOutputFrame) {
        return RGY_ERR_INVALID_PARAM;
    }
    *ppOutputFrame = nullptr;
    if (!m_nrFilter) {
        *ppOutputFrame = pInputFrame;
        return RGY_ERR_NONE;
    }

    RGYFrameInfo *nrOutFrames[2] = {};
    int nrOutNum = 0;
    auto sts = m_nrFilter->filter(pInputFrame, nrOutFrames, &nrOutNum, queue, wait_events, event);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to run KFM NR Auto degrain filter: %s.\n"), get_err_mes(sts));
        return sts;
    }
    if (nrOutNum > 1) {
        AddMessage(RGY_LOG_ERROR, _T("KFM NR Auto degrain returned unexpected output count %d.\n"), nrOutNum);
        return RGY_ERR_INVALID_CALL;
    }
    *ppOutputFrame = (nrOutNum > 0) ? nrOutFrames[0] : nullptr;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::emitOutputFrame(RGYFrameInfo *pFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const RGYOpenCLEvent &frameEvent, RGYOpenCLEvent *event, RGYFrameInfo *reservedOutputFrame) {
    if (!pFrame || !ppOutputFrames || !pOutputFrameNum) {
        return RGY_ERR_INVALID_PARAM;
    }
    if (reservedOutputFrame && (m_nrFilter || reservedOutputFrame != pFrame)) {
        return RGY_ERR_INVALID_CALL;
    }
    RGYFrameInfo *emitFrame = pFrame;
    RGYOpenCLEvent nrEvent;
    if (m_nrFilter) {
        std::vector<RGYOpenCLEvent> nrWaitEvents;
        if (frameEvent() != nullptr) {
            nrWaitEvents.push_back(frameEvent);
        }
        auto sts = runNrFilter(pFrame, &emitFrame, queue, nrWaitEvents, &nrEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (!emitFrame) {
            if (event && nrEvent() != nullptr) {
                *event = nrEvent;
            }
            return RGY_ERR_NONE;
        }
    }
    auto outputFrame = reservedOutputFrame ? reservedOutputFrame : nextOutputFrame();
    if (!outputFrame || !outputFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    std::vector<RGYOpenCLEvent> copyWaitEvents;
    if (nrEvent() != nullptr) {
        copyWaitEvents.push_back(nrEvent);
    } else if (frameEvent() != nullptr) {
        copyWaitEvents.push_back(frameEvent);
    }
    RGYOpenCLEvent outputEvent;
    if (outputFrame != emitFrame) {
        auto sts = m_cl->copyFrame(outputFrame, emitFrame, nullptr, queue, copyWaitEvents, &outputEvent, RGYFrameCopyMode::FRAME, "kfm.output");
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM output frame: %s.\n"), get_err_mes(sts));
            return sts;
        }
        copyFramePropWithoutRes(outputFrame, emitFrame);
    } else if (!copyWaitEvents.empty()) {
        outputEvent = copyWaitEvents.back();
    }
    if (event) {
        if (outputEvent() != nullptr) {
            *event = outputEvent;
        }
    }
    ppOutputFrames[(*pOutputFrameNum)++] = outputFrame;
    writeFrameInfoDump("output", outputFrame);
    writeFrameTimecode(outputFrame);
    m_timecodeFrameIndex++;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::queueVfrOutputFrame(const RGYFrameInfo *pFrame, RGYOpenCLQueue &queue, const RGYOpenCLEvent &frameEvent) {
    if (!pFrame || !pFrame->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    KfmPendingVfrOutput pending;
    RGYFrameInfo *pendingFrame = nullptr;
    if (m_nrFilter) {
        pending.frame = acquireKfmFrame(*pFrame, _T("VFR delayed output"));
        if (!pending.frame) {
            return RGY_ERR_MEMORY_ALLOC;
        }
        pendingFrame = &pending.frame->frame;
    } else {
        pending.outputFrameIndex = m_outputBufferIndex;
        const auto duplicate = std::find_if(m_pendingVfrOutputs.begin(), m_pendingVfrOutputs.end(), [&pending](const KfmPendingVfrOutput& queued) {
            return queued.outputFrameIndex == pending.outputFrameIndex;
        });
        if (duplicate != m_pendingVfrOutputs.end()) {
            AddMessage(RGY_LOG_ERROR, _T("KFM VFR output buffer slot %d is already reserved.\n"), pending.outputFrameIndex);
            return RGY_ERR_INVALID_CALL;
        }
        if (pending.outputFrameIndex < (int)m_outputSharedSlots.size()
            && &m_outputSharedSlots[pending.outputFrameIndex].info == pFrame) {
            nextOutputFrame();
            pending.useSharedSlot = true;
            pending.event = frameEvent;
            m_pendingVfrOutputs.push_back(std::move(pending));
            return RGY_ERR_NONE;
        }
        if (pending.outputFrameIndex < (int)m_outputSharedSlots.size()) {
            m_outputSharedSlots[pending.outputFrameIndex].owner.reset();
        }
        // 完成画像を持つwork枠と予約済みoutput枠の所有権を交換する。
        // 画像と完了イベントをそのまま渡し、pending中の枠は既存の予約判定で保護する。
        const auto work = std::find_if(m_workFrameBuf.begin(), m_workFrameBuf.end(), [pFrame](const auto& frame) {
            return frame && &frame->frame == pFrame;
        });
        if (work != m_workFrameBuf.end()) {
            std::swap(*work, m_frameBuf[pending.outputFrameIndex]);
            pendingFrame = nextOutputFrame();
            pending.event = frameEvent;
            m_pendingVfrOutputs.push_back(std::move(pending));
            return RGY_ERR_NONE;
        }
        pendingFrame = nextOutputFrame();
        if (!pendingFrame || !pendingFrame->ptr[0]) {
            return RGY_ERR_INVALID_CALL;
        }
    }
    std::vector<RGYOpenCLEvent> copyWaitEvents;
    if (frameEvent() != nullptr) {
        copyWaitEvents.push_back(frameEvent);
    }
    auto sts = m_cl->copyFrame(pendingFrame, pFrame, nullptr, queue, copyWaitEvents, &pending.event, RGYFrameCopyMode::FRAME, "kfm.vfr.delay_output");
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR delayed output frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    copyFramePropWithoutRes(pendingFrame, pFrame);
    m_pendingVfrOutputs.push_back(std::move(pending));
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::emitPendingVfrOutput(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, RGYOpenCLEvent *event) {
    if (m_pendingVfrOutputs.empty()) {
        return RGY_ERR_NONE;
    }
    auto pending = std::move(m_pendingVfrOutputs.front());
    m_pendingVfrOutputs.pop_front();
    if (pending.outputFrameIndex >= 0) {
        if (pending.useSharedSlot) {
            if (pending.outputFrameIndex >= (int)m_outputSharedSlots.size()
                || !m_outputSharedSlots[pending.outputFrameIndex].owner
                || !m_outputSharedSlots[pending.outputFrameIndex].info.ptr[0]) {
                return RGY_ERR_INVALID_CALL;
            }
            auto outputFrame = &m_outputSharedSlots[pending.outputFrameIndex].info;
            return emitOutputFrame(outputFrame, ppOutputFrames, pOutputFrameNum, queue, pending.event, event, outputFrame);
        }
        if (pending.outputFrameIndex >= (int)m_frameBuf.size() || !m_frameBuf[pending.outputFrameIndex]) {
            return RGY_ERR_INVALID_CALL;
        }
        auto outputFrame = &m_frameBuf[pending.outputFrameIndex]->frame;
        return emitOutputFrame(outputFrame, ppOutputFrames, pOutputFrameNum, queue, pending.event, event, outputFrame);
    }
    if (!pending.frame || !pending.frame->frame.ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    return emitOutputFrame(&pending.frame->frame, ppOutputFrames, pOutputFrameNum, queue, pending.event, event);
}

RGY_ERR RGYFilterKfm::emitPendingVfrOutputs(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, RGYOpenCLEvent *event, int keepFrames) {
    keepFrames = std::max(0, keepFrames);
    const int maxOutputFrames = std::min<int>((int)m_frameBuf.size(), KFM_MAX_OUTPUT_FRAMES);
    while ((int)m_pendingVfrOutputs.size() > keepFrames && *pOutputFrameNum < maxOutputFrames) {
        const int outputFrameNumBefore = *pOutputFrameNum;
        auto sts = emitPendingVfrOutput(ppOutputFrames, pOutputFrameNum, queue, event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (*pOutputFrameNum == outputFrameNumBefore) {
            break;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::drainNrFilter(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, RGYOpenCLEvent *event) {
    if (!m_nrFilter || !ppOutputFrames || !pOutputFrameNum) {
        return RGY_ERR_NONE;
    }
    RGYFrameInfo *emitFrame = nullptr;
    RGYOpenCLEvent nrEvent;
    auto sts = runNrFilter(nullptr, &emitFrame, queue, {}, &nrEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (!emitFrame) {
        return RGY_ERR_NONE;
    }
    if (event && nrEvent() != nullptr) {
        *event = nrEvent;
    }
    ppOutputFrames[(*pOutputFrameNum)++] = emitFrame;
    writeFrameInfoDump("output", emitFrame);
    writeFrameTimecode(emitFrame);
    m_timecodeFrameIndex++;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::submitFMCounts(int cycle, bool drain, RGYOpenCLQueue &queue) {
    if (!m_programs[KFM_PROG_ANALYZE].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    // 上のget()で非同期ビルドの完了を待った後に、そのビルドの検証結果を参照する。
    const int amdSg = m_analyzeAmdSg ? *m_analyzeAmdSg : 0;
    if (std::find_if(m_pendingFMCounts.begin(), m_pendingFMCounts.end(), [cycle](const KfmPendingFMCount& pending) {
        return pending.cycle == cycle;
    }) != m_pendingFMCounts.end()) {
        return RGY_ERR_NONE;
    }
    const int firstSourceIndex = cycle * 5 - 3;
    const int lastSourceIndex = firstSourceIndex + KFM_FMCOUNT_SOURCE_FRAMES - 1;
    if (!drain && m_cachedSourceFrames <= lastSourceIndex) {
        return RGY_ERR_MORE_DATA;
    }
    if (m_cachedSourceFrames <= 0 || m_sourceCache.empty()) {
        return RGY_ERR_MORE_DATA;
    }

    std::array<const KfmCachedSource *, KFM_FMCOUNT_SOURCE_FRAMES> src = {};
    for (int i = 0; i < KFM_FMCOUNT_SOURCE_FRAMES; i++) {
        src[i] = findSourceByIndex(firstSourceIndex + i);
        if (!src[i] || !src[i]->frame || !src[i]->frame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }

    auto sts = RGY_ERR_NONE;

    KfmPendingFMCount pending;
    const size_t countBytes = sizeof(RGYKFM::FMCount) * KFM_FMCOUNT_COUNT;
    pending.cycle = cycle;
    pending.countParity = kfmFrameParity(&src[3]->frame->frame);
    pending.completeWindow = !drain;
    for (int i = 0; i < 6; i++) {
        pending.tailSourceIndices[i] = src[i + 5]->sourceIndex;
    }
    // 周期は5フレームずつ進むため、先頭4組は直前周期の末尾4組と同じ画像を読む。
    // 全入力が揃う通常経路でparityも同じ場合だけ再利用し、drainでは全組を計算する。
    if (!drain && !m_pendingFMCounts.empty()) {
        const auto& previous = m_pendingFMCounts.back();
        pending.reusePrevious = previous.cycle + 1 == cycle
            && previous.completeWindow && previous.countParity == pending.countParity;
        // cache端へのクランプで別画像になる場合は、要求番号が重なっても再計算する。
        for (int i = 0; pending.reusePrevious && i < 6; i++) {
            pending.reusePrevious = src[i]->sourceIndex == previous.tailSourceIndices[i];
        }
    }
    pending.countBuf = acquireFMCountBuf(countBytes);
    if (!pending.countBuf) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM FMCount buffer.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }

    const bool useFusedFMCount = kfmUseFusedFMCount();
    const int firstPair = pending.reusePrevious ? 4 : 0;
    // 入力の待機を初期化にまとめる。順不同キューでも各組の先頭が初期化を待つので全プレーンに伝播する。
    std::vector<RGYOpenCLEvent> sourceEvents;
    if (useFusedFMCount) {
        sourceEvents.reserve(KFM_FMCOUNT_SOURCE_FRAMES - firstPair);
        for (int i = firstPair; i < KFM_FMCOUNT_SOURCE_FRAMES; i++) {
            if (src[i]->event()) sourceEvents.push_back(src[i]->event);
        }
    }
    const cl_int zero = 0;
    RGYOpenCLEvent initEvent;
    sts = m_cl->setBuf(&zero, sizeof(zero), countBytes, pending.countBuf.get(), queue, sourceEvents, &initEvent);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to clear KFM FMCount buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }

    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    // 入力保持数が無制限のモードでは追加の記憶領域を確保しない。
    const bool cacheClean = useFusedFMCount && kfmUseFusedCleanSuper() && prm
        && (prm->kfm.mode == VppKfmMode::VFR || prm->kfm.mode == VppKfmMode::P24)
        && prm->kfm.timing != VppKfmTiming::Strict;
    std::vector<RGYOpenCLEvent> pairCountEvents;
    pairCountEvents.reserve(KFM_FMCOUNT_PAIRS);
    for (int pair = firstPair; pair < KFM_FMCOUNT_PAIRS; pair++) {
        RGYOpenCLEvent prevCountEvent = initEvent;
        const int dstOffset = pair * 2;
        const auto csp = src[pair + 1]->frame->frame.csp;
        const bool interleavedUV = kfmCspHasInterleavedUV(csp);
        const int targetPlanes = (RGY_CSP_PLANES[csp] >= 3) ? 3 : (interleavedUV ? 3 : 1);
        const int countParity = kfmFrameParity(&src[3]->frame->frame);
        const auto& center = *src[pair + 1];
        const auto& frame = center.frame->frame;
        const int sizeY = (frame.width >> 2) * (frame.height >> 2);
        auto *slot = center.slot.get();
        cl_mem clean = nullptr;
        // 前後がクランプされず、色差も4画素単位で処理できる場合に限り保存する。
        if (cacheClean && slot && !slot->cleanReady() && csp == RGY_CSP_YV12
            && frame.width >= 16 && frame.height >= 16 && !(frame.width & 7) && !(frame.height & 7)
            && src[pair]->sourceIndex == center.sourceIndex - 1 && src[pair + 2]->sourceIndex == center.sourceIndex + 1) {
            // 入力スロットごとに範囲を固定し、サブバッファを作らず8枚分を一括確保する。
            if (!slot->clean) {
                const int elements = sizeY * 3 / 2;
                if (!m_cleanSlab || (size_t)(m_cleanSlabUsed + elements) * sizeof(cl_uchar4) > m_cleanSlab->size()) {
                    m_cleanSlab = m_cl->createBuffer((size_t)elements * sizeof(cl_uchar4) * 8, CL_MEM_READ_WRITE);
                    m_cleanSlabUsed = 0;
                }
                if (m_cleanSlab) {
                    slot->clean = m_cleanSlab;
                    slot->cleanOffset = m_cleanSlabUsed;
                    m_cleanSlabUsed += elements;
                }
            }
            if (slot->clean) clean = slot->clean->mem();
        }
        bool fusedAnalyzeLaunched = false;
        if (useFusedFMCount && m_analyzeIntelSg16Fused420 && !interleavedUV && targetPlanes == 3
            && RGY_CSP_BIT_DEPTH[csp] == 8) {
            const auto prevY = getPlane(&src[pair + 0]->frame->frame, RGY_PLANE_Y);
            const auto cur0Y = getPlane(&src[pair + 1]->frame->frame, RGY_PLANE_Y);
            const auto cur1Y = getPlane(&src[pair + 2]->frame->frame, RGY_PLANE_Y);
            const auto prevU = getPlane(&src[pair + 0]->frame->frame, RGY_PLANE_U);
            const auto cur0U = getPlane(&src[pair + 1]->frame->frame, RGY_PLANE_U);
            const auto cur1U = getPlane(&src[pair + 2]->frame->frame, RGY_PLANE_U);
            const auto prevV = getPlane(&src[pair + 0]->frame->frame, RGY_PLANE_V);
            const auto cur0V = getPlane(&src[pair + 1]->frame->frame, RGY_PLANE_V);
            const auto cur1V = getPlane(&src[pair + 2]->frame->frame, RGY_PLANE_V);
            const int gWY = prevY.width >> 2, gHY = prevY.height >> 2;
            const int gWUV = prevU.width >> 2, gHUV = prevU.height >> 2;
            if (prevY.ptr[0] && cur0Y.ptr[0] && cur1Y.ptr[0]
                && prevU.ptr[0] && cur0U.ptr[0] && cur1U.ptr[0]
                && prevV.ptr[0] && cur0V.ptr[0] && cur1V.ptr[0]
                && prevY.width == cur0Y.width && prevY.height == cur0Y.height
                && prevY.width == cur1Y.width && prevY.height == cur1Y.height
                && prevU.width == cur0U.width && prevU.height == cur0U.height
                && prevU.width == cur1U.width && prevU.height == cur1U.height
                && prevU.width == prevV.width && prevU.height == prevV.height
                && prevV.width == cur0V.width && prevV.height == cur0V.height
                && prevV.width == cur1V.width && prevV.height == cur1V.height
                && prevY.pitch[0] == cur0Y.pitch[0] && prevY.pitch[0] == cur1Y.pitch[0]
                && prevU.pitch[0] == cur0U.pitch[0] && prevU.pitch[0] == cur1U.pitch[0]
                && prevU.pitch[0] == prevV.pitch[0] && prevV.pitch[0] == cur0V.pitch[0] && prevV.pitch[0] == cur1V.pitch[0]
                && ((prevY.pitch[0] | prevU.pitch[0]) & 3) == 0
                && gWY >= 2 && gHY >= 2 && gWUV >= 2 && gHUV >= 2) {
                const int wY = gWY - 1, hY = gHY - 1;
                const int wUV = gWUV - 1, hUV = gHUV - 1;
                const int groupsXY = divCeil(wY, 15);
                const int groupsYY = divCeil(hY, 16);
                const int cntY = groupsXY * groupsYY;
                const int groupsXUV = divCeil(wUV, 15);
                const int groupsYUV = divCeil(hUV, 16);
                const int cntUV = groupsXUV * groupsYUV;
                const int totalGroups = cntY + cntUV * 2;
                const int baseClean = clean ? slot->cleanOffset : 0;
                RGYOpenCLEvent countEvent;
                sts = m_programs[KFM_PROG_ANALYZE].get()->kernel("kernel_kfm_analyze_count_cmflags_clean_sg16_420").config(
                    queue, RGYWorkSize(16, 8), RGYWorkSize((size_t)totalGroups * 16, 8), { prevCountEvent }, &countEvent).launch(
                        (cl_mem)pending.countBuf->mem(),
                        dstOffset,
                        (cl_mem)prevY.ptr[0], (cl_mem)cur0Y.ptr[0], (cl_mem)cur1Y.ptr[0], prevY.pitch[0],
                        (cl_mem)prevU.ptr[0], (cl_mem)cur0U.ptr[0], (cl_mem)cur1U.ptr[0],
                        (cl_mem)prevV.ptr[0], (cl_mem)cur0V.ptr[0], (cl_mem)cur1V.ptr[0], prevU.pitch[0],
                        wY, hY, wUV, hUV,
                        groupsXY, cntY, groupsXUV, cntUV,
                        kfmFrameParity(&src[pair + 1]->frame->frame),
                        countParity,
                        KFM_THRESH_MOVE_Y, KFM_THRESH_SHIMA_Y, KFM_THRESH_SHIMA_Y * 3, KFM_CLEAN_THRESH_Y,
                        KFM_THRESH_MOVE_C, KFM_THRESH_SHIMA_C, KFM_THRESH_SHIMA_C * 3, KFM_CLEAN_THRESH_C,
                        clean, baseClean, baseClean + sizeY, baseClean + sizeY + (sizeY / 4));
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_analyze_count_cmflags_clean_sg16_420 (pair %d): %s.\n"), pair, get_err_mes(sts));
                    return sts;
                }
                prevCountEvent = countEvent;
                fusedAnalyzeLaunched = true;
            }
        }
        for (int iplane = 0; !fusedAnalyzeLaunched && iplane < targetPlanes; iplane++) {
            const bool interleavedChroma = interleavedUV && iplane > 0;
            const auto plane = interleavedChroma ? RGY_PLANE_U : (RGY_PLANE)iplane;
            const int pixelStep = interleavedChroma ? 2 : 1;
            const int pixelOffset = interleavedChroma ? iplane - 1 : 0;
            const auto prevSrc0 = getPlane(&src[pair + 0]->frame->frame, plane);
            const auto prevSrc1 = getPlane(&src[pair + 1]->frame->frame, plane);
            const auto curSrc0 = prevSrc1;
            const auto curSrc1 = getPlane(&src[pair + 2]->frame->frame, plane);
            if (!prevSrc0.ptr[0] || !prevSrc1.ptr[0] || !curSrc1.ptr[0]) {
                clean = nullptr;
                continue;
            }
            if (prevSrc0.width != prevSrc1.width || prevSrc0.height != prevSrc1.height
                || prevSrc0.width != curSrc1.width || prevSrc0.height != curSrc1.height) {
                return RGY_ERR_INVALID_CALL;
            }

            const int gridWidth = (prevSrc0.width / pixelStep) >> 2;
            const int gridHeight = prevSrc0.height >> 2;
            if (gridWidth < 2 || gridHeight < 2) {
                clean = nullptr;
                continue;
            }

            const bool chroma = iplane > 0;
            const int threshMove = chroma ? KFM_THRESH_MOVE_C : KFM_THRESH_MOVE_Y;
            const int threshShima = chroma ? KFM_THRESH_SHIMA_C : KFM_THRESH_SHIMA_Y;
            const int cleanThresh = chroma ? KFM_CLEAN_THRESH_C : KFM_CLEAN_THRESH_Y;
            RGYOpenCLEvent countEvent;
            const bool useAnalyzeSg16 = useFusedFMCount && m_analyzeIntelSg16
                && RGY_CSP_BIT_DEPTH[prevSrc0.csp] == 8
                && pixelStep == 1 && pixelOffset == 0
                && (curSrc0.pitch[0] & 3) == 0;
            const bool useAnalyzeAmdSg = useFusedFMCount && !useAnalyzeSg16 && amdSg > 0
                && RGY_CSP_BIT_DEPTH[prevSrc0.csp] == 8
                && pixelStep == 1 && pixelOffset == 0
                && (curSrc0.pitch[0] & 3) == 0;
            const int amdLocalX = amdSg;
            const int amdLocalY = (amdSg > 0) ? (128 / amdSg) : 4;
            RGYWorkSize countLocal = useAnalyzeSg16
                ? RGYWorkSize(16, 8)
                : (useAnalyzeAmdSg ? RGYWorkSize(amdLocalX, amdLocalY) : RGYWorkSize(32, 8));
            RGYWorkSize countGlobal = useAnalyzeSg16
                ? RGYWorkSize(divCeil(gridWidth - 1, 15) * 16, divCeil(gridHeight - 1, 2))
                : (useAnalyzeAmdSg
                    ? RGYWorkSize(divCeil(gridWidth - 1, amdLocalX - 1) * amdLocalX, divCeil(gridHeight - 1, 2))
                    : RGYWorkSize(useFusedFMCount ? (divCeil(gridWidth - 1, 31) * 32) : (gridWidth - 1), gridHeight - 1));
            if (useFusedFMCount) {
                const char *countKernel = useAnalyzeSg16
                    ? "kernel_kfm_analyze_count_cmflags_clean_sg16"
                    : (useAnalyzeAmdSg ? "kernel_kfm_analyze_count_cmflags_clean_amd" : "kernel_kfm_analyze_count_cmflags_clean");
                sts = m_programs[KFM_PROG_ANALYZE].get()->kernel(countKernel).config(queue, countLocal, countGlobal, { prevCountEvent }, &countEvent).launch(
                    (cl_mem)pending.countBuf->mem(),
                    dstOffset,
                    (cl_mem)prevSrc0.ptr[0],
                    (cl_mem)prevSrc1.ptr[0],
                    (cl_mem)curSrc0.ptr[0],
                    (cl_mem)curSrc1.ptr[0],
                    prevSrc0.pitch[0],
                    curSrc0.pitch[0],
                    gridWidth - 1, gridHeight - 1,
                    kfmFrameParity(&src[pair + 0]->frame->frame),
                    kfmFrameParity(&src[pair + 1]->frame->frame),
                    countParity,
                    pixelStep, pixelOffset,
                    threshMove, threshShima, threshShima * 3, cleanThresh,
                    clean, (clean ? slot->cleanOffset : 0) + (iplane ? sizeY + (iplane - 1) * (sizeY / 4) : 0));
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_analyze_count_cmflags_clean (pair %d, plane %d): %s.\n"), pair, iplane, get_err_mes(sts));
                    return sts;
                }
            } else {
                const int flagHeight = gridHeight * 2;
                const int flagPitch = gridWidth * (int)sizeof(cl_uchar2);
                const size_t flagBytes = (size_t)flagPitch * flagHeight;
                for (auto& flag : m_analyzeFlags) {
                    if (!flag || flag->size() < flagBytes) {
                        flag = m_cl->createBuffer(flagBytes, CL_MEM_READ_WRITE);
                        if (!flag) {
                            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM analyze flag buffer.\n"));
                            return RGY_ERR_MEMORY_ALLOC;
                        }
                    }
                }

                std::vector<RGYOpenCLEvent> prevWaitEvents;
                if (src[pair + 0]->event() != nullptr) {
                    prevWaitEvents.push_back(src[pair + 0]->event);
                }
                if (src[pair + 1]->event() != nullptr) {
                    prevWaitEvents.push_back(src[pair + 1]->event);
                }
                std::vector<RGYOpenCLEvent> curWaitEvents;
                if (src[pair + 1]->event() != nullptr) {
                    curWaitEvents.push_back(src[pair + 1]->event);
                }
                if (src[pair + 2]->event() != nullptr) {
                    curWaitEvents.push_back(src[pair + 2]->event);
                }

                std::array<RGYOpenCLEvent, 2> analyzeEvents;
                RGYWorkSize local(32, 8);
                RGYWorkSize global(gridWidth, gridHeight);
                sts = m_programs[KFM_PROG_ANALYZE].get()->kernel("kernel_kfm_analyze").config(queue, local, global, prevWaitEvents, &analyzeEvents[0]).launch(
                    (cl_mem)m_analyzeFlags[0]->mem(), flagPitch,
                    (cl_mem)prevSrc0.ptr[0],
                    (cl_mem)prevSrc1.ptr[0], prevSrc0.pitch[0],
                    gridWidth, gridHeight, kfmFrameParity(&src[pair + 0]->frame->frame),
                    pixelStep, pixelOffset);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_analyze (pair %d, plane %d, prev): %s.\n"), pair, iplane, get_err_mes(sts));
                    return sts;
                }
                sts = m_programs[KFM_PROG_ANALYZE].get()->kernel("kernel_kfm_analyze").config(queue, local, global, curWaitEvents, &analyzeEvents[1]).launch(
                    (cl_mem)m_analyzeFlags[1]->mem(), flagPitch,
                    (cl_mem)curSrc0.ptr[0],
                    (cl_mem)curSrc1.ptr[0], curSrc0.pitch[0],
                    gridWidth, gridHeight, kfmFrameParity(&src[pair + 1]->frame->frame),
                    pixelStep, pixelOffset);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_analyze (pair %d, plane %d, cur): %s.\n"), pair, iplane, get_err_mes(sts));
                    return sts;
                }

                std::vector<RGYOpenCLEvent> countWaitEvents = { prevCountEvent, analyzeEvents[0], analyzeEvents[1] };
                sts = m_programs[KFM_PROG_ANALYZE].get()->kernel("kernel_kfm_count_cmflags_clean").config(queue, countLocal, countGlobal, countWaitEvents, &countEvent).launch(
                    (cl_mem)pending.countBuf->mem(),
                    dstOffset,
                    (cl_mem)m_analyzeFlags[0]->mem(),
                    (cl_mem)m_analyzeFlags[1]->mem(),
                    flagPitch, gridWidth - 1, gridHeight - 1, countParity,
                    threshMove, threshShima, threshShima * 3, cleanThresh);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_count_cmflags_clean (pair %d, plane %d): %s.\n"), pair, iplane, get_err_mes(sts));
                    return sts;
                }
            }
            prevCountEvent = countEvent;
        }

        if (prevCountEvent() != nullptr) {
            pairCountEvents.push_back(prevCountEvent);
            if (clean) slot->cleanReady = prevCountEvent;
        }
    }
    // CL_MEM_ALLOC_HOST_PTRで確保済みのcountBufをsubmit直後に非同期マップする。
    // readbackFMCounts時にブロッキングマップすると、同一インオーダーキュー上に
    // 後から積まれたRTGMCカーネル群の完了までホストが停止してしまうため、
    // count_cmflags_clean直後の位置で非同期マップし、readback時はそのマップイベントのみ待つ。
    auto mapSts = pending.countBuf->queueMapBuffer(queue, CL_MAP_READ, pairCountEvents, RGY_CL_MAP_BLOCK_NONE, "kfm.fmcount.cycle");
    if (mapSts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to queue async map for KFM FMCount buffer: %s.\n"), get_err_mes(mapSts));
        return mapSts;
    }
    pending.waitEvents = std::move(pairCountEvents);
    m_pendingFMCounts.push_back(std::move(pending));
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::readbackFMCounts(std::array<RGYKFM::FMCount, 18>& counts, int cycle, bool drain, RGYOpenCLQueue &queue) {
    if (m_pendingFMCounts.empty() || m_pendingFMCounts.front().cycle != cycle) {
        return RGY_ERR_MORE_DATA;
    }
    if (!drain && m_nextFMCountSubmitCycle - cycle <= KFM_FMCOUNT_ASYNC_DELAY_CYCLES) {
        return RGY_ERR_MORE_DATA;
    }

    auto& pending = m_pendingFMCounts.front();
    counts = {};
    if (!pending.countBuf || !pending.countBuf->isMapped()) {
        AddMessage(RGY_LOG_ERROR, _T("KFM FMCount buffer is not mapped.\n"));
        return RGY_ERR_INVALID_CALL;
    }
    auto waitSts = pending.countBuf->mapEvent().wait();
    if (waitSts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM FMCount map: %s.\n"), get_err_mes(waitSts));
        return waitSts;
    }
    const auto *mappedCounts = reinterpret_cast<const RGYKFM::FMCount *>(pending.countBuf->mappedPtr());
    for (int pair = 0; pair < KFM_FMCOUNT_PAIRS; pair++) {
        const int countFrameIndex = pending.cycle * 5 - 3 + pair + 1;
        if (countFrameIndex >= 0) {
            counts[pair * 2 + 0] = mappedCounts[pair * 2 + 0];
            counts[pair * 2 + 1] = mappedCounts[pair * 2 + 1];
        }
    }
    const auto unmapSts = pending.countBuf->unmapBuffer(queue);
    if (unmapSts != RGY_ERR_NONE) {
        // 終了処理でもマップ解除に失敗したバッファをプールへ戻さない。
        pending.countBuf.reset();
        AddMessage(RGY_LOG_ERROR, _T("failed to unmap KFM FMCount buffer: %s.\n"), get_err_mes(unmapSts));
        return unmapSts;
    }
    // 読み戻しは周期順なので、直前周期の解決済み整数カウントを同期追加なしで補える。
    if (pending.reusePrevious && m_previousFMCountCycle + 1 != pending.cycle) {
        AddMessage(RGY_LOG_ERROR, _T("KFM previous FMCount cycle is missing.\n"));
        return RGY_ERR_INVALID_CALL;
    }
    if (pending.reusePrevious) {
        std::copy_n(m_previousFMCounts.begin() + 10, 8, counts.begin());
    }
    const int firstSourceIndex = pending.cycle * 5 - 3;
    const int firstValidPair = std::max(0, -(firstSourceIndex + 1));
    if (firstValidPair > 0 && firstValidPair < KFM_FMCOUNT_PAIRS) {
        for (int pair = 0; pair < firstValidPair; pair++) {
            counts[pair * 2 + 0] = counts[firstValidPair * 2 + 0];
            counts[pair * 2 + 1] = counts[firstValidPair * 2 + 1];
        }
    }
    m_previousFMCounts = counts;
    m_previousFMCountCycle = pending.cycle;
    releaseFMCountBuf(std::move(pending.countBuf));
    m_pendingFMCounts.pop_front();
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::analyzeAvailableSource(bool drain, RGYOpenCLQueue &queue) {
    if (!m_analyzer || m_cachedSourceFrames <= 0) {
        return RGY_ERR_NONE;
    }
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    // 固定60pは全フィールドをRTGMCへ送るため、通常出力ではKFMパターン判定を参照しない。
    // FMCount/result dumpを要求された場合だけ、従来どおり解析を実行する。
    if (prm && prm->kfm.mode == VppKfmMode::P60 && m_fpFMCount == nullptr && m_fpResult == nullptr) {
        return RGY_ERR_NONE;
    }

    const int readyCycles = drain
        ? divCeil(m_cachedSourceFrames, 5)
        : (m_cachedSourceFrames >= 8 ? ((m_cachedSourceFrames - 8) / 5 + 1) : 0);
    const auto timing = prm ? prm->kfm.timing : VppKfmTiming::Realtime;
    while (m_nextFMCountSubmitCycle < readyCycles) {
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.submitFMCounts, m_nextFMCountSubmitCycle);
        auto sts = submitFMCounts(m_nextFMCountSubmitCycle, drain, queue);
        if (sts == RGY_ERR_MORE_DATA) {
            break;
        }
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_nextFMCountSubmitCycle++;
    }

    if (m_nextAnalyzeCycle >= readyCycles) {
        if (drain && timing != VppKfmTiming::Realtime) {
            finalizeAnalyzerResults(timing);
        }
        return RGY_ERR_NONE;
    }

    const auto *frame = m_sourceCache.empty() ? nullptr : &m_sourceCache.back().frame->frame;
    while (m_nextAnalyzeCycle < readyCycles) {
        std::array<RGYKFM::FMCount, 18> counts = {};
        auto sts = RGY_ERR_NONE;
        {
            KfmProfileScope profile(m_kfmProfile, m_kfmProfile.readbackFMCounts, m_nextAnalyzeCycle);
            sts = readbackFMCounts(counts, m_nextAnalyzeCycle, drain, queue);
        }
        if (sts == RGY_ERR_MORE_DATA) {
            return RGY_ERR_NONE;
        }
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        writeFMCountDump(counts, m_nextAnalyzeCycle);
        try {
            KfmProfileScope profile(m_kfmProfile, m_kfmProfile.analyzeCpu, m_nextAnalyzeCycle);
            if (timing == VppKfmTiming::Realtime) {
                const auto result = m_analyzer->realtimeFromCounts(counts.data(), frame->width, frame->height);
                writeAnalyzerResult(result, true);
            } else {
                m_analyzer->analyzeCycleFromCounts(counts.data(), frame->width, frame->height);
                if (timing == VppKfmTiming::RealtimePlus) {
                    const auto resultCount = m_analyzer->results().size();
                    const auto delay = static_cast<size_t>(std::max(0, m_analyzer->param().pastCycles));
                    appendAnalyzerResults(resultCount > delay ? resultCount - delay : 0, true, true);
                }
            }
        } catch (const std::exception& e) {
            AddMessage(RGY_LOG_ERROR, _T("failed to analyze KFM cycle %d: %s.\n"), m_nextAnalyzeCycle, char_to_tstring(e.what()).c_str());
            return RGY_ERR_INVALID_CALL;
        }
        m_nextAnalyzeCycle++;
    }
    if (drain && timing != VppKfmTiming::Realtime) {
        finalizeAnalyzerResults(timing);
    }
    return RGY_ERR_NONE;
}

void RGYFilterKfm::finalizeAnalyzerResults(VppKfmTiming timing) {
    if (!m_analyzer || m_analyzerFinalized) {
        return;
    }
    const auto resultCount = static_cast<size_t>(m_nextAnalyzeCycle);
    {
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.analyzerTrailing, m_analyzer->param().cycleRange);
        m_analyzer->analyzeTrailingCycles(m_analyzer->param().cycleRange);
    }
    if (timing == VppKfmTiming::Strict) {
        writeAnalyzerResultsFinal(resultCount, true);
    } else if (timing == VppKfmTiming::RealtimePlus) {
        appendAnalyzerResults(resultCount, true, true);
    } else {
        writeAnalyzerResultsFinal(resultCount, false);
    }
    m_analyzerFinalized = true;
}

std::vector<RGYKFM::KFMResult> RGYFilterKfm::analyzerResultsSnapshot(bool mark60p) const {
    std::vector<RGYKFM::KFMResult> results;
    if (!m_analyzer) {
        return results;
    }
    {
        const auto& srcResults = m_analyzer->results();
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.snapshotCopy, (int)srcResults.size());
        results = srcResults;
    }
    if (!mark60p || results.empty()) {
        return results;
    }
    {
        KfmProfileScope profile(m_kfmProfile, m_kfmProfile.snapshotMark60p, (int)results.size());
        for (auto& result : results) {
            result.is60p = false;
        }
        const auto& param = m_analyzer->param();
        bool is60p = true;
        for (int i = 0; i < static_cast<int>(results.size()); ++i) {
            auto& cur = results[i];
            if (is60p) {
                if (cur.cost < param.th24) {
                    if (cur.reliability < param.rel24) {
                        is60p = false;
                    }
                } else {
                    cur.is60p = true;
                }
            } else {
                if (cur.cost >= param.th60) {
                    is60p = true;
                    for (int t = i; t >= 0; --t) {
                        auto& prev = results[t];
                        if (prev.cost < param.th24) {
                            if (prev.reliability < param.rel24) {
                                break;
                            }
                        } else {
                            prev.is60p = true;
                        }
                    }
                }
            }
        }
    }
    return results;
}

void RGYFilterKfm::writeFMCountDump(const std::array<RGYKFM::FMCount, 18>& counts, int cycle) {
    if (!m_fpFMCount) {
        return;
    }
    const int firstCountFrame = cycle * 5 - 2;
    while (m_nextFMCountDumpFrame < m_cachedSourceFrames) {
        const int windowIndex = m_nextFMCountDumpFrame - firstCountFrame;
        if (windowIndex < 0) {
            m_nextFMCountDumpFrame++;
            continue;
        }
        if (windowIndex >= KFM_FMCOUNT_PAIRS) {
            break;
        }
        fwrite(&counts[windowIndex * 2], sizeof(RGYKFM::FMCount), 2, m_fpFMCount);
        m_nextFMCountDumpFrame++;
    }
    fflush(m_fpFMCount);
}

void RGYFilterKfm::writeAnalyzerResult(const RGYKFM::KFMResult& result, bool dump) {
    m_lastAnalyzeResult = result;
    m_hasLastAnalyzeResult = true;
    m_analyzerOutputResults.push_back(result);
    if (dump && m_fpResult) {
        fwrite(&result, sizeof(result), 1, m_fpResult);
        fflush(m_fpResult);
    }
}

void RGYFilterKfm::appendAnalyzerResults(size_t resultCount, bool dump, bool mark60p) {
    if (!m_analyzer) {
        return;
    }
    KfmProfileScope profile(m_kfmProfile, m_kfmProfile.appendAnalyzer, (int)resultCount);
    const auto& results = m_analyzer->results();
    resultCount = std::min(resultCount, results.size());
    if (resultCount <= m_analyzerOutputResults.size()) {
        return;
    }
    const auto committed = m_analyzerOutputResults.size();
    std::vector<RGYKFM::KFMResult> pending;
    bool mark60pStateAtResultCount = m_analyzerMark60pState;
    if (mark60p) {
        const auto& param = m_analyzer->param();
        auto advanceMark60pState = [&](bool state, const RGYKFM::KFMResult& result) {
            if (state) {
                if (result.cost < param.th24 && result.reliability < param.rel24) {
                    state = false;
                }
            } else if (result.cost >= param.th60) {
                state = true;
            }
            return state;
        };
        if (m_analyzerMark60pCommitted != committed) {
            m_analyzerMark60pState = true;
            for (size_t i = 0; i < committed && i < m_analyzerOutputResults.size(); ++i) {
                m_analyzerMark60pState = advanceMark60pState(m_analyzerMark60pState, m_analyzerOutputResults[i]);
            }
            m_analyzerMark60pCommitted = committed;
        }
        {
            KfmProfileScope snapshotProfile(m_kfmProfile, m_kfmProfile.snapshotCopy, (int)(results.size() - committed));
            pending.assign(results.begin() + committed, results.end());
        }
        {
            KfmProfileScope markProfile(m_kfmProfile, m_kfmProfile.snapshotMark60p, (int)pending.size());
            for (auto& result : pending) {
                result.is60p = false;
            }
            bool is60p = m_analyzerMark60pState;
            const auto appendCount = resultCount - committed;
            for (size_t i = 0; i < pending.size(); ++i) {
                auto& cur = pending[i];
                if (is60p) {
                    if (cur.cost < param.th24) {
                        if (cur.reliability < param.rel24) {
                            is60p = false;
                        }
                    } else {
                        cur.is60p = true;
                    }
                } else {
                    if (cur.cost >= param.th60) {
                        is60p = true;
                        for (int t = (int)i; t >= 0; --t) {
                            auto& prev = pending[t];
                            if (prev.cost < param.th24) {
                                if (prev.reliability < param.rel24) {
                                    break;
                                }
                            } else {
                                prev.is60p = true;
                            }
                        }
                    }
                }
                if (i + 1 == appendCount) {
                    mark60pStateAtResultCount = is60p;
                }
            }
        }
    }
    {
        KfmProfileScope writeProfile(m_kfmProfile, m_kfmProfile.appendWrite, (int)(resultCount - m_analyzerOutputResults.size()));
        while (m_analyzerOutputResults.size() < resultCount) {
            const auto outputIndex = m_analyzerOutputResults.size();
            const auto& result = mark60p ? pending[outputIndex - committed] : results[outputIndex];
            m_analyzerOutputResults.push_back(result);
            m_lastAnalyzeResult = result;
            m_hasLastAnalyzeResult = true;
            if (dump && m_fpResult) {
                fwrite(&result, sizeof(result), 1, m_fpResult);
            }
        }
        if (dump && m_fpResult) {
            fflush(m_fpResult);
        }
    }
    if (mark60p) {
        m_analyzerMark60pCommitted = resultCount;
        m_analyzerMark60pState = mark60pStateAtResultCount;
    }
}

void RGYFilterKfm::writeAnalyzerResultsFinal(size_t resultCount, bool mark60p) {
    if (!m_analyzer) {
        return;
    }
    KfmProfileScope profile(m_kfmProfile, m_kfmProfile.writeFinal, (int)resultCount);
    const auto results = analyzerResultsSnapshot(mark60p);
    resultCount = std::min(resultCount, results.size());
    if (resultCount == 0) {
        return;
    }
    if (m_fpResult) {
        if (fseek(m_fpResult, 0, SEEK_SET) != 0) {
            AddMessage(RGY_LOG_WARN, _T("failed to seek KFM result dump file.\n"));
        } else {
            fwrite(results.data(), sizeof(results[0]), resultCount, m_fpResult);
            fflush(m_fpResult);
        }
    }
    m_analyzerOutputResults.assign(results.begin(), results.begin() + resultCount);
    m_lastAnalyzeResult = results[resultCount - 1];
    m_hasLastAnalyzeResult = true;
    m_analyzerMark60pCommitted = resultCount;
    m_analyzerMark60pState = true;
    for (size_t i = 0; i < resultCount; ++i) {
        const auto& result = m_analyzerOutputResults[i];
        if (m_analyzerMark60pState) {
            if (result.cost < m_analyzer->param().th24 && result.reliability < m_analyzer->param().rel24) {
                m_analyzerMark60pState = false;
            }
        } else if (result.cost >= m_analyzer->param().th60) {
            m_analyzerMark60pState = true;
        }
    }
}

void RGYFilterKfm::writeFrameTimecode(const RGYFrameInfo *frame) {
    if (!m_fpTimecode || !frame || frame->timestamp < 0) {
        return;
    }
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || !prm->timebase.is_valid()) {
        return;
    }
    const auto timeMs = (double)frame->timestamp * prm->timebase.qdouble() * 1000.0;
    if (prm->kfm.mode == VppKfmMode::VFR) {
        const auto timeMsInt = (int64_t)std::floor(timeMs + 0.5 - 1.0e-9);
        fprintf(m_fpTimecode, "%lld\n", (lls)timeMsInt);
    } else {
        fprintf(m_fpTimecode, "%.6lf\n", timeMs);
    }
    fflush(m_fpTimecode);
}

bool RGYFilterKfm::deriveSwitchTimingAt(KfmSwitchTiming& timing, int n60, int total60) const {
    return deriveSwitchTimingAtWithSingleFrames(timing, n60, total60, m_switchSingleFrameN60);
}

bool RGYFilterKfm::deriveSwitchTimingAtWithSingleFrames(KfmSwitchTiming& timing, int n60, int total60, const std::set<int>& singleFrames) const {
    timing = KfmSwitchTiming();
    if (!m_analyzer || m_analyzerOutputResults.empty() || total60 <= 0 || n60 < 0 || n60 >= total60) {
        return false;
    }
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    const auto timingMode = prm ? prm->kfm.timing : VppKfmTiming::Realtime;
    const auto thswitch = prm ? prm->kfm.thswitch : 0.5f;
    const auto resultAt = [&](int cycle) -> const RGYKFM::KFMResult& {
        return m_analyzerOutputResults[clamp(cycle, 0, (int)m_analyzerOutputResults.size() - 1)];
    };
    const auto frameInfoAt = [&](int n60, const RGYKFM::KFMResult& fm) {
        KfmSwitchTiming info;
        info.start60 = n60;
        info.start120 = n60 * 2;
        info.duration60 = 1;
        info.duration120 = 2;
        info.sourceStart = n60;
        info.sourceIndex = n60;
        info.numSourceFrames = 1;
        info.baseType = KFM_FRAME_60;
        info.frame24Index = -1;
        info.isFrame24 = false;
        info.isFrame60 = true;

        const bool force60 = (thswitch >= 0.0f)
            && ((timingMode == VppKfmTiming::Realtime && fm.cost > thswitch)
                || (timingMode != VppKfmTiming::Realtime && fm.is60p != 0));
        if (force60) {
            return info;
        }
        if (RGYKFM::PulldownPatterns::is30p(fm.pattern)) {
            info.baseType = KFM_FRAME_30;
            info.sourceStart = n60 >> 1;
            info.sourceIndex = info.sourceStart;
            info.isFrame60 = false;
            return info;
        }
        const auto f = m_analyzer->patterns().getFrame60(fm.pattern, n60);
        int frameIndex = f.frameIndex + f.fieldShift;
        int n24 = f.cycleIndex * 4 + frameIndex;
        if (frameIndex < 0) {
            // 一部のプルダウン位相では、先頭の60pスロットが前cycle末尾の24pフレームに属する。
            // 利用可能なsource範囲より前に出る場合だけ60p扱いに戻す。
            n24 = f.cycleIndex * 4 - 1;
            if (n24 < 0) {
                info.baseType = KFM_FRAME_60;
                info.sourceStart = n60 >> 1;
                info.sourceIndex = info.sourceStart;
                info.isFrame60 = true;
                return info;
            }
        } else if (frameIndex >= 4) {
            const auto next = m_analyzer->patterns().getFrame24(resultAt(n60 / 10 + 1).pattern, 0);
            n24 = f.cycleIndex * 4 + (next.fieldStartIndex > 0 ? 3 : 4);
        }
        info.baseType = KFM_FRAME_24;
        info.frame24Index = n24;
        info.sourceStart = n24;
        info.sourceIndex = n24;
        info.isFrame24 = false;
        info.isFrame60 = false;
        return info;
    };

    auto deriveFromStart = [&](int current) {
        auto info = frameInfoAt(current, resultAt(current / 10));
        const bool forceSingle = (info.baseType == KFM_FRAME_24 || info.baseType == KFM_FRAME_30) && singleFrames.find(current) != singleFrames.end();
        const int maxDuration = forceSingle ? 1 : info.baseType == KFM_FRAME_24 ? 4 : info.baseType == KFM_FRAME_30 ? 2 : 1;
        int duration = maxDuration;
        for (int i = 1; i < maxDuration; i++) {
            if (current + i >= total60) {
                duration = i;
                info.isFrame24 = info.baseType == KFM_FRAME_24;
                break;
            }
            const auto next = frameInfoAt(current + i, resultAt((current + i) / 10));
            if (next.baseType != info.baseType || next.sourceIndex != info.sourceIndex) {
                duration = i;
                info.isFrame24 = info.baseType == KFM_FRAME_24;
                break;
            }
        }
        info.duration60 = duration;
        info.duration120 = duration * 2;
        info.numSourceFrames = std::max(1, divCeil(duration, 2));
        return info;
    };

    for (int current = n60; current >= std::max(0, n60 - 3); --current) {
        auto info = deriveFromStart(current);
        if (info.start60 <= n60 && n60 < info.start60 + info.duration60) {
            if (info.start60 < n60) {
                const auto consumed60 = n60 - info.start60;
                info.start60 = n60;
                info.start120 += consumed60 * 2;
                info.duration60 = std::max(1, info.duration60 - consumed60);
                info.duration120 = info.duration60 * 2;
                info.numSourceFrames = std::max(1, divCeil(info.duration60, 2));
            }
            timing = info;
            return true;
        }
    }
    return false;
}

bool RGYFilterKfm::deriveTelecine24TimingAt(KfmSwitchTiming& timing, int n60, int total60, bool afterRff) const {
    timing = KfmSwitchTiming();
    if (!m_analyzer || m_analyzerOutputResults.empty() || total60 <= 0 || n60 < 0 || n60 >= total60) {
        return false;
    }
    const int analyzedFrames = static_cast<int>(m_analyzerOutputResults.size()) * 4;
    const int cycle = n60 / 10;
    const int firstCandidate = std::max(0, cycle * 4 - 2);
    const int lastCandidate = std::min(analyzedFrames, (cycle + 2) * 4 + 2);
    for (int frame24Index = firstCandidate; frame24Index < lastCandidate; frame24Index++) {
        const int resultIndex = frame24Index / 4;
        const auto& result = m_analyzerOutputResults[resultIndex];
        RGYKFM::Frame24Info info;
        try {
            info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
        } catch (...) {
            continue;
        }
        const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
        const int endField = firstField + info.numFields;
        if (endField <= n60 || (afterRff && firstField < n60)) {
            continue;
        }
        timing.start60 = n60;
        timing.start120 = n60 * 2;
        timing.sourceIndex = (firstField & ~1) >> 1;
        timing.frame24Index = frame24Index;
        timing.baseType = KFM_FRAME_24;
        timing.sourceStart = timing.sourceIndex;
        timing.numSourceFrames = std::max(1, ((endField - 1) >> 1) - timing.sourceIndex + 1);
        timing.duration60 = std::max(1, endField - n60);
        timing.duration120 = timing.duration60 * 2;
        timing.isFrame24 = true;
        timing.isFrame60 = false;
        return true;
    }
    return false;
}

int64_t RGYFilterKfm::sourceFrameDuration(const KfmCachedSource *source) const {
    if (!source || !source->frame) {
        return 1;
    }
    const auto duration = source->frame->frame.duration;
    if (duration > 0) {
        return duration;
    }
    const auto *next = findSourceByIndexExact(source->sourceIndex + 1);
    if (next && next->timestamp > source->timestamp) {
        return next->timestamp - source->timestamp;
    }
    const auto *prev = findSourceByIndexExact(source->sourceIndex - 1);
    if (prev && source->timestamp > prev->timestamp) {
        return source->timestamp - prev->timestamp;
    }
    return 1;
}

void RGYFilterKfm::markSwitchSingleFrameN60Range(int start60, int duration60) {
    for (int i = 0; i < duration60; i++) {
        const int n60 = start60 + i;
        m_switchSingleFrameN60.insert(n60);
    }
    m_branchNrStats.maxSingleLive = std::max(m_branchNrStats.maxSingleLive, m_switchSingleFrameN60.size());
}

void RGYFilterKfm::applyCombedSingleFrameDuration(KfmSwitchTiming& timing) {
    markSwitchSingleFrameN60Range(timing.start60, timing.duration60);
    timing.duration60 = 1;
    timing.duration120 = 2;
    timing.numSourceFrames = 1;
}

int RGYFilterKfm::telecine24PatchN60(int frame24Index) const {
    if (!m_analyzer || m_analyzerOutputResults.empty() || frame24Index < 0) return -1;
    try {
        static const int fields[4] = { 1, 3, 6, 8 };
        const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
        const auto film = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
        return clamp(fields[frame24Index & 3], film.fieldStartIndex, film.fieldStartIndex + film.numFields - 1) + film.cycleIndex * 10;
    } catch (...) {
        return -1;
    }
}

bool RGYFilterKfm::switchSingleFrameDurationEnabled() const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    return prm && prm->kfm.thswitch >= 0.0f && !kfmDisableCCDuration();
}

void RGYFilterKfm::appendSwitchTimingDump(int end60) {
    if (m_switchTimingDumped || m_switchDurationPath.empty()) return;
    if (!m_fpSwitchDuration && (_tfopen_s(&m_fpSwitchDuration, m_switchDurationPath.c_str(), _T("wb")) != 0 || !m_fpSwitchDuration)) {
        AddMessage(RGY_LOG_WARN, _T("KFM duration dumpを開けません: \"%s\"。\n"), m_switchDurationPath.c_str());
        m_switchTimingDumped = true;
        return;
    }
    while (m_switchDurationNext60 < end60) {
        KfmSwitchTiming timing;
        if (!deriveSwitchTimingAt(timing, m_switchDurationNext60, m_cachedSourceFrames * 2)
            || timing.start60 + timing.duration60 > end60) break;
        fprintf(m_fpSwitchDuration, "%d\n", timing.duration60);
        m_switchDurationNext60 += timing.duration60;
    }
}

void RGYFilterKfm::trimSwitchSingleFrames() {
    const int floor = std::max(0, m_nextSwitchN60 - 3);
    // 旧duration診断はEOFで全区間を再導出していた。古いsingle判定を捨てる前に同じ列を逐次保存する。
    appendSwitchTimingDump(floor);
    const int keep = !m_switchDurationPath.empty() && !m_switchTimingDumped
        ? std::min(floor, std::max(0, m_switchDurationNext60 - 3)) : floor;
    m_switchSingleFrameN60.erase(m_switchSingleFrameN60.begin(), m_switchSingleFrameN60.lower_bound(keep));
}

void RGYFilterKfm::writeSwitchTimingDump() {
    if (m_switchTimingDumped || m_switchDurationPath.empty()) return;
    appendSwitchTimingDump(m_cachedSourceFrames * 2);
    if (m_fpSwitchDuration) {
        fclose(m_fpSwitchDuration);
        m_fpSwitchDuration = nullptr;
    }
    m_switchTimingDumped = true;
}

void RGYFilterKfm::writeTelecine24DurationDump() {
    if (m_switchTimingDumped || m_switchDurationPath.empty() || !m_analyzer) {
        return;
    }
    FILE *fp = nullptr;
    if (_tfopen_s(&fp, m_switchDurationPath.c_str(), _T("wb")) != 0 || fp == nullptr) {
        AddMessage(RGY_LOG_WARN, _T("failed to open KFM duration dump file \"%s\".\n"), m_switchDurationPath.c_str());
        return;
    }
    for (const auto duration60 : m_telecine24OutputDurations) {
        fprintf(fp, "%d\n", std::max(1, duration60));
    }
    fclose(fp);
    m_switchTimingDumped = true;
    AddMessage(RGY_LOG_DEBUG, _T("wrote KFM duration dump file \"%s\".\n"), m_switchDurationPath.c_str());
}

void RGYFilterKfm::writeFrameInfoDump(const char *stage, const RGYFrameInfo *frame, const RGYKFM::KFMResult *result) {
    if (!m_fpFrameInfo || !stage || !frame) {
        return;
    }
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    const auto timebase = (prm && prm->timebase.is_valid()) ? prm->timebase.qdouble() : 0.0;
    const auto timeMs = (frame->timestamp >= 0 && timebase > 0.0) ? (double)frame->timestamp * timebase * 1000.0 : -1.0;
    const auto durationMs = (frame->duration >= 0 && timebase > 0.0) ? (double)frame->duration * timebase * 1000.0 : -1.0;
    const auto *r = result ? result : (m_hasLastAnalyzeResult ? &m_lastAnalyzeResult : nullptr);
    fprintf(m_fpFrameInfo, "%s\t%d\t%d\t%lld\t%lld\t%.6lf\t%.6lf\t%d\t%d\t%d\t%d\t%d",
        stage,
        m_timecodeFrameIndex,
        frame->inputFrameId,
        (long long)frame->timestamp,
        (long long)frame->duration,
        timeMs,
        durationMs,
        frame->width,
        frame->height,
        (int)frame->csp,
        (int)frame->picstruct,
        (int)frame->flags);
    if (r) {
        fprintf(m_fpFrameInfo, "\t%d\t%d\t%.6f\t%.6f\t%.6f",
            r->pattern, r->is60p, r->score, r->cost, r->reliability);
    } else {
        fprintf(m_fpFrameInfo, "\t-1\t0\t0.000000\t0.000000\t0.000000");
    }
    auto switchData = std::find_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return data && data->dataType() == RGY_FRAME_DATA_KFM_SWITCH;
    });
    if (switchData != frame->dataList.end()) {
        const auto kfm = std::dynamic_pointer_cast<RGYFrameDataKfmSwitch>(*switchData);
        fprintf(m_fpFrameInfo, "\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.6f\n",
            kfm->n60(), kfm->n24(), kfm->baseType(), kfm->sourceStart(), kfm->numSourceFrames(),
            kfm->duration60(), kfm->duration120(), kfm->pattern(), kfm->cost());
    } else {
        fprintf(m_fpFrameInfo, "\t-1\t-1\t-1\t-1\t0\t0\t0\t-1\t0.000000\n");
    }
    fflush(m_fpFrameInfo);
}

void RGYFilterKfm::writeContainsCombeDump(const char *stage, const KfmSwitchTiming& timing, cl_uint containsCombeCount, bool durationApplied, const RGYKFM::KFMResult *result) {
    if (!m_fpContainsCombe || !stage) {
        return;
    }
    fprintf(m_fpContainsCombe, "%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%u\t%d\t%d\t%.6f\n",
        stage,
        m_timecodeFrameIndex,
        timing.start60,
        timing.frame24Index,
        timing.baseType,
        timing.sourceStart,
        timing.numSourceFrames,
        timing.duration60,
        timing.duration120,
        containsCombeCount,
        durationApplied ? 1 : 0,
        result ? result->pattern : -1,
        result ? result->cost : 0.0f);
    fflush(m_fpContainsCombe);
}

const RGYFilterKfm::KfmCachedSource *RGYFilterKfm::findSourceByFrame(const RGYFrameInfo *frame) const {
    if (!frame) {
        return nullptr;
    }
    for (auto it = m_sourceCache.rbegin(); it != m_sourceCache.rend(); ++it) {
        if (it->inputFrameId == frame->inputFrameId && it->timestamp == frame->timestamp) {
            return &(*it);
        }
    }
    for (auto it = m_sourceCache.rbegin(); it != m_sourceCache.rend(); ++it) {
        if (it->inputFrameId == frame->inputFrameId) {
            return &(*it);
        }
    }
    return nullptr;
}

const RGYFrameInfo *RGYFilterKfm::findSourceFrame(const RGYFrameInfo *frame, std::vector<RGYOpenCLEvent> *wait_events) {
    const auto *source = findSourceByFrame(frame);
    if (!source) {
        return nullptr;
    }
    if (wait_events && source->event() != nullptr) {
        wait_events->push_back(source->event);
    }
    return &source->frame->frame;
}

const RGYFilterKfm::KfmCachedSource *RGYFilterKfm::findSourceByIndex(int sourceIndex) const {
    if (m_sourceCache.empty()) {
        return nullptr;
    }
    const int clampedIndex = clamp(sourceIndex, m_sourceCache.front().sourceIndex, m_sourceCache.back().sourceIndex);
    for (auto it = m_sourceCache.rbegin(); it != m_sourceCache.rend(); ++it) {
        if (it->sourceIndex == clampedIndex) {
            return &(*it);
        }
    }
    return nullptr;
}

const RGYFilterKfm::KfmCachedSource *RGYFilterKfm::findSourceByIndexExact(int sourceIndex) const {
    for (auto it = m_sourceCache.rbegin(); it != m_sourceCache.rend(); ++it) {
        if (it->sourceIndex == sourceIndex) {
            return &(*it);
        }
    }
    return nullptr;
}

bool RGYFilterKfm::isRffProgressiveCandidate(const KfmCachedSource *source) const {
    if (!source || !source->frame || source->frame->frame.picstruct != RGY_PICSTRUCT_FRAME) {
        return false;
    }
    const auto flags = source->frame->frame.flags;
    const auto fieldOrder = flags & (RGY_FRAME_FLAG_RFF_TFF | RGY_FRAME_FLAG_RFF_BFF);
    return fieldOrder == RGY_FRAME_FLAG_RFF_TFF || fieldOrder == RGY_FRAME_FLAG_RFF_BFF;
}

bool RGYFilterKfm::isRffProgressiveSource(int sourceIndex, bool drain) const {
    const auto *current = findSourceByIndexExact(sourceIndex);
    if (!isRffProgressiveCandidate(current)) {
        return false;
    }
    const auto hasRffPair = [&](const KfmCachedSource *first, const KfmCachedSource *second) {
        return isRffProgressiveCandidate(first) && isRffProgressiveCandidate(second)
            && ((first->frame->frame.flags | second->frame->frame.flags) & RGY_FRAME_FLAG_RFF) != 0;
    };
    const auto *prev = findSourceByIndexExact(sourceIndex - 1);
    if (hasRffPair(prev, current)) {
        return true;
    }
    const auto *next = findSourceByIndexExact(sourceIndex + 1);
    if (hasRffPair(current, next)) {
        return true;
    }
    return drain && !next && prev && isRffProgressiveCandidate(prev);
}

bool RGYFilterKfm::isRffTimestampContinuous(const KfmCachedSource *prev, const KfmCachedSource *current) const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || !prev || !current || prev->timestamp < 0 || current->timestamp < 0 || current->timestamp <= prev->timestamp) {
        return false;
    }
    const int fields = (prev->frame->frame.flags & RGY_FRAME_FLAG_RFF) ? 3 : 2;
    const int64_t numerator = static_cast<int64_t>(prm->timebase.d()) * 1001 * fields;
    const int64_t denominator = static_cast<int64_t>(prm->timebase.n()) * 60000;
    if (denominator <= 0) {
        return false;
    }
    const int64_t expected = (numerator + denominator / 2) / denominator;
    const int64_t tolerance = std::max<int64_t>(1, expected / 200);
    return std::llabs((current->timestamp - prev->timestamp) - expected) <= tolerance;
}

int64_t RGYFilterKfm::rffInputDuration(RGY_FRAME_FLAGS flags) const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm) {
        return 1;
    }
    const int fields = (flags & RGY_FRAME_FLAG_RFF) ? 3 : 2;
    const int64_t numerator = static_cast<int64_t>(prm->timebase.d()) * 1001 * fields;
    const int64_t denominator = static_cast<int64_t>(prm->timebase.n()) * 60000;
    return denominator > 0 ? std::max<int64_t>(1, (numerator + denominator / 2) / denominator) : 1;
}

int64_t RGYFilterKfm::rffFieldOffset(int64_t fieldIndex) const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || fieldIndex <= 0) {
        return 0;
    }
    const int64_t numerator = static_cast<int64_t>(prm->timebase.d()) * 1001;
    const int64_t denominator = static_cast<int64_t>(prm->timebase.n()) * 60000;
    return denominator > 0 ? (fieldIndex * numerator + denominator / 2) / denominator : fieldIndex;
}

int64_t RGYFilterKfm::rffFilmOffset(int64_t frameIndex) const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || frameIndex <= 0) {
        return 0;
    }
    const int64_t numerator = static_cast<int64_t>(prm->timebase.d()) * 1001;
    const int64_t denominator = static_cast<int64_t>(prm->timebase.n()) * 24000;
    return denominator > 0 ? (frameIndex * numerator + denominator / 2) / denominator : frameIndex;
}

int64_t RGYFilterKfm::p24SlotAtInputPts(int64_t inputPts) const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || m_p24InputOriginPts < 0 || inputPts <= m_p24InputOriginPts) {
        return 0;
    }
    const int64_t relativePts = inputPts - m_p24InputOriginPts;
    const long double slotEstimate = static_cast<long double>(relativePts)
        * static_cast<long double>(prm->timebase.n()) * 24000.0L
        / (static_cast<long double>(prm->timebase.d()) * 1001.0L);
    const int64_t estimatedSlot = std::max<int64_t>(0, static_cast<int64_t>(std::llround(slotEstimate)));
    int64_t bestSlot = estimatedSlot;
    int64_t bestDistance = std::llabs(rffFilmOffset(bestSlot) - relativePts);
    for (int delta = -1; delta <= 1; delta += 2) {
        const int64_t candidate = estimatedSlot + delta;
        if (candidate < 0) {
            continue;
        }
        const int64_t distance = std::llabs(rffFilmOffset(candidate) - relativePts);
        if (distance < bestDistance) {
            bestSlot = candidate;
            bestDistance = distance;
        }
    }
    return bestSlot;
}

void RGYFilterKfm::resetRffTiming() {
    m_rffPrevSourceIndex = -1;
    m_rffPrevInputPts = -1;
    m_rffPrevFlags = RGY_FRAME_FLAG_NONE;
    m_rffAnchorOutputPts = 0;
    m_rffRunIndex = 0;
    m_rffLastOutputPts = -1;
}

RGY_ERR RGYFilterKfm::planRffDirect24(KfmRffDirectOutput& direct, int sourceIndex, int start60, int64_t nextOutputPts, bool useInputTimestamp) const {
    direct = KfmRffDirectOutput();
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    const auto *source = findSourceByIndexExact(sourceIndex);
    if (!prm || !source || !source->frame || !source->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }

    // 先読みは計画だけを作り、出力clockやcadenceの状態はcommit時まで変更しない。
    const auto *prevSource = findSourceByIndexExact(sourceIndex - 1);
    const bool adjacentRff = m_rffPrevSourceIndex + 1 == sourceIndex;
    direct.anchorOutputPts = m_rffAnchorOutputPts;
    direct.runIndex = m_rffRunIndex;
    if (adjacentRff && isRffTimestampContinuous(prevSource, source)) {
        direct.runIndex++;
    } else if (useInputTimestamp && adjacentRff && m_rffLastOutputPts >= 0 && m_rffPrevInputPts >= 0 && source->timestamp >= 0) {
        direct.anchorOutputPts = source->timestamp + (m_rffLastOutputPts - m_rffPrevInputPts);
        direct.runIndex = 0;
    } else {
        direct.anchorOutputPts = useInputTimestamp && source->timestamp >= 0 ? std::max(source->timestamp, nextOutputPts) : nextOutputPts;
        direct.runIndex = 0;
    }
    direct.outputPts = direct.anchorOutputPts + rffFilmOffset(direct.runIndex);
    if (direct.outputPts < nextOutputPts) {
        direct.outputPts = nextOutputPts;
        direct.anchorOutputPts = direct.outputPts;
        direct.runIndex = 0;
    }
    direct.outputDuration = std::max<int64_t>(1, rffFilmOffset(direct.runIndex + 1) - rffFilmOffset(direct.runIndex));
    direct.sourceIndex = sourceIndex;
    direct.inputPts = source->timestamp;
    direct.inputFlags = source->frame->frame.flags;
    direct.inputDuration = rffInputDuration(direct.inputFlags);
    direct.timing.start60 = start60;
    direct.timing.start120 = start60 * 2;
    direct.timing.sourceIndex = sourceIndex;
    direct.timing.baseType = KFM_FRAME_RFF_24;
    direct.timing.sourceStart = sourceIndex;
    direct.timing.numSourceFrames = 1;
    direct.timing.duration60 = 2;
    direct.timing.duration120 = 5;
    direct.timing.isFrame24 = true;
    direct.timing.isFrame60 = false;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::applyRffDirect24Properties(RGYFrameInfo *output, const KfmRffDirectOutput& direct) const {
    const auto *source = findSourceByIndexExact(direct.sourceIndex);
    if (!output || !source || !source->frame || !source->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }

    // NR後の完成画像にも、元の直通と同じ入力由来metadataと出力時刻を適用する。
    copyFramePropWithoutRes(output, &source->frame->frame);
    output->timestamp = direct.outputPts;
    output->duration = direct.outputDuration;
    output->picstruct = RGY_PICSTRUCT_FRAME;
    output->flags = (RGY_FRAME_FLAGS)(output->flags & ~(RGY_FRAME_FLAG_RFF | RGY_FRAME_FLAG_RFF_COPY | RGY_FRAME_FLAG_RFF_TFF | RGY_FRAME_FLAG_RFF_BFF));
    attachSwitchFrameData(output, direct.timing, nullptr);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::prepareRffDirect24(KfmRffDirectOutput& direct, RGYFrameInfo *output, int sourceIndex, int start60, int64_t nextOutputPts, bool useInputTimestamp,
    RGYOpenCLQueue& queue, const std::vector<RGYOpenCLEvent>& waitEvents, RGYOpenCLEvent *event) {
    direct = KfmRffDirectOutput();
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    const auto *source = findSourceByIndexExact(sourceIndex);
    if (!prm || !output || !source || !source->frame || !source->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }

    auto copyWaitEvents = waitEvents;
    if (source->event() != nullptr) {
        copyWaitEvents.push_back(source->event);
    }
    auto sts = m_cl->copyFrame(output, &source->frame->frame, nullptr, queue, copyWaitEvents, event, RGYFrameCopyMode::FRAME, "kfm.rff_output");
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM RFF output frame: %s.\n"), get_err_mes(sts));
        return sts;
    }
    sts = planRffDirect24(direct, sourceIndex, start60, nextOutputPts, useInputTimestamp);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    sts = applyRffDirect24Properties(output, direct);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    writeFrameInfoDump("rff-direct", output, nullptr);
    return RGY_ERR_NONE;
}

void RGYFilterKfm::commitRffDirect24(const KfmRffDirectOutput& direct, int64_t nextOutputPts) {
    m_rffAnchorOutputPts = direct.anchorOutputPts;
    m_rffRunIndex = direct.runIndex;
    m_rffPrevSourceIndex = direct.sourceIndex;
    m_rffPrevInputPts = direct.inputPts;
    m_rffPrevFlags = direct.inputFlags;
    m_rffLastOutputPts = direct.outputPts;
    if (direct.inputPts >= 0) {
        m_switchPtsOffset = nextOutputPts - (direct.inputPts + direct.inputDuration);
    }
    m_hasLastSwitchTiming = false;
}

void RGYFilterKfm::attachSwitchFrameData(RGYFrameInfo *frame, const KfmSwitchTiming& timing, const RGYKFM::KFMResult *result) const {
    if (!frame) {
        return;
    }
    frame->dataList.erase(std::remove_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return data && data->dataType() == RGY_FRAME_DATA_KFM_SWITCH;
    }), frame->dataList.end());
    frame->dataList.push_back(std::make_shared<RGYFrameDataKfmSwitch>(
        timing.start60, timing.frame24Index, timing.baseType, timing.sourceStart, timing.numSourceFrames,
        timing.duration60, timing.duration120, result ? result->pattern : -1, result ? result->cost : 0.0f));
}

int RGYFilterKfm::telecine24FrameCount(bool drain) const {
    if (m_analyzerOutputResults.empty()) {
        return 0;
    }
    const int analyzedFrames = (int)m_analyzerOutputResults.size() * 4;
    const int totalFields = m_cachedSourceFrames * 2;
    // 出力済みフレームのsourceはtrim済みなので、先頭から再検査しない。
    int readyFrames = std::min(m_nextTelecine24Frame, analyzedFrames);
    for (int frame24Index = readyFrames; frame24Index < analyzedFrames; frame24Index++) {
        const auto& result = m_analyzerOutputResults[frame24Index / 4];
        RGYKFM::Frame24Info info;
        try {
            info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
        } catch (...) {
            break;
        }
        const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
        if (totalFields > 0 && firstField >= totalFields) {
            break;
        }
        if (drain) {
            readyFrames++;
            continue;
        }
        const int lastField = firstField + info.numFields - 1;
        const int firstSource = (firstField & ~1) >> 1;
        const int lastSource = std::max(firstSource, lastField >> 1);
        const auto *first = firstSource < 0 ? findSourceByIndex(firstSource) : findSourceByIndexExact(firstSource);
        const auto *last = lastSource < 0 ? findSourceByIndex(lastSource) : findSourceByIndexExact(lastSource);
        if (!first || !last) {
            break;
        }
        readyFrames++;
    }
    return readyFrames;
}

void RGYFilterKfm::invalidateStaticFlagCache() {
    m_staticFlagCacheValid = false;
    m_staticFlagCacheEvent = RGYOpenCLEvent();
}

RGY_ERR RGYFilterKfm::clearStaticFlag(RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    invalidateStaticFlagCache();
    if (!m_staticFlag || !m_programs[KFM_PROG_STATIC].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto planes = RGY_CSP_PLANES[m_staticFlag->frame.csp];
    RGYOpenCLEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto plane = getPlane(&m_staticFlag->frame, (RGY_PLANE)iplane);
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global(plane.width, plane.height);
        auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_zero").config(queue, local, global, waitHere, &planeEvent).launch(
            (cl_mem)plane.ptr[0], plane.pitch[0],
            plane.width, plane.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_zero (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::analyzeStaticFlag(int sourceIndex, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!m_staticFlag || !m_programs[KFM_PROG_STATIC].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto *cur = findSourceByIndex(sourceIndex);
    if (!cur || !cur->frame || !cur->frame->frame.ptr[0] || !cur->paddedFrame || !cur->paddedFrame->frame.ptr[0]) {
        return clearStaticFlag(queue, wait_events, event);
    }
    for (auto& frame : m_staticWorkFrames) {
        if (!frame
            || frame->frame.width != m_staticFlag->frame.width
            || frame->frame.height != m_staticFlag->frame.height
            || frame->frame.csp != m_staticFlag->frame.csp) {
            frame = m_cl->createFrameBuffer(m_staticFlag->frame);
            if (!frame) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM static work frame.\n"));
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
    }

    std::array<int, 3> cacheKey = { sourceIndex, 0, 0 };
    std::vector<RGYOpenCLEvent> sourceWaitEvents = wait_events;
    for (int offset = -3; offset <= 3; offset++) {
        const auto *src = findSourceByIndex(sourceIndex + offset);
        if (!src || !src->frame || !src->frame->frame.ptr[0]) {
            return clearStaticFlag(queue, wait_events, event);
        }
        if (offset == -3) {
            cacheKey[1] = src->sourceIndex;
        } else if (offset == 3) {
            cacheKey[2] = src->sourceIndex;
        }
        if (src->event() != nullptr) {
            sourceWaitEvents.push_back(src->event);
        }
    }
    if (m_staticFlagCacheValid && m_staticFlagCacheKey == cacheKey) {
        if (event) {
            *event = m_staticFlagCacheEvent;
        }
        return RGY_ERR_NONE;
    }
    // 以後の投入が途中で失敗しても、上書き途中のflagを再利用しない。
    invalidateStaticFlagCache();

    const auto planes = RGY_CSP_PLANES[m_staticFlag->frame.csp];
    if (RGY_CSP_BIT_DEPTH[m_staticFlag->frame.csp] <= 8 && planes == 3) {
        std::array<const KfmCachedSource *, 7> srcFrames = {};
        bool srcOk = true;
        for (int i = 0; i < 7; i++) {
            srcFrames[i] = findSourceByIndex(sourceIndex + i - 3);
            if (!srcFrames[i] || !srcFrames[i]->frame || !srcFrames[i]->frame->frame.ptr[0]) {
                srcOk = false;
                break;
            }
        }
        const auto flagY = getPlane(&m_staticFlag->frame, RGY_PLANE_Y);
        const auto flagU = getPlane(&m_staticFlag->frame, RGY_PLANE_U);
        const auto flagV = getPlane(&m_staticFlag->frame, RGY_PLANE_V);
        const auto workCombeY = getPlane(&m_staticWorkFrames[0]->frame, RGY_PLANE_Y);
        const auto workDiffY = getPlane(&m_staticWorkFrames[4]->frame, RGY_PLANE_Y);
        bool layoutOk = srcOk
            && flagY.width == flagU.width * 2 && flagY.height == flagU.height * 2
            && flagU.width == flagV.width && flagU.height == flagV.height
            && flagU.width >= 4 && (flagU.width & 3) == 0 && flagU.height >= 2
            && flagU.pitch[0] == flagV.pitch[0]
            && ((flagY.pitch[0] | workCombeY.pitch[0] | workDiffY.pitch[0]) & 7) == 0
            && (flagU.pitch[0] & 3) == 0;
        int srcPitchY = 0;
        int srcPitchUV = 0;
        std::array<cl_mem, 7> sY = {};
        std::array<cl_mem, 7> sU = {};
        std::array<cl_mem, 7> sV = {};
        if (layoutOk) {
            for (int i = 0; i < 7; i++) {
                const auto py = getPlane(&srcFrames[i]->frame->frame, RGY_PLANE_Y);
                const auto pu = getPlane(&srcFrames[i]->frame->frame, RGY_PLANE_U);
                const auto pv = getPlane(&srcFrames[i]->frame->frame, RGY_PLANE_V);
                if (i == 0) {
                    srcPitchY = py.pitch[0];
                    srcPitchUV = pu.pitch[0];
                }
                if (py.width != flagY.width || py.height != flagY.height
                    || pu.width != flagU.width || pu.height != flagU.height
                    || pv.width != flagV.width || pv.height != flagV.height
                    || py.pitch[0] != srcPitchY || pu.pitch[0] != srcPitchUV || pv.pitch[0] != srcPitchUV
                    || (srcPitchY & 7) != 0 || (srcPitchUV & 3) != 0) {
                    layoutOk = false;
                    break;
                }
                sY[i] = (cl_mem)py.ptr[0];
                sU[i] = (cl_mem)pu.ptr[0];
                sV[i] = (cl_mem)pv.ptr[0];
            }
        }
        if (layoutOk) {
            const int widthUV4 = flagU.width >> 2;
            const bool skipFlagV = m_stageDumpDir.empty();
            RGYWorkSize local(16, 16);
            RGYWorkSize global(widthUV4, divCeil(flagU.height, 14) * 16);
            RGYOpenCLEvent applyEvent;
            auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_static_all_420").config(
                queue, local, global, sourceWaitEvents, &applyEvent).launch(
                (cl_mem)flagY.ptr[0], flagY.pitch[0],
                (cl_mem)flagU.ptr[0], skipFlagV ? (cl_mem)nullptr : (cl_mem)flagV.ptr[0], flagU.pitch[0],
                sY[0], sY[1], sY[2], sY[3], sY[4], sY[5], sY[6], srcPitchY,
                sU[0], sU[1], sU[2], sU[3], sU[4], sU[5], sU[6],
                sV[0], sV[1], sV[2], sV[3], sV[4], sV[5], sV[6], srcPitchUV,
                widthUV4, flagU.height,
                1.0f / 30.0f, 1.0f / 15.0f);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_static_all_420: %s.\n"), get_err_mes(err));
                return err;
            }
            m_staticFlagCacheKey = cacheKey;
            m_staticFlagCacheEvent = applyEvent;
            m_staticFlagCacheValid = true;
            if (event && applyEvent() != nullptr) {
                *event = applyEvent;
            }
            return RGY_ERR_NONE;
        }
    }
    if (cur->paddedEvent() != nullptr) {
        sourceWaitEvents.push_back(cur->paddedEvent);
    }
    const auto runCalcCombe = [&](RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const std::vector<RGYOpenCLEvent>& waits, RGYOpenCLEvent *outEvent) -> RGY_ERR {
        RGYOpenCLEvent prevEvent;
        for (int iplane = 0; iplane < planes; iplane++) {
            const auto dst = getPlane(dstFrame, (RGY_PLANE)iplane);
            const auto src = getPlane(srcFrame, (RGY_PLANE)iplane);
            const int srcYOffset = (src.height - dst.height) >> 1;
            if (src.width != dst.width || src.height != dst.height + srcYOffset * 2 || srcYOffset < 2) {
                AddMessage(RGY_LOG_ERROR, _T("invalid KFM static padded source plane size (plane %d, dst %dx%d, src %dx%d, offset %d).\n"),
                    iplane, dst.width, dst.height, src.width, src.height, srcYOffset);
                return RGY_ERR_INVALID_PARAM;
            }
            const int width4 = dst.width >> 2;
            if (width4 <= 0 || (dst.width & 3) != 0) {
                return RGY_ERR_INVALID_PARAM;
            }
            const auto waitHere = (iplane == 0)
                ? waits
                : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
            RGYOpenCLEvent planeEvent;
            RGYWorkSize local(32, 8);
            RGYWorkSize global(width4, dst.height);
            auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_calc_combe").config(queue, local, global, waitHere, &planeEvent).launch(
                (cl_mem)dst.ptr[0], dst.pitch[0],
                (cl_mem)src.ptr[0], src.pitch[0],
                width4, dst.height, srcYOffset);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_calc_combe (plane %d): %s.\n"), iplane, get_err_mes(err));
                return err;
            }
            prevEvent = planeEvent;
        }
        if (outEvent && prevEvent() != nullptr) {
            *outEvent = prevEvent;
        }
        return RGY_ERR_NONE;
    };
    const auto runTemporalMinDiff3 = [&](RGYFrameInfo *dstFrame, int centerIndex, const std::vector<RGYOpenCLEvent>& waits, RGYOpenCLEvent *outEvent) -> RGY_ERR {
        std::array<const KfmCachedSource *, 7> src = {};
        for (int i = 0; i < (int)src.size(); i++) {
            src[i] = findSourceByIndex(centerIndex + i - 3);
            if (!src[i] || !src[i]->frame || !src[i]->frame->frame.ptr[0]) {
                return RGY_ERR_MORE_DATA;
            }
        }
        RGYOpenCLEvent prevEvent;
        for (int iplane = 0; iplane < planes; iplane++) {
            const auto dst = getPlane(dstFrame, (RGY_PLANE)iplane);
            const auto src0 = getPlane(&src[0]->frame->frame, (RGY_PLANE)iplane);
            const auto src1 = getPlane(&src[1]->frame->frame, (RGY_PLANE)iplane);
            const auto src2 = getPlane(&src[2]->frame->frame, (RGY_PLANE)iplane);
            const auto src3 = getPlane(&src[3]->frame->frame, (RGY_PLANE)iplane);
            const auto src4 = getPlane(&src[4]->frame->frame, (RGY_PLANE)iplane);
            const auto src5 = getPlane(&src[5]->frame->frame, (RGY_PLANE)iplane);
            const auto src6 = getPlane(&src[6]->frame->frame, (RGY_PLANE)iplane);
            const int width4 = dst.width >> 2;
            if (width4 <= 0 || (dst.width & 3) != 0
                || src0.width != dst.width || src1.width != dst.width || src2.width != dst.width
                || src3.width != dst.width || src4.width != dst.width || src5.width != dst.width || src6.width != dst.width
                || src0.height != dst.height || src1.height != dst.height || src2.height != dst.height
                || src3.height != dst.height || src4.height != dst.height || src5.height != dst.height || src6.height != dst.height) {
                AddMessage(RGY_LOG_ERROR, _T("invalid KFM temporal min-diff source plane size (plane %d).\n"), iplane);
                return RGY_ERR_INVALID_PARAM;
            }
            const auto waitHere = (iplane == 0)
                ? waits
                : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
            RGYOpenCLEvent planeEvent;
            RGYWorkSize local(32, 8);
            RGYWorkSize global(width4, dst.height);
            auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_temporal_min_diff5_3").config(queue, local, global, waitHere, &planeEvent).launch(
                (cl_mem)dst.ptr[0], dst.pitch[0],
                (cl_mem)src0.ptr[0],
                (cl_mem)src1.ptr[0],
                (cl_mem)src2.ptr[0],
                (cl_mem)src3.ptr[0],
                (cl_mem)src4.ptr[0],
                (cl_mem)src5.ptr[0],
                (cl_mem)src6.ptr[0],
                src0.pitch[0],
                width4, dst.height);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_temporal_min_diff5_3 (plane %d): %s.\n"), iplane, get_err_mes(err));
                return err;
            }
            prevEvent = planeEvent;
        }
        if (outEvent && prevEvent() != nullptr) {
            *outEvent = prevEvent;
        }
        return RGY_ERR_NONE;
    };
    const auto runMergeUV = [&](RGYFrameInfo *frame, const std::vector<RGYOpenCLEvent>& waits, RGYOpenCLEvent *outEvent) -> RGY_ERR {
        if (planes < 3) {
            if (outEvent && !waits.empty()) {
                *outEvent = waits.back();
            }
            return RGY_ERR_NONE;
        }
        const auto y = getPlane(frame, RGY_PLANE_Y);
        const auto u = getPlane(frame, RGY_PLANE_U);
        const auto v = getPlane(frame, RGY_PLANE_V);
        if (u.width != v.width || u.height != v.height || u.pitch[0] != v.pitch[0]
            || y.width != u.width * 2 || y.height != u.height * 2) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM static 4:2:0 plane layout (Y %dx%d, U %dx%d, V %dx%d).\n"),
                y.width, y.height, u.width, u.height, v.width, v.height);
            return RGY_ERR_INVALID_PARAM;
        }
        RGYOpenCLEvent mergeEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global(u.width, u.height);
        auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_merge_uv_coefs_420").config(queue, local, global, waits, &mergeEvent).launch(
            (cl_mem)y.ptr[0], y.pitch[0],
            (cl_mem)u.ptr[0], (cl_mem)v.ptr[0], u.pitch[0],
            u.width, u.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_merge_uv_coefs_420: %s.\n"), get_err_mes(err));
            return err;
        }
        if (outEvent && mergeEvent() != nullptr) {
            *outEvent = mergeEvent;
        }
        return RGY_ERR_NONE;
    };
    const auto runExtend = [&](RGYFrameInfo *dstFrame, const RGYFrameInfo *srcFrame, const std::vector<RGYOpenCLEvent>& waits, RGYOpenCLEvent *outEvent) -> RGY_ERR {
        const auto dst = getPlane(dstFrame, RGY_PLANE_Y);
        const auto src = getPlane(srcFrame, RGY_PLANE_Y);
        const int width4 = dst.width >> 2;
        RGYOpenCLEvent extendEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global(width4, dst.height);
        auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_extend_coefs").config(queue, local, global, waits, &extendEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)src.ptr[0], src.pitch[0],
            width4, dst.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_extend_coefs: %s.\n"), get_err_mes(err));
            return err;
        }
        if (outEvent && extendEvent() != nullptr) {
            *outEvent = extendEvent;
        }
        return RGY_ERR_NONE;
    };

    RGYOpenCLEvent combEvent;
    auto sts = runCalcCombe(&m_staticWorkFrames[0]->frame, &cur->paddedFrame->frame, sourceWaitEvents, &combEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    std::vector<RGYOpenCLEvent> phaseWait = (combEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ combEvent } : std::vector<RGYOpenCLEvent>();
    RGYOpenCLEvent mergeUvEvent;
    sts = runMergeUV(&m_staticWorkFrames[0]->frame, phaseWait, &mergeUvEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    phaseWait = (mergeUvEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ mergeUvEvent } : phaseWait;
    RGYOpenCLEvent flagcEvent;
    sts = runExtend(&m_staticFlag->frame, &m_staticWorkFrames[0]->frame, phaseWait, &flagcEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    RGYOpenCLEvent prevEvent;
    sts = runTemporalMinDiff3(&m_staticWorkFrames[4]->frame, sourceIndex, sourceWaitEvents, &prevEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    phaseWait = (prevEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>();
    RGYOpenCLEvent temporalMergeUvEvent;
    sts = runMergeUV(&m_staticWorkFrames[4]->frame, phaseWait, &temporalMergeUvEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    phaseWait = (temporalMergeUvEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ temporalMergeUvEvent } : phaseWait;
    RGYOpenCLEvent flagdEvent;
    sts = runExtend(&m_staticWorkFrames[0]->frame, &m_staticWorkFrames[4]->frame, phaseWait, &flagdEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    const auto flagcY = getPlane(&m_staticFlag->frame, RGY_PLANE_Y);
    const auto flagdY = getPlane(&m_staticWorkFrames[0]->frame, RGY_PLANE_Y);
    std::vector<RGYOpenCLEvent> andWaitEvents;
    if (flagcEvent() != nullptr) {
        andWaitEvents.push_back(flagcEvent);
    }
    if (flagdEvent() != nullptr) {
        andWaitEvents.push_back(flagdEvent);
    }
    RGYOpenCLEvent andEvent;
    RGYWorkSize local(32, 8);
    RGYWorkSize global(flagcY.width >> 2, flagcY.height);
    auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_and_coefs").config(queue, local, global, andWaitEvents, &andEvent).launch(
        (cl_mem)flagcY.ptr[0], flagcY.pitch[0],
        (cl_mem)flagdY.ptr[0], flagdY.pitch[0],
        flagcY.width >> 2, flagcY.height,
        1.0f / 30.0f, 1.0f / 15.0f);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_and_coefs: %s.\n"), get_err_mes(err));
        return err;
    }

    if (planes >= 3) {
        const auto flagU = getPlane(&m_staticFlag->frame, RGY_PLANE_U);
        const auto flagV = getPlane(&m_staticFlag->frame, RGY_PLANE_V);
        RGYOpenCLEvent applyEvent;
        RGYWorkSize uvGlobal((flagU.width + 1) >> 1, flagU.height);
        err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_apply_uv_coefs_420").config(queue, local, uvGlobal,
            (andEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ andEvent } : std::vector<RGYOpenCLEvent>(), &applyEvent).launch(
            (cl_mem)flagcY.ptr[0], flagcY.pitch[0],
            (cl_mem)flagU.ptr[0], (cl_mem)flagV.ptr[0], flagU.pitch[0],
            flagU.width, flagU.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_apply_uv_coefs_420: %s.\n"), get_err_mes(err));
            return err;
        }
        m_staticFlagCacheKey = cacheKey;
        m_staticFlagCacheEvent = applyEvent;
        m_staticFlagCacheValid = true;
        if (event && applyEvent() != nullptr) {
            *event = applyEvent;
        }
        return RGY_ERR_NONE;
    }
    m_staticFlagCacheKey = cacheKey;
    m_staticFlagCacheEvent = andEvent;
    m_staticFlagCacheValid = true;
    if (event && andEvent() != nullptr) {
        *event = andEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::mergeStatic(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint60Frame, const RGYFrameInfo *pSourceFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !pDeint60Frame || !pSourceFrame || !m_staticFlag || !m_programs[KFM_PROG_STATIC].get()) {
        return RGY_ERR_INVALID_CALL;
    }

    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    if (RGY_CSP_BIT_DEPTH[pOutputFrame->csp] <= 8 && planes == 3) {
        const auto dstY = getPlane(pOutputFrame, RGY_PLANE_Y);
        const auto dstU = getPlane(pOutputFrame, RGY_PLANE_U);
        const auto dstV = getPlane(pOutputFrame, RGY_PLANE_V);
        const auto s60Y = getPlane(pDeint60Frame, RGY_PLANE_Y);
        const auto s60U = getPlane(pDeint60Frame, RGY_PLANE_U);
        const auto s60V = getPlane(pDeint60Frame, RGY_PLANE_V);
        const auto s30Y = getPlane(pSourceFrame, RGY_PLANE_Y);
        const auto s30U = getPlane(pSourceFrame, RGY_PLANE_U);
        const auto s30V = getPlane(pSourceFrame, RGY_PLANE_V);
        const auto flgY = getPlane(&m_staticFlag->frame, RGY_PLANE_Y);
        const auto flgU = getPlane(&m_staticFlag->frame, RGY_PLANE_U);
        const bool canMerge420 = dstY.width == dstU.width * 2 && dstY.height == dstU.height * 2
            && dstU.width == dstV.width && dstU.height == dstV.height
            && dstU.width >= 16 && (dstU.width & 15) == 0
            && dstU.pitch[0] == dstV.pitch[0]
            && s60U.pitch[0] == s60V.pitch[0]
            && s30U.pitch[0] == s30V.pitch[0]
            && ((dstY.pitch[0] | dstU.pitch[0] | s60Y.pitch[0] | s60U.pitch[0]
                | s30Y.pitch[0] | s30U.pitch[0] | flgY.pitch[0] | flgU.pitch[0]) & 15) == 0;
        if (canMerge420) {
            const int widthY16 = dstY.width >> 4;
            RGYWorkSize local(32, 8);
            RGYWorkSize global(widthY16, dstY.height + dstU.height);
            RGYOpenCLEvent mergeEvent;
            auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_merge_static_420").config(
                queue, local, global, wait_events, &mergeEvent).launch(
                (cl_mem)dstY.ptr[0], (cl_mem)dstU.ptr[0], (cl_mem)dstV.ptr[0],
                dstY.pitch[0], dstU.pitch[0],
                (cl_mem)s60Y.ptr[0], (cl_mem)s60U.ptr[0], (cl_mem)s60V.ptr[0],
                s60Y.pitch[0], s60U.pitch[0],
                (cl_mem)s30Y.ptr[0], (cl_mem)s30U.ptr[0], (cl_mem)s30V.ptr[0],
                s30Y.pitch[0], s30U.pitch[0],
                (cl_mem)flgY.ptr[0], (cl_mem)flgU.ptr[0],
                flgY.pitch[0], flgU.pitch[0],
                widthY16, dstY.height);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_merge_static_420: %s.\n"), get_err_mes(err));
                return err;
            }
            if (event && mergeEvent() != nullptr) {
                *event = mergeEvent;
            }
            copyFramePropWithoutRes(pOutputFrame, pDeint60Frame);
            pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
            pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
            return RGY_ERR_NONE;
        }
    }
    RGYOpenCLEvent prevEvent;
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto src60 = getPlane(pDeint60Frame, (RGY_PLANE)iplane);
        const auto src30 = getPlane(pSourceFrame, (RGY_PLANE)iplane);
        // 4:2:0融合経路でflagV書込を省略した場合も安全に動くよう、Vプレーンは同値のflagUを参照する。
        const auto flagPlane = (iplane == (int)RGY_PLANE_V && RGY_CSP_BIT_DEPTH[pOutputFrame->csp] <= 8 && planes == 3)
            ? RGY_PLANE_U : (RGY_PLANE)iplane;
        const auto flag = getPlane(&m_staticFlag->frame, flagPlane);
        const int width4 = dst.width >> 2;
        if (width4 <= 0 || (dst.width & 3) != 0) {
            AddMessage(RGY_LOG_ERROR, _T("KFM mode=60 requires plane width to be multiple of 4 (plane %d, width %d).\n"), iplane, dst.width);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global(width4, dst.height);
        auto err = m_programs[KFM_PROG_STATIC].get()->kernel("kernel_kfm_merge_static").config(queue, local, global, waitHere, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)src60.ptr[0],
            (cl_mem)src30.ptr[0], src30.pitch[0],
            (cl_mem)flag.ptr[0], flag.pitch[0],
            width4, dst.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_merge_static (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pDeint60Frame);
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderTelecine24(RGYFrameInfo *pOutputFrame, int frame24Index, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !m_analyzer || !m_programs[KFM_PROG_RENDER].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    if (frame24Index < 0 || m_analyzerOutputResults.empty()
        || (!drain && frame24Index / 4 >= (int)m_analyzerOutputResults.size())
        || (drain && frame24Index / 4 > (int)m_analyzerOutputResults.size())) {
        return RGY_ERR_MORE_DATA;
    }
    const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
    RGYKFM::Frame24Info info;
    try {
        info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p frame %d: %s.\n"), frame24Index, char_to_tstring(e.what()).c_str());
        return RGY_ERR_INVALID_CALL;
    }
    const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
    const int firstSource = (firstField & ~1) >> 1;
    const int paritySourceIndex = (frame24Index / 4) * 5;
    const auto *paritySource = (drain || paritySourceIndex < 0) ? findSourceByIndex(paritySourceIndex) : findSourceByIndexExact(paritySourceIndex);
    if (!paritySource || !paritySource->frame || !paritySource->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }
    std::array<const KfmCachedSource *, 3> src = {};
    for (int i = 0; i < (int)src.size(); i++) {
        const int sourceIndex = firstSource + i;
        src[i] = (drain || sourceIndex < 0) ? findSourceByIndex(sourceIndex) : findSourceByIndexExact(sourceIndex);
        if (!src[i] || !src[i]->paddedFrame || !src[i]->paddedFrame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }

    std::vector<RGYOpenCLEvent> sourceWaitEvents = wait_events;
    for (const auto *s : src) {
        if (s->paddedEvent() != nullptr) {
            sourceWaitEvents.push_back(s->paddedEvent);
        }
    }

    RGYOpenCLEvent prevEvent;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto src0 = getPlane(&src[0]->paddedFrame->frame, (RGY_PLANE)iplane);
        const auto src1 = getPlane(&src[1]->paddedFrame->frame, (RGY_PLANE)iplane);
        const auto src2 = getPlane(&src[2]->paddedFrame->frame, (RGY_PLANE)iplane);
        const int srcYOffset = (src0.height - dst.height) >> 1;
        if (src0.width != dst.width || src1.width != dst.width || src2.width != dst.width
            || src0.height != src1.height || src0.height != src2.height
            || src0.height != dst.height + srcYOffset * 2 || srcYOffset < 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM 24p padded source plane size (plane %d, dst %dx%d, src %dx%d/%dx%d/%dx%d, offset %d).\n"),
                iplane, dst.width, dst.height, src0.width, src0.height, src1.width, src1.height, src2.width, src2.height, srcYOffset);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? sourceWaitEvents
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global((dst.width + 3) / 4, dst.height);
        auto err = m_programs[KFM_PROG_RENDER].get()->kernel("kernel_kfm_telecine_weave").config(queue, local, global, waitHere, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)src0.ptr[0], src0.pitch[0],
            (cl_mem)src1.ptr[0], src1.pitch[0],
            (cl_mem)src2.ptr[0], src2.pitch[0],
            dst.width, dst.height,
            srcYOffset,
            firstField, info.numFields, kfmFrameParity(&paritySource->frame->frame));
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_telecine_weave (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, &src[0]->frame->frame);
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    const auto sourceDuration = sourceFrameDuration(src[0]);
    pOutputFrame->duration = std::max<int64_t>(1, (sourceDuration * 5 + 2) / 4);
    if (m_nextTelecine24Frame == frame24Index) {
        pOutputFrame->timestamp = m_nextTelecine24Pts;
    }
    KfmSwitchTiming timing;
    timing.start60 = firstField;
    timing.start120 = firstField * 2;
    timing.sourceIndex = src[0]->sourceIndex;
    timing.frame24Index = frame24Index;
    timing.baseType = KFM_FRAME_24;
    timing.sourceStart = firstSource;
    timing.numSourceFrames = 3;
    const int totalFields = m_cachedSourceFrames * 2;
    const int availableFields = (totalFields > firstField) ? std::min(info.numFields, totalFields - firstField) : info.numFields;
    timing.duration60 = std::max(1, availableFields);
    timing.duration120 = timing.duration60 * 2;
    timing.isFrame24 = true;
    timing.isFrame60 = false;
    attachSwitchFrameData(pOutputFrame, timing, &result);
    writeFrameInfoDump("deint24", pOutputFrame, &result);
    const auto dumpSts = dumpStageFrame("deint24", pOutputFrame, frame24Index, queue,
        (prevEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderTelecine24AndRemoveCombe(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pTelecineSuperFrame, int frame24Index, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event, bool *usedFused) {
    if (usedFused) {
        *usedFused = false;
    }
    if (!pOutputFrame || !pTelecineSuperFrame || !m_analyzer || !m_programs[KFM_PROG_RENDER].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    if (stageDumpRequested(frame24Index)
        || RGY_CSP_BIT_DEPTH[pOutputFrame->csp] > 8
        || RGY_CSP_PLANES[pOutputFrame->csp] != 3) {
        return RGY_ERR_NONE;
    }
    if (frame24Index < 0 || m_analyzerOutputResults.empty()
        || (!drain && frame24Index / 4 >= (int)m_analyzerOutputResults.size())
        || (drain && frame24Index / 4 > (int)m_analyzerOutputResults.size())) {
        return RGY_ERR_MORE_DATA;
    }
    const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
    RGYKFM::Frame24Info info;
    try {
        info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p frame %d: %s.\n"), frame24Index, char_to_tstring(e.what()).c_str());
        return RGY_ERR_INVALID_CALL;
    }
    if (info.numFields <= 0 || info.numFields > 6) {
        return RGY_ERR_NONE;
    }
    const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
    const int fieldBase = firstField & ~1;
    const int firstSource = kfmFloorDiv2(fieldBase);
    const int lastField = firstField + info.numFields - 1;
    const int lastSourceOffset = std::max(0, ((lastField & ~1) - fieldBase) >> 1);
    const auto *paritySource = findSourceByIndex(firstSource);
    if (!paritySource || !paritySource->frame || !paritySource->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }
    std::array<const KfmCachedSource *, 3> src = {};
    for (int i = 0; i < (int)src.size(); i++) {
        const int sourceIndex = firstSource + std::min(i, lastSourceOffset);
        src[i] = findSourceByIndex(sourceIndex);
        if (!src[i] || !src[i]->paddedFrame || !src[i]->paddedFrame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }

    const auto dstY = getPlane(pOutputFrame, RGY_PLANE_Y);
    const auto dstU = getPlane(pOutputFrame, RGY_PLANE_U);
    const auto dstV = getPlane(pOutputFrame, RGY_PLANE_V);
    const auto cmbY = getPlane(pTelecineSuperFrame, RGY_PLANE_Y);
    const auto cmbU = getPlane(pTelecineSuperFrame, RGY_PLANE_U);
    const auto cmbV = getPlane(pTelecineSuperFrame, RGY_PLANE_V);
    const auto s0Y = getPlane(&src[0]->paddedFrame->frame, RGY_PLANE_Y);
    const auto s0U = getPlane(&src[0]->paddedFrame->frame, RGY_PLANE_U);
    const auto s0V = getPlane(&src[0]->paddedFrame->frame, RGY_PLANE_V);
    const auto s1Y = getPlane(&src[1]->paddedFrame->frame, RGY_PLANE_Y);
    const auto s1U = getPlane(&src[1]->paddedFrame->frame, RGY_PLANE_U);
    const auto s1V = getPlane(&src[1]->paddedFrame->frame, RGY_PLANE_V);
    const auto s2Y = getPlane(&src[2]->paddedFrame->frame, RGY_PLANE_Y);
    const auto s2U = getPlane(&src[2]->paddedFrame->frame, RGY_PLANE_U);
    const auto s2V = getPlane(&src[2]->paddedFrame->frame, RGY_PLANE_V);
    const int srcYOffsetY = (s0Y.height - dstY.height) >> 1;
    const int srcYOffsetUV = (s0U.height - dstU.height) >> 1;
    const bool canFuse = dstY.width == dstU.width * 2 && dstY.height == dstU.height * 2
        && dstU.width == dstV.width && dstU.height == dstV.height
        && dstU.width >= 16 && (dstU.width & 15) == 0
        && dstU.pitch[0] == dstV.pitch[0]
        && cmbU.pitch[0] == cmbV.pitch[0]
        && s0Y.width == dstY.width && s1Y.width == dstY.width && s2Y.width == dstY.width
        && s0U.width == dstU.width && s1U.width == dstU.width && s2U.width == dstU.width
        && s0V.width == dstV.width && s1V.width == dstV.width && s2V.width == dstV.width
        && s0Y.height == s1Y.height && s0Y.height == s2Y.height && s0Y.height == dstY.height + srcYOffsetY * 2 && srcYOffsetY >= 1
        && s0U.height == s1U.height && s0U.height == s2U.height && s0U.height == dstU.height + srcYOffsetUV * 2 && srcYOffsetUV >= 1
        && s0V.height == s1V.height && s0V.height == s2V.height && s0V.height == dstV.height + srcYOffsetUV * 2
        && s0Y.pitch[0] == s1Y.pitch[0] && s0Y.pitch[0] == s2Y.pitch[0]
        && s0U.pitch[0] == s1U.pitch[0] && s0U.pitch[0] == s2U.pitch[0]
        && s0U.pitch[0] == s0V.pitch[0] && s1U.pitch[0] == s1V.pitch[0] && s2U.pitch[0] == s2V.pitch[0]
        && ((dstY.pitch[0] | dstU.pitch[0] | s0Y.pitch[0] | s0U.pitch[0]) & 15) == 0;
    if (!canFuse) {
        return RGY_ERR_NONE;
    }

    std::vector<RGYOpenCLEvent> sourceWaitEvents = wait_events;
    for (const auto *s : src) {
        if (s->paddedEvent() != nullptr) {
            sourceWaitEvents.push_back(s->paddedEvent);
        }
    }

    const int widthY16 = dstY.width >> 4;
    RGYWorkSize local(32, 8);
    RGYWorkSize global(widthY16, dstY.height + dstU.height);
    RGYOpenCLEvent fusedEvent;
    auto err = m_programs[KFM_PROG_RENDER].get()->kernel("kernel_kfm_telecine_weave_remove_combe_420")
        .config(queue, local, global, sourceWaitEvents, &fusedEvent).launch(
            (cl_mem)dstY.ptr[0], (cl_mem)dstU.ptr[0], (cl_mem)dstV.ptr[0],
            dstY.pitch[0], dstU.pitch[0],
            (cl_mem)cmbY.ptr[0], (cl_mem)cmbU.ptr[0], (cl_mem)cmbV.ptr[0],
            cmbY.pitch[0], cmbU.pitch[0],
            (cl_mem)s0Y.ptr[0], (cl_mem)s0U.ptr[0], (cl_mem)s0V.ptr[0],
            (cl_mem)s1Y.ptr[0], (cl_mem)s1U.ptr[0], (cl_mem)s1V.ptr[0],
            (cl_mem)s2Y.ptr[0], (cl_mem)s2U.ptr[0], (cl_mem)s2V.ptr[0],
            s0Y.pitch[0], s0U.pitch[0],
            widthY16, dstY.height,
            srcYOffsetY, srcYOffsetUV,
            KFM_REMOVE_COMBE_THRESH_Y, KFM_REMOVE_COMBE_THRESH_C,
            firstField, info.numFields, kfmFrameParity(&paritySource->frame->frame));
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_telecine_weave_remove_combe_420: %s.\n"), get_err_mes(err));
        return err;
    }
    if (event && fusedEvent() != nullptr) {
        *event = fusedEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, &src[0]->frame->frame);
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    const auto sourceDuration = sourceFrameDuration(src[0]);
    pOutputFrame->duration = std::max<int64_t>(1, (sourceDuration * 5 + 2) / 4);
    if (m_nextTelecine24Frame == frame24Index) {
        pOutputFrame->timestamp = m_nextTelecine24Pts;
    }
    KfmSwitchTiming timing;
    timing.start60 = firstField;
    timing.start120 = firstField * 2;
    timing.sourceIndex = src[0]->sourceIndex;
    timing.frame24Index = frame24Index;
    timing.baseType = KFM_FRAME_24;
    timing.sourceStart = firstSource;
    timing.numSourceFrames = 3;
    const int totalFields = m_cachedSourceFrames * 2;
    const int availableFields = (totalFields > firstField) ? std::min(info.numFields, totalFields - firstField) : info.numFields;
    timing.duration60 = std::max(1, availableFields);
    timing.duration120 = timing.duration60 * 2;
    timing.isFrame24 = true;
    timing.isFrame60 = false;
    attachSwitchFrameData(pOutputFrame, timing, &result);
    writeFrameInfoDump("deint24", pOutputFrame, &result);
    writeFrameInfoDump("remove-combe", pOutputFrame);
    if (usedFused) {
        *usedFused = true;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderDoubleWeaveFrame(RGYFrameInfo *pOutputFrame, int firstField, int fieldCount, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !m_programs[KFM_PROG_RENDER].get() || firstField < 0 || fieldCount <= 0 || fieldCount > 6) {
        return RGY_ERR_INVALID_CALL;
    }

    const int fieldBase = firstField & ~1;
    const int firstSource = fieldBase >> 1;
    const int lastField = firstField + fieldCount - 1;
    const int lastSourceOffset = std::max(0, ((lastField & ~1) - fieldBase) >> 1);

    auto sourceAt = [this, drain](const int sourceIndex) -> const KfmCachedSource * {
        return drain ? findSourceByIndex(sourceIndex) : findSourceByIndexExact(sourceIndex);
    };

    std::array<const KfmCachedSource *, 3> src = {};
    for (int i = 0; i < (int)src.size(); i++) {
        const int sourceIndex = firstSource + std::min(i, lastSourceOffset);
        src[i] = sourceAt(sourceIndex);
        if (!src[i] || !src[i]->paddedFrame || !src[i]->paddedFrame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }

    std::vector<RGYOpenCLEvent> sourceWaitEvents = wait_events;
    for (const auto *s : src) {
        if (s->paddedEvent() != nullptr) {
            sourceWaitEvents.push_back(s->paddedEvent);
        }
    }

    RGYOpenCLEvent prevEvent;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto src0 = getPlane(&src[0]->paddedFrame->frame, (RGY_PLANE)iplane);
        const auto src1 = getPlane(&src[1]->paddedFrame->frame, (RGY_PLANE)iplane);
        const auto src2 = getPlane(&src[2]->paddedFrame->frame, (RGY_PLANE)iplane);
        const int srcYOffset = (src0.height - dst.height) >> 1;
        if (src0.width != dst.width || src1.width != dst.width || src2.width != dst.width
            || src0.height != src1.height || src0.height != src2.height
            || src0.height != dst.height + srcYOffset * 2 || srcYOffset < 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM UCF24 DoubleWeave padded source plane size (plane %d, dst %dx%d, src %dx%d/%dx%d/%dx%d, offset %d).\n"),
                iplane, dst.width, dst.height, src0.width, src0.height, src1.width, src1.height, src2.width, src2.height, srcYOffset);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? sourceWaitEvents
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global((dst.width + 3) / 4, dst.height);
        auto err = m_programs[KFM_PROG_RENDER].get()->kernel("kernel_kfm_telecine_weave").config(queue, local, global, waitHere, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)src0.ptr[0], src0.pitch[0],
            (cl_mem)src1.ptr[0], src1.pitch[0],
            (cl_mem)src2.ptr[0], src2.pitch[0],
            dst.width, dst.height,
            srcYOffset,
            firstField, fieldCount, kfmFrameParity(&src[0]->frame->frame));
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_telecine_weave (UCF24 DoubleWeave, plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, &src[0]->frame->frame);
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    KfmSwitchTiming timing;
    timing.start60 = firstField;
    timing.start120 = firstField * 2;
    timing.sourceIndex = firstSource;
    timing.frame24Index = firstField;
    timing.baseType = KFM_FRAME_UCF;
    timing.sourceStart = firstSource;
    timing.numSourceFrames = lastSourceOffset + 1;
    timing.duration60 = fieldCount;
    timing.duration120 = fieldCount * 2;
    timing.isFrame24 = false;
    timing.isFrame60 = false;
    attachSwitchFrameData(pOutputFrame, timing, nullptr);
    writeFrameInfoDump("ucf24-dweave", pOutputFrame);
    const auto dumpSts = dumpStageFrame("ucf24-dweave", pOutputFrame, firstField, queue,
        (prevEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderCleanSuperFields(RGYFrameInfo *pOutputFrame, int firstSuperField, int lastSuperField, int propSourceIndex, int outputFrameId, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !m_programs[KFM_PROG_ANALYZE].get() || !m_programs[KFM_PROG_RENDER].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    if (firstSuperField > lastSuperField) {
        return RGY_ERR_INVALID_PARAM;
    }

    const bool interleavedUV = kfmCspHasInterleavedUV(pOutputFrame->csp);
    const int targetPlanes = (RGY_CSP_PLANES[pOutputFrame->csp] >= 3) ? 3 : (interleavedUV ? 3 : 1);
    const cl_uchar zero = 0;
    RGYOpenCLEvent prevEvent;

    auto sourceAt = [this, drain](const int sourceIndex) -> const KfmCachedSource * {
        return (drain || sourceIndex < 0) ? findSourceByIndex(sourceIndex) : findSourceByIndexExact(sourceIndex);
    };

    auto renderRawSuper = [&](const int bufIndex, const int sourceIndex, const RGY_PLANE plane, const int pixelStep, const int pixelOffset,
                              const int rawPitch, const int gridWidth, const int gridHeight,
                              const std::vector<RGYOpenCLEvent>& baseWaitEvents, RGYOpenCLEvent *rawEvent) -> RGY_ERR {
        const auto *src0 = sourceAt(sourceIndex);
        const auto *src1 = sourceAt(sourceIndex + 1);
        if (!src0 || !src0->frame || !src0->frame->frame.ptr[0]
            || !src1 || !src1->frame || !src1->frame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
        const auto src0Plane = getPlane(&src0->frame->frame, plane);
        const auto src1Plane = getPlane(&src1->frame->frame, plane);
        if (!src0Plane.ptr[0] || !src1Plane.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
        if (src0Plane.width != src1Plane.width || src0Plane.height != src1Plane.height) {
            return RGY_ERR_INVALID_CALL;
        }
        const int srcLogicalWidth = src0Plane.width / pixelStep;
        const int srcGridWidth = srcLogicalWidth >> 2;
        const int srcGridHeight = src0Plane.height >> 2;
        if (srcLogicalWidth <= 0 || (srcLogicalWidth & 3) != 0 || srcGridWidth != gridWidth || srcGridHeight != gridHeight) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM telecine-super raw source size (source %d, plane %d, logical %dx%d, grid %dx%d, expected %dx%d).\n"),
                sourceIndex, (int)plane, srcLogicalWidth, src0Plane.height, srcGridWidth, srcGridHeight, gridWidth, gridHeight);
            return RGY_ERR_INVALID_PARAM;
        }

        const size_t rawBytes = (size_t)rawPitch * gridHeight * 2;
        if (!m_telecineSuperRaw[bufIndex] || m_telecineSuperRaw[bufIndex]->size() < rawBytes) {
            m_telecineSuperRaw[bufIndex] = m_cl->createBuffer(rawBytes, CL_MEM_READ_WRITE);
            if (!m_telecineSuperRaw[bufIndex]) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM telecine-super raw buffer %d.\n"), bufIndex);
                return RGY_ERR_MEMORY_ALLOC;
            }
        }

        std::vector<RGYOpenCLEvent> clearWaitEvents = baseWaitEvents;
        if (src0->event() != nullptr) {
            clearWaitEvents.push_back(src0->event);
        }
        if (src1->event() != nullptr) {
            clearWaitEvents.push_back(src1->event);
        }

        RGYOpenCLEvent clearEvent;
        auto sts = m_cl->setBuf(&zero, sizeof(zero), rawBytes, m_telecineSuperRaw[bufIndex].get(), queue, clearWaitEvents, &clearEvent);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to clear KFM telecine-super raw buffer %d: %s.\n"), bufIndex, get_err_mes(sts));
            return sts;
        }

        RGYWorkSize local(32, 8);
        RGYWorkSize global(gridWidth, gridHeight);
        sts = m_programs[KFM_PROG_ANALYZE].get()->kernel("kernel_kfm_analyze").config(queue, local, global, { clearEvent }, rawEvent).launch(
            (cl_mem)m_telecineSuperRaw[bufIndex]->mem(), rawPitch,
            (cl_mem)src0Plane.ptr[0],
            (cl_mem)src1Plane.ptr[0], src0Plane.pitch[0],
            gridWidth, gridHeight, kfmFrameParity(&src0->frame->frame),
            pixelStep, pixelOffset);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_analyze (telecine-super raw, source %d): %s.\n"), sourceIndex, get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    };

    auto getSuperSourcePlanes = [&](const int sourceIndex, const RGY_PLANE plane, const int pixelStep,
                                    const int gridWidth, const int gridHeight,
                                    RGYFrameInfo *src0Plane, RGYFrameInfo *src1Plane,
                                    const KfmCachedSource **src0, const KfmCachedSource **src1) -> RGY_ERR {
        *src0 = sourceAt(sourceIndex);
        *src1 = sourceAt(sourceIndex + 1);
        if (!*src0 || !(*src0)->frame || !(*src0)->frame->frame.ptr[0]
            || !*src1 || !(*src1)->frame || !(*src1)->frame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
        *src0Plane = getPlane(&(*src0)->frame->frame, plane);
        *src1Plane = getPlane(&(*src1)->frame->frame, plane);
        if (!src0Plane->ptr[0] || !src1Plane->ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
        if (src0Plane->width != src1Plane->width || src0Plane->height != src1Plane->height) {
            return RGY_ERR_INVALID_CALL;
        }
        const int srcLogicalWidth = src0Plane->width / pixelStep;
        const int srcGridWidth = srcLogicalWidth >> 2;
        const int srcGridHeight = src0Plane->height >> 2;
        if (srcLogicalWidth <= 0 || (srcLogicalWidth & 3) != 0 || srcGridWidth != gridWidth || srcGridHeight != gridHeight) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM telecine-super source size (source %d, plane %d, logical %dx%d, grid %dx%d, expected %dx%d).\n"),
                sourceIndex, (int)plane, srcLogicalWidth, src0Plane->height, srcGridWidth, srcGridHeight, gridWidth, gridHeight);
            return RGY_ERR_INVALID_PARAM;
        }
        return RGY_ERR_NONE;
    };

    auto renderCleanSuperFused = [&](const int prevSourceIndex, const int curSourceIndex, const RGY_PLANE plane, const int pixelStep, const int pixelOffset,
                                     const RGYFrameInfo& dst, const int widthPairs, const int logicalHeight, const int field,
                                     const int cleanThresh, const int maxMode,
                                     const int dstStep, const int dstOffset,
                                     const std::vector<RGYOpenCLEvent>& baseWaitEvents, RGYOpenCLEvent *cleanEvent) -> RGY_ERR {
        RGYFrameInfo prevSrc0Plane, prevSrc1Plane, curSrc0Plane, curSrc1Plane;
        const KfmCachedSource *prevSrc0 = nullptr, *prevSrc1 = nullptr, *curSrc0 = nullptr, *curSrc1 = nullptr;
        auto sts = getSuperSourcePlanes(prevSourceIndex, plane, pixelStep, widthPairs, logicalHeight,
            &prevSrc0Plane, &prevSrc1Plane, &prevSrc0, &prevSrc1);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = getSuperSourcePlanes(curSourceIndex, plane, pixelStep, widthPairs, logicalHeight,
            &curSrc0Plane, &curSrc1Plane, &curSrc0, &curSrc1);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }

        std::vector<RGYOpenCLEvent> cleanWaitEvents = baseWaitEvents;
        for (const auto *src : { prevSrc0, prevSrc1, curSrc0, curSrc1 }) {
            if (src && src->event() != nullptr) {
                cleanWaitEvents.push_back(src->event);
            }
        }

        RGYWorkSize cleanLocal(32, 8);
        RGYWorkSize cleanGlobal(widthPairs, logicalHeight);
        sts = m_programs[KFM_PROG_RENDER].get()->kernel("kernel_kfm_clean_super_direct_max").config(queue, cleanLocal, cleanGlobal, cleanWaitEvents, cleanEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)prevSrc0Plane.ptr[0],
            (cl_mem)prevSrc1Plane.ptr[0], prevSrc0Plane.pitch[0], kfmFrameParity(&prevSrc0->frame->frame),
            (cl_mem)curSrc0Plane.ptr[0],
            (cl_mem)curSrc1Plane.ptr[0], curSrc0Plane.pitch[0], kfmFrameParity(&curSrc0->frame->frame),
            widthPairs, logicalHeight,
            field & 1,
            cleanThresh,
            maxMode,
            dstStep, dstOffset,
            pixelStep, pixelOffset);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_clean_super_direct_max (field %d, plane %d): %s.\n"), field, (int)plane, get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    };

    const bool useFusedCleanSuper = kfmUseFusedCleanSuper();

    // 1～2フィールドの全入力が保存済みなら、3プレーンの合成を1回で済ませる。
    const auto cached = [&](int field) -> const KfmSourceSlot * {
        const int index = kfmFloorDiv2(field);
        const auto *cur = sourceAt(index);
        if (!cur || !cur->slot || !cur->slot->cleanReady() || cur->sourceIndex != index
            || cur->frame->frame.width != pOutputFrame->width * 2 || cur->frame->frame.height != pOutputFrame->height * 4) return nullptr;
        const auto *prev = sourceAt(index - 1);
        const auto *next = sourceAt(index + 1);
        return (prev && prev->sourceIndex == index - 1 && next && next->sourceIndex == index + 1) ? cur->slot.get() : nullptr;
    };
    const auto *first = useFusedCleanSuper && pOutputFrame->csp == RGY_CSP_YV12 && lastSuperField - firstSuperField <= 1
        ? cached(firstSuperField) : nullptr;
    const auto *last = first && firstSuperField != lastSuperField ? cached(lastSuperField) : first;
    if (first && last) {
        auto waits = wait_events;
        waits.push_back(first->cleanReady);
        if (first != last) waits.push_back(last->cleanReady);
        const auto dy = getPlane(pOutputFrame, RGY_PLANE_Y);
        const auto du = getPlane(pOutputFrame, RGY_PLANE_U);
        const auto dv = getPlane(pOutputFrame, RGY_PLANE_V);
        const cl_mem second = firstSuperField == lastSuperField ? nullptr : last->clean->mem();
        auto sts = m_programs[KFM_PROG_RENDER].get()->kernel("kernel_kfm_clean_super_cached")
            .config(queue, RGYWorkSize(32, 8), RGYWorkSize(dy.width / 2, dy.height * 3 / 2), waits, &prevEvent)
            .launch((cl_mem)dy.ptr[0], (cl_mem)du.ptr[0], (cl_mem)dv.ptr[0], dy.pitch[0], du.pitch[0], dv.pitch[0],
                dy.width / 2, dy.height, first->clean->mem(), first->cleanOffset, second, last->cleanOffset, firstSuperField & 1);
        if (sts != RGY_ERR_NONE) return sts;
    }
    const int remainingPlanes = first && last ? 0 : targetPlanes;
    for (int iplane = 0; iplane < remainingPlanes; iplane++) {
        const bool interleavedChroma = interleavedUV && iplane > 0;
        const auto plane = interleavedChroma ? RGY_PLANE_U : (RGY_PLANE)iplane;
        const auto dst = getPlane(pOutputFrame, plane);
        if (!dst.ptr[0]) {
            continue;
        }
        const int dstStep = interleavedChroma ? 2 : 1;
        const int dstOffset = interleavedChroma ? iplane - 1 : 0;
        const int logicalWidth = dst.width / dstStep;
        const int logicalHeight = dst.height;
        const int widthPairs = logicalWidth >> 1;
        if (logicalWidth <= 0 || logicalHeight <= 0 || (logicalWidth & 1) != 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM telecine-super output plane size (plane %d, logical %dx%d).\n"),
                iplane, logicalWidth, logicalHeight);
            return RGY_ERR_INVALID_PARAM;
        }

        const int rawPitch = widthPairs * (int)sizeof(cl_uchar2);
        const int gridHeight = logicalHeight;
        const int cleanThresh = (iplane > 0) ? KFM_CLEAN_THRESH_C : KFM_CLEAN_THRESH_Y;
        const int pixelStep = interleavedChroma ? 2 : 1;
        const int pixelOffset = interleavedChroma ? iplane - 1 : 0;
        bool firstWrite = true;
        for (int field = firstSuperField; field <= lastSuperField; field++) {
            const int curSourceIndex = kfmFloorDiv2(field);
            const int prevSourceIndex = kfmFloorDiv2(field - 1);
            std::vector<RGYOpenCLEvent> fieldWaitEvents = wait_events;
            if (prevEvent() != nullptr) {
                fieldWaitEvents.push_back(prevEvent);
            }

            RGYOpenCLEvent cleanEvent;
            auto sts = RGY_ERR_NONE;
            if (useFusedCleanSuper) {
                sts = renderCleanSuperFused(prevSourceIndex, curSourceIndex, plane, pixelStep, pixelOffset, dst,
                    widthPairs, logicalHeight, field, cleanThresh, firstWrite ? 0 : 1, dstStep, dstOffset, fieldWaitEvents, &cleanEvent);
            } else {
                RGYOpenCLEvent rawPrevEvent;
                sts = renderRawSuper(0, prevSourceIndex, plane, pixelStep, pixelOffset, rawPitch, widthPairs, gridHeight, fieldWaitEvents, &rawPrevEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                RGYOpenCLEvent rawCurEvent;
                sts = renderRawSuper(1, curSourceIndex, plane, pixelStep, pixelOffset, rawPitch, widthPairs, gridHeight, fieldWaitEvents, &rawCurEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }

                RGYWorkSize cleanLocal(32, 8);
                RGYWorkSize cleanGlobal(widthPairs, logicalHeight);
                sts = m_programs[KFM_PROG_RENDER].get()->kernel("kernel_kfm_clean_separated_super_max").config(queue, cleanLocal, cleanGlobal, { rawPrevEvent, rawCurEvent }, &cleanEvent).launch(
                    (cl_mem)dst.ptr[0], dst.pitch[0],
                    (cl_mem)m_telecineSuperRaw[0]->mem(),
                    (cl_mem)m_telecineSuperRaw[1]->mem(),
                    rawPitch,
                    widthPairs, logicalHeight,
                    field & 1,
                    cleanThresh,
                    firstWrite ? 0 : 1,
                    dstStep, dstOffset);
            }
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at KFM clean super render (field %d, plane %d): %s.\n"), field, iplane, get_err_mes(sts));
                return sts;
            }
            prevEvent = cleanEvent;
            firstWrite = false;
        }
    }

    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    const auto *propSource = sourceAt(propSourceIndex);
    if (propSource && propSource->frame) {
        copyFramePropWithoutRes(pOutputFrame, &propSource->frame->frame);
    }
    pOutputFrame->inputFrameId = outputFrameId;
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderTelecineSuper24(RGYFrameInfo *pOutputFrame, int frame24Index, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !m_analyzer || !m_programs[KFM_PROG_ANALYZE].get() || !m_programs[KFM_PROG_RENDER].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    if (frame24Index < 0 || m_analyzerOutputResults.empty()
        || (!drain && frame24Index / 4 >= (int)m_analyzerOutputResults.size())
        || (drain && frame24Index / 4 > (int)m_analyzerOutputResults.size())) {
        return RGY_ERR_MORE_DATA;
    }
    const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
    RGYKFM::Frame24Info info;
    try {
        info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p super frame %d: %s.\n"), frame24Index, char_to_tstring(e.what()).c_str());
        return RGY_ERR_INVALID_CALL;
    }
    const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
    const int firstSource = (firstField & ~1) >> 1;
    const int lastField = firstField + info.numFields - 2;
    RGYOpenCLEvent superEvent;
    auto sts = renderCleanSuperFields(pOutputFrame, firstField, lastField, firstSource, frame24Index, drain, queue, wait_events, &superEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (event && superEvent() != nullptr) {
        *event = superEvent;
    }
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    writeFrameInfoDump("telecine-super", pOutputFrame, &result);
    const auto dumpSts = dumpStageFrame("telecine-super", pOutputFrame, frame24Index, queue,
        (superEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ superEvent } : std::vector<RGYOpenCLEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderSuper30(RGYFrameInfo *pOutputFrame, int frame30Index, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !m_programs[KFM_PROG_ANALYZE].get() || !m_programs[KFM_PROG_RENDER].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    RGYOpenCLEvent superEvent;
    const int field = frame30Index * 2;
    auto sts = renderCleanSuperFields(pOutputFrame, field, field, frame30Index, frame30Index, drain, queue, wait_events, &superEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (event && superEvent() != nullptr) {
        *event = superEvent;
    }
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    writeFrameInfoDump("super30", pOutputFrame);
    const auto dumpSts = dumpStageFrame("super30", pOutputFrame, frame30Index, queue,
        (superEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ superEvent } : std::vector<RGYOpenCLEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::getCachedCleanSuper(KfmCleanSuperMode mode, int frameIndex, RGYFrameInfo *pFallbackFrame, RGYFrameInfo **ppOutputFrame,
    bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pFallbackFrame || !ppOutputFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    *ppOutputFrame = pFallbackFrame;
    const bool cacheEnabled = kfmUseCleanSuperCache() && m_stageDumpDir.empty() && m_fpFrameInfo == nullptr;
    if (!cacheEnabled) {
        return (mode == KFM_CLEAN_SUPER_24)
            ? renderTelecineSuper24(pFallbackFrame, frameIndex, drain, queue, wait_events, event)
            : renderSuper30(pFallbackFrame, frameIndex, drain, queue, wait_events, event);
    }

    KfmCleanSuperCacheKey key;
    key.mode = mode;
    key.frameIndex = frameIndex;
    key.width = pFallbackFrame->width;
    key.height = pFallbackFrame->height;
    key.csp = pFallbackFrame->csp;
    if (mode == KFM_CLEAN_SUPER_24) {
        if (!m_analyzer || frameIndex < 0 || m_analyzerOutputResults.empty()
            || (!drain && frameIndex / 4 >= (int)m_analyzerOutputResults.size())
            || (drain && frameIndex / 4 > (int)m_analyzerOutputResults.size())) {
            return RGY_ERR_MORE_DATA;
        }
        try {
            const auto& result = m_analyzerOutputResults[clamp(frameIndex / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
            const auto info = m_analyzer->patterns().getFrame24(result.pattern, frameIndex);
            key.firstField = info.cycleIndex * 10 + info.fieldStartIndex;
            key.lastField = key.firstField + info.numFields - 2;
            key.propSourceIndex = (key.firstField & ~1) >> 1;
        } catch (const std::exception& e) {
            AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p clean-super cache key %d: %s.\n"), frameIndex, char_to_tstring(e.what()).c_str());
            return RGY_ERR_INVALID_CALL;
        }
    } else if (mode == KFM_CLEAN_SUPER_30) {
        key.firstField = frameIndex * 2;
        key.lastField = key.firstField;
        key.propSourceIndex = frameIndex;
    } else {
        return RGY_ERR_INVALID_PARAM;
    }

    for (auto& entry : m_cleanSuperCache) {
        if (entry.key == key && entry.frame) {
            entry.lastUsed = ++m_cleanSuperCacheGeneration;
            m_kfmProfile.cleanSuperCacheHits++;
            m_kfmProfile.cleanSuperCacheAvoidedFields += key.lastField - key.firstField + 1;
            *ppOutputFrame = &entry.frame->frame;
            if (event) {
                *event = entry.readyEvent;
            }
            return RGY_ERR_NONE;
        }
    }

    m_kfmProfile.cleanSuperCacheMisses++;
    KfmCleanSuperCacheEntry newEntry;
    newEntry.key = key;
    newEntry.frame = acquireKfmFrame(*pFallbackFrame, _T("clean super cache"));
    if (!newEntry.frame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM clean-super cache frame.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    auto sts = (mode == KFM_CLEAN_SUPER_24)
        ? renderTelecineSuper24(&newEntry.frame->frame, frameIndex, drain, queue, wait_events, &newEntry.readyEvent)
        : renderSuper30(&newEntry.frame->frame, frameIndex, drain, queue, wait_events, &newEntry.readyEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    newEntry.lastUsed = ++m_cleanSuperCacheGeneration;
    if (m_cleanSuperCache.size() >= KFM_CLEAN_SUPER_CACHE_SIZE) {
        const auto oldest = std::min_element(m_cleanSuperCache.begin(), m_cleanSuperCache.end(), [](const auto& a, const auto& b) {
            return a.lastUsed < b.lastUsed;
        });
        m_cleanSuperCache.erase(oldest);
    }
    m_cleanSuperCache.push_back(std::move(newEntry));
    auto& cached = m_cleanSuperCache.back();
    *ppOutputFrame = &cached.frame->frame;
    if (event) {
        *event = cached.readyEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::removeCombeFields(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeintFrame, const RGYFrameInfo *pTelecineSuperFrame,
    int firstField, int fieldCount, int stageFrameIndex, const char *stageName, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !pDeintFrame || !pTelecineSuperFrame || !m_programs[KFM_PROG_RENDER].get()
        || fieldCount <= 0 || fieldCount > 6 || !stageName) {
        return RGY_ERR_INVALID_CALL;
    }
    const int fieldBase = firstField & ~1;
    const int firstSource = kfmFloorDiv2(fieldBase);
    const int lastField = firstField + fieldCount - 1;
    const int lastSourceOffset = std::max(0, ((lastField & ~1) - fieldBase) >> 1);
    const auto *paritySource = findSourceByIndex(firstSource);
    if (!paritySource || !paritySource->frame || !paritySource->frame->frame.ptr[0]) {
        return RGY_ERR_MORE_DATA;
    }
    std::array<const KfmCachedSource *, 3> teleSrc = {};
    for (int i = 0; i < (int)teleSrc.size(); i++) {
        const int sourceIndex = firstSource + std::min(i, lastSourceOffset);
        teleSrc[i] = findSourceByIndex(sourceIndex);
        if (!teleSrc[i] || !teleSrc[i]->paddedFrame || !teleSrc[i]->paddedFrame->frame.ptr[0]) {
            return RGY_ERR_MORE_DATA;
        }
    }
    std::vector<RGYOpenCLEvent> sourceWaitEvents = wait_events;
    for (const auto *s : teleSrc) {
        if (s->paddedEvent() != nullptr) {
            sourceWaitEvents.push_back(s->paddedEvent);
        }
    }

    RGYOpenCLEvent prevEvent;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto src = getPlane(pDeintFrame, (RGY_PLANE)iplane);
        const auto combe = getPlane(pTelecineSuperFrame, (RGY_PLANE)iplane);
        const auto telePlane0 = getPlane(&teleSrc[0]->paddedFrame->frame, (RGY_PLANE)iplane);
        const auto telePlane1 = getPlane(&teleSrc[1]->paddedFrame->frame, (RGY_PLANE)iplane);
        const auto telePlane2 = getPlane(&teleSrc[2]->paddedFrame->frame, (RGY_PLANE)iplane);
        const int teleSrcYOffset = (telePlane0.height - dst.height) >> 1;
        if (telePlane0.width != dst.width || telePlane1.width != dst.width || telePlane2.width != dst.width
            || telePlane0.height != telePlane1.height || telePlane0.height != telePlane2.height
            || telePlane0.height != dst.height + teleSrcYOffset * 2 || teleSrcYOffset < 0) {
            AddMessage(RGY_LOG_ERROR, _T("invalid padded source plane size (plane %d, dst %dx%d, src %dx%d/%dx%d/%dx%d, offset %d).\n"),
                iplane, dst.width, dst.height, telePlane0.width, telePlane0.height, telePlane1.width, telePlane1.height, telePlane2.width, telePlane2.height, teleSrcYOffset);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? sourceWaitEvents
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global((dst.width + 3) / 4, dst.height);
        const bool chroma = iplane > 0;
        const int threshold = (chroma ? KFM_REMOVE_COMBE_THRESH_C : KFM_REMOVE_COMBE_THRESH_Y) * kfmDepthScale(dst.csp);
        auto err = m_programs[KFM_PROG_RENDER].get()->kernel("kernel_kfm_remove_combe_binomial").config(queue, local, global, waitHere, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)src.ptr[0], src.pitch[0],
            (cl_mem)combe.ptr[0], combe.pitch[0],
            (cl_mem)telePlane0.ptr[0], telePlane0.pitch[0],
            (cl_mem)telePlane1.ptr[0], telePlane1.pitch[0],
            (cl_mem)telePlane2.ptr[0], telePlane2.pitch[0],
            dst.width, dst.height, threshold,
            1, 0, 1, 0,
            teleSrcYOffset, firstField, fieldCount, kfmFrameParity(&paritySource->frame->frame));
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_remove_combe_binomial (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pDeintFrame);
    pOutputFrame->dataList = pDeintFrame->dataList;
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    writeFrameInfoDump(stageName, pOutputFrame);
    const auto dumpSts = dumpStageFrame(stageName, pOutputFrame, stageFrameIndex, queue,
        (prevEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::removeCombe24(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint24Frame, const RGYFrameInfo *pTelecineSuperFrame, int frame24Index, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !pDeint24Frame || !pTelecineSuperFrame || !m_analyzer) {
        return RGY_ERR_INVALID_CALL;
    }
    if (frame24Index < 0 || m_analyzerOutputResults.empty()
        || frame24Index / 4 > (int)m_analyzerOutputResults.size()) {
        return RGY_ERR_MORE_DATA;
    }
    const auto& result = m_analyzerOutputResults[clamp(frame24Index / 4, 0, (int)m_analyzerOutputResults.size() - 1)];
    RGYKFM::Frame24Info info;
    try {
        info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
    } catch (const std::exception& e) {
        AddMessage(RGY_LOG_ERROR, _T("failed to resolve KFM 24p frame %d: %s.\n"), frame24Index, char_to_tstring(e.what()).c_str());
        return RGY_ERR_INVALID_CALL;
    }
    const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
    return removeCombeFields(pOutputFrame, pDeint24Frame, pTelecineSuperFrame,
        firstField, info.numFields, frame24Index, "remove-combe", queue, wait_events, event);
}

RGY_ERR RGYFilterKfm::patchCombe(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pBaseFrame, const RGYFrameInfo *pPatchFrame, const RGYFrameInfo *pMaskFrame, int frameIndex, const char *stageName, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pOutputFrame || !pBaseFrame || !pPatchFrame || !pMaskFrame || !m_programs[KFM_PROG_SWITCH].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    RGYOpenCLEvent prevEvent;
    const auto planes = RGY_CSP_PLANES[pOutputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto dst = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const auto base = getPlane(pBaseFrame, (RGY_PLANE)iplane);
        const auto patch = getPlane(pPatchFrame, (RGY_PLANE)iplane);
        const auto mask = getPlane(pMaskFrame, (RGY_PLANE)iplane);
        if (dst.width != base.width || dst.height != base.height
            || dst.width != patch.width || dst.height != patch.height
            || dst.width != mask.width || dst.height != mask.height) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM patch-combe plane size (plane %d).\n"), iplane);
            return RGY_ERR_INVALID_PARAM;
        }
        const auto waitHere = (iplane == 0)
            ? wait_events
            : (prevEvent() != nullptr ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
        RGYOpenCLEvent planeEvent;
        RGYWorkSize local(32, 8);
        RGYWorkSize global(dst.width, dst.height);
        auto err = m_programs[KFM_PROG_SWITCH].get()->kernel("kernel_kfm_patch_combe").config(queue, local, global, waitHere, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)base.ptr[0], base.pitch[0],
            (cl_mem)patch.ptr[0], patch.pitch[0],
            (cl_mem)mask.ptr[0], mask.pitch[0],
            dst.width, dst.height, 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_patch_combe (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pBaseFrame);
    pOutputFrame->dataList = pBaseFrame->dataList;
    pOutputFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pOutputFrame->flags = RGY_FRAME_FLAG_NONE;
    const char *stage = (stageName && stageName[0]) ? stageName : "patch-combe";
    writeFrameInfoDump(stage, pOutputFrame);
    const auto dumpSts = dumpStageFrame(stage, pOutputFrame, frameIndex, queue,
        (prevEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ prevEvent } : std::vector<RGYOpenCLEvent>());
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::ensureMaskBranchFrames(RGYFrameInfo **ppSwitchFlagFrame, RGYFrameInfo **ppContainsCombeFrame, RGYFrameInfo **ppCombeMaskFrame, const RGYFrameInfo *pTelecineSuperFrame, const TCHAR *stageLabel) {
    if (!ppSwitchFlagFrame || !ppContainsCombeFrame || !ppCombeMaskFrame || !pTelecineSuperFrame) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto superY = getPlane(pTelecineSuperFrame, RGY_PLANE_Y);
    const int innerWidth = superY.width >> 2;
    const int innerHeight = superY.height >> 1;
    if (innerWidth <= 0 || innerHeight <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM %s mask source size (%dx%d).\n"), stageLabel ? stageLabel : _T(""), superY.width, superY.height);
        return RGY_ERR_INVALID_PARAM;
    }

    const int index = m_maskBranchBufferIndex++ & 3;
    auto switchInfo = prm->frameOut;
    switchInfo.width = innerWidth + 8;
    switchInfo.height = innerHeight + 4;
    switchInfo.csp = RGY_CSP_Y8;
    switchInfo.bitdepth = RGY_CSP_BIT_DEPTH[RGY_CSP_Y8];
    if (!m_switchFlagFrames[index]
        || m_switchFlagFrames[index]->frame.width != switchInfo.width
        || m_switchFlagFrames[index]->frame.height != switchInfo.height
        || m_switchFlagFrames[index]->frame.csp != switchInfo.csp) {
        m_switchFlagFrames[index] = m_cl->createFrameBuffer(switchInfo);
        if (!m_switchFlagFrames[index]) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s switch-flag-min frame.\n"), stageLabel ? stageLabel : _T(""));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }

    auto containsInfo = switchInfo;
    containsInfo.width = 4;
    containsInfo.height = 1;
    if (!m_containsCombeFrames[index]
        || m_containsCombeFrames[index]->frame.width != containsInfo.width
        || m_containsCombeFrames[index]->frame.height != containsInfo.height
        || m_containsCombeFrames[index]->frame.csp != containsInfo.csp) {
        m_containsCombeFrames[index] = m_cl->createFrameBuffer(containsInfo);
        if (!m_containsCombeFrames[index]) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s contains-combe frame.\n"), stageLabel ? stageLabel : _T(""));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }

    auto combeInfo = prm->frameOut;
    if (!m_combeMaskFrames[index]
        || m_combeMaskFrames[index]->frame.width != combeInfo.width
        || m_combeMaskFrames[index]->frame.height != combeInfo.height
        || m_combeMaskFrames[index]->frame.csp != combeInfo.csp) {
        m_combeMaskFrames[index] = m_cl->createFrameBuffer(combeInfo);
        if (!m_combeMaskFrames[index]) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM %s combe-mask-min frame.\n"), stageLabel ? stageLabel : _T(""));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }

    *ppSwitchFlagFrame = &m_switchFlagFrames[index]->frame;
    *ppContainsCombeFrame = &m_containsCombeFrames[index]->frame;
    *ppCombeMaskFrame = &m_combeMaskFrames[index]->frame;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::resolveContainsCombeCount(KfmContainsCombeReadback& readback, cl_uint *containsCombeCount, RGYOpenCLQueue &queue) {
    if (!readback.submitted) {
        if (containsCombeCount) {
            *containsCombeCount = 0;
        }
        return RGY_ERR_NONE;
    }
    RGYCLBuf *countBuf = readback.countBuf ? readback.countBuf : m_containsCombeCount.get();
    RGYOpenCLEvent *unmapEvent = readback.unmapEvent ? readback.unmapEvent : &m_containsCombeCountUnmapEvent;
    if (!countBuf) {
        readback.submitted = false;
        AddMessage(RGY_LOG_ERROR, _T("KFM contains-combe count buffer is missing.\n"));
        return RGY_ERR_NULL_PTR;
    }
    KfmProfileScope profile(m_kfmProfile, m_kfmProfile.containsCombeWait);
    const auto waitSts = countBuf->mapEvent().wait();
    if (waitSts != RGY_ERR_NONE) {
        countBuf->unmapBuffer(queue);
        queue.finish();
        readback.submitted = false;
        AddMessage(RGY_LOG_ERROR, _T("failed to wait KFM contains-combe count readback: %s.\n"), get_err_mes(waitSts));
        return waitSts;
    }
    const auto *mappedCount = reinterpret_cast<const cl_uint *>(countBuf->mappedPtr());
    if (!mappedCount) {
        countBuf->unmapBuffer(queue);
        queue.finish();
        readback.submitted = false;
        AddMessage(RGY_LOG_ERROR, _T("failed to access KFM contains-combe count readback.\n"));
        return RGY_ERR_NULL_PTR;
    }
    if (containsCombeCount) {
        *containsCombeCount = *mappedCount;
    }
    // unmap後のfinishは行わず、完了イベントを次のkernel_kfm_contains_combe_initに待たせる
    auto unmapSts = countBuf->unmapBuffer(queue, {}, unmapEvent);
    if (unmapSts == RGY_ERR_NONE) {
        unmapSts = queue.flush();
    }
    readback.submitted = false;
    if (unmapSts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to unmap KFM contains-combe count readback: %s.\n"), get_err_mes(unmapSts));
        return unmapSts;
    }
    return RGY_ERR_NONE;
}

RGYFilterKfm::KfmMaskPrefetchEntry *RGYFilterKfm::findMaskPrefetchEntry(KfmCleanSuperMode mode, int frameIndex) {
    for (auto it = m_maskPrefetchQueue.rbegin(); it != m_maskPrefetchQueue.rend(); ++it) {
        if (it->mode == mode && it->frameIndex == frameIndex) {
            return &(*it);
        }
    }
    return nullptr;
}

void RGYFilterKfm::clearMaskPrefetchQueue(RGYOpenCLQueue *queue) {
    for (auto& entry : m_maskPrefetchQueue) {
        if (entry.readback.submitted && queue) {
            resolveContainsCombeCount(entry.readback, nullptr, *queue);
        }
    }
    m_maskPrefetchQueue.clear();
    m_maskPrefetchSlotPool.clear();
}

RGY_ERR RGYFilterKfm::prefetchContainsCombeMasks(int availableN60, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm || !kfmUseLazyCombeMask() || branchNrEnabled(*prm)
        || prm->kfm.debugStage != VppKfmDebugStage::None
        || m_fpFrameInfo != nullptr
        || !m_stageDumpDir.empty()) {
        return RGY_ERR_NONE;
    }
    const bool patchCombeEnabled = kfmDeint60BranchEnabled() && m_deint60Rtgmc;
    if (!switchSingleFrameDurationEnabled() && !patchCombeEnabled) {
        return RGY_ERR_NONE;
    }

    // 古い先読みエントリをプールへ回収し、スロット数を上限内に保つ。
    while (m_maskPrefetchQueue.size() > KFM_MASK_PREFETCH_CACHE_MAX) {
        auto old = std::move(m_maskPrefetchQueue.front());
        m_maskPrefetchQueue.pop_front();
        if (old.readback.submitted) {
            auto sts = resolveContainsCombeCount(old.readback, nullptr, queue);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (old.slot) {
            m_maskPrefetchSlotPool.push_back(std::move(old.slot));
        }
    }

    size_t inFlightCount = 0;
    for (const auto& entry : m_maskPrefetchQueue) {
        if (!entry.resolved) {
            inFlightCount++;
        }
    }
    if (inFlightCount >= KFM_MASK_PREFETCH_DEPTH) {
        return RGY_ERR_NONE;
    }

    auto acquirePrefetchSlot = [&](const RGYFrameInfo *superFrame, std::unique_ptr<KfmMaskPrefetchSlot> &outSlot) -> RGY_ERR {
        const auto superY = getPlane(superFrame, RGY_PLANE_Y);
        const int innerWidth = superY.width >> 2;
        const int innerHeight = superY.height >> 1;
        if (innerWidth <= 0 || innerHeight <= 0) {
            return RGY_ERR_INVALID_PARAM;
        }
        std::unique_ptr<KfmMaskPrefetchSlot> slot;
        if (!m_maskPrefetchSlotPool.empty()) {
            slot = std::move(m_maskPrefetchSlotPool.front());
            m_maskPrefetchSlotPool.pop_front();
        } else {
            slot = std::make_unique<KfmMaskPrefetchSlot>();
        }
        if (!slot->countBuf || slot->countBuf->size() < sizeof(cl_uint)) {
            slot->countBuf = m_cl->createBuffer(sizeof(cl_uint), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR);
            if (!slot->countBuf) {
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
        auto switchInfo = prm->frameOut;
        switchInfo.width = innerWidth + 8;
        switchInfo.height = innerHeight + 4;
        switchInfo.csp = RGY_CSP_Y8;
        switchInfo.bitdepth = RGY_CSP_BIT_DEPTH[RGY_CSP_Y8];
        if (!slot->switchFlagFrame
            || slot->switchFlagFrame->frame.width != switchInfo.width
            || slot->switchFlagFrame->frame.height != switchInfo.height
            || slot->switchFlagFrame->frame.csp != switchInfo.csp) {
            slot->switchFlagFrame = m_cl->createFrameBuffer(switchInfo);
            if (!slot->switchFlagFrame) {
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
        auto containsInfo = switchInfo;
        containsInfo.width = 4;
        containsInfo.height = 1;
        if (!slot->containsCombeFrame
            || slot->containsCombeFrame->frame.width != containsInfo.width
            || slot->containsCombeFrame->frame.height != containsInfo.height
            || slot->containsCombeFrame->frame.csp != containsInfo.csp) {
            slot->containsCombeFrame = m_cl->createFrameBuffer(containsInfo);
            if (!slot->containsCombeFrame) {
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
        outSlot = std::move(slot);
        return RGY_ERR_NONE;
    };

    const int analyzed24Frames = (int)m_analyzerOutputResults.size() * 4;
    int scanN60 = m_nextSwitchN60;
    for (int steps = 0; steps < 32 && inFlightCount < KFM_MASK_PREFETCH_DEPTH; steps++) {
        if (prm->kfm.rff && (scanN60 & 1) == 0 && isRffProgressiveSource(scanN60 >> 1, drain)) {
            if (!drain && scanN60 + 2 > availableN60) {
                break;
            }
            scanN60 += 2;
            continue;
        }
        KfmSwitchTiming timing;
        if (!deriveSwitchTimingAt(timing, scanN60, availableN60)) {
            break;
        }
        const int nextScanN60 = timing.start60 + std::max(1, timing.duration60);
        if (timing.baseType == KFM_FRAME_24) {
            const int f24 = timing.frame24Index;
            if (f24 < 0 || (!drain && f24 + 1 >= analyzed24Frames)) {
                break;
            }
            if (findMaskPrefetchEntry(KFM_CLEAN_SUPER_24, f24) == nullptr) {
                if (!m_telecineSuperFrames[0]) {
                    auto superInfo = prm->frameOut;
                    superInfo.width = std::max(1, superInfo.width >> 1);
                    superInfo.height = std::max(1, superInfo.height >> 2);
                    m_telecineSuperFrames[0] = m_cl->createFrameBuffer(superInfo);
                    if (!m_telecineSuperFrames[0]) return RGY_ERR_MEMORY_ALLOC;
                }
                RGYFrameInfo *superCur = &m_telecineSuperFrames[0]->frame;
                RGYOpenCLEvent curEvent;
                auto sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, f24, superCur, &superCur, drain, queue, wait_events, &curEvent);
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                std::vector<RGYOpenCLEvent> maskWaitEvents = wait_events;
                if (curEvent() != nullptr) maskWaitEvents.push_back(curEvent);
                RGYFrameInfo *superPrev = superCur;
                RGYFrameInfo *superNext = superCur;
                if (f24 > 0) {
                    if (!m_telecineSuperNeighborFrames[0]) {
                        m_telecineSuperNeighborFrames[0] = m_cl->createFrameBuffer(*superCur);
                        if (!m_telecineSuperNeighborFrames[0]) return RGY_ERR_MEMORY_ALLOC;
                    }
                    superPrev = &m_telecineSuperNeighborFrames[0]->frame;
                    RGYOpenCLEvent prevEvent;
                    sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, f24 - 1, superPrev, &superPrev, true, queue, wait_events, &prevEvent);
                    if (sts == RGY_ERR_MORE_DATA) break;
                    if (sts != RGY_ERR_NONE) return sts;
                    if (prevEvent() != nullptr) maskWaitEvents.push_back(prevEvent);
                }
                if (f24 + 1 < analyzed24Frames) {
                    if (!m_telecineSuperNeighborFrames[1]) {
                        m_telecineSuperNeighborFrames[1] = m_cl->createFrameBuffer(*superCur);
                        if (!m_telecineSuperNeighborFrames[1]) return RGY_ERR_MEMORY_ALLOC;
                    }
                    superNext = &m_telecineSuperNeighborFrames[1]->frame;
                    RGYOpenCLEvent nextEvent;
                    sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, f24 + 1, superNext, &superNext, drain, queue, wait_events, &nextEvent);
                    if (sts == RGY_ERR_MORE_DATA) break;
                    if (sts != RGY_ERR_NONE) return sts;
                    if (nextEvent() != nullptr) maskWaitEvents.push_back(nextEvent);
                }
                KfmMaskPrefetchEntry entry;
                entry.mode = KFM_CLEAN_SUPER_24;
                entry.frameIndex = f24;
                sts = acquirePrefetchSlot(superCur, entry.slot);
                if (sts != RGY_ERR_NONE) return sts;
                entry.readback.countBuf = entry.slot->countBuf.get();
                entry.readback.unmapEvent = &entry.slot->countUnmapEvent;
                sts = renderMaskBranch(
                    &entry.slot->switchFlagFrame->frame,
                    &entry.slot->containsCombeFrame->frame,
                    nullptr,
                    superPrev, superCur, superNext,
                    "switch-flag-min", "contains-combe", "combe-mask-min",
                    false, queue, maskWaitEvents, &entry.maskEvent, &entry.readback);
                if (sts != RGY_ERR_NONE) {
                    if (entry.readback.submitted) {
                        resolveContainsCombeCount(entry.readback, nullptr, queue);
                    }
                    return sts;
                }
                m_maskPrefetchQueue.push_back(std::move(entry));
                inFlightCount++;
            }
        } else if (timing.baseType == KFM_FRAME_30) {
            const int f30 = timing.sourceIndex;
            if (f30 >= 0 && findMaskPrefetchEntry(KFM_CLEAN_SUPER_30, f30) == nullptr) {
                if (!m_telecineSuperFrames[0]) {
                    auto superInfo = prm->frameOut;
                    superInfo.width = std::max(1, superInfo.width >> 1);
                    superInfo.height = std::max(1, superInfo.height >> 2);
                    m_telecineSuperFrames[0] = m_cl->createFrameBuffer(superInfo);
                    if (!m_telecineSuperFrames[0]) return RGY_ERR_MEMORY_ALLOC;
                }
                RGYFrameInfo *superCur = &m_telecineSuperFrames[0]->frame;
                RGYOpenCLEvent curEvent;
                auto sts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, f30, superCur, &superCur, drain, queue, wait_events, &curEvent);
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                std::vector<RGYOpenCLEvent> maskWaitEvents;
                if (curEvent() != nullptr) maskWaitEvents.push_back(curEvent);
                RGYFrameInfo *superPrev = superCur;
                RGYFrameInfo *superNext = superCur;
                if (f30 > 0) {
                    if (!m_telecineSuperNeighborFrames[0]) {
                        m_telecineSuperNeighborFrames[0] = m_cl->createFrameBuffer(*superCur);
                        if (!m_telecineSuperNeighborFrames[0]) return RGY_ERR_MEMORY_ALLOC;
                    }
                    superPrev = &m_telecineSuperNeighborFrames[0]->frame;
                    RGYOpenCLEvent prevEvent;
                    sts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, f30 - 1, superPrev, &superPrev, true, queue, wait_events, &prevEvent);
                    if (sts == RGY_ERR_MORE_DATA) break;
                    if (sts != RGY_ERR_NONE) return sts;
                    if (prevEvent() != nullptr) maskWaitEvents.push_back(prevEvent);
                }
                {
                    if (!m_telecineSuperNeighborFrames[1]) {
                        m_telecineSuperNeighborFrames[1] = m_cl->createFrameBuffer(*superCur);
                        if (!m_telecineSuperNeighborFrames[1]) return RGY_ERR_MEMORY_ALLOC;
                    }
                    RGYFrameInfo *candNext = &m_telecineSuperNeighborFrames[1]->frame;
                    RGYOpenCLEvent nextEvent;
                    sts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, f30 + 1, candNext, &candNext, drain, queue, wait_events, &nextEvent);
                    if (sts == RGY_ERR_MORE_DATA) {
                        if (!drain) {
                            break;
                        }
                    } else if (sts != RGY_ERR_NONE) {
                        return sts;
                    } else {
                        superNext = candNext;
                        if (nextEvent() != nullptr) maskWaitEvents.push_back(nextEvent);
                    }
                }
                KfmMaskPrefetchEntry entry;
                entry.mode = KFM_CLEAN_SUPER_30;
                entry.frameIndex = f30;
                sts = acquirePrefetchSlot(superCur, entry.slot);
                if (sts != RGY_ERR_NONE) return sts;
                entry.readback.countBuf = entry.slot->countBuf.get();
                entry.readback.unmapEvent = &entry.slot->countUnmapEvent;
                sts = renderMaskBranch(
                    &entry.slot->switchFlagFrame->frame,
                    &entry.slot->containsCombeFrame->frame,
                    nullptr,
                    superPrev, superCur, superNext,
                    "switch-flag30-min", "contains-combe30", "combe-mask30-min",
                    false, queue, maskWaitEvents, &entry.maskEvent, &entry.readback);
                if (sts != RGY_ERR_NONE) {
                    if (entry.readback.submitted) {
                        resolveContainsCombeCount(entry.readback, nullptr, queue);
                    }
                    return sts;
                }
                m_maskPrefetchQueue.push_back(std::move(entry));
                inFlightCount++;
            }
        }
        scanN60 = nextScanN60;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderMaskBranch(RGYFrameInfo *pSwitchFlagFrame, RGYFrameInfo *pContainsCombeFrame, RGYFrameInfo *pCombeMaskFrame, const RGYFrameInfo *pTelecineSuperPrevFrame, const RGYFrameInfo *pTelecineSuperFrame, const RGYFrameInfo *pTelecineSuperNextFrame, const char *switchFlagStage, const char *containsCombeStage, const char *combeMaskStage, bool generateCombeMask, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event, KfmContainsCombeReadback *containsCombeReadback) {
    if (!pSwitchFlagFrame || !pContainsCombeFrame || (generateCombeMask && !pCombeMaskFrame)
        || !pTelecineSuperPrevFrame || !pTelecineSuperFrame || !pTelecineSuperNextFrame
        || !m_programs[KFM_PROG_MASK].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    if (containsCombeReadback) {
        containsCombeReadback->submitted = false;
    }
    const auto superPrevY = getPlane(pTelecineSuperPrevFrame, RGY_PLANE_Y);
    const auto superY = getPlane(pTelecineSuperFrame, RGY_PLANE_Y);
    const auto superNextY = getPlane(pTelecineSuperNextFrame, RGY_PLANE_Y);
    const bool superInterleavedUV = kfmCspHasInterleavedUV(pTelecineSuperFrame->csp);
    const auto superPrevUV = (RGY_CSP_PLANES[pTelecineSuperPrevFrame->csp] > 1) ? getPlane(pTelecineSuperPrevFrame, RGY_PLANE_U) : RGYFrameInfo();
    const auto superUV = (RGY_CSP_PLANES[pTelecineSuperFrame->csp] > 1) ? getPlane(pTelecineSuperFrame, RGY_PLANE_U) : RGYFrameInfo();
    const auto superNextUV = (RGY_CSP_PLANES[pTelecineSuperNextFrame->csp] > 1) ? getPlane(pTelecineSuperNextFrame, RGY_PLANE_U) : RGYFrameInfo();
    const auto superPrevV = (!superInterleavedUV && RGY_CSP_PLANES[pTelecineSuperPrevFrame->csp] > 2) ? getPlane(pTelecineSuperPrevFrame, RGY_PLANE_V) : superPrevUV;
    const auto superV = (!superInterleavedUV && RGY_CSP_PLANES[pTelecineSuperFrame->csp] > 2) ? getPlane(pTelecineSuperFrame, RGY_PLANE_V) : superUV;
    const auto superNextV = (!superInterleavedUV && RGY_CSP_PLANES[pTelecineSuperNextFrame->csp] > 2) ? getPlane(pTelecineSuperNextFrame, RGY_PLANE_V) : superNextUV;
    const auto switchY = getPlane(pSwitchFlagFrame, RGY_PLANE_Y);
    const int superYPitch = superY.pitch[0];
    if (superPrevY.pitch[0] != superYPitch || superNextY.pitch[0] != superYPitch) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag pitch mismatch (Y plane: prev %d, cur %d, next %d).\n"),
            superPrevY.pitch[0], superYPitch, superNextY.pitch[0]);
        return RGY_ERR_INVALID_PARAM;
    }
    const int superUVPitch = superUV.ptr[0] ? superUV.pitch[0] : superYPitch;
    const int superVPitch = superV.ptr[0] ? superV.pitch[0] : superUVPitch;
    if (superUV.ptr[0]) {
        if (superPrevUV.pitch[0] != superUVPitch || superNextUV.pitch[0] != superUVPitch) {
            AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag pitch mismatch (UV plane: prev %d, cur %d, next %d).\n"),
                superPrevUV.pitch[0], superUVPitch, superNextUV.pitch[0]);
            return RGY_ERR_INVALID_PARAM;
        }
        if (!superInterleavedUV && RGY_CSP_PLANES[pTelecineSuperFrame->csp] > 2) {
            if (superPrevV.pitch[0] != superVPitch || superNextV.pitch[0] != superVPitch) {
                AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag pitch mismatch (U/V plane: prev %d/%d, cur %d/%d, next %d/%d).\n"),
                    superPrevUV.pitch[0], superPrevV.pitch[0], superUVPitch, superV.pitch[0], superNextUV.pitch[0], superNextV.pitch[0]);
                return RGY_ERR_INVALID_PARAM;
            }
        }
    }
    const int innerWidth = superY.width >> 2;
    const int innerHeight = superY.height >> 1;
    const int combeWidth = superY.width >> 1;
    const int combeHeight = superY.height;
    const int combeCWidth = superUV.ptr[0] ? (superInterleavedUV ? (superUV.width >> 2) : (superUV.width >> 1)) : 0;
    const int combeCHeight = superUV.ptr[0] ? superUV.height : 0;
    if (switchY.width != innerWidth + 8 || switchY.height != innerHeight + 4) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag-min size (super %dx%d, flag %dx%d).\n"),
            superY.width, superY.height, switchY.width, switchY.height);
        return RGY_ERR_INVALID_PARAM;
    }
    if (superPrevY.width != superY.width || superPrevY.height != superY.height
        || superNextY.width != superY.width || superNextY.height != superY.height
        || combeWidth <= 0 || combeHeight <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM switch-flag super triplet size.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const int maskDumpFrameIndex = pTelecineSuperFrame->inputFrameId >= 0 ? pTelecineSuperFrame->inputFrameId : m_timecodeFrameIndex;

    const int combeYPitch = combeWidth;
    const int combeCPitch = std::max(1, combeCWidth);
    const int flagPitch = switchY.width;
    const size_t combeYBytes = (size_t)combeYPitch * combeHeight;
    const size_t combeCBytes = (size_t)combeCPitch * std::max(1, combeCHeight);
    const size_t flagBytes = (size_t)flagPitch * switchY.height;
    const std::array<size_t, 4> workBytes = { std::max(combeYBytes, flagBytes), std::max(combeCBytes, flagBytes), flagBytes, flagBytes };
    for (int i = 0; i < (int)workBytes.size(); i++) {
        if (!m_switchFlagWork[i] || m_switchFlagWork[i]->size() < workBytes[i]) {
            m_switchFlagWork[i] = m_cl->createBuffer(workBytes[i], CL_MEM_READ_WRITE);
            if (!m_switchFlagWork[i]) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM switch-flag work buffer %d.\n"), i);
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
    }

    auto workWaitEvents = wait_events;
    if (m_switchFlagWorkEvent() != nullptr) {
        workWaitEvents.push_back(m_switchFlagWorkEvent);
    }

    RGYWorkSize flagLocal(32, 8);
    RGYWorkSize combeGlobal(std::max(combeWidth, combeCWidth), std::max(combeHeight, combeCHeight));
    RGYWorkSize flagGlobal(switchY.width, switchY.height);
    auto dumpSwitchWorkFrame = [&](const char *stage, const std::unique_ptr<RGYCLBuf>& work, int width, int height, int pitch, const RGYOpenCLEvent& waitEvent) -> RGY_ERR {
        if (!stageDumpRequested(maskDumpFrameIndex) || !work) {
            return RGY_ERR_NONE;
        }
        RGYOpenCLEvent copyEvent;
        auto copySts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_copy_u8_buffer_to_plane").config(queue, flagLocal, flagGlobal, { waitEvent }, &copyEvent).launch(
            (cl_mem)switchY.ptr[0], switchY.pitch[0],
            (cl_mem)work->mem(), pitch,
            width, height);
        if (copySts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_copy_u8_buffer_to_plane (%s): %s.\n"), char_to_tstring(stage).c_str(), get_err_mes(copySts));
            return copySts;
        }
        return dumpStageFrame(stage, pSwitchFlagFrame, maskDumpFrameIndex, queue, { copyEvent });
    };

    RGYCLBuf *countBuf = (containsCombeReadback && containsCombeReadback->countBuf)
        ? containsCombeReadback->countBuf : nullptr;
    RGYOpenCLEvent *countUnmapEvent = (containsCombeReadback && containsCombeReadback->unmapEvent)
        ? containsCombeReadback->unmapEvent : &m_containsCombeCountUnmapEvent;
    if (!countBuf) {
        if (!m_containsCombeCount || m_containsCombeCount->size() < sizeof(cl_uint)) {
            m_containsCombeCount = m_cl->createBuffer(sizeof(cl_uint), CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR);
            if (!m_containsCombeCount) {
                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM contains-combe count buffer.\n"));
                return RGY_ERR_MEMORY_ALLOC;
            }
        }
        countBuf = m_containsCombeCount.get();
    }

    const auto prmMask = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    const bool useFusedMaskPipeline = kfmUseFusedSwitchFlagBinaryExtend()
        && !stageDumpRequested(maskDumpFrameIndex)
        && RGY_CSP_BIT_DEPTH[pSwitchFlagFrame->csp] <= 8;
    const bool needContainsCombeMark = stageDumpRequested(maskDumpFrameIndex)
        || (prmMask && prmMask->kfm.debugStage == VppKfmDebugStage::ContainsCombe);

    RGYOpenCLEvent switchEvent;
    RGYOpenCLEvent countEvent;
    RGY_ERR sts = RGY_ERR_NONE;
    if (useFusedMaskPipeline) {
        // combe_min + from_combe_min + init と box3x3(x2) + binary_extend + count を2カーネルへ融合する。
        auto fusedWaitEvents = workWaitEvents;
        if ((*countUnmapEvent)() != nullptr) {
            fusedWaitEvents.push_back(*countUnmapEvent);
        }
        RGYOpenCLEvent fromSuperEvent;
        sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_from_super_min")
            .config(queue, flagLocal, flagGlobal, fusedWaitEvents, &fromSuperEvent).launch(
                (cl_mem)m_switchFlagWork[2]->mem(), flagPitch,
                (cl_mem)m_switchFlagWork[3]->mem(), flagPitch,
                (cl_mem)countBuf->mem(),
                (cl_mem)(superPrevY.ptr[0]), (cl_mem)(superY.ptr[0]), (cl_mem)(superNextY.ptr[0]), superYPitch,
                (cl_mem)(superPrevUV.ptr[0] ? superPrevUV.ptr[0] : superPrevY.ptr[0]),
                (cl_mem)(superUV.ptr[0] ? superUV.ptr[0] : superY.ptr[0]),
                (cl_mem)(superNextUV.ptr[0] ? superNextUV.ptr[0] : superNextY.ptr[0]), superUVPitch,
                (cl_mem)(superPrevV.ptr[0] ? superPrevV.ptr[0] : superPrevY.ptr[0]),
                (cl_mem)(superV.ptr[0] ? superV.ptr[0] : superY.ptr[0]),
                (cl_mem)(superNextV.ptr[0] ? superNextV.ptr[0] : superNextY.ptr[0]), superVPitch,
                switchY.width, switchY.height,
                innerWidth, innerHeight,
                combeWidth, combeHeight,
                combeCWidth, combeCHeight,
                superUV.ptr[0] ? 1 : 0,
                superInterleavedUV ? 1 : 0);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_from_super_min: %s.\n"), get_err_mes(sts));
            return sts;
        }
        const RGYWorkSize fusedLocal(16, 16);
        const RGYWorkSize fusedGlobal(divCeil(switchY.width, 10) * 16, divCeil(switchY.height, 10) * 16);
        sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_box2_binary_extend_count_min")
            .config(queue, fusedLocal, fusedGlobal, { fromSuperEvent }, &countEvent).launch(
                (cl_mem)switchY.ptr[0], switchY.pitch[0],
                (cl_mem)countBuf->mem(),
                (cl_mem)m_switchFlagWork[2]->mem(),
                (cl_mem)m_switchFlagWork[3]->mem(),
                flagPitch,
                switchY.width, switchY.height,
                innerWidth, innerHeight,
                KFM_SWITCH_FLAG_THRESH_Y, KFM_SWITCH_FLAG_THRESH_C);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_box2_binary_extend_count_min: %s.\n"), get_err_mes(sts));
            return sts;
        }
        switchEvent = countEvent;
        m_switchFlagWorkEvent = countEvent;
    } else {
        RGYOpenCLEvent combeEvent;
        sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_combe_min").config(queue, flagLocal, combeGlobal, workWaitEvents, &combeEvent).launch(
            (cl_mem)m_switchFlagWork[0]->mem(), combeYPitch,
            (cl_mem)m_switchFlagWork[1]->mem(), combeCPitch,
            (cl_mem)(superPrevY.ptr[0]), (cl_mem)(superY.ptr[0]), (cl_mem)(superNextY.ptr[0]), superYPitch,
            (cl_mem)(superPrevUV.ptr[0] ? superPrevUV.ptr[0] : superPrevY.ptr[0]),
            (cl_mem)(superUV.ptr[0] ? superUV.ptr[0] : superY.ptr[0]),
            (cl_mem)(superNextUV.ptr[0] ? superNextUV.ptr[0] : superNextY.ptr[0]), superUVPitch,
            (cl_mem)(superPrevV.ptr[0] ? superPrevV.ptr[0] : superPrevY.ptr[0]),
            (cl_mem)(superV.ptr[0] ? superV.ptr[0] : superY.ptr[0]),
            (cl_mem)(superNextV.ptr[0] ? superNextV.ptr[0] : superNextY.ptr[0]),
            superVPitch,
            combeWidth, combeHeight,
            combeCWidth, combeCHeight,
            superUV.ptr[0] ? 1 : 0,
            superInterleavedUV ? 1 : 0);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_combe_min: %s.\n"), get_err_mes(sts));
            return sts;
        }

        RGYOpenCLEvent fromCombeEvent;
        sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_from_combe_min").config(queue, flagLocal, flagGlobal, { combeEvent }, &fromCombeEvent).launch(
            (cl_mem)m_switchFlagWork[2]->mem(), flagPitch,
            (cl_mem)m_switchFlagWork[3]->mem(), flagPitch,
            (cl_mem)m_switchFlagWork[0]->mem(), combeYPitch,
            (cl_mem)m_switchFlagWork[1]->mem(), combeCPitch,
            switchY.width, switchY.height,
            innerWidth, innerHeight,
            combeWidth, combeHeight,
            combeCWidth, combeCHeight);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_from_combe_min: %s.\n"), get_err_mes(sts));
            return sts;
        }
        sts = dumpSwitchWorkFrame("switch-from-combe-y", m_switchFlagWork[2], switchY.width, switchY.height, flagPitch, fromCombeEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = dumpSwitchWorkFrame("switch-from-combe-c", m_switchFlagWork[3], switchY.width, switchY.height, flagPitch, fromCombeEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }

        // 同一サイズの輝度・色差をまとめて平滑化し、段間の依存関係だけを残す。
        RGYOpenCLEvent boxEvent = fromCombeEvent;
        for (int pass = 0; pass < 2; pass++) {
            const int dst = pass * 2, src = 2 - dst;
            RGYOpenCLEvent done;
            sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_box3x3_min")
                .config(queue, flagLocal, RGYWorkSize(switchY.width, switchY.height, 2), { boxEvent }, &done).launch(
                    m_switchFlagWork[dst]->mem(), m_switchFlagWork[dst + 1]->mem(),
                    m_switchFlagWork[src]->mem(), m_switchFlagWork[src + 1]->mem(),
                    flagPitch, switchY.width, switchY.height, innerWidth, innerHeight);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("KFMの切替フラグの平滑化に失敗しました(段%d): %s。\n"), pass + 1, get_err_mes(sts));
                return sts;
            }
            boxEvent = done;
            sts = dumpSwitchWorkFrame(pass == 0 ? "switch-box1-y" : "switch-box2-y", m_switchFlagWork[dst], switchY.width, switchY.height, flagPitch, boxEvent);
            if (sts != RGY_ERR_NONE) return sts;
            sts = dumpSwitchWorkFrame(pass == 0 ? "switch-box1-c" : "switch-box2-c", m_switchFlagWork[dst + 1], switchY.width, switchY.height, flagPitch, boxEvent);
            if (sts != RGY_ERR_NONE) return sts;
        }

        if (kfmUseFusedSwitchFlagBinaryExtend()) {
            sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_binary_extend_hv_min").config(queue, flagLocal, flagGlobal, { boxEvent }, &switchEvent).launch(
                (cl_mem)switchY.ptr[0], switchY.pitch[0],
                (cl_mem)m_switchFlagWork[2]->mem(), flagPitch,
                (cl_mem)m_switchFlagWork[3]->mem(), flagPitch,
                switchY.width, switchY.height,
                innerWidth, innerHeight,
                KFM_SWITCH_FLAG_THRESH_Y, KFM_SWITCH_FLAG_THRESH_C);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_binary_extend_hv_min: %s.\n"), get_err_mes(sts));
                return sts;
            }
        } else {
            RGYOpenCLEvent binaryEvent;
            sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_binary_min").config(queue, flagLocal, flagGlobal, { boxEvent }, &binaryEvent).launch(
                (cl_mem)switchY.ptr[0], switchY.pitch[0],
                (cl_mem)m_switchFlagWork[2]->mem(), flagPitch,
                (cl_mem)m_switchFlagWork[3]->mem(), flagPitch,
                switchY.width, switchY.height,
                innerWidth, innerHeight,
                KFM_SWITCH_FLAG_THRESH_Y, KFM_SWITCH_FLAG_THRESH_C);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_binary_min: %s.\n"), get_err_mes(sts));
                return sts;
            }
            RGYOpenCLEvent extendHEvent;
            sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_extend_h_min").config(queue, flagLocal, flagGlobal, { binaryEvent }, &extendHEvent).launch(
                (cl_mem)m_switchFlagWork[0]->mem(), flagPitch,
                (cl_mem)switchY.ptr[0], switchY.pitch[0],
                innerWidth, innerHeight, 4, 2);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_extend_h_min: %s.\n"), get_err_mes(sts));
                return sts;
            }
            sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_switch_flag_extend_v_min").config(queue, flagLocal, flagGlobal, { extendHEvent }, &switchEvent).launch(
                (cl_mem)switchY.ptr[0], switchY.pitch[0],
                (cl_mem)m_switchFlagWork[0]->mem(), flagPitch,
                innerWidth, innerHeight, 4, 2);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_switch_flag_extend_v_min: %s.\n"), get_err_mes(sts));
                return sts;
            }
        }
        m_switchFlagWorkEvent = switchEvent;

        RGYOpenCLEvent initEvent;
        std::vector<RGYOpenCLEvent> containsCombeInitWaitEvents;
        if ((*countUnmapEvent)() != nullptr) {
            containsCombeInitWaitEvents.push_back(*countUnmapEvent);
        }
        sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_contains_combe_init").config(queue, RGYWorkSize(1), RGYWorkSize(1), containsCombeInitWaitEvents, &initEvent).launch(
            (cl_mem)countBuf->mem());
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_contains_combe_init: %s.\n"), get_err_mes(sts));
            return sts;
        }

        sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_contains_combe_count").config(queue, RGYWorkSize(32, 8), RGYWorkSize(switchY.width, switchY.height), { switchEvent, initEvent }, &countEvent).launch(
            (cl_mem)switchY.ptr[0], switchY.pitch[0],
            (cl_mem)countBuf->mem(),
            switchY.width, switchY.height, 128);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_contains_combe_count: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }

    RGYOpenCLEvent markEvent = countEvent;
    if (needContainsCombeMark) {
        const auto containsY = getPlane(pContainsCombeFrame, RGY_PLANE_Y);
        sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_contains_combe_mark").config(queue, RGYWorkSize(4, 1), RGYWorkSize(4, 1), { countEvent }, &markEvent).launch(
            (cl_mem)containsY.ptr[0], containsY.pitch[0],
            (cl_mem)countBuf->mem());
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_contains_combe_mark: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }
    auto cleanupContainsCombeReadback = [&]() {
        if (!containsCombeReadback) {
            return RGY_ERR_NONE;
        }
        return resolveContainsCombeCount(*containsCombeReadback, nullptr, queue);
    };
    if (containsCombeReadback) {
        // ホストメモリを持つバッファへ変更しても別キューmapの待機漏れを起こさないよう、生成キューで読む。
        auto readSts = countBuf->queueMapBuffer(queue, CL_MAP_READ, { countEvent }, RGY_CL_MAP_BLOCK_NONE, "kfm.contains_combe.count");
        if (readSts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to submit KFM contains-combe count readback: %s.\n"), get_err_mes(readSts));
            return readSts;
        }
        queue.flush();
        containsCombeReadback->submitted = true;
    }

    copyFramePropWithoutRes(pSwitchFlagFrame, pTelecineSuperFrame);
    copyFramePropWithoutRes(pContainsCombeFrame, pTelecineSuperFrame);
    pSwitchFlagFrame->picstruct = RGY_PICSTRUCT_FRAME;
    pContainsCombeFrame->picstruct = RGY_PICSTRUCT_FRAME;
    writeFrameInfoDump(switchFlagStage, pSwitchFlagFrame);
    writeFrameInfoDump(containsCombeStage, pContainsCombeFrame);
    sts = dumpStageFrame(switchFlagStage, pSwitchFlagFrame, maskDumpFrameIndex, queue, { switchEvent });
    if (sts != RGY_ERR_NONE) {
        auto readSts = cleanupContainsCombeReadback();
        if (readSts != RGY_ERR_NONE) {
            return readSts;
        }
        return sts;
    }
    sts = dumpStageFrame(containsCombeStage, pContainsCombeFrame, maskDumpFrameIndex, queue, { markEvent });
    if (sts != RGY_ERR_NONE) {
        auto readSts = cleanupContainsCombeReadback();
        if (readSts != RGY_ERR_NONE) {
            return readSts;
        }
        return sts;
    }

    RGYOpenCLEvent resultEvent = markEvent;
    if (generateCombeMask) {
        sts = renderCombeMask(pCombeMaskFrame, pSwitchFlagFrame, pTelecineSuperFrame, combeMaskStage, queue, { markEvent }, &resultEvent);
        if (sts != RGY_ERR_NONE) {
            auto readSts = cleanupContainsCombeReadback();
            if (readSts != RGY_ERR_NONE) {
                return readSts;
            }
            return sts;
        }
    }
    if (event && resultEvent() != nullptr) {
        *event = resultEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::renderCombeMask(RGYFrameInfo *pCombeMaskFrame, const RGYFrameInfo *pSwitchFlagFrame, const RGYFrameInfo *pTelecineSuperFrame, const char *combeMaskStage, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pCombeMaskFrame || !pSwitchFlagFrame || !pTelecineSuperFrame || !m_programs[KFM_PROG_MASK].get()) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto switchY = getPlane(pSwitchFlagFrame, RGY_PLANE_Y);
    const int innerWidth = switchY.width - 8;
    const int innerHeight = switchY.height - 4;
    if (innerWidth <= 0 || innerHeight <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("invalid KFM combe-mask-min source size (%dx%d).\n"), switchY.width, switchY.height);
        return RGY_ERR_INVALID_PARAM;
    }

    RGYOpenCLEvent prevEvent;
    auto maskWaitEvents = wait_events;
    const int planes = RGY_CSP_PLANES[pCombeMaskFrame->csp];
    const bool interleavedUV = kfmCspHasInterleavedUV(pCombeMaskFrame->csp);
    for (int iplane = 0; iplane < planes; iplane++) {
        const bool interleavedChroma = interleavedUV && iplane > 0;
        const auto plane = interleavedChroma ? RGY_PLANE_U : (RGY_PLANE)iplane;
        const auto dst = getPlane(pCombeMaskFrame, plane);
        const int step = interleavedChroma ? 2 : 1;
        const int offset = interleavedChroma ? iplane - 1 : 0;
        const int logicalWidth = dst.width / step;
        const int logicalHeight = dst.height;
        const int scaleX = logicalWidth / innerWidth;
        const int scaleY = logicalHeight / innerHeight;
        const int shiftX = kfmPow2Shift(scaleX);
        const int shiftY = kfmPow2Shift(scaleY);
        if (logicalWidth <= 0 || logicalHeight <= 0 || logicalWidth != innerWidth * scaleX || logicalHeight != innerHeight * scaleY || shiftX < 0 || shiftY < 0) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported KFM combe-mask-min scale (plane %d, dst %dx%d, flag inner %dx%d).\n"),
                iplane, logicalWidth, logicalHeight, innerWidth, innerHeight);
            return RGY_ERR_INVALID_PARAM;
        }
        RGYOpenCLEvent planeEvent;
        const auto sts = m_programs[KFM_PROG_MASK].get()->kernel("kernel_kfm_combe_mask_resize_bilinear_min").config(queue, RGYWorkSize(32, 8), RGYWorkSize(logicalWidth, logicalHeight), maskWaitEvents, &planeEvent).launch(
            (cl_mem)dst.ptr[0], dst.pitch[0],
            (cl_mem)switchY.ptr[0], switchY.pitch[0],
            logicalWidth, logicalHeight,
            step, offset,
            scaleX, shiftX,
            scaleY, shiftY,
            innerWidth, innerHeight);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_kfm_combe_mask_resize_bilinear_min (plane %d): %s.\n"), iplane, get_err_mes(sts));
            return sts;
        }
        prevEvent = planeEvent;
        maskWaitEvents = { prevEvent };
    }

    copyFramePropWithoutRes(pCombeMaskFrame, pTelecineSuperFrame);
    pCombeMaskFrame->picstruct = RGY_PICSTRUCT_FRAME;
    writeFrameInfoDump(combeMaskStage, pCombeMaskFrame);
    const int maskDumpFrameIndex = pTelecineSuperFrame->inputFrameId >= 0 ? pTelecineSuperFrame->inputFrameId : m_timecodeFrameIndex;
    const auto dumpSts = dumpStageFrame(combeMaskStage, pCombeMaskFrame, maskDumpFrameIndex, queue, { prevEvent });
    if (dumpSts != RGY_ERR_NONE) {
        return dumpSts;
    }
    m_kfmProfile.fullCombeMaskGenerated++;
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::processMainRtgmcOutputs(const RGYFilterParamKfm& prm, RGYFrameInfo **rtgmcOutFrames, int rtgmcOutNum, bool drain,
    RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (rtgmcOutNum <= 0) {
        return RGY_ERR_NONE;
    }
    auto sts = RGY_ERR_NONE;
    for (int i = 0; i < rtgmcOutNum; i++) {
        const auto *sourceEntry = findSourceByFrame(rtgmcOutFrames[i]);
        if (!sourceEntry || !sourceEntry->frame || !sourceEntry->frame->frame.ptr[0]) {
            AddMessage(RGY_LOG_ERROR, _T("KFM source frame is missing for output inputFrameId=%d.\n"), rtgmcOutFrames[i]->inputFrameId);
            return RGY_ERR_INVALID_CALL;
        }
        m_p60LastProcessedSourceIndex = std::max(m_p60LastProcessedSourceIndex, sourceEntry->sourceIndex);
        if (m_p60LastRtgmcSourceIndex != sourceEntry->sourceIndex) {
            m_p60LastRtgmcSourceIndex = sourceEntry->sourceIndex;
            m_p60RtgmcFieldInSource = 0;
        } else {
            m_p60RtgmcFieldInSource++;
        }
        const int nominalN60 = sourceEntry->sourceIndex * 2 + std::min(m_p60RtgmcFieldInSource, 1);
        if (prm.kfm.mode == VppKfmMode::P60 && prm.kfm.rff && isRffProgressiveSource(sourceEntry->sourceIndex, drain)) {
            if (m_p60LastRffSourceIndex == sourceEntry->sourceIndex) {
                continue;
            }
            m_p60LastRffSourceIndex = sourceEntry->sourceIndex;
            if (prm.kfm.ucf) {
                sts = resolveUcfNoiseResults(sourceEntry->sourceIndex + 3, queue);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
            const auto& sourceFrame = sourceEntry->frame->frame;
            const int outputFields = (sourceFrame.flags & RGY_FRAME_FLAG_RFF) ? 3 : 2;
            const int64_t basePts = sourceFrame.timestamp >= 0 ? sourceFrame.timestamp : rtgmcOutFrames[i]->timestamp;
            for (int field = 0; field < outputFields; field++) {
                auto out = nextWorkFrame();
                if (!out) {
                    return RGY_ERR_INVALID_CALL;
                }
                auto directWaitEvents = wait_events;
                if (sourceEntry->event() != nullptr) {
                    directWaitEvents.push_back(sourceEntry->event);
                }
                RGYOpenCLEvent directEvent;
                sts = m_cl->copyFrame(out, &sourceFrame, nullptr, queue, directWaitEvents, &directEvent, RGYFrameCopyMode::FRAME, "kfm.p60.rff_output");
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                copyFramePropWithoutRes(out, &sourceFrame);
                out->timestamp = basePts + rffFieldOffset(field);
                out->duration = std::max<int64_t>(1, rffFieldOffset(field + 1) - rffFieldOffset(field));
                out->picstruct = RGY_PICSTRUCT_FRAME;
                out->flags = (RGY_FRAME_FLAGS)(out->flags & ~(RGY_FRAME_FLAG_RFF | RGY_FRAME_FLAG_RFF_COPY | RGY_FRAME_FLAG_RFF_TFF | RGY_FRAME_FLAG_RFF_BFF));
                sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, queue, directEvent, event);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
            continue;
        }
        auto out = nextWorkFrame();
        if (!out) {
            return RGY_ERR_INVALID_CALL;
        }
        auto frameWaitEvents = wait_events;
        if (sourceEntry->event() != nullptr) {
            frameWaitEvents.push_back(sourceEntry->event);
        }
        // RTGMCの出力は入力より遅れるため、合成する原画を中心に静止判定する。
        RGYOpenCLEvent staticEvent;
        sts = analyzeStaticFlag(sourceEntry->sourceIndex, queue, frameWaitEvents, &staticEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (staticEvent() != nullptr) {
            frameWaitEvents.push_back(staticEvent);
        }
        const auto source = &sourceEntry->frame->frame;
        RGYOpenCLEvent mergeEvent;
        sts = mergeStatic(out, rtgmcOutFrames[i], source, queue, frameWaitEvents, &mergeEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (prm.kfm.ucf) {
            auto ucfOut = nextWorkFrame();
            if (!ucfOut) {
                return RGY_ERR_INVALID_CALL;
            }
            std::vector<RGYOpenCLEvent> ucfWaitEvents = frameWaitEvents;
            if (mergeEvent() != nullptr) {
                ucfWaitEvents.push_back(mergeEvent);
            }
            sts = resolveUcfNoiseResults((nominalN60 >> 1) + 3, queue);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            const auto *ucfInput = selectUcfDecomb60Frame(nominalN60, out, &ucfWaitEvents);
            RGYOpenCLEvent ucfEvent;
            sts = copyUcfFrame(prm, ucfOut, ucfInput, queue, ucfWaitEvents, &ucfEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            copyFramePropWithoutRes(ucfOut, out);
            sts = emitOutputFrame(ucfOut, ppOutputFrames, pOutputFrameNum, queue, ucfEvent, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        } else {
            sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, queue, mergeEvent, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::drainMainRtgmcBranch(const RGYFilterParamKfm& prm, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, RGYOpenCLEvent *event) {
    if (!m_rtgmc) {
        return RGY_ERR_NONE;
    }
    const auto maxDrainIterations = std::max(256, m_cachedSourceFrames * 4 + 256);
    for (int iter = 0; *pOutputFrameNum == 0 && !m_rtgmc->drainComplete(); iter++) {
        if (iter >= maxDrainIterations) {
            AddMessage(RGY_LOG_ERROR, _T("KFM main RTGMC drain did not complete after %d iterations.\n"), maxDrainIterations);
            return RGY_ERR_INVALID_CALL;
        }
        int rtgmcOutNum = 0;
        RGYFrameInfo *rtgmcOutFrames[8] = { 0 };
        RGYOpenCLEvent rtgmcEvent;
        auto sts = m_rtgmc->filter(nullptr, rtgmcOutFrames, &rtgmcOutNum, queue, {}, &rtgmcEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        std::vector<RGYOpenCLEvent> processWaitEvents;
        if (rtgmcEvent() != nullptr) {
            processWaitEvents.push_back(rtgmcEvent);
        }
        sts = processMainRtgmcOutputs(prm, rtgmcOutFrames, rtgmcOutNum, true, ppOutputFrames, pOutputFrameNum, queue, processWaitEvents, event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterKfm::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (queue.get() != m_cl->queue().get()) {
        return runFilterOnDefaultQueue(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    }
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamKfm>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_CALL;
    }

    if (m_rtgmc) {
        auto sts = cacheSourceFrame(pInputFrame, queue, wait_events);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
            sts = analyzeAvailableSource(true, queue);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        int rtgmcOutNum = 0;
        RGYFrameInfo *rtgmcOutFrames[8] = { 0 };
        RGYOpenCLEvent rtgmcEvent;
        sts = m_rtgmc->filter(const_cast<RGYFrameInfo *>(pInputFrame), rtgmcOutFrames, &rtgmcOutNum, queue, wait_events, &rtgmcEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (prm->kfm.ucf) {
            const bool lazyDeint60 = lazyDeint60Enabled(*prm);
            for (auto &captured : m_rtgmc->getCapturedIntermediates()) {
                if (m_before60Rtgmc) m_before60Rtgmc->pushIntermediateInput(captured);
                if (m_after60Rtgmc) m_after60Rtgmc->pushIntermediateInput(captured);
            }
            m_rtgmc->clearCapturedIntermediates();
            sts = lazyDeint60
                ? runUcfNoiseAnalysisFromSource(pInputFrame, queue, {})
                : runUcfRtgmcBranches(pInputFrame, queue, {});
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
                sts = resolveAllUcfNoiseResults(queue);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        *pOutputFrameNum = 0;
        std::vector<RGYOpenCLEvent> processWaitEvents;
        if (rtgmcEvent() != nullptr) {
            processWaitEvents.push_back(rtgmcEvent);
        }
        sts = processMainRtgmcOutputs(*prm, rtgmcOutFrames, rtgmcOutNum, pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr,
            ppOutputFrames, pOutputFrameNum, queue, processWaitEvents, event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if ((pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) && *pOutputFrameNum == 0 && !m_rtgmc->drainComplete()) {
            sts = drainMainRtgmcBranch(*prm, ppOutputFrames, pOutputFrameNum, queue, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if ((pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) && *pOutputFrameNum == 0 && m_rtgmc->drainComplete()) {
            sts = drainNrFilter(ppOutputFrames, pOutputFrameNum, queue, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        return RGY_ERR_NONE;
    }

    if (prm->kfm.mode == VppKfmMode::VFR) {
        auto sts = RGY_ERR_NONE;
        const bool drain = pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr;
        KfmProfileScope vfrProfile(m_kfmProfile, m_kfmProfile.vfrScheduler, m_nextSwitchN60);
        auto recordVfrRunStats = [&]() {
            auto& stats = m_vfrRunStats;
            const auto outFrames = pOutputFrameNum ? *pOutputFrameNum : 0;
            const auto pendingOutputs = (int)m_pendingVfrOutputs.size();
            const auto outputLag60 = std::max(0, m_cachedSourceFrames * 2 - m_nextSwitchN60);
            stats.maxPendingOutputs = std::max(stats.maxPendingOutputs, pendingOutputs);
            stats.maxOutputLag60 = std::max(stats.maxOutputLag60, outputLag60);
            stats.maxSourceFrames = std::max(stats.maxSourceFrames, m_cachedSourceFrames);
            stats.maxSourceCacheSize = std::max(stats.maxSourceCacheSize, (int)m_sourceCache.size());
            stats.maxAnalyzerResults = std::max(stats.maxAnalyzerResults, (int)m_analyzerOutputResults.size());
            if (outFrames == 0 && pendingOutputs == 0) {
                stats.zeroOutNoPendingCalls++;
            }
            if (drain) {
                stats.drainCalls++;
                stats.maxDrainOut = std::max(stats.maxDrainOut, outFrames);
                if (outFrames == 0) {
                    stats.drainZeroOut++;
                } else if (outFrames == 1) {
                    stats.drainSingleOut++;
                } else {
                    stats.drainMultiOut++;
                }
            } else {
                stats.inputCalls++;
                stats.maxInputOut = std::max(stats.maxInputOut, outFrames);
                if (outFrames == 0) {
                    stats.inputZeroOut++;
                } else if (outFrames == 1) {
                    stats.inputSingleOut++;
                } else {
                    stats.inputMultiOut++;
                }
                if (std::getenv("QSVENC_KFM_STATS") && stats.inputCalls > 0 && (stats.inputCalls % 10000) == 0) {
                    AddMessage(RGY_LOG_INFO,
                        _T("KFM VFR progress stats: input calls=%lld zero=%lld single=%lld multi=%lld maxOut=%d, maxPending=%d, maxLag60=%d, maxSource=%d, maxSourceCache=%d, maxAnalyze=%d, noTiming=%lld, tailHold=%lld, more60=%lld, miss60=%lld, zeroNoPending=%lld.\n"),
                        (long long)stats.inputCalls,
                        (long long)stats.inputZeroOut,
                        (long long)stats.inputSingleOut,
                        (long long)stats.inputMultiOut,
                        stats.maxInputOut,
                        stats.maxPendingOutputs,
                        stats.maxOutputLag60,
                        stats.maxSourceFrames,
                        stats.maxSourceCacheSize,
                        stats.maxAnalyzerResults,
                        (long long)stats.noTimingBreaks,
                        (long long)stats.tailHoldBreaks,
                        (long long)stats.moreData60EnsureBreaks,
                        (long long)stats.missingDeint60Breaks,
                        (long long)stats.zeroOutNoPendingCalls);
                }
            }
        };
        if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
            sts = analyzeAvailableSource(true, queue);
        } else {
            sts = cacheSourceFrame(pInputFrame, queue, wait_events);
        }
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        const bool lazyDeint60 = lazyDeint60Enabled(*prm);
        sts = lazyDeint60
            ? ((pInputFrame && pInputFrame->ptr[0]) ? m_deint60Lane.feedHot(queue) : RGY_ERR_NONE)
            : ((pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) ? drainDeint60Branch(queue) : runDeint60Branch(pInputFrame, queue, wait_events));
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (!lazyDeint60 && prm->kfm.ucf && m_deint60Rtgmc) {
            for (auto &captured : m_deint60Rtgmc->getCapturedIntermediates()) {
                if (m_before60Rtgmc) m_before60Rtgmc->pushIntermediateInput(captured);
                if (m_after60Rtgmc) m_after60Rtgmc->pushIntermediateInput(captured);
            }
            m_deint60Rtgmc->clearCapturedIntermediates();
        }
        if (prm->kfm.ucf) {
            // lazy時のbefore60/after60レーンはensureUcfRtgmcRangeで必要な区間だけfeed/drainする。
            // ここで全入力をfeedすると、需要側が別区間をfeedしているRTGMCに無関係なフレームが混ざり、
            // 終端のdrainで既にsourceキャッシュから外れた古いフレームが出てきてエラーになる。
            sts = lazyDeint60
                ? runUcfNoiseAnalysisFromSource(pInputFrame, queue, wait_events)
                : runUcfRtgmcBranches(pInputFrame, queue, wait_events);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
                sts = resolveAllUcfNoiseResults(queue);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }

        *pOutputFrameNum = 0;
        const int rawAvailableN60 = drain
            ? m_cachedSourceFrames * 2
            : std::min(m_cachedSourceFrames * 2, static_cast<int>(m_analyzerOutputResults.size()) * 10);
        // Keep the non-drain tail until the longest VFR duration is known.
        // Otherwise a 24p timing that crosses the current analysis frontier is
        // emitted as a short frame and the same 24p source frame is emitted
        // again later.  The switch single-frame check also needs the next
        // telecine-super frame, so keep one more 24p frame worth of margin.
        const int vfrTailHold60 = switchSingleFrameDurationEnabled() ? 8 : 4;
        const int availableN60 = drain ? rawAvailableN60 : std::max(0, rawAvailableN60 - vfrTailHold60);
        m_vfrRunStats.maxTimingCount = std::max(m_vfrRunStats.maxTimingCount, availableN60);
        const int vfrOutputDelay = switchSingleFrameDurationEnabled() ? 1 : 0;
        const int maxOutputFrames = std::min<int>((int)m_frameBuf.size() - vfrOutputDelay, KFM_MAX_OUTPUT_FRAMES);
        auto emitReadyPending = [&](int keepFrames) -> RGY_ERR {
            KfmProfileScope profile(m_kfmProfile, m_kfmProfile.emitPending, (int)m_pendingVfrOutputs.size());
            return emitPendingVfrOutputs(ppOutputFrames, pOutputFrameNum, queue, event, keepFrames);
        };
        auto ensureDeint60Range = [&](int n60begin, int n60end) -> RGY_ERR {
            return lazyDeint60 ? m_deint60Lane.ensureRange(n60begin, n60end, queue) : RGY_ERR_NONE;
        };
        sts = emitReadyPending(drain ? 0 : vfrOutputDelay);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        while (*pOutputFrameNum < maxOutputFrames) {
            trimSwitchSingleFrames();
            sts = prefetchContainsCombeMasks(rawAvailableN60, drain, queue, wait_events);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (branchNrEnabled(*prm) && prm->kfm.rff) {
                sts = ensureNrFilmPlanThrough(m_nextSwitchN60, drain, queue);
                if (sts == RGY_ERR_MORE_DATA) break;
                if (sts != RGY_ERR_NONE) return sts;
            }
            if (prm->kfm.rff && (m_nextSwitchN60 & 1) == 0) {
                const int rffSourceIndex = m_nextSwitchN60 >> 1;
                if (isRffProgressiveSource(rffSourceIndex, drain)) {
                    if (!drain && m_nextSwitchN60 + 2 >= availableN60) {
                        m_vfrRunStats.tailHoldBreaks++;
                        break;
                    }
                    RGYFrameInfo *out = nullptr;
                    KfmRffDirectOutput direct;
                    RGYOpenCLEvent outputEvent;
                    if (branchNrEnabled(*prm)) {
                        sts = planRffDirect24(direct, rffSourceIndex, m_nextSwitchN60, m_nextSwitchPts, true);
                        if (sts == RGY_ERR_NONE) {
                            auto timing = direct.timing;
                            sts = renderBranchNr(&out, timing, drain, false, queue, &outputEvent);
                        }
                        if (sts == RGY_ERR_NONE) sts = applyRffDirect24Properties(out, direct);
                        if (sts == RGY_ERR_NONE) writeFrameInfoDump("rff-direct", out, nullptr);
                    } else {
                        out = nextWorkFrame();
                        if (!out) return RGY_ERR_INVALID_CALL;
                        sts = prepareRffDirect24(direct, out, rffSourceIndex, m_nextSwitchN60, m_nextSwitchPts, true, queue, wait_events, &outputEvent);
                    }
                    if (sts == RGY_ERR_MORE_DATA) {
                        m_vfrRunStats.sourceMissingFallbackBreaks++;
                        break;
                    }
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    sts = queueVfrOutputFrame(out, queue, outputEvent);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }

                    m_nextSwitchPts = out->timestamp + out->duration;
                    commitRffDirect24(direct, m_nextSwitchPts);
                    m_nextSwitchN60 += 2;
                    sts = emitReadyPending(drain ? 0 : vfrOutputDelay);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    continue;
                }
            }
            KfmSwitchTiming outputTiming;
            {
                KfmProfileScope profile(m_kfmProfile, m_kfmProfile.deriveTimings, m_nextSwitchN60);
                if (!deriveSwitchTimingAt(outputTiming, m_nextSwitchN60, availableN60)) {
                    m_vfrRunStats.noTimingBreaks++;
                    break;
                }
            }
            if (!drain && outputTiming.start60 + outputTiming.duration60 >= availableN60) {
                m_vfrRunStats.tailHoldBreaks++;
                break;
            }
            const auto rawStart120 = [](const KfmSwitchTiming& timing) {
                return static_cast<int64_t>(timing.start60) * 2;
            };
            auto sourcePtsFrom120 = [&](const int64_t pos120) {
                if (m_sourceCache.empty()) {
                    return pos120;
                }
                const int64_t sourceIndex = pos120 >> 2;
                const int offset120 = static_cast<int>(pos120 & 3);
                const auto *source = findSourceByIndex(static_cast<int>(sourceIndex));
                const auto duration = sourceFrameDuration(source);
                if (!source || source->timestamp < 0) {
                    return (duration * pos120 + 2) / 4;
                }
                const int64_t sourceOffset120 = (sourceIndex - source->sourceIndex) * 4 + offset120;
                return source->timestamp + (duration * sourceOffset120 + 2) / 4;
            };
            const auto canUse120Cadence = [](bool prevIsFrame24, int prevDuration60, const KfmSwitchTiming& cur) {
                return prevIsFrame24 && cur.isFrame24
                    && prevDuration60 >= 2 && cur.duration60 >= 2
                    && prevDuration60 + cur.duration60 == 5;
            };
            int64_t outputStart120 = rawStart120(outputTiming);
            if (prm->kfm.is120
                && m_hasLastSwitchTiming
                && m_lastSwitchStart60 + m_lastSwitchDuration60 == outputTiming.start60
                && canUse120Cadence(m_lastSwitchIsFrame24, m_lastSwitchDuration60, outputTiming)) {
                outputStart120 = m_lastSwitchStart120 + 5;
            }
            int64_t nextStart120 = outputStart120 + outputTiming.duration60 * 2;
            KfmSwitchTiming nextTiming;
            if (deriveSwitchTimingAt(nextTiming, outputTiming.start60 + outputTiming.duration60, availableN60)) {
                nextStart120 = rawStart120(nextTiming);
                if (prm->kfm.is120 && canUse120Cadence(outputTiming.isFrame24, outputTiming.duration60, nextTiming)) {
                    nextStart120 = outputStart120 + 5;
                }
            }
            outputTiming.start120 = static_cast<int>(outputStart120);
            if (nextStart120 > outputStart120) {
                outputTiming.duration120 = static_cast<int>(nextStart120 - outputStart120);
            }
            const int copySourceIndex = outputTiming.baseType == KFM_FRAME_60 ? (outputTiming.start60 >> 1) : outputTiming.sourceIndex;
            const auto *source = findSourceByIndex(copySourceIndex);
            const auto *switchResult = &m_analyzerOutputResults[clamp(outputTiming.start60 / 10, 0, (int)m_analyzerOutputResults.size() - 1)];
            RGYOpenCLEvent outputEvent;
            RGYFrameInfo *out = nullptr;
            if (branchNrEnabled(*prm) && (outputTiming.baseType == KFM_FRAME_24 || outputTiming.baseType == KFM_FRAME_30)) {
                sts = renderBranchNr(&out, outputTiming, drain, false, queue, &outputEvent);
                if (sts == RGY_ERR_MORE_DATA) break;
                if (sts != RGY_ERR_NONE) return sts;
            } else if (outputTiming.baseType == KFM_FRAME_24) {
                const auto savedWorkBufferIndex = m_workBufferIndex;
                const auto savedTelecineSuperBufferIndex = m_telecineSuperBufferIndex;
                auto deint24 = nextWorkFrame();
                out = nextWorkFrame();
                if (!deint24 || !out) {
                    return RGY_ERR_INVALID_CALL;
                }

                const int superIndex = m_telecineSuperBufferIndex++ & 1;
                if (!m_telecineSuperFrames[superIndex]) {
                    auto superInfo = prm->frameOut;
                    superInfo.width = std::max(1, superInfo.width >> 1);
                    superInfo.height = std::max(1, superInfo.height >> 2);
                    m_telecineSuperFrames[superIndex] = m_cl->createFrameBuffer(superInfo);
                    if (!m_telecineSuperFrames[superIndex]) {
                        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM telecine-super frame.\n"));
                        return RGY_ERR_MEMORY_ALLOC;
                    }
                }
                auto super24 = &m_telecineSuperFrames[superIndex]->frame;

                // clean-superはsource cacheから直接作り、deint24画像を入力にしない。
                // count/mapを先に投入し、その待ちにweaveとcombe除去を重ねる。
                std::vector<RGYOpenCLEvent> superWaitEvents = wait_events;
                RGYOpenCLEvent superEvent;
                sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, outputTiming.frame24Index, super24, &super24, drain, queue, superWaitEvents, &superEvent);
                if (sts == RGY_ERR_MORE_DATA) {
                    m_vfrRunStats.moreData24SuperBreaks++;
                    m_workBufferIndex = savedWorkBufferIndex;
                    m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }

                std::vector<RGYOpenCLEvent> removeWaitEvents = superWaitEvents;
                if (superEvent() != nullptr) {
                    removeWaitEvents.push_back(superEvent);
                }
                RGYFrameInfo *superPrev24 = super24;
                RGYFrameInfo *superNext24 = super24;
                std::vector<RGYOpenCLEvent> maskWaitEvents = removeWaitEvents;
                auto ensureNeighborSuper = [&](int index, RGYFrameInfo **frame) -> RGY_ERR {
                    if (!m_telecineSuperNeighborFrames[index]
                        || m_telecineSuperNeighborFrames[index]->frame.width != super24->width
                        || m_telecineSuperNeighborFrames[index]->frame.height != super24->height
                        || m_telecineSuperNeighborFrames[index]->frame.csp != super24->csp) {
                        auto superInfo = *super24;
                        m_telecineSuperNeighborFrames[index] = m_cl->createFrameBuffer(superInfo);
                        if (!m_telecineSuperNeighborFrames[index]) {
                            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM telecine-super neighbor frame.\n"));
                            return RGY_ERR_MEMORY_ALLOC;
                        }
                    }
                    *frame = &m_telecineSuperNeighborFrames[index]->frame;
                    return RGY_ERR_NONE;
                };
                if (outputTiming.frame24Index > 0) {
                    RGYOpenCLEvent prevSuperEvent;
                    sts = ensureNeighborSuper(0, &superPrev24);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, outputTiming.frame24Index - 1, superPrev24, &superPrev24, true, queue, superWaitEvents, &prevSuperEvent);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    if (prevSuperEvent() != nullptr) {
                        maskWaitEvents.push_back(prevSuperEvent);
                    }
                }
                const int analyzed24Frames = (int)m_analyzerOutputResults.size() * 4;
                if (outputTiming.frame24Index + 1 < analyzed24Frames) {
                    RGYOpenCLEvent nextSuperEvent;
                    sts = ensureNeighborSuper(1, &superNext24);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, outputTiming.frame24Index + 1, superNext24, &superNext24, drain, queue, superWaitEvents, &nextSuperEvent);
                    if (sts == RGY_ERR_MORE_DATA) {
                        m_vfrRunStats.moreData24NextSuperBreaks++;
                        m_workBufferIndex = savedWorkBufferIndex;
                        m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                        break;
                    } else if (sts != RGY_ERR_NONE) {
                        return sts;
                    } else if (nextSuperEvent() != nullptr) {
                        maskWaitEvents.push_back(nextSuperEvent);
                    }
                } else if (!drain) {
                    m_vfrRunStats.frontier24Breaks++;
                    m_workBufferIndex = savedWorkBufferIndex;
                    m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                    break;
                }
                RGYFrameInfo *switchFlag = nullptr;
                RGYFrameInfo *containsCombe = nullptr;
                RGYFrameInfo *combeMask = nullptr;
                sts = ensureMaskBranchFrames(&switchFlag, &containsCombe, &combeMask, super24, _T("24p"));
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                RGYOpenCLEvent maskEvent;
                cl_uint containsCombeCount = 0;
                KfmContainsCombeReadback containsCombeReadback;
                const bool patchCombe24Enabled = kfmDeint60BranchEnabled() && outputTiming.frame24Index >= 0 && m_deint60Rtgmc && m_analyzer;
                const bool needsContainsCombeCount = switchSingleFrameDurationEnabled() || patchCombe24Enabled;
                const int maskDumpFrameIndex = super24->inputFrameId >= 0 ? super24->inputFrameId : m_timecodeFrameIndex;
                bool fullCombeMaskGenerated = !kfmUseLazyCombeMask()
                    || prm->kfm.debugStage == VppKfmDebugStage::CombeMask
                    || m_fpFrameInfo != nullptr
                    || stageDumpRequested(maskDumpFrameIndex);
                KfmMaskPrefetchEntry *prefetched24 = (!fullCombeMaskGenerated && needsContainsCombeCount)
                    ? findMaskPrefetchEntry(KFM_CLEAN_SUPER_24, outputTiming.frame24Index) : nullptr;
                if (prefetched24 && prefetched24->slot) {
                    switchFlag = &prefetched24->slot->switchFlagFrame->frame;
                    containsCombe = &prefetched24->slot->containsCombeFrame->frame;
                    maskEvent = prefetched24->maskEvent;
                } else {
                    sts = renderMaskBranch(switchFlag, containsCombe, combeMask, superPrev24, super24, superNext24, "switch-flag-min", "contains-combe", "combe-mask-min", fullCombeMaskGenerated, queue, maskWaitEvents, &maskEvent, needsContainsCombeCount ? &containsCombeReadback : nullptr);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                }
                if (fullCombeMaskGenerated && maskEvent() != nullptr) {
                    removeWaitEvents.push_back(maskEvent);
                }
                auto resolveContainsCombeDuration = [&]() -> RGY_ERR {
                    if (prefetched24) {
                        if (!prefetched24->resolved) {
                            auto readSts = resolveContainsCombeCount(prefetched24->readback, &prefetched24->count, queue);
                            if (readSts != RGY_ERR_NONE) {
                                return readSts;
                            }
                            prefetched24->resolved = true;
                        }
                        containsCombeCount = prefetched24->count;
                    } else {
                        auto readSts = resolveContainsCombeCount(containsCombeReadback, needsContainsCombeCount ? &containsCombeCount : nullptr, queue);
                        if (readSts != RGY_ERR_NONE) {
                            return readSts;
                        }
                    }
                    writeContainsCombeDump("24p", outputTiming, containsCombeCount, containsCombeCount > 0, switchResult);
                    if (containsCombeCount > 0) {
                        applyCombedSingleFrameDuration(outputTiming);
                    }
                    return RGY_ERR_NONE;
                };
                if (auto debugOut = kfmDebugStageFrame(prm->kfm.debugStage, switchFlag, containsCombe, combeMask)) {
                    const auto savedTelecine24Frame = m_nextTelecine24Frame;
                    const auto savedTelecine24Pts = m_nextTelecine24Pts;
                    RGYOpenCLEvent deintEvent;
                    sts = renderTelecine24(deint24, outputTiming.frame24Index, drain, queue, wait_events, &deintEvent);
                    m_nextTelecine24Frame = savedTelecine24Frame;
                    m_nextTelecine24Pts = savedTelecine24Pts;
                    if (sts == RGY_ERR_MORE_DATA) {
                        const auto cleanupSts = resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                        if (cleanupSts != RGY_ERR_NONE) { return cleanupSts; }
                        m_vfrRunStats.moreData24RenderBreaks++;
                        m_workBufferIndex = savedWorkBufferIndex;
                        m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                        break;
                    }
                    if (sts != RGY_ERR_NONE) {
                        resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                        return sts;
                    }
                    copyFramePropWithoutRes(debugOut, deint24);
                    debugOut->picstruct = RGY_PICSTRUCT_FRAME;
                    debugOut->flags = RGY_FRAME_FLAG_NONE;
                    out = debugOut;
                    outputEvent = maskEvent;
                    sts = resolveContainsCombeDuration();
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    if (!fullCombeMaskGenerated) {
                        m_kfmProfile.fullCombeMaskAvoided++;
                    }
                } else {
                    const auto savedTelecine24Frame = m_nextTelecine24Frame;
                    const auto savedTelecine24Pts = m_nextTelecine24Pts;
                    bool usedFused24 = false;
                    std::vector<RGYOpenCLEvent> fusedWaitEvents = removeWaitEvents;
                    fusedWaitEvents.insert(fusedWaitEvents.end(), wait_events.begin(), wait_events.end());
                    sts = renderTelecine24AndRemoveCombe(out, super24, outputTiming.frame24Index, drain, queue, fusedWaitEvents, &outputEvent, &usedFused24);
                    m_nextTelecine24Frame = savedTelecine24Frame;
                    m_nextTelecine24Pts = savedTelecine24Pts;
                    if (sts == RGY_ERR_MORE_DATA) {
                        const auto cleanupSts = resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                        if (cleanupSts != RGY_ERR_NONE) { return cleanupSts; }
                        m_vfrRunStats.moreData24RenderBreaks++;
                        m_workBufferIndex = savedWorkBufferIndex;
                        m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                        break;
                    }
                    if (sts != RGY_ERR_NONE) {
                        resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                        return sts;
                    }
                    if (!usedFused24) {
                        RGYOpenCLEvent deintEvent;
                        sts = renderTelecine24(deint24, outputTiming.frame24Index, drain, queue, wait_events, &deintEvent);
                        m_nextTelecine24Frame = savedTelecine24Frame;
                        m_nextTelecine24Pts = savedTelecine24Pts;
                        if (sts == RGY_ERR_MORE_DATA) {
                            const auto cleanupSts = resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                            if (cleanupSts != RGY_ERR_NONE) { return cleanupSts; }
                            m_vfrRunStats.moreData24RenderBreaks++;
                            m_workBufferIndex = savedWorkBufferIndex;
                            m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                            return sts;
                        }
                        if (deintEvent() != nullptr) {
                            removeWaitEvents.push_back(deintEvent);
                        }
                        sts = removeCombe24(out, deint24, super24, outputTiming.frame24Index, queue, removeWaitEvents, &outputEvent);
                        if (sts != RGY_ERR_NONE) {
                            resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                            return sts;
                        }
                    }
                    // 判定readback待ち中にも、先行投入したcombe除去を確実に進める。
                    sts = queue.flush();
                    if (sts != RGY_ERR_NONE) {
                        resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                        return sts;
                    }
                    sts = resolveContainsCombeDuration();
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    const int patchN60 = patchCombe24Enabled ? outputTiming.start60 : -1;
                    if (patchN60 >= 0 && containsCombeCount > 0) {
                        std::vector<RGYOpenCLEvent> patchWaitEvents = removeWaitEvents;
                        if (outputEvent() != nullptr) {
                            patchWaitEvents.push_back(outputEvent);
                        }
                        sts = ensureDeint60Range(patchN60, patchN60 + 1);
                        if (sts == RGY_ERR_MORE_DATA) {
                            m_vfrRunStats.moreData24PatchDeintBreaks++;
                            m_workBufferIndex = savedWorkBufferIndex;
                            m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        const auto *deint60 = findDeint60Frame(patchN60, &patchWaitEvents);
                        if (deint60 && deint60->ptr[0]) {
                            if (!fullCombeMaskGenerated) {
                                RGYOpenCLEvent fullMaskEvent;
                                sts = renderCombeMask(combeMask, switchFlag, super24, "combe-mask-min", queue, { maskEvent }, &fullMaskEvent);
                                if (sts != RGY_ERR_NONE) {
                                    return sts;
                                }
                                fullCombeMaskGenerated = true;
                                if (fullMaskEvent() != nullptr) {
                                    patchWaitEvents.push_back(fullMaskEvent);
                                }
                            }
                            const int patchIndex = m_patchCombeBufferIndex++ & 3;
                            if (!m_patchCombeFrames[patchIndex]
                                || m_patchCombeFrames[patchIndex]->frame.width != prm->frameOut.width
                                || m_patchCombeFrames[patchIndex]->frame.height != prm->frameOut.height
                                || m_patchCombeFrames[patchIndex]->frame.csp != prm->frameOut.csp) {
                                m_patchCombeFrames[patchIndex] = m_cl->createFrameBuffer(prm->frameOut);
                                if (!m_patchCombeFrames[patchIndex]) {
                                    AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM patch-combe frame.\n"));
                                    return RGY_ERR_MEMORY_ALLOC;
                                }
                            }
                            RGYOpenCLEvent patchEvent;
                            sts = patchCombe(&m_patchCombeFrames[patchIndex]->frame, out, deint60, combeMask, outputTiming.frame24Index, "patch-combe", queue, patchWaitEvents, &patchEvent);
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                            out = &m_patchCombeFrames[patchIndex]->frame;
                            outputEvent = patchEvent;
                        }
                    }
                    if (!fullCombeMaskGenerated) {
                        m_kfmProfile.fullCombeMaskAvoided++;
                    }
                }
                if (prm->kfm.ucf && m_analyzer && !m_analyzerOutputResults.empty() && outputTiming.frame24Index >= 0) {
                    try {
                        const int frame24Cycle = outputTiming.frame24Index / 4;
                        const auto& ucfResult = m_analyzerOutputResults[clamp(frame24Cycle, 0, (int)m_analyzerOutputResults.size() - 1)];
                        const auto frameInfo = m_analyzer->patterns().getFrame24(ucfResult.pattern, outputTiming.frame24Index);
                        std::vector<RGYOpenCLEvent> ucfWaitEvents;
                        if (outputEvent() != nullptr) {
                            ucfWaitEvents.push_back(outputEvent);
                        }
                        const int lastUcfN60 = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex + frameInfo.numFields - 2;
                        sts = resolveUcfNoiseResults((lastUcfN60 >> 1) + 1, queue);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        const auto ucf24Plan = planUcfDecomb24Frame(frameInfo);
                        if (ucf24Plan.type == KFM_UCF24_SELECT_FRAME && ucf24Plan.n60 >= 0) {
                            sts = ensureUcfRtgmcRange(ucf24Plan.lane, ucf24Plan.n60, ucf24Plan.n60 + 1, queue);
                            if (sts == RGY_ERR_MORE_DATA) {
                                m_workBufferIndex = savedWorkBufferIndex;
                                m_telecineSuperBufferIndex = savedTelecineSuperBufferIndex;
                                break;
                            }
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                        }
                        const auto ucf24 = selectUcfDecomb24Frame(frameInfo, out, &ucfWaitEvents);
                        if (ucf24.type == KFM_UCF24_SELECT_FRAME && ucf24.frame && ucf24.frame != out) {
                            auto ucfOut = nextWorkFrame();
                            if (!ucfOut) {
                                return RGY_ERR_INVALID_CALL;
                            }
                            RGYOpenCLEvent ucfEvent;
                            sts = m_cl->copyFrame(ucfOut, ucf24.frame, nullptr, queue, ucfWaitEvents, &ucfEvent, RGYFrameCopyMode::FRAME, "kfm.vfr.ucf24_copy");
                            if (sts != RGY_ERR_NONE) {
                                AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR UCF24 frame: %s.\n"), get_err_mes(sts));
                                return sts;
                            }
                            copyFramePropWithoutRes(ucfOut, out);
                            out = ucfOut;
                            outputEvent = ucfEvent;
                        } else if (ucf24.type == KFM_UCF24_SELECT_DWEAVE && ucf24.n60 >= 0) {
                            auto dweave = nextWorkFrame();
                            if (!dweave) {
                                return RGY_ERR_INVALID_CALL;
                            }
                            RGYOpenCLEvent dweaveEvent;
                            sts = renderDoubleWeaveFrame(dweave, ucf24.n60, 2, drain, queue, ucfWaitEvents, &dweaveEvent);
                            if (sts == RGY_ERR_MORE_DATA) {
                                sts = RGY_ERR_NONE;
                            } else if (sts != RGY_ERR_NONE) {
                                return sts;
                            } else {
                                const int ucfSuperIndex = m_telecineSuperBufferIndex++ & 1;
                                if (!m_telecineSuperFrames[ucfSuperIndex]) {
                                    auto superInfo = prm->frameOut;
                                    superInfo.width = std::max(1, superInfo.width >> 1);
                                    superInfo.height = std::max(1, superInfo.height >> 2);
                                    m_telecineSuperFrames[ucfSuperIndex] = m_cl->createFrameBuffer(superInfo);
                                    if (!m_telecineSuperFrames[ucfSuperIndex]) {
                                        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF24 dweave-super frame.\n"));
                                        return RGY_ERR_MEMORY_ALLOC;
                                    }
                                }
                                auto dweaveSuper = &m_telecineSuperFrames[ucfSuperIndex]->frame;
                                std::vector<RGYOpenCLEvent> dweaveSuperWaitEvents = ucfWaitEvents;
                                if (dweaveEvent() != nullptr) {
                                    dweaveSuperWaitEvents.push_back(dweaveEvent);
                                }
                                RGYOpenCLEvent dweaveSuperEvent;
                                sts = renderCleanSuperFields(dweaveSuper, ucf24.n60, ucf24.n60, ucf24.n60 >> 1, ucf24.n60, drain, queue, dweaveSuperWaitEvents, &dweaveSuperEvent);
                                if (sts == RGY_ERR_MORE_DATA) {
                                    sts = RGY_ERR_NONE;
                                } else if (sts != RGY_ERR_NONE) {
                                    return sts;
                                } else {
                                    writeFrameInfoDump("ucf24-dweave-super", dweaveSuper);
                                    sts = dumpStageFrame("ucf24-dweave-super", dweaveSuper, ucf24.n60, queue,
                                        (dweaveSuperEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ dweaveSuperEvent } : std::vector<RGYOpenCLEvent>());
                                    if (sts != RGY_ERR_NONE) {
                                        return sts;
                                    }
                                    auto ucfOut = nextWorkFrame();
                                    if (!ucfOut) {
                                        return RGY_ERR_INVALID_CALL;
                                    }
                                    std::vector<RGYOpenCLEvent> dweaveRemoveWaitEvents = ucfWaitEvents;
                                    if (dweaveEvent() != nullptr) {
                                        dweaveRemoveWaitEvents.push_back(dweaveEvent);
                                    }
                                    if (dweaveSuperEvent() != nullptr) {
                                        dweaveRemoveWaitEvents.push_back(dweaveSuperEvent);
                                    }
                                    RGYOpenCLEvent ucfEvent;
                                    sts = removeCombeFields(ucfOut, dweave, dweaveSuper, ucf24.n60, 2, ucf24.n60, "ucf24-dweave-remove-combe", queue, dweaveRemoveWaitEvents, &ucfEvent);
                                    if (sts != RGY_ERR_NONE) {
                                        return sts;
                                    }
                                    copyFramePropWithoutRes(ucfOut, out);
                                    out = ucfOut;
                                    outputEvent = ucfEvent;
                                }
                            }
                        }
                    } catch (...) {
                    }
                }
            } else if (outputTiming.baseType == KFM_FRAME_60) {
                std::vector<RGYOpenCLEvent> copyWaitEvents = wait_events;
                sts = ensureDeint60Range(outputTiming.start60, outputTiming.start60 + outputTiming.duration60);
                if (sts == RGY_ERR_MORE_DATA) {
                    m_vfrRunStats.moreData60EnsureBreaks++;
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                const auto *deint60Entry = findCachedDeint60Frame(m_deint60Lane, outputTiming.start60, &copyWaitEvents);
                if (!deint60Entry || !deint60Entry->frame || !deint60Entry->frame->frame.ptr[0]) {
                    m_vfrRunStats.missingDeint60Breaks++;
                    break;
                }
                if (prm->kfm.ucf) {
                    deint60Entry = selectUcfDecomb60Entry(outputTiming.start60, deint60Entry, &copyWaitEvents);
                }
                const auto *deint60 = &deint60Entry->frame->frame;
                const bool canZeroCopy60 = !m_nrFilter && !m_frameBuf.empty();
                if (canZeroCopy60) {
                    // キャッシュ済みdeint60フレームのshared_ptr参照を出力リングへ保持してGPUコピーを省く。
                    // RGYFrameInfoのみ独立コピーするため、timestamp/duration/dataList書換えは元キャッシュへ影響しない。
                    if (m_outputSharedSlots.size() != m_frameBuf.size()) {
                        m_outputSharedSlots.resize(m_frameBuf.size());
                    }
                    const int slotIdx = m_outputBufferIndex;
                    m_outputSharedSlots[slotIdx].owner = deint60Entry->frame;
                    m_outputSharedSlots[slotIdx].info = *deint60;
                    out = &m_outputSharedSlots[slotIdx].info;
                    outputEvent = deint60Entry->event;
                } else {
                    out = nextWorkFrame();
                    if (!out) {
                        return RGY_ERR_INVALID_CALL;
                    }
                    sts = m_cl->copyFrame(out, deint60, nullptr, queue, copyWaitEvents, &outputEvent, RGYFrameCopyMode::FRAME, "kfm.vfr.deint60_output");
                    if (sts != RGY_ERR_NONE) {
                        AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR deint60 frame: %s.\n"), get_err_mes(sts));
                        return sts;
                    }
                    copyFramePropWithoutRes(out, deint60);
                }
            } else if (outputTiming.baseType == KFM_FRAME_30) {
                if (!source || !source->frame || !source->frame->frame.ptr[0]) {
                    m_vfrRunStats.sourceMissing30Breaks++;
                    break;
                }
                std::vector<RGYOpenCLEvent> deintWaitEvents = wait_events;
                if (source->event() != nullptr) {
                    deintWaitEvents.push_back(source->event);
                }
                const bool canZeroCopy30 = !m_nrFilter && !m_frameBuf.empty();
                RGYFrameInfo *deint30 = nullptr;
                out = nullptr;
                bool deint30InfoDumped = false;
                auto dumpDeint30Info = [&]() {
                    if (deint30InfoDumped) { return; }
                    deint30InfoDumped = true;
                    if (!m_fpFrameInfo) { return; }
                    RGYFrameInfo dumpInfo = source->frame->frame;
                    dumpInfo.picstruct = RGY_PICSTRUCT_FRAME;
                    dumpInfo.flags = RGY_FRAME_FLAG_NONE;
                    attachSwitchFrameData(&dumpInfo, outputTiming, switchResult);
                    writeFrameInfoDump("deint30", &dumpInfo, switchResult);
                };

                RGYOpenCLEvent deintEvent;
                // canZeroCopy30でない場合(NR有効時等)のみ作業枠へコピーする。
                // 通常VFR出力ではm_outputSharedSlots経由でsource/UCFキャッシュを直接出力し、
                // patchCombe30もsourceを直接参照することで不要なGPUコピーを排除する。
                auto queueDeint30Copy = [&]() -> RGY_ERR {
                    if (deintEvent() != nullptr) { return RGY_ERR_NONE; }
                    if (!deint30) {
                        deint30 = nextWorkFrame();
                        if (!deint30) {
                            return RGY_ERR_INVALID_CALL;
                        }
                    }
                    auto copySts = m_cl->copyFrame(deint30, &source->frame->frame, nullptr, queue, deintWaitEvents, &deintEvent, RGYFrameCopyMode::FRAME, "kfm.vfr.deint30_source");
                    if (copySts != RGY_ERR_NONE) {
                        AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR deint30 frame: %s.\n"), get_err_mes(copySts));
                        return copySts;
                    }
                    copyFramePropWithoutRes(deint30, &source->frame->frame);
                    deint30->picstruct = RGY_PICSTRUCT_FRAME;
                    deint30->flags = RGY_FRAME_FLAG_NONE;
                    attachSwitchFrameData(deint30, outputTiming, switchResult);
                    writeFrameInfoDump("deint30", deint30, switchResult);
                    deint30InfoDumped = true;
                    return RGY_ERR_NONE;
                };

                const int superIndex = m_telecineSuperBufferIndex++ & 1;
                if (!m_telecineSuperFrames[superIndex]) {
                    auto superInfo = prm->frameOut;
                    superInfo.width = std::max(1, superInfo.width >> 1);
                    superInfo.height = std::max(1, superInfo.height >> 2);
                    m_telecineSuperFrames[superIndex] = m_cl->createFrameBuffer(superInfo);
                    if (!m_telecineSuperFrames[superIndex]) {
                        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM super30 frame.\n"));
                        return RGY_ERR_MEMORY_ALLOC;
                    }
                }
                RGYFrameInfo *super30 = &m_telecineSuperFrames[superIndex]->frame;
                RGYOpenCLEvent superEvent;
                const auto superSts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, outputTiming.sourceIndex, super30, &super30, drain, queue, deintWaitEvents, &superEvent);
                if (superSts != RGY_ERR_NONE && superSts != RGY_ERR_MORE_DATA) {
                    return superSts;
                }

                std::vector<RGYOpenCLEvent> copyWaitEvents;
                const bool patchCombe30Enabled = kfmDeint60BranchEnabled() && m_deint60Rtgmc;
                bool patched30 = false;
                bool baseCopyQueued30 = false;
                if (superSts == RGY_ERR_NONE) {
                    std::vector<RGYOpenCLEvent> maskWaitEvents;
                    if (superEvent() != nullptr) {
                        maskWaitEvents.push_back(superEvent);
                    }
                    RGYFrameInfo *superPrev30 = super30;
                    RGYFrameInfo *superNext30 = super30;
                    auto ensureNeighborSuper = [&](int index, RGYFrameInfo **frame) -> RGY_ERR {
                        if (!m_telecineSuperNeighborFrames[index]
                            || m_telecineSuperNeighborFrames[index]->frame.width != super30->width
                            || m_telecineSuperNeighborFrames[index]->frame.height != super30->height
                            || m_telecineSuperNeighborFrames[index]->frame.csp != super30->csp) {
                            auto superInfo = *super30;
                            m_telecineSuperNeighborFrames[index] = m_cl->createFrameBuffer(superInfo);
                            if (!m_telecineSuperNeighborFrames[index]) {
                                AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM super30 neighbor frame.\n"));
                                return RGY_ERR_MEMORY_ALLOC;
                            }
                        }
                        *frame = &m_telecineSuperNeighborFrames[index]->frame;
                        return RGY_ERR_NONE;
                    };
                    if (outputTiming.sourceIndex > 0) {
                        RGYFrameInfo *candidatePrev30 = nullptr;
                        RGYOpenCLEvent prevSuperEvent;
                        sts = ensureNeighborSuper(0, &candidatePrev30);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        sts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, outputTiming.sourceIndex - 1, candidatePrev30, &candidatePrev30, true, queue, deintWaitEvents, &prevSuperEvent);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        superPrev30 = candidatePrev30;
                        if (prevSuperEvent() != nullptr) {
                            maskWaitEvents.push_back(prevSuperEvent);
                        }
                    }
                    {
                        RGYFrameInfo *candidateNext30 = nullptr;
                        RGYOpenCLEvent nextSuperEvent;
                        sts = ensureNeighborSuper(1, &candidateNext30);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        sts = getCachedCleanSuper(KFM_CLEAN_SUPER_30, outputTiming.sourceIndex + 1, candidateNext30, &candidateNext30, drain, queue, deintWaitEvents, &nextSuperEvent);
                        if (sts != RGY_ERR_NONE && sts != RGY_ERR_MORE_DATA) {
                            return sts;
                        }
                        if (sts == RGY_ERR_NONE) {
                            superNext30 = candidateNext30;
                            if (nextSuperEvent() != nullptr) {
                                maskWaitEvents.push_back(nextSuperEvent);
                            }
                        }
                    }
                    RGYFrameInfo *switchFlag = nullptr;
                    RGYFrameInfo *containsCombe = nullptr;
                    RGYFrameInfo *combeMask = nullptr;
                    sts = ensureMaskBranchFrames(&switchFlag, &containsCombe, &combeMask, super30, _T("30p"));
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    RGYOpenCLEvent maskEvent;
                    cl_uint containsCombeCount = 0;
                    KfmContainsCombeReadback containsCombeReadback;
                    const bool needsContainsCombeCount = switchSingleFrameDurationEnabled() || patchCombe30Enabled;
                    const int maskDumpFrameIndex = super30->inputFrameId >= 0 ? super30->inputFrameId : m_timecodeFrameIndex;
                    bool fullCombeMaskGenerated = !kfmUseLazyCombeMask()
                        || m_fpFrameInfo != nullptr
                        || stageDumpRequested(maskDumpFrameIndex);
                    KfmMaskPrefetchEntry *prefetched30 = (!fullCombeMaskGenerated && needsContainsCombeCount)
                        ? findMaskPrefetchEntry(KFM_CLEAN_SUPER_30, outputTiming.sourceIndex) : nullptr;
                    if (prefetched30 && prefetched30->slot) {
                        switchFlag = &prefetched30->slot->switchFlagFrame->frame;
                        containsCombe = &prefetched30->slot->containsCombeFrame->frame;
                        maskEvent = prefetched30->maskEvent;
                    } else {
                        sts = renderMaskBranch(switchFlag, containsCombe, combeMask, superPrev30, super30, superNext30, "switch-flag30-min", "contains-combe30", "combe-mask30-min", fullCombeMaskGenerated, queue, maskWaitEvents, &maskEvent, needsContainsCombeCount ? &containsCombeReadback : nullptr);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                    }
                    if (fullCombeMaskGenerated && maskEvent() != nullptr) {
                        copyWaitEvents.push_back(maskEvent);
                    }
                    if (!canZeroCopy30) {
                        sts = queueDeint30Copy();
                        if (sts != RGY_ERR_NONE) {
                            resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                            return sts;
                        }
                        if (deintEvent() != nullptr) {
                            copyWaitEvents.push_back(deintEvent);
                        }
                        // UCF無効時のbase copyは、判定readbackを待たずにmain queueへ投入できる。
                        if (!prm->kfm.ucf) {
                            if (!out) {
                                out = nextWorkFrame();
                                if (!out) {
                                    resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                                    return RGY_ERR_INVALID_CALL;
                                }
                            }
                            sts = m_cl->copyFrame(out, deint30, nullptr, queue, copyWaitEvents, &outputEvent, RGYFrameCopyMode::FRAME, "kfm.vfr.deint30_output");
                            if (sts != RGY_ERR_NONE) {
                                AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR deint30 output frame: %s.\n"), get_err_mes(sts));
                                resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                                return sts;
                            }
                            copyFramePropWithoutRes(out, deint30);
                            baseCopyQueued30 = true;
                            // 判定readback待ち中にも、先行投入したbase copyを確実に進める。
                            sts = queue.flush();
                            if (sts != RGY_ERR_NONE) {
                                resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                                return sts;
                            }
                        }
                    } else {
                        dumpDeint30Info();
                    }
                    if (prefetched30) {
                        if (!prefetched30->resolved) {
                            sts = resolveContainsCombeCount(prefetched30->readback, &prefetched30->count, queue);
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                            prefetched30->resolved = true;
                        }
                        containsCombeCount = prefetched30->count;
                    } else {
                        sts = resolveContainsCombeCount(containsCombeReadback, needsContainsCombeCount ? &containsCombeCount : nullptr, queue);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                    }
                    writeContainsCombeDump("30p", outputTiming, containsCombeCount, containsCombeCount > 0, switchResult);
                    if (containsCombeCount > 0) {
                        applyCombedSingleFrameDuration(outputTiming);
                    }
                    if (patchCombe30Enabled && containsCombeCount > 0) {
                        std::vector<RGYOpenCLEvent> patchWaitEvents = copyWaitEvents;
                        if (canZeroCopy30) {
                            patchWaitEvents.insert(patchWaitEvents.end(), deintWaitEvents.begin(), deintWaitEvents.end());
                        }
                        if (outputEvent() != nullptr) {
                            patchWaitEvents.push_back(outputEvent);
                        }
                        const int patchN60 = outputTiming.start60;
                        sts = ensureDeint60Range(patchN60, patchN60 + 1);
                        if (sts == RGY_ERR_MORE_DATA) {
                            m_vfrRunStats.moreData30PatchDeintBreaks++;
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        const auto *deint60 = findDeint60Frame(patchN60, &patchWaitEvents);
                        if (!deint60 || !deint60->ptr[0]) {
                            m_vfrRunStats.missing30PatchDeintBreaks++;
                            break;
                        }
                        if (!fullCombeMaskGenerated) {
                            RGYOpenCLEvent fullMaskEvent;
                            sts = renderCombeMask(combeMask, switchFlag, super30, "combe-mask30-min", queue, { maskEvent }, &fullMaskEvent);
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                            fullCombeMaskGenerated = true;
                            if (fullMaskEvent() != nullptr) {
                                patchWaitEvents.push_back(fullMaskEvent);
                            }
                        }
                        if (!out) {
                            out = nextWorkFrame();
                            if (!out) {
                                return RGY_ERR_INVALID_CALL;
                            }
                        }
                        const RGYFrameInfo *patchBase = deint30 ? deint30 : &source->frame->frame;
                        sts = patchCombe(out, patchBase, deint60, combeMask, outputTiming.sourceIndex, "patch-combe30", queue, patchWaitEvents, &outputEvent);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        copyFramePropWithoutRes(out, patchBase);
                        patched30 = true;
                    }
                    if (!fullCombeMaskGenerated) {
                        m_kfmProfile.fullCombeMaskAvoided++;
                    }
                }
                if (!patched30) {
                    if (canZeroCopy30) {
                        dumpDeint30Info();
                        std::shared_ptr<RGYCLFrame> owner = source->frame;
                        RGYOpenCLEvent readyEv = source->event;
                        if (prm->kfm.ucf) {
                            sts = resolveUcfNoiseResults(outputTiming.sourceIndex, queue);
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                            const auto selection = planUcfDecomb30Frame(outputTiming.sourceIndex);
                            const KfmRtgmcLane *lane = nullptr;
                            if (selection.lane == KFM_UCF_LANE_BEFORE) {
                                lane = &m_before60Lane;
                            } else if (selection.lane == KFM_UCF_LANE_AFTER) {
                                lane = &m_after60Lane;
                            }
                            if (selection.type == KFM_UCF24_SELECT_FRAME && lane && selection.n60 >= 0) {
                                const auto *entry = findCachedDeint60Frame(*lane, selection.n60, nullptr);
                                if (entry && entry->frame && entry->frame->frame.ptr[0]) {
                                    owner = entry->frame;
                                    readyEv = entry->event;
                                }
                            }
                        }
                        // キャッシュ済みsource/UCFフレームのshared_ptr参照を出力リングへ保持してGPUコピーを省く。
                        if (m_outputSharedSlots.size() != m_frameBuf.size()) {
                            m_outputSharedSlots.resize(m_frameBuf.size());
                        }
                        const int slotIdx = m_outputBufferIndex;
                        m_outputSharedSlots[slotIdx].owner = owner;
                        m_outputSharedSlots[slotIdx].info = owner->frame;
                        out = &m_outputSharedSlots[slotIdx].info;
                        outputEvent = readyEv;
                    } else {
                        if (deintEvent() == nullptr) {
                            sts = queueDeint30Copy();
                            if (sts != RGY_ERR_NONE) { return sts; }
                            if (deintEvent() != nullptr) { copyWaitEvents.push_back(deintEvent); }
                        }
                        const RGYFrameInfo *ucf30 = deint30;
                        if (prm->kfm.ucf) {
                            sts = resolveUcfNoiseResults(outputTiming.sourceIndex, queue);
                            if (sts != RGY_ERR_NONE) {
                                return sts;
                            }
                            ucf30 = selectUcfDecomb30Frame(outputTiming.sourceIndex, deint30, &copyWaitEvents);
                        }
                        if (!baseCopyQueued30 && ucf30 == deint30) {
                            // 完成済みの同じwork画像はコピーせず、既存のpending/output枠へ移管する。
                            out = deint30;
                            outputEvent = deintEvent;
                        } else if (!baseCopyQueued30) {
                            if (!out) {
                                out = nextWorkFrame();
                                if (!out) {
                                    return RGY_ERR_INVALID_CALL;
                                }
                            }
                            sts = m_cl->copyFrame(out, ucf30, nullptr, queue, copyWaitEvents, &outputEvent, RGYFrameCopyMode::FRAME, "kfm.vfr.deint30_output");
                            if (sts != RGY_ERR_NONE) {
                                AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR deint30 output frame: %s.\n"), get_err_mes(sts));
                                return sts;
                            }
                            copyFramePropWithoutRes(out, ucf30);
                        }
                    }
                }
            } else {
                if (!source || !source->frame || !source->frame->frame.ptr[0]) {
                    m_vfrRunStats.sourceMissingFallbackBreaks++;
                    break;
                }
                std::vector<RGYOpenCLEvent> copyWaitEvents = wait_events;
                if (source->event() != nullptr) {
                    copyWaitEvents.push_back(source->event);
                }
                out = nextWorkFrame();
                if (!out) {
                    return RGY_ERR_INVALID_CALL;
                }
                sts = m_cl->copyFrame(out, &source->frame->frame, nullptr, queue, copyWaitEvents, &outputEvent, RGYFrameCopyMode::FRAME, "kfm.vfr.fallback_output");
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM VFR fallback frame: %s.\n"), get_err_mes(sts));
                    return sts;
                }
                copyFramePropWithoutRes(out, &source->frame->frame);
            }
            if (outputTiming.duration60 == 1) {
                outputStart120 = rawStart120(outputTiming);
                outputTiming.start120 = static_cast<int>(outputStart120);
                outputTiming.duration120 = 2;
            }
            const auto outputEnd120 = static_cast<int64_t>(outputTiming.start120) + outputTiming.duration120;
            bool settlePtsOffset = m_switchPtsOffset != 0 && outputTiming.duration60 >= 2;
            const auto baseStartPts = sourcePtsFrom120(outputTiming.start120);
            const auto baseEndPts = sourcePtsFrom120(outputEnd120);
            const auto outputStartPts = baseStartPts + m_switchPtsOffset;
            auto outputEndPts = baseEndPts + (settlePtsOffset ? 0 : m_switchPtsOffset);
            const int64_t frameDurationNumerator = static_cast<int64_t>(prm->timebase.d()) * 1001;
            const int64_t frameDurationDenominator = static_cast<int64_t>(prm->timebase.n()) * 60000;
            const int64_t minOutputDuration = prm->kfm.rff && frameDurationDenominator > 0
                ? std::max<int64_t>(1, (frameDurationNumerator + frameDurationDenominator / 2) / frameDurationDenominator)
                : 1;
            out->timestamp = std::max(outputStartPts, m_nextSwitchPts);
            if (settlePtsOffset && outputEndPts - out->timestamp < minOutputDuration) {
                settlePtsOffset = false;
                outputEndPts = baseEndPts + m_switchPtsOffset;
            }
            if (outputEndPts - out->timestamp < minOutputDuration && out->timestamp > outputStartPts) {
                const auto clampedOffset = out->timestamp - outputStartPts;
                m_switchPtsOffset += clampedOffset;
                outputEndPts += clampedOffset;
            }
            out->duration = std::max<int64_t>(minOutputDuration, outputEndPts - out->timestamp);
            out->picstruct = RGY_PICSTRUCT_FRAME;
            out->flags = RGY_FRAME_FLAG_NONE;
            attachSwitchFrameData(out, outputTiming, switchResult);
            sts = queueVfrOutputFrame(out, queue, outputEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            m_nextSwitchPts = out->timestamp + out->duration;
            if (settlePtsOffset) {
                m_switchPtsOffset = 0;
            }
            m_hasLastSwitchTiming = true;
            m_lastSwitchStart60 = outputTiming.start60;
            m_lastSwitchDuration60 = outputTiming.duration60;
            m_lastSwitchStart120 = outputStart120;
            m_lastSwitchIsFrame24 = outputTiming.isFrame24;
            m_nextSwitchN60 += outputTiming.duration60;
            sts = emitReadyPending(drain ? 0 : vfrOutputDelay);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        sts = prefetchContainsCombeMasks(rawAvailableN60, drain, queue, wait_events);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (*pOutputFrameNum == 0 && !m_pendingVfrOutputs.empty()) {
            sts = emitReadyPending(drain ? 0 : (int)m_pendingVfrOutputs.size() - 1);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (drain && *pOutputFrameNum < maxOutputFrames && !m_pendingVfrOutputs.empty()) {
            sts = emitReadyPending(0);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (drain && m_pendingVfrOutputs.empty() && m_nextSwitchN60 >= m_cachedSourceFrames * 2) {
            writeSwitchTimingDump();
            if (*pOutputFrameNum == 0) {
                sts = drainNrFilter(ppOutputFrames, pOutputFrameNum, queue, event);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        recordVfrRunStats();
        if (event && *pOutputFrameNum > 0 && !m_outputSharedSlots.empty()) {
            // 最後がゼロコピー出力の場合、キャッシュ生成時のイベントでは今回の他の出力完了を保証できない。
            const auto *last = ppOutputFrames[*pOutputFrameNum - 1];
            if (std::any_of(m_outputSharedSlots.begin(), m_outputSharedSlots.end(),
                [last](const KfmOutputSharedSlot& slot) { return &slot.info == last; })) {
                return queue.getmarker(*event);
            }
        }
        return RGY_ERR_NONE;
    }

    if (prm->kfm.mode == VppKfmMode::P24) {
        auto sts = RGY_ERR_NONE;
        if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
            sts = analyzeAvailableSource(true, queue);
        } else {
            sts = cacheSourceFrame(pInputFrame, queue, wait_events);
        }
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        const bool lazyDeint60 = lazyDeint60Enabled(*prm);
        sts = lazyDeint60
            ? ((pInputFrame && pInputFrame->ptr[0]) ? m_deint60Lane.feedHot(queue) : RGY_ERR_NONE)
            : ((pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) ? drainDeint60Branch(queue) : runDeint60Branch(pInputFrame, queue, wait_events));
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (!lazyDeint60 && prm->kfm.ucf && m_deint60Rtgmc) {
            for (auto &captured : m_deint60Rtgmc->getCapturedIntermediates()) {
                if (m_before60Rtgmc) m_before60Rtgmc->pushIntermediateInput(captured);
                if (m_after60Rtgmc) m_after60Rtgmc->pushIntermediateInput(captured);
            }
            m_deint60Rtgmc->clearCapturedIntermediates();
        }
        if (prm->kfm.ucf) {
            // lazy時のbefore60/after60レーンはensureUcfRtgmcRangeで必要な区間だけfeed/drainする。
            // ここで全入力をfeedすると、需要側が別区間をfeedしているRTGMCに無関係なフレームが混ざり、
            // 終端のdrainで既にsourceキャッシュから外れた古いフレームが出てきてエラーになる。
            sts = lazyDeint60
                ? runUcfNoiseAnalysisFromSource(pInputFrame, queue, wait_events)
                : runUcfRtgmcBranches(pInputFrame, queue, wait_events);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
                sts = resolveAllUcfNoiseResults(queue);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }

        *pOutputFrameNum = 0;
        const bool drain = pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr;
        const int rawAvailableN60 = drain
            ? m_cachedSourceFrames * 2
            : std::min(m_cachedSourceFrames * 2, static_cast<int>(m_analyzerOutputResults.size()) * 10);
        const int availableN60 = drain ? rawAvailableN60 : std::max(0, rawAvailableN60 - 4);
        const int maxOutputFrames = std::min<int>((int)m_frameBuf.size(), KFM_MAX_OUTPUT_FRAMES);
        auto emitTelecine24Hold = [&](int boundaryN60, const KfmSwitchTiming& timing, const char *stage) -> RGY_ERR {
            const int boundaryField = std::max(0, boundaryN60 - 1);
            if (lazyDeint60) {
                auto holdSts = m_deint60Lane.ensureRange(boundaryField, boundaryField + 1, queue);
                if (holdSts != RGY_ERR_NONE) {
                    return holdSts;
                }
            }
            std::vector<RGYOpenCLEvent> holdWaitEvents = wait_events;
            const RGYFrameInfo *holdFrame = findDeint60Frame(boundaryField, &holdWaitEvents);
            if (!holdFrame || !holdFrame->ptr[0]) {
                const auto *source = findSourceByIndex(boundaryField >> 1);
                if (source && source->frame && source->frame->frame.ptr[0]) {
                    holdFrame = &source->frame->frame;
                    if (source->event() != nullptr) {
                        holdWaitEvents.push_back(source->event);
                    }
                }
            }
            if (!holdFrame || !holdFrame->ptr[0]) {
                return RGY_ERR_MORE_DATA;
            }
            auto out = nextWorkFrame();
            if (!out) {
                return RGY_ERR_INVALID_CALL;
            }
            RGYOpenCLEvent outputEvent;
            auto holdSts = m_cl->copyFrame(out, holdFrame, nullptr, queue, holdWaitEvents, &outputEvent, RGYFrameCopyMode::FRAME, "kfm.p24.rff_boundary");
            if (holdSts != RGY_ERR_NONE) {
                return holdSts;
            }
            copyFramePropWithoutRes(out, holdFrame);
            out->timestamp = m_nextSwitchPts;
            out->duration = std::max<int64_t>(1,
                rffFilmOffset(m_nextTelecine24Frame + 1) - rffFilmOffset(m_nextTelecine24Frame));
            out->picstruct = RGY_PICSTRUCT_FRAME;
            out->flags = RGY_FRAME_FLAG_NONE;
            const RGYKFM::KFMResult *result = nullptr;
            if (!m_analyzerOutputResults.empty()) {
                result = &m_analyzerOutputResults[clamp(timing.frame24Index / 4, 0, static_cast<int>(m_analyzerOutputResults.size()) - 1)];
            }
            attachSwitchFrameData(out, timing, result);
            writeFrameInfoDump(stage, out, result);
            holdSts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, queue, outputEvent, event);
            if (holdSts != RGY_ERR_NONE) {
                return holdSts;
            }
            m_nextSwitchPts = out->timestamp + out->duration;
            m_nextTelecine24Pts = m_nextSwitchPts;
            m_telecine24OutputDurations.push_back(std::max(1, timing.duration60));
            m_nextTelecine24Frame++;
            return RGY_ERR_NONE;
        };
        while (*pOutputFrameNum < maxOutputFrames && m_nextSwitchN60 < availableN60) {
            if (branchNrEnabled(*prm) && prm->kfm.rff) {
                sts = ensureNrFilmPlanThrough(m_nextSwitchN60, drain, queue);
                if (sts == RGY_ERR_MORE_DATA) break;
                if (sts != RGY_ERR_NONE) return sts;
            }
            if (prm->kfm.rff && (m_nextSwitchN60 & 1) == 0) {
                const int rffSourceIndex = m_nextSwitchN60 >> 1;
                if (isRffProgressiveSource(rffSourceIndex, drain)) {
                    if (!drain && m_nextSwitchN60 + 2 >= availableN60) {
                        break;
                    }
                    RGYFrameInfo *out = nullptr;
                    KfmRffDirectOutput direct;
                    RGYOpenCLEvent outputEvent;
                    if (branchNrEnabled(*prm)) {
                        sts = planRffDirect24(direct, rffSourceIndex, m_nextSwitchN60, m_nextSwitchPts, false);
                        if (sts == RGY_ERR_NONE) {
                            auto timing = direct.timing;
                            sts = renderBranchNr(&out, timing, drain, true, queue, &outputEvent);
                        }
                        if (sts == RGY_ERR_NONE) sts = applyRffDirect24Properties(out, direct);
                        if (sts == RGY_ERR_NONE) writeFrameInfoDump("rff-direct", out, nullptr);
                    } else {
                        out = nextWorkFrame();
                        if (!out) return RGY_ERR_INVALID_CALL;
                        sts = prepareRffDirect24(direct, out, rffSourceIndex, m_nextSwitchN60, m_nextSwitchPts, false, queue, wait_events, &outputEvent);
                    }
                    if (sts == RGY_ERR_MORE_DATA) {
                        break;
                    }
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, queue, outputEvent, event);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    m_nextSwitchPts = out->timestamp + out->duration;
                    m_nextTelecine24Pts = m_nextSwitchPts;
                    commitRffDirect24(direct, m_nextSwitchPts);
                    m_nextSwitchN60 += 2;
                    m_telecine24OutputDurations.push_back(direct.timing.duration60);
                    m_nextTelecine24Frame++;
                    continue;
                }
            }

            KfmSwitchTiming outputTiming;
            const bool afterRff = m_rffPrevSourceIndex >= 0 && m_nextSwitchN60 == (m_rffPrevSourceIndex + 1) * 2;
            if (!deriveTelecine24TimingAt(outputTiming, m_nextSwitchN60, availableN60, afterRff)) {
                const int remaining60 = availableN60 - m_nextSwitchN60;
                if (drain && remaining60 > 0 && !m_analyzerOutputResults.empty()) {
                    // 解析済み最終cycleの位相を延長し、未消費の末尾fieldに対応する次の24p planを生成する。
                    const int frame24Index = static_cast<int>(m_analyzerOutputResults.size()) * 4;
                    const auto& result = m_analyzerOutputResults.back();
                    try {
                        const auto info = m_analyzer->patterns().getFrame24(result.pattern, frame24Index);
                        const int firstField = info.cycleIndex * 10 + info.fieldStartIndex;
                        outputTiming.start60 = m_nextSwitchN60;
                        outputTiming.start120 = m_nextSwitchN60 * 2;
                        outputTiming.sourceIndex = (firstField & ~1) >> 1;
                        outputTiming.frame24Index = frame24Index;
                        outputTiming.baseType = KFM_FRAME_24;
                        outputTiming.sourceStart = outputTiming.sourceIndex;
                        outputTiming.numSourceFrames = 1;
                        outputTiming.duration60 = remaining60;
                        outputTiming.duration120 = remaining60 * 2;
                        outputTiming.isFrame24 = true;
                        outputTiming.isFrame60 = false;
                    } catch (...) {
                        m_nextSwitchN60 = availableN60;
                        break;
                    }
                } else if (drain) {
                    m_nextSwitchN60 = availableN60;
                    break;
                } else {
                    break;
                }
            }
            int rffBoundaryN60 = -1;
            int nextRffN60 = -1;
            for (int candidateRffN60 = (m_nextSwitchN60 + 2) & ~1;
                candidateRffN60 <= outputTiming.start60 + outputTiming.duration60; candidateRffN60 += 2) {
                if (isRffProgressiveSource(candidateRffN60 >> 1, drain)) {
                    nextRffN60 = candidateRffN60;
                    break;
                }
            }
            if (nextRffN60 >= 0) {
                const auto *rffSource = findSourceByIndexExact(nextRffN60 >> 1);
                const int64_t targetSlot = rffSource && rffSource->timestamp >= 0
                    ? p24SlotAtInputPts(rffSource->timestamp)
                    : m_nextTelecine24Frame + 1;
                if (m_nextTelecine24Frame >= targetSlot) {
                    m_nextSwitchN60 = nextRffN60;
                    continue;
                }
                if (nextRffN60 < outputTiming.start60 + outputTiming.duration60
                    || targetSlot - m_nextTelecine24Frame > 1) {
                    rffBoundaryN60 = nextRffN60;
                    outputTiming.duration60 = nextRffN60 - outputTiming.start60;
                    outputTiming.duration120 = outputTiming.duration60 * 2;
                }
            }
            if (drain && nextRffN60 < 0
                && outputTiming.start60 + outputTiming.duration60 >= availableN60
                && m_p24InputEndPts >= m_p24InputOriginPts
                && m_nextTelecine24Frame >= p24SlotAtInputPts(m_p24InputEndPts)) {
                m_nextSwitchN60 = availableN60;
                break;
            }
            if (!drain && outputTiming.start60 + outputTiming.duration60 >= availableN60) {
                break;
            }
            const int frame24Index = outputTiming.frame24Index;
            if (rffBoundaryN60 >= 0) {
                sts = emitTelecine24Hold(rffBoundaryN60, outputTiming, "rff-boundary");
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                const auto *rffSource = findSourceByIndexExact(rffBoundaryN60 >> 1);
                const int64_t targetSlot = rffSource && rffSource->timestamp >= 0
                    ? p24SlotAtInputPts(rffSource->timestamp)
                    : m_nextTelecine24Frame;
                if (m_nextTelecine24Frame >= targetSlot) {
                    m_nextSwitchN60 = rffBoundaryN60;
                }
                continue;
            }
            RGYFrameInfo *out = nullptr;
            RGYOpenCLEvent outputEvent;
            if (branchNrEnabled(*prm)) {
                sts = renderBranchNr(&out, outputTiming, drain, true, queue, &outputEvent);
                if (sts == RGY_ERR_MORE_DATA) break;
                if (sts != RGY_ERR_NONE) return sts;
            } else {
            auto deint24 = nextWorkFrame();
            out = nextWorkFrame();
            if (!deint24 || !out) {
                return RGY_ERR_INVALID_CALL;
            }

            const int superIndex = m_telecineSuperBufferIndex++ & 1;
            if (!m_telecineSuperFrames[superIndex]) {
                auto superInfo = prm->frameOut;
                superInfo.width = std::max(1, superInfo.width >> 1);
                superInfo.height = std::max(1, superInfo.height >> 2);
                m_telecineSuperFrames[superIndex] = m_cl->createFrameBuffer(superInfo);
                if (!m_telecineSuperFrames[superIndex]) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM telecine-super frame.\n"));
                    return RGY_ERR_MEMORY_ALLOC;
                }
            }
            auto super24 = &m_telecineSuperFrames[superIndex]->frame;

            RGYOpenCLEvent deintEvent;
            sts = renderTelecine24(deint24, frame24Index, drain, queue, wait_events, &deintEvent);
            if (sts == RGY_ERR_MORE_DATA) {
                break;
            }
            if (sts != RGY_ERR_NONE) {
                return sts;
            }

            std::vector<RGYOpenCLEvent> superWaitEvents;
            if (deintEvent() != nullptr) {
                superWaitEvents.push_back(deintEvent);
            }
            RGYOpenCLEvent superEvent;
            sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, frame24Index, super24, &super24, drain, queue, superWaitEvents, &superEvent);
            if (sts == RGY_ERR_MORE_DATA) {
                break;
            }
            if (sts != RGY_ERR_NONE) {
                return sts;
            }

            std::vector<RGYOpenCLEvent> removeWaitEvents = superWaitEvents;
            if (superEvent() != nullptr) {
                removeWaitEvents.push_back(superEvent);
            }
            RGYFrameInfo *superPrev24 = super24;
            RGYFrameInfo *superNext24 = super24;
            std::vector<RGYOpenCLEvent> maskWaitEvents = removeWaitEvents;
            auto ensureNeighborSuper = [&](int index, RGYFrameInfo **frame) -> RGY_ERR {
                if (!m_telecineSuperNeighborFrames[index]
                    || m_telecineSuperNeighborFrames[index]->frame.width != super24->width
                    || m_telecineSuperNeighborFrames[index]->frame.height != super24->height
                    || m_telecineSuperNeighborFrames[index]->frame.csp != super24->csp) {
                    auto superInfo = *super24;
                    m_telecineSuperNeighborFrames[index] = m_cl->createFrameBuffer(superInfo);
                    if (!m_telecineSuperNeighborFrames[index]) {
                        AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM telecine-super neighbor frame.\n"));
                        return RGY_ERR_MEMORY_ALLOC;
                    }
                }
                *frame = &m_telecineSuperNeighborFrames[index]->frame;
                return RGY_ERR_NONE;
            };
            if (frame24Index > 0 && !afterRff) {
                RGYOpenCLEvent prevSuperEvent;
                sts = ensureNeighborSuper(0, &superPrev24);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, frame24Index - 1, superPrev24, &superPrev24, true, queue, superWaitEvents, &prevSuperEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                if (prevSuperEvent() != nullptr) {
                    maskWaitEvents.push_back(prevSuperEvent);
                }
            }
            const int nextTimingN60 = outputTiming.start60 + outputTiming.duration60;
            const bool nextIsRff = prm->kfm.rff && (nextTimingN60 & 1) == 0 && isRffProgressiveSource(nextTimingN60 >> 1, drain);
            if (!nextIsRff && frame24Index + 1 < static_cast<int>(m_analyzerOutputResults.size()) * 4) {
                RGYOpenCLEvent nextSuperEvent;
                sts = ensureNeighborSuper(1, &superNext24);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                sts = getCachedCleanSuper(KFM_CLEAN_SUPER_24, frame24Index + 1, superNext24, &superNext24, drain, queue, superWaitEvents, &nextSuperEvent);
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                if (nextSuperEvent() != nullptr) {
                    maskWaitEvents.push_back(nextSuperEvent);
                }
            } else if (!nextIsRff && !drain) {
                break;
            }
            RGYFrameInfo *switchFlag = nullptr;
            RGYFrameInfo *containsCombe = nullptr;
            RGYFrameInfo *combeMask = nullptr;
            sts = ensureMaskBranchFrames(&switchFlag, &containsCombe, &combeMask, super24, _T("24p"));
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            RGYOpenCLEvent maskEvent;
            cl_uint containsCombeCount = 0;
            KfmContainsCombeReadback containsCombeReadback;
            const bool patchCombe24Enabled = kfmDeint60BranchEnabled() && m_deint60Rtgmc && m_analyzer;
            const bool needsContainsCombeCount = patchCombe24Enabled && prm->kfm.debugStage == VppKfmDebugStage::None;
            const int maskDumpFrameIndex = super24->inputFrameId >= 0 ? super24->inputFrameId : frame24Index;
            bool fullCombeMaskGenerated = !kfmUseLazyCombeMask()
                || prm->kfm.debugStage == VppKfmDebugStage::CombeMask
                || m_fpFrameInfo != nullptr
                || stageDumpRequested(maskDumpFrameIndex);
            sts = renderMaskBranch(switchFlag, containsCombe, combeMask, superPrev24, super24, superNext24,
                "switch-flag-min", "contains-combe", "combe-mask-min", fullCombeMaskGenerated,
                queue, maskWaitEvents, &maskEvent, needsContainsCombeCount ? &containsCombeReadback : nullptr);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (fullCombeMaskGenerated && maskEvent() != nullptr) {
                removeWaitEvents.push_back(maskEvent);
            }
            if (auto debugOut = kfmDebugStageFrame(prm->kfm.debugStage, switchFlag, containsCombe, combeMask)) {
                copyFramePropWithoutRes(debugOut, deint24);
                debugOut->picstruct = RGY_PICSTRUCT_FRAME;
                debugOut->flags = RGY_FRAME_FLAG_NONE;
                out = debugOut;
                outputEvent = maskEvent;
            } else {
                sts = removeCombe24(out, deint24, super24, frame24Index, queue, removeWaitEvents, &outputEvent);
                if (sts != RGY_ERR_NONE) {
                    resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                    return sts;
                }
                if (needsContainsCombeCount) {
                    // 判定のreadback待ち中にも、先行投入したcombe除去を進める。
                    sts = queue.flush();
                    if (sts != RGY_ERR_NONE) {
                        resolveContainsCombeCount(containsCombeReadback, nullptr, queue);
                        return sts;
                    }
                    sts = resolveContainsCombeCount(containsCombeReadback, &containsCombeCount, queue);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                }
                int patchN60 = -1;
                if (patchCombe24Enabled && containsCombeCount > 0) {
                    patchN60 = telecine24PatchN60(frame24Index);
                }
                if (patchN60 >= 0) {
                    if (lazyDeint60) {
                        sts = m_deint60Lane.ensureRange(patchN60, patchN60 + 1, queue);
                        if (sts == RGY_ERR_MORE_DATA) {
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                    }
                    std::vector<RGYOpenCLEvent> patchWaitEvents = removeWaitEvents;
                    if (outputEvent() != nullptr) {
                        patchWaitEvents.push_back(outputEvent);
                    }
                    if (!fullCombeMaskGenerated) {
                        RGYOpenCLEvent fullMaskEvent;
                        sts = renderCombeMask(combeMask, switchFlag, super24, "combe-mask-min", queue, { maskEvent }, &fullMaskEvent);
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                        fullCombeMaskGenerated = true;
                        if (fullMaskEvent() != nullptr) {
                            patchWaitEvents.push_back(fullMaskEvent);
                        }
                    }
                    const auto *deint60 = findDeint60Frame(patchN60, &patchWaitEvents);
                    if (!deint60 || !deint60->ptr[0]) {
                        break;
                    }
                    const int patchIndex = m_patchCombeBufferIndex++ & 3;
                    if (!m_patchCombeFrames[patchIndex]
                        || m_patchCombeFrames[patchIndex]->frame.width != prm->frameOut.width
                        || m_patchCombeFrames[patchIndex]->frame.height != prm->frameOut.height
                        || m_patchCombeFrames[patchIndex]->frame.csp != prm->frameOut.csp) {
                        m_patchCombeFrames[patchIndex] = m_cl->createFrameBuffer(prm->frameOut);
                        if (!m_patchCombeFrames[patchIndex]) {
                            AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM patch-combe frame.\n"));
                            return RGY_ERR_MEMORY_ALLOC;
                        }
                    }
                    RGYOpenCLEvent patchEvent;
                    sts = patchCombe(&m_patchCombeFrames[patchIndex]->frame, out, deint60, combeMask, frame24Index, "patch-combe", queue, patchWaitEvents, &patchEvent);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    out = &m_patchCombeFrames[patchIndex]->frame;
                    outputEvent = patchEvent;
                }
                if (!fullCombeMaskGenerated) {
                    m_kfmProfile.fullCombeMaskAvoided++;
                }
            }
            if (prm->kfm.ucf && m_analyzer && !m_analyzerOutputResults.empty()) {
                try {
                    const int frame24Cycle = frame24Index / 4;
                    const auto& ucfResult = m_analyzerOutputResults[clamp(frame24Cycle, 0, (int)m_analyzerOutputResults.size() - 1)];
                    const auto frameInfo = m_analyzer->patterns().getFrame24(ucfResult.pattern, frame24Index);
                    std::vector<RGYOpenCLEvent> ucfWaitEvents;
                    if (outputEvent() != nullptr) {
                        ucfWaitEvents.push_back(outputEvent);
                    }
                    const int lastUcfN60 = frameInfo.cycleIndex * 10 + frameInfo.fieldStartIndex + frameInfo.numFields - 2;
                    sts = resolveUcfNoiseResults((lastUcfN60 >> 1) + 1, queue);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    const auto ucf24Plan = planUcfDecomb24Frame(frameInfo);
                    if (ucf24Plan.type == KFM_UCF24_SELECT_FRAME && ucf24Plan.n60 >= 0) {
                        sts = ensureUcfRtgmcRange(ucf24Plan.lane, ucf24Plan.n60, ucf24Plan.n60 + 1, queue);
                        if (sts == RGY_ERR_MORE_DATA) {
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            return sts;
                        }
                    }
                    const auto ucf24 = selectUcfDecomb24Frame(frameInfo, out, &ucfWaitEvents);
                    if (ucf24.type == KFM_UCF24_SELECT_FRAME && ucf24.frame && ucf24.frame != out) {
                        auto ucfOut = nextWorkFrame();
                        if (!ucfOut) {
                            return RGY_ERR_INVALID_CALL;
                        }
                        RGYOpenCLEvent ucfEvent;
                        sts = m_cl->copyFrame(ucfOut, ucf24.frame, nullptr, queue, ucfWaitEvents, &ucfEvent, RGYFrameCopyMode::FRAME, "kfm.p24.ucf24_copy");
                        if (sts != RGY_ERR_NONE) {
                            AddMessage(RGY_LOG_ERROR, _T("failed to copy KFM UCF24 frame: %s.\n"), get_err_mes(sts));
                            return sts;
                        }
                        copyFramePropWithoutRes(ucfOut, out);
                        out = ucfOut;
                        outputEvent = ucfEvent;
                    } else if (ucf24.type == KFM_UCF24_SELECT_DWEAVE && ucf24.n60 >= 0) {
                        auto dweave = nextWorkFrame();
                        if (!dweave) {
                            return RGY_ERR_INVALID_CALL;
                        }
                        RGYOpenCLEvent dweaveEvent;
                        sts = renderDoubleWeaveFrame(dweave, ucf24.n60, 2, drain, queue, ucfWaitEvents, &dweaveEvent);
                        if (sts == RGY_ERR_MORE_DATA) {
                            sts = RGY_ERR_NONE;
                        } else if (sts != RGY_ERR_NONE) {
                            return sts;
                        } else {
                            const int ucfSuperIndex = m_telecineSuperBufferIndex++ & 1;
                            if (!m_telecineSuperFrames[ucfSuperIndex]) {
                                auto superInfo = prm->frameOut;
                                superInfo.width = std::max(1, superInfo.width >> 1);
                                superInfo.height = std::max(1, superInfo.height >> 2);
                                m_telecineSuperFrames[ucfSuperIndex] = m_cl->createFrameBuffer(superInfo);
                                if (!m_telecineSuperFrames[ucfSuperIndex]) {
                                    AddMessage(RGY_LOG_ERROR, _T("failed to allocate KFM UCF24 dweave-super frame.\n"));
                                    return RGY_ERR_MEMORY_ALLOC;
                                }
                            }
                            auto dweaveSuper = &m_telecineSuperFrames[ucfSuperIndex]->frame;
                            std::vector<RGYOpenCLEvent> dweaveSuperWaitEvents = ucfWaitEvents;
                            if (dweaveEvent() != nullptr) {
                                dweaveSuperWaitEvents.push_back(dweaveEvent);
                            }
                            RGYOpenCLEvent dweaveSuperEvent;
                            sts = renderCleanSuperFields(dweaveSuper, ucf24.n60, ucf24.n60, ucf24.n60 >> 1, ucf24.n60, drain, queue, dweaveSuperWaitEvents, &dweaveSuperEvent);
                            if (sts == RGY_ERR_MORE_DATA) {
                                sts = RGY_ERR_NONE;
                            } else if (sts != RGY_ERR_NONE) {
                                return sts;
                            } else {
                                writeFrameInfoDump("ucf24-dweave-super", dweaveSuper);
                                sts = dumpStageFrame("ucf24-dweave-super", dweaveSuper, ucf24.n60, queue,
                                    (dweaveSuperEvent() != nullptr) ? std::vector<RGYOpenCLEvent>{ dweaveSuperEvent } : std::vector<RGYOpenCLEvent>());
                                if (sts != RGY_ERR_NONE) {
                                    return sts;
                                }
                                auto ucfOut = nextWorkFrame();
                                if (!ucfOut) {
                                    return RGY_ERR_INVALID_CALL;
                                }
                                std::vector<RGYOpenCLEvent> dweaveRemoveWaitEvents = ucfWaitEvents;
                                if (dweaveEvent() != nullptr) {
                                    dweaveRemoveWaitEvents.push_back(dweaveEvent);
                                }
                                if (dweaveSuperEvent() != nullptr) {
                                    dweaveRemoveWaitEvents.push_back(dweaveSuperEvent);
                                }
                                RGYOpenCLEvent ucfEvent;
                                sts = removeCombeFields(ucfOut, dweave, dweaveSuper, ucf24.n60, 2, ucf24.n60, "ucf24-dweave-remove-combe", queue, dweaveRemoveWaitEvents, &ucfEvent);
                                if (sts != RGY_ERR_NONE) {
                                    return sts;
                                }
                                copyFramePropWithoutRes(ucfOut, out);
                                out = ucfOut;
                                outputEvent = ucfEvent;
                            }
                        }
                    }
                } catch (...) {
                }
            }
            }
            out->timestamp = m_nextSwitchPts;
            out->duration = std::max<int64_t>(1,
                rffFilmOffset(m_nextTelecine24Frame + 1) - rffFilmOffset(m_nextTelecine24Frame));
            out->picstruct = RGY_PICSTRUCT_FRAME;
            out->flags = RGY_FRAME_FLAG_NONE;
            const auto *result = &m_analyzerOutputResults[clamp(frame24Index / 4, 0, static_cast<int>(m_analyzerOutputResults.size()) - 1)];
            attachSwitchFrameData(out, outputTiming, result);
            sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, queue, outputEvent, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            m_nextSwitchPts = out->timestamp + out->duration;
            m_nextTelecine24Pts = m_nextSwitchPts;
            m_nextSwitchN60 += outputTiming.duration60;
            m_telecine24OutputDurations.push_back(outputTiming.duration60);
            m_nextTelecine24Frame++;
        }
        int64_t targetP24Count = m_nextTelecine24Frame;
        if (drain && m_nextSwitchN60 >= availableN60 && m_p24InputEndPts >= m_p24InputOriginPts) {
            targetP24Count = p24SlotAtInputPts(m_p24InputEndPts);
            const int64_t tailFrames = targetP24Count - m_nextTelecine24Frame;
            if (tailFrames < 0) {
                targetP24Count = m_nextTelecine24Frame;
            } else if (tailFrames > 2) {
                // TSの不連続PTSや上流のtimestamp異常で、末尾に大量の静止画を生成しない。
                AddMessage(RGY_LOG_WARN, _T("KFM P24 ignored implausible timestamp tail adjustment: %lld frames.\n"), (long long)tailFrames);
                targetP24Count = m_nextTelecine24Frame;
            }
            while (*pOutputFrameNum < maxOutputFrames && m_nextTelecine24Frame < targetP24Count) {
                KfmSwitchTiming holdTiming;
                holdTiming.start60 = availableN60;
                holdTiming.start120 = availableN60 * 2;
                holdTiming.sourceIndex = std::max(0, m_cachedSourceFrames - 1);
                holdTiming.sourceStart = holdTiming.sourceIndex;
                holdTiming.numSourceFrames = 1;
                holdTiming.duration60 = 1;
                holdTiming.duration120 = 2;
                holdTiming.baseType = KFM_FRAME_24;
                holdTiming.isFrame24 = true;
                sts = emitTelecine24Hold(availableN60, holdTiming, "p24-tail-hold");
                if (sts == RGY_ERR_MORE_DATA) {
                    break;
                }
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        if (drain && m_nextSwitchN60 >= m_cachedSourceFrames * 2 && m_nextTelecine24Frame >= targetP24Count) {
            writeTelecine24DurationDump();
            if (*pOutputFrameNum == 0) {
                sts = drainNrFilter(ppOutputFrames, pOutputFrameNum, queue, event);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        if (!drain && std::getenv("QSVENC_KFM_STATS") && m_cachedSourceFrames > 0 && (m_cachedSourceFrames % 1000) == 0) {
            AddMessage(RGY_LOG_INFO, _T("KFM P24 progress stats: source=%d sourceCache=%d deint60Cache=%d analyzer=%d output24=%d.\n"),
                m_cachedSourceFrames, (int)m_sourceCache.size(), (int)m_deint60Lane.cache().size(),
                (int)m_analyzerOutputResults.size(), m_nextTelecine24Frame);
        }
        return RGY_ERR_NONE;
    }

    if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
        auto sts = analyzeAvailableSource(true, queue);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (prm->kfm.ucf) {
            sts = runUcfRtgmcBranches(pInputFrame, queue, wait_events);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            sts = resolveAllUcfNoiseResults(queue);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        *pOutputFrameNum = 0;
        sts = drainNrFilter(ppOutputFrames, pOutputFrameNum, queue, event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        return RGY_ERR_NONE;
    }

    auto sts = cacheSourceFrame(pInputFrame, queue, wait_events);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (prm->kfm.ucf) {
        sts = runUcfRtgmcBranches(pInputFrame, queue, wait_events);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }

    if (ppOutputFrames[0] == nullptr) {
        auto pOutFrame = m_frameBuf[0].get();
        ppOutputFrames[0] = &pOutFrame->frame;
    }
    *pOutputFrameNum = 1;

    RGYOpenCLEvent outputEvent;
    if (prm->kfm.ucf) {
        sts = copyUcfFrame(*prm, ppOutputFrames[0], pInputFrame, queue, wait_events, &outputEvent);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to copy input frame with UCF placeholder: %s.\n"), get_err_mes(sts));
            return sts;
        }
    } else {
        sts = m_cl->copyFrame(ppOutputFrames[0], pInputFrame, nullptr, queue, wait_events, &outputEvent, RGYFrameCopyMode::FRAME, "kfm.fallback_input_copy");
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to copy input frame: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }

    ppOutputFrames[0]->timestamp = pInputFrame->timestamp;
    ppOutputFrames[0]->duration = pInputFrame->duration;
    ppOutputFrames[0]->inputFrameId = pInputFrame->inputFrameId;
    ppOutputFrames[0]->picstruct = RGY_PICSTRUCT_FRAME;
    ppOutputFrames[0]->flags = RGY_FRAME_FLAG_NONE;
    ppOutputFrames[0]->dataList = pInputFrame->dataList;

    RGYFrameInfo *out = ppOutputFrames[0];
    *pOutputFrameNum = 0;
    sts = emitOutputFrame(out, ppOutputFrames, pOutputFrameNum, queue, outputEvent, event);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    return RGY_ERR_NONE;
}

void RGYFilterKfm::logKfmProfileStats() {
    if (!m_kfmProfile.enabled) {
        return;
    }
    auto printCounter = [&](const TCHAR *name, const KfmProfileCounter& counter) {
        if (counter.calls <= 0) {
            return;
        }
        const double totalMs = counter.totalNs * 1.0e-6;
        const double avgMs = totalMs / counter.calls;
        const double maxMs = counter.maxNs * 1.0e-6;
        AddMessage(RGY_LOG_INFO,
            _T("KFM profile %-18s: calls=%lld total=%.3f ms avg=%.6f ms max=%.3f ms maxItems=%d.\n"),
            name, (long long)counter.calls, totalMs, avgMs, maxMs, counter.maxItems);
    };
    AddMessage(RGY_LOG_INFO, _T("KFM profile summary is enabled by QSVENC_KFM_PROFILE/RGY_KFM_PROFILE.\n"));
    printCounter(_T("submitFMCounts"), m_kfmProfile.submitFMCounts);
    printCounter(_T("readbackFMCounts"), m_kfmProfile.readbackFMCounts);
    printCounter(_T("analyzeCpu"), m_kfmProfile.analyzeCpu);
    printCounter(_T("trailing"), m_kfmProfile.analyzerTrailing);
    printCounter(_T("appendAnalyzer"), m_kfmProfile.appendAnalyzer);
    printCounter(_T("snapshotCopy"), m_kfmProfile.snapshotCopy);
    printCounter(_T("snapshotMark60p"), m_kfmProfile.snapshotMark60p);
    printCounter(_T("appendWrite"), m_kfmProfile.appendWrite);
    printCounter(_T("writeFinal"), m_kfmProfile.writeFinal);
    printCounter(_T("deriveTimings"), m_kfmProfile.deriveTimings);
    printCounter(_T("emitPending"), m_kfmProfile.emitPending);
    printCounter(_T("vfrScheduler"), m_kfmProfile.vfrScheduler);
    printCounter(_T("containsCombeWait"), m_kfmProfile.containsCombeWait);
    printCounter(_T("nrMaskWait"), m_kfmProfile.nrMaskWait);
    const auto cleanSuperCacheAccesses = m_kfmProfile.cleanSuperCacheHits + m_kfmProfile.cleanSuperCacheMisses;
    if (cleanSuperCacheAccesses > 0) {
        AddMessage(RGY_LOG_INFO,
            _T("KFM profile cleanSuperCache   : hits=%lld misses=%lld hitRate=%.2f pct avoidedFields=%lld.\n"),
            (long long)m_kfmProfile.cleanSuperCacheHits,
            (long long)m_kfmProfile.cleanSuperCacheMisses,
            100.0 * m_kfmProfile.cleanSuperCacheHits / cleanSuperCacheAccesses,
            (long long)m_kfmProfile.cleanSuperCacheAvoidedFields);
    }
    const auto fullCombeMaskDecisions = m_kfmProfile.fullCombeMaskGenerated + m_kfmProfile.fullCombeMaskAvoided;
    if (fullCombeMaskDecisions > 0) {
        AddMessage(RGY_LOG_INFO,
            _T("KFM profile fullCombeMask     : generated=%lld avoided=%lld avoidRate=%.2f pct.\n"),
            (long long)m_kfmProfile.fullCombeMaskGenerated,
            (long long)m_kfmProfile.fullCombeMaskAvoided,
            100.0 * m_kfmProfile.fullCombeMaskAvoided / fullCombeMaskDecisions);
    }
}

void RGYFilterKfm::close() {
    invalidateStaticFlagCache();
    if (m_cl && !m_pendingUcfNoiseResults.empty()) {
        auto sts = resolveAllUcfNoiseResults(m_cl->queue());
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_WARN, _T("failed to resolve pending KFM UCF noise results on close: %s.\n"), get_err_mes(sts));
            // 解析が途中で失敗しても、後続の読み戻し先を破棄する前に全件の転送終了を確認する。
            for (auto& pending : m_pendingUcfNoiseResults) {
                if (pending.hostResults && pending.readEvent.wait() != RGY_ERR_NONE && !kfmReadbackStopped(pending.readEvent)) {
                    pending.hostResults.release();
                    AddMessage(RGY_LOG_ERROR, _T("UCFの転送終了を確認できないため読み戻し先を保持します。\n"));
                }
            }
            m_pendingUcfNoiseResults.clear();
        }
    }
    flushUcfNoiseResultDump();
    AddMessage(RGY_LOG_DEBUG, _T("KFM RTGMC feed count: deint60=%lld, before60=%lld, after60=%lld.\n"),
        (long long)m_deint60Lane.feedCount(), (long long)m_before60Lane.feedCount(), (long long)m_after60Lane.feedCount());
    const auto& deint60Resets = m_deint60Lane.resetCounts();
    AddMessage(RGY_LOG_DEBUG, _T("KFM RTGMC deint60 resets: cold=%lld rewind=%lld feedPast=%lld farJump=%lld trimmed=%lld.\n"),
        (long long)deint60Resets[0], (long long)deint60Resets[1], (long long)deint60Resets[2], (long long)deint60Resets[3], (long long)deint60Resets[4]);
    AddMessage(std::getenv("QSVENC_KFM_STATS") ? RGY_LOG_INFO : RGY_LOG_DEBUG,
        _T("KFM VFR output stats: input calls=%lld zero=%lld single=%lld multi=%lld maxOut=%d, drain calls=%lld zero=%lld single=%lld multi=%lld maxOut=%d, maxPending=%d, maxLag60=%d, maxSource=%d, maxSourceCache=%d, maxAnalyze=%d, maxTiming=%d, zeroNoPending=%lld.\n"),
        (long long)m_vfrRunStats.inputCalls,
        (long long)m_vfrRunStats.inputZeroOut,
        (long long)m_vfrRunStats.inputSingleOut,
        (long long)m_vfrRunStats.inputMultiOut,
        m_vfrRunStats.maxInputOut,
        (long long)m_vfrRunStats.drainCalls,
        (long long)m_vfrRunStats.drainZeroOut,
        (long long)m_vfrRunStats.drainSingleOut,
        (long long)m_vfrRunStats.drainMultiOut,
        m_vfrRunStats.maxDrainOut,
        m_vfrRunStats.maxPendingOutputs,
        m_vfrRunStats.maxOutputLag60,
        m_vfrRunStats.maxSourceFrames,
        m_vfrRunStats.maxSourceCacheSize,
        m_vfrRunStats.maxAnalyzerResults,
        m_vfrRunStats.maxTimingCount,
        (long long)m_vfrRunStats.zeroOutNoPendingCalls);
    AddMessage(std::getenv("QSVENC_KFM_STATS") ? RGY_LOG_INFO : RGY_LOG_DEBUG,
        _T("KFM VFR break stats: noTiming=%lld, tailHold=%lld, more24=%lld, more24super=%lld, more24next=%lld, frontier24=%lld, more24patch=%lld, more60=%lld, miss60=%lld, miss30src=%lld, more30patch=%lld, miss30patch=%lld, missFallback=%lld.\n"),
        (long long)m_vfrRunStats.noTimingBreaks,
        (long long)m_vfrRunStats.tailHoldBreaks,
        (long long)m_vfrRunStats.moreData24RenderBreaks,
        (long long)m_vfrRunStats.moreData24SuperBreaks,
        (long long)m_vfrRunStats.moreData24NextSuperBreaks,
        (long long)m_vfrRunStats.frontier24Breaks,
        (long long)m_vfrRunStats.moreData24PatchDeintBreaks,
        (long long)m_vfrRunStats.moreData60EnsureBreaks,
        (long long)m_vfrRunStats.missingDeint60Breaks,
        (long long)m_vfrRunStats.sourceMissing30Breaks,
        (long long)m_vfrRunStats.moreData30PatchDeintBreaks,
        (long long)m_vfrRunStats.missing30PatchDeintBreaks,
        (long long)m_vfrRunStats.sourceMissingFallbackBreaks);
    if (std::getenv("QSVENC_KFM_STATS") && (m_branchNrStats.nrFrames || m_branchNrStats.baseDraws)) {
        AddMessage(RGY_LOG_INFO, _T("KFM NR統計: base描画=%lld 隣接先行描画=%lld baseCacheHit=%lld resultCacheHit=%lld NR中央=%lld 追加base=%lld source保持最大=%llu 保持上限=%llu。\n"),
            (long long)m_branchNrStats.baseDraws, (long long)m_branchNrStats.neighborDraws, (long long)m_branchNrStats.baseHits,
            (long long)m_branchNrStats.resultHits, (long long)m_branchNrStats.nrFrames,
            (long long)(m_branchNrStats.baseDraws - m_branchNrStats.nrFrames),
            (unsigned long long)m_branchNrStats.maxSource, (unsigned long long)sourceCacheLimit());
        AddMessage(RGY_LOG_INFO, _T("KFM single判定保持最大: live=%llu film=%llu。\n"),
            (unsigned long long)m_branchNrStats.maxSingleLive, (unsigned long long)m_branchNrStats.maxSinglePlan);
        AddMessage(RGY_LOG_INFO, _T("KFM NR run再利用: continuousFeed=%lld reset=%lld。\n"),
            (long long)m_branchNrStats.continuousFeeds, (long long)m_branchNrStats.nrResets);
        AddMessage(RGY_LOG_INFO, _T("KFM NR base pool: GPU確保=%lld 再利用=%lld。\n"),
            (long long)m_branchNrStats.baseAllocations, (long long)m_branchNrStats.baseReuses);
        if (m_nrFilmNormalCount || m_nrFilmRffCount) {
            AddMessage(RGY_LOG_INFO, _T("KFM NR film計画: 通常=%lld RFF=%lld RFF原画描画=%lld 保持最大=%llu。\n"),
                (long long)m_nrFilmNormalCount, (long long)m_nrFilmRffCount, (long long)m_branchNrStats.rffBaseDraws,
                (unsigned long long)m_nrFilmPeak);
        }
    }
    m_nrResults = {};
    m_nrRunLastIndex.fill(-1);
    for (auto& nr : m_nrBranches) nr.reset();
    for (auto& cache : m_nrBaseCache) cache.clear();
    for (auto& pool : m_nrBasePool) pool.clear();
    for (auto& counts : m_nrMaskCounts) counts.clear();
    resetNrFilmPlan();
    for (auto& work : m_nrBaseWork) work.reset();
    for (auto& work : m_nrSuperWork) work.reset();
    m_branchNrStats = {};
    logKfmProfileStats();
    m_rtgmc.reset();
    m_deint60Rtgmc.reset();
    m_before60Rtgmc.reset();
    m_after60Rtgmc.reset();
    m_nrFilter.reset();
    m_analyzer.reset();
    if (m_cl) {
        for (auto& source : m_sourceCache) {
            retireKfmSourceSlot(std::move(source.slot), m_cl->queue());
        }
    }
    m_sourceCache.clear();
    m_deint60Lane.init(this, nullptr, "deint60", _T("deint60 cache"), true);
    m_before60Lane.init(this, nullptr, "before60", _T("before60"), false);
    m_after60Lane.init(this, nullptr, "after60", _T("after60"), false);
    m_deint60IntermediateQueue.clear();
    m_ucfNoiseCache.clear();
    clearKfmSourceSlotPool(true);
    m_cleanSuperCache.clear();
    m_cleanSuperCacheGeneration = 0;
    clearMaskPrefetchQueue(m_cl ? &m_cl->queue() : nullptr);
    if (m_kfmFramePool) {
        m_kfmFramePool->clear();
    }
    m_pendingUcfNoiseResults.clear();
    m_ucfNoiseResultBufPool.clear();
    m_ucfNoisePartialBuf.reset();
    m_ucfNoisePartialEvent.reset();
    m_activeUcfNoiseBatch.reset();
    m_ucfNoiseBatchBufPool.clear();
    m_ucfNoiseResultCache.clear();
    m_pendingVfrOutputs.clear();
    m_outputSharedSlots.clear();
    m_staticFlag.reset();
    for (auto& frame : m_staticWorkFrames) {
        frame.reset();
    }
    for (auto& flag : m_analyzeFlags) {
        flag.reset();
    }
    if (auto clearFMCountSts = clearPendingFMCounts(); clearFMCountSts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to clear KFM pending FMCount buffers: %s.\n"), get_err_mes(clearFMCountSts));
    }
    m_vfrRunStats = KfmVfrRunStats();
    m_kfmProfile = KfmProfileStats();
    m_fmCountBufPool.clear();
    for (auto& raw : m_telecineSuperRaw) {
        raw.reset();
    }
    for (auto& frame : m_telecineSuperFrames) {
        frame.reset();
    }
    for (auto& frame : m_telecineSuperNeighborFrames) {
        frame.reset();
    }
    for (auto& frame : m_switchFlagFrames) {
        frame.reset();
    }
    for (auto& frame : m_containsCombeFrames) {
        frame.reset();
    }
    for (auto& frame : m_combeMaskFrames) {
        frame.reset();
    }
    for (auto& frame : m_patchCombeFrames) {
        frame.reset();
    }
    for (auto& frame : m_ucfNoiseFieldFrames) {
        frame.reset();
    }
    for (auto& frame : m_ucfNoiseGaussTmpFrames) {
        frame.reset();
    }
    for (auto& frame : m_ucfNoiseGaussFrames) {
        frame.reset();
    }
    for (auto& programs : m_ucfNoiseGaussVert) {
        for (auto& program : programs) {
            program = KfmUcfGaussProgram();
        }
    }
    for (auto& programs : m_ucfNoiseGaussHori) {
        for (auto& program : programs) {
            program = KfmUcfGaussProgram();
        }
    }
    for (auto& work : m_switchFlagWork) {
        work.reset();
    }
    m_switchFlagWorkEvent = RGYOpenCLEvent();
    m_containsCombeCount.reset();
    m_containsCombeCountUnmapEvent = RGYOpenCLEvent();
    if (m_fpResult) {
        fclose(m_fpResult);
        m_fpResult = nullptr;
    }
    if (m_fpFMCount) {
        fclose(m_fpFMCount);
        m_fpFMCount = nullptr;
    }
    if (m_fpTimecode) {
        fclose(m_fpTimecode);
        m_fpTimecode = nullptr;
    }
    if (m_fpFrameInfo) {
        fclose(m_fpFrameInfo);
        m_fpFrameInfo = nullptr;
    }
    if (m_fpContainsCombe) {
        fclose(m_fpContainsCombe);
        m_fpContainsCombe = nullptr;
    }
    if (m_fpUcfNoise) {
        fclose(m_fpUcfNoise);
        m_fpUcfNoise = nullptr;
    }
    if (m_fpSwitchDuration) {
        fclose(m_fpSwitchDuration);
        m_fpSwitchDuration = nullptr;
    }
    m_switchDurationNext60 = 0;
    m_switchDurationPath.clear();
    m_switchTimecodePath.clear();
    m_stageDumpDir.clear();
    m_analyzerOutputResults.clear();
    m_analyzerMark60pCommitted = 0;
    m_analyzerMark60pState = true;
    m_switchSingleFrameN60.clear();
    m_stageDumpFrameCounts.clear();
    m_stageDumpFrameIndices.clear();
    m_stageDumpTargetFrames.clear();
    m_pendingUcfNoiseDump = KfmUcfNoiseDumpRecord();
    m_hasLastAnalyzeResult = false;
    m_analyzerFinalized = false;
    m_switchTimingDumped = false;
    m_analyzeSourceFrames = 0;
    m_nextAnalyzeCycle = 0;
    m_nextFMCountSubmitCycle = 0;
    m_nextFMCountDumpFrame = 0;
    m_cachedSourceFrames = 0;
    m_deint60Lane.reset();
    m_before60Lane.reset();
    m_after60Lane.reset();
    m_nextSwitchN60 = 0;
    m_nextSwitchPts = 0;
    m_p24InputOriginPts = -1;
    m_p24InputEndPts = -1;
    m_p60LastProcessedSourceIndex = -1;
    m_p60LastRffSourceIndex = -1;
    m_p60LastRtgmcSourceIndex = -1;
    m_p60RtgmcFieldInSource = 0;
    m_hasLastSwitchTiming = false;
    m_lastSwitchStart60 = 0;
    m_lastSwitchDuration60 = 0;
    m_lastSwitchStart120 = 0;
    m_lastSwitchIsFrame24 = false;
    m_nextTelecine24Frame = 0;
    m_nextTelecine24Pts = 0;
    m_telecine24OutputDurations.clear();
    m_telecineSuperBufferIndex = 0;
    m_maskBranchBufferIndex = 0;
    m_patchCombeBufferIndex = 0;
    m_stageDumpMaxFrames = 0;
    m_timecodeFrameIndex = 0;
    m_outputBufferIndex = 0;
    m_workBufferIndex = 0;
    m_workFrameBuf.clear();
    m_frameBuf.clear();
    for (auto& program : m_programs) {
        program.clear();
    }
    m_cl.reset();
}
