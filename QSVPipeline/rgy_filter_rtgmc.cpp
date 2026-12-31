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

#include "rgy_filter_rtgmc.h"
#include "rgy_filter_rtgmc_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static constexpr int RGY_RTGMC_MAX_OUT_FRAMES = 32;
static constexpr int RGY_RTGMC_MAX_RETURN_FRAMES = 2;
static constexpr int RGY_RTGMC_BORDER_PIXELS_Y = 4;

namespace {
enum RtgmcFilterIndex : size_t {
    RTGMC_FILTER_BOB = 0,
    RTGMC_FILTER_SEARCH_PREFILTER,
    RTGMC_FILTER_ANALYZE,
    RTGMC_FILTER_NOISE,
    RTGMC_FILTER_EDI,
    RTGMC_FILTER_INPUTTYPE_BLEND,
    RTGMC_FILTER_TR1,
    RTGMC_FILTER_PRE_RETOUCH_SHIMMER_REPAIR,
    RTGMC_FILTER_PRE_RETOUCH_SOURCE_FIELD_RESTORE,
    RTGMC_FILTER_RETOUCH,
    RTGMC_FILTER_ADD_NOISE1,
    RTGMC_FILTER_TR2,
    RTGMC_FILTER_POST_TR2_SHIMMER_REPAIR,
    RTGMC_FILTER_POST_TR2_LIMIT,
    RTGMC_FILTER_FINAL_SOURCE_FIELD_RESTORE,
    RTGMC_FILTER_ADD_NOISE2,
};

static constexpr size_t RTGMC_MAX_STORED_EDI_REFS = 256;
static constexpr size_t RTGMC_MAX_STORED_POST_LIMIT_BASE_REFS = 256;
static constexpr size_t RTGMC_MAX_STORED_MATCH_CORRECTION_BASE_REFS = 256;

static bool rtgmcMatchCorrectionKernelMergeEnabled() {
    const char *env = std::getenv("QSVENC_RTGMC_KERNEL_MERGE_MATCH_CORRECTION");
    if (env == nullptr) {
        env = std::getenv("QSVENC_RTGMC_KERNEL_MERGE_SOURCE_REFINE");
    }
    return env == nullptr || env[0] != '0';
}

static int rtgmcNestedAnalyzeDelta(const VppRtgmc &rtgmc) {
    return std::max({ 1, std::min(rtgmc.analyze.delta, RGY_DEGRAIN_MAX_DELTA), std::min(rtgmc.tr1.delta, RGY_DEGRAIN_MAX_DELTA), std::min(rtgmc.tr2.delta, RGY_DEGRAIN_MAX_DELTA) });
}

static bool rtgmcDegrainOverlapSupported(const VppDegrain &degrain) {
    return degrain.overlap == 0
        || degrain.overlap == degrain.blksize / 4
        || degrain.overlap == degrain.blksize / 2;
}

static bool rtgmcInputTypeBlendEnabled(const VppRtgmc &rtgmc) {
    return (rtgmc.inputType == 2 || rtgmc.inputType == 3) && rtgmc.progSADMask > 0.0f;
}

static void eraseRtgmcInvalidSourceTwinFrameData(RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    // SourceTwinは直後のANALYZEのzero-copyキャッシュでだけ使う（sourcePtr0一致時）。
    // 以降もdataListの継承で残り、EDIやKFMの中間履歴経由でprefilterのcacheプールを保持し続ける（test1で254枚）。
    // ptrが一致しない無効なものだけを外し、Analyze内部キャッシュの所有は維持する。
    const auto sourcePtr0 = frame->ptr[0];
    frame->dataList.erase(std::remove_if(frame->dataList.begin(), frame->dataList.end(), [sourcePtr0](const std::shared_ptr<RGYFrameData> &data) {
        const auto twin = std::dynamic_pointer_cast<RGYFrameDataRtgmcSourceTwin>(data);
        return twin && twin->sourcePtr0() != sourcePtr0;
    }), frame->dataList.end());
}

static void eraseRtgmcUnusedSearchLumaFrameData(RGYFrameInfo *frame, const int sourceMatch,
    const std::array<const RGYFilter *, 4>& consumers) {
    // source_match有効時は、別半径の入れ子解析がfallbackで探索画像を読む場合があるため残す。
    if (!frame || sourceMatch != 0) {
        return;
    }
    const auto result = rgy_degrain_get_analyze_result(frame);
    if (!result.valid() || !result.hasFrameIdentity()
        || result.inputFrameId != frame->inputFrameId
        || result.timestamp != frame->timestamp || result.duration != frame->duration) {
        return;
    }
    // 添付解析のidentityと全consumerのlayoutが互換で、MV/SADをそのまま使える場合だけ外す。
    // 不一致時のfallbackは元のSearchLumaを読むため残し、判定ではコピーや解析を起動しない。
    for (const auto *consumer : consumers) {
        if (!consumer) {
            continue;
        }
        const auto prm = dynamic_cast<const RGYFilterParamDegrain *>(consumer->GetFilterParam());
        if (!prm) {
            return;
        }
        auto layout = rgy_degrain_make_block_layout(prm->frameOut, prm->degrain);
        if (result.layout.temporalDirections < layout.temporalDirections) {
            return;
        }
        layout.temporalDirections = result.layout.temporalDirections;
        if (!rgy_degrain_layout_equal(result.layout, layout)) {
            return;
        }
    }
    // Analyze内部cacheと共有データ本体は維持し、EDI/KFM履歴へ渡る独立出力だけから外す。
    frame->dataList.erase(std::remove_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return data && data->dataType() == RGY_FRAME_DATA_RTGMC_SEARCH_LUMA;
    }), frame->dataList.end());
}

static void eraseRtgmcInternalFrameData(RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    rgy_degrain_erase_frame_data(frame->dataList);
    frame->dataList.erase(std::remove_if(frame->dataList.begin(), frame->dataList.end(), [](const std::shared_ptr<RGYFrameData> &data) {
        return std::dynamic_pointer_cast<RGYFrameDataRtgmcSearchLuma>(data) != nullptr
            || std::dynamic_pointer_cast<RGYFrameDataRtgmcSourceTwin>(data) != nullptr
            || std::dynamic_pointer_cast<RGYFrameDataRtgmcEdi>(data) != nullptr
            || std::dynamic_pointer_cast<RGYFrameDataRtgmcComp>(data) != nullptr
            || std::dynamic_pointer_cast<RGYFrameDataRtgmcNoise>(data) != nullptr
            || std::dynamic_pointer_cast<RGYFrameDataRtgmcFrameRef>(data) != nullptr;
    }), frame->dataList.end());
}

static void propagateRtgmcInternalFrameData(RGYFrameInfo *dst, const RGYFrameInfo *src) {
    if (!dst || !src) {
        return;
    }
    if (rgy_degrain_get_frame_data(dst) == nullptr) {
        const auto degrain = rgy_degrain_get_frame_data(src);
        if (degrain) {
            dst->dataList.push_back(degrain);
        }
    }
    if (rtgmcGetAttachedEdi(dst) == nullptr) {
        const auto edi = rtgmcGetAttachedEdi(src);
        if (edi) {
            dst->dataList.push_back(edi);
        }
    }
    static const std::array<RGYRtgmcCompDirection, 2> directions = {
        RGYRtgmcCompDirection::Backward,
        RGYRtgmcCompDirection::Forward
    };
    for (const auto direction : directions) {
        if (rtgmcGetAttachedComp(dst, direction, 1) == nullptr) {
            const auto comp = rtgmcGetAttachedComp(src, direction, 1);
            if (comp) {
                dst->dataList.push_back(comp);
            }
        }
    }
    if (rtgmcGetAttachedNoise(dst) == nullptr) {
        const auto noise = rtgmcGetAttachedNoise(src);
        if (noise) {
            dst->dataList.push_back(noise);
        }
    }
}

static bool rtgmcSourceMatchCorrectionEdiSupported(VppRtgmcEdiMode mode) {
    switch (mode) {
    case VppRtgmcEdiMode::Bob:
    case VppRtgmcEdiMode::Yadif:
    case VppRtgmcEdiMode::cYadif:
    case VppRtgmcEdiMode::RepYadif:
    case VppRtgmcEdiMode::RepcYadif:
    case VppRtgmcEdiMode::NNEDI3:
        return true;
    default:
        return false;
    }
}

static bool rtgmcNoiseDenoiserSupported(VppRtgmcNoiseDenoiser denoiser) {
    return denoiser == VppRtgmcNoiseDenoiser::NLMeans
        || denoiser == VppRtgmcNoiseDenoiser::FFT3D;
}

static bool rtgmcNoiseDenoiserUsesNLMeans(VppRtgmcNoiseDenoiser denoiser) {
    return denoiser == VppRtgmcNoiseDenoiser::NLMeans;
}

static void resetRtgmcFrameState(RGYFrameInfo& frame) {
    frame.timestamp = 0;
    frame.duration = 0;
    frame.picstruct = RGY_PICSTRUCT_UNKNOWN;
    frame.flags = RGY_FRAME_FLAG_NONE;
    frame.inputFrameId = -1;
    frame.dataList.clear();
}
}

RGYFilterRtgmc::RGYFilterRtgmc(shared_ptr<RGYOpenCLContext> context) :
    RGYFilter(context),
    m_filters(),
    m_noiseFilter(nullptr),
    m_retouchCompFilters(),
    m_matchCorrectionPasses(),
    m_pendingEdiRefs(),
    m_pendingCompRefs(),
    m_pendingPostLimitBaseRefs(),
    m_pendingOutputFrames(),
    m_sourceCache(),
    m_sharedFramePool(std::make_shared<RGYCLSharedFramePool>(context)),
    m_ediSideDataFramePool(std::make_shared<RGYCLSharedFramePool>(context)),
    m_ediDirectNextBuf(),
    m_borderFrame(),
    m_borderCopy(),
    m_noiseDiffFilter(),
    m_pendingNoiseRefs(),
    m_inputFrame(),
    m_sourceCacheNext(0),
    m_outputBufferIndex(0),
    m_pendingSourceMatchFrameProps(),
    m_drainFilterIdx(0),
    m_draining(false),
    m_drainComplete(false),
    m_debugResetAtFrame(0),
    m_nFrame(0),
    m_attachRetouchCompRefs(false),
    m_enablePostTR2Limit(false),
    m_sharedAnalysisMode(false),
    m_sharedData(),
    m_captureIntermediate(false),
    m_analysisOnly(false),
    m_capturedIntermediates(),
    m_pendingIntermediateInputs() {
    m_name = _T("rtgmc");
    m_pathThrough = FILTER_PATHTHROUGH_NONE;
}

std::shared_ptr<RGYCLFrame> RGYFilterRtgmc::getSharedFrameBuffer(const RGYFrameInfo *frame) {
    auto sharedFrame = m_sharedFramePool ? m_sharedFramePool->acquire(frame) : nullptr;
    if (sharedFrame) {
        resetRtgmcFrameState(sharedFrame->frame);
    }
    return sharedFrame;
}

void RGYFilterRtgmc::setSharedAnalysisData(const RtgmcSharedAnalysisData &data) {
    m_sharedData = data;
}

RGYFilterRtgmc::RtgmcSharedAnalysisData RGYFilterRtgmc::getSharedAnalysisData() {
    RtgmcSharedAnalysisData data;
    data.analyzeFilter = dynamic_cast<RGYFilterDegrain *>(m_filters[RTGMC_FILTER_ANALYZE].get());
    data.pendingEdiRefs = &m_pendingEdiRefs;
    data.sourceCache = &m_sourceCache;
    data.pendingCompRefs = &m_pendingCompRefs;
    data.pendingNoiseRefs = &m_pendingNoiseRefs;
    data.sharedFramePool = m_sharedFramePool;
    return data;
}

void RGYFilterRtgmc::enableIntermediateCapture(bool enable) {
    m_captureIntermediate = enable;
}

void RGYFilterRtgmc::setAnalysisOnly(bool enable) {
    m_analysisOnly = enable;
}

const std::vector<RGYFilterRtgmc::RtgmcCapturedIntermediate>& RGYFilterRtgmc::getCapturedIntermediates() const {
    return m_capturedIntermediates;
}

void RGYFilterRtgmc::clearCapturedIntermediates() {
    m_capturedIntermediates.clear();
}

void RGYFilterRtgmc::pushIntermediateInput(const RtgmcCapturedIntermediate &input) {
    auto queued = input;
    if (queued.frame && !queued.frameInfo.ptr[0]) {
        queued.frameInfo = queued.frame->frame;
        queued.frameInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(queued.frame));
    }
    m_pendingIntermediateInputs.push_back(queued);
}

RGYFilterRtgmc::~RGYFilterRtgmc() {
    close();
}

RGY_ERR RGYFilterRtgmc::checkParam(const std::shared_ptr<RGYFilterParamRtgmc> &prm) {
    if (!prm) {
        return RGY_ERR_NULL_PTR;
    }
    if (prm->frameIn.csp == RGY_CSP_NA) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid input colorspace.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.lossless < 0 || prm->rtgmc.lossless > 2) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc lossless must be 0 - 2.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.inputType < 0 || prm->rtgmc.inputType > 3) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc input_type must be 0 - 3.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.lossless > 0 && prm->rtgmc.inputType == 1) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc lossless modes cannot be used with input_type=1.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->rtgmc.progSADMask < 0.0f) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc prog_sad_mask must be 0.0 or larger.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.progSADMaskGamma <= 0.0f) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc prog_sad_mask_gamma must be larger than 0.0.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.mvSpatialRefine < -1) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc mv_spatial_refine must be -1 or greater.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.rep1.repThin < 0 || prm->rtgmc.rep1.repThin > 7
        || prm->rtgmc.rep2.repThin < 0 || prm->rtgmc.rep2.repThin > 7) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc rep1-thin/rep2-thin must be 0 - 7.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.rep1.repPad < 0 || prm->rtgmc.rep1.repPad > 3
        || prm->rtgmc.rep2.repPad < 0 || prm->rtgmc.rep2.repPad > 3) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc rep1-pad/rep2-pad must be 0 - 3.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (rtgmcInputTypeBlendEnabled(prm->rtgmc) && !RGY_HAS_RTGMC_MMASK_FILTER) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc input_type=2/3 with prog_sad_mask>0 requires rtgmc-mmask filter, but it is not available in this build.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->rtgmc.sourceMatch < 0 || prm->rtgmc.sourceMatch > 3) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc source_match must be 0 - 3.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.sourceMatch > 0 && !rtgmcSourceMatchCorrectionEdiSupported(prm->rtgmc.matchEdi.mode)) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc source_match match_edi=%s is not yet supported. Supported: bob, yadif, cyadif, repyadif, repcyadif, nnedi3.\n"),
            get_cx_desc(list_vpp_rtgmc_edi_mode, (int)prm->rtgmc.matchEdi.mode));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->rtgmc.noise.noiseProcess < 0 || prm->rtgmc.noise.noiseProcess > 2) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc noise_process must be 0 - 2.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.noise.ezDenoise < 0.0f) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc ezdenoise must be 0 or larger.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.noise.sigma < 0.0f) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc sigma must be 0 or larger.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->rtgmc.noise.noiseTR > 0) {
        AddMessage(RGY_LOG_WARN,
            _T("rtgmc noise_tr=%d is not yet supported, falling back to noise_tr=0.\n"),
            prm->rtgmc.noise.noiseTR);
        prm->rtgmc.noise.noiseTR = 0;
    }
    if (prm->rtgmc.noise.noiseProcess == 2 || prm->rtgmc.noise.ezKeepGrain > 0.0f
        || prm->rtgmc.noise.denoiseMC) {
        AddMessage(RGY_LOG_ERROR,
            _T("rtgmc noise_process=2, ezkeepgrain, and denoise_mc=true are not yet supported.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if ((prm->rtgmc.noise.grainRestore > 0.0f || prm->rtgmc.noise.noiseRestore > 0.0f) && prm->rtgmc.noise.noiseProcess != 1) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc grain_restore/noise_restore currently require noise_process=1.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->rtgmc.noise.grainRestore > 1.0f || prm->rtgmc.noise.noiseRestore > 1.0f) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc grain_restore/noise_restore above 1.0 are not yet supported.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (!rtgmcNoiseDenoiserSupported(prm->rtgmc.noise.denoiser)) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc denoiser=%s is unsupported; use nlmeans or fft3d.\n"),
            get_cx_desc(list_vpp_rtgmc_noise_denoiser, (int)prm->rtgmc.noise.denoiser));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->rtgmc.noise.noiseDeint == VppRtgmcNoiseDeint::Generate) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc noise_deint=generate is not yet supported.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->rtgmc.matchTR1 < 0 || prm->rtgmc.matchTR1 > 2 || prm->rtgmc.matchTR2 < 0 || prm->rtgmc.matchTR2 > 2) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc match_tr1/match_tr2 must be 0 - 2.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::initRetouchCompFilters(const std::shared_ptr<RGYFilterParamRtgmc> &prm, const RGYFrameInfo &frameInfo, const rgy_rational<int> &baseFps) {
    m_attachRetouchCompRefs =
        prm->rtgmc.retouch.slrad > 0 &&
        (prm->rtgmc.retouch.slmode == 2 || prm->rtgmc.retouch.slmode == 4);
    for (auto &filter : m_retouchCompFilters) {
        filter.reset();
    }
    m_pendingEdiRefs.clear();
    m_pendingCompRefs.clear();
    if (!m_attachRetouchCompRefs) {
        return RGY_ERR_NONE;
    }

    static const std::array<VppDegrainMode, 2> modes = {
        VppDegrainMode::MotionBack,
        VppDegrainMode::MotionForw
    };
    for (size_t i = 0; i < m_retouchCompFilters.size(); i++) {
        auto filter = std::make_unique<RGYFilterDegrain>(m_cl);
        auto param = std::make_shared<RGYFilterParamDegrain>();
        param->frameIn = frameInfo;
        param->frameOut = frameInfo;
        param->baseFps = baseFps;
        param->bOutOverwrite = false;
        param->degrain = prm->rtgmc.tr1;
        if (!rtgmcDegrainOverlapSupported(param->degrain)) {
            AddMessage(RGY_LOG_WARN,
                _T("retouch helper overlap=%d is adjusted to %d because the current Degrain backend supports overlap=0, blksize/4 or blksize/2.\n"),
                param->degrain.overlap, param->degrain.blksize / 2);
            param->degrain.overlap = param->degrain.blksize / 2;
        }
        param->degrain.delta = 1;
        param->degrain.mode = modes[i];
        param->degrain.stage = VppDegrainStage::TR1;
        param->zeroCopyCache = true;
        auto sts = filter->init(param, m_pLog);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to initialize retouch helper %s: %s.\n"),
                get_cx_desc(list_vpp_degrain_mode, (int)modes[i]), get_err_mes(sts));
            return sts;
        }
        m_retouchCompFilters[i] = std::move(filter);
    }
    AddMessage(RGY_LOG_DEBUG,
        _T("retouch slmode=%d helper path is enabled: EDI side-data and motionBack/motionForw delta=1 are cached for direct retouch handoff.\n"),
        prm->rtgmc.retouch.slmode);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::initSourceMatchCorrectionFilters(const std::shared_ptr<RGYFilterParamRtgmc> &prm, const RGYFrameInfo &sourceFrameIn,
    const RGYFrameInfo &frameInfo, const rgy_rational<int> &sourceBaseFps, const rgy_rational<int> &sourceTimebase,
    const rgy_rational<int> &baseFps) {
    for (auto &stage : m_matchCorrectionPasses) {
        stage = RtgmcMatchCorrectionPass();
    }
    if (prm->rtgmc.sourceMatch <= 0) {
        return RGY_ERR_NONE;
    }
    const bool combineCorrectionKernels = rtgmcMatchCorrectionKernelMergeEnabled();
    const bool matchEdiProvidesChroma = prm->rtgmc.matchEdi.mode != VppRtgmcEdiMode::NNEDI3
        || prm->rtgmc.matchEdi.chromaEdi == VppRtgmcChromaEdiMode::NNEDI3;
    const bool processSourceMatchChroma = prm->rtgmc.searchPrefilter.chromaMotion && matchEdiProvidesChroma;

    auto initOne = [&](RGYFilter *filter, const std::shared_ptr<RGYFilterParam> &param) {
        param->frameIn = frameInfo;
        param->frameOut = frameInfo;
        param->baseFps = baseFps;
        param->bOutOverwrite = false;
        return filter->init(param, m_pLog);
    };
    for (int stageIdx = 0; stageIdx < prm->rtgmc.sourceMatch; stageIdx++) {
        auto &pass = m_matchCorrectionPasses[stageIdx];
        const int matchTR = (stageIdx == 0) ? prm->rtgmc.matchTR1 : 0;
        pass.fusedCorrectionBuild = combineCorrectionKernels;
        pass.fusedCorrectionApply = combineCorrectionKernels && matchTR == 0 && processSourceMatchChroma;
        pass.interpolator = std::make_unique<RGYFilterRtgmcEdi>(m_cl);
        {
            auto param = std::make_shared<RGYFilterParamRtgmcEdi>();
            param->mode = prm->rtgmc.matchEdi.mode;
            param->chromaEdi = prm->rtgmc.matchEdi.chromaEdi;
            param->nnsize = prm->rtgmc.matchEdi.nnsize;
            param->nneurons = prm->rtgmc.matchEdi.nneurons;
            param->ediqual = prm->rtgmc.matchEdi.ediqual;
            param->order = prm->rtgmc.bob.order;
            param->sourceFrameIn = sourceFrameIn;
            param->sourceBaseFps = sourceBaseFps;
            param->sourceTimebase = sourceTimebase;
            auto sts = initOne(pass.interpolator.get(), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
        pass.correctionBuild = std::make_unique<RGYFilterRtgmcPrimitive>(m_cl);
        {
            auto param = std::make_shared<RGYFilterParamRtgmcPrimitive>();
            if (pass.fusedCorrectionApply) {
                param->op = RGYRtgmcPrimitiveOp::MakeDiffRemoveGrain20AddDiff;
            } else if (pass.fusedCorrectionBuild) {
                param->op = RGYRtgmcPrimitiveOp::MakeDiffRemoveGrain20;
            } else {
                param->op = RGYRtgmcPrimitiveOp::MakeDiff;
            }
            param->processChroma = processSourceMatchChroma;
            param->planes = processSourceMatchChroma ? 0x07 : 0x01;
            auto sts = initOne(pass.correctionBuild.get(), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
        if (!pass.fusedCorrectionBuild) {
            pass.correctionSpatialPrepass = std::make_unique<RGYFilterRtgmcPrimitive>(m_cl);
            auto param = std::make_shared<RGYFilterParamRtgmcPrimitive>();
            param->op = RGYRtgmcPrimitiveOp::RemoveGrain;
            param->mode = 20;
            param->processChroma = processSourceMatchChroma;
            param->planes = processSourceMatchChroma ? 0x07 : 0x01;
            auto sts = initOne(pass.correctionSpatialPrepass.get(), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
        if (matchTR > 0) {
            pass.correctionTemporalFilter = std::make_unique<RGYFilterDegrain>(m_cl);
            auto param = std::make_shared<RGYFilterParamDegrain>();
            param->degrain = (stageIdx == 0) ? prm->rtgmc.tr1 : prm->rtgmc.tr2;
            param->degrain.chroma = processSourceMatchChroma;
            if (!rtgmcDegrainOverlapSupported(param->degrain)) {
                AddMessage(RGY_LOG_WARN,
                    _T("source-match correction overlap=%d is adjusted to %d because the current Degrain backend supports overlap=0, blksize/4 or blksize/2.\n"),
                    param->degrain.overlap, param->degrain.blksize / 2);
                param->degrain.overlap = param->degrain.blksize / 2;
            }
            param->degrain.delta = matchTR;
            param->degrain.mode = VppDegrainMode::Degrain;
            param->degrain.stage = (stageIdx == 0) ? VppDegrainStage::TR1 : VppDegrainStage::TR2;
            auto sts = initOne(pass.correctionTemporalFilter.get(), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
        if (!pass.fusedCorrectionApply) {
            pass.correctionApply = std::make_unique<RGYFilterRtgmcPrimitive>(m_cl);
            auto param = std::make_shared<RGYFilterParamRtgmcPrimitive>();
            param->op = RGYRtgmcPrimitiveOp::AddDiff;
            param->processChroma = processSourceMatchChroma;
            param->planes = processSourceMatchChroma ? 0x07 : 0x01;
            auto sts = initOne(pass.correctionApply.get(), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
        if (stageIdx == 0 && prm->rtgmc.matchEnhance > 0.0f) {
            pass.correctionEnhance = std::make_unique<RGYFilterRtgmcRetouch>(m_cl);
            auto param = std::make_shared<RGYFilterParamRtgmcRetouch>();
            param->rtgmc_retouch = prm->rtgmc.retouch;
            param->rtgmc_retouch.sharpness = prm->rtgmc.matchEnhance;
            param->rtgmc_retouch.limit = 0.0f;
            param->rtgmc_retouch.smode = 2;
            param->rtgmc_retouch.slmode = 0;
            param->rtgmc_retouch.slrad = 0;
            param->rtgmc_retouch.sovs = 0;
            param->rtgmc_retouch.svthin = 0.0f;
            param->rtgmc_retouch.sbb = 0;
            param->processChroma = processSourceMatchChroma;
            auto sts = initOne(pass.correctionEnhance.get(), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
    }
    AddMessage(RGY_LOG_DEBUG, _T("source-match correction is enabled: source_match=%d, match_tr1=%d, match_tr2=%d, match_edi=%s, match_enhance=%.3f.\n"),
        prm->rtgmc.sourceMatch, prm->rtgmc.matchTR1, prm->rtgmc.matchTR2,
        get_cx_desc(list_vpp_rtgmc_edi_mode, (int)prm->rtgmc.matchEdi.mode), prm->rtgmc.matchEnhance);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::attachEdiReference(RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    const auto attached = rtgmcGetAttachedEdi(frame);
    if (attached) {
        storeEdiReference(frame, attached, event ? *event : RGYOpenCLEvent());
        return RGY_ERR_NONE;
    }
    auto sharedFrame = m_ediSideDataFramePool ? m_ediSideDataFramePool->acquire(frame) : nullptr;
    if (!sharedFrame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate edi side-data frame.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    resetRtgmcFrameState(sharedFrame->frame);
    auto err = m_cl->copyFrame(&sharedFrame->frame, frame, nullptr, queue, wait_events, event, RGYFrameCopyMode::FRAME, "rtgmc.edi_ref");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy edi side-data frame: %s.\n"), get_err_mes(err));
        return err;
    }
    copyFramePropWithoutRes(&sharedFrame->frame, frame);
    auto frameData = std::make_shared<RGYFrameDataRtgmcEdi>(sharedFrame, frame->ptr[0]);
    frame->dataList.push_back(frameData);
    storeEdiReference(frame, frameData, event ? *event : RGYOpenCLEvent());
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::updateCompReferenceStore(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!m_attachRetouchCompRefs || !frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    RGYFilterDegrain *analyze = nullptr;
    if (m_sharedAnalysisMode && m_sharedData.analyzeFilter) {
        analyze = m_sharedData.analyzeFilter;
    } else {
        analyze = dynamic_cast<RGYFilterDegrain *>(m_filters[RTGMC_FILTER_ANALYZE].get());
    }
    if (!analyze) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid analyze filter instance for retouch helper.\n"));
        return RGY_ERR_INVALID_CALL;
    }

    std::array<RGYDegrainCompensateInlineParams, 3> backwardParams = {};
    std::array<RGYDegrainCompensateInlineParams, 3> forwardParams = {};
    bool backwardReady = false;
    bool forwardReady = false;
    bool backwardChroma = false;
    bool forwardChroma = false;
    RGYFrameInfo backwardIdentity = {};
    RGYFrameInfo forwardIdentity = {};

    for (size_t i = 0; i < m_retouchCompFilters.size(); i++) {
        auto filter = m_retouchCompFilters[i].get();
        if (!filter) {
            continue;
        }
        filter->setDirectAnalyzeResultSet(analyze->analyzeResultSet());

        auto sts = filter->feedFrameOnly(frame, queue, wait_events, nullptr);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        if (!filter->outputReady()) {
            continue;
        }

        auto &params = (i == 0) ? backwardParams : forwardParams;
        auto &identity = (i == 0) ? backwardIdentity : forwardIdentity;
        auto &ready = (i == 0) ? backwardReady : forwardReady;
        auto &chroma = (i == 0) ? backwardChroma : forwardChroma;

        sts = filter->buildCompensateInlineParams(params, &identity, queue, &chroma);
        if (sts == RGY_ERR_NONE) {
            ready = true;
        } else if (sts != RGY_ERR_MORE_DATA) {
            return sts;
        }
    }

    if (backwardReady || forwardReady) {
        const RGYFrameInfo *identityFrame = backwardReady ? &backwardIdentity : &forwardIdentity;
        auto compRef = findStoredCompReference(identityFrame);
        if (!compRef) {
            storeCompReference(identityFrame, nullptr, nullptr, RGYOpenCLEvent(), RGYOpenCLEvent());
            compRef = findStoredCompReference(identityFrame);
        }
        if (compRef) {
            compRef->hasInlineParams = true;
            compRef->inlineParamsChroma = (!backwardReady || backwardChroma) && (!forwardReady || forwardChroma);
            compRef->backwardInlineParams = backwardParams;
            compRef->forwardInlineParams = forwardParams;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::drainCompReferenceStore(RGYOpenCLQueue &queue) {
    if (!m_attachRetouchCompRefs) {
        return RGY_ERR_NONE;
    }
    RGYFilterDegrain *analyze = nullptr;
    if (m_sharedAnalysisMode && m_sharedData.analyzeFilter) {
        analyze = m_sharedData.analyzeFilter;
    } else {
        analyze = dynamic_cast<RGYFilterDegrain *>(m_filters[RTGMC_FILTER_ANALYZE].get());
    }
    if (!analyze) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid analyze filter instance while draining retouch helpers.\n"));
        return RGY_ERR_INVALID_CALL;
    }
    bool progress = true;
    while (progress) {
        progress = false;

        std::array<RGYDegrainCompensateInlineParams, 3> backwardParams = {};
        std::array<RGYDegrainCompensateInlineParams, 3> forwardParams = {};
        bool backwardReady = false;
        bool forwardReady = false;
        bool backwardChroma = false;
        bool forwardChroma = false;
        RGYFrameInfo backwardIdentity = {};
        RGYFrameInfo forwardIdentity = {};

        for (size_t i = 0; i < m_retouchCompFilters.size(); i++) {
            auto &filter = m_retouchCompFilters[i];
            if (!filter) {
                continue;
            }
            filter->setDirectAnalyzeResultSet(analyze->analyzeResultSet());

            if (!filter->drainReady()) {
                continue;
            }

            auto &params = (i == 0) ? backwardParams : forwardParams;
            auto &identity = (i == 0) ? backwardIdentity : forwardIdentity;
            auto &ready = (i == 0) ? backwardReady : forwardReady;
            auto &chroma = (i == 0) ? backwardChroma : forwardChroma;

            auto sts = filter->drainBuildInlineParams(params, &identity, queue, &chroma);
            if (sts == RGY_ERR_NONE) {
                ready = true;
                progress = true;
            } else if (sts != RGY_ERR_MORE_DATA) {
                return sts;
            }
        }

        if (backwardReady || forwardReady) {
            const RGYFrameInfo *identityFrame = backwardReady ? &backwardIdentity : &forwardIdentity;
            auto compRef = findStoredCompReference(identityFrame);
            if (!compRef) {
                storeCompReference(identityFrame, nullptr, nullptr, RGYOpenCLEvent(), RGYOpenCLEvent());
                compRef = findStoredCompReference(identityFrame);
            }
            if (compRef) {
                compRef->hasInlineParams = true;
                compRef->inlineParamsChroma = (!backwardReady || backwardChroma) && (!forwardReady || forwardChroma);
                compRef->backwardInlineParams = backwardParams;
                compRef->forwardInlineParams = forwardParams;
            }
        }
    }
    return RGY_ERR_NONE;
}

void RGYFilterRtgmc::attachStoredCompReferences(RGYFrameInfo *frame, std::vector<RGYOpenCLEvent> *wait_events) {
    if (!frame) {
        return;
    }
    RtgmcPendingCompRef *pending = nullptr;
    if (m_sharedAnalysisMode && m_sharedData.pendingCompRefs) {
        auto it = std::find_if(m_sharedData.pendingCompRefs->begin(), m_sharedData.pendingCompRefs->end(), [frame](const RtgmcPendingCompRef &entry) {
            return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
        });
        pending = (it != m_sharedData.pendingCompRefs->end()) ? &(*it) : nullptr;
    } else if (m_attachRetouchCompRefs) {
        pending = findStoredCompReference(frame);
    }
    if (!pending) {
        return;
    }
    if (pending->backward && rtgmcGetAttachedComp(frame, RGYRtgmcCompDirection::Backward, 1) == nullptr) {
        frame->dataList.push_back(pending->backward);
        if (wait_events && pending->backwardEvent() != nullptr) {
            wait_events->push_back(pending->backwardEvent);
        }
    }
    if (pending->forward && rtgmcGetAttachedComp(frame, RGYRtgmcCompDirection::Forward, 1) == nullptr) {
        frame->dataList.push_back(pending->forward);
        if (wait_events && pending->forwardEvent() != nullptr) {
            wait_events->push_back(pending->forwardEvent);
        }
    }
}

RGY_ERR RGYFilterRtgmc::cacheSourceFrame(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    if (m_sharedAnalysisMode) {
        return RGY_ERR_NONE;
    }
    const auto capacity = sourceCacheCapacity();
    if (capacity <= 0) {
        return RGY_ERR_NONE;
    }
    m_sourceCacheNext %= (int)capacity;
    auto &entry = m_sourceCache[m_sourceCacheNext];
    // KFM等の上流キャッシュがFrameRef付きで不変ソースフレームを渡してきた場合はコピーを省略する。
    auto attachedFrame = rtgmcGetAttachedFrameRef(frame);
    if (attachedFrame && attachedFrame->frame.ptr[0] == frame->ptr[0]
        && !cmpFrameInfoCspResolution(&attachedFrame->frame, frame)) {
        entry.frame = attachedFrame;
        entry.key = RtgmcFrameKey(frame);
        entry.event = wait_events.empty() ? RGYOpenCLEvent() : wait_events.back();
        m_sourceCacheNext = (m_sourceCacheNext + 1) % (int)capacity;
        return RGY_ERR_NONE;
    }
    if (!entry.frame || entry.frame.use_count() > 1 || cmpFrameInfoCspResolution(&entry.frame->frame, frame)) {
        entry.frame = std::shared_ptr<RGYCLFrame>(m_cl->createFrameBuffer(*frame).release());
        if (!entry.frame) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate source cache frame.\n"));
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    RGYOpenCLEvent copyEvent;
    auto err = m_cl->copyFrame(&entry.frame->frame, frame, nullptr, queue, wait_events, &copyEvent, RGYFrameCopyMode::FRAME, "rtgmc.source_cache");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to cachesource frame: %s.\n"), get_err_mes(err));
        return err;
    }
    copyFramePropWithoutRes(&entry.frame->frame, frame);
    entry.key = RtgmcFrameKey(frame);
    entry.event = copyEvent;
    m_sourceCacheNext = (m_sourceCacheNext + 1) % (int)capacity;
    return RGY_ERR_NONE;
}

const RGYFilterRtgmc::RtgmcSourceCacheFrame *RGYFilterRtgmc::findCachedSourceEntry(const RGYFrameInfo *frame) const {
    if (!frame) {
        return nullptr;
    }
    const auto &cache = m_sharedAnalysisMode && m_sharedData.sourceCache ? *m_sharedData.sourceCache : m_sourceCache;
    auto cached = std::find_if(cache.begin(), cache.end(), [frame](const RtgmcSourceCacheFrame &entry) {
        return entry.frame && entry.key.matches(frame);
    });
    if (cached == cache.end()) {
        cached = std::find_if(cache.begin(), cache.end(), [frame](const RtgmcSourceCacheFrame &entry) {
            return entry.frame && entry.key.matchesFrameIdentity(frame);
        });
    }
    if (cached == cache.end()) {
        const RtgmcSourceCacheFrame *best = nullptr;
        for (const auto &entry : cache) {
            if (!entry.frame || entry.key.inputFrameId != frame->inputFrameId || entry.key.duration <= 0) {
                continue;
            }
            const auto start = entry.key.timestamp;
            const auto end = start + entry.key.duration;
            if (start <= frame->timestamp && frame->timestamp < end
                && (!best || best->key.timestamp < entry.key.timestamp)) {
                best = &entry;
            }
        }
        if (best) {
            return best;
        }
    }
    if (cached == cache.end()) {
        const RtgmcSourceCacheFrame *best = nullptr;
        for (const auto &entry : cache) {
            if (!entry.frame || entry.key.inputFrameId != frame->inputFrameId || entry.key.timestamp > frame->timestamp) {
                continue;
            }
            if (!best || best->key.timestamp < entry.key.timestamp) {
                best = &entry;
            }
        }
        if (best) {
            return best;
        }
    }
    if (cached == cache.end()) {
        cached = std::find_if(cache.begin(), cache.end(), [frame](const RtgmcSourceCacheFrame &entry) {
            return entry.frame && entry.key.inputFrameId == frame->inputFrameId;
        });
    }
    return (cached != cache.end()) ? &(*cached) : nullptr;
}

const RGYFrameInfo *RGYFilterRtgmc::findCachedSourceFrame(const RGYFrameInfo *frame, std::vector<RGYOpenCLEvent> *wait_events) {
    const auto cached = findCachedSourceEntry(frame);
    if (!cached) {
        return nullptr;
    }
    if (wait_events && cached->event() != nullptr) {
        wait_events->push_back(cached->event);
    }
    return &cached->frame->frame;
}

int RGYFilterRtgmc::sourceFieldForFrame(const RGYFrameInfo *frame) const {
    if (!frame) {
        return 0;
    }
    const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
    const auto cached = findCachedSourceEntry(frame);
    bool tff = true;
    if (rtgmcParam) {
        if (rtgmcParam->rtgmc.bob.order == VppRtgmcBobOrder::BFF) {
            tff = false;
        } else if (rtgmcParam->rtgmc.bob.order == VppRtgmcBobOrder::TFF) {
            tff = true;
        } else if (cached && cached->frame) {
            tff = (cached->frame->frame.picstruct & RGY_PICSTRUCT_BFF) == 0;
        } else {
            tff = (frame->picstruct & RGY_PICSTRUCT_BFF) == 0;
        }
    }
    if (!cached || cached->key.duration <= 0) {
        return tff ? 0 : 1;
    }
    const auto halfDuration = (cached->key.duration + 1) / 2;
    return (frame->timestamp >= cached->key.timestamp + halfDuration)
        ? (tff ? 1 : 0)
        : (tff ? 0 : 1);
}

size_t RGYFilterRtgmc::sourceCacheCapacity() const {
    // キャッシュ容量はprimingの下限撤去前と同じ値を保つ。
    const auto requiredFrames = std::max(8, requiredPrimingSourceFrames()) + RGY_RTGMC_MAX_OUT_FRAMES + RGY_RTGMC_MAX_RETURN_FRAMES;
    return std::min(m_sourceCache.size(), (size_t)std::max(8, requiredFrames));
}

void RGYFilterRtgmc::storeEdiReference(const RGYFrameInfo *frame, const std::shared_ptr<RGYFrameDataRtgmcEdi> &edi, const RGYOpenCLEvent &event) {
    if (!frame || !edi) {
        return;
    }
    const auto key = RtgmcFrameKey(frame);
    auto pending = std::find_if(m_pendingEdiRefs.begin(), m_pendingEdiRefs.end(), [&key](const RtgmcPendingEdiRef &entry) {
        return entry.key.inputFrameId == key.inputFrameId
            && entry.key.timestamp == key.timestamp
            && entry.key.duration == key.duration;
    });
    if (pending == m_pendingEdiRefs.end()) {
        m_pendingEdiRefs.push_back(RtgmcPendingEdiRef{ key, edi, event });
    } else {
        pending->edi = edi;
        pending->event = event;
    }
    while (m_pendingEdiRefs.size() > RTGMC_MAX_STORED_EDI_REFS) {
        m_pendingEdiRefs.pop_front();
    }
}

RGYFilterRtgmc::RtgmcPendingEdiRef *RGYFilterRtgmc::findStoredEdiReference(const RGYFrameInfo *frame) {
    if (!frame) {
        return nullptr;
    }
    auto pending = std::find_if(m_pendingEdiRefs.begin(), m_pendingEdiRefs.end(), [frame](const RtgmcPendingEdiRef &entry) {
        return entry.key.matches(frame);
    });
    if (pending != m_pendingEdiRefs.end()) {
        return &(*pending);
    }
    pending = std::find_if(m_pendingEdiRefs.begin(), m_pendingEdiRefs.end(), [frame](const RtgmcPendingEdiRef &entry) {
        return entry.key.matchesFrameIdentity(frame);
    });
    return (pending != m_pendingEdiRefs.end()) ? &(*pending) : nullptr;
}

void RGYFilterRtgmc::clearStoredEdiReference(const RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    m_pendingEdiRefs.erase(std::remove_if(m_pendingEdiRefs.begin(), m_pendingEdiRefs.end(), [frame](const RtgmcPendingEdiRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    }), m_pendingEdiRefs.end());
}

void RGYFilterRtgmc::storeCompReference(const RGYFrameInfo *frame, const std::shared_ptr<RGYFrameData> &backward, const std::shared_ptr<RGYFrameData> &forward,
    const RGYOpenCLEvent &backwardEvent, const RGYOpenCLEvent &forwardEvent) {
    if (!frame) {
        return;
    }
    const auto key = RtgmcFrameKey(frame);
    auto pending = std::find_if(m_pendingCompRefs.begin(), m_pendingCompRefs.end(), [frame](const RtgmcPendingCompRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    });
    if (pending == m_pendingCompRefs.end()) {
        m_pendingCompRefs.push_back(RtgmcPendingCompRef());
        pending = std::prev(m_pendingCompRefs.end());
        pending->key = key;
    }
    if (backward) {
        pending->backward = backward;
        pending->backwardEvent = backwardEvent;
    }
    if (forward) {
        pending->forward = forward;
        pending->forwardEvent = forwardEvent;
    }
}

RGYFilterRtgmc::RtgmcPendingCompRef *RGYFilterRtgmc::findStoredCompReference(const RGYFrameInfo *frame) {
    if (!frame) {
        return nullptr;
    }
    auto pending = std::find_if(m_pendingCompRefs.begin(), m_pendingCompRefs.end(), [frame](const RtgmcPendingCompRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    });
    return (pending != m_pendingCompRefs.end()) ? &(*pending) : nullptr;
}

void RGYFilterRtgmc::clearStoredCompReferences(const RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    m_pendingCompRefs.erase(std::remove_if(m_pendingCompRefs.begin(), m_pendingCompRefs.end(), [frame](const RtgmcPendingCompRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    }), m_pendingCompRefs.end());
}

RGY_ERR RGYFilterRtgmc::storePostLimitBaseReference(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!m_enablePostTR2Limit || !frame || !frame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    auto sharedFrame = getSharedFrameBuffer(frame);
    if (!sharedFrame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocatepost-TR2 limit base frame.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    RGYOpenCLEvent copyEvent;
    auto err = m_cl->copyFrame(&sharedFrame->frame, frame, nullptr, queue, wait_events, &copyEvent, RGYFrameCopyMode::FRAME, "rtgmc.post_tr2_base_ref");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copypost-TR2 limit base frame: %s.\n"), get_err_mes(err));
        return err;
    }
    copyFramePropWithoutRes(&sharedFrame->frame, frame);
    const auto key = RtgmcFrameKey(frame);
    auto pending = std::find_if(m_pendingPostLimitBaseRefs.begin(), m_pendingPostLimitBaseRefs.end(), [frame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    });
    if (pending == m_pendingPostLimitBaseRefs.end()) {
        m_pendingPostLimitBaseRefs.push_back(RtgmcPendingFrameRef());
        pending = std::prev(m_pendingPostLimitBaseRefs.end());
        pending->key = key;
    }
    pending->frame = std::move(sharedFrame);
    pending->event = copyEvent;
    while (m_pendingPostLimitBaseRefs.size() > RTGMC_MAX_STORED_POST_LIMIT_BASE_REFS) {
        m_pendingPostLimitBaseRefs.pop_front();
    }
    return RGY_ERR_NONE;
}

RGYFilterRtgmc::RtgmcPendingFrameRef *RGYFilterRtgmc::findPostLimitBaseReference(const RGYFrameInfo *frame) {
    if (!frame) {
        return nullptr;
    }
    auto pending = std::find_if(m_pendingPostLimitBaseRefs.begin(), m_pendingPostLimitBaseRefs.end(), [frame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    });
    return (pending != m_pendingPostLimitBaseRefs.end()) ? &(*pending) : nullptr;
}

void RGYFilterRtgmc::clearPostLimitBaseReference(const RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    m_pendingPostLimitBaseRefs.erase(std::remove_if(m_pendingPostLimitBaseRefs.begin(), m_pendingPostLimitBaseRefs.end(), [frame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    }), m_pendingPostLimitBaseRefs.end());
}

RGY_ERR RGYFilterRtgmc::storeMatchCorrectionBaseReference(int stage, const RGYFrameInfo *keyFrame, const RGYFrameInfo *baseFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (stage < 0 || stage >= (int)m_matchCorrectionPasses.size() || !keyFrame || !keyFrame->ptr[0] || !baseFrame || !baseFrame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    auto sharedFrame = getSharedFrameBuffer(baseFrame);
    if (!sharedFrame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate source-match correction base frame.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    RGYOpenCLEvent copyEvent;
    auto err = m_cl->copyFrame(&sharedFrame->frame, baseFrame, nullptr, queue, wait_events, &copyEvent, RGYFrameCopyMode::FRAME, "rtgmc.match_correction_base_ref");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy source-match correction base frame: %s.\n"), get_err_mes(err));
        return err;
    }
    copyFramePropWithoutRes(&sharedFrame->frame, baseFrame);
    auto &baseRefs = m_matchCorrectionPasses[stage].composeBaseRefs;
    const auto key = RtgmcFrameKey(keyFrame);
    auto pending = std::find_if(baseRefs.begin(), baseRefs.end(), [keyFrame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(keyFrame) || entry.key.matchesFrameIdentity(keyFrame);
    });
    if (pending == baseRefs.end()) {
        baseRefs.push_back(RtgmcPendingFrameRef());
        pending = std::prev(baseRefs.end());
        pending->key = key;
    }
    pending->frame = std::move(sharedFrame);
    pending->event = copyEvent;
    while (baseRefs.size() > RTGMC_MAX_STORED_MATCH_CORRECTION_BASE_REFS) {
        baseRefs.pop_front();
    }
    return RGY_ERR_NONE;
}

RGYFilterRtgmc::RtgmcPendingFrameRef *RGYFilterRtgmc::findMatchCorrectionBaseReference(int stage, const RGYFrameInfo *frame) {
    if (stage < 0 || stage >= (int)m_matchCorrectionPasses.size() || !frame) {
        return nullptr;
    }
    auto &baseRefs = m_matchCorrectionPasses[stage].composeBaseRefs;
    auto pending = std::find_if(baseRefs.begin(), baseRefs.end(), [frame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    });
    return (pending != baseRefs.end()) ? &(*pending) : nullptr;
}

void RGYFilterRtgmc::clearMatchCorrectionBaseReference(int stage, const RGYFrameInfo *frame) {
    if (stage < 0 || stage >= (int)m_matchCorrectionPasses.size() || !frame) {
        return;
    }
    auto &baseRefs = m_matchCorrectionPasses[stage].composeBaseRefs;
    baseRefs.erase(std::remove_if(baseRefs.begin(), baseRefs.end(), [frame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    }), baseRefs.end());
}

void RGYFilterRtgmc::enqueueSourceMatchFrameProp(const RGYFrameInfo *frame) {
    if (frame) {
        m_pendingSourceMatchFrameProps.emplace_back(frame);
    }
}

RGY_ERR RGYFilterRtgmc::applySourceMatchFrameProp(RGYFrameInfo *frame) {
    if (!frame) {
        return RGY_ERR_INVALID_PARAM;
    }
    if (m_pendingSourceMatchFrameProps.empty()) {
        AddMessage(RGY_LOG_ERROR, _T("source match output frame property queue is empty.\n"));
        return RGY_ERR_INVALID_CALL;
    }
    const auto key = m_pendingSourceMatchFrameProps.front();
    m_pendingSourceMatchFrameProps.pop_front();
    frame->inputFrameId = key.inputFrameId;
    frame->timestamp = key.timestamp;
    frame->duration = key.duration;
    return RGY_ERR_NONE;
}

void RGYFilterRtgmc::attachStoredEdiReference(RGYFrameInfo *frame, std::vector<RGYOpenCLEvent> *wait_events) {
    if (!frame || rtgmcGetAttachedEdi(frame) != nullptr) {
        return;
    }
    RtgmcPendingEdiRef *pending = nullptr;
    if (m_sharedAnalysisMode && m_sharedData.pendingEdiRefs) {
        auto it = std::find_if(m_sharedData.pendingEdiRefs->begin(), m_sharedData.pendingEdiRefs->end(), [frame](const RtgmcPendingEdiRef &entry) {
            return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
        });
        pending = (it != m_sharedData.pendingEdiRefs->end()) ? &(*it) : nullptr;
    } else {
        pending = findStoredEdiReference(frame);
    }
    if (!pending || !pending->edi) {
        return;
    }
    frame->dataList.push_back(pending->edi);
    if (wait_events && pending->event() != nullptr) {
        wait_events->push_back(pending->event);
    }
}

RGY_ERR RGYFilterRtgmc::initBorderFrame(const RGYFrameInfo &frameInfo) {
    RGYFrameInfo borderFrameInfo = frameInfo;
    borderFrameInfo.height += RGY_RTGMC_BORDER_PIXELS_Y * 2;
    m_borderFrame = m_cl->createFrameBuffer(borderFrameInfo);
    if (!m_borderFrame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocateborder frame.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    return buildBorderCopyProgram(borderFrameInfo);
}

RGY_ERR RGYFilterRtgmc::buildBorderCopyProgram(const RGYFrameInfo &frameInfo) {
    const auto options = strsprintf("-D RTGMC_BORDER_BIT_DEPTH=%d", RGY_CSP_BIT_DEPTH[frameInfo.csp]);
    m_borderCopy.set(m_cl->buildResourceAsync(_T("RGY_FILTER_RTGMC_BORDER_CL"), _T("EXE_DATA"), options.c_str()));
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::runBorderCopy(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, bool crop,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!m_borderCopy.get()) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build/loadborder edge-copy kernel.\n"));
        return RGY_ERR_OPENCL_CRUSH;
    }
    RGYOpenCLEvent prevEvent;
    std::vector<RGYOpenCLEvent> planeWaitEvents = wait_events;
    const int planes = RGY_CSP_PLANES[pInputFrame->csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto planeIn = getPlane(pInputFrame, (RGY_PLANE)iplane);
        auto planeOut = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        const int edgeRows = crop ? (planeIn.height - planeOut.height) / 2 : (planeOut.height - planeIn.height) / 2;
        const bool validPlaneSize = planeOut.width == planeIn.width
            && edgeRows >= 0
            && ((crop && planeIn.height == planeOut.height + edgeRows * 2)
                || (!crop && planeOut.height == planeIn.height + edgeRows * 2));
        if (!validPlaneSize) {
            AddMessage(RGY_LOG_ERROR, _T("invalidborder/crop plane size: in %dx%d, out %dx%d.\n"),
                planeIn.width, planeIn.height, planeOut.width, planeOut.height);
            return RGY_ERR_INVALID_PARAM;
        }
        RGYOpenCLEvent planeEvent;
        const auto local = RGYWorkSize(32, 8);
        const auto global = RGYWorkSize(planeOut.width, planeOut.height);
        auto err = m_borderCopy.get()->kernel(crop ? "kernel_rtgmc_border_crop" : "kernel_rtgmc_border_edge").config(queue, local, global, planeWaitEvents, &planeEvent).launch(
            (cl_mem)planeOut.ptr[0], planeOut.pitch[0], planeOut.width, planeOut.height,
            (cl_mem)planeIn.ptr[0], planeIn.pitch[0], planeIn.width, planeIn.height,
            edgeRows);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s(%s): %s.\n"),
                crop ? _T("kernel_rtgmc_border_crop") : _T("kernel_rtgmc_border_edge"),
                RGY_CSP_NAMES[pInputFrame->csp], get_err_mes(err));
            return err;
        }
        prevEvent = planeEvent;
        planeWaitEvents.clear();
        if (prevEvent() != nullptr) {
            planeWaitEvents.push_back(prevEvent);
        }
    }
    if (event && prevEvent() != nullptr) {
        *event = prevEvent;
    }
    copyFramePropWithoutRes(pOutputFrame, pInputFrame);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::addBorderToInput(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!m_borderFrame) {
        AddMessage(RGY_LOG_ERROR, _T("border frame is not initialized.\n"));
        return RGY_ERR_INVALID_CALL;
    }
    return runBorderCopy(&m_borderFrame->frame, frame, false, queue, wait_events, event);
}

RGY_ERR RGYFilterRtgmc::copyFinalOutput(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
    if (rtgmcParam && rtgmcParam->rtgmc.border) {
        return runBorderCopy(pOutputFrame, pInputFrame, true, queue, wait_events, event);
    }
    return m_cl->copyFrame(pOutputFrame, pInputFrame, nullptr, queue, wait_events, event, RGYFrameCopyMode::FRAME, "rtgmc.final_output");
}

bool RGYFilterRtgmc::noiseRestoreEnabled() const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
    return prm
        && prm->rtgmc.noise.noiseProcess == 1
        && (prm->rtgmc.noise.grainRestore > 0.0f || prm->rtgmc.noise.noiseRestore > 0.0f);
}

RGY_ERR RGYFilterRtgmc::storeNoiseReference(const RGYFrameInfo *baseFrame, RGYFrameInfo *denoisedFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!noiseRestoreEnabled() || !m_noiseDiffFilter || !baseFrame || !denoisedFrame || !baseFrame->ptr[0] || !denoisedFrame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    int diffOutNum = 0;
    RGYFrameInfo *diffOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
    RGYOpenCLEvent diffEvent;
    auto sts = m_noiseDiffFilter->run_filter(baseFrame, denoisedFrame, diffOutFrames, &diffOutNum, queue, wait_events, &diffEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (diffOutNum <= 0 || !diffOutFrames[0] || !diffOutFrames[0]->ptr[0]) {
        return RGY_ERR_NONE;
    }
    auto sharedFrame = getSharedFrameBuffer(diffOutFrames[0]);
    if (!sharedFrame) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocatenoise reference frame.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    std::vector<RGYOpenCLEvent> copyWaitEvents;
    if (diffEvent() != nullptr) {
        copyWaitEvents.push_back(diffEvent);
    }
    RGYOpenCLEvent copyEvent;
    auto err = m_cl->copyFrame(&sharedFrame->frame, diffOutFrames[0], nullptr, queue, copyWaitEvents, &copyEvent, RGYFrameCopyMode::FRAME, "rtgmc.noise_ref");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copynoise reference frame: %s.\n"), get_err_mes(err));
        return err;
    }
    copyFramePropWithoutRes(&sharedFrame->frame, denoisedFrame);
    denoisedFrame->dataList.push_back(std::make_shared<RGYFrameDataRtgmcNoise>(sharedFrame, copyEvent));
    auto pending = std::find_if(m_pendingNoiseRefs.begin(), m_pendingNoiseRefs.end(), [denoisedFrame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(denoisedFrame) || entry.key.matchesFrameIdentity(denoisedFrame);
    });
    if (pending == m_pendingNoiseRefs.end()) {
        m_pendingNoiseRefs.push_back(RtgmcPendingFrameRef());
        pending = std::prev(m_pendingNoiseRefs.end());
        pending->key = RtgmcFrameKey(denoisedFrame);
    }
    pending->frame = sharedFrame;
    pending->event = copyEvent;
    while (m_pendingNoiseRefs.size() > RTGMC_MAX_STORED_EDI_REFS) {
        m_pendingNoiseRefs.pop_front();
    }
    return RGY_ERR_NONE;
}

RGYFilterRtgmc::RtgmcPendingFrameRef *RGYFilterRtgmc::findNoiseReference(const RGYFrameInfo *frame) {
    if (!frame) {
        return nullptr;
    }
    auto &noiseRefs = (m_sharedAnalysisMode && m_sharedData.pendingNoiseRefs) ? *m_sharedData.pendingNoiseRefs : m_pendingNoiseRefs;
    auto pending = std::find_if(noiseRefs.begin(), noiseRefs.end(), [frame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    });
    return (pending != noiseRefs.end()) ? &(*pending) : nullptr;
}

void RGYFilterRtgmc::clearNoiseReference(const RGYFrameInfo *frame) {
    if (!frame) {
        return;
    }
    m_pendingNoiseRefs.erase(std::remove_if(m_pendingNoiseRefs.begin(), m_pendingNoiseRefs.end(), [frame](const RtgmcPendingFrameRef &entry) {
        return entry.key.matches(frame) || entry.key.matchesFrameIdentity(frame);
    }), m_pendingNoiseRefs.end());
}

RGY_ERR RGYFilterRtgmc::initFilters(const std::shared_ptr<RGYFilterParamRtgmc> &prm) {
    RGYFrameInfo currentFrame = prm->frameIn;
    m_noiseFilter = nullptr;
    m_noiseDiffFilter.reset();
    if (prm->rtgmc.border) {
        auto sts = initBorderFrame(currentFrame);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        currentFrame = m_borderFrame->frame;
    }
    auto currentFps = prm->baseFps;
    const int nestedAnalyzeDelta = rtgmcNestedAnalyzeDelta(prm->rtgmc);
    m_enablePostTR2Limit = prm->rtgmc.retouch.slmode == 3 || prm->rtgmc.retouch.slmode == 4;

    if (prm->rtgmc.analyze.delta != nestedAnalyzeDelta) {
        AddMessage(RGY_LOG_WARN,
            _T("nested analyze delta=%d is adjusted to delta=%d to match the currently implemented shared MV/SAD references.\n"),
            prm->rtgmc.analyze.delta, nestedAnalyzeDelta);
    }
    auto initOne = [&](std::unique_ptr<RGYFilter> filter, std::shared_ptr<RGYFilterParam> childParam) {
        childParam->frameIn = currentFrame;
        childParam->frameOut = currentFrame;
        childParam->baseFps = currentFps;
        childParam->bOutOverwrite = false;
        auto sts = filter->init(childParam, m_pLog);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        currentFrame = childParam->frameOut;
        currentFps = childParam->baseFps;
        m_filters.push_back(std::move(filter));
        return RGY_ERR_NONE;
    };
    auto initBypass = [&]() {
        m_filters.push_back(nullptr);
        return RGY_ERR_NONE;
    };
    auto rtgDegrainRuntimeParam = [&](VppDegrain degrain, const TCHAR *stage) {
        if (!rtgmcDegrainOverlapSupported(degrain)) {
            AddMessage(RGY_LOG_WARN,
                _T("%s overlap=%d is adjusted to %d because the current Degrain backend supports overlap=0, blksize/4 or blksize/2.\n"),
                stage, degrain.overlap, degrain.blksize / 2);
            degrain.overlap = degrain.blksize / 2;
        }
        return degrain;
    };

    if (m_sharedAnalysisMode) {
        // shared stages: BOB/SEARCH_PREFILTER/ANALYZE/NOISE/EDI/INPUTTYPE_BLEND are all bypassed
        for (int i = RTGMC_FILTER_BOB; i <= RTGMC_FILTER_INPUTTYPE_BLEND; i++) {
            auto sts = initBypass();
            if (sts != RGY_ERR_NONE) return sts;
        }
    } else {
    {
        auto filter = std::make_unique<RGYFilterRtgmcBob>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcBob>();
        param->order = (prm->rtgmc.bob.order == VppRtgmcBobOrder::TFF) ? RGYRtgmcBobFieldOrder::TFF
            : (prm->rtgmc.bob.order == VppRtgmcBobOrder::BFF) ? RGYRtgmcBobFieldOrder::BFF
            : RGYRtgmcBobFieldOrder::Auto;
        param->timebase = prm->timebase;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
    }
    {
        auto filter = std::make_unique<RGYFilterRtgmcSearchPrefilter>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcSearchPrefilter>();
        param->tr0 = prm->rtgmc.searchPrefilter.tr0;
        param->rep0Thin = prm->rtgmc.searchPrefilter.rep0Thin;
        param->rep0Pad = prm->rtgmc.searchPrefilter.rep0Pad;
        param->searchRefine = prm->rtgmc.searchPrefilter.searchRefine;
        param->tvRange = prm->rtgmc.searchPrefilter.tvRange;
        param->chromaMotion = prm->rtgmc.searchPrefilter.chromaMotion;
        // Search-luma side data is kept only inside the nested filter chain.
        param->attachSearchLuma = true;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
    }
    {
        auto filter = std::make_unique<RGYFilterDegrain>(m_cl);
        auto param = std::make_shared<RGYFilterParamDegrain>();
        param->degrain = rtgDegrainRuntimeParam(prm->rtgmc.analyze, _T("analyze"));
        param->degrain.delta = nestedAnalyzeDelta;
        param->degrain.mode = VppDegrainMode::Analyze;
        param->degrain.stage = VppDegrainStage::TR1;
        // TR1/TR2 have their own temporal delay, so a single latest direct result
        // cannot identify the frame being emitted by those filters. Keep the
        // analysis payload internal to the nested chain and erase it at final output.
        param->attachAnalysisData = true;
        // search-prefilter出力に添付された内容同一の入力キャッシュをアンカーに使う。
        param->zeroCopyCache = true;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
    }
    {
        std::unique_ptr<RGYFilter> filter;
        if (prm->rtgmc.noise.noiseProcess == 1 && rtgmcNoiseDenoiserUsesNLMeans(prm->rtgmc.noise.denoiser)) {
            auto noise = std::make_unique<RGYFilterDenoiseNLMeans>(m_cl);
            auto noiseParam = std::make_shared<RGYFilterParamDenoiseNLMeans>();
            noiseParam->frameIn = currentFrame;
            noiseParam->frameOut = currentFrame;
            noiseParam->baseFps = currentFps;
            noiseParam->bOutOverwrite = false;
            noiseParam->nlmeans.sigma = prm->rtgmc.noise.sigma / 255.0f;
            noiseParam->nlmeans.processChroma = prm->rtgmc.noise.chromaNoise;
            auto sts = noise->init(noiseParam, m_pLog);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            m_noiseFilter = noise.get();
            filter = std::move(noise);
            currentFrame = noiseParam->frameOut;
            currentFps = noiseParam->baseFps;
        } else if (prm->rtgmc.noise.noiseProcess == 1) {
            AddMessage(RGY_LOG_DEBUG, _T("denoiser=%s is mapped to QSVEnc fft3d.\n"),
                get_cx_desc(list_vpp_rtgmc_noise_denoiser, (int)prm->rtgmc.noise.denoiser));
            auto noise = std::make_unique<RGYFilterDenoiseFFT3D>(m_cl);
            auto noiseParam = std::make_shared<RGYFilterParamDenoiseFFT3D>();
            noiseParam->frameIn = currentFrame;
            noiseParam->frameOut = currentFrame;
            noiseParam->baseFps = currentFps;
            noiseParam->bOutOverwrite = false;
            noiseParam->fft3d.enable = true;
            noiseParam->fft3d.sigma = prm->rtgmc.noise.sigma;
            noiseParam->fft3d.amount = 1.0f;
            noiseParam->fft3d.block_size = FILTER_DEFAULT_DENOISE_FFT3D_BLOCK_SIZE;
            noiseParam->fft3d.overlap = FILTER_DEFAULT_DENOISE_FFT3D_OVERLAP;
            noiseParam->fft3d.overlap2 = FILTER_DEFAULT_DENOISE_FFT3D_OVERLAP2;
            noiseParam->fft3d.method = FILTER_DEFAULT_DENOISE_FFT3D_METHOD;
            noiseParam->fft3d.temporal = 0;
            noiseParam->fft3d.precision = VppFpPrecision::VPP_FP_PRECISION_AUTO;
            noiseParam->processChroma = prm->rtgmc.noise.chromaNoise;
            auto sts = noise->init(noiseParam, m_pLog);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            m_noiseFilter = noise.get();
            filter = std::move(noise);
            currentFrame = noiseParam->frameOut;
            currentFps = noiseParam->baseFps;
        } else {
            m_noiseFilter = nullptr;
            auto sts = initBypass();
            if (sts != RGY_ERR_NONE) return sts;
        }
        if (filter) {
            m_filters.push_back(std::move(filter));
        }
    }
    if (prm->rtgmc.noise.grainRestore > 0.0f || prm->rtgmc.noise.noiseRestore > 0.0f) {
        m_noiseDiffFilter = std::make_unique<RGYFilterRtgmcPrimitive>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcPrimitive>();
        param->frameIn = currentFrame;
        param->frameOut = currentFrame;
        param->baseFps = currentFps;
        param->bOutOverwrite = false;
        param->op = RGYRtgmcPrimitiveOp::MakeDiff;
        param->processChroma = prm->rtgmc.noise.chromaNoise;
        param->planes = prm->rtgmc.noise.chromaNoise ? 0x07 : 0x01;
        auto sts = m_noiseDiffFilter->init(param, m_pLog);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    {
        auto filter = std::make_unique<RGYFilterRtgmcEdi>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcEdi>();
        param->mode = prm->rtgmc.edi.mode;
        param->chromaEdi = prm->rtgmc.edi.chromaEdi;
        param->nnsize = prm->rtgmc.edi.nnsize;
        param->nneurons = prm->rtgmc.edi.nneurons;
        param->ediqual = prm->rtgmc.edi.ediqual;
        param->order = prm->rtgmc.bob.order;
        param->sourceFrameIn = currentFrame;
        param->sourceBaseFps = prm->baseFps;
        param->sourceTimebase = prm->timebase;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
        sts = initRetouchCompFilters(prm, currentFrame, currentFps);
        if (sts != RGY_ERR_NONE) return sts;
    }
    if (rtgmcInputTypeBlendEnabled(prm->rtgmc)) {
#if RGY_HAS_RTGMC_MMASK_FILTER
        auto filter = std::make_unique<RGYFilterRtgmcMMask>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcMMask>();
        param->kind = 1;
        param->ml = prm->rtgmc.progSADMask;
        param->gamma = prm->rtgmc.progSADMaskGamma;
        param->time = 100;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
        AddMessage(RGY_LOG_DEBUG, _T("InputTypeBlend is enabled: input_type=%d, prog_sad_mask=%.3f, gamma=%.3f.\n"),
            prm->rtgmc.inputType, prm->rtgmc.progSADMask, prm->rtgmc.progSADMaskGamma);
#else
        return RGY_ERR_UNSUPPORTED;
#endif
    } else {
        auto sts = initBypass();
        if (sts != RGY_ERR_NONE) return sts;
    }
    }
    const RGYFrameInfo rtgmcSourceFrameIn = currentFrame;
    {
        auto filter = std::make_unique<RGYFilterDegrain>(m_cl);
        auto param = std::make_shared<RGYFilterParamDegrain>();
        param->degrain = rtgDegrainRuntimeParam(prm->rtgmc.tr1, _T("tr1"));
        param->degrain.mode = VppDegrainMode::Degrain;
        param->degrain.stage = VppDegrainStage::TR1;
        // TR1の入力はEDI出力で、attachEdiReferenceが作った内容同一のプールコピー
        // (rtgmc.edi_ref)が添付されている。それをアンカーにキャッシュコピーを省略する。
        param->zeroCopyCache = true;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
    }
    {
        if (prm->rtgmc.rep1.repThin == 0) {
            auto sts = initBypass();
            if (sts != RGY_ERR_NONE) return sts;
            AddMessage(RGY_LOG_DEBUG, _T("rep1 shimmer repair stage is skipped because rep-thin=0.\n"));
        } else {
            auto filter = std::make_unique<RGYFilterRtgmcShimmerRepair>(m_cl);
            auto param = std::make_shared<RGYFilterParamRtgmcShimmerRepair>();
            param->stage = RGYRtgmcShimmerRepairStage::PreRetouch;
            param->repairThin = prm->rtgmc.rep1.repThin;
            param->repairPad = prm->rtgmc.rep1.repPad;
            param->processChroma = prm->rtgmc.rep1.repChroma;
            auto sts = initOne(std::move(filter), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
    }
    {
        auto filter = std::make_unique<RGYFilterRtgmcLossless>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcLossless>();
        param->level = 2;
        param->inputType = (prm->rtgmc.lossless == 2) ? prm->rtgmc.inputType : 0;
        param->sourceField = 0;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
    }
    {
        auto filter = std::make_unique<RGYFilterRtgmcRetouch>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcRetouch>();
        param->rtgmc_retouch = prm->rtgmc.retouch;
        param->skipPostTR2LimitModes = true;
        param->rtgmc_retouch.tr1 = prm->rtgmc.tr1.delta;
        param->rtgmc_retouch.tr2 = prm->rtgmc.tr2.delta;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
    }
    {
        RGY_ERR sts = RGY_ERR_NONE;
        if (prm->rtgmc.noise.grainRestore > 0.0f) {
            auto filter = std::make_unique<RGYFilterRtgmcPrimitive>(m_cl);
            auto param = std::make_shared<RGYFilterParamRtgmcPrimitive>();
            param->op = RGYRtgmcPrimitiveOp::AddWeightedDiff;
            param->weight = clamp(prm->rtgmc.noise.grainRestore, 0.0f, 1.0f);
            param->processChroma = prm->rtgmc.noise.chromaNoise;
            param->planes = prm->rtgmc.noise.chromaNoise ? 0x07 : 0x01;
            sts = initOne(std::move(filter), param);
        } else {
            sts = initBypass();
        }
        if (sts != RGY_ERR_NONE) return sts;
    }
    {
        if (prm->rtgmc.tr2.delta <= 0) {
            auto sts = initBypass();
            if (sts != RGY_ERR_NONE) return sts;
            AddMessage(RGY_LOG_DEBUG, _T("TR2 Degrain stage is skipped because tr2 delta=%d.\n"), prm->rtgmc.tr2.delta);
        } else {
            auto filter = std::make_unique<RGYFilterDegrain>(m_cl);
            auto param = std::make_shared<RGYFilterParamDegrain>();
            param->degrain = rtgDegrainRuntimeParam(prm->rtgmc.tr2, _T("tr2"));
            param->degrain.mode = VppDegrainMode::Degrain;
            param->degrain.stage = VppDegrainStage::TR2;
            auto sts = initOne(std::move(filter), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
    }
    {
        if (prm->rtgmc.rep2.repThin == 0) {
            auto sts = initBypass();
            if (sts != RGY_ERR_NONE) return sts;
            AddMessage(RGY_LOG_DEBUG, _T("rep2 shimmer repair stage is skipped because rep-thin=0.\n"));
        } else {
            auto filter = std::make_unique<RGYFilterRtgmcShimmerRepair>(m_cl);
            auto param = std::make_shared<RGYFilterParamRtgmcShimmerRepair>();
            param->stage = RGYRtgmcShimmerRepairStage::PostTR2;
            param->repairThin = prm->rtgmc.rep2.repThin;
            param->repairPad = prm->rtgmc.rep2.repPad;
            param->processChroma = prm->rtgmc.rep2.repChroma;
            auto sts = initOne(std::move(filter), param);
            if (sts != RGY_ERR_NONE) return sts;
        }
    }
    {
        auto filter = std::make_unique<RGYFilterRtgmcRetouch>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcRetouch>();
        param->rtgmc_retouch = prm->rtgmc.retouch;
        param->rtgmc_retouch.smode = 0;
        param->rtgmc_retouch.sharpness = 0.0f;
        param->rtgmc_retouch.svthin = 0.0f;
        param->rtgmc_retouch.sbb = 0;
        param->rtgmc_retouch.slmode = m_enablePostTR2Limit ? prm->rtgmc.retouch.slmode : 0;
        param->rtgmc_retouch.tr1 = prm->rtgmc.tr1.delta;
        param->rtgmc_retouch.tr2 = prm->rtgmc.tr2.delta;
        auto sts = m_enablePostTR2Limit ? initOne(std::move(filter), param) : initBypass();
        if (sts != RGY_ERR_NONE) return sts;
        if (m_enablePostTR2Limit) {
            AddMessage(RGY_LOG_DEBUG, _T("post-TR2 retouch limit stage is enabled for slmode=%d.\n"), prm->rtgmc.retouch.slmode);
        }
    }
    {
        auto filter = std::make_unique<RGYFilterRtgmcLossless>(m_cl);
        auto param = std::make_shared<RGYFilterParamRtgmcLossless>();
        param->level = 1;
        param->inputType = (prm->rtgmc.lossless == 1) ? prm->rtgmc.inputType : 0;
        param->sourceField = 0;
        auto sts = initOne(std::move(filter), param);
        if (sts != RGY_ERR_NONE) return sts;
    }
    {
        RGY_ERR sts = RGY_ERR_NONE;
        if (prm->rtgmc.noise.noiseRestore > 0.0f) {
            auto filter = std::make_unique<RGYFilterRtgmcPrimitive>(m_cl);
            auto param = std::make_shared<RGYFilterParamRtgmcPrimitive>();
            param->op = RGYRtgmcPrimitiveOp::AddWeightedDiff;
            param->weight = clamp(prm->rtgmc.noise.noiseRestore, 0.0f, 1.0f);
            param->processChroma = prm->rtgmc.noise.chromaNoise;
            param->planes = prm->rtgmc.noise.chromaNoise ? 0x07 : 0x01;
            sts = initOne(std::move(filter), param);
        } else {
            sts = initBypass();
        }
        if (sts != RGY_ERR_NONE) return sts;
    }

    {
        auto sts = initSourceMatchCorrectionFilters(prm, rtgmcSourceFrameIn, currentFrame, prm->baseFps, prm->timebase, currentFps);
        if (sts != RGY_ERR_NONE) return sts;
    }

    prm->frameOut = currentFrame;
    if (prm->rtgmc.border) {
        prm->frameOut.height = prm->frameIn.height;
    }
    prm->baseFps = currentFps;
    auto sts = AllocFrameBuf(prm->frameOut, RGY_RTGMC_MAX_OUT_FRAMES);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocateoutput buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }
    for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(pParam);
    auto sts = checkParam(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    m_sharedAnalysisMode = prm->sharedAnalysisMode;
    close();
    m_param = prm;
    sts = initFilters(prm);
    if (sts != RGY_ERR_NONE) {
        close();
        return sts;
    }
    setFilterInfo(prm->print());
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::runSourceMatchCorrectionPass(int stageIdx, RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    *pOutputFrameNum = 0;
    if (stageIdx < 0 || stageIdx >= (int)m_matchCorrectionPasses.size()) {
        return RGY_ERR_INVALID_PARAM;
    }
    auto &pass = m_matchCorrectionPasses[stageIdx];
    if (!pass.correctionBuild) {
        if (pInputFrame && pInputFrame->ptr[0]) {
            ppOutputFrames[(*pOutputFrameNum)++] = pInputFrame;
        }
        return RGY_ERR_NONE;
    }

    auto runAddDiff = [&](RGYFrameInfo *diffFrame, const RGYFrameInfo *fallbackBaseFrame, const RGYFrameInfo *propFrame, const std::vector<RGYOpenCLEvent> &addWaitEvents,
        RGYFrameInfo **addOutFrames, int *addOutFrameNum, RGYOpenCLEvent *addEvent) {
        auto baseRef = findMatchCorrectionBaseReference(stageIdx, diffFrame);
        const RGYFrameInfo *baseFrame = (baseRef && baseRef->frame) ? &baseRef->frame->frame : fallbackBaseFrame;
        if (!baseFrame || !baseFrame->ptr[0]) {
            addOutFrames[(*addOutFrameNum)++] = diffFrame;
            return RGY_ERR_NONE;
        }
        auto waits = addWaitEvents;
        if (baseRef && baseRef->event() != nullptr) {
            waits.push_back(baseRef->event);
        }
        int outNum = 0;
        RGYFrameInfo *outFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
        auto sts = pass.correctionApply->run_filter(baseFrame, diffFrame, outFrames, &outNum, queue, waits, addEvent);
        clearMatchCorrectionBaseReference(stageIdx, diffFrame);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        for (int i = 0; i < outNum; i++) {
            copyFramePropWithoutRes(outFrames[i], propFrame ? propFrame : diffFrame);
            addOutFrames[(*addOutFrameNum)++] = outFrames[i];
        }
        return RGY_ERR_NONE;
    };

    if (!pInputFrame || !pInputFrame->ptr[0]) {
        if (!pass.correctionTemporalFilter) {
            return RGY_ERR_NONE;
        }
        int diffOutNum = 0;
        RGYFrameInfo *diffOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
        RGYFrameInfo drainFrame;
        RGYOpenCLEvent diffEvent;
        auto sts = pass.correctionTemporalFilter->filter(&drainFrame, diffOutFrames, &diffOutNum, queue, {}, &diffEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        std::vector<RGYOpenCLEvent> addWaitEvents;
        if (diffEvent() != nullptr) {
            addWaitEvents.push_back(diffEvent);
        }
        for (int i = 0; i < diffOutNum; i++) {
            sts = runAddDiff(diffOutFrames[i], nullptr, nullptr, addWaitEvents, ppOutputFrames, pOutputFrameNum, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        return RGY_ERR_NONE;
    }

    auto sourceWaitEvents = wait_events;
    const RGYFrameInfo *sourceFrame = findCachedSourceFrame(pInputFrame, &sourceWaitEvents);
    if (!sourceFrame) {
        AddMessage(RGY_LOG_ERROR, _T("source-match correction stage %d source frame is missing for inputFrameId=%d.\n"), stageIdx + 1, pInputFrame->inputFrameId);
        return RGY_ERR_INVALID_CALL;
    }

    int sourceOutNum = 0;
    RGYFrameInfo *sourceOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
    RGYOpenCLEvent sourceEvent;
    auto sts = pass.interpolator->run_filter(pInputFrame, sourceFrame, sourceFrame, sourceOutFrames, &sourceOutNum, queue, sourceWaitEvents, &sourceEvent);
    if (sts != RGY_ERR_NONE || sourceOutNum <= 0) {
        return sts;
    }
    std::vector<RGYOpenCLEvent> diffWaitEvents;
    if (sourceEvent() != nullptr) {
        diffWaitEvents.push_back(sourceEvent);
    }

    int diffOutNum = 0;
    RGYFrameInfo *diffOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
    RGYOpenCLEvent diffEvent;
    sts = pass.correctionBuild->run_filter(sourceOutFrames[0], pInputFrame, diffOutFrames, &diffOutNum, queue, diffWaitEvents, &diffEvent);
    if (sts != RGY_ERR_NONE || diffOutNum <= 0) {
        return sts;
    }
    int adjustedOutNum = 0;
    RGYFrameInfo *adjustedOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
    RGYOpenCLEvent adjustedEvent;
    if (pass.correctionSpatialPrepass) {
        std::vector<RGYOpenCLEvent> adjustWaitEvents;
        if (diffEvent() != nullptr) {
            adjustWaitEvents.push_back(diffEvent);
        }
        sts = pass.correctionSpatialPrepass->filter(diffOutFrames[0], adjustedOutFrames, &adjustedOutNum, queue, adjustWaitEvents, &adjustedEvent);
        if (sts != RGY_ERR_NONE || adjustedOutNum <= 0) {
            return sts;
        }
    } else {
        adjustedOutNum = diffOutNum;
        for (int i = 0; i < adjustedOutNum; i++) {
            adjustedOutFrames[i] = diffOutFrames[i];
        }
        adjustedEvent = diffEvent;
    }

    std::vector<RGYOpenCLEvent> addWaitEvents;
    if (adjustedEvent() != nullptr) {
        addWaitEvents.push_back(adjustedEvent);
    }
    if (pass.fusedCorrectionApply) {
        for (int i = 0; i < adjustedOutNum; i++) {
            copyFramePropWithoutRes(adjustedOutFrames[i], pInputFrame);
            ppOutputFrames[(*pOutputFrameNum)++] = adjustedOutFrames[i];
        }
        if (event && adjustedEvent() != nullptr) {
            *event = adjustedEvent;
        }
    } else if (pass.correctionTemporalFilter) {
        RGYFilterDegrain *analyze = nullptr;
        if (m_sharedAnalysisMode && m_sharedData.analyzeFilter) {
            analyze = m_sharedData.analyzeFilter;
        } else {
            analyze = dynamic_cast<RGYFilterDegrain *>(m_filters[RTGMC_FILTER_ANALYZE].get());
        }
        if (analyze) {
            pass.correctionTemporalFilter->setDirectAnalyzeResultSet(analyze->analyzeResultSet());
        }
        sts = storeMatchCorrectionBaseReference(stageIdx, adjustedOutFrames[0], pInputFrame, queue, wait_events);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        int degrainOutNum = 0;
        RGYFrameInfo *degrainOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
        RGYOpenCLEvent degrainEvent;
        sts = pass.correctionTemporalFilter->filter(adjustedOutFrames[0], degrainOutFrames, &degrainOutNum, queue, addWaitEvents, &degrainEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        addWaitEvents.clear();
        if (degrainEvent() != nullptr) {
            addWaitEvents.push_back(degrainEvent);
        }
        for (int i = 0; i < degrainOutNum; i++) {
            sts = runAddDiff(degrainOutFrames[i], pInputFrame, degrainOutFrames[i], addWaitEvents, ppOutputFrames, pOutputFrameNum, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
    } else {
        sts = storeMatchCorrectionBaseReference(stageIdx, adjustedOutFrames[0], pInputFrame, queue, wait_events);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = runAddDiff(adjustedOutFrames[0], pInputFrame, pInputFrame, addWaitEvents, ppOutputFrames, pOutputFrameNum, event);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (pass.correctionEnhance && *pOutputFrameNum > 0) {
        int enhanceOutNum = 0;
        RGYFrameInfo *enhanceOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
        RGYOpenCLEvent enhanceEvent;
        auto enhanceWaitEvents = (event && (*event)() != nullptr) ? std::vector<RGYOpenCLEvent>{ *event } : std::vector<RGYOpenCLEvent>();
        sts = pass.correctionEnhance->filter(ppOutputFrames[0], enhanceOutFrames, &enhanceOutNum, queue, enhanceWaitEvents, &enhanceEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        *pOutputFrameNum = 0;
        for (int i = 0; i < enhanceOutNum; i++) {
            ppOutputFrames[(*pOutputFrameNum)++] = enhanceOutFrames[i];
        }
        if (event && enhanceEvent() != nullptr) {
            *event = enhanceEvent;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::runSourceMatchCorrectionPasses(int firstStage, int lastStage, RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    *pOutputFrameNum = 0;
    RGYFrameInfo *stageInFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { pInputFrame };
    int stageInNum = (pInputFrame && pInputFrame->ptr[0]) ? 1 : 0;
    std::vector<RGYOpenCLEvent> stageWaitEvents = wait_events;
    RGYOpenCLEvent stageEvent;
    for (int stageIdx = firstStage; stageIdx <= lastStage; stageIdx++) {
        RGYFrameInfo *stageOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
        int stageOutNum = 0;
        if (stageInNum == 0) {
            auto sts = runSourceMatchCorrectionPass(stageIdx, nullptr, stageOutFrames, &stageOutNum, queue, {}, &stageEvent);
            if (sts != RGY_ERR_NONE) return sts;
        } else {
            for (int i = 0; i < stageInNum; i++) {
                int oneOutNum = 0;
                RGYFrameInfo *oneOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
                auto sts = runSourceMatchCorrectionPass(stageIdx, stageInFrames[i], oneOutFrames, &oneOutNum, queue, stageWaitEvents, &stageEvent);
                if (sts != RGY_ERR_NONE) return sts;
                for (int j = 0; j < oneOutNum; j++) {
                    if (stageOutNum >= RGY_RTGMC_MAX_OUT_FRAMES) {
                        AddMessage(RGY_LOG_ERROR, _T("too many source-match correction output frames.\n"));
                        return RGY_ERR_UNKNOWN;
                    }
                    stageOutFrames[stageOutNum++] = oneOutFrames[j];
                }
            }
        }
        stageInNum = stageOutNum;
        for (int i = 0; i < stageOutNum; i++) {
            stageInFrames[i] = stageOutFrames[i];
        }
        stageWaitEvents.clear();
        if (stageEvent() != nullptr) {
            stageWaitEvents.push_back(stageEvent);
        }
    }
    *pOutputFrameNum = stageInNum;
    for (int i = 0; i < stageInNum; i++) {
        ppOutputFrames[i] = stageInFrames[i];
    }
    if (event && stageEvent() != nullptr) {
        *event = stageEvent;
    }
    return RGY_ERR_NONE;
}

static std::vector<RGYOpenCLEvent> rtgmcPropagateWaitEvents(const std::vector<RGYOpenCLEvent> &wait_events, const RGYOpenCLEvent &event) {
    if (event() != nullptr) {
        return { event };
    }
    return wait_events;
}

static RGY_ERR rtgmcBypassFilter(RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum) {
    *pOutputFrameNum = 0;
    ppOutputFrames[0] = nullptr;
    if (!pInputFrame || !pInputFrame->ptr[0]) {
        return RGY_ERR_NONE;
    }
    ppOutputFrames[(*pOutputFrameNum)++] = pInputFrame;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::runNestedFilter(size_t filterIdx, RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    const bool hasInputFrame = pInputFrame && pInputFrame->ptr[0];
    if (filterIdx < m_filters.size() && !m_filters[filterIdx]) {
        return rtgmcBypassFilter(pInputFrame, ppOutputFrames, pOutputFrameNum);
    }
    if (filterIdx == RTGMC_FILTER_EDI) {
        auto edi = dynamic_cast<RGYFilterRtgmcEdi *>(m_filters[filterIdx].get());
        if (!edi) {
            AddMessage(RGY_LOG_ERROR, _T("InvalidEDI filter instance.\n"));
            return RGY_ERR_INVALID_CALL;
        }
        auto ediWaitEvents = wait_events;
        const RGYFrameInfo *pSourceInputFrame = hasInputFrame ? findCachedSourceFrame(pInputFrame, &ediWaitEvents) : nullptr;
        return edi->run_filter(pInputFrame, pInputFrame, pSourceInputFrame, ppOutputFrames, pOutputFrameNum, queue, ediWaitEvents, event);
    }

    if (filterIdx == RTGMC_FILTER_NOISE) {
        if (m_noiseFilter) {
            return m_noiseFilter->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
        }
        return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    }

    if (filterIdx == RTGMC_FILTER_ADD_NOISE1 || filterIdx == RTGMC_FILTER_ADD_NOISE2) {
        if (!hasInputFrame) {
            *pOutputFrameNum = 0;
            return RGY_ERR_NONE;
        }
        auto addNoise = dynamic_cast<RGYFilterRtgmcPrimitive *>(m_filters[filterIdx].get());
        const auto addNoiseParam = addNoise ? dynamic_cast<const RGYFilterParamRtgmcPrimitive *>(addNoise->GetFilterParam()) : nullptr;
        if (!addNoise || !addNoiseParam) {
            AddMessage(RGY_LOG_ERROR, _T("Invalidadd-noise filter instance.\n"));
            return RGY_ERR_INVALID_CALL;
        }
        if (addNoiseParam->op != RGYRtgmcPrimitiveOp::AddWeightedDiff) {
            return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
        }
        auto addWaitEvents = wait_events;
        const RGYFrameInfo *noiseFrame = nullptr;
        const auto attachedNoise = rtgmcGetAttachedNoise(pInputFrame);
        if (attachedNoise && attachedNoise->frame() && attachedNoise->frame()->ptr[0]) {
            noiseFrame = attachedNoise->frame();
            if (attachedNoise->event()() != nullptr) {
                addWaitEvents.push_back(attachedNoise->event());
            }
        } else {
            auto noiseRef = findNoiseReference(pInputFrame);
            if (noiseRef && noiseRef->frame && noiseRef->frame->frame.ptr[0]) {
                noiseFrame = &noiseRef->frame->frame;
                if (noiseRef->event() != nullptr) {
                    addWaitEvents.push_back(noiseRef->event);
                }
            }
        }
        if (!noiseFrame) {
            AddMessage(RGY_LOG_DEBUG, _T("noise restore reference is missing; passing the frame through.\n"));
            *pOutputFrameNum = 0;
            ppOutputFrames[(*pOutputFrameNum)++] = pInputFrame;
            return RGY_ERR_NONE;
        }
        return addNoise->run_filter(pInputFrame, noiseFrame, ppOutputFrames, pOutputFrameNum, queue, addWaitEvents, event);
    }

    if (filterIdx == RTGMC_FILTER_INPUTTYPE_BLEND) {
        const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
        if (!rtgmcParam || !rtgmcInputTypeBlendEnabled(rtgmcParam->rtgmc)) {
            return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
        }
        if (!hasInputFrame) {
            return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
        }
#if RGY_HAS_RTGMC_MMASK_FILTER
        auto inputTypeBlend = dynamic_cast<RGYFilterRtgmcMMask *>(m_filters[filterIdx].get());
        auto analyze = dynamic_cast<RGYFilterDegrain *>(m_filters[RTGMC_FILTER_ANALYZE].get());
        if (!inputTypeBlend || !analyze) {
            AddMessage(RGY_LOG_ERROR, _T("InvalidInputTypeBlend filter instance.\n"));
            return RGY_ERR_INVALID_CALL;
        }
        auto blendWaitEvents = wait_events;
        const RGYFrameInfo *pSourceInputFrame = findCachedSourceFrame(pInputFrame, &blendWaitEvents);
        if (!pSourceInputFrame) {
            AddMessage(RGY_LOG_ERROR, _T("InputTypeBlend source frame is missing for inputFrameId=%d.\n"), pInputFrame->inputFrameId);
            return RGY_ERR_INVALID_CALL;
        }
        RGYFilterDegrain *analyzeForBlend = analyze;
        if (m_sharedAnalysisMode && m_sharedData.analyzeFilter) {
            analyzeForBlend = m_sharedData.analyzeFilter;
        }
        auto analyzeResult = rgy_degrain_get_analyze_result(pInputFrame);
        if (!analyzeResult.valid()) {
            analyzeResult = analyzeForBlend->analyzeResult();
        }
        if (analyzeResult.valid()
            && (analyzeResult.inputFrameId != pInputFrame->inputFrameId || analyzeResult.timestamp != pInputFrame->timestamp)) {
            AddMessage(RGY_LOG_ERROR, _T("InputTypeBlend MV/SAD result does not match the frame identity.\n"));
            return RGY_ERR_INVALID_CALL;
        }
        return inputTypeBlend->run_filter(pSourceInputFrame, pInputFrame, analyzeResult,
            ppOutputFrames, pOutputFrameNum, queue, blendWaitEvents, event);
#else
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-mmask filter is not available in this build.\n"));
        return RGY_ERR_UNSUPPORTED;
#endif
    }

    if (filterIdx == RTGMC_FILTER_TR1 || filterIdx == RTGMC_FILTER_TR2) {
        if (filterIdx == RTGMC_FILTER_TR2) {
            const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
            if (rtgmcParam && rtgmcParam->rtgmc.tr2.delta <= 0) {
                return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
            }
        }
        RGYFilterDegrain *analyze = nullptr;
        if (m_sharedAnalysisMode && m_sharedData.analyzeFilter) {
            analyze = m_sharedData.analyzeFilter;
        } else {
            analyze = dynamic_cast<RGYFilterDegrain *>(m_filters[RTGMC_FILTER_ANALYZE].get());
        }
        auto degrain = dynamic_cast<RGYFilterDegrain *>(m_filters[filterIdx].get());
        if (!analyze || !degrain) {
            AddMessage(RGY_LOG_ERROR, _T("Invaliddegrain filter instance.\n"));
            return RGY_ERR_INVALID_CALL;
        }
        if (!degrain->setDirectAnalyzeResultSet(analyze->analyzeResultSet())) {
            AddMessage(RGY_LOG_DEBUG, _T("direct MV/SAD result is not ready; degrain will use its fallback path.\n"));
        }
        return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    }

    if (filterIdx == RTGMC_FILTER_PRE_RETOUCH_SHIMMER_REPAIR || filterIdx == RTGMC_FILTER_POST_TR2_SHIMMER_REPAIR) {
        if (!hasInputFrame) {
            return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
        }
        auto repair = dynamic_cast<RGYFilterRtgmcShimmerRepair *>(m_filters[filterIdx].get());
        if (!repair) {
            AddMessage(RGY_LOG_ERROR, _T("Invalid shimmer repair filter instance.\n"));
            return RGY_ERR_INVALID_CALL;
        }
        auto repairWaitEvents = wait_events;
        attachStoredEdiReference(pInputFrame, &repairWaitEvents);
        const auto edi = rtgmcGetAttachedEdi(pInputFrame);
        if (!edi || !edi->frame()) {
            AddMessage(RGY_LOG_WARN, _T("rtgmc shimmer repair stage %d EDI reference is missing; falling back to single-input repair path.\n"),
                filterIdx == RTGMC_FILTER_PRE_RETOUCH_SHIMMER_REPAIR ? 1 : 2);
            return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, repairWaitEvents, event);
        }
        return repair->run_filter(pInputFrame, edi->frame(), ppOutputFrames, pOutputFrameNum, queue, repairWaitEvents, event);
    }

    if (filterIdx == RTGMC_FILTER_FINAL_SOURCE_FIELD_RESTORE || filterIdx == RTGMC_FILTER_PRE_RETOUCH_SOURCE_FIELD_RESTORE) {
        const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
        const int activeLevel = rtgmcParam ? rtgmcParam->rtgmc.lossless : 0;
        const int filterLevel = (filterIdx == RTGMC_FILTER_FINAL_SOURCE_FIELD_RESTORE) ? 1 : 2;
        if (activeLevel != filterLevel) {
            *pOutputFrameNum = 0;
            if (hasInputFrame) {
                ppOutputFrames[(*pOutputFrameNum)++] = pInputFrame;
            }
            return RGY_ERR_NONE;
        }
        if (!hasInputFrame) {
            return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
        }
        auto lossless = dynamic_cast<RGYFilterRtgmcLossless *>(m_filters[filterIdx].get());
        if (!lossless) {
            AddMessage(RGY_LOG_ERROR, _T("Invalidlossless filter instance.\n"));
            return RGY_ERR_INVALID_CALL;
        }
        auto losslessWaitEvents = wait_events;
        const RGYFrameInfo *pSourceInputFrame = findCachedSourceFrame(pInputFrame, &losslessWaitEvents);
        if (!pSourceInputFrame) {
            AddMessage(RGY_LOG_ERROR, _T("Lossless=%d source frame is missing for inputFrameId=%d.\n"),
                filterLevel, pInputFrame->inputFrameId);
            return RGY_ERR_INVALID_CALL;
        }
        return lossless->run_filter(pInputFrame, pSourceInputFrame, sourceFieldForFrame(pInputFrame),
            ppOutputFrames, pOutputFrameNum, queue, losslessWaitEvents, event);
    }

    if (filterIdx == RTGMC_FILTER_RETOUCH || filterIdx == RTGMC_FILTER_POST_TR2_LIMIT) {
        if (!hasInputFrame) {
            return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
        }
        auto retouch = dynamic_cast<RGYFilterRtgmcRetouch *>(m_filters[filterIdx].get());
        if (!retouch) {
            AddMessage(RGY_LOG_ERROR, _T("Invalidretouch filter instance.\n"));
            return RGY_ERR_INVALID_CALL;
        }
        RGYRtgmcRetouchTemporalLimitFrames temporalLimit;
        auto repairWaitEvents = wait_events;
        const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
        const int slmode = rtgmcParam ? rtgmcParam->rtgmc.retouch.slmode : 0;
        if (filterIdx == RTGMC_FILTER_POST_TR2_LIMIT) {
            const auto baseRef = findPostLimitBaseReference(pInputFrame);
            if (baseRef && baseRef->frame) {
                retouch->setSpatialLimitBaseFrame(&baseRef->frame->frame);
                if (baseRef->event() != nullptr) {
                    repairWaitEvents.push_back(baseRef->event);
                }
            } else if (m_enablePostTR2Limit) {
                retouch->clearSpatialLimitBaseFrame();
                AddMessage(RGY_LOG_WARN, _T("post-TR2 slmode=%d base frame is missing; using current frame as limit base.\n"),
                    slmode);
            }
        }
        if (filterIdx == RTGMC_FILTER_RETOUCH || slmode == 3 || slmode == 4) {
            attachStoredEdiReference(pInputFrame, &repairWaitEvents);
            const auto edi = rtgmcGetAttachedEdi(pInputFrame);

            bool usedInlineComp = false;
            if (filterIdx == RTGMC_FILTER_RETOUCH) {
                auto compRef = findStoredCompReference(pInputFrame);
                if (compRef && compRef->hasInlineParams && edi && edi->frame()) {
                    std::array<RGYDegrainCompensateInlineParams, 3> combinedParams = compRef->backwardInlineParams;
                    for (int p = 0; p < 3; p++) {
                        combinedParams[p].refForw = compRef->forwardInlineParams[p].refBack;
                        combinedParams[p].refDirForw = compRef->forwardInlineParams[p].refDirBack;
                    }
                    const bool inlineCompChroma = (rtgmcParam ? rtgmcParam->rtgmc.tr1.chroma : true) && compRef->inlineParamsChroma;
                    retouch->setTemporalLimitInlineComp(edi->frame(), combinedParams, inlineCompChroma);
                    usedInlineComp = true;
                }
            }

            if (!usedInlineComp) {
                attachStoredCompReferences(pInputFrame, &repairWaitEvents);
                const auto motionBack = rtgmcGetAttachedComp(pInputFrame, RGYRtgmcCompDirection::Backward, 1);
                const auto motionForw = rtgmcGetAttachedComp(pInputFrame, RGYRtgmcCompDirection::Forward, 1);
                if (filterIdx == RTGMC_FILTER_POST_TR2_LIMIT && slmode == 3 && edi && edi->frame()) {
                    retouch->setSpatialLimitBaseFrame(edi->frame());
                }
                temporalLimit.ref = edi ? edi->frame() : nullptr;
                temporalLimit.motionBack = motionBack ? motionBack->frame() : temporalLimit.ref;
                temporalLimit.motionForw = motionForw ? motionForw->frame() : temporalLimit.ref;
                if (temporalLimit.valid()) {
                    retouch->setTemporalLimitFrames(temporalLimit);
                } else {
                    retouch->clearTemporalLimitFrames();
                    if (m_attachRetouchCompRefs) {
                        AddMessage(RGY_LOG_WARN, _T("retouch slmode=%d temporal references are incomplete; using retouch fallback for this frame.\n"),
                            slmode);
                    }
                }
            }
        }
        auto sts = retouch->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, repairWaitEvents, event);
        retouch->clearTemporalLimitFrames();
        retouch->clearSpatialLimitBaseFrame();
        return sts;
    }

    return m_filters[filterIdx]->filter(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
}

void RGYFilterRtgmc::eraseAnalyzeOutputUnusedFrameData(RGYFrameInfo *frame) {
    eraseRtgmcInvalidSourceTwinFrameData(frame);
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
    if (prm) {
        eraseRtgmcUnusedSearchLumaFrameData(frame, prm->rtgmc.sourceMatch,
            { m_filters[RTGMC_FILTER_TR1].get(), m_filters[RTGMC_FILTER_TR2].get(),
              m_retouchCompFilters[0].get(), m_retouchCompFilters[1].get() });
    }
}

RGY_ERR RGYFilterRtgmc::runThrough(size_t filterIdx, RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event, bool storePending, bool finalOutputWritten) {
    if (filterIdx >= m_filters.size()) {
        if (m_pendingOutputFrames.size() >= m_frameBuf.size()) {
            AddMessage(RGY_LOG_ERROR, _T("Too many pending output frames fromchain.\n"));
            return RGY_ERR_UNKNOWN;
        }
        if (!storePending && *pOutputFrameNum >= RGY_RTGMC_MAX_OUT_FRAMES) {
            AddMessage(RGY_LOG_ERROR, _T("Too many output frames fromchain.\n"));
            return RGY_ERR_UNKNOWN;
        }
        const int outputIndex = m_outputBufferIndex;
        m_outputBufferIndex = (m_outputBufferIndex + 1) % (int)m_frameBuf.size();
        auto pOut = &m_frameBuf[outputIndex]->frame;
        auto err = finalOutputWritten ? RGY_ERR_NONE : copyFinalOutput(pOut, pInputFrame, queue, wait_events, event);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to copyfinal output: %s.\n"), get_err_mes(err));
            return err;
        }
        copyFramePropWithoutRes(pOut, pInputFrame);
        eraseRtgmcInternalFrameData(pOut);
        clearStoredEdiReference(pOut);
        clearStoredCompReferences(pOut);
        clearPostLimitBaseReference(pOut);
        clearNoiseReference(pOut);
        for (int stage = 0; stage < (int)m_matchCorrectionPasses.size(); stage++) {
            clearMatchCorrectionBaseReference(stage, pOut);
        }
        const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
        if (rtgmcParam && rtgmcParam->rtgmc.sourceMatch > 0) {
            err = applySourceMatchFrameProp(pOut);
            if (err != RGY_ERR_NONE) {
                return err;
            }
        }
        if (storePending) {
            m_pendingOutputFrames.push_back(outputIndex);
        } else {
            ppOutputFrames[(*pOutputFrameNum)++] = pOut;
        }
        return RGY_ERR_NONE;
    }

    const auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
    // TR2有効時の遅延/drain経路は今回の対象外とし、末尾がRep2だけの場合に限定する。
    auto directOutput = filterIdx == RTGMC_FILTER_POST_TR2_SHIMMER_REPAIR && prm && !prm->rtgmc.border
        && prm->rtgmc.tr2.delta <= 0 && !m_filters[RTGMC_FILTER_POST_TR2_LIMIT]
        && prm->rtgmc.lossless != 1 && !m_filters[RTGMC_FILTER_ADD_NOISE2]
        && m_pendingOutputFrames.size() < m_frameBuf.size()
        && (storePending || *pOutputFrameNum < RGY_RTGMC_MAX_OUT_FRAMES)
        ? &m_frameBuf[m_outputBufferIndex]->frame : nullptr;
    std::shared_ptr<RGYCLFrame> ediDirectBuf;
    std::shared_ptr<RGYCLFrame> ediDirectNextBuf;
    RGYFilterRtgmcEdi *ediFilterForDirect = nullptr;
    if (filterIdx == RTGMC_FILTER_EDI && pInputFrame && pInputFrame->ptr[0] && m_ediSideDataFramePool) {
        if (m_ediDirectNextBuf
            && !cmpFrameInfoCspResolution(&m_ediDirectNextBuf->frame, pInputFrame)
            && m_ediDirectNextBuf->frame.bitdepth == pInputFrame->bitdepth) {
            // 前回のNNEDI3実行でスロット1のYを直接書き出し済みの枠を引き継ぐ(timestamp等は維持する)。
            ediDirectBuf = std::move(m_ediDirectNextBuf);
            ediDirectBuf->frame.dataList.clear();
        } else {
            m_ediDirectNextBuf.reset();
            ediDirectBuf = m_ediSideDataFramePool->acquire(pInputFrame);
            if (ediDirectBuf) {
                resetRtgmcFrameState(ediDirectBuf->frame);
            }
        }
        ediFilterForDirect = dynamic_cast<RGYFilterRtgmcEdi *>(m_filters[filterIdx].get());
        if (ediFilterForDirect) {
            ediDirectNextBuf = m_ediSideDataFramePool->acquire(pInputFrame);
            if (ediDirectNextBuf) {
                resetRtgmcFrameState(ediDirectNextBuf->frame);
                ediFilterForDirect->setNextDirectOutputFrame(&ediDirectNextBuf->frame);
            } else {
                ediFilterForDirect->setNextDirectOutputFrame(nullptr);
            }
        }
    }
    int childOutFrameNum = 0;
    RGYFrameInfo *childOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
    childOutFrames[0] = directOutput ? directOutput : (ediDirectBuf ? &ediDirectBuf->frame : nullptr);
    RGYOpenCLEvent childEvent;
    auto sts = runNestedFilter(filterIdx, pInputFrame, childOutFrames, &childOutFrameNum, queue, wait_events, &childEvent);
    if (ediFilterForDirect && ediFilterForDirect->consumeNextDirectOutputUsed() && ediDirectNextBuf) {
        m_ediDirectNextBuf = std::move(ediDirectNextBuf);
    }
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    const bool directWritten = directOutput && childOutFrameNum == 1 && childOutFrames[0] == directOutput;
    if (directWritten && event) *event = childEvent;
    auto childWaitEvents = rtgmcPropagateWaitEvents(wait_events, childEvent);
    // ediDirectBuf->frame.dataListに自身へのshared_ptrを入れると自己参照になるため、
    // 下流に渡す付帯情報だけを別RGYFrameInfoに分離して持つ。
    RGYFrameInfo ediDirectOutInfo;
    for (int i = 0; i < childOutFrameNum; i++) {
        const bool ediDirectWritten = (filterIdx == RTGMC_FILTER_EDI && ediDirectBuf && childOutFrames[i] == &ediDirectBuf->frame);
        if (ediDirectWritten) {
            ediDirectOutInfo = ediDirectBuf->frame;
            ediDirectBuf->frame.dataList.clear();
            childOutFrames[i] = &ediDirectOutInfo;
        }
        propagateRtgmcInternalFrameData(childOutFrames[i], pInputFrame);
        if (filterIdx == RTGMC_FILTER_ANALYZE) {
            eraseAnalyzeOutputUnusedFrameData(childOutFrames[i]);
        }
        auto nextWaitEvents = childWaitEvents;
        attachStoredEdiReference(childOutFrames[i], &nextWaitEvents);
        if (filterIdx == RTGMC_FILTER_NOISE) {
            auto noiseWaitEvents = wait_events;
            if (childEvent() != nullptr) {
                noiseWaitEvents.push_back(childEvent);
            }
            sts = storeNoiseReference(pInputFrame, childOutFrames[i], queue, noiseWaitEvents);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (filterIdx == RTGMC_FILTER_EDI) {
            // Rep1/Rep2 and retouch do not yet expose a stable explicit ref-input API.
            // Keep the edi reference on the frame itself so those workers can switch to it
            // (or to a future direct API) without touching the nested chain again.
            if (ediDirectWritten) {
                auto frameData = std::make_shared<RGYFrameDataRtgmcEdi>(ediDirectBuf, childOutFrames[i]->ptr[0]);
                childOutFrames[i]->dataList.push_back(frameData);
                storeEdiReference(childOutFrames[i], frameData, childEvent);
            } else {
                RGYOpenCLEvent ediRefEvent;
                sts = attachEdiReference(childOutFrames[i], queue, childWaitEvents, &ediRefEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                if (ediRefEvent() != nullptr) {
                    nextWaitEvents.push_back(ediRefEvent);
                }
            }
            sts = updateCompReferenceStore(childOutFrames[i], queue, childWaitEvents);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        } else if (filterIdx == RTGMC_FILTER_TR1) {
            attachStoredCompReferences(childOutFrames[i], &nextWaitEvents);
        }
        if (filterIdx == RTGMC_FILTER_RETOUCH) {
            sts = storePostLimitBaseReference(childOutFrames[i], queue, childWaitEvents);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        auto captureIntermediate = [&](RGYFrameInfo *frame, const std::vector<RGYOpenCLEvent> &captureWaitEvents) {
            if (filterIdx != RTGMC_FILTER_INPUTTYPE_BLEND || !m_captureIntermediate || !frame || !frame->ptr[0]) {
                return RGY_ERR_NONE;
            }
            std::shared_ptr<RGYCLFrame> buf;
            RGYOpenCLEvent captureEvent;
            const auto edi = rtgmcGetAttachedEdi(frame);
            if (edi && edi->sourcePtr0() == frame->ptr[0] && edi->frame() && edi->frame()->ptr[0]
                && !cmpFrameInfoCspResolution(edi->frame(), frame) && edi->frame()->bitdepth == frame->bitdepth
                && edi->frame()->inputFrameId == frame->inputFrameId && edi->frame()->timestamp == frame->timestamp) {
                // EDI出力と同じ画素を保持するバッファをUCFの中間画像にもそのまま再利用する (zero-copy)。
                buf = edi->frameRef();
                for (const auto &we : captureWaitEvents) {
                    if (we() != nullptr) {
                        auto err = queue.enqueueWait(we);
                        if (err != RGY_ERR_NONE) return err;
                    }
                }
                auto err = queue.getmarker(captureEvent);
                if (err != RGY_ERR_NONE) return err;
            } else {
                buf = getSharedFrameBuffer(frame);
                if (!buf) {
                    return RGY_ERR_MEMORY_ALLOC;
                }
                auto err = m_cl->copyFrame(&buf->frame, frame, nullptr, queue, captureWaitEvents, &captureEvent, RGYFrameCopyMode::FRAME, "rtgmc.intermediate_capture");
                if (err != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to copy RTGMC intermediate capture frame: %s.\n"), get_err_mes(err));
                    return err;
                }
                copyFramePropWithoutRes(&buf->frame, frame);
            }
            // EDIの実体へ参照を戻すと自己参照になるため、捕捉時の付帯情報は別RGYFrameInfoに持つ。
            auto frameInfo = buf->frame;
            copyFramePropWithoutRes(&frameInfo, frame);
            frameInfo.dataList.push_back(std::make_shared<RGYFrameDataRtgmcFrameRef>(buf));
            m_capturedIntermediates.push_back({ buf, std::move(frameInfo), captureEvent });
            return RGY_ERR_NONE;
        };
        const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
        if (rtgmcParam && rtgmcParam->rtgmc.sourceMatch >= 1 && filterIdx == RTGMC_FILTER_PRE_RETOUCH_SHIMMER_REPAIR) {
            int smOutNum = 0;
            RGYFrameInfo *smOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
            RGYOpenCLEvent smEvent;
            sts = runSourceMatchCorrectionPasses(0, rtgmcParam->rtgmc.sourceMatch - 1, childOutFrames[i], smOutFrames, &smOutNum, queue, nextWaitEvents, &smEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            auto smWaitEvents = rtgmcPropagateWaitEvents(nextWaitEvents, smEvent);
            for (int j = 0; j < smOutNum; j++) {
                enqueueSourceMatchFrameProp(smOutFrames[j]);
                sts = captureIntermediate(smOutFrames[j], smWaitEvents);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                sts = runThrough(filterIdx + 1, smOutFrames[j], ppOutputFrames, pOutputFrameNum, queue, smWaitEvents, event, storePending);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        } else {
            sts = captureIntermediate(childOutFrames[i], nextWaitEvents);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (m_analysisOnly && filterIdx == RTGMC_FILTER_INPUTTYPE_BLEND) {
                continue; // 中間データのキャプチャまでで止める (setAnalysisOnly参照)
            }
            sts = runThrough(directWritten ? m_filters.size() : filterIdx + 1, childOutFrames[i],
                ppOutputFrames, pOutputFrameNum, queue, nextWaitEvents, event, storePending, directWritten);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::drainFrom(size_t filterIdx, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, RGYOpenCLEvent *event) {
    if (m_drainComplete) {
        return RGY_ERR_NONE;
    }
    if (m_drainFilterIdx < filterIdx) {
        m_drainFilterIdx = filterIdx;
    }

    auto processDrainOutputs = [this, ppOutputFrames, pOutputFrameNum, &queue, event](
        const size_t currentFilterIdx,
        RGYFrameInfo **childOutFrames,
        const int childOutFrameNum,
        const RGYFrameInfo *drainFrame,
        const std::vector<RGYOpenCLEvent>& childWaitEvents) {
        auto sts = RGY_ERR_NONE;
        for (int i = 0; i < childOutFrameNum; i++) {
            propagateRtgmcInternalFrameData(childOutFrames[i], drainFrame);
            if (currentFilterIdx == RTGMC_FILTER_ANALYZE) {
                eraseAnalyzeOutputUnusedFrameData(childOutFrames[i]);
            }
            auto nextWaitEvents = childWaitEvents;
            attachStoredEdiReference(childOutFrames[i], &nextWaitEvents);
            if (currentFilterIdx == RTGMC_FILTER_NOISE) {
                sts = storeNoiseReference(drainFrame, childOutFrames[i], queue, childWaitEvents);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
            if (currentFilterIdx == RTGMC_FILTER_EDI) {
                RGYOpenCLEvent ediRefEvent;
                sts = attachEdiReference(childOutFrames[i], queue, childWaitEvents, &ediRefEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                if (ediRefEvent() != nullptr) {
                    nextWaitEvents.push_back(ediRefEvent);
                }
                sts = updateCompReferenceStore(childOutFrames[i], queue, childWaitEvents);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            } else if (currentFilterIdx == RTGMC_FILTER_TR1) {
                attachStoredCompReferences(childOutFrames[i], &nextWaitEvents);
            }
            if (currentFilterIdx == RTGMC_FILTER_RETOUCH) {
                sts = storePostLimitBaseReference(childOutFrames[i], queue, childWaitEvents);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
            const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
            if (rtgmcParam && rtgmcParam->rtgmc.sourceMatch >= 1 && currentFilterIdx == RTGMC_FILTER_PRE_RETOUCH_SHIMMER_REPAIR) {
                int smOutNum = 0;
                RGYFrameInfo *smOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
                RGYOpenCLEvent smEvent;
                sts = runSourceMatchCorrectionPasses(0, rtgmcParam->rtgmc.sourceMatch - 1, childOutFrames[i], smOutFrames, &smOutNum, queue, nextWaitEvents, &smEvent);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
                auto smWaitEvents = rtgmcPropagateWaitEvents(nextWaitEvents, smEvent);
                for (int j = 0; j < smOutNum; j++) {
                    enqueueSourceMatchFrameProp(smOutFrames[j]);
                    sts = runThrough(currentFilterIdx + 1, smOutFrames[j], ppOutputFrames, pOutputFrameNum, queue, smWaitEvents, event, true);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                }
            } else {
                sts = runThrough(currentFilterIdx + 1, childOutFrames[i], ppOutputFrames, pOutputFrameNum, queue, nextWaitEvents, event, true);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        return sts;
    };

    while (m_drainFilterIdx < m_filters.size()) {
        int childOutFrameNum = 0;
        RGYFrameInfo *childOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
        RGYFrameInfo drainFrame;
        RGYOpenCLEvent childEvent;
        auto sts = runNestedFilter(m_drainFilterIdx, &drainFrame, childOutFrames, &childOutFrameNum, queue, {}, &childEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        auto childWaitEvents = rtgmcPropagateWaitEvents({}, childEvent);
        if (childOutFrameNum > 0) {
            return processDrainOutputs(m_drainFilterIdx, childOutFrames, childOutFrameNum, &drainFrame, childWaitEvents);
        }
        if (m_drainFilterIdx == RTGMC_FILTER_EDI) {
            sts = drainCompReferenceStore(queue);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
        if (rtgmcParam && rtgmcParam->rtgmc.sourceMatch >= 1 && m_drainFilterIdx == RTGMC_FILTER_PRE_RETOUCH_SHIMMER_REPAIR) {
            int smOutNum = 0;
            RGYFrameInfo *smOutFrames[RGY_RTGMC_MAX_OUT_FRAMES] = { 0 };
            RGYOpenCLEvent smEvent;
            sts = runSourceMatchCorrectionPasses(0, rtgmcParam->rtgmc.sourceMatch - 1, nullptr, smOutFrames, &smOutNum, queue, {}, &smEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (smOutNum > 0) {
                auto smWaitEvents = rtgmcPropagateWaitEvents({}, smEvent);
                for (int i = 0; i < smOutNum; i++) {
                    enqueueSourceMatchFrameProp(smOutFrames[i]);
                    sts = runThrough(m_drainFilterIdx + 1, smOutFrames[i], ppOutputFrames, pOutputFrameNum, queue, smWaitEvents, event, true);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                }
                return RGY_ERR_NONE;
            }
        }
        m_drainFilterIdx++;
    }
    m_drainComplete = true;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::returnPendingFrames(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum) {
    *pOutputFrameNum = 0;
    while (!m_pendingOutputFrames.empty() && *pOutputFrameNum < RGY_RTGMC_MAX_RETURN_FRAMES) {
        const int outputIndex = m_pendingOutputFrames.front();
        m_pendingOutputFrames.pop_front();
        ppOutputFrames[(*pOutputFrameNum)++] = &m_frameBuf[outputIndex]->frame;
    }
    if (*pOutputFrameNum <= 0) {
        ppOutputFrames[0] = nullptr;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmc::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (queue.get() != m_cl->queue().get()) {
        return runFilterOnDefaultQueue(pInputFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    }
    *pOutputFrameNum = 0;
    if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
        m_draining = true;
        if (!m_pendingOutputFrames.empty()) {
            return returnPendingFrames(ppOutputFrames, pOutputFrameNum);
        }
        if (m_sharedAnalysisMode) {
            while (!m_pendingIntermediateInputs.empty()) {
                auto intermediate = std::move(m_pendingIntermediateInputs.front());
                m_pendingIntermediateInputs.pop_front();
                std::vector<RGYOpenCLEvent> intWaitEvents;
                if (intermediate.event() != nullptr) {
                    intWaitEvents.push_back(intermediate.event);
                }
                auto sts = runThrough(RTGMC_FILTER_TR1, &intermediate.frameInfo, ppOutputFrames, pOutputFrameNum, queue, intWaitEvents, event, false);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }
        }
        const size_t drainStartIdx = m_sharedAnalysisMode ? RTGMC_FILTER_TR1 : 0;
        while (m_pendingOutputFrames.empty() && !m_drainComplete) {
            auto sts = drainFrom(drainStartIdx, ppOutputFrames, pOutputFrameNum, queue, event);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        return returnPendingFrames(ppOutputFrames, pOutputFrameNum);
    }
    const auto rtgmcParam = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
    const RGYFrameInfo *chainInputFrame = pInputFrame;
    std::vector<RGYOpenCLEvent> chainWaitEvents = wait_events;
    RGYOpenCLEvent borderEvent;
    if (rtgmcParam && rtgmcParam->rtgmc.border) {
        auto sts = addBorderToInput(pInputFrame, queue, wait_events, &borderEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        chainInputFrame = &m_borderFrame->frame;
        chainWaitEvents.clear();
        if (borderEvent() != nullptr) {
            chainWaitEvents.push_back(borderEvent);
        }
    }
    if (m_debugResetAtFrame == 0) {
        const char *envVal = std::getenv("NVENC_RTGMC_DEBUG_RESET_AT");
        if (envVal && envVal[0] != '\0') {
            m_debugResetAtFrame = std::atoi(envVal);
            if (m_debugResetAtFrame <= 0) {
                m_debugResetAtFrame = -1;
            }
        } else {
            m_debugResetAtFrame = -1;
        }
    }
    if (m_debugResetAtFrame > 0 && m_nFrame == m_debugResetAtFrame) {
        fprintf(stderr, "[RGYFilterRtgmc] resetTemporalState triggered at frame %d\n", m_nFrame);
        resetTemporalState();
        m_debugResetAtFrame = -1;
    }
    m_nFrame++;

    m_drainFilterIdx = 0;
    m_draining = false;
    m_drainComplete = false;
    auto sts = cacheSourceFrame(chainInputFrame, queue, chainWaitEvents);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    m_inputFrame = *chainInputFrame;
    if (m_sharedAnalysisMode) {
        *pOutputFrameNum = 0;
        while (!m_pendingIntermediateInputs.empty()) {
            auto intermediate = std::move(m_pendingIntermediateInputs.front());
            m_pendingIntermediateInputs.pop_front();
            std::vector<RGYOpenCLEvent> intWaitEvents = chainWaitEvents;
            if (intermediate.event() != nullptr) {
                intWaitEvents.push_back(intermediate.event);
            }
            sts = runThrough(RTGMC_FILTER_TR1, &intermediate.frameInfo, ppOutputFrames, pOutputFrameNum, queue, intWaitEvents, event, false);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        return RGY_ERR_NONE;
    }
    return runThrough(0, &m_inputFrame, ppOutputFrames, pOutputFrameNum, queue, chainWaitEvents, event, false);
}

bool RGYFilterRtgmc::draining() const {
    return m_draining;
}

bool RGYFilterRtgmc::drainComplete() const {
    return m_draining && m_drainComplete && m_pendingOutputFrames.empty();
}

int RGYFilterRtgmc::requiredPrimingSourceFrames() const {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
    if (!prm) {
        return 8;
    }
    const auto& rtgmc = prm->rtgmc;
    // reset後に連続処理と同等の時間方向の状態を作るため、出力1フィールドが過去方向に依存する
    // 範囲(bob後のフィールド単位)を段ごとに積み上げて求める。
    // - 解析段: search prefilter(tr0) の出力を analyze(delta) が参照するので、両者の半径を足す。
    // - TR1以降: TR1/TR2 degrain と retouch(補償参照)、source match はいずれも解析段の出力
    //   (中間データ)を並列に参照するので、最大値を取る。
    // 共有解析モード(kfm UCFのbefore60/after60)は解析段を持たず中間データを受け取るため、TR1以降の分だけでよい。
    // 以前は max(8, 半径の最大値 + 4) としていたが、kfmのlazy reset/UCF置換のたびに必要以上のprimingが走り、
    // 1フレームの置換に十数source分のRTGMC処理を払って大きく低速化していた。
    const int analysisFields = std::max(0, rtgmc.searchPrefilter.tr0) + std::max(0, rtgmc.analyze.delta);
    const int sourceMatchMargin = std::max(0, rtgmc.sourceMatch) * std::max({ 1, std::max(0, rtgmc.matchTR1), std::max(0, rtgmc.matchTR2) });
    const int postFields = std::max({
        std::max(0, rtgmc.tr1.delta),
        std::max(0, rtgmc.tr2.delta),
        std::max(0, rtgmc.retouch.tr1),
        std::max(0, rtgmc.retouch.tr2),
        std::max(0, rtgmc.matchTR1),
        std::max(0, rtgmc.matchTR2)
    }) + sourceMatchMargin;
    const int dependFields = (m_sharedAnalysisMode ? 0 : analysisFields) + postFields;
    // 1 sourceは2フィールド。境界での丸めの余裕として1 source足す。
    return (dependFields + 1) / 2 + 1;
}

int RGYFilterRtgmc::requiredAnalysisPrimingSourceFrames() const {
    // setAnalysisOnly時に中間データ(解析段の出力)を連続処理と同等にするためのpriming量。
    // 考え方はrequiredPrimingSourceFramesと同じで、解析段の分だけを数える。
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
    if (!prm) {
        return 8;
    }
    const int analysisFields = std::max(0, prm->rtgmc.searchPrefilter.tr0) + std::max(0, prm->rtgmc.analyze.delta);
    return (analysisFields + 1) / 2 + 1;
}

void RGYFilterRtgmc::resetTemporalState() {
    for (auto &filter : m_filters) {
        if (filter) filter->resetTemporalState();
    }
    for (auto &filter : m_retouchCompFilters) {
        if (filter) filter->resetTemporalState();
    }
    for (auto &stage : m_matchCorrectionPasses) {
        if (stage.interpolator) stage.interpolator->resetTemporalState();
        if (stage.correctionBuild) stage.correctionBuild->resetTemporalState();
        if (stage.correctionSpatialPrepass) stage.correctionSpatialPrepass->resetTemporalState();
        if (stage.correctionTemporalFilter) stage.correctionTemporalFilter->resetTemporalState();
        if (stage.correctionApply) stage.correctionApply->resetTemporalState();
        if (stage.correctionEnhance) stage.correctionEnhance->resetTemporalState();
        stage.composeBaseRefs.clear();
    }
    if (m_noiseDiffFilter) {
        m_noiseDiffFilter->resetTemporalState();
    }
    m_pendingEdiRefs.clear();
    m_pendingCompRefs.clear();
    m_pendingPostLimitBaseRefs.clear();
    m_pendingNoiseRefs.clear();
    m_pendingOutputFrames.clear();
    m_pendingSourceMatchFrameProps.clear();
    m_ediDirectNextBuf.reset();
    if (m_ediSideDataFramePool) {
        const auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmc>(m_param);
        if (prm && prm->ediPoolResetRetainFrames > 0) {
            // 1440x1080の8bit YUV420は64枚分を目安にし、高解像度や高ビット深度での持ち越しを抑える。
            constexpr size_t maxEdiPoolBytes = 160ULL * 1024 * 1024;
            m_ediSideDataFramePool->trim(prm->ediPoolResetRetainFrames, maxEdiPoolBytes);
        } else {
            m_ediSideDataFramePool->clear();
        }
    }
    for (auto &frame : m_sourceCache) {
        frame.key = RtgmcFrameKey();
        frame.event.reset();
    }
    m_sourceCacheNext = 0;
    m_outputBufferIndex = 0;
    m_drainFilterIdx = 0;
    m_draining = false;
    m_drainComplete = false;
    m_capturedIntermediates.clear();
    m_pendingIntermediateInputs.clear();
    m_inputFrame = RGYFrameInfo();
    m_nFrame = 0;
}

void RGYFilterRtgmc::close() {
    m_filters.clear();
    m_noiseFilter = nullptr;
    for (auto &filter : m_retouchCompFilters) {
        filter.reset();
    }
    for (auto &stage : m_matchCorrectionPasses) {
        stage = RtgmcMatchCorrectionPass();
    }
    m_pendingEdiRefs.clear();
    m_pendingCompRefs.clear();
    m_pendingPostLimitBaseRefs.clear();
    m_noiseDiffFilter.reset();
    m_pendingNoiseRefs.clear();
    m_pendingOutputFrames.clear();
    m_pendingSourceMatchFrameProps.clear();
    if (m_sharedFramePool) {
        m_sharedFramePool->clear();
    }
    m_ediDirectNextBuf.reset();
    if (m_ediSideDataFramePool) {
        m_ediSideDataFramePool->clear();
    }
    for (auto &frame : m_sourceCache) {
        frame.key = RtgmcFrameKey();
        frame.frame.reset();
        frame.event.reset();
    }
    m_borderFrame.reset();
    m_borderCopy.clear();
    m_frameBuf.clear();
    m_sourceCacheNext = 0;
    m_outputBufferIndex = 0;
    m_drainFilterIdx = 0;
    m_draining = false;
    m_drainComplete = false;
    m_attachRetouchCompRefs = false;
    m_enablePostTR2Limit = false;
    m_capturedIntermediates.clear();
    m_pendingIntermediateInputs.clear();
    m_captureIntermediate = false;
    m_nFrame = 0;
    m_debugResetAtFrame = 0;
}
