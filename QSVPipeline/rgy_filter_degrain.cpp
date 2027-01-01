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

#include "rgy_filter_degrain.h"
#include "rgy_filter_degrain_common.h"
#include "rgy_filter_rtgmc_common.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "rgy_frame_info.h"
#include "rgy_resource.h"
#include "rgy_util.h"

namespace {
bool degrainChromaBuildEnabled(const RGY_CSP csp, const VppDegrain &degrain) {
    switch (RGY_CSP_CHROMA_FORMAT[csp]) {
    case RGY_CHROMAFMT_YUV420:
    case RGY_CHROMAFMT_YUV422:
    case RGY_CHROMAFMT_YUV444:
        return degrain.chroma;
    default:
        return false;
    }
}

int degrainChromaScaleX(const RGY_CSP csp) {
    switch (RGY_CSP_CHROMA_FORMAT[csp]) {
    case RGY_CHROMAFMT_YUV420:
    case RGY_CHROMAFMT_YUV422:
        return 2;
    case RGY_CHROMAFMT_YUV444:
        return 1;
    default:
        return 1;
    }
}

int degrainChromaScaleY(const RGY_CSP csp) {
    switch (RGY_CSP_CHROMA_FORMAT[csp]) {
    case RGY_CHROMAFMT_YUV420:
        return 2;
    case RGY_CHROMAFMT_YUV422:
    case RGY_CHROMAFMT_YUV444:
        return 1;
    default:
        return 1;
    }
}

uint32_t degrainInlineDisableMask(const RGYDegrainRefDisableArray &disableRefs, const int temporalDirections) {
    uint32_t mask = 0;
    for (int refDirection = 0; refDirection < std::min(temporalDirections, RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS); refDirection++) {
        if (disableRefs[refDirection]) {
            mask |= (1u << refDirection);
        }
    }
    return mask;
}

size_t degrainInlineOverlapBlendTableBytes(const int overlapX, const int overlapY) {
    return ((size_t)std::max(overlapX, 0) + (size_t)std::max(overlapY, 0)) * sizeof(float);
}

void degrainInlineFillOverlapBlendAxis(float *dst, const int overlap) {
    if (dst == nullptr || overlap <= 0) {
        return;
    }
    constexpr float pi = 3.14159265358979323846f;
    for (int i = 0; i < overlap; i++) {
        const float t = ((float)i + 0.5f) / (float)overlap;
        dst[i] = 0.5f + 0.5f * std::cos(pi * t);
    }
}

int degrainInlinePlaneScaleX(const RGYFrameInfo *frame, const RGY_PLANE plane) {
    return (!frame || plane == RGY_PLANE_Y) ? 1 : degrainChromaScaleX(frame->csp);
}

int degrainInlinePlaneScaleY(const RGYFrameInfo *frame, const RGY_PLANE plane) {
    return (!frame || plane == RGY_PLANE_Y) ? 1 : degrainChromaScaleY(frame->csp);
}

int degrainInlineScaleCovered(const int covered, const int scale) {
    return (covered + std::max(scale, 1) - 1) / std::max(scale, 1);
}

bool degrainInlineCanProcessChroma(const RGYFrameInfo *frame) {
    if (!frame || RGY_CSP_PLANES[frame->csp] < 3) {
        return false;
    }
    switch (RGY_CSP_CHROMA_FORMAT[frame->csp]) {
    case RGY_CHROMAFMT_YUV420:
    case RGY_CHROMAFMT_YUV422:
    case RGY_CHROMAFMT_YUV444:
        return true;
    default:
        return false;
    }
}

struct DegrainCLInclude {
    const TCHAR *resourceName;
    const char *includeName;
};

static const DegrainCLInclude DEGRAIN_CL_INCLUDES[] = {
    { _T("RGY_FILTER_DEGRAIN_COMMON_CL"),  "rgy_filter_degrain_common.cl" },
    { _T("RGY_FILTER_DEGRAIN_MVKERNEL_TYPES_CL"), "rgy_filter_degrain_mvkernel_types.cl" },
    { _T("RGY_FILTER_DEGRAIN_MVKERNEL_SAD_CL"), "rgy_filter_degrain_mvkernel_sad.cl" },
    { _T("RGY_FILTER_DEGRAIN_MVKERNEL_PREPARE_CL"), "rgy_filter_degrain_mvkernel_prepare.cl" },
    { _T("RGY_FILTER_DEGRAIN_MVKERNEL_SEARCH_CL"), "rgy_filter_degrain_mvkernel_search.cl" },
    { _T("RGY_FILTER_DEGRAIN_MVKERNEL_CALC_SAD_CL"), "rgy_filter_degrain_mvkernel_calc_sad.cl" },
    { _T("RGY_FILTER_DEGRAIN_MVKERNEL_INTERPOLATE_CL"), "rgy_filter_degrain_mvkernel_interpolate.cl" },
    { _T("RGY_FILTER_DEGRAIN_ANALYZE_CL"), "rgy_filter_degrain_analyze.cl" },
    { _T("RGY_FILTER_DEGRAIN_RENDER_CL"),  "rgy_filter_degrain_render.cl" },
    { _T("RGY_FILTER_DEGRAIN_DEBUG_CL"),   "rgy_filter_degrain_debug.cl" },
};

std::string loadDegrainCLSource(const std::shared_ptr<RGYOpenCLContext> &cl, const std::shared_ptr<RGYLog> &log) {
    auto source = degrainStripUtf8Bom(getEmbeddedResourceStr(_T("RGY_FILTER_DEGRAIN_CL"), _T("EXE_DATA"), cl->getModuleHandle()));
    if (source.length() == 0) {
        if (log) {
            log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("Failed to load RGY_FILTER_DEGRAIN_CL.\n"));
        }
        return {};
    }
    for (const auto &include : DEGRAIN_CL_INCLUDES) {
        auto includeSource = degrainStripUtf8Bom(getEmbeddedResourceStr(include.resourceName, _T("EXE_DATA"), cl->getModuleHandle()));
        if (includeSource.length() == 0) {
            if (log) {
                log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("Failed to load %s.\n"), include.resourceName);
            }
            return {};
        }
        if (!degrainReplaceInclude(source, include.includeName, includeSource, log)) {
            return {};
        }
    }
    return source;
}

std::unique_ptr<RGYOpenCLProgram> buildDegrainCLProgram(
    const std::shared_ptr<RGYOpenCLContext> &cl, const std::shared_ptr<RGYLog> &log, const std::string &options) {
    auto source = loadDegrainCLSource(cl, log);
    if (source.length() == 0) {
        return nullptr;
    }
    auto program = cl->build(source, options.c_str());
    if (!program && log) {
        log->write(RGY_LOG_ERROR, RGY_LOGT_VPP, _T("failed to build RGY_FILTER_DEGRAIN_CL, options: %s\n"), char_to_tstring(options).c_str());
    }
    return program;
}

}

RGYFilterDegrain::RGYFilterDegrain(shared_ptr<RGYOpenCLContext> context) :
    RGYFilter(context),
    m_cacheFrames(),
    m_cacheFrameRefs(),
    m_cacheFrameOwners(),
    m_degrain(),
    m_degrainChroma(),
    m_degrainMotionSearchPrograms(),
    m_analysis(),
    m_directAnalyzeResultSet(),
    m_boundAnalyzeResult(),
    m_frameAnalysisData(),
    m_frameAnalysisLayout(),
    m_pendingSceneChange(),
    m_sideDataBufferPool(std::make_shared<RGYDegrainBufferPool>(context)),
    m_sceneChangeReadbackSAD(),
    m_sceneChangeCounts(),
    m_sceneChangeDisableMask(),
    m_sceneChangeReadbackSADIndex(0),
    m_inputCount(0),
    m_drainCount(0),
    m_bInterlacedWarn(false),
    m_lastAnalysisUsedSearchLuma(false),
    m_lastAnalysisIncludedChroma(false),
    m_useDegrainChromaProgram(false),
    m_debugEnv() {
    m_name = _T("degrain");
}

RGYFilterDegrain::~RGYFilterDegrain() {
    close();
}

bool RGYFilterDegrain::modeImplemented(VppDegrainMode mode) const {
    switch (mode) {
    case VppDegrainMode::Source:
    case VppDegrainMode::Analyze:
    case VppDegrainMode::MV:
    case VppDegrainMode::SAD:
    case VppDegrainMode::MotionBack:
    case VppDegrainMode::MotionForw:
    case VppDegrainMode::MotionBack2:
    case VppDegrainMode::MotionForw2:
    case VppDegrainMode::Degrain:
        return true;
    default:
        return false;
    }
}

bool RGYFilterDegrain::modeRequiresAnalysis(VppDegrainMode mode) const {
    switch (mode) {
    case VppDegrainMode::Analyze:
    case VppDegrainMode::MV:
    case VppDegrainMode::SAD:
    case VppDegrainMode::MotionBack:
    case VppDegrainMode::MotionForw:
    case VppDegrainMode::MotionBack2:
    case VppDegrainMode::MotionForw2:
    case VppDegrainMode::Degrain:
        return true;
    case VppDegrainMode::Source:
    default:
        return false;
    }
}

RGY_ERR RGYFilterDegrain::checkParam(const std::shared_ptr<RGYFilterParamDegrain> &prm) {
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->frameIn.width <= 0 || prm->frameIn.height <= 0
        || prm->frameOut.width <= 0 || prm->frameOut.height <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid frame size.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->frameIn.csp != prm->frameOut.csp
        || prm->frameIn.width != prm->frameOut.width
        || prm->frameIn.height != prm->frameOut.height) {
        AddMessage(RGY_LOG_ERROR, _T("degrain requires identical input/output csp and resolution.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->degrain.blksize <= 0 || prm->degrain.search < 0
        || prm->degrain.thsad < 0 || prm->degrain.thsadc < 0 || prm->degrain.thscd1 < 0 || prm->degrain.thscd2 < 0) {
        AddMessage(RGY_LOG_ERROR, _T("degrain requires non-negative block/search/threshold parameters.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.thscd2 > 255) {
        AddMessage(RGY_LOG_ERROR, _T("degrain thscd2 must satisfy 0 <= thscd2 <= 255.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.pel != 1 && prm->degrain.pel != 2 && prm->degrain.pel != 4) {
        AddMessage(RGY_LOG_ERROR, _T("degrain supports only pel=1, pel=2, or pel=4.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->degrain.levels < 1 || prm->degrain.levels > 2) {
        AddMessage(RGY_LOG_ERROR, _T("degrain Step2c currently supports only levels=1 or levels=2.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (modeRequiresAnalysis(prm->degrain.mode) && prm->degrain.levels != 2) {
        AddMessage(RGY_LOG_ERROR, _T("degrain analysis requires levels=2.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    const auto bitDepth = RGY_CSP_BIT_DEPTH[prm->frameOut.csp];
    const auto chromaFormat = RGY_CSP_CHROMA_FORMAT[prm->frameOut.csp];
    if (bitDepth == 16 && chromaFormat != RGY_CHROMAFMT_YUV420) {
        AddMessage(RGY_LOG_ERROR, _T("degrain 16-bit input currently supports only YUV420.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (modeRequiresAnalysis(prm->degrain.mode)
        && bitDepth != 8
        && bitDepth != 16) {
        AddMessage(RGY_LOG_ERROR, _T("degrain analysis supports only 8-bit or 16-bit YUV420 input.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (modeRequiresAnalysis(prm->degrain.mode)
        && prm->degrain.blksize != 8 && prm->degrain.blksize != 16 && prm->degrain.blksize != 32) {
        AddMessage(RGY_LOG_ERROR, _T("degrain analysis supports only blksize=8, 16, or 32.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->degrain.overlap < 0 || prm->degrain.overlap >= prm->degrain.blksize) {
        AddMessage(RGY_LOG_ERROR, _T("degrain overlap must satisfy 0 <= overlap < blksize.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->degrain.overlap != 0 && prm->degrain.overlap != prm->degrain.blksize / 2
        && prm->degrain.overlap != prm->degrain.blksize / 4) {
        AddMessage(RGY_LOG_ERROR, _T("degrain Step2a currently supports only overlap=0, blksize/4 or blksize/2.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->degrain.delta < 1 || prm->degrain.delta > 5) {
        AddMessage(RGY_LOG_ERROR, _T("degrain delta must satisfy 1 <= delta <= 5.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    const bool allowExtendedDelta =
        prm->degrain.mode == VppDegrainMode::Analyze
        || (prm->degrain.mode == VppDegrainMode::Degrain
            && prm->degrain.stage == VppDegrainStage::TR2);
    if (prm->degrain.delta > 2 && !allowExtendedDelta) {
        AddMessage(RGY_LOG_ERROR, _T("degrain delta>2 is currently supported only for analyze or degrain stage=tr2.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->degrain.tr0 < 0 || prm->degrain.tr0 > 2) {
        AddMessage(RGY_LOG_ERROR, _T("degrain tr0 must be 0, 1, or 2.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const int cacheRadius = prm->degrain.delta + (modeRequiresAnalysis(prm->degrain.mode) ? prm->degrain.tr0 : 0);
    if (prm->inputCacheSize < 2 * cacheRadius + 1 || prm->inputCacheSize > DEGRAIN_CACHE_SIZE) {
        AddMessage(RGY_LOG_ERROR, _T("Degrainの入力cache枚数が時間窓を満たしていません。\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.rep0 < 0 || prm->degrain.rep0 > 7) {
        AddMessage(RGY_LOG_ERROR, _T("degrain rep0 must be 0 - 7.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.searchRefine < 0 || prm->degrain.searchRefine > 3) {
        AddMessage(RGY_LOG_ERROR, _T("degrain search_refine must be 0 - 3.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.searchEarlySad < FILTER_MIN_DEGRAIN_SEARCH_EARLY_SAD
        || prm->degrain.searchEarlySad > FILTER_MAX_DEGRAIN_SEARCH_EARLY_SAD) {
        AddMessage(RGY_LOG_ERROR, _T("degrain search_early_sad must be off or -1 - 65535.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.spatialEarlySad < FILTER_MIN_DEGRAIN_SEARCH_EARLY_SAD
        || prm->degrain.spatialEarlySad > FILTER_MAX_DEGRAIN_SEARCH_EARLY_SAD) {
        AddMessage(RGY_LOG_ERROR, _T("degrain spatial_early_sad must be off or -1 - 65535.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.mvSpatialRefine < -1) {
        AddMessage(RGY_LOG_ERROR, _T("degrain mv_spatial_refine must be -1 or greater.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.subpelInterp < 0 || prm->degrain.subpelInterp > 2) {
        AddMessage(RGY_LOG_ERROR, _T("degrain subpelinterp must be 0, 1, or 2.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.searchParam < 0 || prm->degrain.pelSearch < 0
        || prm->degrain.lambda < 0 || prm->degrain.lsad < 0
        || prm->degrain.pnew < 0 || prm->degrain.plevel < 0
        || prm->degrain.dct < 0) {
        AddMessage(RGY_LOG_ERROR, _T("degrain searchparam/pelsearch/lambda/lsad/pnew/plevel/dct must be non-negative.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.useFlag < 0 || prm->degrain.useFlag > 2) {
        AddMessage(RGY_LOG_ERROR, _T("degrain useFlag must be 0, 1, or 2.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->degrain.binomial < -1 || prm->degrain.binomial > 1) {
        AddMessage(RGY_LOG_ERROR, _T("degrain binomial must be auto, true, or false.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterDegrain::allocCacheFrames(const RGYFrameInfo &frameInfo, int cacheSize) {
    bool reuse = (int)m_cacheFrames.size() == cacheSize;
    for (const auto &frame : m_cacheFrames) {
        if (!frame || cmpFrameInfoCspResolution(&frame->frame, &frameInfo)) {
            reuse = false;
            break;
        }
        for (int i = 0; i < RGY_CSP_PLANES[frame->frame.csp]; i++) {
            if (frame->frame.ptr[i] == nullptr) {
                reuse = false;
                break;
            }
        }
        if (!reuse) {
            break;
        }
    }
    if (reuse) {
        return RGY_ERR_NONE;
    }

    for (auto &frame : m_cacheFrames) {
        frame.reset();
    }
    m_cacheFrames.resize(cacheSize);
    for (auto &frame : m_cacheFrames) {
        frame = m_cl->createFrameBuffer(frameInfo);
        if (!frame) {
            for (auto &clearFrame : m_cacheFrames) {
                clearFrame.reset();
            }
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterDegrain::buildKernels(const std::shared_ptr<RGYFilterParamDegrain> &prm) {
    const auto layout = rgy_degrain_make_block_layout(prm->frameOut, prm->degrain);
    const int bitdepth = RGY_CSP_BIT_DEPTH[prm->frameOut.csp];
    const int pixelMax = (bitdepth >= 16) ? std::numeric_limits<uint16_t>::max() : ((1 << bitdepth) - 1);
    const int binomial = (prm->degrain.binomial < 0)
        ? ((prm->degrain.stage != VppDegrainStage::TR2) ? 1 : 0)
        : prm->degrain.binomial;
    const auto makeOptions = [&](const int pel, const int planeScaleX, const int planeScaleY) {
        return strsprintf(
        "-D TypePixel=%s"
        " -D DEGRAIN_BLOCK_SIZE=%d"
        " -D DEGRAIN_OVERLAP=%d"
        " -D DEGRAIN_STEP=%d"
        " -D DEGRAIN_BLOCKS_X=%d"
        " -D DEGRAIN_BLOCKS_Y=%d"
        " -D DEGRAIN_COVERED_WIDTH=%d"
        " -D DEGRAIN_COVERED_HEIGHT=%d"
        " -D DEGRAIN_SEARCH=%d"
        " -D DEGRAIN_REFS=%d"
        " -D DEGRAIN_PEL=%d"
        " -D DEGRAIN_SUBPEL_INTERP=%d"
        " -D DEGRAIN_TR0=%d"
        " -D DEGRAIN_SEARCH_REFINE=%d"
        " -D DEGRAIN_REP0=%d"
        " -D DEGRAIN_PIXEL_MAX=%d"
        " -D DEGRAIN_BINOMIAL=%d"
        " -D DEGRAIN_CHROMA=%d"
        " -D DEGRAIN_CHROMA_SCALE_X=%d"
        " -D DEGRAIN_CHROMA_SCALE_Y=%d"
        " -D DEGRAIN_PLANE_SCALE_X=%d"
        " -D DEGRAIN_PLANE_SCALE_Y=%d"
        " -D DEGRAIN_TV_RANGE=%d"
        " -D DEGRAIN_ANALYSIS_LUMA_PRECONVERTED=%d"
        " -D DEGRAIN_FAST_OVERLAP_TRIG=1",
        bitdepth > 8 ? "ushort" : "uchar",
        layout.blockSize,
        layout.overlap,
        layout.step,
        layout.blocksX,
        layout.blocksY,
        layout.coveredWidth,
        layout.coveredHeight,
        layout.search,
        layout.temporalDirections,
        pel,
        prm->degrain.subpelInterp,
        prm->degrain.tr0,
        prm->degrain.searchRefine,
        prm->degrain.rep0,
        pixelMax,
        binomial,
        degrainChromaBuildEnabled(prm->frameOut.csp, prm->degrain) ? 1 : 0,
        degrainChromaScaleX(prm->frameOut.csp),
        degrainChromaScaleY(prm->frameOut.csp),
        planeScaleX,
        planeScaleY,
        prm->degrain.tvRange ? 1 : 0,
        prm->degrain.tvRange ? 1 : 0);
    };
    const int chromaScaleX = degrainChromaScaleX(prm->frameOut.csp);
    const int chromaScaleY = degrainChromaScaleY(prm->frameOut.csp);
    const bool buildChromaProgram = chromaScaleX != 1 || chromaScaleY != 1;

    const auto options = makeOptions(prm->degrain.pel, 1, 1);
    const bool tryShuffle = bitdepth <= 8 && prm->degrain.tr0 == 1 && prm->degrain.searchRefine >= 1 && prm->degrain.rep0 == 0;
    const bool useCl20 = RGYOpenCLDevice(m_cl->queue().devid()).checkVersion(2, 0);
    const std::string cl20Opt = useCl20 ? " -cl-std=CL2.0" : "";
    m_degrain.set(m_cl->threadPool()->enqueue([cl = m_cl, log = m_pLog, options, cl20Opt, tryShuffle]() {
        if (tryShuffle) {
            // 横16スレッドを1群として隣接画素を渡す。実幅を確認できなければ明示ロードに戻す。
            RGYOpenCLDevice device(cl->queue().devid());
            if (device.checkExtension("cl_intel_subgroups") && device.checkExtension("cl_intel_required_subgroup_size")) {
                auto program = buildDegrainCLProgram(cl, log, options + cl20Opt + " -D DEGRAIN_TEMPORAL_SHUFFLE16=1");
                if (!program && !cl20Opt.empty()) {
                    program = buildDegrainCLProgram(cl, log, options + " -D DEGRAIN_TEMPORAL_SHUFFLE16=1");
                }
                const RGYWorkSize local(16, 8);
                if (program && program->kernel("kernel_degrain_temporal_smooth_luma_u4").config(cl->queue(), local, local).subGroupSize() == 16) {
                    return program;
                }
            }
        }
        if (!cl20Opt.empty()) {
            if (auto program = buildDegrainCLProgram(cl, log, options + cl20Opt)) {
                return program;
            }
        }
        return buildDegrainCLProgram(cl, log, options);
    }));
    if (buildChromaProgram) {
        const auto optionsChroma = makeOptions(prm->degrain.pel, chromaScaleX, chromaScaleY);
        m_degrainChroma.set(m_cl->threadPool()->enqueue([cl = m_cl, log = m_pLog, optionsChroma]() {
            return buildDegrainCLProgram(cl, log, optionsChroma);
        }));
        m_useDegrainChromaProgram = true;
    } else {
        m_degrainChroma.clear();
        m_useDegrainChromaProgram = false;
    }
    return RGY_ERR_NONE;
}

RGYOpenCLProgram *RGYFilterDegrain::degrainRenderProgram(RGY_PLANE plane) {
    return (plane != RGY_PLANE_Y && m_useDegrainChromaProgram) ? m_degrainChroma.get() : m_degrain.get();
}

void RGYFilterDegrain::requestDegrainMotionSearchProgram(const std::string &normalizedBuildOptions,
    const RGYWorkSize &local, const RGYWorkSize &global, const bool specializeSubgroup, const TCHAR *levelName) {
    if (normalizedBuildOptions.empty()) {
        AddMessage(RGY_LOG_ERROR, _T("degrain motion search build options are empty.\n"));
        return;
    }
    if (m_degrainMotionSearchPrograms.find(normalizedBuildOptions) != m_degrainMotionSearchPrograms.end()) {
        return;
    }
    const auto level = levelName ? tstring(levelName) : tstring(_T("unknown"));
    auto sgblockBlocksPerGroup = std::make_shared<std::atomic<int>>(0);
    m_degrainMotionSearchSgblockBlocksPerGroup[normalizedBuildOptions] = sgblockBlocksPerGroup;
    auto &asyncProgram = m_degrainMotionSearchPrograms[normalizedBuildOptions];
    asyncProgram.set(m_cl->threadPool()->enqueue([cl = m_cl, log = m_pLog, normalizedBuildOptions, local, global, specializeSubgroup, level, sgblockBlocksPerGroup]() {
    int specializedSubgroupSize = 0;
    auto buildProgram = [&](const std::string &buildOptions) -> std::unique_ptr<RGYOpenCLProgram> {
        auto program = buildDegrainCLProgram(cl, log, buildOptions);
        if (!program || !specializeSubgroup) {
            return program;
        }
        const auto subgroupSizeSearchParallel = program->kernel("kernel_degrain_mv_search_parallel").config(cl->queue(), local, global).subGroupSize();
        const auto subgroupSizeSpatialRefine = program->kernel("kernel_degrain_mv_spatial_refine").config(cl->queue(), local, global).subGroupSize();
        if (subgroupSizeSearchParallel == 0 || subgroupSizeSearchParallel != subgroupSizeSpatialRefine) {
            if (log) {
                log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP,
                    _T("degrain motion search %s subgroup size specialization skipped: search_parallel=%d, spatial_refine=%d.\n"),
                    level.c_str(), (int)subgroupSizeSearchParallel, (int)subgroupSizeSpatialRefine);
            }
            return program;
        }
        const auto specializedOptions = buildOptions
            + strsprintf(" -D DEGRAIN_MOTION_SEARCH_SUBGROUP_SIZE=%d", (int)subgroupSizeSearchParallel);
        auto specializedProgram = buildDegrainCLProgram(cl, log, specializedOptions);
        // 再ビルドで実行幅が変わると固定幅のリダクションが成立しない。
        if (!specializedProgram
            || specializedProgram->kernel("kernel_degrain_mv_search_parallel").config(cl->queue(), local, global).subGroupSize() != subgroupSizeSearchParallel
            || specializedProgram->kernel("kernel_degrain_mv_spatial_refine").config(cl->queue(), local, global).subGroupSize() != subgroupSizeSpatialRefine) {
            if (log) {
                log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP,
                    _T("degrain動き探索%sの固定幅版を使用できないため汎用版を使用します。\n"), level.c_str());
            }
            return program;
        }
        if (log) {
            log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP, _T("degrain motion search %s subgroup size specialized: %d.\n"),
                level.c_str(), (int)subgroupSizeSearchParallel);
        }
        specializedSubgroupSize = (int)subgroupSizeSearchParallel;
        return specializedProgram;
    };
    // sgblock版 (kernel_degrain_mv_search_sgblock) のオプションは末尾に付けている。
    // ビルドに失敗した場合や、subgroup幅が想定外の場合は従来のkernel_degrain_mv_search_parallelを使う。
    const auto sgblockPos = normalizedBuildOptions.find(DEGRAIN_MOTION_SEARCH_SGBLOCK_OPTION_PREFIX);
    auto program = buildProgram(normalizedBuildOptions);
    if (sgblockPos != std::string::npos) {
        if (!program) {
            if (log) {
                log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP, _T("degrain motion search %s sgblock build failed; rebuilding without sgblock.\n"), level.c_str());
            }
            program = buildProgram(normalizedBuildOptions.substr(0, sgblockPos));
        } else {
            // 1 work-groupで処理するblock数は、実際のsubgroup数そのもの。
            // カーネルはsubgroup幅8以上を前提にlocal memoryを確保しているので (幅を固定した場合はその幅)、
            // 幅と数の積がwork-groupに一致し、数が確保した範囲に収まる場合だけ使う。それ以外は従来版にする。
            const int sgblockLocalSize = getDegrainMotionSearchSgblockLocalSize(normalizedBuildOptions);
            const RGYWorkSize sgblockLocal(sgblockLocalSize);
            auto kernel = program->kernel("kernel_degrain_mv_search_sgblock").config(cl->queue(), sgblockLocal, sgblockLocal);
            const int subgroupSize = (int)kernel.subGroupSize();
            const int subgroupCount = (int)kernel.subGroupCount();
            // 探索と空間補正は同じ起動グループ数を使う。補正側の群数が少ないと末尾のブロックが未更新になる。
            auto refine = program->kernel("kernel_degrain_mv_spatial_refine_sgblock").config(cl->queue(), sgblockLocal, sgblockLocal);
            const int refineSize = (int)refine.subGroupSize();
            const int refineCount = (int)refine.subGroupCount();
            const auto reqdPos = normalizedBuildOptions.find(DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG_OPTION);
            const int minSubgroupSize = (reqdPos != std::string::npos)
                ? std::atoi(normalizedBuildOptions.c_str() + reqdPos + strlen(DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG_OPTION)) : 8;
            // 通常版の特殊化幅をsgblockの配列長とAMDの行分担にも使うため、実行幅が異なる場合は通常版に戻す。
            // Intelの幅指定がある場合は、カーネル側と同様にそちらを優先する。
            const int expectedSize = (reqdPos != std::string::npos) ? minSubgroupSize : specializedSubgroupSize;
            const bool usable = subgroupSize == refineSize && subgroupCount == refineCount
                && (expectedSize == 0 || subgroupSize == expectedSize)
                && subgroupSize >= minSubgroupSize && subgroupCount >= 1
                && subgroupSize * subgroupCount == sgblockLocalSize
                && subgroupCount <= sgblockLocalSize / minSubgroupSize;
            sgblockBlocksPerGroup->store(usable ? subgroupCount : 0);
            if (log) {
                log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP, _T("degrain動き探索%sのsgblockは探索が幅%d・%d群、空間補正が幅%d・%d群(%s)。\n"),
                    level.c_str(), subgroupSize, subgroupCount, refineSize, refineCount, usable ? _T("used") : _T("not used"));
            }
        }
    }
    return program;
    }));
}

int RGYFilterDegrain::getDegrainMotionSearchSgblockBlocksPerGroup(const std::string &normalizedBuildOptions) const {
    const auto it = m_degrainMotionSearchSgblockBlocksPerGroup.find(normalizedBuildOptions);
    return (it != m_degrainMotionSearchSgblockBlocksPerGroup.end() && it->second) ? it->second->load() : 0;
}

RGYOpenCLProgram *RGYFilterDegrain::getDegrainMotionSearchProgram(const std::string &normalizedBuildOptions) {
    auto program = m_degrainMotionSearchPrograms.find(normalizedBuildOptions);
    if (program == m_degrainMotionSearchPrograms.end()) {
        AddMessage(RGY_LOG_ERROR, _T("degrain motion search program was not requested during initialization.\n"));
        return nullptr;
    }
    return program->second.get();
}

int RGYFilterDegrain::cacheIndex(int frame) const {
    return frame % (int)m_cacheFrames.size();
}

const RGYFrameInfo *RGYFilterDegrain::cacheFrame(int frame) const {
    const int index = cacheIndex(frame);
    if (m_cacheFrameOwners[index] && m_cacheFrameRefs[index].ptr[0]) {
        return &m_cacheFrameRefs[index];
    }
    return m_cacheFrames[index] ? &m_cacheFrames[index]->frame : nullptr;
}

int RGYFilterDegrain::analysisCacheIndex(int frame) const {
    return frame % RGY_DEGRAIN_ANALYSIS_LUMA_CACHE_SIZE;
}

bool RGYFilterDegrain::useAnalysisLumaCache() const {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    return prm && modeRequiresAnalysis(prm->degrain.mode) && degrainRequiresAnalysisLumaCache(prm->degrain);
}

bool RGYFilterDegrain::hasDirectAnalyzeResult() const {
    return m_directAnalyzeResultSet.valid(requestedDelta());
}

bool RGYFilterDegrain::prefetchAnalysisLumaCache() const {
    return useAnalysisLumaCache() && !hasDirectAnalyzeResult();
}

bool RGYFilterDegrain::degrainDebugLogEnabled() const {
    return m_pLog != nullptr && m_pLog->getLogLevel(RGY_LOGT_VPP) <= RGY_LOG_DEBUG;
}

void RGYFilterDegrain::logAnalyzeBinding(const TCHAR *sourceName, const RGYFrameInfo *frame, const RGYDegrainAnalyzeResult &result) {
    if (!degrainDebugLogEnabled() || !sourceName || !frame || !result.valid()) {
        return;
    }
    const int slotDelta = std::max(1, result.layout.temporalDirections / 2);
    AddMessage(RGY_LOG_DEBUG,
        _T("degrain bind %s slot=d%d cur{id=%d,pts=%lld,dur=%lld} meta{frame=%d,id=%d,pts=%lld,dur=%lld,dirs=%d,flags=0x%08x}.\n"),
        sourceName,
        slotDelta,
        frame->inputFrameId, (long long)frame->timestamp, (long long)frame->duration,
        result.frameIndex, result.inputFrameId, (long long)result.timestamp, (long long)result.duration,
        result.layout.temporalDirections, result.flags);
}

void RGYFilterDegrain::logLocalAnalysis(const TCHAR *sourceName, const RGYFilterDegrainFrameSet &frames) {
    if (!degrainDebugLogEnabled() || !sourceName || !frames.cur) {
        return;
    }
    const int slotDelta = std::max(1, analysisLayout().temporalDirections / 2);
    AddMessage(RGY_LOG_DEBUG,
        _T("degrain bind %s slot=d%d cur{id=%d,pts=%lld,dur=%lld} analysis{dirs=%d,search-luma=%s}.\n"),
        sourceName,
        slotDelta,
        frames.cur->inputFrameId, (long long)frames.cur->timestamp, (long long)frames.cur->duration,
        analysisLayout().temporalDirections,
        m_lastAnalysisUsedSearchLuma ? _T("attached") : _T("source"));
}

void RGYFilterDegrain::logAnalysisSamples(const TCHAR *sourceName, const RGYFrameInfo *frame, RGYOpenCLQueue &queue) {
    if (!degrainDebugLogEnabled() || !sourceName || !frame) {
        return;
    }

    auto *mv = analysisMV();
    auto *sad = analysisSAD();
    const auto &layout = analysisLayout();
    if (!mv || !sad || layout.blockCount() == 0 || layout.temporalDirections <= 0) {
        return;
    }

    const auto entryCount = layout.blockCount() * (size_t)layout.temporalDirections;
    if (layout.mvCount() < entryCount || layout.sadCount() < entryCount) {
        AddMessage(RGY_LOG_DEBUG, _T("degrain sample src=%s skipped: invalid entry count (blocks=%llu, stride=%d).\n"),
            sourceName, (unsigned long long)layout.blockCount(), layout.temporalDirections);
        return;
    }

    std::vector<RGYOpenCLEvent> waitEvents;
    if (analysisEvent()() != nullptr) {
        waitEvents.push_back(analysisEvent());
    }
    auto err = mv->queueMapBuffer(queue, CL_MAP_READ, waitEvents, RGY_CL_MAP_BLOCK_ALL, "degrain.log.mv");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_WARN, _T("degrain sample src=%s failed to map MV buffer: %s.\n"), sourceName, get_err_mes(err));
        return;
    }
    err = sad->queueMapBuffer(queue, CL_MAP_READ, waitEvents, RGY_CL_MAP_BLOCK_ALL, "degrain.log.sad");
    if (err != RGY_ERR_NONE) {
        mv->unmapBuffer(queue);
        AddMessage(RGY_LOG_WARN, _T("degrain sample src=%s failed to map SAD buffer: %s.\n"), sourceName, get_err_mes(err));
        return;
    }

    const auto *mvValues = reinterpret_cast<const RGYDegrainMV *>(mv->mappedPtr());
    const auto *sadValues = reinterpret_cast<const RGYDegrainSAD *>(sad->mappedPtr());
    if (!mvValues || !sadValues) {
        sad->unmapBuffer(queue);
        mv->unmapBuffer(queue);
        AddMessage(RGY_LOG_WARN, _T("degrain sample src=%s failed to access mapped MV/SAD buffers.\n"), sourceName);
        return;
    }

    std::array<size_t, 3> sampleBlocks = {
        0,
        layout.blockCount() / 2,
        layout.blockCount() - 1
    };
    static const TCHAR *sampleNames[] = { _T("first"), _T("mid"), _T("last") };
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    const int reqDelta = requestedDelta();
    const auto stage = (prm) ? prm->degrain.stage : VppDegrainStage::Auto;
    for (int dir = 0; dir < std::min(layout.temporalDirections, RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS); dir++) {
        const int delta = rgy_degrain_delta_from_ref_index(dir);
        const bool forward = rgy_degrain_ref_index_is_forward(dir);
        for (int sample = 0; sample < (int)sampleBlocks.size(); sample++) {
            const size_t block = sampleBlocks[sample];
            if (block >= layout.blockCount()) {
                continue;
            }
            if ((sample > 0 && block == sampleBlocks[sample - 1])
                || (sample > 1 && block == sampleBlocks[sample - 2])) {
                continue;
            }
            const size_t entry = block * (size_t)layout.temporalDirections + (size_t)dir;
            const auto &mvValue = mvValues[entry];
            const auto &sadValue = sadValues[entry];
            AddMessage(RGY_LOG_DEBUG,
                _T("degrain sample src=%s cur{id=%d,pts=%lld,dur=%lld} request{delta=%d,stage=%s} layout{blocks=%llu,stride=%d,directions=%d} slot=d%d%s sample=%s block=%llu entry=%llu motion{dx=%d,dy=%d,sad=%u,ref_slot=%u} sad_stats{sad=%u,src=%u,ref=%u} diag{base_sad=%u,score=%u,sad_score=%u}.\n"),
                sourceName,
                frame->inputFrameId, (long long)frame->timestamp, (long long)frame->duration,
                reqDelta, get_cx_desc(list_vpp_degrain_stage, (int)stage),
                (unsigned long long)layout.blockCount(), layout.temporalDirections, layout.temporalDirections,
                delta, forward ? _T("f") : _T("b"),
                sampleNames[sample],
                (unsigned long long)block,
                (unsigned long long)entry,
                (int)mvValue.dx, (int)mvValue.dy, (unsigned int)mvValue.sad, (unsigned int)mvValue.refdir,
                (unsigned int)sadValue.sad, (unsigned int)sadValue.srcAvg, (unsigned int)sadValue.refAvg,
                (unsigned int)mvValue.flags, (unsigned int)mvValue.reserved, (unsigned int)sadValue.reserved);
        }
    }

    err = sad->unmapBuffer(queue);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_WARN, _T("degrain sample src=%s failed to unmap SAD buffer: %s.\n"), sourceName, get_err_mes(err));
    }
    err = mv->unmapBuffer(queue);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_WARN, _T("degrain sample src=%s failed to unmap MV buffer: %s.\n"), sourceName, get_err_mes(err));
    }
}

void RGYFilterDegrain::logReferenceGate(const std::shared_ptr<RGYFilterParamDegrain> &prm, const RGYFilterDegrainFrameSet &frames,
    const RGYDegrainRefDisableArray &availabilityDisableRefs, const RGYDegrainRefDisableArray &useFlagDisableRefs,
    const RGYDegrainRefDisableArray &disableRefs,
    const std::array<size_t, RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS> *sceneChangeBlockCounts,
    const uint32_t scaledThSad, const uint32_t scaledThSCD1, const uint64_t scaledThSCD2) {
    if (!degrainDebugLogEnabled() || !prm || !frames.cur) {
        return;
    }

    auto line = strsprintf(
        _T("degrain gate cur{id=%d,pts=%lld,dur=%lld} slot=d%d mode=%s stage=%s sad_limit=%u scene_limit1=%u scene_limit2=%llu reference_policy=%d"),
        frames.cur->inputFrameId, (long long)frames.cur->timestamp, (long long)frames.cur->duration,
        std::max(1, analysisLayout().temporalDirections / 2),
        get_cx_desc(list_vpp_degrain_mode, (int)prm->degrain.mode),
        get_cx_desc(list_vpp_degrain_stage, (int)prm->degrain.stage),
        scaledThSad,
        scaledThSCD1,
        (unsigned long long)scaledThSCD2,
        prm->degrain.useFlag);
    for (int dir = 0; dir < std::min(analysisLayout().temporalDirections, RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS); dir++) {
        const int delta = rgy_degrain_delta_from_ref_index(dir);
        const bool forward = rgy_degrain_ref_index_is_forward(dir);
        const bool inRange = forward ? frames.forwardRefInRange(delta) : frames.backwardRefInRange(delta);
        const auto *ref = forward ? frames.forwardRef(delta) : frames.backwardRef(delta);
        const bool availabilityDisabled = availabilityDisableRefs[dir];
        const bool useFlagDisabled = useFlagDisableRefs[dir] && !availabilityDisabled;
        const bool sceneChangeDisabled = disableRefs[dir] && !availabilityDisabled && !useFlagDisabled;
        const auto sceneChangeText = sceneChangeBlockCounts
            ? strsprintf(_T("%llu/%llu"), (unsigned long long)(*sceneChangeBlockCounts)[dir], (unsigned long long)scaledThSCD2)
            : tstring(_T("-"));
        line += strsprintf(
            _T(" d%d%s{id=%d,in=%d,policy=%d,scene=%s,disabled=%d}"),
            delta, forward ? _T("f") : _T("b"),
            ref ? ref->inputFrameId : -1,
            inRange ? 1 : 0,
            useFlagDisabled ? 1 : 0,
            sceneChangeText.c_str(),
            (availabilityDisabled || sceneChangeDisabled || useFlagDisabled) ? 1 : 0);
    }
    AddMessage(RGY_LOG_DEBUG, _T("%s.\n"), line.c_str());
}

int RGYFilterDegrain::requestedDelta() const {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    return prm ? clamp(prm->degrain.delta, 1, RGY_DEGRAIN_MAX_DELTA) : 1;
}

int RGYFilterDegrain::outputDelay() const {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    if (!prm) {
        return FILTER_DEFAULT_DEGRAIN_DELTA;
    }
    return prm->degrain.delta + (modeRequiresAnalysis(prm->degrain.mode) ? prm->degrain.tr0 : 0);
}

int RGYFilterDegrain::drainFrameCount() const {
    return std::min(outputDelay(), m_inputCount);
}

RGY_ERR RGYFilterDegrain::pushCacheFrame(const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    const auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    const int index = cacheIndex(m_inputCount);
    const auto clearInputOwner = [](RGYFrameInfo& frame) {
        frame.dataList.erase(std::remove_if(frame.dataList.begin(), frame.dataList.end(), [](const auto& data) {
            return std::dynamic_pointer_cast<RGYFrameDataDegrainInputRef>(data) != nullptr;
        }), frame.dataList.end());
    };
    if (prm && prm->zeroCopyCache) {
        // アンカー判定はいずれもptr[0]の一致検証を必須とする。dataListは
        // FILTER_PATHTHROUGH_DATAで別バッファのフレームへ継承され得るため、
        // 添付情報の存在だけを根拠にすると誤ったバッファに寿命保証が付く。
        RGYFrameInfo zeroCopyRef;
        std::shared_ptr<RGYCLFrame> zeroCopyOwner;
        auto owner = rtgmcGetAttachedFrameRef(pInputFrame);
        for (const auto& data : pInputFrame->dataList) {
            const auto ref = std::dynamic_pointer_cast<RGYFrameDataDegrainInputRef>(data);
            const auto borrowed = ref ? ref->frameRef() : nullptr;
            bool sameStorage = borrowed && !cmpFrameInfoCspResolution(&borrowed->frame, pInputFrame)
                && borrowed->frame.bitdepth == pInputFrame->bitdepth;
            for (int plane = 0; sameStorage && plane < RGY_CSP_PLANES[pInputFrame->csp]; plane++) {
                sameStorage = borrowed->frame.ptr[plane] && borrowed->frame.ptr[plane] == pInputFrame->ptr[plane]
                    && borrowed->frame.pitch[plane] == pInputFrame->pitch[plane];
            }
            if (sameStorage) {
                owner = borrowed;
                break;
            }
        }
        if (owner && owner->frame.ptr[0]
            && owner->frame.ptr[0] == pInputFrame->ptr[0]
            && !cmpFrameInfoCspResolution(&owner->frame, pInputFrame)
            && owner->frame.bitdepth == pInputFrame->bitdepth) {
            // 入力フレーム自体がプール所有 → そのまま参照
            zeroCopyRef = *pInputFrame;
            zeroCopyOwner = owner;
        } else if (auto sourceTwin = rtgmcGetAttachedSourceTwin(pInputFrame); sourceTwin
            && sourceTwin->frameRef() && sourceTwin->frame() && sourceTwin->frame()->ptr[0]
            && sourceTwin->sourcePtr0() == pInputFrame->ptr[0]
            && !cmpFrameInfoCspResolution(sourceTwin->frame(), pInputFrame)
            && sourceTwin->frame()->bitdepth == pInputFrame->bitdepth) {
            // search-prefilter出力は添付された入力キャッシュと内容同一。
            // プロパティは入力側、バッファは共有キャッシュ側で構成する。
            zeroCopyRef = *pInputFrame;
            for (int i = 0; i < RGY_CSP_PLANES[pInputFrame->csp]; i++) {
                zeroCopyRef.ptr[i] = sourceTwin->frame()->ptr[i];
                zeroCopyRef.pitch[i] = sourceTwin->frame()->pitch[i];
            }
            zeroCopyOwner = sourceTwin->frameRef();
        } else if (auto edi = rtgmcGetAttachedEdi(pInputFrame); edi
            && edi->frameRef() && edi->frame() && edi->frame()->ptr[0]
            && edi->sourcePtr0() == pInputFrame->ptr[0]
            && !cmpFrameInfoCspResolution(edi->frame(), pInputFrame)
            && edi->frame()->bitdepth == pInputFrame->bitdepth) {
            // EDI側データのプールコピーは入力と内容同一 (sourcePtr0一致で検証) なので
            // アンカーに使える。プロパティは入力側、バッファはプールコピー側で構成する。
            // コピー(rtgmc.edi_ref)は同一in-orderキューへ先行enqueue済みのため順序保証あり。
            zeroCopyRef = *pInputFrame;
            for (int i = 0; i < RGY_CSP_PLANES[pInputFrame->csp]; i++) {
                zeroCopyRef.ptr[i] = edi->frame()->ptr[i];
                zeroCopyRef.pitch[i] = edi->frame()->pitch[i];
            }
            zeroCopyOwner = edi->frameRef();
        }
        if (zeroCopyOwner) {
            for (const auto &waitEvent : wait_events) {
                if (waitEvent() != nullptr) {
                    const auto err = queue.enqueueWait(waitEvent); // 同一キューのイベントなのでホスト同期不要
                    if (err != RGY_ERR_NONE) {
                        AddMessage(RGY_LOG_ERROR, _T("failed to wait degrain zero-copy cache input event: %s.\n"), get_err_mes(err));
                        return err;
                    }
                }
            }
            if (event) {
                const auto err = queue.getmarker(*event);
                if (err != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to record degrain zero-copy cache event: %s.\n"), get_err_mes(err));
                    return err;
                }
            }
            // 解析lumaやNR出力がdataListをコピーしても、baseを長期pinしない。
            clearInputOwner(zeroCopyRef);
            m_cacheFrameRefs[index] = zeroCopyRef;
            m_cacheFrameOwners[index] = zeroCopyOwner;
            return RGY_ERR_NONE;
        }
    }
    m_cacheFrameRefs[index] = RGYFrameInfo();
    m_cacheFrameOwners[index].reset();
    auto pCacheFrame = &m_cacheFrames[index]->frame;
    auto err = m_cl->copyFrame(pCacheFrame, pInputFrame, nullptr, queue, wait_events, event, RGYFrameCopyMode::FRAME, "degrain.cache");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy input to degrain cache slot %d: %s.\n"),
            index, get_err_mes(err));
        return err;
    }
    copyFrameProp(pCacheFrame, pInputFrame);
    clearInputOwner(*pCacheFrame);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterDegrain::feedFrameOnly(const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pInputFrame || pInputFrame->ptr[0] == nullptr) {
        return RGY_ERR_NONE;
    }
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    const auto memcpyKind = getMemcpyKind(pInputFrame->mem_type, m_cacheFrames[0]->frame.mem_type);
    if (memcpyKind != RGYCLMemcpyD2D) {
        AddMessage(RGY_LOG_ERROR, _T("only supported on device memory.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    m_drainCount = 0;
    RGYOpenCLEvent cacheCopyEvent;
    auto sts = pushCacheFrame(pInputFrame, queue, wait_events, &cacheCopyEvent);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    m_inputCount++;
    if (prefetchAnalysisLumaCache()) {
        sts = ensureAnalysisLumaGenerated(m_inputCount - 1 - prm->degrain.tr0, queue, { cacheCopyEvent });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    if (event) {
        *event = cacheCopyEvent;
    }
    return RGY_ERR_NONE;
}

bool RGYFilterDegrain::outputReady() const {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    if (!prm) {
        return false;
    }
    return m_inputCount >= outputDelay() + 1;
}

RGY_ERR RGYFilterDegrain::buildCompensateInlineParams(std::array<RGYDegrainCompensateInlineParams, 3> &paramsOut, RGYFrameInfo *outputFrameIdentity,
    RGYOpenCLQueue &queue, bool *processChromaOut) {
    if (processChromaOut) {
        *processChromaOut = false;
    }
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    if (!outputReady()) {
        return RGY_ERR_MORE_DATA;
    }

    const auto processFrames = resolveFrames(true);
    const int currentFrame = processFrames.currentFrame;
    const auto &frames = processFrames.render;
    if (!frames.cur) {
        return RGY_ERR_INVALID_CALL;
    }
    if (outputFrameIdentity) {
        copyFramePropWithoutRes(outputFrameIdentity, frames.cur);
    }
    if (!bindFrameAnalysisData(frames.cur, currentFrame, queue)) {
        auto err = prepareFallbackAnalysisState(processFrames, currentFrame, queue, {});
        if (err != RGY_ERR_NONE) {
            return err;
        }
    }

    RGYDegrainRefDir refDirection = RGYDegrainRefDir::Backward;
    if (!rgy_degrain_refdir_from_mode(prm->degrain.mode, &refDirection)) {
        return RGY_ERR_INVALID_CALL;
    }
    const int refIndex = rgy_degrain_refdir_index(refDirection);
    const int refDelta = rgy_degrain_delta_from_ref_index(refIndex);
    const bool refForward = rgy_degrain_ref_index_is_forward(refIndex);
    const RGYFrameInfo *reference = refForward ? frames.forwardRef(refDelta) : frames.backwardRef(refDelta);
    if (!reference || reference->ptr[0] == nullptr) {
        return RGY_ERR_MORE_DATA;
    }
    auto *mv = analysisMV();
    auto *sad = analysisSAD();
    if (!mv || !sad) {
        return RGY_ERR_INVALID_CALL;
    }

    const auto &layout = analysisLayout();
    const auto disableRefsArray = analysisAvailabilityDisableRefs(frames);
    const uint32_t disableMask = degrainInlineDisableMask(disableRefsArray, layout.temporalDirections);
    const uint32_t compensateThSad = std::numeric_limits<uint32_t>::max();
    const bool processChroma = prm->degrain.chroma && analysisSADIncludesChroma(prm) && degrainInlineCanProcessChroma(frames.cur);
    if (processChromaOut) {
        *processChromaOut = processChroma;
    }

    auto ensureRamp = [&](RGYDegrainWindowRampState &state, const int planeScaleX, const int planeScaleY) -> RGY_ERR {
        const int planeOverlapX = std::max(layout.overlap / std::max(planeScaleX, 1), 0);
        const int planeOverlapY = std::max(layout.overlap / std::max(planeScaleY, 1), 0);
        const auto rampBytes = degrainInlineOverlapBlendTableBytes(planeOverlapX, planeOverlapY);
        if (rampBytes == 0) {
            state.reset();
            return RGY_ERR_NONE;
        }
        if (state.reusable(planeOverlapX, planeOverlapY, rampBytes)) {
            return RGY_ERR_NONE;
        }
        std::vector<float> ramp(planeOverlapX + planeOverlapY);
        degrainInlineFillOverlapBlendAxis(ramp.data(), planeOverlapX);
        degrainInlineFillOverlapBlendAxis(ramp.data() + planeOverlapX, planeOverlapY);
        auto rampBuf = m_cl->copyDataToBuffer(ramp.data(), rampBytes, CL_MEM_READ_ONLY, queue.get());
        if (!rampBuf) {
            state.reset();
            return RGY_ERR_MEMORY_ALLOC;
        }
        state.ramp = std::move(rampBuf);
        state.bytes = rampBytes;
        state.overlapX = planeOverlapX;
        state.overlapY = planeOverlapY;
        return RGY_ERR_NONE;
    };

    const std::array<RGY_PLANE, 3> planes = { RGY_PLANE_Y, RGY_PLANE_U, RGY_PLANE_V };
    for (int iplane = 0; iplane < (processChroma ? 3 : 1); iplane++) {
        const auto plane = planes[iplane];
        const auto planeCur = getPlane(frames.cur, plane);
        const auto planeRef = getPlane(reference, plane);
        const int planeScaleX = degrainInlinePlaneScaleX(frames.cur, plane);
        const int planeScaleY = degrainInlinePlaneScaleY(frames.cur, plane);
        auto &rampState = (plane == RGY_PLANE_Y) ? m_analysis.windowRampY : m_analysis.windowRampC;
        if (layout.overlap > 0) {
            auto err = ensureRamp(rampState, planeScaleX, planeScaleY);
            if (err != RGY_ERR_NONE) {
                return err;
            }
        }
        auto &p = paramsOut[iplane];
        p.cur = planeCur.ptr[0];
        p.cur_pitch = planeCur.pitch[0];
        p.refBack = planeRef.ptr[0];
        p.refForw = planeRef.ptr[0];
        p.refDirBack = refIndex;
        p.refDirForw = refIndex;
        p.mv = (const RGYDegrainMV *)mv->mem();
        p.sad = (const RGYDegrainSAD *)sad->mem();
        p.blocksX = layout.blocksX;
        p.blocksY = layout.blocksY;
        p.blockSize = layout.blockSize;
        p.overlap = layout.overlap;
        p.step = layout.step;
        p.coveredWidth = degrainInlineScaleCovered(layout.coveredWidth, planeScaleX);
        p.coveredHeight = degrainInlineScaleCovered(layout.coveredHeight, planeScaleY);
        p.planeScaleX = planeScaleX;
        p.planeScaleY = planeScaleY;
        p.thsad = compensateThSad;
        p.disableMask = disableMask;
        p.windowRamp = (layout.overlap > 0 && rampState.ramp) ? (const float *)rampState.ramp->mem() : nullptr;
        p.width = planeCur.width;
        p.height = planeCur.height;
        p.refs = layout.temporalDirections;
        p.pel = prm->degrain.pel;
        p.subpelInterp = prm->degrain.subpelInterp;
    }
    if (!processChroma) {
        paramsOut[1] = paramsOut[0];
        paramsOut[2] = paramsOut[0];
    }
    return RGY_ERR_NONE;
}

bool RGYFilterDegrain::drainReady() const {
    return m_drainCount < drainFrameCount();
}

RGY_ERR RGYFilterDegrain::drainBuildInlineParams(std::array<RGYDegrainCompensateInlineParams, 3> &paramsOut, RGYFrameInfo *outputFrameIdentity,
    RGYOpenCLQueue &queue, bool *processChromaOut) {
    if (processChromaOut) {
        *processChromaOut = false;
    }
    if (!drainReady()) {
        return RGY_ERR_MORE_DATA;
    }
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    if (prefetchAnalysisLumaCache()) {
        const int currentFrame = std::max(0, m_inputCount - drainFrameCount()) + m_drainCount;
        auto sts = ensureAnalysisLumaGenerated(currentFrame + prm->degrain.delta, queue, {});
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    const auto processFrames = resolveFrames(false);
    m_drainCount++;
    const int currentFrame = processFrames.currentFrame;
    const auto &frames = processFrames.render;
    if (!frames.cur) {
        return RGY_ERR_INVALID_CALL;
    }
    if (outputFrameIdentity) {
        copyFramePropWithoutRes(outputFrameIdentity, frames.cur);
    }
    if (!bindFrameAnalysisData(frames.cur, currentFrame, queue)) {
        auto err = prepareFallbackAnalysisState(processFrames, currentFrame, queue, {});
        if (err != RGY_ERR_NONE) {
            return err;
        }
    }

    RGYDegrainRefDir refDirection = RGYDegrainRefDir::Backward;
    if (!rgy_degrain_refdir_from_mode(prm->degrain.mode, &refDirection)) {
        return RGY_ERR_INVALID_CALL;
    }
    const int refIndex = rgy_degrain_refdir_index(refDirection);
    const int refDelta = rgy_degrain_delta_from_ref_index(refIndex);
    const bool refForward = rgy_degrain_ref_index_is_forward(refIndex);
    const RGYFrameInfo *reference = refForward ? frames.forwardRef(refDelta) : frames.backwardRef(refDelta);
    if (!reference || reference->ptr[0] == nullptr) {
        return RGY_ERR_MORE_DATA;
    }
    auto *mv = analysisMV();
    auto *sad = analysisSAD();
    if (!mv || !sad) {
        return RGY_ERR_INVALID_CALL;
    }

    const auto &layout = analysisLayout();
    const auto disableRefsArray = analysisAvailabilityDisableRefs(frames);
    const uint32_t disableMask = degrainInlineDisableMask(disableRefsArray, layout.temporalDirections);
    const uint32_t compensateThSad = std::numeric_limits<uint32_t>::max();
    const bool processChroma = prm->degrain.chroma && analysisSADIncludesChroma(prm) && degrainInlineCanProcessChroma(frames.cur);
    if (processChromaOut) {
        *processChromaOut = processChroma;
    }

    auto ensureRamp = [&](RGYDegrainWindowRampState &state, const int planeScaleX, const int planeScaleY) -> RGY_ERR {
        const int planeOverlapX = std::max(layout.overlap / std::max(planeScaleX, 1), 0);
        const int planeOverlapY = std::max(layout.overlap / std::max(planeScaleY, 1), 0);
        const auto rampBytes = degrainInlineOverlapBlendTableBytes(planeOverlapX, planeOverlapY);
        if (rampBytes == 0) {
            state.reset();
            return RGY_ERR_NONE;
        }
        if (state.reusable(planeOverlapX, planeOverlapY, rampBytes)) {
            return RGY_ERR_NONE;
        }
        std::vector<float> ramp(planeOverlapX + planeOverlapY);
        degrainInlineFillOverlapBlendAxis(ramp.data(), planeOverlapX);
        degrainInlineFillOverlapBlendAxis(ramp.data() + planeOverlapX, planeOverlapY);
        auto rampBuf = m_cl->copyDataToBuffer(ramp.data(), rampBytes, CL_MEM_READ_ONLY, queue.get());
        if (!rampBuf) {
            state.reset();
            return RGY_ERR_MEMORY_ALLOC;
        }
        state.ramp = std::move(rampBuf);
        state.bytes = rampBytes;
        state.overlapX = planeOverlapX;
        state.overlapY = planeOverlapY;
        return RGY_ERR_NONE;
    };

    const std::array<RGY_PLANE, 3> planes = { RGY_PLANE_Y, RGY_PLANE_U, RGY_PLANE_V };
    for (int iplane = 0; iplane < (processChroma ? 3 : 1); iplane++) {
        const auto plane = planes[iplane];
        const auto planeCur = getPlane(frames.cur, plane);
        const auto planeRef = getPlane(reference, plane);
        const int planeScaleX = degrainInlinePlaneScaleX(frames.cur, plane);
        const int planeScaleY = degrainInlinePlaneScaleY(frames.cur, plane);
        auto &rampState = (plane == RGY_PLANE_Y) ? m_analysis.windowRampY : m_analysis.windowRampC;
        if (layout.overlap > 0) {
            auto err = ensureRamp(rampState, planeScaleX, planeScaleY);
            if (err != RGY_ERR_NONE) {
                return err;
            }
        }
        auto &p = paramsOut[iplane];
        p.cur = planeCur.ptr[0];
        p.cur_pitch = planeCur.pitch[0];
        p.refBack = planeRef.ptr[0];
        p.refForw = planeRef.ptr[0];
        p.refDirBack = refIndex;
        p.refDirForw = refIndex;
        p.mv = (const RGYDegrainMV *)mv->mem();
        p.sad = (const RGYDegrainSAD *)sad->mem();
        p.blocksX = layout.blocksX;
        p.blocksY = layout.blocksY;
        p.blockSize = layout.blockSize;
        p.overlap = layout.overlap;
        p.step = layout.step;
        p.coveredWidth = degrainInlineScaleCovered(layout.coveredWidth, planeScaleX);
        p.coveredHeight = degrainInlineScaleCovered(layout.coveredHeight, planeScaleY);
        p.planeScaleX = planeScaleX;
        p.planeScaleY = planeScaleY;
        p.thsad = compensateThSad;
        p.disableMask = disableMask;
        p.windowRamp = (layout.overlap > 0 && rampState.ramp) ? (const float *)rampState.ramp->mem() : nullptr;
        p.width = planeCur.width;
        p.height = planeCur.height;
        p.refs = layout.temporalDirections;
        p.pel = prm->degrain.pel;
        p.subpelInterp = prm->degrain.subpelInterp;
    }
    if (!processChroma) {
        paramsOut[1] = paramsOut[0];
        paramsOut[2] = paramsOut[0];
    }
    return RGY_ERR_NONE;
}

RGYFilterDegrainFrameSet RGYFilterDegrain::resolveFrameSet(const int currentFrame) const {
    RGYFilterDegrainFrameSet frames;
    if (m_inputCount <= 0) {
        return frames;
    }
    if (currentFrame < 0) {
        return frames;
    }

    frames.cur = cacheFrame(currentFrame);
    for (int delta = 1; delta <= RGY_DEGRAIN_MAX_DELTA; delta++) {
        frames.backwardInRange[delta - 1] = (currentFrame + delta) < m_inputCount;
        frames.forwardInRange[delta - 1] = (currentFrame - delta) >= 0;
        const int backwardFrame = frames.backwardInRange[delta - 1] ? (currentFrame + delta) : currentFrame;
        const int forwardFrame = frames.forwardInRange[delta - 1] ? (currentFrame - delta) : currentFrame;
        frames.backward[delta - 1] = cacheFrame(backwardFrame);
        frames.forward[delta - 1] = cacheFrame(forwardFrame);
    }
    return frames;
}

RGYFilterDegrainProcessFrameSet RGYFilterDegrain::resolveFrames(bool hasInput) const {
    RGYFilterDegrainProcessFrameSet frames = {};
    frames.currentFrame = -1;
    if (m_inputCount <= 0) {
        return frames;
    }

    const int currentFrame = hasInput
        ? (m_inputCount - outputDelay() - 1)
        : (std::max(0, m_inputCount - drainFrameCount()) + m_drainCount);
    if (currentFrame < 0) {
        return frames;
    }

    frames.currentFrame = currentFrame;
    frames.render = resolveFrameSet(currentFrame);
    frames.analysis = (degrainGetAttachedSearchLuma(frames.render.cur) || !useAnalysisLumaCache())
        ? frames.render
        : resolveAnalysisFrameSet(currentFrame);
    return frames;
}

RGY_ERR RGYFilterDegrain::emitSourceFrame(const RGYFrameInfo *pCurrentFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!pCurrentFrame || pCurrentFrame->ptr[0] == nullptr) {
        *pOutputFrameNum = 0;
        ppOutputFrames[0] = nullptr;
        return RGY_ERR_NONE;
    }

    *pOutputFrameNum = 1;
    if (ppOutputFrames[0] == nullptr) {
        std::shared_ptr<RGYCLFrame> cacheOwner;
        for (const auto &owner : m_cacheFrameOwners) {
            if (owner && owner->frame.ptr[0] == pCurrentFrame->ptr[0]
                && !cmpFrameInfoCspResolution(&owner->frame, pCurrentFrame)
                && owner->frame.bitdepth == pCurrentFrame->bitdepth) {
                cacheOwner = owner;
                break;
            }
        }
        if (cacheOwner) {
            // Analyzeモード等の無加工出力では、zero-copyキャッシュ所有バッファをそのまま返してコピーを省略する。
            for (const auto &we : wait_events) {
                if (we() != nullptr) {
                    auto err = queue.enqueueWait(we);
                    if (err != RGY_ERR_NONE) return err;
                }
            }
            if (event) {
                auto err = queue.getmarker(*event);
                if (err != RGY_ERR_NONE) return err;
            }
            m_sourceOutputFrameOwner = std::move(cacheOwner);
            m_sourceOutputFrameInfo = *pCurrentFrame;
            // SourceTwinはキャッシュ登録時に消費済みなので外し、上流プールの長期保持を防ぐ。
            m_sourceOutputFrameInfo.dataList.erase(std::remove_if(m_sourceOutputFrameInfo.dataList.begin(), m_sourceOutputFrameInfo.dataList.end(),
                [](const std::shared_ptr<RGYFrameData> &data) {
                    return std::dynamic_pointer_cast<RGYFrameDataRtgmcSourceTwin>(data) != nullptr;
                }), m_sourceOutputFrameInfo.dataList.end());
            ppOutputFrames[0] = &m_sourceOutputFrameInfo;
            return RGY_ERR_NONE;
        }
        m_sourceOutputFrameOwner.reset();
        ppOutputFrames[0] = &m_frameBuf[0]->frame;
    }

    const auto memcpyKind = getMemcpyKind(pCurrentFrame->mem_type, ppOutputFrames[0]->mem_type);
    if (memcpyKind != RGYCLMemcpyD2D) {
        AddMessage(RGY_LOG_ERROR, _T("only supported on device memory.\n"));
        return RGY_ERR_UNSUPPORTED;
    }

    auto err = m_cl->copyFrame(ppOutputFrames[0], pCurrentFrame, nullptr, queue, wait_events, event, RGYFrameCopyMode::FRAME, "degrain.source_output");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy degrain source output: %s.\n"), get_err_mes(err));
        return err;
    }
    copyFramePropWithoutRes(ppOutputFrames[0], pCurrentFrame);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterDegrain::runSourceMode(const RGYFilterDegrainFrameSet &frames, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, RGYOpenCLEvent *event) {
    return emitSourceFrame(frames.cur, ppOutputFrames, pOutputFrameNum, queue, {}, event);
}

RGY_ERR RGYFilterDegrain::unsupportedModeError(VppDegrainMode mode) {
    AddMessage(RGY_LOG_ERROR,
        _T("degrain mode %s is not implemented. Supported today: source, analyze, mv(debug scaffold), sad(debug scaffold), motionback, motionforw, motionback2, motionforw2, degrain.\n"),
        get_cx_desc(list_vpp_degrain_mode, (int)mode));
    return RGY_ERR_UNSUPPORTED;
}

RGY_ERR RGYFilterDegrain::init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;

    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    auto sts = checkParam(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    close();
    loadDebugEnv();

    sts = buildKernels(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    sts = allocCacheFrames(prm->frameIn, prm->inputCacheSize);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate degrain cache: %s.\n"), get_err_mes(sts));
        return sts;
    }

    sts = allocAnalysisBuffers(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    sts = AllocFrameBuf(prm->frameOut, 1);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate output buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }
    for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }

    m_inputCount = 0;
    m_drainCount = 0;
    m_bInterlacedWarn = false;
    m_lastAnalysisUsedSearchLuma = false;
    m_lastAnalysisIncludedChroma = false;
    clearDirectAnalyzeResult();
    m_pathThrough &= ~(FILTER_PATHTHROUGH_PICSTRUCT | FILTER_PATHTHROUGH_FLAGS | FILTER_PATHTHROUGH_TIMESTAMP | FILTER_PATHTHROUGH_DATA);

    if (modeRequiresAnalysis(prm->degrain.mode)) {
        AddMessage(RGY_LOG_DEBUG, _T("degrain %s mode uses MV analysis output.\n"),
            get_cx_desc(list_vpp_degrain_mode, (int)prm->degrain.mode));
    }

    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterDegrain::runResolvedFrames(const RGYFilterDegrainProcessFrameSet &frames, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    switch (prm->degrain.mode) {
    case VppDegrainMode::Source:
        return runSourceMode(frames.render, ppOutputFrames, pOutputFrameNum, queue, event);
    case VppDegrainMode::Analyze:
        return runAnalyzeMode(frames, frames.currentFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    case VppDegrainMode::MV:
    case VppDegrainMode::SAD:
        return runDebugMode(frames, frames.currentFrame, prm->degrain.mode, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    case VppDegrainMode::MotionBack:
    case VppDegrainMode::MotionForw:
    case VppDegrainMode::MotionBack2:
    case VppDegrainMode::MotionForw2:
        return runCompensateMode(frames, frames.currentFrame, prm->degrain.mode, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    case VppDegrainMode::Degrain:
        return runDegrainMode(frames, frames.currentFrame, ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    default:
        return unsupportedModeError(prm->degrain.mode);
    }
}

RGY_ERR RGYFilterDegrain::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    *pOutputFrameNum = 0;
    ppOutputFrames[0] = nullptr;

    auto prm = std::dynamic_pointer_cast<RGYFilterParamDegrain>(m_param);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    if (!modeImplemented(prm->degrain.mode)) {
        return unsupportedModeError(prm->degrain.mode);
    }

    const bool hasInput = (pInputFrame != nullptr && pInputFrame->ptr[0] != nullptr);
    if (hasInput) {
        if (!m_bInterlacedWarn && (pInputFrame->picstruct & RGY_PICSTRUCT_INTERLACED)) {
            AddMessage(RGY_LOG_WARN, _T("degrain Step1 skeleton is frame-domain only; current modes ignore interlaced-specific processing.\n"));
            m_bInterlacedWarn = true;
        }

        const auto memcpyKind = getMemcpyKind(pInputFrame->mem_type, m_cacheFrames[0]->frame.mem_type);
        if (memcpyKind != RGYCLMemcpyD2D) {
            AddMessage(RGY_LOG_ERROR, _T("only supported on device memory.\n"));
            return RGY_ERR_UNSUPPORTED;
        }

        m_drainCount = 0;
        RGYOpenCLEvent cacheCopyEvent;
        auto sts = pushCacheFrame(pInputFrame, queue, wait_events, &cacheCopyEvent);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }

        m_inputCount++;
        if (prefetchAnalysisLumaCache()) {
            sts = ensureAnalysisLumaGenerated(m_inputCount - 1 - prm->degrain.tr0, queue, { cacheCopyEvent });
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        if (m_inputCount < outputDelay() + 1) {
            return RGY_ERR_NONE;
        }

        return runResolvedFrames(resolveFrames(true), ppOutputFrames, pOutputFrameNum, queue, wait_events, event);
    }

    if (m_drainCount < drainFrameCount()) {
        if (prefetchAnalysisLumaCache()) {
            const int currentFrame = std::max(0, m_inputCount - drainFrameCount()) + m_drainCount;
            const auto sts = ensureAnalysisLumaGenerated(currentFrame + prm->degrain.delta, queue, {});
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
        }
        const auto frames = resolveFrames(false);
        m_drainCount++;
        return runResolvedFrames(frames, ppOutputFrames, pOutputFrameNum, queue, {}, event);
    }

    if (prm->degrain.mode == VppDegrainMode::Degrain && m_pendingSceneChange) {
        return resolvePendingSceneChangeFrame(ppOutputFrames, pOutputFrameNum, queue, event);
    }

    return RGY_ERR_NONE;
}

void RGYFilterDegrain::resetTemporalState() {
    m_analysis.invalidateLevel1LumaCache();
    m_analysis.analysisLumaGenerations.fill(0);
    // Reset time-dependent state only; GPU buffer allocations and built kernels are preserved.
    clearPendingSceneChange();
    m_sceneChangeReadbackSADIndex = 0;
    m_analysis.analysisLumaFrameNumbers.fill(-1);
    for (auto &ev : m_analysis.analysisLumaEvents) {
        ev.reset();
    }
    m_analysis.analysisLumaEvent.reset();
    m_analysis.analysisLumaGeneratedUntil = -1;
    m_analysis.lastFrameIndex = -1;
    m_analysis.lastInputFrameId = -1;
    m_analysis.lastTimestamp = 0;
    m_analysis.lastDuration = 0;
    m_analysis.lastAvailabilityDisableRefs.fill(true);
    m_analysis.event.reset();
    m_lastSnapshotData.reset();
    clearDirectAnalyzeResult();
    clearFrameAnalysisData();
    for (auto &f : m_cacheFrameRefs) {
        f = RGYFrameInfo();
    }
    for (auto &owner : m_cacheFrameOwners) {
        owner.reset();
    }
    m_sourceOutputFrameOwner.reset();
    m_sourceOutputFrameInfo = RGYFrameInfo();
    m_inputCount = 0;
    m_drainCount = 0;
    m_lastAnalysisUsedSearchLuma = false;
    m_lastAnalysisIncludedChroma = false;
}

void RGYFilterDegrain::close() {
    m_analysis.invalidateLevel1LumaCache();
    m_analysis.analysisLumaGenerations.fill(0);
    m_analysis.analysisLumaGenerationCounter = 0;
    m_analysis.lumaLevel1CacheHits = 0;
    m_analysis.lumaLevel1Generated = 0;
    m_degrain.clear();
    m_degrainChroma.clear();
    m_degrainMotionSearchPrograms.clear();
    m_useDegrainChromaProgram = false;
    clearPendingSceneChange();
    for (auto &sad : m_sceneChangeReadbackSAD) {
        sad.reset();
    }
    m_sceneChangeCounts.reset();
    m_sceneChangeDisableMask.reset();
    m_sceneChangeReadbackSADIndex = 0;
    m_analysis.mv.reset();
    m_analysis.sad.reset();
    m_analysis.windowRampY.reset();
    m_analysis.windowRampC.reset();
    m_analysis.temporalMixPlanY.reset();
    m_analysis.temporalMixPlanC.reset();
    m_analysis.temporalMixPrior.reset();
    clearDirectAnalyzeResult();
    clearFrameAnalysisData();
    if (m_sideDataBufferPool) {
        m_sideDataBufferPool->clear();
    }
    for (auto &luma : m_analysis.analysisLuma) {
        luma.reset();
    }
    for (auto &frame : m_analysis.analysisLumaFrame) {
        frame = RGYFrameInfo();
    }
    m_analysis.analysisLumaFrameNumbers.fill(-1);
    for (auto &analysisLumaEvent : m_analysis.analysisLumaEvents) {
        analysisLumaEvent.reset();
    }
    m_analysis.analysisLumaEvent.reset();
    for (auto &luma : m_analysis.lumaLevel1) {
        luma.reset();
    }
    m_analysis.event.reset();
    m_lastSnapshotData.reset();
    m_analysis.mvBytes = 0;
    m_analysis.sadBytes = 0;
    m_analysis.analysisLumaBytes = 0;
    m_analysis.lumaLevel1Bytes = 0;
    m_analysis.analysisLumaWidth = 0;
    m_analysis.analysisLumaHeight = 0;
    m_analysis.analysisLumaPitch = 0;
    m_analysis.analysisLumaGeneratedUntil = -1;
    m_analysis.lumaLevel1Width = 0;
    m_analysis.lumaLevel1Height = 0;
    m_analysis.lumaLevel1Pitch = 0;
    m_analysis.lastFrameIndex = -1;
    m_analysis.lastInputFrameId = -1;
    m_analysis.lastTimestamp = 0;
    m_analysis.lastDuration = 0;
    m_analysis.layout = {};
    m_analysis.layoutLevel1 = {};
    m_analysis.mode = VppDegrainMode::Source;
    for (auto &frame : m_cacheFrameRefs) {
        frame = RGYFrameInfo();
    }
    for (auto &owner : m_cacheFrameOwners) {
        owner.reset();
    }
    m_sourceOutputFrameOwner.reset();
    m_sourceOutputFrameInfo = RGYFrameInfo();
    for (auto &frame : m_cacheFrames) {
        frame.reset();
    }
    m_inputCount = 0;
    m_drainCount = 0;
    m_bInterlacedWarn = false;
    m_lastAnalysisUsedSearchLuma = false;
    m_lastAnalysisIncludedChroma = false;
    m_frameBuf.clear();
}
