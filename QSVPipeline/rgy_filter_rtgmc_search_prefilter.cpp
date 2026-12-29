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

#include "rgy_filter_rtgmc_search_prefilter.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <vector>

#include "rgy_frame_info.h"
#include "rgy_filter_resize.h"
#include "rgy_filter_rtgmc_common.h"
#include "rgy_util.h"

static constexpr int RTGMC_SEARCH_PREFILTER_BLOCK_X = 16;
static constexpr int RTGMC_SEARCH_PREFILTER_BLOCK_Y = 16;
static constexpr bool RTGMC_SEARCH_PREFILTER_USE_SEARCH_REFINE1_CHAIN = true;

class RGYFilterResizePlaneProxy : public RGYFilterResize {
public:
    using RGYFilterResize::RGYFilterResize;
    using RGYFilterResize::resizePlane;
};

static bool rtgmcSearchPrefilterDumpYuvStage(const std::string &stage) {
    return stage == "finalyuv"
        || stage == "search_correction_delta" || stage == "positive_correction_gate" || stage == "negative_correction_gate"
        || stage == "corrected_search_base" || stage == "field_stable_search";
}

static bool rtgmcSearchPrefilterUseSearchRefine2Chain(const RGYFilterParamRtgmcSearchPrefilter &prm) {
    if (prm.searchRefine < 2) {
        return false;
    }
    return true;
}

static bool rtgmcSearchPrefilterMergeSearchRefineEnabled() {
    const char *env = std::getenv("QSVENC_RTGMC_KERNEL_MERGE_SEARCH_REFINE");
    return env == nullptr || env[0] != '0';
}

static bool rtgmcSearchPrefilterMergeSearchRefine2TileEnabled() {
    const char *env = std::getenv("QSVENC_RTGMC_KERNEL_MERGE_SEARCH_REFINE2_TILE");
    return env == nullptr || env[0] != '0';
}

static std::array<float, 5> rtgmcSearchPrefilterGaussWeights(const float gaussP) {
    std::array<float, 5> weights = {};
    float sum = 0.0f;
    for (int i = 0; i < (int)weights.size(); i++) {
        weights[i] = (float)std::exp2(-(gaussP * 0.1f) * (float)(i * i));
        sum += (i == 0) ? weights[i] : weights[i] * 2.0f;
    }
    if (sum > 0.0f) {
        for (auto &weight : weights) {
            weight /= sum;
        }
    }
    return weights;
}

tstring RGYFilterParamRtgmcSearchPrefilter::print() const {
    return strsprintf(_T("rtgmc-search-prefilter: tr0=%d, search_refine=%d, rep0-thin=%d, rep0-pad=%d, tv_range=%s, chroma_motion=%s%s%s"),
        tr0, searchRefine, rep0Thin, rep0Pad, tvRange ? _T("on") : _T("off"), chromaMotion ? _T("on") : _T("off"),
        dumpStage.empty() ? _T("") : strsprintf(_T(", dump_stage=%s"), dumpStage.c_str()).c_str(),
        attachSearchLuma ? _T(", attach-search-luma") : _T(""));
}

RGYFrameDataRtgmcSearchLuma::RGYFrameDataRtgmcSearchLuma(std::shared_ptr<RGYCLFrame> frame, int bitdepth) :
    m_frame(frame),
    m_bitdepth(bitdepth) {
    m_dataType = RGY_FRAME_DATA_RTGMC_SEARCH_LUMA;
}

const RGYFrameInfo *RGYFrameDataRtgmcSearchLuma::frame() const {
    return m_frame ? &m_frame->frame : nullptr;
}

static void eraseRtgmcSearchLumaFrameData(std::vector<std::shared_ptr<RGYFrameData>>& dataList) {
    // 添付データはプールフレームを所有するため、出力メタデータの再利用前に古い参照を外す。
    dataList.erase(std::remove_if(dataList.begin(), dataList.end(), [](const std::shared_ptr<RGYFrameData>& data) {
        return (data && data->dataType() == RGY_FRAME_DATA_RTGMC_SEARCH_LUMA)
            || std::dynamic_pointer_cast<RGYFrameDataRtgmcSourceTwin>(data) != nullptr;
    }), dataList.end());
}

static RGY_CSP rtgmcSearchLumaCsp(const RGYFrameInfo &frameInfo) {
    return (RGY_CSP_BIT_DEPTH[frameInfo.csp] > 8) ? RGY_CSP_Y16 : RGY_CSP_Y8;
}

static RGYFrameInfo rtgmcSearchPrefilterPlaneFrameInfo(const RGYFrameInfo &planeInfo) {
    return RGYFrameInfo(planeInfo.width, planeInfo.height, rtgmcSearchLumaCsp(planeInfo), planeInfo.bitdepth, RGY_PICSTRUCT_FRAME, planeInfo.mem_type);
}

static RGYFrameInfo rtgmcSearchPrefilterSearchFrameInfo(const RGYFrameInfo &frameInfo, const bool includeChroma) {
    auto info = includeChroma ? frameInfo : rtgmcSearchPrefilterPlaneFrameInfo(frameInfo);
    info.picstruct = RGY_PICSTRUCT_FRAME;
    return info;
}

RGYFilterRtgmcSearchPrefilter::RGYFilterRtgmcSearchPrefilter(shared_ptr<RGYOpenCLContext> context) :
    RGYFilter(context),
    m_cacheFrames(),
    m_sceneChangeBufferPool(),
    m_pendingSearchPrefilterFrames(),
    m_cacheFramePool(std::make_shared<SharedFramePool>(context)),
    m_searchLumaPool(std::make_shared<SharedFramePool>(context)),
    m_prefilter(),
    m_buildOptions(),
    m_refine2IntelSg16(false),
    m_searchLumaDump(),
    m_searchLumaDumpPath(),
    m_searchLumaDumpStage("final"),
    m_searchLumaDumpMaxFrames(0),
    m_searchLumaDumpFrameCount(0),
    m_searchLumaDumpEnabled(false),
    m_searchLumaDumpHeaderWritten(false),
    m_inputCount(0),
    m_drainCount(0),
    m_outputFrameIdx(0) {
    m_name = _T("rtgmc-search-prefilter");
}

std::shared_ptr<RGYCLFrame> RGYFilterRtgmcSearchPrefilter::SharedFramePool::get(const RGYFrameInfo &frameInfo) {
    if (!cl || frameInfo.width <= 0 || frameInfo.height <= 0) {
        return nullptr;
    }
    auto pooled = std::find_if(frames.begin(), frames.end(), [&frameInfo](const Entry &candidate) {
        return candidate.frame && !cmpFrameInfoCspResolution(&candidate.frame->frame, &frameInfo);
    });
    // 返却直後の画像は、前の使用がGPUでまだ終わっていない場合がある。
    // 即再利用によるreadyEventのホスト待ちは投入を途切れさせ、OpenCLとエンコーダ間の
    // 受け渡しのまとめ方(interopのbatch)にも影響し得るため、再利用に余裕を設ける。
    // 不要なSearchLumaの添付を外した状態では、即再利用(N=0)はmode=60で最大16%遅かった。
    // N=8もmode=24で最大4%遅く、ucf on/offとmode vfr/24/60の12条件で
    // 平均順位と最速からの最大遅れがともに最良だったN=4を再利用の余裕にする。
    // FIFOに空き4枚を残し、同形式・同寸法の最も古い画像を再利用する。
    constexpr size_t reuseLag = 4;
    if (frames.size() <= reuseLag) {
        pooled = frames.end();
    }
    std::unique_ptr<RGYCLFrame> frame;
    if (pooled != frames.end()) {
        if (pooled->readyEvent() != nullptr) {
            pooled->readyEvent.wait();
            pooled->readyEvent.reset();
        }
        frame = std::move(pooled->frame);
        frames.erase(pooled);
    } else {
        frame = cl->createFrameBuffer(frameInfo);
    }
    if (!frame) {
        return nullptr;
    }
    return std::shared_ptr<RGYCLFrame>(frame.release(), [pool = shared_from_this()](RGYCLFrame *recycleFrame) {
        pool->recycle(recycleFrame);
    });
}

void RGYFilterRtgmcSearchPrefilter::SharedFramePool::recycle(RGYCLFrame *frame) {
    if (frame) {
        frame->frame.dataList.clear();
        Entry entry;
        entry.frame.reset(frame);
        if (cl) {
            cl->queue().getmarker(entry.readyEvent);
        }
        frames.emplace_back(std::move(entry));
    }
}

void RGYFilterRtgmcSearchPrefilter::SharedFramePool::clear() {
    for (auto &entry : frames) {
        if (entry.readyEvent() != nullptr) {
            entry.readyEvent.wait();
            entry.readyEvent.reset();
        }
        if (entry.frame) {
            entry.frame->frame.dataList.clear();
        }
    }
    frames.clear();
}

RGYFilterRtgmcSearchPrefilter::~RGYFilterRtgmcSearchPrefilter() {
    close();
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::checkParam(const std::shared_ptr<RGYFilterParamRtgmcSearchPrefilter> &prm) {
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
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter requires identical input/output csp and resolution.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (prm->frameOut.csp == RGY_CSP_NA || RGY_CSP_PLANES[prm->frameOut.csp] <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid colorspace.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->tr0 < -1 || prm->tr0 > 2) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter tr0 must be -1, 0, 1, or 2.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->searchRefine < 0 || prm->searchRefine > 3) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter search_refine must be 0 - 3.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (!rgy_rtgmc_repair_thin_level_is_valid(prm->rep0Thin)) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter rep0-thin must be 0-7.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (!rgy_rtgmc_repair_pad_level_is_valid(prm->rep0Pad)) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter rep0-pad must be 0-3.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::buildKernel(const std::shared_ptr<RGYFilterParamRtgmcSearchPrefilter> &prm) {
    const int bitdepth = RGY_CSP_BIT_DEPTH[prm->frameOut.csp];
    const int pixelMax = (bitdepth >= 16) ? std::numeric_limits<uint16_t>::max() : ((1 << bitdepth) - 1);
    const int limitedYMin = (bitdepth >= 16) ? (16 << 8) : (16 << std::max(bitdepth - 8, 0));
    const int limitedYRange = (bitdepth >= 16) ? (219 << 8) : (219 << std::max(bitdepth - 8, 0));
    const int limitedCOffset = (bitdepth >= 16) ? (128 << 8) : (128 << std::max(bitdepth - 8, 0));
    const int limitedCRange = (bitdepth >= 16) ? (112 << 8) : (112 << std::max(bitdepth - 8, 0));
    const auto gaussWeights = rtgmcSearchPrefilterGaussWeights(2.0f);
    m_buildOptions = strsprintf(
        "-D TypePixel=%s"
        " -D RTGMC_SEARCH_PREFILTER_PIXEL_MAX=%d"
        " -D RTGMC_SEARCH_PREFILTER_LIMITED_Y_MIN=%d"
        " -D RTGMC_SEARCH_PREFILTER_LIMITED_Y_RANGE=%d"
        " -D RTGMC_SEARCH_PREFILTER_LIMITED_C_OFFSET=%d"
        " -D RTGMC_SEARCH_PREFILTER_LIMITED_C_RANGE=%d"
        " -D rtgmc_search_prefilter_block_x=%d"
        " -D rtgmc_search_prefilter_block_y=%d"
        " -D RTGMC_SEARCH_REFINE2_GAUSS_W0=%.9ff"
        " -D RTGMC_SEARCH_REFINE2_GAUSS_W1=%.9ff"
        " -D RTGMC_SEARCH_REFINE2_GAUSS_W2=%.9ff"
        " -D RTGMC_SEARCH_REFINE2_GAUSS_W3=%.9ff"
        " -D RTGMC_SEARCH_REFINE2_GAUSS_W4=%.9ff",
        bitdepth > 8 ? "ushort" : "uchar",
        pixelMax,
        limitedYMin,
        limitedYRange,
        limitedCOffset,
        limitedCRange,
        RTGMC_SEARCH_PREFILTER_BLOCK_X,
        RTGMC_SEARCH_PREFILTER_BLOCK_Y,
        gaussWeights[0],
        gaussWeights[1],
        gaussWeights[2],
        gaussWeights[3],
        gaussWeights[4]);
    m_buildOptions += strsprintf(" -D RTGMC_SEARCH_PREFILTER_SCENE_RADIUS=%d", prm->tr0);
    AddMessage(RGY_LOG_DEBUG, _T("Starting async build for RGY_FILTER_RTGMC_SEARCH_PREFILTER_CL: %s\n"),
        char_to_tstring(m_buildOptions).c_str());
    auto subgroupOptions = m_buildOptions;
    const auto support = m_cl->platform()->checkSubGroupSupport(m_cl->queue().devid());
    if (support == RGYOpenCLSubGroupSupport::INTEL_EXT) {
        subgroupOptions += " -D RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP=2";
    } else if (support == RGYOpenCLSubGroupSupport::STD20KHR || support == RGYOpenCLSubGroupSupport::STD22) {
        subgroupOptions += " -cl-std=CL2.0 -D RTGMC_SEARCH_PREFILTER_SCENE_SUBGROUP=1";
    }
    const auto dev = RGYOpenCLDevice(m_cl->queue().devid());
    const bool hasIntelSubgroups = (support == RGYOpenCLSubGroupSupport::INTEL_EXT)
        || dev.checkExtension("cl_intel_subgroups");
    const bool hasIntelReqdSg = dev.checkExtension("cl_intel_required_subgroup_size");
    m_refine2IntelSg16 = (bitdepth <= 8) && hasIntelSubgroups && hasIntelReqdSg;
    if (m_refine2IntelSg16) {
        subgroupOptions += " -D RTGMC_SEARCH_PREFILTER_INTEL_SG16=1";
    }
    m_prefilter.set(m_cl->threadPool()->enqueue([cl = m_cl, baseOptions = m_buildOptions, subgroupOptions, &useSg16 = m_refine2IntelSg16]() {
        auto program = cl->buildResource(_T("RGY_FILTER_RTGMC_SEARCH_PREFILTER_CL"), _T("EXE_DATA"), subgroupOptions);
        if (!program && subgroupOptions != baseOptions) {
            // 通常版にはSG16カーネルがない。結果はm_prefilter.get()後に参照し、再初期化・破棄時はclose()で完了を待つ。
            useSg16 = false;
            program = cl->buildResource(_T("RGY_FILTER_RTGMC_SEARCH_PREFILTER_CL"), _T("EXE_DATA"), baseOptions);
        }
        return program;
    }));
    return RGY_ERR_NONE;
}


RGY_ERR RGYFilterRtgmcSearchPrefilter::setupRepairResources(const RGYFilterParamRtgmcSearchPrefilter &prm, const bool processChroma) {
    for (auto &resources : m_repairPlaneResources) resources.clear();
    const auto setupPlane = [&](int planeIndex, RGY_PLANE plane) -> RGY_ERR {
        auto info = rtgmcSearchPrefilterPlaneFrameInfo(getPlane(&prm.frameIn, plane));
        auto &resources = m_repairPlaneResources[planeIndex];
        resources.temporal = createPlaneFrame(info);
        resources.delta = createPlaneFrame(info);
        if (!resources.temporal || !resources.delta) return RGY_ERR_MEMORY_ALLOC;
        if (resources.temporal->frame.pitch[0] != resources.delta->frame.pitch[0]) return RGY_ERR_INVALID_PARAM;
        // 半解像度の4タップは寸法が4未満だと画面外を評価する。
        // 通常寸法はハロー0、極小プレーンだけ必要な仮想座標までFCを持つ。
        resources.fcHx = std::max(4 - info.width, 0);
        resources.fcHy = std::max(4 - info.height, 0);
        auto correctedInfo = info;
        correctedInfo.width += 2 * resources.fcHx;
        correctedInfo.height += 2 * resources.fcHy;
        resources.corrected = createPlaneFrame(correctedInfo);
        if (!resources.corrected) return RGY_ERR_MEMORY_ALLOC;
        // 後段の参照半径を逆順に加算し、画面外でも評価座標をクランプしない。
        const bool level4 = (prm.repairProfile.restoreFlags & RGY_RTGMC_REPAIR_RESTORE_LEVEL4_PATH) != 0;
        const bool repairEnabled = (prm.repairProfile.restoreFlags & RGY_RTGMC_REPAIR_RESTORE_ENABLED) != 0;
        resources.stageCount = repairEnabled ? (level4 ? 4 : ((prm.rep0Pad == 2) ? 6 : 5)) : 0;
        int hx = resources.fcHx, hy = resources.fcHy;
        for (int stage = resources.stageCount - 1; stage >= 0; stage--) {
            auto &target = resources.stages[stage];
            target.hx = hx;
            target.hy = hy;
            auto padded = info;
            padded.width += 2 * hx;
            padded.height += 2 * hy;
            for (auto &frame : target.polarity) {
                frame = createPlaneFrame(padded);
                if (!frame) return RGY_ERR_MEMORY_ALLOC;
            }
            if (target.polarity[0]->frame.pitch[0] != target.polarity[1]->frame.pitch[0]) return RGY_ERR_INVALID_PARAM;
            if (level4) {
                // 縦envelope→mid→mean→core。midはmeanと同座標のcoreを直接読む。
                // sampleYの端での置換はカーネルで行い、ここでは最大半径を確保する。
                if (stage == 3) hy += 2;
                if (stage == 1) { hx++; hy++; }
            } else {
                // pad=2はR2→R1→Bで半径を2回加算する。pad=3はBの3x3極値。
                if (stage == 5 || (stage == 4 && prm.rep0Pad != 0)) { hx++; hy++; }
                if (stage == 3) hy += 2 + ((prm.repairProfile.restoreFlags & RGY_RTGMC_REPAIR_RESTORE_WIDE_ENVELOPE) ? 1 : 0);
                if (stage == 2 && (prm.repairProfile.thinRejectFlags & RGY_RTGMC_REPAIR_THIN_RANK_LIMIT)) { hx++; hy++; }
                if (stage == 1 && (prm.repairProfile.thinRejectFlags & RGY_RTGMC_REPAIR_THIN_CORE_BLEND)) { hx++; hy++; }
            }
            // coreはDの縦近傍を読むが、Dだけは元画素と同様にクランプしてよい。
        }
        return RGY_ERR_NONE;
    };
    auto sts = setupPlane(0, RGY_PLANE_Y);
    if (sts == RGY_ERR_NONE && processChroma) sts = setupPlane(1, RGY_PLANE_U);
    return sts;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::emitFieldStableSearch(const int planeIndex,
    const RGYFrameInfo &prev2, const RGYFrameInfo &prev, const RGYFrameInfo &cur,
    const RGYFrameInfo &next, const RGYFrameInfo &next2, const RGYFrameInfo &dst,
    const cl_mem sceneFlags, const RGYFilterParamRtgmcSearchPrefilter &prm, RGYOpenCLQueue &queue,
    const std::vector<RGYOpenCLEvent> &waitEvents, RGYOpenCLEvent *event,
    const bool needRepairIntermediates) {
    auto &resources = m_repairPlaneResources[planeIndex];
    const bool repairDisabled = (resources.stageCount == 0)
        && ((prm.repairProfile.restoreFlags & RGY_RTGMC_REPAIR_RESTORE_ENABLED) == 0);
    if (!needRepairIntermediates && repairDisabled && !m_searchLumaDumpEnabled) {
        // 無修復時はdelta/FCの中間バッファと2回のコピー(repair_apply/copy_from_plane)を省略し直接dstへ出力する。
        const int pixPerItem = (RGY_CSP_BIT_DEPTH[cur.csp] <= 8) ? 16 : 4;
        return m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_temporal_direct").config(
            queue, RGYWorkSize(16, 8), RGYWorkSize(divCeil(cur.width, pixPerItem), cur.height), waitEvents, event).launch(
                (cl_mem)prev2.ptr[0], (cl_mem)prev.ptr[0], (cl_mem)cur.ptr[0],
                (cl_mem)next.ptr[0], (cl_mem)next2.ptr[0], cur.pitch[0],
                (cl_mem)dst.ptr[0], dst.pitch[0], cur.width, cur.height, prm.tr0, sceneFlags);
    }
    const RGYWorkSize local(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y);
    RGYOpenCLEvent ready;
    auto sts = emitRepairFC(planeIndex, prev2, prev, cur, next, next2, sceneFlags, prm, queue, waitEvents, &ready);
    if (sts != RGY_ERR_NONE) return sts;
    const auto &fc = resources.corrected->frame;
    RGYOpenCLEvent completed;
    sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_copy_from_plane").config(
        queue, local, RGYWorkSize(cur.width, cur.height), { ready }, &completed).launch(
            (cl_mem)fc.ptr[0], fc.pitch[0], resources.fcHx, resources.fcHy,
            (cl_mem)dst.ptr[0], dst.pitch[0], cur.width, cur.height, 0);
    if (sts == RGY_ERR_NONE) {
        resources.lastEvent = completed;
        if (event) *event = completed;
    }
    return sts;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::emitRepairFC(const int planeIndex,
    const RGYFrameInfo &prev2, const RGYFrameInfo &prev, const RGYFrameInfo &cur,
    const RGYFrameInfo &next, const RGYFrameInfo &next2,
    const cl_mem sceneFlags, const RGYFilterParamRtgmcSearchPrefilter &prm, RGYOpenCLQueue &queue,
    const std::vector<RGYOpenCLEvent> &waitEvents, RGYOpenCLEvent *event) {
    const auto profile = rgy_rtgmc_repair_profile_pack(prm.repairProfile);
    const RGYWorkSize local(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y);
    auto &resources = m_repairPlaneResources[planeIndex];
    if (!resources.temporal || !resources.delta || !resources.corrected) return RGY_ERR_NULL_PTR;
    const auto &tc = resources.temporal->frame;
    const auto &delta = resources.delta->frame;
    auto dependencies = waitEvents;
    // 同じ中間領域を次のフレームやU/Vで再利用する前に、前回のFC完了を待つ。
    if (resources.lastEvent() != nullptr) dependencies.push_back(resources.lastEvent);
    RGYOpenCLEvent previous;
    auto sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_repair_temporal").config(
        queue, local, RGYWorkSize(cur.width, cur.height), dependencies, &previous).launch(
            (cl_mem)prev2.ptr[0], (cl_mem)prev.ptr[0], (cl_mem)cur.ptr[0],
            (cl_mem)next.ptr[0], (cl_mem)next2.ptr[0], cur.pitch[0],
            (cl_mem)tc.ptr[0], (cl_mem)delta.ptr[0], tc.pitch[0], cur.width, cur.height, prm.tr0, sceneFlags);
    if (sts != RGY_ERR_NONE) return sts;
    resources.lastEvent = previous;
    for (int stage = 0; stage < resources.stageCount; stage++) {
        const auto &target = resources.stages[stage];
        const auto &positive = target.polarity[1]->frame;
        const auto &negative = target.polarity[0]->frame;
        const auto *sourcePos = &delta;
        const auto *sourceNeg = &delta;
        int sourceHx = 0, sourceHy = 0;
        if (stage > 0) {
            const auto &source = resources.stages[stage - 1];
            sourcePos = &source.polarity[1]->frame;
            sourceNeg = &source.polarity[0]->frame;
            sourceHx = source.hx;
            sourceHy = source.hy;
        }
        const auto &core = resources.stages[0];
        RGYOpenCLEvent completed;
        sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_repair_stage").config(
            queue, local, RGYWorkSize(positive.width, positive.height), { previous }, &completed).launch(
                (cl_mem)sourcePos->ptr[0], (cl_mem)sourceNeg->ptr[0], sourcePos->pitch[0], sourceHx, sourceHy,
                (cl_mem)positive.ptr[0], (cl_mem)negative.ptr[0], positive.pitch[0], target.hx, target.hy,
                cur.width, cur.height, profile, stage,
                (cl_mem)core.polarity[1]->frame.ptr[0], (cl_mem)core.polarity[0]->frame.ptr[0],
                core.polarity[1]->frame.pitch[0], core.hx, core.hy);
        if (sts != RGY_ERR_NONE) return sts;
        previous = completed;
        resources.lastEvent = completed;
    }
    const auto &dst = resources.corrected->frame;
    // 無修復ではgateを読まない。引数には有効なTCバッファを渡す。
    const auto *gatePos = &tc;
    const auto *gateNeg = &tc;
    int gateHx = 0, gateHy = 0;
    if (resources.stageCount > 0) {
        const auto &gate = resources.stages[resources.stageCount - 1];
        gatePos = &gate.polarity[1]->frame;
        gateNeg = &gate.polarity[0]->frame;
        gateHx = gate.hx;
        gateHy = gate.hy;
    }
    RGYOpenCLEvent completed;
    sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_repair_apply").config(
        queue, local, RGYWorkSize(dst.width, dst.height), { previous }, &completed).launch(
            (cl_mem)tc.ptr[0], (cl_mem)delta.ptr[0], tc.pitch[0],
            (cl_mem)gatePos->ptr[0], (cl_mem)gateNeg->ptr[0], gatePos->pitch[0], gateHx, gateHy,
            (cl_mem)dst.ptr[0], dst.pitch[0], resources.fcHx, resources.fcHy, cur.width, cur.height, profile);
    if (sts == RGY_ERR_NONE) {
        resources.lastEvent = completed;
        if (event) *event = completed;
    }
    return sts;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::emitLumaSearch(const int planeIndex,
    const RGYFrameInfo &prev2, const RGYFrameInfo &prev, const RGYFrameInfo &cur,
    const RGYFrameInfo &next, const RGYFrameInfo &next2, const RGYFrameInfo &dst,
    const cl_mem sceneFlags, const RGYFilterParamRtgmcSearchPrefilter &prm, const int fullRangeMode, RGYOpenCLQueue &queue,
    const std::vector<RGYOpenCLEvent> &waitEvents, RGYOpenCLEvent *event) {
    const RGYWorkSize local(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y);
    RGYOpenCLEvent ready;
    auto sts = emitRepairFC(planeIndex, prev2, prev, cur, next, next2, sceneFlags, prm, queue, waitEvents, &ready);
    if (sts != RGY_ERR_NONE) return sts;
    auto &resources = m_repairPlaneResources[planeIndex];
    const auto &fc = resources.corrected->frame;
    RGYOpenCLEvent completed;
    sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_luma_from_fc").config(
        queue, local, RGYWorkSize(dst.width, dst.height), { ready }, &completed).launch(
            (cl_mem)fc.ptr[0], fc.pitch[0], resources.fcHx, resources.fcHy,
            (cl_mem)dst.ptr[0], dst.pitch[0], cur.width, cur.height, prm.searchRefine, fullRangeMode);
    if (sts == RGY_ERR_NONE) {
        resources.lastEvent = completed;
        if (event) *event = completed;
    }
    return sts;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::allocCacheFrames(const RGYFrameInfo &frameInfo) {
    bool reuse = true;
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
    for (auto &frame : m_cacheFrames) {
        frame = m_cacheFramePool ? m_cacheFramePool->get(frameInfo) : nullptr;
        if (!frame) {
            for (auto &clearFrame : m_cacheFrames) {
                clearFrame.reset();
            }
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::setupSearchRefine1Resources(const RGYFrameInfo &frameInfo, const bool processChroma) {
    for (auto &resources : m_searchRefine1PlaneResources) {
        resources.clear();
    }
    for (auto &resources : m_searchRefine2PlaneResources) {
        resources.clear();
    }
    const auto setupPlane = [&](const int planeIndex, const RGYFrameInfo &planeBaseInfo) -> RGY_ERR {
        if (planeBaseInfo.width <= 0 || planeBaseInfo.height <= 0) {
            return RGY_ERR_INVALID_PARAM;
        }

        auto fullInfo = rtgmcSearchPrefilterPlaneFrameInfo(planeBaseInfo);
        auto halfInfo = fullInfo;
        halfInfo.width = std::max(fullInfo.width >> 1, 1);
        halfInfo.height = std::max(fullInfo.height >> 1, 1);

        auto motionGuide = createPlaneFrame(fullInfo);
        auto halfSearchBase = createPlaneFrame(halfInfo);
        auto halfSearchSmoothed = createPlaneFrame(halfInfo);
        if (!motionGuide || !halfSearchBase || !halfSearchSmoothed) {
            return RGY_ERR_MEMORY_ALLOC;
        }
        m_searchRefine1PlaneResources[planeIndex].motionGuide = std::move(motionGuide);
        m_searchRefine1PlaneResources[planeIndex].halfSearchBase = std::move(halfSearchBase);
        m_searchRefine1PlaneResources[planeIndex].halfSearchSmoothed = std::move(halfSearchSmoothed);
        return RGY_ERR_NONE;
    };

    auto sts = setupPlane(0, getPlane(&frameInfo, RGY_PLANE_Y));
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (processChroma && RGY_CSP_PLANES[frameInfo.csp] > 1) {
        sts = setupPlane(1, getPlane(&frameInfo, RGY_PLANE_U));
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::setupSearchRefine2Resources(const RGYFrameInfo &frameInfo, const bool processChroma) {
    for (auto &resources : m_searchRefine2PlaneResources) {
        resources.clear();
    }
    for (auto &resize : m_searchRefine2ResizeEdgeSoftenedSearch) {
        resize.reset();
    }

    const auto setupPlane = [&](const int planeIndex, const RGYFrameInfo &planeBaseInfo) -> RGY_ERR {
        if (planeBaseInfo.width <= 0 || planeBaseInfo.height <= 0) {
            return RGY_ERR_INVALID_PARAM;
        }
        auto planeInfo = rtgmcSearchPrefilterPlaneFrameInfo(planeBaseInfo);
        auto motionGuide = createPlaneFrame(planeInfo);
        auto searchSmoothed3x3 = createPlaneFrame(planeInfo);
        auto edgeSoftenedSearch = createPlaneFrame(planeInfo);
        auto preStabilizedSearch = createPlaneFrame(planeInfo);
        if (!motionGuide || !searchSmoothed3x3 || !edgeSoftenedSearch || !preStabilizedSearch) {
            return RGY_ERR_MEMORY_ALLOC;
        }
        m_searchRefine2PlaneResources[planeIndex].motionGuide = std::move(motionGuide);
        m_searchRefine2PlaneResources[planeIndex].searchSmoothed3x3 = std::move(searchSmoothed3x3);
        m_searchRefine2PlaneResources[planeIndex].edgeSoftenedSearch = std::move(edgeSoftenedSearch);
        m_searchRefine2PlaneResources[planeIndex].preStabilizedSearch = std::move(preStabilizedSearch);

        auto edgeSoftenedSearchParam = std::make_shared<RGYFilterParamResize>();
        edgeSoftenedSearchParam->frameIn = planeInfo;
        edgeSoftenedSearchParam->frameOut = planeInfo;
        edgeSoftenedSearchParam->interp = RGY_VPP_RESIZE_GAUSS;
        auto edgeSoftenedSearchResize = std::make_unique<RGYFilterResizePlaneProxy>(m_cl);
        auto sts = edgeSoftenedSearchResize->init(edgeSoftenedSearchParam, m_pLog);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        m_searchRefine2ResizeEdgeSoftenedSearch[planeIndex] = std::move(edgeSoftenedSearchResize);
        return RGY_ERR_NONE;
    };

    auto sts = setupPlane(0, getPlane(&frameInfo, RGY_PLANE_Y));
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    if (processChroma && RGY_CSP_PLANES[frameInfo.csp] > 1) {
        sts = setupPlane(1, getPlane(&frameInfo, RGY_PLANE_U));
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;

    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmcSearchPrefilter>(pParam);
    auto sts = checkParam(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }
    prm->repairProfile = rgy_rtgmc_repair_profile_from_levels(prm->rep0Thin, prm->rep0Pad);

    close();

    sts = buildKernel(prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    sts = allocCacheFrames(prm->frameIn);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate rtgmc-search-prefilter cache: %s.\n"), get_err_mes(sts));
        return sts;
    }
    const bool processChroma = prm->chromaMotion && RGY_CSP_PLANES[prm->frameIn.csp] > 1;
    sts = setupRepairResources(*prm, processChroma);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("修復の中間プレーンを確保できません: %s.\n"), get_err_mes(sts));
        return sts;
    }
    if (RTGMC_SEARCH_PREFILTER_USE_SEARCH_REFINE1_CHAIN && prm->searchRefine == 1) {
        sts = setupSearchRefine1Resources(prm->frameIn, processChroma);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to prepare rtgmc-search-prefilter search_refine1 resources: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }
    if (rtgmcSearchPrefilterUseSearchRefine2Chain(*prm)) {
        sts = setupSearchRefine2Resources(prm->frameIn, processChroma);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to prepare rtgmc-search-prefilter search_refine2 resources: %s.\n"), get_err_mes(sts));
            return sts;
        }
    }
    sts = initSearchLumaDump(prm->frameIn, *prm);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    sts = AllocFrameBuf(prm->frameOut, RTGMC_SEARCH_PREFILTER_CACHE_SIZE);
    if (sts != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate output buffer: %s.\n"), get_err_mes(sts));
        return sts;
    }
    for (int i = 0; i < RGY_CSP_PLANES[m_frameBuf[0]->frame.csp]; i++) {
        prm->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }

    m_inputCount = 0;
    m_drainCount = 0;
    m_pathThrough &= ~(FILTER_PATHTHROUGH_PICSTRUCT | FILTER_PATHTHROUGH_FLAGS | FILTER_PATHTHROUGH_TIMESTAMP | FILTER_PATHTHROUGH_DATA);

    setFilterInfo(prm->print());
    m_param = prm;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::initSearchLumaDump(const RGYFrameInfo &frameInfo, const RGYFilterParamRtgmcSearchPrefilter &prm) {
    m_searchLumaDumpEnabled = false;
    m_searchLumaDumpHeaderWritten = false;
    m_searchLumaDumpFrameCount = 0;
    m_searchLumaDumpMaxFrames = 0;
    m_searchLumaDumpPath.clear();
    m_searchLumaDumpStage = "final";
    if (m_searchLumaDump.is_open()) {
        m_searchLumaDump.close();
    }

    const char *dumpPathEnv = std::getenv("QSVENC_RTGMC_SEARCH_LUMA_DUMP_Y4M");
    std::string dumpPath = tchar_to_string(prm.dumpY4m, CP_UTF8);
    if (dumpPath.empty() && dumpPathEnv != nullptr && dumpPathEnv[0] != '\0') {
        dumpPath = dumpPathEnv;
    }
    if (dumpPath.empty()) {
        return RGY_ERR_NONE;
    }

    std::string dumpStage = tchar_to_string(prm.dumpStage, CP_UTF8);
    const char *dumpStageEnv = std::getenv("QSVENC_RTGMC_SEARCH_LUMA_DUMP_STAGE");
    if (dumpStage.empty() && dumpStageEnv != nullptr && dumpStageEnv[0] != '\0') {
        dumpStage = dumpStageEnv;
    }
    if (!dumpStage.empty()) {
        m_searchLumaDumpStage = dumpStage;
        std::transform(m_searchLumaDumpStage.begin(), m_searchLumaDumpStage.end(), m_searchLumaDumpStage.begin(),
            [](unsigned char c) { return (char)std::tolower(c); });
    }
    if (m_searchLumaDumpStage != "final" && m_searchLumaDumpStage != "search_refine" && m_searchLumaDumpStage != "finalyuv"
        && m_searchLumaDumpStage != "half_search_base" && m_searchLumaDumpStage != "half_search_smoothed"
        && m_searchLumaDumpStage != "temporal_candidate" && m_searchLumaDumpStage != "field_stable_search"
        && m_searchLumaDumpStage != "search_correction_delta"
        && m_searchLumaDumpStage != "positive_correction_gate" && m_searchLumaDumpStage != "negative_correction_gate"
        && m_searchLumaDumpStage != "corrected_search_base"
        && m_searchLumaDumpStage != "search_smoothed3x3" && m_searchLumaDumpStage != "edge_softened_search"
        && m_searchLumaDumpStage != "softened_search_blend" && m_searchLumaDumpStage != "pre_stabilized_search"
        && m_searchLumaDumpStage != "stabilized_search") {
        AddMessage(RGY_LOG_ERROR, _T("unsupported rtgmc-search-prefilter dump stage: %s.\n"),
            char_to_tstring(m_searchLumaDumpStage).c_str());
        return RGY_ERR_INVALID_PARAM;
    }

    const int bitdepth = RGY_CSP_BIT_DEPTH[frameInfo.csp];
    if (bitdepth > 8) {
        AddMessage(RGY_LOG_WARN, _T("QSVENC_RTGMC_SEARCH_LUMA_DUMP_Y4M supports only 8bit input, disabling dump for %s.\n"),
            RGY_CSP_NAMES[frameInfo.csp]);
        return RGY_ERR_NONE;
    }
    if (RGY_CSP_CHROMA_FORMAT[frameInfo.csp] != RGY_CHROMAFMT_YUV420 && RGY_CSP_PLANES[frameInfo.csp] != 1) {
        AddMessage(RGY_LOG_WARN, _T("QSVENC_RTGMC_SEARCH_LUMA_DUMP_Y4M supports only 4:2:0/Y8 input, disabling dump for %s.\n"),
            RGY_CSP_NAMES[frameInfo.csp]);
        return RGY_ERR_NONE;
    }

    const char *maxFrames = std::getenv("QSVENC_RTGMC_SEARCH_LUMA_DUMP_MAX_FRAMES");
    if (prm.dumpMaxFrames > 0) {
        m_searchLumaDumpMaxFrames = prm.dumpMaxFrames;
    } else if (maxFrames != nullptr && maxFrames[0] != '\0') {
        char *endptr = nullptr;
        const long parsed = std::strtol(maxFrames, &endptr, 10);
        if (endptr != maxFrames && parsed > 0) {
            m_searchLumaDumpMaxFrames = (int)std::min<long>(parsed, std::numeric_limits<int>::max());
        }
    }

    m_searchLumaDumpPath = dumpPath;
    m_searchLumaDump.open(m_searchLumaDumpPath, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!m_searchLumaDump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to open rtgmc-search-prefilter search luma dump: %s.\n"),
            char_to_tstring(m_searchLumaDumpPath).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    m_searchLumaDumpEnabled = true;
    AddMessage(RGY_LOG_INFO, _T("rtgmc-search-prefilter search luma dump enabled: %s (stage=%s).\n"),
        char_to_tstring(m_searchLumaDumpPath).c_str(), char_to_tstring(m_searchLumaDumpStage).c_str());
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::dumpSearchLumaFrame(RGYCLFrame *searchLuma, const RGYFrameInfo &sourceFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!m_searchLumaDumpEnabled) {
        return RGY_ERR_NONE;
    }
    if (m_searchLumaDumpMaxFrames > 0 && m_searchLumaDumpFrameCount >= m_searchLumaDumpMaxFrames) {
        return RGY_ERR_NONE;
    }
    if (searchLuma == nullptr) {
        return RGY_ERR_NULL_PTR;
    }
    const int bitdepth = RGY_CSP_BIT_DEPTH[sourceFrame.csp];
    if (bitdepth > 8 || (RGY_CSP_CHROMA_FORMAT[sourceFrame.csp] != RGY_CHROMAFMT_YUV420 && RGY_CSP_PLANES[sourceFrame.csp] != 1)) {
        AddMessage(RGY_LOG_WARN, _T("rtgmc-search-prefilter search luma dump disabled by unsupported frame csp: %s.\n"),
            RGY_CSP_NAMES[sourceFrame.csp]);
        m_searchLumaDumpEnabled = false;
        return RGY_ERR_NONE;
    }

    const auto planeY = getPlane(&searchLuma->frame, RGY_PLANE_Y);
    if (planeY.ptr[0] == nullptr || planeY.width <= 0 || planeY.height <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter search luma frame has invalid Y plane.\n"));
        return RGY_ERR_INVALID_CALL;
    }

    std::vector<uint8_t> hostY((size_t)planeY.width * planeY.height);
    RGYFrameInfo hostFrame(planeY.width, planeY.height, RGY_CSP_Y8, 8, sourceFrame.picstruct, RGY_MEM_TYPE_CPU);
    hostFrame.ptr[0] = hostY.data();
    hostFrame.pitch[0] = planeY.width;

    RGYOpenCLEvent readEvent;
    auto err = m_cl->copyPlane(&hostFrame, &planeY, nullptr, queue, wait_events, &readEvent);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to read rtgmc-search-prefilter search luma dump frame: %s.\n"), get_err_mes(err));
        return err;
    }
    err = readEvent.wait();
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to wait rtgmc-search-prefilter search luma dump read: %s.\n"), get_err_mes(err));
        return err;
    }

    if (!m_searchLumaDumpHeaderWritten) {
        m_searchLumaDump << "YUV4MPEG2 W" << hostFrame.width << " H" << hostFrame.height << " F30000:1001 Ip A0:0 C420jpeg\n";
        m_searchLumaDumpHeaderWritten = true;
    }
    m_searchLumaDump << "FRAME\n";
    for (int y = 0; y < hostFrame.height; y++) {
        m_searchLumaDump.write(reinterpret_cast<const char *>(hostFrame.ptr[0] + (size_t)y * hostFrame.pitch[0]), hostFrame.width);
    }
    const int chromaWidth = (hostFrame.width + 1) >> 1;
    const int chromaHeight = (hostFrame.height + 1) >> 1;
    std::vector<uint8_t> neutralUV((size_t)chromaWidth * chromaHeight, 128);
    m_searchLumaDump.write(reinterpret_cast<const char *>(neutralUV.data()), neutralUV.size());
    m_searchLumaDump.write(reinterpret_cast<const char *>(neutralUV.data()), neutralUV.size());
    if (!m_searchLumaDump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to write rtgmc-search-prefilter search luma dump: %s.\n"),
            char_to_tstring(m_searchLumaDumpPath).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    m_searchLumaDumpFrameCount++;
    return RGY_ERR_NONE;
}

std::unique_ptr<RGYCLFrame> RGYFilterRtgmcSearchPrefilter::createPlaneFrame(const RGYFrameInfo &frameInfo) {
    // 動き探索の中間画像はフレーム座標で計算済みなので、内部resizeで再びフィールド分離しない。
    auto planeInfo = frameInfo;
    planeInfo.picstruct = RGY_PICSTRUCT_FRAME;
    return m_cl->createFrameBuffer(planeInfo);
}

std::shared_ptr<RGYCLFrame> RGYFilterRtgmcSearchPrefilter::createSearchLumaFrame(const RGYFrameInfo &frameInfo, const bool includeChroma) {
    const auto searchFrameInfo = rtgmcSearchPrefilterSearchFrameInfo(frameInfo, includeChroma);
    return m_searchLumaPool ? m_searchLumaPool->get(searchFrameInfo) : nullptr;
}

int RGYFilterRtgmcSearchPrefilter::cacheIndex(int frame) const {
    return frame % RTGMC_SEARCH_PREFILTER_CACHE_SIZE;
}

int RGYFilterRtgmcSearchPrefilter::outputDelay() const {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmcSearchPrefilter>(m_param);
    return prm ? std::max(prm->tr0, 0) : 0;
}

int RGYFilterRtgmcSearchPrefilter::drainFrameCount() const {
    return std::min(outputDelay(), m_inputCount);
}

const RGYFrameInfo *RGYFilterRtgmcSearchPrefilter::resolveCacheFrame(int frameIndex) const {
    auto frame = resolveCacheFrameShared(frameIndex);
    return frame ? &frame->frame : nullptr;
}

std::shared_ptr<RGYCLFrame> RGYFilterRtgmcSearchPrefilter::resolveCacheFrameShared(int frameIndex) const {
    if (m_inputCount <= 0) {
        return nullptr;
    }
    const int clampedFrame = clamp(frameIndex, 0, m_inputCount - 1);
    return m_cacheFrames[cacheIndex(clampedFrame)];
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::pushCacheFrame(const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue,
    const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto &cacheFrame = m_cacheFrames[cacheIndex(m_inputCount)];
    // 上流(rtgmc-bob等)が共有プール所有フレームをFrameRefで渡してきた場合、コピーせずそのまま保持する。
    auto attachedFrame = rtgmcGetAttachedFrameRef(pInputFrame);
    if (attachedFrame && attachedFrame->frame.ptr[0] == pInputFrame->ptr[0]
        && !cmpFrameInfoCspResolution(&attachedFrame->frame, pInputFrame)) {
        cacheFrame = attachedFrame;
        auto pCacheFrame = &cacheFrame->frame;
        copyFrameProp(pCacheFrame, pInputFrame);
        // 自己循環参照を防ぐためFrameRef自身をdataListから外す。
        pCacheFrame->dataList.erase(std::remove_if(pCacheFrame->dataList.begin(), pCacheFrame->dataList.end(), [](const std::shared_ptr<RGYFrameData> &data) {
            return std::dynamic_pointer_cast<RGYFrameDataRtgmcFrameRef>(data) != nullptr;
        }), pCacheFrame->dataList.end());
        if (event) {
            *event = wait_events.empty() ? RGYOpenCLEvent() : wait_events.back();
        }
        return RGY_ERR_NONE;
    }
    if (!cacheFrame || cmpFrameInfoCspResolution(&cacheFrame->frame, pInputFrame) || cacheFrame.use_count() > 1) {
        cacheFrame = m_cacheFramePool ? m_cacheFramePool->get(*pInputFrame) : nullptr;
        if (!cacheFrame) {
            return RGY_ERR_MEMORY_ALLOC;
        }
    }
    auto pCacheFrame = &cacheFrame->frame;
    auto err = m_cl->copyFrame(pCacheFrame, pInputFrame, nullptr, queue, wait_events, event, RGYFrameCopyMode::FRAME, "rtgmc_search_prefilter.cache");
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to copy input to rtgmc-search-prefilter cache slot %d: %s.\n"),
            cacheIndex(m_inputCount), get_err_mes(err));
        return err;
    }
    copyFrameProp(pCacheFrame, pInputFrame);
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::checkSameResolutionPlanePitches(const TCHAR *stageName, const std::vector<const RGYFrameInfo *> &planes) {
    if (planes.empty() || std::any_of(planes.begin(), planes.end(), [](const RGYFrameInfo *plane) { return plane == nullptr; })) {
        return RGY_ERR_INVALID_CALL;
    }
    const auto base = planes.front();
    for (size_t i = 1; i < planes.size(); i++) {
        const auto plane = planes[i];
        if (plane->width != base->width || plane->height != base->height) {
            AddMessage(RGY_LOG_ERROR,
                _T("rtgmc-search-prefilter %s resolution mismatch: base=%dx%d, plane[%d]=%dx%d.\n"),
                stageName ? stageName : _T("plane"),
                base->width, base->height, (int)i, plane->width, plane->height);
            return RGY_ERR_INVALID_PARAM;
        }
        if (plane->pitch[0] != base->pitch[0]) {
            AddMessage(RGY_LOG_ERROR,
                _T("rtgmc-search-prefilter %s pitch mismatch: base=%d, plane[%d]=%d.\n"),
                stageName ? stageName : _T("plane"),
                base->pitch[0], (int)i, plane->pitch[0]);
            return RGY_ERR_INVALID_PARAM;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::checkTemporalPlanePitches(const TCHAR *planeName,
    const RGYFrameInfo *prev2, const RGYFrameInfo *prev, const RGYFrameInfo *cur, const RGYFrameInfo *next, const RGYFrameInfo *next2) {
    return checkSameResolutionPlanePitches(
        strsprintf(_T("temporal %s"), planeName ? planeName : _T("plane")).c_str(),
        { prev2, prev, cur, next, next2 });
}

std::unique_ptr<RGYCLBuf> RGYFilterRtgmcSearchPrefilter::getSceneChangeBuffer(const size_t requiredSize, RGYOpenCLEvent *readyEvent) {
    auto pooled = std::find_if(m_sceneChangeBufferPool.begin(), m_sceneChangeBufferPool.end(), [requiredSize](const SceneChangeBufferEntry &entry) {
        return entry.buffer && entry.buffer->size() >= requiredSize;
    });
    if (pooled != m_sceneChangeBufferPool.end()) {
        auto buf = std::move(pooled->buffer);
        if (readyEvent) *readyEvent = pooled->readyEvent;
        m_sceneChangeBufferPool.erase(pooled);
        return buf;
    }
    if (readyEvent) readyEvent->reset();
    return m_cl->createBuffer(requiredSize, CL_MEM_READ_WRITE);
}

void RGYFilterRtgmcSearchPrefilter::recycleSceneChangeBuffer(std::unique_ptr<RGYCLBuf> &&buf, const RGYOpenCLEvent &readyEvent) {
    if (buf) {
        m_sceneChangeBufferPool.push_back({ std::move(buf), readyEvent });
    }
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::submitSceneChangePlane(PendingSceneChangePlane *pending, const int currentFrame,
    const RGYFrameInfo *prev2, const RGYFrameInfo *prev, const RGYFrameInfo *cur, const RGYFrameInfo *next, const RGYFrameInfo *next2,
    const RGY_PLANE plane, const TCHAR *planeName, const int smoothRadius, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!pending) {
        return RGY_ERR_INVALID_PARAM;
    }
    *pending = PendingSceneChangePlane();
    pending->plane = plane;
    pending->planeName = planeName ? planeName : _T("plane");
    pending->smoothRadius = smoothRadius;
    if (smoothRadius <= 0) {
        return RGY_ERR_NONE;
    }
    if (!prev2 || !prev || !cur || !next || !next2 || !cur->ptr[0]) {
        return RGY_ERR_INVALID_CALL;
    }
    auto sts = checkTemporalPlanePitches(planeName, prev2, prev, cur, next, next2);
    if (sts != RGY_ERR_NONE) {
        return sts;
    }

    const int pixPerThread = (RGY_CSP_BIT_DEPTH[cur->csp] <= 8) ? 16 : 1;
    const int widthWork = divCeil(cur->width, pixPerThread);
    const int groupCountX = divCeil(widthWork, RTGMC_SEARCH_PREFILTER_BLOCK_X);
    const int groupCountY = divCeil(cur->height, RTGMC_SEARCH_PREFILTER_BLOCK_Y);
    const int groupCount = std::max(groupCountX * groupCountY, 1);
    const size_t requiredSize = ((size_t)groupCount + 1) * 4 * sizeof(cl_uint);
    pending->partial = getSceneChangeBuffer(requiredSize, &pending->readyEvent);
    if (!pending->partial) {
        return RGY_ERR_MEMORY_ALLOC;
    }
    pending->groupCount = groupCount;
    pending->sceneThreshold = 28ull * (uint64_t)cur->width * (uint64_t)cur->height;

    const char *checkScene = std::getenv("RGY_RTGMC_SEARCH_SCENE_CHECK");
    const bool sceneCheckEnabled = (checkScene && checkScene[0] != '0');
    const int planeSlot = (plane == RGY_PLANE_Y) ? 0 : ((plane == RGY_PLANE_U) ? 1 : 2);
    const int curHistSlot = currentFrame & 3;
    const int prev1HistSlot = (currentFrame - 1) & 3;
    const int prev2HistSlot = (currentFrame - 2) & 3;
    auto &curHist = m_sceneChangeHistory[planeSlot][curHistSlot];
    const auto &prev1Hist = m_sceneChangeHistory[planeSlot][prev1HistSlot];
    const auto &prev2Hist = m_sceneChangeHistory[planeSlot][prev2HistSlot];

    // 連続フレームでは prev<->cur が直前フレームの cur<->next と、
    // prev2<->cur が2フレーム前の cur<->next2 と同一のため、前方ペアのみ計算して帯域を削減する。
    const bool reusePrev1 = !sceneCheckEnabled
        && prev1Hist.flagsBuf != nullptr
        && prev1Hist.currentFrame == currentFrame - 1
        && prev1Hist.curPtr == prev->ptr[0]
        && prev1Hist.nextPtr == cur->ptr[0]
        && prev1Hist.width == cur->width
        && prev1Hist.height == cur->height
        && prev1Hist.smoothRadius >= 1;
    const bool reusePrev2 = !sceneCheckEnabled
        && smoothRadius >= 2
        && prev2Hist.flagsBuf != nullptr
        && prev2Hist.currentFrame == currentFrame - 2
        && prev2Hist.curPtr == prev2->ptr[0]
        && prev2Hist.next2Ptr == cur->ptr[0]
        && prev2Hist.width == cur->width
        && prev2Hist.height == cur->height
        && prev2Hist.smoothRadius >= 2;
    const bool canForwardOnly = reusePrev1 && (smoothRadius < 2 || reusePrev2);

    if (!sceneCheckEnabled && !curHist.flagsBuf) {
        curHist.flagsBuf = m_cl->createBuffer(4 * sizeof(cl_uint), CL_MEM_READ_WRITE);
        if (!curHist.flagsBuf) {
            recycleSceneChangeBuffer(std::move(pending->partial), pending->readyEvent);
            return RGY_ERR_MEMORY_ALLOC;
        }
    }

    auto dependencies = wait_events;
    if (pending->readyEvent() != nullptr) dependencies.push_back(pending->readyEvent);
    RGYOpenCLEvent sceneEvent;
    RGY_ERR err = RGY_ERR_NONE;
    if (canForwardOnly) {
        err = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_scenechange_forward").config(
            queue,
            RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(groupCountX * RTGMC_SEARCH_PREFILTER_BLOCK_X, groupCountY * RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            dependencies,
            &sceneEvent).launch(
                (cl_mem)cur->ptr[0],
                (cl_mem)next->ptr[0],
                (cl_mem)next2->ptr[0],
                cur->pitch[0],
                (cl_mem)pending->partial->mem(),
                groupCount,
                cur->width,
                cur->height);
    } else {
        err = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_scenechange").config(
            queue,
            RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(groupCountX * RTGMC_SEARCH_PREFILTER_BLOCK_X, groupCountY * RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            dependencies,
            &sceneEvent).launch(
                (cl_mem)prev2->ptr[0],
                (cl_mem)prev->ptr[0],
                (cl_mem)cur->ptr[0],
                (cl_mem)next->ptr[0],
                (cl_mem)next2->ptr[0],
                cur->pitch[0],
                (cl_mem)pending->partial->mem(),
                groupCount,
                cur->width,
                cur->height);
    }
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("error at scenechange kernel: %s.\n"), get_err_mes(err));
        recycleSceneChangeBuffer(std::move(pending->partial), pending->readyEvent);
        return err;
    }

    pending->readyEvent = sceneEvent;
    if (!sceneCheckEnabled && curHist.flagsBuf) {
        std::vector<RGYOpenCLEvent> reduceWaits = { sceneEvent };
        if (reusePrev1 && prev1Hist.readyEvent() != nullptr) reduceWaits.push_back(prev1Hist.readyEvent);
        if (reusePrev2 && prev2Hist.readyEvent() != nullptr) reduceWaits.push_back(prev2Hist.readyEvent);
        if (curHist.readyEvent() != nullptr) reduceWaits.push_back(curHist.readyEvent);
        const cl_mem prev1Mem = reusePrev1 ? prev1Hist.flagsBuf->mem() : curHist.flagsBuf->mem();
        const cl_mem prev2Mem = reusePrev2 ? prev2Hist.flagsBuf->mem() : curHist.flagsBuf->mem();
        err = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_scenechange_reduce_history").config(
            queue, RGYWorkSize(256), RGYWorkSize(256 * 4), reduceWaits, &pending->readyEvent).launch(
                pending->partial->mem(),
                curHist.flagsBuf->mem(),
                prev1Mem,
                prev2Mem,
                groupCount,
                (cl_ulong)pending->sceneThreshold,
                smoothRadius,
                canForwardOnly ? 1 : 0,
                (canForwardOnly && smoothRadius >= 2) ? 1 : 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to reduce rtgmc-search-prefilter scene change history: %s.\n"), get_err_mes(err));
            recycleSceneChangeBuffer(std::move(pending->partial), sceneEvent);
            return err;
        }
        curHist.currentFrame = currentFrame;
        curHist.curPtr = cur->ptr[0];
        curHist.nextPtr = next->ptr[0];
        curHist.next2Ptr = next2->ptr[0];
        curHist.width = cur->width;
        curHist.height = cur->height;
        curHist.smoothRadius = smoothRadius;
        curHist.readyEvent = pending->readyEvent;
        return RGY_ERR_NONE;
    }

    err = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_scenechange_reduce").config(
        queue, RGYWorkSize(256), RGYWorkSize(256 * 4), { sceneEvent }, &pending->readyEvent).launch(
            pending->partial->mem(), groupCount, (cl_ulong)pending->sceneThreshold, smoothRadius);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to reduce rtgmc-search-prefilter scene change: %s.\n"), get_err_mes(err));
        recycleSceneChangeBuffer(std::move(pending->partial), sceneEvent);
        return err;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::checkSceneChangePlane(PendingSceneChangePlane *pending, const int currentFrame, RGYOpenCLQueue &queue) {
    if (!pending || !pending->partial) return RGY_ERR_NONE;
    auto err = pending->partial->queueMapBuffer(queue, CL_MAP_READ, { pending->readyEvent }, RGY_CL_MAP_BLOCK_NONE, "rtgmc.search.scene_change.check");
    if (err != RGY_ERR_NONE) return err;
    err = pending->partial->mapEvent().wait();
    const auto *state = reinterpret_cast<const cl_uint *>(pending->partial->mappedPtr());
    bool matched = err == RGY_ERR_NONE && state != nullptr;
    if (matched) {
        for (int dir = 0; dir < 4; dir++) {
            uint64_t sum = 0;
            for (int group = 0; group < pending->groupCount; group++) {
                sum += state[4 + (size_t)dir * pending->groupCount + group];
            }
            const cl_uint expected = pending->smoothRadius > 0 && (dir < 2 || pending->smoothRadius >= 2) && sum >= pending->sceneThreshold;
            matched &= state[dir] == expected;
        }
        AddMessage(RGY_LOG_DEBUG, _T("scene-check frame=%d plane=%s flags=%u,%u,%u,%u match=%d\n"),
            currentFrame, pending->planeName.c_str(), state[0], state[1], state[2], state[3], matched ? 1 : 0);
    }
    RGYOpenCLEvent unmapped;
    const auto unmapErr = pending->partial->unmapBuffer(queue, {}, &unmapped);
    if (unmapErr == RGY_ERR_NONE) pending->readyEvent = unmapped;
    if (unmapErr != RGY_ERR_NONE) {
        // 診断用mapの解除に失敗したバッファは再利用しない。
        pending->partial.reset();
        pending->readyEvent.reset();
        return unmapErr;
    }
    if (err != RGY_ERR_NONE) return err;
    if (!matched) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter scene flags differ from CPU reference.\n"));
        return RGY_ERR_UNKNOWN;
    }
    return RGY_ERR_NONE;
}

const RGYFilterRtgmcSearchPrefilter::PendingSceneChangePlane *RGYFilterRtgmcSearchPrefilter::sceneChangeForPlane(
    const PendingSearchPrefilterFrame &pending, const RGY_PLANE plane) const {
    for (const auto &planeFlags : pending.scenePlanes) {
        if (planeFlags.plane == plane) return &planeFlags;
    }
    return nullptr;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::dumpSearchYuvFrame(const RGYFrameInfo &yFrame, const RGYFrameInfo *chromaFrame,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    if (!m_searchLumaDumpEnabled) {
        return RGY_ERR_NONE;
    }
    if (m_searchLumaDumpMaxFrames > 0 && m_searchLumaDumpFrameCount >= m_searchLumaDumpMaxFrames) {
        return RGY_ERR_NONE;
    }
    const int bitdepth = RGY_CSP_BIT_DEPTH[yFrame.csp];
    if (bitdepth > 8 || RGY_CSP_PLANES[yFrame.csp] <= 0) {
        AddMessage(RGY_LOG_WARN, _T("rtgmc-search-prefilter YUV dump disabled by unsupported Y frame csp: %s.\n"),
            RGY_CSP_NAMES[yFrame.csp]);
        m_searchLumaDumpEnabled = false;
        return RGY_ERR_NONE;
    }

    const auto planeY = getPlane(&yFrame, RGY_PLANE_Y);
    if (planeY.ptr[0] == nullptr || planeY.width <= 0 || planeY.height <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter YUV dump has invalid Y plane.\n"));
        return RGY_ERR_INVALID_CALL;
    }
    std::vector<uint8_t> hostY((size_t)planeY.width * planeY.height);
    RGYFrameInfo hostFrame(planeY.width, planeY.height, RGY_CSP_Y8, 8, yFrame.picstruct, RGY_MEM_TYPE_CPU);
    hostFrame.ptr[0] = hostY.data();
    hostFrame.pitch[0] = planeY.width;

    RGYOpenCLEvent readEventY;
    auto err = m_cl->copyPlane(&hostFrame, &planeY, nullptr, queue, wait_events, &readEventY);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to read rtgmc-search-prefilter YUV dump Y plane: %s.\n"), get_err_mes(err));
        return err;
    }
    err = readEventY.wait();
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to wait rtgmc-search-prefilter YUV dump Y plane: %s.\n"), get_err_mes(err));
        return err;
    }

    std::array<std::vector<uint8_t>, 3> chromaPlanes;
    const RGYFrameInfo *chromaSrc = chromaFrame;
    if (chromaSrc != nullptr) {
        const int chromaBitdepth = RGY_CSP_BIT_DEPTH[chromaSrc->csp];
        if (chromaBitdepth > 8 || RGY_CSP_CHROMA_FORMAT[chromaSrc->csp] != RGY_CHROMAFMT_YUV420 || RGY_CSP_PLANES[chromaSrc->csp] < 3) {
            AddMessage(RGY_LOG_WARN, _T("rtgmc-search-prefilter YUV dump chroma source disabled by unsupported frame csp: %s.\n"),
                RGY_CSP_NAMES[chromaSrc->csp]);
            chromaSrc = nullptr;
        }
    }
    if (chromaSrc != nullptr) {
        for (int iplane = 1; iplane < 3; iplane++) {
            const auto plane = getPlane(chromaSrc, (RGY_PLANE)iplane);
            if (plane.ptr[0] == nullptr || plane.width <= 0 || plane.height <= 0) {
                AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter YUV dump has invalid chroma plane %d.\n"), iplane);
                return RGY_ERR_INVALID_CALL;
            }
            chromaPlanes[iplane].resize((size_t)plane.width * plane.height);
            RGYFrameInfo chromaHost(plane.width, plane.height, RGY_CSP_Y8, 8, yFrame.picstruct, RGY_MEM_TYPE_CPU);
            chromaHost.ptr[0] = chromaPlanes[iplane].data();
            chromaHost.pitch[0] = plane.width;

            RGYOpenCLEvent readEvent;
            auto copyErr = m_cl->copyPlane(&chromaHost, &plane, nullptr, queue, wait_events, &readEvent);
            if (copyErr != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to read rtgmc-search-prefilter YUV dump chroma plane %d: %s.\n"), iplane, get_err_mes(copyErr));
                return copyErr;
            }
            copyErr = readEvent.wait();
            if (copyErr != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to wait rtgmc-search-prefilter YUV dump chroma plane %d: %s.\n"), iplane, get_err_mes(copyErr));
                return copyErr;
            }
        }
    }

    if (!m_searchLumaDumpHeaderWritten) {
        m_searchLumaDump << "YUV4MPEG2 W" << hostFrame.width << " H" << hostFrame.height << " F30000:1001 Ip A0:0 C420jpeg\n";
        m_searchLumaDumpHeaderWritten = true;
    }
    m_searchLumaDump << "FRAME\n";
    for (int y = 0; y < hostFrame.height; y++) {
        m_searchLumaDump.write(reinterpret_cast<const char *>(hostFrame.ptr[0] + (size_t)y * hostFrame.pitch[0]), hostFrame.width);
    }
    if (chromaSrc != nullptr) {
        for (int iplane = 1; iplane < 3; iplane++) {
            const auto plane = getPlane(chromaSrc, (RGY_PLANE)iplane);
            for (int y = 0; y < plane.height; y++) {
                m_searchLumaDump.write(reinterpret_cast<const char *>(chromaPlanes[iplane].data() + (size_t)y * plane.width), plane.width);
            }
        }
    } else {
        const int chromaWidth = (hostFrame.width + 1) >> 1;
        const int chromaHeight = (hostFrame.height + 1) >> 1;
        std::vector<uint8_t> neutralUV((size_t)chromaWidth * chromaHeight, 128);
        m_searchLumaDump.write(reinterpret_cast<const char *>(neutralUV.data()), neutralUV.size());
        m_searchLumaDump.write(reinterpret_cast<const char *>(neutralUV.data()), neutralUV.size());
    }
    if (!m_searchLumaDump) {
        AddMessage(RGY_LOG_ERROR, _T("failed to write rtgmc-search-prefilter YUV dump: %s.\n"),
            char_to_tstring(m_searchLumaDumpPath).c_str());
        return RGY_ERR_FILE_OPEN;
    }
    m_searchLumaDumpFrameCount++;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::emitPrefilteredFrame(PendingSearchPrefilterFrame &pending, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmcSearchPrefilter>(m_param);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (!m_prefilter.get()) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build/load RGY_FILTER_RTGMC_SEARCH_PREFILTER_CL (options: %s).\n"),
            char_to_tstring(m_buildOptions).c_str());
        return RGY_ERR_OPENCL_CRUSH;
    }

    const auto prev2 = pending.refs[0] ? &pending.refs[0]->frame : nullptr;
    const auto prev = pending.refs[1] ? &pending.refs[1]->frame : nullptr;
    const auto cur = pending.refs[2] ? &pending.refs[2]->frame : nullptr;
    const auto next = pending.refs[3] ? &pending.refs[3]->frame : nullptr;
    const auto next2 = pending.refs[4] ? &pending.refs[4]->frame : nullptr;
    if (!prev2 || !prev || !cur || !next || !next2 || !cur->ptr[0]) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter cache frames are not ready.\n"));
        return RGY_ERR_INVALID_CALL;
    }

    std::shared_ptr<RGYCLFrame> searchLumaFrame;
    const bool useSeparateSearchLuma = prm->attachSearchLuma || m_searchLumaDumpEnabled;
    const bool processChroma = prm->chromaMotion && RGY_CSP_PLANES[cur->csp] > 1;
    const bool attachSearchChroma = prm->attachSearchLuma && prm->chromaMotion && RGY_CSP_PLANES[cur->csp] > 1;
    const bool zeroCopyOutput = prm->attachSearchLuma && !(processChroma && !attachSearchChroma);
    const size_t outSlot = m_outputFrameIdx;
    m_outputFrameIdx = (m_outputFrameIdx + 1) % m_frameBuf.size();
    RGYFrameInfo *pOut = nullptr;
    RGYOpenCLEvent copyEvent;
    RGY_ERR err = RGY_ERR_NONE;
    if (zeroCopyOutput) {
        // attachSearchLuma有効時はprefilter結果がsearchLumaFrameへ書かれ、pOut画素はcurと同一のまま。
        // pending.refs[2]をそのまま参照してoutput_copyを省く。
        if (m_outputFrameOwners.size() != m_frameBuf.size()) {
            m_outputFrameOwners.resize(m_frameBuf.size());
            m_outputFrameInfos.resize(m_frameBuf.size());
        }
        m_outputFrameOwners[outSlot] = pending.refs[2];
        m_outputFrameInfos[outSlot] = pending.refs[2]->frame;
        pOut = &m_outputFrameInfos[outSlot];
    } else {
        if (outSlot < m_outputFrameOwners.size()) {
            m_outputFrameOwners[outSlot].reset();
        }
        pOut = &m_frameBuf[outSlot]->frame;
        err = m_cl->copyFrame(pOut, cur, nullptr, queue, wait_events, &copyEvent, RGYFrameCopyMode::FRAME, "rtgmc_search_prefilter.output_copy");
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to copy rtgmc-search-prefilter base frame: %s.\n"), get_err_mes(err));
            return err;
        }
    }
    if (useSeparateSearchLuma) {
        searchLumaFrame = createSearchLumaFrame(*cur, attachSearchChroma);
        if (!searchLumaFrame) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate rtgmc-search-prefilter search luma frame.\n"));
            return RGY_ERR_MEMORY_ALLOC;
        }
        copyFramePropWithoutRes(&searchLumaFrame->frame, cur);
        searchLumaFrame->frame.picstruct = RGY_PICSTRUCT_FRAME;
        searchLumaFrame->frame.dataList.clear();
    }

    const auto planePrev2 = getPlane(prev2, RGY_PLANE_Y);
    const auto planePrev = getPlane(prev, RGY_PLANE_Y);
    const auto planeCur = getPlane(cur, RGY_PLANE_Y);
    const auto planeNext = getPlane(next, RGY_PLANE_Y);
    const auto planeNext2 = getPlane(next2, RGY_PLANE_Y);
    auto *pSearchLuma = useSeparateSearchLuma ? &searchLumaFrame->frame : pOut;
    const auto planeDst = getPlane(pSearchLuma, RGY_PLANE_Y);
    if (planePrev2.ptr[0] == nullptr || planePrev.ptr[0] == nullptr || planeCur.ptr[0] == nullptr
        || planeNext.ptr[0] == nullptr || planeNext2.ptr[0] == nullptr || planeDst.ptr[0] == nullptr) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter requires valid luma planes.\n"));
        return RGY_ERR_INVALID_CALL;
    }

    const bool useSearchRefine1Chain = RTGMC_SEARCH_PREFILTER_USE_SEARCH_REFINE1_CHAIN && prm->searchRefine == 1;
    const bool useSearchRefine2Chain = rtgmcSearchPrefilterUseSearchRefine2Chain(*prm);
    const bool mergeSearchRefine = rtgmcSearchPrefilterMergeSearchRefineEnabled();
    const bool mergeSearchRefine2Tile = rtgmcSearchPrefilterMergeSearchRefine2TileEnabled();
    auto emitSearchRefine1Plane = [&](const int planeIndex,
        const RGYFrameInfo &planePrev2Src, const RGYFrameInfo &planePrevSrc, const RGYFrameInfo &planeCurSrc,
        const RGYFrameInfo &planeNextSrc, const RGYFrameInfo &planeNext2Src, const RGYFrameInfo &planeDstSrc,
        const cl_mem sceneFlags, const int fullRangeMode, const std::vector<RGYOpenCLEvent> &planeWaitEvents, RGYOpenCLEvent *planeEvent) -> RGY_ERR {
        auto &resources = m_searchRefine1PlaneResources[planeIndex];
        if (!resources.motionGuide || !resources.halfSearchBase || !resources.halfSearchSmoothed) {
            AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter search_refine1 resources are not ready for plane %d.\n"), planeIndex);
            return RGY_ERR_NULL_PTR;
        }

        auto planeMotionGuide = getPlane(&resources.motionGuide->frame, RGY_PLANE_Y);
        auto planeHalfSearchBase = getPlane(&resources.halfSearchBase->frame, RGY_PLANE_Y);
        auto planeHalfSearchSmoothed = getPlane(&resources.halfSearchSmoothed->frame, RGY_PLANE_Y);
        auto planeDstWork = planeDstSrc;

        auto sts = checkSameResolutionPlanePitches(_T("search_refine1 motion guide"),
            { &planePrev2Src, &planePrevSrc, &planeCurSrc, &planeNextSrc, &planeNext2Src, &planeMotionGuide });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        RGYOpenCLEvent motionGuideEvent;
        sts = emitFieldStableSearch(planeIndex, planePrev2Src, planePrevSrc, planeCurSrc,
            planeNextSrc, planeNext2Src, planeMotionGuide, sceneFlags, *prm, queue, planeWaitEvents, &motionGuideEvent, true);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                _T("FCプレーン生成"), planeIndex, get_err_mes(sts));
            return sts;
        }

        RGYOpenCLEvent halfSearchBaseEvent;
        auto &repair = m_repairPlaneResources[planeIndex];
        const auto &fc = repair.corrected->frame;
        sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_half_search_base_from_fc").config(
            queue, RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(planeHalfSearchBase.width, planeHalfSearchBase.height), { motionGuideEvent }, &halfSearchBaseEvent).launch(
                (cl_mem)fc.ptr[0], fc.pitch[0], repair.fcHx, repair.fcHy,
                (cl_mem)planeHalfSearchBase.ptr[0], planeHalfSearchBase.pitch[0], planeMotionGuide.width, planeMotionGuide.height);
        if (sts == RGY_ERR_NONE) repair.lastEvent = halfSearchBaseEvent;
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                _T("kernel_rtgmc_search_prefilter_half_search_base_from_fc"), planeIndex, get_err_mes(sts));
            return sts;
        }

        sts = checkSameResolutionPlanePitches(_T("search_refine1 half smooth"),
            { &planeHalfSearchBase, &planeHalfSearchSmoothed });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        RGYOpenCLEvent searchSmoothed3x3Event;
        sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_search_smoothed3x3").config(
            queue,
            RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(planeHalfSearchSmoothed.width, planeHalfSearchSmoothed.height),
            { halfSearchBaseEvent },
            &searchSmoothed3x3Event).launch(
                (cl_mem)planeHalfSearchBase.ptr[0], planeHalfSearchBase.pitch[0],
                (cl_mem)planeHalfSearchSmoothed.ptr[0],
                planeHalfSearchBase.width, planeHalfSearchBase.height);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                _T("kernel_rtgmc_search_prefilter_search_smoothed3x3"), planeIndex, get_err_mes(sts));
            return sts;
        }

        sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_half_resolution_upsample").config(
            queue,
            RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(planeDstWork.width, planeDstWork.height),
            { searchSmoothed3x3Event },
            planeEvent).launch(
                (cl_mem)planeHalfSearchSmoothed.ptr[0], planeHalfSearchSmoothed.pitch[0],
                (cl_mem)planeDstWork.ptr[0], planeDstWork.pitch[0],
                planeDstWork.width, planeDstWork.height,
                fullRangeMode);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                _T("kernel_rtgmc_search_prefilter_half_resolution_upsample"), planeIndex, get_err_mes(sts));
        }
        return sts;
    };
    auto emitSearchRefine2Plane = [&](const int planeIndex,
        const RGYFrameInfo &planePrev2Src, const RGYFrameInfo &planePrevSrc, const RGYFrameInfo &planeCurSrc,
        const RGYFrameInfo &planeNextSrc, const RGYFrameInfo &planeNext2Src, const RGYFrameInfo &planeDstSrc,
        const cl_mem sceneFlags, const int fullRangeMode, const std::vector<RGYOpenCLEvent> &planeWaitEvents, RGYOpenCLEvent *planeEvent) -> RGY_ERR {
        auto &resources = m_searchRefine2PlaneResources[planeIndex];
        auto *resizeEdgeSoftenedSearch = m_searchRefine2ResizeEdgeSoftenedSearch[planeIndex].get();
        if (!resizeEdgeSoftenedSearch || !resources.motionGuide || !resources.searchSmoothed3x3 || !resources.edgeSoftenedSearch || !resources.preStabilizedSearch) {
            AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter search_refine2 resources are not ready for plane %d.\n"), planeIndex);
            return RGY_ERR_NULL_PTR;
        }

        auto planeMotionGuide = getPlane(&resources.motionGuide->frame, RGY_PLANE_Y);
        auto planeSearchSmoothed3x3 = getPlane(&resources.searchSmoothed3x3->frame, RGY_PLANE_Y);
        auto planeEdgeSoftenedSearch = getPlane(&resources.edgeSoftenedSearch->frame, RGY_PLANE_Y);
        auto planePreStabilizedSearch = getPlane(&resources.preStabilizedSearch->frame, RGY_PLANE_Y);

        auto sts = checkSameResolutionPlanePitches(_T("search_refine2 motion guide"),
            { &planePrev2Src, &planePrevSrc, &planeCurSrc, &planeNextSrc, &planeNext2Src, &planeMotionGuide });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        RGYOpenCLEvent motionGuideEvent;
        sts = emitFieldStableSearch(planeIndex, planePrev2Src, planePrevSrc, planeCurSrc,
            planeNextSrc, planeNext2Src, planeMotionGuide, sceneFlags, *prm, queue, planeWaitEvents, &motionGuideEvent, false);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                _T("FCプレーン生成"), planeIndex, get_err_mes(sts));
            return sts;
        }

        const bool needsSearchRefine2IntermediateDump = m_searchLumaDumpEnabled
            && (m_searchLumaDumpStage == "search_smoothed3x3"
                || m_searchLumaDumpStage == "edge_softened_search"
                || m_searchLumaDumpStage == "softened_search_blend");
        const bool useMergedSearchRefine2Tile = prm->searchRefine == 2
            && mergeSearchRefine2Tile
            && !needsSearchRefine2IntermediateDump;
        if (useMergedSearchRefine2Tile) {
            sts = checkSameResolutionPlanePitches(_T("search_refine2 tile"),
                { &planeMotionGuide, &planeDstSrc });
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (RGY_CSP_BIT_DEPTH[planeDstSrc.csp] <= 8) {
                if (m_refine2IntelSg16) {
                    sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_refine2_tile_u8x4_sg16").config(
                        queue,
                        RGYWorkSize(16, 8),
                        RGYWorkSize((size_t)divCeil(planeDstSrc.width, 56) * 16, (size_t)divCeil(planeDstSrc.height, 24) * 8),
                        { motionGuideEvent },
                        planeEvent).launch(
                            (cl_mem)planeMotionGuide.ptr[0], planeMotionGuide.pitch[0],
                            (cl_mem)planeDstSrc.ptr[0],
                            planeDstSrc.width, planeDstSrc.height,
                            fullRangeMode);
                    if (sts != RGY_ERR_NONE) {
                        AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                            _T("kernel_rtgmc_search_prefilter_refine2_tile_u8x4_sg16"), planeIndex, get_err_mes(sts));
                        return sts;
                    }
                    return RGY_ERR_NONE;
                }
                sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_refine2_tile_u8x4").config(
                    queue,
                    RGYWorkSize(32, 8),
                    RGYWorkSize((size_t)divCeil(planeDstSrc.width, 120) * 32, (size_t)divCeil(planeDstSrc.height, 16) * 8),
                    { motionGuideEvent },
                    planeEvent).launch(
                        (cl_mem)planeMotionGuide.ptr[0], planeMotionGuide.pitch[0],
                        (cl_mem)planeDstSrc.ptr[0],
                        planeDstSrc.width, planeDstSrc.height,
                        fullRangeMode);
                if (sts != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                        _T("kernel_rtgmc_search_prefilter_refine2_tile_u8x4"), planeIndex, get_err_mes(sts));
                    return sts;
                }
                return RGY_ERR_NONE;
            }
            sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_refine2_tile").config(
                queue,
                RGYWorkSize(32, 8),
                RGYWorkSize(planeDstSrc.width, divCeil(planeDstSrc.height, 2)),
                { motionGuideEvent },
                planeEvent).launch(
                    (cl_mem)planeMotionGuide.ptr[0], planeMotionGuide.pitch[0],
                    (cl_mem)planeDstSrc.ptr[0],
                    planeDstSrc.width, planeDstSrc.height,
                    fullRangeMode);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                    _T("kernel_rtgmc_search_prefilter_refine2_tile"), planeIndex, get_err_mes(sts));
                return sts;
            }
            return RGY_ERR_NONE;
        }

        sts = checkSameResolutionPlanePitches(_T("search_refine2 3x3"),
            { &planeMotionGuide, &planeSearchSmoothed3x3 });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        RGYOpenCLEvent searchSmoothed3x3Event;
        sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_search_smoothed3x3").config(
            queue,
            RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(planeSearchSmoothed3x3.width, planeSearchSmoothed3x3.height),
            { motionGuideEvent },
            &searchSmoothed3x3Event).launch(
                (cl_mem)planeMotionGuide.ptr[0], planeMotionGuide.pitch[0],
                (cl_mem)planeSearchSmoothed3x3.ptr[0],
                planeMotionGuide.width, planeMotionGuide.height);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                _T("kernel_rtgmc_search_prefilter_search_smoothed3x3"), planeIndex, get_err_mes(sts));
            return sts;
        }

        RGYFrameInfo *edgeSoftenedSearchFrame = &planeEdgeSoftenedSearch;
        int edgeSoftenedSearchFrames = 0;
        RGYOpenCLEvent edgeSoftenedSearchEvent;
        sts = resizeEdgeSoftenedSearch->filter(&planeSearchSmoothed3x3, &edgeSoftenedSearchFrame, &edgeSoftenedSearchFrames, queue, { searchSmoothed3x3Event }, &edgeSoftenedSearchEvent);
        if (sts == RGY_ERR_NONE && (edgeSoftenedSearchFrames != 1 || edgeSoftenedSearchFrame == nullptr)) {
            sts = RGY_ERR_INVALID_CALL;
        }
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to edge-softened search rtgmc-search-prefilter search_refine2 plane %d: %s.\n"),
                planeIndex, get_err_mes(sts));
            return sts;
        }

        const bool useMergedSearchRefine = prm->searchRefine >= 3
            && mergeSearchRefine
            && !(m_searchLumaDumpEnabled && m_searchLumaDumpStage == "pre_stabilized_search");
        if (useMergedSearchRefine) {
            sts = checkSameResolutionPlanePitches(_T("search_refine3 merged"),
                { &planeEdgeSoftenedSearch, &planeMotionGuide, &planeCurSrc, &planeDstSrc });
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_softened_search_blend_stabilized").config(
                queue,
                RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
                RGYWorkSize(planeDstSrc.width, planeDstSrc.height),
                { edgeSoftenedSearchEvent },
                planeEvent).launch(
                    (cl_mem)planeEdgeSoftenedSearch.ptr[0],
                    (cl_mem)planeMotionGuide.ptr[0],
                    (cl_mem)planeCurSrc.ptr[0],
                    (cl_mem)planeDstSrc.ptr[0],
                    planeCurSrc.pitch[0],
                    planeDstSrc.width, planeDstSrc.height,
                    fullRangeMode);
            if (sts != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                    _T("kernel_rtgmc_search_prefilter_softened_search_blend_stabilized"), planeIndex, get_err_mes(sts));
                return sts;
            }
            return RGY_ERR_NONE;
        }

        const auto &softenedSearchBlendDst = (prm->searchRefine >= 3) ? planePreStabilizedSearch : planeDstSrc;
        sts = checkSameResolutionPlanePitches(_T("search_refine2 blend"),
            { &planeEdgeSoftenedSearch, &planeMotionGuide, &softenedSearchBlendDst });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        RGYOpenCLEvent softenedSearchBlendEvent;
        sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_softened_search_blend").config(
            queue,
            RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(softenedSearchBlendDst.width, softenedSearchBlendDst.height),
            { edgeSoftenedSearchEvent },
            (prm->searchRefine >= 3) ? &softenedSearchBlendEvent : planeEvent).launch(
                (cl_mem)planeEdgeSoftenedSearch.ptr[0],
                (cl_mem)planeMotionGuide.ptr[0],
                (cl_mem)softenedSearchBlendDst.ptr[0],
                planeMotionGuide.pitch[0],
                softenedSearchBlendDst.width, softenedSearchBlendDst.height,
                (prm->searchRefine >= 3) ? 0 : fullRangeMode);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                _T("kernel_rtgmc_search_prefilter_softened_search_blend"), planeIndex, get_err_mes(sts));
            return sts;
        }
        if (prm->searchRefine < 3) {
            return RGY_ERR_NONE;
        }
        sts = checkSameResolutionPlanePitches(_T("search_refine3 stabilize"),
            { &planeMotionGuide, &planeCurSrc, &planePreStabilizedSearch, &planeDstSrc });
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_stabilized_search").config(
            queue,
            RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(planeDstSrc.width, planeDstSrc.height),
            { softenedSearchBlendEvent },
            planeEvent).launch(
                (cl_mem)planeMotionGuide.ptr[0],
                (cl_mem)planeCurSrc.ptr[0],
                (cl_mem)planePreStabilizedSearch.ptr[0],
                (cl_mem)planeDstSrc.ptr[0],
                planeCurSrc.pitch[0],
                planeDstSrc.width, planeDstSrc.height,
                fullRangeMode);
        if (sts != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s plane %d: %s.\n"),
                _T("kernel_rtgmc_search_prefilter_stabilized_search"), planeIndex, get_err_mes(sts));
            return sts;
        }
        return RGY_ERR_NONE;
    };

    err = checkTemporalPlanePitches(_T("Y"), &planePrev2, &planePrev, &planeCur, &planeNext, &planeNext2);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    err = checkSameResolutionPlanePitches(_T("luma output"), { &planeCur, &planeDst });
    if (err != RGY_ERR_NONE) {
        return err;
    }
    const auto *lumaScene = sceneChangeForPlane(pending, RGY_PLANE_Y);
    const cl_mem lumaSceneFlags = (lumaScene && lumaScene->partial) ? lumaScene->partial->mem() : nullptr;
    std::vector<RGYOpenCLEvent> lumaWaitEvents = zeroCopyOutput ? wait_events : std::vector<RGYOpenCLEvent>{ copyEvent };
    if (lumaScene && lumaScene->readyEvent() != nullptr) lumaWaitEvents.push_back(lumaScene->readyEvent);
    RGYOpenCLEvent lumaEvent;
    if (useSearchRefine1Chain) {
        err = emitSearchRefine1Plane(0,
            planePrev2, planePrev, planeCur, planeNext, planeNext2, planeDst,
            lumaSceneFlags, prm->tvRange ? 1 : 0, lumaWaitEvents, &lumaEvent);
        if (err != RGY_ERR_NONE) {
            return err;
        }
    } else if (useSearchRefine2Chain) {
        err = emitSearchRefine2Plane(0,
            planePrev2, planePrev, planeCur, planeNext, planeNext2, planeDst,
            lumaSceneFlags, prm->tvRange ? 1 : 0, lumaWaitEvents, &lumaEvent);
        if (err != RGY_ERR_NONE) {
            return err;
        }
    } else {
        err = emitLumaSearch(0, planePrev2, planePrev, planeCur, planeNext, planeNext2,
            planeDst, lumaSceneFlags, *prm, prm->tvRange ? 1 : 0, queue, lumaWaitEvents, &lumaEvent);
        if (err != RGY_ERR_NONE) return err;
    }

    RGYCLFrame *dumpFrame = searchLumaFrame ? searchLumaFrame.get() : (zeroCopyOutput ? pending.refs[2].get() : m_frameBuf[outSlot].get());
    RGYOpenCLEvent dumpEvent = lumaEvent;
    std::unique_ptr<RGYCLFrame> debugDumpFrame;
    if (m_searchLumaDumpEnabled && (m_searchLumaDumpStage == "half_search_base" || m_searchLumaDumpStage == "half_search_smoothed")) {
        if (prm->searchRefine != 1) {
            AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter dump stage %s requires search_refine=1.\n"),
                char_to_tstring(m_searchLumaDumpStage).c_str());
            return RGY_ERR_INVALID_PARAM;
        }
        RGYFrameInfo debugFrameInfo(
            std::max(planeCur.width >> 1, 1),
            std::max(planeCur.height >> 1, 1),
            rtgmcSearchLumaCsp(*cur),
            cur->bitdepth,
            cur->picstruct,
            cur->mem_type);
        debugDumpFrame = createPlaneFrame(debugFrameInfo);
        if (!debugDumpFrame) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate rtgmc-search-prefilter debug dump frame.\n"));
            return RGY_ERR_NULL_PTR;
        }
        auto planeDebugDump = getPlane(&debugDumpFrame->frame, RGY_PLANE_Y);
        const char *kernelName = (m_searchLumaDumpStage == "half_search_base")
            ? "kernel_rtgmc_search_prefilter_half_search_base_from_fc"
            : "kernel_rtgmc_search_prefilter_half_search_smoothed_from_fc";
        auto &repair = m_repairPlaneResources[0];
        const auto &fc = repair.corrected->frame;
        err = m_prefilter.get()->kernel(kernelName).config(
            queue, RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(planeDebugDump.width, planeDebugDump.height), { lumaEvent }, &dumpEvent).launch(
                (cl_mem)fc.ptr[0], fc.pitch[0], repair.fcHx, repair.fcHy,
                (cl_mem)planeDebugDump.ptr[0], planeDebugDump.pitch[0], planeCur.width, planeCur.height);
        if (err == RGY_ERR_NONE) repair.lastEvent = dumpEvent;
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s: %s.\n"),
                char_to_tstring(kernelName).c_str(), get_err_mes(err));
            return err;
        }
        dumpFrame = debugDumpFrame.get();
    }
    if (m_searchLumaDumpEnabled && (m_searchLumaDumpStage == "search_smoothed3x3" || m_searchLumaDumpStage == "edge_softened_search"
        || m_searchLumaDumpStage == "softened_search_blend" || m_searchLumaDumpStage == "pre_stabilized_search" || m_searchLumaDumpStage == "stabilized_search")) {
        if (m_searchLumaDumpStage == "search_smoothed3x3" || m_searchLumaDumpStage == "edge_softened_search" || m_searchLumaDumpStage == "softened_search_blend") {
            if (prm->searchRefine < 2) {
                AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter dump stage %s requires search_refine>=2.\n"),
                    char_to_tstring(m_searchLumaDumpStage).c_str());
                return RGY_ERR_INVALID_PARAM;
            }
        } else if (prm->searchRefine != 3) {
            AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter dump stage %s requires search_refine=3.\n"),
                char_to_tstring(m_searchLumaDumpStage).c_str());
            return RGY_ERR_INVALID_PARAM;
        }
        auto &resources = m_searchRefine2PlaneResources[0];
        if (m_searchLumaDumpStage == "search_smoothed3x3") {
            dumpFrame = resources.searchSmoothed3x3.get();
        } else if (m_searchLumaDumpStage == "edge_softened_search") {
            dumpFrame = resources.edgeSoftenedSearch.get();
        } else if (m_searchLumaDumpStage == "pre_stabilized_search") {
            dumpFrame = resources.preStabilizedSearch.get();
        }
        if (dumpFrame == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter dump stage %s resource is not ready.\n"),
                char_to_tstring(m_searchLumaDumpStage).c_str());
            return RGY_ERR_NULL_PTR;
        }
        dumpEvent = lumaEvent;
    }
    if (m_searchLumaDumpEnabled && (m_searchLumaDumpStage == "temporal_candidate" || m_searchLumaDumpStage == "field_stable_search" || m_searchLumaDumpStage == "search_correction_delta"
        || m_searchLumaDumpStage == "positive_correction_gate" || m_searchLumaDumpStage == "negative_correction_gate"
        || m_searchLumaDumpStage == "corrected_search_base")) {
        const int debugStage = (m_searchLumaDumpStage == "temporal_candidate") ? 9
            : (m_searchLumaDumpStage == "field_stable_search") ? 10
            : (m_searchLumaDumpStage == "search_correction_delta") ? 11
            : (m_searchLumaDumpStage == "positive_correction_gate") ? 12
            : (m_searchLumaDumpStage == "negative_correction_gate") ? 13
            : 14;
        RGYFrameInfo debugFrameInfo(
            planeCur.width,
            planeCur.height,
            rtgmcSearchLumaCsp(*cur),
            cur->bitdepth,
            cur->picstruct,
            cur->mem_type);
        debugDumpFrame = createPlaneFrame(debugFrameInfo);
        if (!debugDumpFrame) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate rtgmc-search-prefilter debug dump frame.\n"));
            return RGY_ERR_NULL_PTR;
        }
        auto planeDebugDump = getPlane(&debugDumpFrame->frame, RGY_PLANE_Y);
        const char *kernelName = "kernel_rtgmc_search_prefilter_copy_from_plane";
        auto &repair = m_repairPlaneResources[0];
        const auto *source = &repair.corrected->frame;
        int hx = repair.fcHx, hy = repair.fcHy, neutral = 0;
        if (debugStage == 9 || debugStage == 11) {
            source = (debugStage == 9) ? &repair.temporal->frame : &repair.delta->frame;
            hx = hy = 0;
        } else if (debugStage == 12 || debugStage == 13) {
            if (repair.stageCount > 0) {
                const auto &gate = repair.stages[repair.stageCount - 1];
                source = &gate.polarity[debugStage == 12 ? 1 : 0]->frame;
                hx = gate.hx;
                hy = gate.hy;
            } else {
                // 修復無効時のdebug gateは旧programと同じ中立値を表示する。
                neutral = 1;
            }
        }
        err = m_prefilter.get()->kernel("kernel_rtgmc_search_prefilter_copy_from_plane").config(
            queue, RGYWorkSize(RTGMC_SEARCH_PREFILTER_BLOCK_X, RTGMC_SEARCH_PREFILTER_BLOCK_Y),
            RGYWorkSize(planeDebugDump.width, planeDebugDump.height), { lumaEvent }, &dumpEvent).launch(
                (cl_mem)source->ptr[0], source->pitch[0], hx, hy,
                (cl_mem)planeDebugDump.ptr[0], planeDebugDump.pitch[0], planeCur.width, planeCur.height, neutral);
        if (err == RGY_ERR_NONE) repair.lastEvent = dumpEvent;
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s: %s.\n"),
                char_to_tstring(kernelName).c_str(), get_err_mes(err));
            return err;
        }
        dumpFrame = debugDumpFrame.get();
    }

    const bool dumpYuvStage = rtgmcSearchPrefilterDumpYuvStage(m_searchLumaDumpStage);
    if (m_searchLumaDumpEnabled && !dumpYuvStage) {
        err = dumpSearchLumaFrame(dumpFrame, *cur, queue, { dumpEvent });
        if (err != RGY_ERR_NONE) {
            return err;
        }
    }

    if (useSeparateSearchLuma && !prm->attachSearchLuma) {
        auto planeSearchLuma = getPlane(&searchLumaFrame->frame, RGY_PLANE_Y);
        auto planeOutY = getPlane(pOut, RGY_PLANE_Y);
        RGYOpenCLEvent searchLumaCopyEvent;
        err = m_cl->copyPlane(&planeOutY, &planeSearchLuma, nullptr, queue, { lumaEvent }, &searchLumaCopyEvent);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("failed to copy rtgmc-search-prefilter dumped search luma to output: %s.\n"), get_err_mes(err));
            return err;
        }
        lumaEvent = searchLumaCopyEvent;
    }

    RGYOpenCLEvent outputEvent = lumaEvent;
    if (processChroma) {
        for (int iplane = 1; iplane < RGY_CSP_PLANES[pOut->csp]; iplane++) {
            const auto planePrev2C = getPlane(prev2, (RGY_PLANE)iplane);
            const auto planePrevC = getPlane(prev, (RGY_PLANE)iplane);
            const auto planeCurC = getPlane(cur, (RGY_PLANE)iplane);
            const auto planeNextC = getPlane(next, (RGY_PLANE)iplane);
            const auto planeNext2C = getPlane(next2, (RGY_PLANE)iplane);
            const auto planeDstC = getPlane(attachSearchChroma ? pSearchLuma : pOut, (RGY_PLANE)iplane);
            if (planePrev2C.ptr[0] == nullptr || planePrevC.ptr[0] == nullptr || planeCurC.ptr[0] == nullptr
                || planeNextC.ptr[0] == nullptr || planeNext2C.ptr[0] == nullptr || planeDstC.ptr[0] == nullptr) {
                AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter requires valid chroma planes.\n"));
                return RGY_ERR_INVALID_CALL;
            }
            const auto chromaPlaneName = strsprintf(_T("UV plane %d"), iplane);
            err = checkTemporalPlanePitches(chromaPlaneName.c_str(), &planePrev2C, &planePrevC, &planeCurC, &planeNextC, &planeNext2C);
            if (err != RGY_ERR_NONE) {
                return err;
            }
            err = checkSameResolutionPlanePitches(strsprintf(_T("chroma output %d"), iplane).c_str(), { &planeCurC, &planeDstC });
            if (err != RGY_ERR_NONE) {
                return err;
            }
            std::vector<RGYOpenCLEvent> chromaWaitEvents = { lumaEvent };
            const auto *chromaScene = sceneChangeForPlane(pending, (RGY_PLANE)iplane);
            const cl_mem chromaSceneFlags = (chromaScene && chromaScene->partial) ? chromaScene->partial->mem() : nullptr;
            if (chromaScene && chromaScene->readyEvent() != nullptr) chromaWaitEvents.push_back(chromaScene->readyEvent);
            RGYOpenCLEvent chromaEvent;
            if (useSearchRefine1Chain) {
                err = emitSearchRefine1Plane(1,
                    planePrev2C, planePrevC, planeCurC, planeNextC, planeNext2C, planeDstC,
                    chromaSceneFlags, prm->tvRange ? 2 : 0, chromaWaitEvents, &chromaEvent);
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            } else if (useSearchRefine2Chain) {
                err = emitSearchRefine2Plane(1,
                    planePrev2C, planePrevC, planeCurC, planeNextC, planeNext2C, planeDstC,
                    chromaSceneFlags, prm->tvRange ? 2 : 0, chromaWaitEvents, &chromaEvent);
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            } else {
                err = emitLumaSearch(1, planePrev2C, planePrevC, planeCurC, planeNextC, planeNext2C,
                    planeDstC, chromaSceneFlags, *prm, prm->tvRange ? 2 : 0, queue, chromaWaitEvents, &chromaEvent);
                if (err != RGY_ERR_NONE) return err;
            }
            lumaEvent = chromaEvent;
            outputEvent = chromaEvent;
        }
    }
    if (event != nullptr) {
        *event = outputEvent;
    }

    if (m_searchLumaDumpEnabled && dumpYuvStage) {
        std::vector<RGYOpenCLEvent> dumpYuvWaitEvents;
        if (dumpFrame) {
            dumpYuvWaitEvents.push_back(dumpEvent);
        }
        dumpYuvWaitEvents.push_back(outputEvent);
        err = dumpSearchYuvFrame(dumpFrame ? dumpFrame->frame : *pOut, pOut, queue, dumpYuvWaitEvents);
        if (err != RGY_ERR_NONE) {
            return err;
        }
    }

    copyFramePropWithoutRes(pOut, cur);
    eraseRtgmcSearchLumaFrameData(pOut->dataList);
    if (prm->attachSearchLuma) {
        pOut->dataList.push_back(std::make_shared<RGYFrameDataRtgmcSearchLuma>(searchLumaFrame, RGY_CSP_BIT_DEPTH[cur->csp]));
        // attachSearchLuma有効時はprefilter kernelの出力先が別フレームとなり、pOutはcurの内容同一コピーのまま。
        // pending.refs[2]の共有所有を添付し、後段Analyzeのキャッシュコピーを省略できるようにする。
        pOut->dataList.push_back(std::make_shared<RGYFrameDataRtgmcSourceTwin>(pending.refs[2], pOut->ptr[0]));
    }
    ppOutputFrames[0] = pOut;
    *pOutputFrameNum = 1;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::submitPendingSearchPrefilterFrame(const int currentFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events) {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamRtgmcSearchPrefilter>(m_param);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (!m_prefilter.get()) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build/load RGY_FILTER_RTGMC_SEARCH_PREFILTER_CL (options: %s).\n"),
            char_to_tstring(m_buildOptions).c_str());
        return RGY_ERR_OPENCL_CRUSH;
    }

    PendingSearchPrefilterFrame pending;
    pending.currentFrame = currentFrame;
    pending.refs[0] = resolveCacheFrameShared(currentFrame - 2);
    pending.refs[1] = resolveCacheFrameShared(currentFrame - 1);
    pending.refs[2] = resolveCacheFrameShared(currentFrame);
    pending.refs[3] = resolveCacheFrameShared(currentFrame + 1);
    pending.refs[4] = resolveCacheFrameShared(currentFrame + 2);
    if (!pending.refs[0] || !pending.refs[1] || !pending.refs[2] || !pending.refs[3] || !pending.refs[4] || !pending.refs[2]->frame.ptr[0]) {
        AddMessage(RGY_LOG_ERROR, _T("rtgmc-search-prefilter cache frames are not ready.\n"));
        return RGY_ERR_INVALID_CALL;
    }

    const auto clearLocalPending = [&]() {
        for (auto &plane : pending.scenePlanes) {
            recycleSceneChangeBuffer(std::move(plane.partial), plane.readyEvent);
        }
        pending.scenePlanes.clear();
    };

    const auto prev2 = &pending.refs[0]->frame;
    const auto prev = &pending.refs[1]->frame;
    const auto cur = &pending.refs[2]->frame;
    const auto next = &pending.refs[3]->frame;
    const auto next2 = &pending.refs[4]->frame;
    const bool processChroma = prm->chromaMotion && RGY_CSP_PLANES[cur->csp] > 1;

    const auto planePrev2 = getPlane(prev2, RGY_PLANE_Y);
    const auto planePrev = getPlane(prev, RGY_PLANE_Y);
    const auto planeCur = getPlane(cur, RGY_PLANE_Y);
    const auto planeNext = getPlane(next, RGY_PLANE_Y);
    const auto planeNext2 = getPlane(next2, RGY_PLANE_Y);
    PendingSceneChangePlane lumaScene;
    auto err = submitSceneChangePlane(&lumaScene, currentFrame,
        &planePrev2, &planePrev, &planeCur, &planeNext, &planeNext2,
        RGY_PLANE_Y, _T("Y"), prm->tr0, queue, wait_events);
    if (err != RGY_ERR_NONE) {
        clearLocalPending();
        AddMessage(RGY_LOG_ERROR, _T("failed to submit rtgmc-search-prefilter luma scene change: %s.\n"), get_err_mes(err));
        return err;
    }
    pending.scenePlanes.emplace_back(std::move(lumaScene));

    if (processChroma) {
        for (int iplane = 1; iplane < RGY_CSP_PLANES[cur->csp]; iplane++) {
            const auto planeName = strsprintf(_T("UV plane %d"), iplane);
            const auto planePrev2C = getPlane(prev2, (RGY_PLANE)iplane);
            const auto planePrevC = getPlane(prev, (RGY_PLANE)iplane);
            const auto planeCurC = getPlane(cur, (RGY_PLANE)iplane);
            const auto planeNextC = getPlane(next, (RGY_PLANE)iplane);
            const auto planeNext2C = getPlane(next2, (RGY_PLANE)iplane);
            PendingSceneChangePlane chromaScene;
            err = submitSceneChangePlane(&chromaScene, currentFrame,
                &planePrev2C, &planePrevC, &planeCurC, &planeNextC, &planeNext2C,
                (RGY_PLANE)iplane, planeName.c_str(), prm->tr0, queue, wait_events);
            if (err != RGY_ERR_NONE) {
                clearLocalPending();
                AddMessage(RGY_LOG_ERROR, _T("failed to submit rtgmc-search-prefilter chroma scene change for plane %d: %s.\n"),
                    iplane, get_err_mes(err));
                return err;
            }
            pending.scenePlanes.emplace_back(std::move(chromaScene));
        }
    }

    m_pendingSearchPrefilterFrames.emplace_back(std::move(pending));
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::resolvePendingSearchPrefilterFrame(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, RGYOpenCLEvent *event) {
    if (m_pendingSearchPrefilterFrames.empty()) {
        return RGY_ERR_NONE;
    }

    auto &pending = m_pendingSearchPrefilterFrames.front();
    const char *checkScene = std::getenv("RGY_RTGMC_SEARCH_SCENE_CHECK");
    if (checkScene && checkScene[0] != '0') {
        for (auto &plane : pending.scenePlanes) {
            const auto err = checkSceneChangePlane(&plane, pending.currentFrame, queue);
            if (err != RGY_ERR_NONE) return err;
        }
    }

    // 旧map待機が保証していた入力コピーの完了も、出力コピーのGPU依存へ移す。
    std::vector<RGYOpenCLEvent> inputReadyEvents;
    for (const auto &plane : pending.scenePlanes) {
        if (plane.readyEvent() != nullptr) inputReadyEvents.push_back(plane.readyEvent);
    }
    RGYOpenCLEvent completed;
    auto err = emitPrefilteredFrame(pending, ppOutputFrames, pOutputFrameNum, queue, inputReadyEvents, &completed);
    // flagsは最後の消費まで保持し、次の生成はこのGPUイベントへ依存させる。
    // 途中失敗時も投入済みカーネルが触る可能性があるため、キューのmarkerで保護する。
    const auto retireErr = (err == RGY_ERR_NONE) ? RGY_ERR_NONE : queue.getmarker(completed);
    for (auto &plane : pending.scenePlanes) {
        if (retireErr == RGY_ERR_NONE) recycleSceneChangeBuffer(std::move(plane.partial), completed);
    }
    if (event && err == RGY_ERR_NONE) *event = completed;
    m_pendingSearchPrefilterFrames.pop_front();
    return err;
}

void RGYFilterRtgmcSearchPrefilter::clearPendingSearchPrefilterFrames() {
    for (auto &pending : m_pendingSearchPrefilterFrames) {
        for (auto &plane : pending.scenePlanes) {
            recycleSceneChangeBuffer(std::move(plane.partial), plane.readyEvent);
        }
    }
    m_pendingSearchPrefilterFrames.clear();
    for (auto &planeHist : m_sceneChangeHistory) {
        for (auto &entry : planeHist) {
            entry.currentFrame = -1;
            entry.curPtr = nullptr;
            entry.nextPtr = nullptr;
            entry.next2Ptr = nullptr;
            entry.readyEvent.reset();
        }
    }
}

RGY_ERR RGYFilterRtgmcSearchPrefilter::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    *pOutputFrameNum = 0;
    ppOutputFrames[0] = nullptr;

    if (pInputFrame && pInputFrame->ptr[0]) {
        const auto memcpyKind = getMemcpyKind(pInputFrame->mem_type, m_cacheFrames[0]->frame.mem_type);
        if (memcpyKind != RGYCLMemcpyD2D) {
            AddMessage(RGY_LOG_ERROR, _T("only supported on device memory.\n"));
            return RGY_ERR_UNSUPPORTED;
        }

        m_drainCount = 0;
        RGYOpenCLEvent cacheCopyEvent;
        auto err = pushCacheFrame(pInputFrame, queue, wait_events, &cacheCopyEvent);
        if (err != RGY_ERR_NONE) {
            return err;
        }

        m_inputCount++;
        if (m_inputCount < outputDelay() + 1) {
            return RGY_ERR_NONE;
        }

        const int currentFrame = m_inputCount - outputDelay() - 1;
        std::vector<RGYOpenCLEvent> submitWait;
        if (cacheCopyEvent() != nullptr) {
            submitWait.push_back(cacheCopyEvent);
        }
        err = submitPendingSearchPrefilterFrame(currentFrame, queue, submitWait);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        if (m_pendingSearchPrefilterFrames.size() > 1) {
            return resolvePendingSearchPrefilterFrame(ppOutputFrames, pOutputFrameNum, queue, event);
        }
        return RGY_ERR_NONE;
    }

    if (m_drainCount < drainFrameCount()) {
        const int currentFrame = std::max(0, m_inputCount - drainFrameCount()) + m_drainCount;
        auto err = submitPendingSearchPrefilterFrame(currentFrame, queue, {});
        if (err != RGY_ERR_NONE) {
            return err;
        }
        m_drainCount++;
    }

    if (!m_pendingSearchPrefilterFrames.empty()) {
        return resolvePendingSearchPrefilterFrame(ppOutputFrames, pOutputFrameNum, queue, event);
    }

    return RGY_ERR_NONE;
}

void RGYFilterRtgmcSearchPrefilter::resetTemporalState() {
    clearPendingSearchPrefilterFrames();
    for (auto &owner : m_outputFrameOwners) {
        owner.reset();
    }
    for (auto &info : m_outputFrameInfos) {
        info = RGYFrameInfo();
    }
    m_inputCount = 0;
    m_drainCount = 0;
    m_outputFrameIdx = 0;
}

void RGYFilterRtgmcSearchPrefilter::close() {
    clearPendingSearchPrefilterFrames();
    for (auto &planeHist : m_sceneChangeHistory) {
        for (auto &entry : planeHist) {
            entry.flagsBuf.reset();
        }
    }
    m_outputFrameOwners.clear();
    m_outputFrameInfos.clear();
    if (m_searchLumaDump.is_open()) {
        m_searchLumaDump.close();
    }
    m_searchLumaDumpPath.clear();
    m_searchLumaDumpEnabled = false;
    m_searchLumaDumpHeaderWritten = false;
    m_searchLumaDumpFrameCount = 0;
    m_searchLumaDumpMaxFrames = 0;
    m_prefilter.clear();
    m_buildOptions.clear();
    m_sceneChangeBufferPool.clear();
    for (auto &resources : m_repairPlaneResources) resources.clear();
    if (m_searchLumaPool) {
        m_searchLumaPool->clear();
    }
    for (auto &resources : m_searchRefine1PlaneResources) {
        resources.clear();
    }
    for (auto &resources : m_searchRefine2PlaneResources) {
        resources.clear();
    }
    for (auto &resize : m_searchRefine2ResizeEdgeSoftenedSearch) {
        resize.reset();
    }
    for (auto &frame : m_cacheFrames) {
        frame.reset();
    }
    if (m_cacheFramePool) {
        m_cacheFramePool->clear();
    }
    m_inputCount = 0;
    m_drainCount = 0;
    m_outputFrameIdx = 0;
    m_frameBuf.clear();
}
