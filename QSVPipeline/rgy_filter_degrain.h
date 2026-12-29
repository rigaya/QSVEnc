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

#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rgy_filter_cl.h"
#include "rgy_filter_degrain_mv.h"
#include "rgy_prm.h"

// 動き探索のsgblock版 (1 subgroup = 1 block) の設定。ホスト側とカーネル側で一致させる。
static constexpr int DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE = 64;
static constexpr const char *DEGRAIN_MOTION_SEARCH_SGBLOCK_OPTION_PREFIX = " -D DEGRAIN_MOTION_SEARCH_SGBLOCK=";
static constexpr const char *DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE_OPTION = " -D DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE=";
static constexpr const char *DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG_OPTION = " -D DEGRAIN_MOTION_SEARCH_SGBLOCK_REQD_SG=";

static inline int getDegrainMotionSearchSgblockLocalSize(const std::string &buildOptions) {
    const auto pos = buildOptions.find(DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE_OPTION);
    if (pos == std::string::npos) {
        return DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE;
    }
    const int val = std::atoi(buildOptions.c_str() + pos + std::strlen(DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE_OPTION));
    return (val > 0) ? val : DEGRAIN_MOTION_SEARCH_SGBLOCK_LOCAL_SIZE;
}

// 一時入力viewの所有者。cacheの専用shared_ptrへ移した後はdataListから外し、
// 解析画像や出力へ所有参照を伝搬させない。所有frame自身へ添付すると自己循環する。
class RGYFrameDataDegrainInputRef : public RGYFrameData {
public:
    explicit RGYFrameDataDegrainInputRef(std::shared_ptr<RGYCLFrame> frame) : m_frame(std::move(frame)) {}
    std::shared_ptr<RGYCLFrame> frameRef() const { return m_frame; }
private:
    std::shared_ptr<RGYCLFrame> m_frame;
};

class RGYFilterParamDegrain : public RGYFilterParam {
public:
    VppDegrain degrain;
    bool attachAnalysisData;
    bool zeroCopyCache;
    // 内部呼出側が必要な時間窓に絞る場合のみ指定する。通常のストリームは16枚。
    int inputCacheSize;

    RGYFilterParamDegrain() : degrain(), attachAnalysisData(true), zeroCopyCache(false), inputCacheSize(16) {};
    virtual ~RGYFilterParamDegrain() {};
    virtual tstring print() const override {
        auto str = degrain.print();
        if (!attachAnalysisData && degrain.mode == VppDegrainMode::Analyze) {
            str += _T(", direct-result");
        }
        if (zeroCopyCache) {
            str += _T(", zero-copy-cache");
        }
        return str;
    };
};

class RGYFilterDegrain : public RGYFilter {
public:
    static constexpr int DEGRAIN_CACHE_SIZE = 16;
    static constexpr int SCENE_CHANGE_READBACK_POOL_SIZE = 2;

    RGYFilterDegrain(shared_ptr<RGYOpenCLContext> context);
    virtual ~RGYFilterDegrain();
    virtual RGY_ERR init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) override;
    RGYDegrainAnalyzeResult analyzeResult() const;
    RGYDegrainAnalyzeResultSet analyzeResultSet() const;
    bool setDirectAnalyzeResult(const RGYDegrainAnalyzeResult &result);
    bool setDirectAnalyzeResultSet(const RGYDegrainAnalyzeResultSet &resultSet);
    void clearDirectAnalyzeResult();

    RGY_ERR feedFrameOnly(const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event = nullptr);
    bool outputReady() const;
    RGY_ERR buildCompensateInlineParams(std::array<RGYDegrainCompensateInlineParams, 3> &paramsOut, RGYFrameInfo *outputFrameIdentity,
        RGYOpenCLQueue &queue, bool *processChromaOut = nullptr);
    bool drainReady() const;
    RGY_ERR drainBuildInlineParams(std::array<RGYDegrainCompensateInlineParams, 3> &paramsOut, RGYFrameInfo *outputFrameIdentity,
        RGYOpenCLQueue &queue, bool *processChromaOut = nullptr);

protected:
    virtual RGY_ERR run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) override;
    virtual void close() override;
public:
    virtual void resetTemporalState() override;
protected:

    RGY_ERR checkParam(const std::shared_ptr<RGYFilterParamDegrain> &prm);
    RGY_ERR allocCacheFrames(const RGYFrameInfo &frameInfo, int cacheSize);
    RGY_ERR pushCacheFrame(const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event = nullptr);
    const RGYFrameInfo *cacheFrame(int frame) const;
    RGY_ERR emitSourceFrame(const RGYFrameInfo *pCurrentFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR emitDebugFrame(const RGYFilterDegrainFrameSet &frames, VppDegrainMode mode,
        RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, RGYOpenCLEvent *event);
    RGY_ERR emitCompensateFrame(const RGYFilterDegrainFrameSet &frames, VppDegrainMode mode,
        const RGYDegrainRefDisableArray &disableRefs,
        RGYCLBuf *disableMaskBuf, const RGYOpenCLEvent *disableMaskEvent,
        RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, RGYOpenCLEvent *event);
    RGY_ERR emitDegrainFrame(const RGYFilterDegrainFrameSet &frames,
        const RGYDegrainRefDisableArray &disableRefs,
        RGYCLBuf *disableMaskBuf, const RGYOpenCLEvent *disableMaskEvent,
        RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, RGYOpenCLEvent *event);
    RGY_ERR attachAnalysisData(const RGYFrameInfo *sourceFrame, RGYFrameInfo *outputFrame,
        int currentFrame, RGYOpenCLQueue &queue, const RGYOpenCLEvent &frameCopyEvent, RGYOpenCLEvent *event);
    RGY_ERR createAnalysisSideDataSnapshot(const RGYFrameInfo *frame, int currentFrame,
        const RGYDegrainRefDisableArray &availabilityDisableRefs, RGYOpenCLQueue &queue,
        const std::vector<RGYOpenCLEvent> &wait_events,
        std::shared_ptr<RGYFrameDataDegrain> &frameDataOut);
    RGY_ERR snapshotFallbackAnalysisData(const RGYFilterDegrainProcessFrameSet &frames, int currentFrame, RGYOpenCLQueue &queue);
    void bindSnapshotAnalysisData(const std::shared_ptr<RGYFrameDataDegrain> &frameData, const RGYFrameInfo *frame, RGYOpenCLQueue &queue);
    RGY_ERR prepareAnalysisState(const RGYFilterDegrainFrameSet &frames, int currentFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR prepareFallbackAnalysisState(const RGYFilterDegrainProcessFrameSet &frames, int currentFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR prepareAnalysisStateMotionSearch(int currentFrame, const RGYFrameInfo &planeCur, const std::array<RGYFrameInfo, RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS> &refPlanes,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR runSourceMode(const RGYFilterDegrainFrameSet &frames, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, RGYOpenCLEvent *event);
    RGY_ERR runAnalyzeMode(const RGYFilterDegrainProcessFrameSet &frames, int currentFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR runDebugMode(const RGYFilterDegrainProcessFrameSet &frames, int currentFrame, VppDegrainMode mode, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR runCompensateMode(const RGYFilterDegrainProcessFrameSet &frames, int currentFrame, VppDegrainMode mode, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR runDegrainMode(const RGYFilterDegrainProcessFrameSet &frames, int currentFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR runResolvedFrames(const RGYFilterDegrainProcessFrameSet &frames, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    struct PendingSceneChange {
        std::shared_ptr<RGYFilterParamDegrain> prm;
        RGYFilterDegrainProcessFrameSet frames;
        std::shared_ptr<RGYFrameDataDegrain> frameAnalysisData;
        RGYDegrainAnalyzeResult boundAnalyzeResult;
        RGYDegrainBlockLayout frameAnalysisLayout;
        RGYDegrainBlockLayout layout;
        RGYDegrainRefDisableArray availabilityDisableRefs;
        RGYDegrainRefDisableArray useFlagDisableRefs;
        RGYDegrainRefDisableArray disableRefs;
        uint32_t scaledThSad;
        uint32_t scaledThSCD1;
        uint64_t scaledThSCD2;
        RGYCLBuf *sad;
        RGYCLBuf *readbackSad;
        RGYOpenCLEvent mapEvent;
        bool mapSubmitted;

        PendingSceneChange() :
            prm(),
            frames(),
            frameAnalysisData(),
            boundAnalyzeResult(),
            frameAnalysisLayout(),
            layout(),
            availabilityDisableRefs(),
            useFlagDisableRefs(),
            disableRefs(),
            scaledThSad(0),
            scaledThSCD1(0),
            scaledThSCD2(0),
            sad(nullptr),
            readbackSad(nullptr),
            mapEvent(),
            mapSubmitted(false) {
            availabilityDisableRefs.fill(true);
            useFlagDisableRefs.fill(false);
            disableRefs.fill(true);
        }
    };
    RGY_ERR submitSceneChangeReadback(const std::shared_ptr<RGYFilterParamDegrain> &prm, const RGYFilterDegrainProcessFrameSet &frames,
        RGYOpenCLQueue &queue, PendingSceneChange *pending, bool isolateMappedSad = false);
    RGYCLBuf *acquireSceneChangeReadbackSAD(size_t bytes);
    RGY_ERR resolveSceneChangeReadback(PendingSceneChange &pending, RGYOpenCLQueue &queue, RGYDegrainRefDisableArray *disableRefs);
    RGY_ERR resolvePendingSceneChangeFrame(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, RGYOpenCLEvent *event);
    void applyPendingSceneChangeAnalysisContext(const PendingSceneChange &pending);
    void clearPendingSceneChange();
    RGY_ERR resolveSceneChangeRefs(const std::shared_ptr<RGYFilterParamDegrain> &prm, const RGYFilterDegrainFrameSet &frames, RGYOpenCLQueue &queue,
        RGYDegrainRefDisableArray *disableRefs);
    RGY_ERR prepareSceneChangeMask(const std::shared_ptr<RGYFilterParamDegrain> &prm, const RGYFilterDegrainProcessFrameSet &frames,
        RGYOpenCLQueue &queue, RGYCLBuf **disableMaskBuf, RGYOpenCLEvent *disableMaskEvent);
    RGY_ERR resolveSceneChange(const std::shared_ptr<RGYFilterParamDegrain> &prm, const RGYFilterDegrainFrameSet &frames, RGYOpenCLQueue &queue,
        bool *disableBackward, bool *disableForward);
    RGY_ERR unsupportedModeError(VppDegrainMode mode);
    void loadDebugEnv();
    RGY_ERR buildKernels(const std::shared_ptr<RGYFilterParamDegrain> &prm);
    void requestDegrainMotionSearchProgram(const std::string &normalizedBuildOptions,
        const RGYWorkSize &local, const RGYWorkSize &global, bool specializeSubgroup, const TCHAR *levelName);
    RGYOpenCLProgram *getDegrainMotionSearchProgram(const std::string &normalizedBuildOptions);
    // kernel_degrain_mv_search_sgblockを使う場合の1 work-groupあたりのblock数 (使わない場合は0)。getDegrainMotionSearchProgramの後に呼ぶこと。
    int getDegrainMotionSearchSgblockBlocksPerGroup(const std::string &normalizedBuildOptions) const;
    RGYOpenCLProgram *degrainRenderProgram(RGY_PLANE plane);
    RGY_ERR allocAnalysisBuffers(const std::shared_ptr<RGYFilterParamDegrain> &prm);
    bool modeImplemented(VppDegrainMode mode) const;
    bool modeRequiresAnalysis(VppDegrainMode mode) const;
    bool hasDirectAnalyzeResult() const;
    bool useAnalysisLumaCache() const;
    bool prefetchAnalysisLumaCache() const;
    RGYFilterDegrainFrameSet resolveFrameSet(int currentFrame) const;
    const RGYFrameInfo *resolveAnalysisLumaSourceFrame(int frameIndex) const;
    RGYFilterDegrainFrameSet resolveAnalysisFrameSet(int currentFrame) const;
    RGYFilterDegrainProcessFrameSet resolveFrames(bool hasInput) const;
    RGY_ERR generateAnalysisLumaFrame(int centerFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR ensureAnalysisLumaGenerated(int targetFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    int outputDelay() const;
    int drainFrameCount() const;
    int cacheIndex(int frame) const;
    int analysisCacheIndex(int frame) const;
    void clearFrameAnalysisData();
    bool degrainDebugLogEnabled() const;
    void logAnalyzeBinding(const TCHAR *sourceName, const RGYFrameInfo *frame, const RGYDegrainAnalyzeResult &result);
    void logLocalAnalysis(const TCHAR *sourceName, const RGYFilterDegrainFrameSet &frames);
    void logAnalysisSamples(const TCHAR *sourceName, const RGYFrameInfo *frame, RGYOpenCLQueue &queue);
    void logReferenceGate(const std::shared_ptr<RGYFilterParamDegrain> &prm, const RGYFilterDegrainFrameSet &frames,
        const RGYDegrainRefDisableArray &availabilityDisableRefs, const RGYDegrainRefDisableArray &useFlagDisableRefs,
        const RGYDegrainRefDisableArray &disableRefs,
        const std::array<size_t, RGY_DEGRAIN_MAX_TEMPORAL_DIRECTIONS> *sceneChangeBlockCounts,
        uint32_t scaledThSad, uint32_t scaledThSCD1, uint64_t scaledThSCD2);
    bool degrainApplyTraceEnabled() const;
    void logApplyTrace(const std::shared_ptr<RGYFilterParamDegrain> &prm, const RGYFilterDegrainProcessFrameSet &frames,
        const RGYDegrainRefDisableArray &disableRefs, RGYOpenCLQueue &queue);
    int requestedDelta() const;
    bool validateAnalyzeResultFrame(const RGYDegrainAnalyzeResult &result, const RGYFrameInfo *frame, int currentFrame, const TCHAR *sourceName, bool requireFrameIndex);
    bool bindAnalyzeResult(const RGYDegrainAnalyzeResult &result, const RGYFrameInfo *frame, int currentFrame, const TCHAR *sourceName, bool requireFrameIndex, RGYOpenCLQueue &queue);
    bool bindDirectAnalyzeResult(const RGYFrameInfo *frame, int currentFrame, RGYOpenCLQueue &queue);
    bool bindFrameAnalysisData(const RGYFrameInfo *frame, int currentFrame, RGYOpenCLQueue &queue);
    RGYCLBuf *analysisMV() const;
    RGYCLBuf *analysisSAD() const;
    const RGYDegrainBlockLayout &analysisLayout() const;
    const RGYOpenCLEvent &analysisEvent() const;
    bool analysisSADIncludesChroma(const std::shared_ptr<RGYFilterParamDegrain> &prm) const;
    RGYDegrainRefDisableArray analysisAvailabilityDisableRefs(const RGYFilterDegrainFrameSet &frames) const;

    struct DebugEnv {
        bool applyTrace;
        int applyTraceBlock;
        bool forceDegrainCopy;
        bool pixelTrace;
        int pixelTraceX;
        int pixelTraceY;
        int pixelTraceFrame;

        DebugEnv() :
            applyTrace(false),
            applyTraceBlock(-1),
            forceDegrainCopy(false),
            pixelTrace(false),
            pixelTraceX(0),
            pixelTraceY(0),
            pixelTraceFrame(-1) {
        }
    };

    std::vector<std::unique_ptr<RGYCLFrame>> m_cacheFrames;
    std::array<RGYFrameInfo, DEGRAIN_CACHE_SIZE> m_cacheFrameRefs;
    std::array<std::shared_ptr<RGYCLFrame>, DEGRAIN_CACHE_SIZE> m_cacheFrameOwners;
    std::shared_ptr<RGYCLFrame> m_sourceOutputFrameOwner;
    RGYFrameInfo m_sourceOutputFrameInfo;
    RGYOpenCLProgramAsync m_degrain;
    RGYOpenCLProgramAsync m_degrainChroma;
    std::unordered_map<std::string, RGYOpenCLProgramAsync> m_degrainMotionSearchPrograms;
    std::unordered_map<std::string, std::shared_ptr<std::atomic<int>>> m_degrainMotionSearchSgblockBlocksPerGroup;
    RGYDegrainAnalysisState m_analysis;
    RGYDegrainAnalyzeResultSet m_directAnalyzeResultSet;
    RGYDegrainAnalyzeResult m_boundAnalyzeResult;
    std::shared_ptr<RGYFrameDataDegrain> m_frameAnalysisData;
    std::shared_ptr<RGYFrameDataDegrain> m_lastSnapshotData;
    RGYDegrainBlockLayout m_frameAnalysisLayout;
    std::unique_ptr<PendingSceneChange> m_pendingSceneChange;
    std::shared_ptr<RGYDegrainBufferPool> m_sideDataBufferPool;
    std::array<std::unique_ptr<RGYCLBuf>, SCENE_CHANGE_READBACK_POOL_SIZE> m_sceneChangeReadbackSAD;
    std::unique_ptr<RGYCLBuf> m_sceneChangeCounts;
    std::unique_ptr<RGYCLBuf> m_sceneChangeDisableMask;
    int m_sceneChangeReadbackSADIndex;
    int m_inputCount;
    int m_drainCount;
    bool m_bInterlacedWarn;
    bool m_lastAnalysisUsedSearchLuma;
    bool m_lastAnalysisIncludedChroma;
    bool m_useDegrainChromaProgram;
    DebugEnv m_debugEnv;
};
