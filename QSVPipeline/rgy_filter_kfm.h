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
#ifndef __RGY_FILTER_KFM_H__
#define __RGY_FILTER_KFM_H__

#include <array>
#include <cstdio>
#include <deque>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "rgy_filter_cl.h"
#include "rgy_filter_rtgmc.h"
#include "rgy_filter_kfm_analyze.h"

class RGYFilterRtgmc;
class RGYFilterDegrain;
class RGYCLSharedFramePool;

class RGYFilterParamKfm : public RGYFilterParam {
public:
    VppKfm kfm;
    rgy_rational<int> timebase;

    RGYFilterParamKfm() : kfm(), timebase() {};
    virtual ~RGYFilterParamKfm() {};
    virtual tstring print() const override;
};

class RGYFrameDataKfmSwitch : public RGYFrameData {
public:
    RGYFrameDataKfmSwitch(int n60, int n24, int baseType, int sourceStart, int numSourceFrames, int duration60, int duration120, int pattern, float cost) :
        m_n60(n60),
        m_n24(n24),
        m_baseType(baseType),
        m_sourceStart(sourceStart),
        m_numSourceFrames(numSourceFrames),
        m_duration60(duration60),
        m_duration120(duration120),
        m_pattern(pattern),
        m_cost(cost) {
        m_dataType = RGY_FRAME_DATA_KFM_SWITCH;
    }
    virtual ~RGYFrameDataKfmSwitch() {};

    int n60() const { return m_n60; }
    int n24() const { return m_n24; }
    int baseType() const { return m_baseType; }
    int sourceStart() const { return m_sourceStart; }
    int numSourceFrames() const { return m_numSourceFrames; }
    int duration60() const { return m_duration60; }
    int duration120() const { return m_duration120; }
    int pattern() const { return m_pattern; }
    float cost() const { return m_cost; }

protected:
    int m_n60;
    int m_n24;
    int m_baseType;
    int m_sourceStart;
    int m_numSourceFrames;
    int m_duration60;
    int m_duration120;
    int m_pattern;
    float m_cost;
};

class RGYFilterKfm : public RGYFilter {
public:
    RGYFilterKfm(shared_ptr<RGYOpenCLContext> context);
    virtual ~RGYFilterKfm();

    virtual RGY_ERR init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) override;
    virtual int requiredOutputFrames() const override;

protected:
    struct KfmCachedSource;
    struct KfmCachedDeint60;
    struct KfmCachedUcfNoise;
    struct KfmUcfNoiseDumpRecord;
    struct KfmPendingUcfNoiseResult;
    struct KfmUcfGaussProgram;
    struct KfmPendingVfrOutput;
    enum KfmFrameType {
        KFM_FRAME_60 = 1,
        KFM_FRAME_30 = 2,
        KFM_FRAME_24 = 3,
        KFM_FRAME_UCF = 4,
        KFM_FRAME_RFF_24 = 5,
    };
    enum KfmCleanSuperMode {
        KFM_CLEAN_SUPER_24 = 24,
        KFM_CLEAN_SUPER_30 = 30,
    };
    enum KfmUcf60Flag {
        KFM_UCF60_NONE = 0,
        KFM_UCF60_NR = 1,
        KFM_UCF60_PREV = 2,
        KFM_UCF60_NEXT = 3,
    };
    enum KfmUcf24SelectType {
        KFM_UCF24_SELECT_DEINT24 = 0,
        KFM_UCF24_SELECT_FRAME = 1,
        KFM_UCF24_SELECT_DWEAVE = 2,
    };
    enum KfmUcfLaneType {
        KFM_UCF_LANE_NONE = 0,
        KFM_UCF_LANE_BEFORE = 1,
        KFM_UCF_LANE_AFTER = 2,
    };
    struct KfmUcf60Selection {
        KfmUcfLaneType lane;
        int n60;

        KfmUcf60Selection() : lane(KFM_UCF_LANE_NONE), n60(-1) {};
    };
    struct KfmUcf24Selection {
        KfmUcf24SelectType type;
        KfmUcfLaneType lane;
        int n60;
        const RGYFrameInfo *frame;

        KfmUcf24Selection() : type(KFM_UCF24_SELECT_DEINT24), lane(KFM_UCF_LANE_NONE), n60(-1), frame(nullptr) {};
    };
    struct KfmMainIntermediateGroup {
        int sourceIndex;
        uint64_t generation;
        std::vector<RGYFilterRtgmc::RtgmcCapturedIntermediate> intermediates;

        KfmMainIntermediateGroup() : sourceIndex(-1), generation(0), intermediates() {};
    };
    struct KfmSwitchTiming {
        int start60;
        int start120;
        int sourceIndex;
        int frame24Index;
        int baseType;
        int sourceStart;
        int numSourceFrames;
        int duration60;
        int duration120;
        bool isFrame24;
        bool isFrame60;

        KfmSwitchTiming() : start60(0), start120(0), sourceIndex(0), frame24Index(-1), baseType(KFM_FRAME_60), sourceStart(0), numSourceFrames(1), duration60(1), duration120(2), isFrame24(false), isFrame60(false) {};
    };
    struct KfmRffDirectOutput {
        KfmSwitchTiming timing;
        int sourceIndex;
        int64_t inputPts;
        int64_t inputDuration;
        int64_t outputPts;
        int64_t outputDuration;
        int64_t anchorOutputPts;
        int64_t runIndex;
        RGY_FRAME_FLAGS inputFlags;

        KfmRffDirectOutput() : timing(), sourceIndex(-1), inputPts(-1), inputDuration(0), outputPts(0), outputDuration(0), anchorOutputPts(0), runIndex(0), inputFlags(RGY_FRAME_FLAG_NONE) {};
    };
    struct KfmContainsCombeReadback {
        bool submitted;
        RGYCLBuf *countBuf;
        RGYOpenCLEvent *unmapEvent;

        KfmContainsCombeReadback() : submitted(false), countBuf(nullptr), unmapEvent(nullptr) {};
    };
    struct KfmMaskPrefetchSlot {
        std::unique_ptr<RGYCLBuf> countBuf;
        RGYOpenCLEvent countUnmapEvent;
        std::unique_ptr<RGYCLFrame> switchFlagFrame;
        std::unique_ptr<RGYCLFrame> containsCombeFrame;
    };
    struct KfmMaskPrefetchEntry {
        KfmCleanSuperMode mode;
        int frameIndex;
        bool resolved;
        cl_uint count;
        RGYOpenCLEvent maskEvent;
        KfmContainsCombeReadback readback;
        std::unique_ptr<KfmMaskPrefetchSlot> slot;

        KfmMaskPrefetchEntry() : mode(KFM_CLEAN_SUPER_24), frameIndex(-1), resolved(false), count(0), maskEvent(), readback(), slot() {};
    };
    struct KfmCachedDeint60 {
        int n60;
        int inputFrameId;
        int64_t timestamp;
        int64_t duration;
        std::shared_ptr<RGYCLFrame> frame;
        RGYOpenCLEvent event;

        KfmCachedDeint60() : n60(-1), inputFrameId(-1), timestamp(0), duration(0), frame(), event() {};
    };
    class KfmRtgmcLane {
    public:
        KfmRtgmcLane();
        void init(RGYFilterKfm *owner, RGYFilterRtgmc *rtgmc, const char *stage, const TCHAR *cacheLabel, bool dumpStaticFlag);
        void clear();
        void reset();
        RGY_ERR feed(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, int *cachedFrames = nullptr);
        RGY_ERR drain(RGYOpenCLQueue &queue, int maxDrainIterations, int *cachedFrames = nullptr);
        RGY_ERR drainTo(int n60end, RGYOpenCLQueue &queue);
        RGY_ERR ensureRange(int n60begin, int n60end, RGYOpenCLQueue &queue);
        RGY_ERR feedHot(RGYOpenCLQueue &queue);
        RGY_ERR feedIntermediatesOnly(int sourceBegin, int sourceEnd, RGYOpenCLQueue &queue);
        RGY_ERR cacheFrame(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
        const KfmCachedDeint60 *find(int n60, std::vector<RGYOpenCLEvent> *wait_events) const;
        void trim(int n60floor, size_t cacheLimit);
        int requiredPrimingSourceFrames() const;
        void rewindIfIntermediateChanged(int sourceIndex, uint64_t generation);
        std::deque<KfmCachedDeint60>& cache() { return m_cache; }
        const std::deque<KfmCachedDeint60>& cache() const { return m_cache; }
        RGYOpenCLEvent& cacheCopyEvent() { return m_cacheCopyEvent; }
        int submittedFrames() const { return m_submittedFrames; }
        int64_t feedCount() const { return m_feedCount; }
        const std::array<int64_t, 5>& resetCounts() const { return m_resetCounts; }
    private:
        static constexpr int HOT_KEEP_SOURCE_FRAMES = 5;
        RGYFilterKfm *m_owner;
        RGYFilterRtgmc *m_rtgmc;
        const char *m_stage;
        const TCHAR *m_cacheLabel;
        bool m_dumpStaticFlag;
        std::deque<KfmCachedDeint60> m_cache;
        std::deque<std::pair<int, uint64_t>> m_intermediateGenerations;
        int m_submittedFrames;
        int m_nextFeedSourceIndex;
        int m_nextOutputN60;
        int m_hotUntilSourceIndex;
        int m_cacheFloorN60;
        int64_t m_feedCount;
        std::array<int64_t, 5> m_resetCounts; // 0:cold 1:rewind 2:feedPastRequest 3:farJump 4:nextFeedTrimmed
        RGYOpenCLEvent m_cacheCopyEvent;
        bool sharedDeint60AnalysisLane() const;
        void markIntermediateGeneration(int sourceIndex, uint64_t generation);
    };

    virtual RGY_ERR run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) override;
    virtual void close() override;

    RGY_ERR loadPrograms(const RGYFilterParamKfm& prm);
    RGY_ERR initRtgmc(const std::shared_ptr<RGYFilterParamKfm>& prm, std::unique_ptr<RGYFilterRtgmc>& rtgmc, bool updateOutputParam, int useFlag = 0, bool sharedAnalysisMode = false);
    RGY_ERR initNrFilter(const std::shared_ptr<RGYFilterParamKfm>& prm);
    RGY_ERR initAnalyzer(const RGYFilterParamKfm& prm);
    RGY_ERR padSourceFrame(RGYFrameInfo *pPaddedFrame, const RGYFrameInfo *pSourceFrame,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event, bool sourceInPaddedFrame = false);
    RGY_ERR cacheSourceFrame(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR runDeint60Branch(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, int *cachedFrames = nullptr);
    RGY_ERR drainDeint60Branch(RGYOpenCLQueue &queue, int *cachedFrames = nullptr);
    RGY_ERR runUcfRtgmcBranches(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR runUcfRtgmcBranch(KfmRtgmcLane& lane, const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR drainUcfRtgmcBranch(KfmRtgmcLane& lane, RGYOpenCLQueue &queue);
    RGY_ERR processMainRtgmcOutputs(const RGYFilterParamKfm& prm, RGYFrameInfo **rtgmcOutFrames, int rtgmcOutNum, bool drain,
        RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR drainMainRtgmcBranch(const RGYFilterParamKfm& prm, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, RGYOpenCLEvent *event);
    size_t sourceCacheLimit() const;
    size_t deint60CacheLimit() const;
    int sourceCacheTrimFloor() const;
    int deint60CacheTrimFloor() const;
    bool lazyDeint60Enabled(const RGYFilterParamKfm& prm) const;
    const RGYFrameInfo *findDeint60Frame(int n60, std::vector<RGYOpenCLEvent> *wait_events) const;
    const KfmCachedSource *findSourceByFrame(const RGYFrameInfo *frame) const;
    const RGYFrameInfo *findSourceFrame(const RGYFrameInfo *frame, std::vector<RGYOpenCLEvent> *wait_events);
    const KfmCachedSource *findSourceByIndex(int sourceIndex) const;
    const KfmCachedSource *findSourceByIndexExact(int sourceIndex) const;
    bool isRffProgressiveCandidate(const KfmCachedSource *source) const;
    bool isRffProgressiveSource(int sourceIndex, bool drain) const;
    bool isRffTimestampContinuous(const KfmCachedSource *prev, const KfmCachedSource *current) const;
    int64_t rffInputDuration(RGY_FRAME_FLAGS flags) const;
    int64_t rffFieldOffset(int64_t fieldIndex) const;
    int64_t rffFilmOffset(int64_t frameIndex) const;
    int64_t p24SlotAtInputPts(int64_t inputPts) const;
    void resetRffTiming();
    RGY_ERR planRffDirect24(KfmRffDirectOutput& direct, int sourceIndex, int start60, int64_t nextOutputPts, bool useInputTimestamp) const;
    RGY_ERR applyRffDirect24Properties(RGYFrameInfo *output, const KfmRffDirectOutput& direct) const;
    RGY_ERR prepareRffDirect24(KfmRffDirectOutput& direct, RGYFrameInfo *output, int sourceIndex, int start60, int64_t nextOutputPts, bool useInputTimestamp,
        RGYOpenCLQueue& queue, const std::vector<RGYOpenCLEvent>& waitEvents, RGYOpenCLEvent *event);
    void commitRffDirect24(const KfmRffDirectOutput& direct, int64_t nextOutputPts);
    const KfmCachedDeint60 *findCachedDeint60Frame(const KfmRtgmcLane& lane, int n60, std::vector<RGYOpenCLEvent> *wait_events) const;
    const KfmUcfNoiseDumpRecord *findUcfNoiseResult(int sourceIndex) const;
    RGY_ERR runUcfNoiseAnalysisFromSource(const RGYFrameInfo *frame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR ensureUcfRtgmcRange(KfmUcfLaneType laneType, int n60begin, int n60end, RGYOpenCLQueue &queue);
    void captureDeint60Intermediates();
    bool hasDeint60Intermediate(int sourceIndex, uint64_t *generation = nullptr) const;
    bool hasDeint60Intermediates(int sourceBegin, int sourceEnd) const;
    RGY_ERR ensureDeint60IntermediateForSource(int sourceIndex, RGYOpenCLQueue &queue);
    bool pushDeint60Intermediates(RGYFilterRtgmc *rtgmc, int sourceIndex, uint64_t *generation = nullptr);
    void purgeDeint60Intermediates(int sourceBegin, int sourceEnd);
    void trimDeint60Intermediates();
    RGY_ERR submitFMCounts(int cycle, bool drain, RGYOpenCLQueue &queue);
    RGY_ERR readbackFMCounts(std::array<RGYKFM::FMCount, 18>& counts, int cycle, bool drain, RGYOpenCLQueue &queue);
    RGY_ERR analyzeAvailableSource(bool drain, RGYOpenCLQueue &queue);
    void finalizeAnalyzerResults(VppKfmTiming timing);
    std::vector<RGYKFM::KFMResult> analyzerResultsSnapshot(bool mark60p) const;
    void appendAnalyzerResults(size_t resultCount, bool dump, bool mark60p);
    void logKfmProfileStats();
    bool deriveSwitchTimingAt(KfmSwitchTiming& timing, int n60, int total60) const;
    bool deriveSwitchTimingAtWithSingleFrames(KfmSwitchTiming& timing, int n60, int total60, const std::set<int>& singleFrames) const;
    bool deriveTelecine24TimingAt(KfmSwitchTiming& timing, int n60, int total60, bool afterRff) const;
    int64_t sourceFrameDuration(const KfmCachedSource *source) const;
    void markSwitchSingleFrameN60Range(int start60, int duration60);
    void applyCombedSingleFrameDuration(KfmSwitchTiming& timing);
    int telecine24PatchN60(int frame24Index) const;
    bool switchSingleFrameDurationEnabled() const;
    void trimSwitchSingleFrames();
    void appendSwitchTimingDump(int end60);
    void writeSwitchTimingDump();
    void writeTelecine24DurationDump();
    void writeFMCountDump(const std::array<RGYKFM::FMCount, 18>& counts, int cycle);
    void writeAnalyzerResult(const RGYKFM::KFMResult& result, bool dump);
    void writeAnalyzerResultsFinal(size_t resultCount, bool mark60p);
    void writeFrameTimecode(const RGYFrameInfo *frame);
    void writeFrameInfoDump(const char *stage, const RGYFrameInfo *frame, const RGYKFM::KFMResult *result = nullptr);
    void writeContainsCombeDump(const char *stage, const KfmSwitchTiming& timing, cl_uint containsCombeCount, bool durationApplied, const RGYKFM::KFMResult *result);
    void attachSwitchFrameData(RGYFrameInfo *frame, const KfmSwitchTiming& timing, const RGYKFM::KFMResult *result) const;
    void initStageDumpConfig(const RGYFilterParamKfm& prm);
    bool stageDumpRequested(int frame24Index) const;
    RGY_ERR dumpStageFrame(const char *stage, const RGYFrameInfo *frame, int frame24Index,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR copyUcfFrame(const RGYFilterParamKfm& prm, RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR createUcfGaussProgram(KfmUcfGaussProgram& program, int sourceSize, double cropSize, int targetSize, double p, bool transposeCoeff = false);
    RGY_ERR prepareUcfNoiseFieldCropFrame(RGYFrameInfo **ppFieldFrame, int sourceIndex, int parity, const RGYFrameInfo *pInputFrame,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR runUcfNoisePreprocessFromSource(const RGYFrameInfo *pInputFrame, int fieldIndex, int parity,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR runUcfNoisePreprocessBothFromSource(const RGYFrameInfo *pInputFrame, int sourceIndex,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, bool *handled);
    RGY_ERR prepareUcfNoiseGaussFrame(RGYFrameInfo **ppGaussFrame, int parity, const RGYFrameInfo *pInputFrame,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR runUcfNoiseLimitStage(const RGYFilterParamKfm& prm, const RGYFrameInfo *pSrcFrame, const RGYFrameInfo *pNoiseFrame,
        int fieldIndex, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    RGY_ERR analyzeUcfNoiseDebug(RGYOpenCLQueue &queue);
    RGY_ERR submitUcfNoiseResult(const KfmCachedUcfNoise& noise0, const KfmCachedUcfNoise& noise1, const KfmCachedUcfNoise& noise2,
        const KfmCachedSource& source0, const KfmCachedSource& source1, RGYOpenCLQueue &queue);
    RGY_ERR submitUcfNoiseResultFused(const KfmCachedUcfNoise& noise0, const KfmCachedUcfNoise& noise1, const KfmCachedUcfNoise& noise2,
        const KfmCachedSource& source0, const KfmCachedSource& source1, KfmPendingUcfNoiseResult&& pending, RGYOpenCLQueue &queue);
    RGY_ERR resolveUcfNoiseResult(KfmPendingUcfNoiseResult& pending, RGYOpenCLQueue &queue);
    RGY_ERR resolveUcfNoiseResults(int sourceIndex, RGYOpenCLQueue &queue);
    RGY_ERR resolveAllUcfNoiseResults(RGYOpenCLQueue &queue);
    RGY_ERR clearPendingFMCounts();
    std::unique_ptr<RGYCLBuf> acquireFMCountBuf(size_t requiredBytes);
    void releaseFMCountBuf(std::unique_ptr<RGYCLBuf>&& buf);
    std::unique_ptr<RGYCLBuf> acquireUcfNoiseResultBuf(size_t requiredBytes, cl_mem_flags flags = CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR);
    void releaseUcfNoiseResultBuf(std::unique_ptr<RGYCLBuf>&& buf);
    void pushUcfNoiseResultDump(int sourceIndex, const RGYKFM::NoiseResult (&results)[2], const RGYKFM::UCFNoiseMeta& meta);
    void writeUcfNoiseResultDump(const KfmUcfNoiseDumpRecord& record, const KfmUcfNoiseDumpRecord *nextRecord);
    void flushUcfNoiseResultDump();
    const RGYFrameInfo *selectUcfDecomb30Frame(int sourceIndex, const RGYFrameInfo *deint30, std::vector<RGYOpenCLEvent> *wait_events) const;
    KfmUcf24Selection planUcfDecomb30Frame(int sourceIndex) const;
    bool getUcf60FieldDiff(int nstart, double (&diff)[4]) const;
    KfmUcf60Flag calcUcf60Flag(int n60) const;
    KfmUcf60Selection planUcfDecomb60Frame(int n60) const;
    const KfmCachedDeint60 *selectUcfDecomb60Entry(int n60, const KfmCachedDeint60 *deint60, std::vector<RGYOpenCLEvent> *wait_events) const;
    const RGYFrameInfo *selectUcfDecomb60Frame(int n60, const RGYFrameInfo *deint60, std::vector<RGYOpenCLEvent> *wait_events) const;
    KfmUcf24Selection planUcfDecomb24Frame(const RGYKFM::Frame24Info& frameInfo) const;
    KfmUcf24Selection selectUcfDecomb24Frame(const RGYKFM::Frame24Info& frameInfo, const RGYFrameInfo *deint24, std::vector<RGYOpenCLEvent> *wait_events) const;
    RGY_ERR runNrFilter(RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrame,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR emitOutputFrame(RGYFrameInfo *pFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, const RGYOpenCLEvent &frameEvent, RGYOpenCLEvent *event, RGYFrameInfo *reservedOutputFrame = nullptr);
    RGY_ERR queueVfrOutputFrame(const RGYFrameInfo *pFrame, RGYOpenCLQueue &queue, const RGYOpenCLEvent &frameEvent);
    RGY_ERR emitPendingVfrOutput(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, RGYOpenCLEvent *event);
    RGY_ERR emitPendingVfrOutputs(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, RGYOpenCLEvent *event, int keepFrames);
    RGY_ERR drainNrFilter(RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
        RGYOpenCLQueue &queue, RGYOpenCLEvent *event);
    void invalidateStaticFlagCache();
    RGY_ERR clearStaticFlag(RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event = nullptr);
    RGY_ERR analyzeStaticFlag(int sourceIndex, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR mergeStatic(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint60Frame, const RGYFrameInfo *pSourceFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR renderTelecine24(RGYFrameInfo *pOutputFrame, int frame24Index, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR renderTelecine24AndRemoveCombe(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pTelecineSuperFrame, int frame24Index, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event, bool *usedFused);
    RGY_ERR renderDoubleWeaveFrame(RGYFrameInfo *pOutputFrame, int firstField, int fieldCount, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR renderCleanSuperFields(RGYFrameInfo *pOutputFrame, int firstSuperField, int lastSuperField, int propSourceIndex, int outputFrameId, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR renderTelecineSuper24(RGYFrameInfo *pOutputFrame, int frame24Index, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR renderSuper30(RGYFrameInfo *pOutputFrame, int frame30Index, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR getCachedCleanSuper(KfmCleanSuperMode mode, int frameIndex, RGYFrameInfo *pFallbackFrame, RGYFrameInfo **ppOutputFrame,
        bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR removeCombeFields(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeintFrame, const RGYFrameInfo *pTelecineSuperFrame,
        int firstField, int fieldCount, int stageFrameIndex, const char *stageName, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR removeCombe24(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pDeint24Frame, const RGYFrameInfo *pTelecineSuperFrame, int frame24Index, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR ensureMaskBranchFrames(RGYFrameInfo **ppSwitchFlagFrame, RGYFrameInfo **ppContainsCombeFrame, RGYFrameInfo **ppCombeMaskFrame, const RGYFrameInfo *pTelecineSuperFrame, const TCHAR *stageLabel);
    RGY_ERR renderMaskBranch(RGYFrameInfo *pSwitchFlagFrame, RGYFrameInfo *pContainsCombeFrame, RGYFrameInfo *pCombeMaskFrame, const RGYFrameInfo *pTelecineSuperPrevFrame, const RGYFrameInfo *pTelecineSuperFrame, const RGYFrameInfo *pTelecineSuperNextFrame, const char *switchFlagStage, const char *containsCombeStage, const char *combeMaskStage, bool generateCombeMask, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event, KfmContainsCombeReadback *containsCombeReadback = nullptr);
    RGY_ERR renderCombeMask(RGYFrameInfo *pCombeMaskFrame, const RGYFrameInfo *pSwitchFlagFrame, const RGYFrameInfo *pTelecineSuperFrame, const char *combeMaskStage, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    RGY_ERR resolveContainsCombeCount(KfmContainsCombeReadback& readback, cl_uint *containsCombeCount, RGYOpenCLQueue &queue);
    KfmMaskPrefetchEntry *findMaskPrefetchEntry(KfmCleanSuperMode mode, int frameIndex);
    RGY_ERR prefetchContainsCombeMasks(int availableN60, bool drain, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events);
    void clearMaskPrefetchQueue(RGYOpenCLQueue *queue);
    RGY_ERR patchCombe(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pBaseFrame, const RGYFrameInfo *pPatchFrame, const RGYFrameInfo *pMaskFrame, int frameIndex, const char *stageName, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event);
    int telecine24FrameCount(bool drain) const;
    std::shared_ptr<RGYCLFrame> acquireKfmFrame(const RGYFrameInfo& info, const TCHAR *label, cl_mem_flags flags = CL_MEM_READ_WRITE);
    struct KfmSourceSlot;
    std::shared_ptr<KfmSourceSlot> acquireKfmSourceSlot(const RGYFrameInfo& sourceInfo, cl_mem_flags flags);
    void retireKfmSourceSlot(std::shared_ptr<KfmSourceSlot>&& slot, RGYOpenCLQueue &queue);
    void collectRetiredKfmSourceSlots();
    void trimFreeKfmSourceSlots();
    void clearKfmSourceSlotPool(bool wait);
    void trimSourceCache(RGYOpenCLQueue &queue);
    void trimDeint60Cache(std::deque<KfmCachedDeint60>& cache);
    RGY_ERR allocWorkFrameBuf(const RGYFrameInfo& frame, int frames);
    RGYFrameInfo *nextOutputFrame();
    RGYFrameInfo *nextWorkFrame();

    struct KfmSourceSlot {
        std::shared_ptr<RGYCLFrame> paddedFrame;
        std::shared_ptr<RGYCLFrame> sourceFrame;
        RGYOpenCLEvent readyEvent;
        std::shared_ptr<RGYCLBuf> clean;
        int cleanOffset = 0; // uchar4単位
        RGYOpenCLEvent cleanReady;
        cl_mem_flags flags;

        KfmSourceSlot() : paddedFrame(), sourceFrame(), readyEvent(), flags(0) {};
    };

    struct KfmCachedSource {
        int sourceIndex;
        int inputFrameId;
        int64_t timestamp;
        std::shared_ptr<KfmSourceSlot> slot;
        std::shared_ptr<RGYCLFrame> frame;
        std::shared_ptr<RGYCLFrame> paddedFrame;
        RGYOpenCLEvent event;
        RGYOpenCLEvent paddedEvent;

        KfmCachedSource() : sourceIndex(-1), inputFrameId(-1), timestamp(0), slot(), frame(), paddedFrame(), event(), paddedEvent() {};
    };

    struct KfmCachedUcfNoise {
        int fieldIndex;
        int inputFrameId;
        int64_t timestamp;
        std::shared_ptr<RGYCLFrame> frame;
        RGYOpenCLEvent event;

        KfmCachedUcfNoise() : fieldIndex(-1), inputFrameId(-1), timestamp(0), frame(), event() {};
    };

    struct KfmUcfNoiseDumpRecord {
        int sourceIndex;
        RGYKFM::NoiseResult results[2];
        RGYKFM::UCFNoiseMeta meta;
        bool valid;

        KfmUcfNoiseDumpRecord() : sourceIndex(-1), results(), meta(), valid(false) {};
    };

    struct KfmUcfNoiseResultBatch {
        static constexpr int CAPACITY = 64;
        std::unique_ptr<RGYCLBuf> resultBuf;
        int count;
        RGYOpenCLEvent zeroEvent;
        RGYOpenCLEvent lastReduceEvent;
        std::vector<RGYKFM::NoiseResult> hostResults;
        bool resolved;

        KfmUcfNoiseResultBatch() : resultBuf(), count(0), zeroEvent(), lastReduceEvent(), hostResults(), resolved(false) {};
    };

    struct KfmPendingUcfNoiseResult {
        struct Segment {
            int offset;
            int count;
            int plane;
        };
        int sourceIndex;
        std::unique_ptr<RGYCLBuf> resultBuf;
        std::unique_ptr<RGYCLBuf> partialBuf;
        std::vector<Segment> segments;
        RGYKFM::UCFNoiseMeta meta;
        std::unique_ptr<RGYKFM::NoiseResult[]> hostResults;
        RGYOpenCLEvent readEvent;
        std::shared_ptr<KfmUcfNoiseResultBatch> batch;
        int batchSlot;

        KfmPendingUcfNoiseResult() : sourceIndex(-1), resultBuf(), partialBuf(), segments(), meta(), hostResults(), readEvent(), batch(), batchSlot(-1) {};
    };

    struct KfmUcfGaussProgram {
        int sourceSize;
        int targetSize;
        int filterSize;
        std::unique_ptr<RGYCLBuf> offset;
        std::unique_ptr<RGYCLBuf> coeff;
        std::unique_ptr<RGYCLBuf> coeffVec4;

        KfmUcfGaussProgram() : sourceSize(0), targetSize(0), filterSize(0), offset(), coeff(), coeffVec4() {};
    };

    struct KfmPendingFMCount {
        int cycle;
        int countParity;
        bool completeWindow;
        bool reusePrevious;
        std::array<int, 6> tailSourceIndices;
        std::unique_ptr<RGYCLBuf> countBuf;
        std::vector<RGYOpenCLEvent> waitEvents;

        KfmPendingFMCount() : cycle(-1), countParity(0), completeWindow(false), reusePrevious(false), tailSourceIndices(), countBuf(), waitEvents() {};
    };

    struct KfmOutputSharedSlot {
        std::shared_ptr<RGYCLFrame> owner;
        RGYFrameInfo info;

        KfmOutputSharedSlot() : owner(), info() {};
    };

    struct KfmPendingVfrOutput {
        std::shared_ptr<RGYCLFrame> frame;
        RGYOpenCLEvent event;
        int outputFrameIndex;
        bool useSharedSlot;

        KfmPendingVfrOutput() : frame(), event(), outputFrameIndex(-1), useSharedSlot(false) {};
    };

    struct KfmCleanSuperCacheKey {
        KfmCleanSuperMode mode;
        int frameIndex;
        int firstField;
        int lastField;
        int propSourceIndex;
        int width;
        int height;
        RGY_CSP csp;

        KfmCleanSuperCacheKey() : mode(KFM_CLEAN_SUPER_24), frameIndex(-1), firstField(-1), lastField(-1), propSourceIndex(-1), width(0), height(0), csp(RGY_CSP_NA) {};
        bool operator==(const KfmCleanSuperCacheKey& other) const {
            return mode == other.mode && frameIndex == other.frameIndex
                && firstField == other.firstField && lastField == other.lastField
                && propSourceIndex == other.propSourceIndex
                && width == other.width && height == other.height && csp == other.csp;
        }
    };

    struct KfmCleanSuperCacheEntry {
        KfmCleanSuperCacheKey key;
        std::shared_ptr<RGYCLFrame> frame;
        RGYOpenCLEvent readyEvent;
        uint64_t lastUsed;

        KfmCleanSuperCacheEntry() : key(), frame(), readyEvent(), lastUsed(0) {};
    };

    struct KfmVfrRunStats {
        int64_t inputCalls;
        int64_t drainCalls;
        int64_t inputZeroOut;
        int64_t inputSingleOut;
        int64_t inputMultiOut;
        int64_t drainZeroOut;
        int64_t drainSingleOut;
        int64_t drainMultiOut;
        int maxInputOut;
        int maxDrainOut;
        int maxPendingOutputs;
        int maxOutputLag60;
        int maxSourceFrames;
        int maxSourceCacheSize;
        int maxAnalyzerResults;
        int maxTimingCount;
        int64_t noTimingBreaks;
        int64_t tailHoldBreaks;
        int64_t moreData24RenderBreaks;
        int64_t moreData24SuperBreaks;
        int64_t moreData24NextSuperBreaks;
        int64_t frontier24Breaks;
        int64_t moreData24PatchDeintBreaks;
        int64_t moreData60EnsureBreaks;
        int64_t missingDeint60Breaks;
        int64_t sourceMissing30Breaks;
        int64_t moreData30PatchDeintBreaks;
        int64_t missing30PatchDeintBreaks;
        int64_t sourceMissingFallbackBreaks;
        int64_t zeroOutNoPendingCalls;

        KfmVfrRunStats() :
            inputCalls(0), drainCalls(0),
            inputZeroOut(0), inputSingleOut(0), inputMultiOut(0),
            drainZeroOut(0), drainSingleOut(0), drainMultiOut(0),
            maxInputOut(0), maxDrainOut(0), maxPendingOutputs(0), maxOutputLag60(0),
            maxSourceFrames(0), maxSourceCacheSize(0), maxAnalyzerResults(0), maxTimingCount(0),
            noTimingBreaks(0), tailHoldBreaks(0),
            moreData24RenderBreaks(0), moreData24SuperBreaks(0), moreData24NextSuperBreaks(0), frontier24Breaks(0),
            moreData24PatchDeintBreaks(0), moreData60EnsureBreaks(0), missingDeint60Breaks(0),
            sourceMissing30Breaks(0), moreData30PatchDeintBreaks(0), missing30PatchDeintBreaks(0),
            sourceMissingFallbackBreaks(0), zeroOutNoPendingCalls(0) {};
    };
    struct KfmProfileCounter {
        int64_t calls;
        int64_t totalNs;
        int64_t maxNs;
        int maxItems;

        KfmProfileCounter() : calls(0), totalNs(0), maxNs(0), maxItems(0) {};
        void add(int64_t elapsedNs, int items = 0) {
            calls++;
            totalNs += elapsedNs;
            if (elapsedNs > maxNs) {
                maxNs = elapsedNs;
                maxItems = items;
            }
        }
    };
    struct KfmProfileStats {
        bool enabled;
        KfmProfileCounter submitFMCounts;
        KfmProfileCounter readbackFMCounts;
        KfmProfileCounter analyzeCpu;
        KfmProfileCounter analyzerTrailing;
        KfmProfileCounter appendAnalyzer;
        KfmProfileCounter snapshotCopy;
        KfmProfileCounter snapshotMark60p;
        KfmProfileCounter appendWrite;
        KfmProfileCounter writeFinal;
        KfmProfileCounter deriveTimings;
        KfmProfileCounter emitPending;
        KfmProfileCounter vfrScheduler;
        KfmProfileCounter containsCombeWait;
        KfmProfileCounter nrMaskWait;
        int64_t cleanSuperCacheHits;
        int64_t cleanSuperCacheMisses;
        int64_t cleanSuperCacheAvoidedFields;
        int64_t fullCombeMaskGenerated;
        int64_t fullCombeMaskAvoided;

        KfmProfileStats() : enabled(false), cleanSuperCacheHits(0), cleanSuperCacheMisses(0), cleanSuperCacheAvoidedFields(0), fullCombeMaskGenerated(0), fullCombeMaskAvoided(0) {};
    };

    std::array<RGYOpenCLProgramAsync, 7> m_programs;
    bool m_analyzeIntelSg16 = false;
    bool m_analyzeIntelSg16Fused420 = false;
    std::shared_ptr<const int> m_analyzeAmdSg;
    std::unique_ptr<RGYFilterRtgmc> m_rtgmc;
    std::unique_ptr<RGYFilterRtgmc> m_deint60Rtgmc;
    std::unique_ptr<RGYFilterRtgmc> m_before60Rtgmc;
    std::unique_ptr<RGYFilterRtgmc> m_after60Rtgmc;
    std::unique_ptr<RGYFilterDegrain> m_nrFilter;
    struct KfmNrCacheEntry {
        int index = -1;
        std::shared_ptr<RGYCLFrame> frame;
        RGYOpenCLEvent event;
    };
    struct KfmNrResult {
        int index = -1;
        // 枝Degrainが所有する最終出力。次の同枝filter/reset前にkeyを無効化する。
        RGYFrameInfo *frame = nullptr;
        RGYOpenCLEvent event;
    };
    struct KfmBranchNrStats {
        int64_t baseDraws = 0, neighborDraws = 0, baseHits = 0, resultHits = 0, nrFrames = 0;
        int64_t baseAllocations = 0, baseReuses = 0;
        int64_t rffBaseDraws = 0;
        int64_t continuousFeeds = 0, nrResets = 0;
        size_t maxSource = 0;
        size_t maxSingleLive = 0, maxSinglePlan = 0;
    };
    std::array<std::unique_ptr<RGYFilterDegrain>, 2> m_nrBranches;
    std::array<int, 2> m_nrRunLastIndex = { -1, -1 };
    std::array<std::deque<KfmNrCacheEntry>, 2> m_nrBaseCache;
    std::array<std::vector<std::shared_ptr<RGYCLFrame>>, 2> m_nrBasePool;
    std::array<KfmNrResult, 2> m_nrResults;
    std::array<std::unique_ptr<RGYCLFrame>, 1> m_nrBaseWork;
    std::array<std::unique_ptr<RGYCLFrame>, 3> m_nrSuperWork;
    KfmBranchNrStats m_branchNrStats;
    struct KfmNrMaskCount {
        int index;
        cl_uint count;
    };
    std::array<std::deque<KfmNrMaskCount>, 2> m_nrMaskCounts;
    struct KfmNrFilmImage {
        int baseType;
        int index;
        int lastSource;
    };
    struct KfmNrFilmCursor {
        int n60 = 0;
        int64_t slot = 0;
        int lastRffSource = -1;
        int lastBaseType = KFM_FRAME_60;
        bool complete = false;
        std::set<int> singleFrames;
    };
    std::deque<KfmNrFilmImage> m_nrFilmImages;
    std::unordered_map<int, int> m_nrFilmNormalKeys;
    std::unordered_map<int, int> m_nrFilmRffKeys;
    int m_nrFilmOffset = 0;
    int m_nrFilmRetiredNormal = -1;
    int m_nrFilmRetiredRff = -1;
    int m_nrFilmLastNormal = -1;
    int64_t m_nrFilmNormalCount = 0;
    int64_t m_nrFilmRffCount = 0;
    size_t m_nrFilmPeak = 0;
    KfmNrFilmCursor m_nrFilmCursor;
    void resetNrFilmPlan();
    int nrFilmImageKey(int baseType, int index) const;
    void trimNrFilmPlan(int keepK = -1);
    RGY_ERR appendNrFilmImage(int baseType, int index, int keepK = -1);
    RGY_ERR appendNrFilmCoverage(const KfmSwitchTiming& timing, bool drain, int keepK = -1);
    RGY_ERR advanceNrFilmPlan(bool drain, RGYOpenCLQueue& queue, int keepK = -1);
    RGY_ERR ensureNrFilmPlanThrough(int n60, bool drain, RGYOpenCLQueue& queue);
    RGY_ERR resolveNrFilmWindow(const KfmSwitchTiming& timing, bool drain, RGYOpenCLQueue& queue,
        int& index, int& length);
    RGY_ERR prepareNrMask(int branch, int index, bool drain, bool needMask, RGYOpenCLQueue& queue,
        cl_uint& count, RGYFrameInfo **mask, RGYOpenCLEvent *event);
    bool branchNrEnabled(const RGYFilterParamKfm& prm) const;
    int branchNrSourceFloor() const;
    RGY_ERR getNrBase(int branch, int index, bool drain, RGYOpenCLQueue& queue,
        std::shared_ptr<RGYCLFrame>& frame, RGYOpenCLEvent& event);
    RGY_ERR renderBranchNr(RGYFrameInfo **output, KfmSwitchTiming& timing, bool drain, bool fixed24,
        RGYOpenCLQueue& queue, RGYOpenCLEvent *event);
    std::unique_ptr<RGYKFM::KFMAnalyze> m_analyzer;
    std::shared_ptr<RGYCLSharedFramePool> m_kfmFramePool;
    std::shared_ptr<RGYCLBuf> m_cleanSlab;
    int m_cleanSlabUsed = 0;
    std::deque<std::shared_ptr<KfmSourceSlot>> m_kfmSourceSlotFree;
    std::deque<std::shared_ptr<KfmSourceSlot>> m_kfmSourceSlotRetired;
    std::deque<KfmCachedSource> m_sourceCache;
    KfmRtgmcLane m_deint60Lane;
    KfmRtgmcLane m_before60Lane;
    KfmRtgmcLane m_after60Lane;
    std::deque<KfmMainIntermediateGroup> m_deint60IntermediateQueue;
    std::deque<KfmCachedUcfNoise> m_ucfNoiseCache;
    std::deque<KfmPendingUcfNoiseResult> m_pendingUcfNoiseResults;
    // 読み戻しが完了したバッファを再利用する。
    std::deque<std::unique_ptr<RGYCLBuf>> m_fmCountBufPool;
    std::deque<std::unique_ptr<RGYCLBuf>> m_ucfNoiseResultBufPool;
    // 融合UCF集計の中間バッファとバッチ読み戻し用バッファを再利用する。
    std::unique_ptr<RGYCLBuf> m_ucfNoisePartialBuf;
    RGYOpenCLEvent m_ucfNoisePartialEvent;
    std::shared_ptr<KfmUcfNoiseResultBatch> m_activeUcfNoiseBatch;
    std::deque<std::unique_ptr<RGYCLBuf>> m_ucfNoiseBatchBufPool;
    std::deque<KfmUcfNoiseDumpRecord> m_ucfNoiseResultCache;
    KfmUcfNoiseDumpRecord m_pendingUcfNoiseDump;
    std::unique_ptr<RGYCLFrame> m_staticFlag;
    // 同じ元フレームの2フィールドで共有する。端のclamp先が変われば再計算する。
    std::array<int, 3> m_staticFlagCacheKey;
    RGYOpenCLEvent m_staticFlagCacheEvent;
    bool m_staticFlagCacheValid;
    std::array<std::unique_ptr<RGYCLFrame>, 5> m_staticWorkFrames;
    std::array<std::unique_ptr<RGYCLBuf>, 2> m_analyzeFlags;
    std::deque<KfmPendingFMCount> m_pendingFMCounts;
    std::array<RGYKFM::FMCount, 18> m_previousFMCounts;
    int m_previousFMCountCycle;
    std::deque<KfmPendingVfrOutput> m_pendingVfrOutputs;
    std::vector<KfmOutputSharedSlot> m_outputSharedSlots;
    KfmVfrRunStats m_vfrRunStats;
    mutable KfmProfileStats m_kfmProfile;
    std::array<std::unique_ptr<RGYCLBuf>, 2> m_telecineSuperRaw;
    std::array<std::unique_ptr<RGYCLFrame>, 2> m_telecineSuperFrames;
    std::array<std::unique_ptr<RGYCLFrame>, 2> m_telecineSuperNeighborFrames;
    std::deque<KfmCleanSuperCacheEntry> m_cleanSuperCache;
    uint64_t m_cleanSuperCacheGeneration;
    std::array<std::unique_ptr<RGYCLFrame>, 4> m_switchFlagFrames;
    std::array<std::unique_ptr<RGYCLFrame>, 4> m_containsCombeFrames;
    std::array<std::unique_ptr<RGYCLFrame>, 4> m_combeMaskFrames;
    std::array<std::unique_ptr<RGYCLFrame>, 4> m_patchCombeFrames;
    std::array<std::unique_ptr<RGYCLFrame>, 2> m_ucfNoiseFieldFrames;
    std::array<std::unique_ptr<RGYCLFrame>, 2> m_ucfNoiseGaussTmpFrames;
    std::array<std::unique_ptr<RGYCLFrame>, 2> m_ucfNoiseGaussFrames;
    std::array<std::array<KfmUcfGaussProgram, 2>, 2> m_ucfNoiseGaussVert;
    std::array<std::array<KfmUcfGaussProgram, 2>, 2> m_ucfNoiseGaussHori;
    std::array<std::unique_ptr<RGYCLBuf>, 4> m_switchFlagWork;
    RGYOpenCLEvent m_switchFlagWorkEvent;
    std::unique_ptr<RGYCLBuf> m_containsCombeCount;
    RGYOpenCLEvent m_containsCombeCountUnmapEvent; // 生成キューでのunmap完了。次の初期化カーネルはこれを待つ
    std::deque<KfmMaskPrefetchEntry> m_maskPrefetchQueue;
    std::deque<std::unique_ptr<KfmMaskPrefetchSlot>> m_maskPrefetchSlotPool;
    FILE *m_fpResult;
    FILE *m_fpFMCount;
    FILE *m_fpTimecode;
    FILE *m_fpSwitchDuration;
    int m_switchDurationNext60;
    FILE *m_fpFrameInfo;
    FILE *m_fpContainsCombe;
    FILE *m_fpUcfNoise;
    tstring m_switchDurationPath;
    tstring m_switchTimecodePath;
    std::string m_stageDumpDir;
    RGYKFM::KFMResult m_lastAnalyzeResult;
    std::vector<RGYKFM::KFMResult> m_analyzerOutputResults;
    size_t m_analyzerMark60pCommitted;
    bool m_analyzerMark60pState;
    bool m_hasLastAnalyzeResult;
    bool m_analyzerFinalized;
    bool m_switchTimingDumped;
    int m_analyzeSourceFrames;
    int m_nextAnalyzeCycle;
    int m_nextFMCountSubmitCycle;
    int m_nextFMCountDumpFrame;
    int m_cachedSourceFrames;
    int m_nextSwitchN60;
    int64_t m_nextSwitchPts;
    int64_t m_switchPtsOffset;
    int m_rffPrevSourceIndex;
    int64_t m_rffPrevInputPts;
    RGY_FRAME_FLAGS m_rffPrevFlags;
    int64_t m_rffAnchorOutputPts;
    int64_t m_rffRunIndex;
    int64_t m_rffLastOutputPts;
    int64_t m_p24InputOriginPts;
    int64_t m_p24InputEndPts;
    int m_p60LastProcessedSourceIndex;
    int m_p60LastRffSourceIndex;
    int m_p60LastRtgmcSourceIndex;
    int m_p60RtgmcFieldInSource;
    bool m_hasLastSwitchTiming;
    int m_lastSwitchStart60;
    int m_lastSwitchDuration60;
    int64_t m_lastSwitchStart120;
    bool m_lastSwitchIsFrame24;
    std::set<int> m_switchSingleFrameN60;
    std::unordered_map<std::string, int> m_stageDumpFrameCounts;
    std::unordered_map<std::string, std::unordered_set<int>> m_stageDumpFrameIndices;
    std::unordered_set<int> m_stageDumpTargetFrames;
    int m_nextTelecine24Frame;
    int64_t m_nextTelecine24Pts;
    std::vector<int> m_telecine24OutputDurations;
    int m_telecineSuperBufferIndex;
    int m_maskBranchBufferIndex;
    int m_patchCombeBufferIndex;
    int m_stageDumpMaxFrames;
    int m_timecodeFrameIndex;
    int m_outputBufferIndex;
    std::vector<std::unique_ptr<RGYCLFrame>> m_workFrameBuf;
    int m_workBufferIndex;
};

#endif //__RGY_FILTER_KFM_H__
