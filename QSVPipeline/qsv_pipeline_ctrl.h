// -----------------------------------------------------------------------------------------
// QSVEnc by rigaya
// -----------------------------------------------------------------------------------------
// The MIT License
//
// Copyright (c) 2021 rigaya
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

#ifndef __QSV_PIPELINE_CTRL_H__
#define __QSV_PIPELINE_CTRL_H__

#include "rgy_version.h"
#include "rgy_osdep.h"
#include "rgy_input.h"
#include "qsv_util.h"
#include "qsv_prm.h"
#include <deque>
#include <array>
#include <set>
#include <optional>
#include <atomic>
#include <thread>
#include <chrono>
#if !defined(_WIN32) && !defined(_WIN64)
#include <time.h>
#endif
#include <mutex>
#include "qsv_hw_device.h"
#include "rgy_opencl.h"
#include "qsv_opencl.h"
#include "qsv_query.h"
#include "qsv_allocator.h"
#include "qsv_allocator_d3d11.h"
#include "rgy_util.h"
#include "rgy_thread.h"
#include "rgy_timecode.h"
#include "rgy_input.h"
#include "rgy_input_sm.h"
#include "rgy_filter.h"
#include "rgy_filter_resize.h"
#include "rgy_filter_ssim.h"
#include "rgy_output.h"
#include "rgy_output_avcodec.h"
#include "qsv_util.h"
#include "qsv_mfx_dec.h"
#include "qsv_vpp_mfx.h"
#include "rgy_parallel_enc.h"
#include "rgy_libavcodec_vaapi.h"

const uint32_t MSDK_DEC_WAIT_INTERVAL = 60000;
const uint32_t MSDK_ENC_WAIT_INTERVAL = 10000;
const uint32_t MSDK_VPP_WAIT_INTERVAL = 60000;
const uint32_t MSDK_WAIT_INTERVAL = MSDK_DEC_WAIT_INTERVAL + 3 * MSDK_VPP_WAIT_INTERVAL + MSDK_ENC_WAIT_INTERVAL; // an estimate for the longest pipeline we have in samples

const uint32_t MSDK_INVALID_SURF_IDX = 0xFFFF;

static void copy_crop_info(mfxFrameSurface1 *dst, const mfxFrameInfo *src) {
    if (dst != nullptr) {
        dst->Info.CropX = src->CropX;
        dst->Info.CropY = src->CropY;
        dst->Info.CropW = src->CropW;
        dst->Info.CropH = src->CropH;
    }
};

struct VppVilterBlock {
    VppFilterType type;
    std::unique_ptr<QSVVppMfx> vppmfx;
    std::vector<std::unique_ptr<RGYFilter>> vppcl;

    VppVilterBlock(std::unique_ptr<QSVVppMfx>& filter) : type(VppFilterType::FILTER_MFX), vppmfx(std::move(filter)), vppcl() {};
    VppVilterBlock(std::vector<std::unique_ptr<RGYFilter>>& filter) : type(VppFilterType::FILTER_OPENCL), vppmfx(), vppcl(std::move(filter)) {};
};

static bool hasFilterForStreams(const std::vector<VppVilterBlock>& vpFilters) {
    for (const auto& filterBlock : vpFilters) {
        if (filterBlock.type == VppFilterType::FILTER_OPENCL) {
            for (const auto& filter : filterBlock.vppcl) {
                if (filter->targetTrackIdx() != 0) {
                    return true;
                }
            }
        }
    }
    return false;
}

enum class PipelineTaskOutputType {
    UNKNOWN,
    SURFACE,
    BITSTREAM
};

enum class PipelineTaskSurfaceType {
    UNKNOWN,
    CL,
    MFX,
    SYS
};

class PipelineTaskStopWatch {
    std::array<std::vector<std::pair<tstring, int64_t>>, 2> m_ticks;
    std::array<std::chrono::high_resolution_clock::time_point, 2> m_prevTimepoints;
public:
    PipelineTaskStopWatch(const std::vector<tstring>& tickSend, const std::vector<tstring>& tickGet) : m_ticks(), m_prevTimepoints() {
        for (size_t i = 0; i < tickSend.size(); i++) {
            m_ticks[0].push_back({ tickSend[i], 0 });
        }
        for (size_t i = 0; i < tickGet.size(); i++) {
            m_ticks[1].push_back({ tickGet[i], 0 });
        }
    };
    void set(const int type) {
        m_prevTimepoints[type] = std::chrono::high_resolution_clock::now();
    }
    void add(const int type, const int idx) {
        auto now = std::chrono::high_resolution_clock::now();
        m_ticks[type][idx].second += std::chrono::duration_cast<std::chrono::nanoseconds>(now - m_prevTimepoints[type]).count();
        m_prevTimepoints[type] = now;
    }
    int64_t totalTicks() const {
        int64_t total = 0;
        for (int itype = 0; itype < 2; itype++) {
            for (int i = 0; i < (int)m_ticks[itype].size(); i++) {
                total += m_ticks[itype][i].second;
            }
        }
        return total;
    }
    size_t maxWorkStrLen() const {
        size_t maxLen = 0;
        for (size_t itype = 0; itype < m_ticks.size(); itype++) {
            for (int i = 0; i < (int)m_ticks[itype].size(); i++) {
                maxLen = (std::max)(maxLen, m_ticks[itype][i].first.length());
            }
        }
        return maxLen;
    }
    tstring print(const int64_t totalTicks, const size_t maxLen) {
        const TCHAR *type[] = {_T("send"), _T("get ")};
        tstring str;
        for (size_t itype = 0; itype < m_ticks.size(); itype++) {
            int64_t total = 0;
            for (int i = 0; i < (int)m_ticks[itype].size(); i++) {
                str += type[itype] + tstring(_T(":"));
                str += m_ticks[itype][i].first;
                str += tstring(maxLen - m_ticks[itype][i].first.length(), _T(' '));
                str += strsprintf(_T(" : %8d ms [%5.1f]\n"), ((m_ticks[itype][i].second + 500000) / 1000000), m_ticks[itype][i].second * 100.0 / totalTicks);
                total += m_ticks[itype][i].second;
            }
            if (m_ticks[itype].size() > 1) {
                str += type[itype] + tstring(_T(":"));
                str += _T("total");
                str += tstring(maxLen - _tcslen(_T("total")), _T(' '));
                str += strsprintf(_T(" : %8d ms [%5.1f]\n"), ((total + 500000) / 1000000), total * 100.0 / totalTicks);
            }
        }
        return str;
    }
};

class PipelineTaskSurface {
private:
    RGYFrame *surf;
    std::atomic<int> *ref;
public:
    PipelineTaskSurface() : surf(nullptr), ref(nullptr) {};
    PipelineTaskSurface(RGYFrame *surf_, std::atomic<int> *ref_) : surf(surf_), ref(ref_) { if (surf) (*ref)++; };
    PipelineTaskSurface(const PipelineTaskSurface& obj) : surf(obj.surf), ref(obj.ref) { if (surf) (*ref)++; }
    PipelineTaskSurface &operator=(const PipelineTaskSurface &obj) {
        if (this != &obj) { // 自身の代入チェック
            surf = obj.surf;
            ref = obj.ref;
            if (surf) (*ref)++;
        }
        return *this;
    }
    ~PipelineTaskSurface() { reset(); }
    void reset() { if (surf) (*ref)--; surf = nullptr; ref = nullptr; }
    bool operator !() const {
        return frame() == nullptr;
    }
    bool operator !=(const PipelineTaskSurface& obj) const { return frame() != obj.frame(); }
    bool operator ==(const PipelineTaskSurface& obj) const { return frame() == obj.frame(); }
    bool operator !=(std::nullptr_t) const { return frame() != nullptr; }
    bool operator ==(std::nullptr_t) const { return frame() == nullptr; }
    const RGYFrameMFXSurf *mfx() const { return dynamic_cast<const RGYFrameMFXSurf*>(surf); }
    RGYFrameMFXSurf *mfx() { return dynamic_cast<RGYFrameMFXSurf*>(surf); }
    const RGYCLFrame *cl() const { return dynamic_cast<const RGYCLFrame*>(surf); }
    RGYCLFrame *cl() { return dynamic_cast<RGYCLFrame*>(surf); }
    const RGYFrame *frame() const { return surf; }
    RGYFrame *frame() { return surf; }
    const RGYSysFrame *sys() const { return dynamic_cast<const RGYSysFrame*>(surf); }
    RGYSysFrame *sys() { return dynamic_cast<RGYSysFrame*>(surf); }
};

// アプリ用の独自参照カウンタと組み合わせたクラス
class PipelineTaskSurfaces {
private:
    class PipelineTaskSurfacesPair {
    private:
        std::unique_ptr<RGYFrame> surf_;
        std::atomic<int> ref;
    public:
        PipelineTaskSurfacesPair(std::unique_ptr<RGYFrame> s) : surf_(std::move(s)), ref(0) {};

        // 使用されていないフレームかを返す
        // mfxの参照カウンタと独自参照カウンタの両方をチェック
        bool isFree() const {
            if (ref != 0) return false;
            if (auto mfxsurf = dynamic_cast<const RGYFrameMFXSurf*>(surf_.get()); mfxsurf != nullptr) {
                return mfxsurf->locked() == 0;
            }
            return true;
        }
        PipelineTaskSurface getRef() { return PipelineTaskSurface(surf_.get(), &ref); };
        const RGYFrame *surf() const { return surf_.get(); }
        RGYFrame *surf() { return surf_.get(); }
        PipelineTaskSurfaceType type() const {
            if (!surf_) return PipelineTaskSurfaceType::UNKNOWN;
            if (dynamic_cast<const RGYCLFrame*>(surf_.get())) return PipelineTaskSurfaceType::CL;
            if (dynamic_cast<const RGYFrameMFXSurf*>(surf_.get())) return PipelineTaskSurfaceType::MFX;
            if (dynamic_cast<const RGYSysFrame*>(surf_.get())) return PipelineTaskSurfaceType::SYS;
            return PipelineTaskSurfaceType::UNKNOWN;
        }
    };
    std::vector<std::unique_ptr<PipelineTaskSurfacesPair>> m_surfaces; // フレームと参照カウンタ
public:
    PipelineTaskSurfaces() : m_surfaces() {};
    ~PipelineTaskSurfaces() { }

    void clear() {
        m_surfaces.clear();
    }
    void setSurfaces(std::vector<mfxFrameSurface1>& surfs) {
        clear();
        m_surfaces.resize(surfs.size());
        for (size_t i = 0; i < m_surfaces.size(); i++) {
            m_surfaces[i] = std::make_unique<PipelineTaskSurfacesPair>(std::move(std::make_unique<RGYFrameMFXSurf>(surfs[i])));
        }
    }
    void setSurfaces(std::vector<std::unique_ptr<RGYCLFrame>>& surfs) {
        clear();
        m_surfaces.resize(surfs.size());
        for (size_t i = 0; i < m_surfaces.size(); i++) {
            m_surfaces[i] = std::make_unique<PipelineTaskSurfacesPair>(std::move(surfs[i]));
        }
    }

    void setSurfaces(std::vector<std::unique_ptr<RGYSysFrame>>& surfs) {
        clear();
        for (auto& surf : surfs) {
            m_surfaces.push_back(std::make_unique<PipelineTaskSurfacesPair>(std::move(surf)));
        }
    }

    PipelineTaskSurface getFreeSurf() {
        for (auto& s : m_surfaces) {
            if (s->isFree()) {
                return s->getRef();
            }
        }
        return PipelineTaskSurface();
    }
    PipelineTaskSurface get(mfxFrameSurface1 *surf) {
        for (auto& s : m_surfaces) {
            if (auto mfx = dynamic_cast<RGYFrameMFXSurf*>(s->surf()); mfx != nullptr) {
                if (mfx->surf() == surf) {
                    return s->getRef();
                }
            }
        }
        return PipelineTaskSurface();
    }
    size_t bufCount() const { return m_surfaces.size(); }

    // 確保済みテクスチャはそのままに、MFXへ渡すInfoの寸法だけを実シーケンスへ合わせる。
    // Sandy Bridge / Ivy Bridgeは、--adapt-resolutionで広げた上限サイズのInfoのまま渡した
    // サーフェスをビットストリームと不一致としてDecodeFrameAsyncで拒否する。Haswell以降は
    // 上限サイズのInfoのままでもCrop更新だけでデコードできるため、この書き換えは不要。
    // 出力待ち(使用中)のフレームまで書き換えると、切り替え前のCropが失われて後段が前の絵を
    // 新しい解像度として扱ってしまう。空きサーフェスだけを更新し、今から渡す1枚は呼び出し側が合わせる。
    void setMfxInfoFrom(const mfxFrameInfo& info) {
        for (auto& s : m_surfaces) {
            auto mfx = dynamic_cast<RGYFrameMFXSurf*>(s->surf());
            if (!mfx || !mfx->surf()) continue;
            if (!s->isFree()) continue;
            auto& dst = mfx->surf()->Info;
            dst.Width = info.Width;
            dst.Height = info.Height;
            dst.CropX = info.CropX;
            dst.CropY = info.CropY;
            dst.CropW = info.CropW;
            dst.CropH = info.CropH;
            dst.AspectRatioW = info.AspectRatioW;
            dst.AspectRatioH = info.AspectRatioH;
            if (info.PicStruct) dst.PicStruct = info.PicStruct;
        }
    }

    bool isAllFree() const {
        for (const auto& s : m_surfaces) {
            if (!s->isFree()) {
                return false;
            }
        }
        return true;
    }
protected:
    PipelineTaskSurfacesPair *findSurf(RGYFrame *surf) {
        for (auto& s : m_surfaces) {
            if (s->surf() == surf) {
                return s.get();
            }
        }
        return nullptr;
    }
};

class PipelineTaskOutputDataCustom {
    int type;
public:
    PipelineTaskOutputDataCustom() {};
    virtual ~PipelineTaskOutputDataCustom() {};
};

class PipelineTaskOutputDataCheckPts : public PipelineTaskOutputDataCustom {
private:
    int64_t timestamp;
public:
    PipelineTaskOutputDataCheckPts() : PipelineTaskOutputDataCustom() {};
    PipelineTaskOutputDataCheckPts(int64_t timestampOverride) : PipelineTaskOutputDataCustom(), timestamp(timestampOverride) {};
    virtual ~PipelineTaskOutputDataCheckPts() {};
    int64_t timestampOverride() const { return timestamp; }
};

class PipelineTaskOutput {
protected:
    PipelineTaskOutputType m_type;
    MFXVideoSession *m_mfxSession;
    mfxSyncPoint m_syncpoint;
    std::unique_ptr<PipelineTaskOutputDataCustom> m_customData;
public:
    PipelineTaskOutput(MFXVideoSession *mfxSession) : m_type(PipelineTaskOutputType::UNKNOWN), m_mfxSession(mfxSession), m_syncpoint(nullptr), m_customData() {};
    PipelineTaskOutput(MFXVideoSession *mfxSession, PipelineTaskOutputType type, mfxSyncPoint syncpoint) : m_type(type), m_mfxSession(mfxSession), m_syncpoint(syncpoint), m_customData() {};
    PipelineTaskOutput(MFXVideoSession *mfxSession, PipelineTaskOutputType type, mfxSyncPoint syncpoint, std::unique_ptr<PipelineTaskOutputDataCustom>& customData) : m_type(type), m_mfxSession(mfxSession), m_syncpoint(syncpoint), m_customData(std::move(customData)) {};
    RGY_ERR waitsync(uint32_t wait = MSDK_WAIT_INTERVAL) {
        if (m_syncpoint == nullptr) {
            return RGY_ERR_NONE;
        }
        auto err = m_mfxSession->SyncOperation(m_syncpoint, wait);
        if (err == MFX_ERR_NONE) {
            m_syncpoint = nullptr;
        }
        return err_to_rgy(err);
    }
    virtual void depend_clear() {};
    virtual RGY_ERR isDependReady(bool& ready) const { ready = true; return RGY_ERR_NONE; }
    mfxSyncPoint syncpoint() const { return m_syncpoint; }
    PipelineTaskOutputType type() const { return m_type; }
    const PipelineTaskOutputDataCustom *customdata() const { return m_customData.get(); }
    virtual RGY_ERR write([[maybe_unused]] RGYOutput *writer, [[maybe_unused]] QSVAllocator *allocator, [[maybe_unused]] RGYOpenCLQueue *clqueue, [[maybe_unused]] RGYFilterSsim *videoQualityMetric) {
        return RGY_ERR_UNSUPPORTED;
    }
    virtual ~PipelineTaskOutput() {};
};

class PipelineTaskOutputSurf : public PipelineTaskOutput {
protected:
    PipelineTaskSurface m_surf;
    const bool m_isMfxVppOutput = false; // バイパスされた復号出力をVPP出力と区別する。
    std::unique_ptr<PipelineTaskOutput> m_dependencyFrame;
    std::vector<RGYOpenCLEvent> m_clevents;
public:
    PipelineTaskOutputSurf(MFXVideoSession *mfxSession, PipelineTaskSurface surf, mfxSyncPoint syncpoint, bool mfxVppOutput = false) :
        PipelineTaskOutput(mfxSession, PipelineTaskOutputType::SURFACE, syncpoint), m_surf(surf), m_isMfxVppOutput(mfxVppOutput), m_dependencyFrame(), m_clevents() { };
    PipelineTaskOutputSurf(MFXVideoSession *mfxSession, PipelineTaskSurface surf, mfxSyncPoint syncpoint, std::unique_ptr<PipelineTaskOutputDataCustom>& customData) :
        PipelineTaskOutput(mfxSession, PipelineTaskOutputType::SURFACE, syncpoint, customData), m_surf(surf), m_dependencyFrame(), m_clevents() { };
    PipelineTaskOutputSurf(MFXVideoSession *mfxSession, PipelineTaskSurface surf, std::unique_ptr<PipelineTaskOutput>& dependencyFrame, RGYOpenCLEvent& clevent) :
        PipelineTaskOutput(mfxSession, PipelineTaskOutputType::SURFACE, nullptr),
        m_surf(surf), m_dependencyFrame(std::move(dependencyFrame)), m_clevents() {
        m_clevents.push_back(clevent);
    };
    virtual ~PipelineTaskOutputSurf() {
        depend_clear();
        m_surf.reset();
    };

    PipelineTaskSurface& surf() { return m_surf; }
    bool isMfxVppOutput() const { return m_isMfxVppOutput; }

    void addClEvent(RGYOpenCLEvent& clevent) {
        m_clevents.push_back(clevent);
    }

    virtual void depend_clear() override {
        RGYOpenCLEvent::wait(m_clevents);
        m_clevents.clear();
        m_dependencyFrame.reset();
    }

    virtual RGY_ERR isDependReady(bool& ready) const override {
        ready = true;
        for (const auto& event : m_clevents) {
            bool complete = false;
            auto err = event.isComplete(complete);
            if (err != RGY_ERR_NONE) return err;
            if (!complete) {
                ready = false;
                return RGY_ERR_NONE;
            }
        }
        if (m_dependencyFrame) return m_dependencyFrame->isDependReady(ready);
        return RGY_ERR_NONE;
    }

    RGY_ERR writeMFX(RGYOutput *writer, QSVAllocator *allocator) {
        auto mfxSurf = m_surf.mfx()->surf();
        const bool allocatorD3D11 = IS_ALLOCATOR_D3D11(allocator);
        if (mfxSurf->Data.MemId) {
            // MFXReadWriteMidの使用はd3d11使用時のみにする必要がある
            // MFXReadWriteMidの寿命を考慮し、引数として渡す場所で三項演算子を使用する
            auto sts = allocator->Lock(allocator->pthis, (allocatorD3D11) ? (mfxMemId)MFXReadWriteMid(mfxSurf->Data.MemId, MFXReadWriteMid::read) : mfxSurf->Data.MemId, &(mfxSurf->Data));
            if (sts < MFX_ERR_NONE) {
                return err_to_rgy(sts);
            }
        }
        auto err = writer->WriteNextFrame(m_surf.frame());
        if (mfxSurf->Data.MemId) {
            // MFXReadWriteMidの使用はd3d11使用時のみにする必要がある
            // MFXReadWriteMidの寿命を考慮し、引数として渡す場所で三項演算子を使用する
            allocator->Unlock(allocator->pthis, (allocatorD3D11) ? (mfxMemId)MFXReadWriteMid(mfxSurf->Data.MemId, MFXReadWriteMid::read) : mfxSurf->Data.MemId, &(mfxSurf->Data));
        }
        return err;
    }

    RGY_ERR writeCL(RGYOutput *writer, RGYOpenCLQueue *clqueue) {
        if (clqueue == nullptr) {
            return RGY_ERR_NULL_PTR;
        }
        auto clframe = m_surf.cl();
        auto err = clframe->queueMapBuffer(*clqueue, CL_MAP_READ); // CPUが読み込むためにmapする
        if (err != RGY_ERR_NONE) {
            return err;
        }
        clframe->mapWait();
        auto mappedframe = clframe->mappedHost();
        err = writer->WriteNextFrame(mappedframe);
        clframe->unmapBuffer();
        return err;
    }

    virtual RGY_ERR write([[maybe_unused]] RGYOutput *writer, [[maybe_unused]] QSVAllocator *allocator, [[maybe_unused]] RGYOpenCLQueue *clqueue, [[maybe_unused]] RGYFilterSsim *videoQualityMetric) override {
        if (!writer || writer->getOutType() == OUT_TYPE_NONE) {
            return RGY_ERR_NOT_INITIALIZED;
        }
        if (writer->getOutType() != OUT_TYPE_SURFACE) {
            return RGY_ERR_INVALID_OPERATION;
        }
        auto err = (m_surf.mfx() != nullptr) ? writeMFX(writer, allocator) : writeCL(writer, clqueue);
        return err;
    }
};

class PipelineTaskOutputBitstream : public PipelineTaskOutput {
protected:
    std::shared_ptr<RGYBitstream> m_bs;
public:
    PipelineTaskOutputBitstream(MFXVideoSession *mfxSession, std::shared_ptr<RGYBitstream> bs, mfxSyncPoint syncpoint) : PipelineTaskOutput(mfxSession, PipelineTaskOutputType::BITSTREAM, syncpoint), m_bs(bs) {};
    virtual ~PipelineTaskOutputBitstream() { };

    std::shared_ptr<RGYBitstream>& bitstream() { return m_bs; }

    virtual RGY_ERR write([[maybe_unused]] RGYOutput *writer, [[maybe_unused]] QSVAllocator *allocator, [[maybe_unused]] RGYOpenCLQueue *clqueue, [[maybe_unused]] RGYFilterSsim *videoQualityMetric) override {
        if (!writer || writer->getOutType() == OUT_TYPE_NONE) {
            return RGY_ERR_NOT_INITIALIZED;
        }
        if (writer->getOutType() != OUT_TYPE_BITSTREAM) {
            return RGY_ERR_INVALID_OPERATION;
        }
        if (videoQualityMetric) {
            if (!videoQualityMetric->decodeStarted()) {
                const auto err = videoQualityMetric->initDecode(m_bs.get());
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            {
                const auto err = videoQualityMetric->addBitstream(m_bs.get());
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
            {
                const auto err = videoQualityMetric->metricStatus();
                if (err != RGY_ERR_NONE) {
                    return err;
                }
            }
        }
        return writer->WriteNextFrame(m_bs.get());
    }
};

enum class PipelineTaskType {
    UNKNOWN,
    MFXVPP,
    MFXDEC,
    MFXENC,
    MFXENCODE,
    INPUT,
    INPUTCL,
    CHECKPTS,
    TRIM,
    AUDIO,
    OUTPUTRAW,
    OPENCL,
    VIDEOMETRIC,
    PECOLLECT,
    VAAPIENC,
};

static const TCHAR *getPipelineTaskTypeName(PipelineTaskType type) {
    switch (type) {
    case PipelineTaskType::MFXVPP:      return _T("MFXVPP");
    case PipelineTaskType::MFXDEC:      return _T("MFXDEC");
    case PipelineTaskType::MFXENC:      return _T("MFXENC");
    case PipelineTaskType::MFXENCODE:   return _T("MFXENCODE");
    case PipelineTaskType::VAAPIENC:    return _T("VAAPIENC");
    case PipelineTaskType::INPUT:       return _T("INPUT");
    case PipelineTaskType::INPUTCL:     return _T("INPUTCL");
    case PipelineTaskType::CHECKPTS:    return _T("CHECKPTS");
    case PipelineTaskType::TRIM:        return _T("TRIM");
    case PipelineTaskType::OPENCL:      return _T("OPENCL");
    case PipelineTaskType::AUDIO:       return _T("AUDIO");
    case PipelineTaskType::VIDEOMETRIC: return _T("VIDEOMETRIC");
    case PipelineTaskType::OUTPUTRAW:   return _T("OUTRAW");
    case PipelineTaskType::PECOLLECT:   return _T("PECOLLECT");
    default: return _T("UNKNOWN");
    }
}

// Alllocするときの優先度 値が高い方が優先
static const int getPipelineTaskAllocPriority(PipelineTaskType type) {
    switch (type) {
    case PipelineTaskType::MFXENCODE: return 4;
    case PipelineTaskType::MFXENC:    return 3;
    case PipelineTaskType::MFXDEC:    return 2;
    case PipelineTaskType::MFXVPP:    return 1;
    case PipelineTaskType::INPUT:
    case PipelineTaskType::INPUTCL:
    case PipelineTaskType::CHECKPTS:
    case PipelineTaskType::TRIM:
    case PipelineTaskType::OPENCL:
    case PipelineTaskType::AUDIO:
    case PipelineTaskType::OUTPUTRAW:
    case PipelineTaskType::VIDEOMETRIC:
    case PipelineTaskType::PECOLLECT:
    default: return 0;
    }
}

class PipelineTask {
protected:
    PipelineTaskType m_type;
    std::deque<std::unique_ptr<PipelineTaskOutput>> m_outQeueue;
    PipelineTaskSurfaces m_workSurfs;
    MFXVideoSession *m_mfxSession;
    QSVAllocator *m_allocator;
    mfxFrameAllocResponse m_allocResponse;
    int m_inFrames;
    int m_outFrames;
    int m_outMaxQueueSize;
    mfxVersion m_mfxVer;
    std::shared_ptr<RGYLog> m_log;
    std::unique_ptr<PipelineTaskStopWatch> m_stopwatch;
    // ワークサーフェスの物理確保寸法。--adapt-resolution指定時は初期映像より大きい場合がある。
    // 入力途中の解像度変更でframeの論理寸法を書き換えるため、確保寸法を別に保持する必要がある。
    int m_workSurfAllocWidth;
    int m_workSurfAllocHeight;
public:
    PipelineTask() : m_type(PipelineTaskType::UNKNOWN), m_outQeueue(), m_workSurfs(), m_mfxSession(nullptr), m_allocator(nullptr), m_allocResponse({ 0 }), m_inFrames(0), m_outFrames(0), m_outMaxQueueSize(0), m_mfxVer({ 0 }), m_log(), m_stopwatch(), m_workSurfAllocWidth(0), m_workSurfAllocHeight(0) {};
    PipelineTask(PipelineTaskType type, int outMaxQueueSize, MFXVideoSession *mfxSession, mfxVersion mfxVer, std::shared_ptr<RGYLog> log) :
        m_type(type), m_outQeueue(), m_workSurfs(), m_mfxSession(mfxSession), m_allocator(nullptr), m_allocResponse({ 0 }), m_inFrames(0), m_outFrames(0), m_outMaxQueueSize(outMaxQueueSize), m_mfxVer(mfxVer), m_log(log), m_stopwatch(), m_workSurfAllocWidth(0), m_workSurfAllocHeight(0) {
    };
    virtual ~PipelineTask() {
        // 出力が参照するフレームと参照カウンタを解放する前に、残った出力を破棄する。
        m_outQeueue.clear();
        if (m_allocator) {
            m_allocator->Free(m_allocator->pthis, &m_allocResponse);
        }
        m_stopwatch.reset();
        m_workSurfs.clear();
    }
    virtual void setStopWatch() {};
    virtual void printStopWatch(const int64_t totalTicks, const size_t maxLen) {
        if (m_stopwatch) {
            const auto strlines = split(m_stopwatch->print(totalTicks, maxLen), _T("\n"));
            for (auto& str : strlines) {
                if (str.length() > 0) {
                    PrintMes(RGY_LOG_INFO, _T("%s\n"), str.c_str());
                }
            }
        }
    }
    virtual int64_t getStopWatchTotal() const {
        return (m_stopwatch) ? m_stopwatch->totalTicks() : 0ll;
    }
    virtual size_t getStopWatchMaxWorkStrLen() const {
        return (m_stopwatch) ? m_stopwatch->maxWorkStrLen() : 0u;
    }
    virtual bool isPassThrough() const { return false; }
    //実行時に自身を素通しする可能性があるtaskか。trueの場合、AllocFrames()は「このtaskを飛び越えて次のtaskまでサーフェスが届く」前提で確保量を計算する
    virtual bool mayBypass() const { return false; }
    virtual tstring print() const { return getPipelineTaskTypeName(m_type); }
    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() = 0;
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() = 0;
    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) = 0;
    virtual RGY_ERR getOutputFrameInfo(mfxFrameInfo& info) { info = { 0 }; return RGY_ERR_INVALID_CALL; }
    RGY_ERR syncOutput(PipelineTaskOutput *output, uint32_t wait = MSDK_WAIT_INTERVAL) {
        const auto err = output->waitsync(wait);
        // 非ブロッキング確認の未完了は正常。同期点と出力を保持して次回へ回す。
        if (wait == 0 && err == RGY_WRN_IN_EXECUTION) {
            return err;
        }
        if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to synchronize output: %s.\n"), get_err_mes(err));
            // タイムアウトの警告も停止扱いにし、未完了の出力を後段へ渡さない。
            return (err < RGY_ERR_NONE) ? err : RGY_ERR_GPU_HANG;
        }
        return RGY_ERR_NONE;
    }
    virtual RGY_ERR getOutput(const bool sync, std::vector<std::unique_ptr<PipelineTaskOutput>>& output) {
        if (m_stopwatch) m_stopwatch->set(1);
        while ((int)m_outQeueue.size() > m_outMaxQueueSize) {
            if (sync) {
                if (const auto err = syncOutput(m_outQeueue.front().get()); err != RGY_ERR_NONE) {
                    return err;
                }
            }
            auto out = std::move(m_outQeueue.front());
            m_outQeueue.pop_front();
            // VA の SYS 出力は、転送イベントと参照をエンコードタスクへ渡す。
            if (m_mfxSession != nullptr || m_type != PipelineTaskType::OPENCL || sync) {
                out->depend_clear();
            }
            m_outFrames++;
            output.push_back(std::move(out));
        }
        if (m_stopwatch) m_stopwatch->add(1, 0);
        return RGY_ERR_NONE;
    }
    bool isMFXTask(const PipelineTaskType task) const {
        return task == PipelineTaskType::MFXDEC
            || task == PipelineTaskType::MFXVPP
            || task == PipelineTaskType::MFXENC
            || task == PipelineTaskType::MFXENCODE;
    }
    // mfx関連とそうでないtaskのやり取りでロックが必要
    bool requireSync(const PipelineTaskType nextTaskType) const {
        return isMFXTask(m_type) != isMFXTask(nextTaskType);
    }
    int workSurfacesAllocPriority() const {
        return getPipelineTaskAllocPriority(m_type);
    }
    size_t workSurfacesCount() const {
        return m_workSurfs.bufCount();
    }

    void PrintMes(RGYLogLevel log_level, const TCHAR *format, ...) {
        if (m_log.get() == nullptr) {
            if (log_level <= RGY_LOG_INFO) {
                return;
            }
        } else if (log_level < m_log->getLogLevel(RGY_LOGT_CORE)) {
            return;
        }

        va_list args;
        va_start(args, format);

        int len = _vsctprintf(format, args) + 1; // _vscprintf doesn't count terminating '\0'
        vector<TCHAR> buffer(len, 0);
        _vstprintf_s(buffer.data(), len, format, args);
        va_end(args);

        tstring mes = getPipelineTaskTypeName(m_type) + tstring(_T(": ")) + buffer.data();

        if (m_log.get() != nullptr) {
            m_log->write(log_level, RGY_LOGT_CORE, mes.c_str());
        } else {
            _ftprintf(stderr, _T("%s"), mes.c_str());
        }
    }
protected:
    RGY_ERR waitForD3D11Completion() {
#if MFX_D3D11_SUPPORT && (defined(_WIN32) || defined(_WIN64))
        auto allocatorD3D11 = dynamic_cast<QSVAllocatorD3D11 *>(m_allocator);
        if (allocatorD3D11 == nullptr) {
            return RGY_ERR_NOT_INITIALIZED;
        }
        return err_to_rgy(allocatorD3D11->WaitForD3D11Completion());
#else
        return RGY_ERR_UNSUPPORTED;
#endif
    }

    RGY_ERR workSurfacesClear() {
        if (m_outQeueue.size() != 0) {
            return RGY_ERR_UNSUPPORTED;
        }
        if (!m_workSurfs.isAllFree()) {
            return RGY_ERR_UNSUPPORTED;
        }
        if (m_allocator && m_workSurfs.bufCount() > 0) {
            auto err = err_to_rgy(m_allocator->Free(m_allocator->pthis, &m_allocResponse));
            if (err != RGY_ERR_NONE) {
                return err;
            }
            m_workSurfs.clear();
        }
        return RGY_ERR_NONE;
    }
public:
    RGY_ERR workSurfacesAlloc(mfxFrameAllocRequest& allocRequest, const bool externalAlloc, QSVAllocator *allocator) {
        auto sts = workSurfacesClear();
        if (sts != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("allocWorkSurfaces:   Failed to clear old surfaces: %s.\n"), get_err_mes(sts));
            return sts;
        }
        PrintMes(RGY_LOG_DEBUG, _T("allocWorkSurfaces:   cleared old surfaces: %s.\n"), get_err_mes(sts));

        m_allocator = allocator;
        sts = err_to_rgy(m_allocator->Alloc(m_allocator->pthis, &allocRequest, &m_allocResponse));
        if (sts != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("allocWorkSurfaces:   Failed to allocate frames: %s.\n"), get_err_mes(sts));
            return sts;
        }
        PrintMes(RGY_LOG_DEBUG, _T("allocWorkSurfaces:   allocated %d frames.\n"), m_allocResponse.NumFrameActual);

        std::vector<mfxFrameSurface1> workSurfs(m_allocResponse.NumFrameActual);
        for (size_t i = 0; i < workSurfs.size(); i++) {
            memset(&(workSurfs[i]), 0, sizeof(workSurfs[0]));
            memcpy(&workSurfs[i].Info, &(allocRequest.Info), sizeof(mfxFrameInfo));

            if (externalAlloc) {
                workSurfs[i].Data.MemId = m_allocResponse.mids[i];
            } else {
                sts = err_to_rgy(m_allocator->Lock(m_allocator->pthis, m_allocResponse.mids[i], &(workSurfs[i].Data)));
                if (sts != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("allocWorkSurfaces:   Failed to lock frame #%d: %s.\n"), i, get_err_mes(sts));
                    return sts;
                }
            }
        }
        m_workSurfs.setSurfaces(workSurfs);
        m_workSurfAllocWidth = allocRequest.Info.Width;
        m_workSurfAllocHeight = allocRequest.Info.Height;
        return RGY_ERR_NONE;
    }
    RGY_ERR workSurfacesAllocSYS(const int numFrames, const RGYFrameInfo& info) {
        auto err = workSurfacesClear();
        if (err != RGY_ERR_NONE) return err;
        std::vector<std::unique_ptr<RGYSysFrame>> frames;
        for (int i = 0; i < numFrames; i++) {
            auto frame = std::make_unique<RGYSysFrame>();
            err = frame->allocate(info);
            if (err != RGY_ERR_NONE) return err;
            frames.push_back(std::move(frame));
        }
        m_workSurfs.setSurfaces(frames);
        m_workSurfAllocWidth = info.width;
        m_workSurfAllocHeight = info.height;
        return RGY_ERR_NONE;
    }
    RGY_ERR workSurfacesAllocCL(const int numFrames, const RGYFrameInfo &frame, RGYOpenCLContext *cl) {
        auto sts = workSurfacesClear();
        if (sts != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("allocWorkSurfaces:   Failed to clear old surfaces: %s.\n"), get_err_mes(sts));
            return sts;
        }
        PrintMes(RGY_LOG_DEBUG, _T("allocWorkSurfaces:   cleared old surfaces: %s.\n"), get_err_mes(sts));

        // OpenCLフレームの確保
        std::vector<std::unique_ptr<RGYCLFrame>> frames(numFrames);
        for (size_t i = 0; i < frames.size(); i++) {
            //CPUとのやり取りが効率化できるよう、CL_MEM_ALLOC_HOST_PTR を指定する
            //これでmap/unmapで可能な場合コピーが発生しない
            frames[i] = cl->createFrameBuffer(frame, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR);
        }
        m_workSurfs.setSurfaces(frames);
        m_workSurfAllocWidth = frame.width;
        m_workSurfAllocHeight = frame.height;
        return RGY_ERR_NONE;
    }

    // surfの対応するPipelineTaskSurfaceを見つけ、これから使用するために参照を増やす
    // 破棄時にアプリ側の参照カウンタを減算するようにshared_ptrで設定してある
    PipelineTaskSurface useTaskSurf(mfxFrameSurface1 *surf) {
        return m_workSurfs.get(surf);
    }
    // 使用中でないフレームを探してきて、参照カウンタを加算したものを返す
    // 破棄時にアプリ側の参照カウンタを減算するようにshared_ptrで設定してある
    PipelineTaskSurface getWorkSurf() {
        if (m_workSurfs.bufCount() == 0) {
            PrintMes(RGY_LOG_ERROR, _T("getWorkSurf:   No buffer allocated!\n"));
            return PipelineTaskSurface();
        }
        for (uint32_t i = 0; i < MSDK_WAIT_INTERVAL; i++) {
            PipelineTaskSurface s = m_workSurfs.getFreeSurf();
            if (s != nullptr) {
                return s;
            }
            sleep_hybrid(i);
        }
        PrintMes(RGY_LOG_ERROR, _T("getWorkSurf:   Failed to get work surface, all %d frames used.\n"), m_workSurfs.bufCount());
        return PipelineTaskSurface();
    }

    void setOutputMaxQueueSize(int size) { m_outMaxQueueSize = size; }

    PipelineTaskType taskType() const { return m_type; }
    int inputFrames() const { return m_inFrames; }
    int outputFrames() const { return m_outFrames; }
    int outputMaxQueueSize() const { return m_outMaxQueueSize; }
    virtual int additionalInputSurfaces() const { return 0; }
    virtual int additionalOutputSurfaces() const { return 0; }
};

class PipelineTaskInput : public PipelineTask {
    RGYInput *m_input;
    QSVAllocator *m_allocator;
    int64_t m_endPts; // 並列処理時用の終了時刻 (この時刻は含まないようにする) -1の場合は制限なし(最後まで)
    bool m_allocatorD3D11;
    std::shared_ptr<RGYOpenCLContext> m_cl;
    // 前回リーダーから受け取ったフレームの解像度(crop適用後)。解像度変更のログを変化時のみ出すために保持する
    int m_lastInputWidth;
    int m_lastInputHeight;
    bool m_allowResolutionChange;
public:
    PipelineTaskInput(MFXVideoSession *mfxSession, QSVAllocator *allocator, int64_t endPts, int outMaxQueueSize, RGYInput *input, mfxVersion mfxVer, std::shared_ptr<RGYOpenCLContext> cl, std::shared_ptr<RGYLog> log)
        : PipelineTask(PipelineTaskType::INPUT, outMaxQueueSize, mfxSession, mfxVer, log), m_input(input), m_allocator(allocator), m_endPts(endPts), m_allocatorD3D11(IS_ALLOCATOR_D3D11(allocator)), m_cl(cl),
        m_lastInputWidth(0), m_lastInputHeight(0), m_allowResolutionChange(false) {

    };
    // リーダーが出力するフレームの解像度を得る
    // GetInputFrameInfo()のsrcWidth/srcHeightはcrop適用前の値だが、
    // このタスクは getInputCodec() == RGY_CODEC_UNKNOWN のときのみ生成される = リーダー側でcrop適用済みなので、
    // cropを差し引いた値がサーフェスに載る解像度となる (CQSVPipeline::InitFilters の cropRequired と同じ判定)
    std::pair<int, int> getReaderOutputResolution() {
        const auto inputFrameInfo = m_input->GetInputFrameInfo();
        return std::make_pair(
            inputFrameInfo.srcWidth  - inputFrameInfo.crop.e.left - inputFrameInfo.crop.e.right,
            inputFrameInfo.srcHeight - inputFrameInfo.crop.e.up   - inputFrameInfo.crop.e.bottom);
    }
    // 解像度変更を検出した場合にログを出す(変化した最初のフレームのみ)
    void printInputResolutionChange(const int newWidth, const int newHeight) {
        if (m_lastInputWidth != newWidth || m_lastInputHeight != newHeight) {
            if (m_lastInputWidth > 0) {
                PrintMes(RGY_LOG_DEBUG, _T("input frame surface resolution updated from %dx%d to %dx%d.\n"),
                    m_lastInputWidth, m_lastInputHeight, newWidth, newHeight);
            }
            m_lastInputWidth = newWidth;
            m_lastInputHeight = newHeight;
        }
    }
    void setAllowResolutionChange() { m_allowResolutionChange = true; }
    virtual ~PipelineTaskInput() {};
    virtual void setStopWatch() override {
        m_stopwatch = std::make_unique<PipelineTaskStopWatch>(
            std::vector<tstring>{ _T("getWorkSurf"), _T("allocatorLock"), _T("CLqueueMapBuffer"), _T("LoadNextFrame"), _T("allocatorUnLock"), _T("CLunmapBuffer") },
            std::vector<tstring>{_T("")}
        );
    }
    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override { return std::nullopt; };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; };
    // 後続がMFXサーフェスを要求する構成(input -> MFX VPP/encode)向けの読み込み経路
    RGY_ERR loadNextFrameMFX(PipelineTaskSurface& surfWork) {
        if (m_stopwatch) m_stopwatch->set(0);
        auto mfxSurf = surfWork.mfx()->surf();
        if (mfxSurf->Data.MemId) {
            // MFXReadWriteMidの使用はd3d11使用時のみにする必要がある
            // MFXReadWriteMidの寿命を考慮し、引数として渡す場所で三項演算子を使用する
            auto sts = m_allocator->Lock(m_allocator->pthis, (m_allocatorD3D11) ? (mfxMemId)MFXReadWriteMid(mfxSurf->Data.MemId, MFXReadWriteMid::write) : mfxSurf->Data.MemId, &(mfxSurf->Data));
            if (sts < MFX_ERR_NONE) {
                return err_to_rgy(sts);
            }
        }
        if (m_stopwatch) m_stopwatch->add(0, 1);
        auto err = m_input->LoadNextFrame(surfWork.frame());
        if (err != RGY_ERR_NONE) {
            //Unlockする必要があるので、ここに入ってもすぐにreturnしてはいけない
            if (err == RGY_ERR_MORE_DATA) { // EOF
                err = RGY_ERR_MORE_BITSTREAM; // EOF を PipelineTaskMFXDecode のreturnコードに合わせる
            } else {
                PrintMes(RGY_LOG_ERROR, _T("Error in reader: %s.\n"), get_err_mes(err));
            }
        }
        if (err == RGY_ERR_NONE) {
            const auto [readerWidth, readerHeight] = getReaderOutputResolution();
            printInputResolutionChange(readerWidth, readerHeight);
            // Info.Width/Heightは確保サイズなので触らない (下流の解像度検知はCropW/CropHを見ている)
            mfxSurf->Info.CropW = (mfxU16)readerWidth;
            mfxSurf->Info.CropH = (mfxU16)readerHeight;
        }
        if (m_stopwatch) m_stopwatch->add(0, 3);
        if (mfxSurf->Data.MemId) {
            // MFXReadWriteMid の使用はd3d11使用時のみにする必要がある
            // MFXReadWriteMidの寿命を考慮し、引数として渡す場所で三項演算子を使用する
            m_allocator->Unlock(m_allocator->pthis, (m_allocatorD3D11) ? (mfxMemId)MFXReadWriteMid(mfxSurf->Data.MemId, MFXReadWriteMid::write) : mfxSurf->Data.MemId, &(mfxSurf->Data));
        }
        if (m_stopwatch) m_stopwatch->add(0, 4);
        return err;
    }
    // 後続がOpenCLフィルタの構成(input -> OpenCL filter)向けの読み込み経路。プールされたCLフレームをmapしてreaderに書かせる
    RGY_ERR loadNextFrameCL(PipelineTaskSurface& surfWork) {
        if (m_stopwatch) m_stopwatch->set(0);
        auto clframe = surfWork.cl();
        const int surfaceWidth = clframe->frame.width;
        const int surfaceHeight = clframe->frame.height;
        // RGYCLFrameMap::mapがmapするバイト数はframe.width/heightから計算される。一方、このframeは
        // 後続へ現在の映像寸法を伝えるメタデータとしても使うため、解像度変更後は論理寸法に書き換えられている。
        // そのままmapすると、小さい解像度から再び大きくなったフレームに対し、readerがmap範囲外へ書き込む。
        // そこでmap中だけ物理確保寸法へ戻し、unmapが完了してからreaderの返した論理寸法を再設定する。
        //
        // ハマった点: CL_MEM_ALLOC_HOST_PTRではこの範囲外書き込みがすぐクラッシュせず、静かな画像破壊になることがある。
        // getWorkSurf()はプールから取り出すだけで論理寸法を確保寸法に戻さないため、この読み込み直前での復元を省いてはいけない。
        if (m_workSurfAllocHeight > 0
            && (clframe->frame.width != m_workSurfAllocWidth || clframe->frame.height != m_workSurfAllocHeight)) {
            clframe->frame.width = m_workSurfAllocWidth;
            clframe->frame.height = m_workSurfAllocHeight;
        }
        auto err = clframe->queueMapBuffer(m_cl->queue(), CL_MAP_WRITE); // CPUが書き込むためにMapする
        if (err != RGY_ERR_NONE) {
            clframe->frame.width = surfaceWidth;
            clframe->frame.height = surfaceHeight;
            PrintMes(RGY_LOG_ERROR, _T("Failed to map buffer: %s.\n"), get_err_mes(err));
            return err;
        }
        clframe->mapWait(); //すぐ終わるはず
        if (m_stopwatch) m_stopwatch->add(0, 2);
        auto mappedframe = clframe->mappedHost();
        err = m_input->LoadNextFrame(mappedframe);
        if (err != RGY_ERR_NONE) {
            //Unlockする必要があるので、ここに入ってもすぐにreturnしてはいけない
            if (err == RGY_ERR_MORE_DATA) { // EOF
                err = RGY_ERR_MORE_BITSTREAM; // EOF を PipelineTaskMFXDecode のreturnコードに合わせる
            } else {
                PrintMes(RGY_LOG_ERROR, _T("Error in reader: %s.\n"), get_err_mes(err));
            }
        }
        if (m_stopwatch) m_stopwatch->add(0, 3);
        clframe->setPropertyFrom(mappedframe);
        auto clerr = clframe->unmapBuffer();
        if (clerr != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to unmap buffer: %s.\n"), get_err_mes(err));
            if (err == RGY_ERR_NONE) {
                err = clerr;
            }
        }
        // 解像度の反映はunmap後に行う。map/unmapの両方を同じ物理確保寸法で揃えるため。
        // エラー時は下流に中途半端な解像度を残さないよう、入ってきたときの解像度に戻す。
        if (err == RGY_ERR_NONE) {
            const auto [readerWidth, readerHeight] = getReaderOutputResolution();
            printInputResolutionChange(readerWidth, readerHeight);
            clframe->frame.width = readerWidth;
            clframe->frame.height = readerHeight;
        } else {
            clframe->frame.width = surfaceWidth;
            clframe->frame.height = surfaceHeight;
        }
        if (m_stopwatch) m_stopwatch->add(0, 5);
        return err;
    }
    RGY_ERR LoadNextFrameSys(PipelineTaskSurface& surfWork) {
        auto *sys = surfWork.sys();
        if (!sys) return RGY_ERR_UNSUPPORTED;
        // 再利用する面の論理寸法を、読み込み中は確保寸法へ戻す。
        sys->setResolution(m_workSurfAllocWidth, m_workSurfAllocHeight);
        auto err = m_input->LoadNextFrame(sys);
        if (err == RGY_ERR_MORE_DATA) return RGY_ERR_MORE_BITSTREAM;
        if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Error in reader: %s.\n"), get_err_mes(err));
            return err;
        }
        const auto [readerWidth, readerHeight] = getReaderOutputResolution();
        if (!m_allowResolutionChange && (readerWidth != m_workSurfAllocWidth || readerHeight != m_workSurfAllocHeight)) {
            PrintMes(RGY_LOG_ERROR, _T("Input resolution changed from %dx%d to %dx%d, but OpenCL is unavailable for VA-API resolution normalization.\n"),
                m_workSurfAllocWidth, m_workSurfAllocHeight, readerWidth, readerHeight);
            return RGY_ERR_UNSUPPORTED;
        }
        printInputResolutionChange(readerWidth, readerHeight);
        sys->setResolution(readerWidth, readerHeight);
        return RGY_ERR_NONE;
    }
    virtual RGY_ERR sendFrame([[maybe_unused]] std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (m_stopwatch) m_stopwatch->set(0);
        auto surfWork = getWorkSurf();
        if (surfWork == nullptr) {
            PrintMes(RGY_LOG_ERROR, _T("failed to get work surface for input.\n"));
            return RGY_ERR_NOT_ENOUGH_BUFFER;
        }
        if (m_stopwatch) m_stopwatch->add(0, 0);
        auto err = surfWork.sys() ? LoadNextFrameSys(surfWork)
            : ((surfWork.mfx() != nullptr) ? loadNextFrameMFX(surfWork) : loadNextFrameCL(surfWork));
        if (err == RGY_ERR_NONE) {
            if (m_endPts >= 0
                && (int64_t)surfWork.frame()->timestamp() != AV_NOPTS_VALUE // timestampが設定されていない場合は無視
                && (int64_t)surfWork.frame()->timestamp() >= m_endPts) { // m_endPtsは含まないようにする(重要)
                return RGY_ERR_MORE_BITSTREAM; //入力ビットストリームは終了
            }
            surfWork.frame()->setInputFrameId(m_inFrames++);
            m_outQeueue.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, surfWork, nullptr));
        }
        return err;
    }
    virtual RGY_ERR getOutputFrameInfo(mfxFrameInfo& info) override {
        auto frameInfo = m_input->GetInputFrameInfo();
        info = frameinfo_rgy_to_enc(frameInfo);
        return RGY_ERR_NONE;
    }
};

#if ENABLE_VAAPI
class PipelineTaskVAAPIEncode : public PipelineTask {
    RGY_CODEC m_encCodec;
    bool m_aud;
    RGYTimecode *m_timecode;
    RGYTimestamp *m_encTimestamp;
    rgy_rational<int> m_outputTimebase;
    const RGYHDR10Plus *m_hdr10plus;
    const DOVIRpu *m_doviRpu;
    RGY_ERR registerEncodeFrame(RGYFrame *frame, int64_t pts, int64_t duration, int inputFrameId) {
        if (inputFrameId < 0) {
            PrintMes(RGY_LOG_ERROR, _T("Invalid inputFrameId: %d.\n"), inputFrameId);
            return RGY_ERR_UNKNOWN;
        }
        std::vector<std::shared_ptr<RGYFrameData>> metadatalist;
        if ((m_encCodec == RGY_CODEC_HEVC || m_encCodec == RGY_CODEC_AV1) && frame) {
            metadatalist = frame->dataList();
            if (m_hdr10plus) {
                // 外部からHDR10+を読み込む場合、metadatalist 内のHDR10+の削除
                metadatalist.erase(std::remove_if(metadatalist.begin(), metadatalist.end(), [](const auto& data) {
                    return data->dataType() == RGY_FRAME_DATA_HDR10PLUS;
                }), metadatalist.end());
            }
            if (m_doviRpu) {
                // 外部からdoviを読み込む場合、metadatalist 内のdovi rpuの削除
                metadatalist.erase(std::remove_if(metadatalist.begin(), metadatalist.end(), [](const auto& data) {
                    return data->dataType() == RGY_FRAME_DATA_DOVIRPU;
                }), metadatalist.end());
            }
        }
        if (m_timecode) m_timecode->write(pts, m_outputTimebase);
        // QSV の出力 writer は、登録時刻と期間を HW_NATIVE_TIMEBASE として扱う。
        const auto nativeTimebase = rgy_rational<int>(1, HW_TIMEBASE);
        m_encTimestamp->add(rational_rescale(pts, m_outputTimebase, nativeTimebase), inputFrameId, m_inFrames,
            rational_rescale(duration, m_outputTimebase, nativeTimebase), metadatalist);
        m_inFrames++;
        //エンコーダまでたどり着いたフレームについてはdataListを解放
        if (frame) frame->clearDataList();
        return RGY_ERR_NONE;
    }
    RGYEncoderVA *m_encoder;
    RGY_ERR m_receiveStatus;
    bool m_drainSent;
    std::deque<std::unique_ptr<PipelineTaskOutput>> m_pendingFrames;
public:
    PipelineTaskVAAPIEncode(RGYEncoderVA *enc, RGY_CODEC codec, bool aud, int outMaxQueueSize,
        RGYTimecode *timecode, RGYTimestamp *encTimestamp, rgy_rational<int> outputTimebase,
        const RGYHDR10Plus *hdr10plus, const DOVIRpu *doviRpu, std::shared_ptr<RGYLog> log)
        : PipelineTask(PipelineTaskType::VAAPIENC, outMaxQueueSize, nullptr, mfxVersion{ 0 }, log),
            m_encCodec(codec), m_aud(aud), m_timecode(timecode), m_encTimestamp(encTimestamp), m_outputTimebase(outputTimebase),
            m_hdr10plus(hdr10plus), m_doviRpu(doviRpu), m_encoder(enc), m_receiveStatus(RGY_ERR_NONE), m_drainSent(false), m_pendingFrames() {}
    virtual void setStopWatch() override {
        m_stopwatch = std::make_unique<PipelineTaskStopWatch>(
            std::vector<tstring>{ _T("eventReady"), _T("SubmitInput"), _T("Drain") },
            std::vector<tstring>{ _T("Receive") }
        );
    }
    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override {
        if (!m_encoder) return std::nullopt;
        mfxFrameAllocRequest request = {};
        const auto csp = m_encoder->bitdepth() > 8 ? RGY_CSP_P010 : RGY_CSP_NV12;
        request.Info = frameinfo_rgy_to_enc(RGYFrameInfo(m_encoder->width(), m_encoder->height(), csp,
            m_encoder->bitdepth(), RGY_PICSTRUCT_FRAME, RGY_MEM_TYPE_CPU), { 0, 1 }, { 1, 1 }, 1);
        return request;
    }
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; }
    virtual RGY_ERR getOutputFrameInfo(mfxFrameInfo& info) override {
        auto request = requiredSurfIn();
        if (!request) return RGY_ERR_NOT_INITIALIZED;
        info = request->Info;
        return RGY_ERR_NONE;
    }
    RGY_ERR queueBitstream(std::shared_ptr<RGYBitstream>& bs) {
        if (m_aud && m_encCodec == RGY_CODEC_HEVC) {
            // Intel VA の HEVC aud=1 では、実測で P フレームの Annex B 区切りが壊れた。
            // FFmpeg 側の AUD を無効にした経路に、I/P/B を許す pic_type=2 の AUD を補う。
            static const uint8_t aud[] = { 0, 0, 0, 1, 0x46, 0x01, 0x50 };
            std::vector<uint8_t> packet;
            try {
                packet.insert(packet.end(), std::begin(aud), std::end(aud));
                packet.insert(packet.end(), bs->data(), bs->data() + bs->size());
            } catch (const std::bad_alloc&) {
                return RGY_ERR_MEMORY_ALLOC;
            }
            const auto err = bs->copy(packet.data(), packet.size());
            if (err != RGY_ERR_NONE) return err;
        }
        // エンコーダ内部は outputTimebase、既存 QSV writer との受け渡しは 90 kHz にそろえる。
        const auto nativeTimebase = rgy_rational<int>(1, HW_TIMEBASE);
        if (bs->pts() != AV_NOPTS_VALUE) {
            bs->setPts(rational_rescale(bs->pts(), m_outputTimebase, nativeTimebase));
        }
        // writer に videoDelay から DTS を生成させ、最初の packet DTS による上書きを防ぐ。
        bs->setDts(MFX_TIMESTAMP_UNKNOWN);
        m_outQeueue.push_back(std::make_unique<PipelineTaskOutputBitstream>(nullptr, std::move(bs), nullptr));
        return RGY_ERR_NONE;
    }
    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (m_stopwatch) m_stopwatch->set(0);
        const bool drain = frame == nullptr;
        if (frame && frame->type() != PipelineTaskOutputType::SURFACE) return RGY_ERR_UNSUPPORTED;
        if (frame) {
            auto *surface = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
            if (!surface || !surface->surf().sys()) return RGY_ERR_UNSUPPORTED;
            m_pendingFrames.push_back(std::move(frame));
        }
        auto submitAndCollect = [&](RGYFrame *submitFrame) {
            for (;;) {
                if (m_stopwatch) m_stopwatch->set(0);
                auto err = m_encoder->submit(submitFrame);
                if (m_stopwatch) m_stopwatch->add(0, 1);
                if (err != RGY_ERR_MORE_DATA) return err;
                bool received = false;
                for (;;) {
                    std::shared_ptr<RGYBitstream> bs;
                    err = m_encoder->receive(bs);
                    if (err == RGY_ERR_MORE_DATA) break;
                    if (err == RGY_ERR_MORE_BITSTREAM) return RGY_ERR_DEVICE_FAILED;
                    if (err != RGY_ERR_NONE) return err;
                    received = true;
                    err = queueBitstream(bs);
                    if (err != RGY_ERR_NONE) return err;
                }
                if (!received) return RGY_ERR_DEVICE_FAILED;
            }
        };
        while (!m_pendingFrames.empty()) {
            bool ready = false;
            auto err = m_pendingFrames.front()->isDependReady(ready);
            if (err != RGY_ERR_NONE) return err;
            if (!ready) {
                // 未完了の DtoH 出力を溜めすぎると、OpenCL が出力面の空きを待ち、
                // このタスクへ制御が戻らず循環待ちになる。最小4枚の出力プールでも
                // OpenCL 側のキューと次の出力用の面が残るよう、2枚目で待って保留を最大1枚に戻す。
                if (!drain && m_pendingFrames.size() < 2) break;
                std::this_thread::yield();
                continue;
            }
            auto pending = std::move(m_pendingFrames.front());
            m_pendingFrames.pop_front();
            pending->depend_clear();
            auto *surface = dynamic_cast<PipelineTaskOutputSurf *>(pending.get());
            if (!surface || !surface->surf().sys()) return RGY_ERR_UNSUPPORTED;
            auto *input = surface->surf().frame();
            if (input->width() != m_encoder->width() || input->height() != m_encoder->height()) {
                PrintMes(RGY_LOG_ERROR, _T("Input resolution changed from %dx%d to %dx%d, which is not supported by VA-API yet.\n"),
                    m_encoder->width(), m_encoder->height(), input->width(), input->height());
                return RGY_ERR_UNSUPPORTED;
            }
            err = registerEncodeFrame(input, input->timestamp(), input->duration(), input->inputFrameId());
            if (err != RGY_ERR_NONE) return err;
            if (m_stopwatch) m_stopwatch->add(0, 0);
            err = submitAndCollect(input);
            if (err != RGY_ERR_NONE) return err;
        }
        if (drain && m_pendingFrames.empty() && !m_drainSent) {
            if (m_stopwatch) m_stopwatch->add(0, 0);
            if (m_stopwatch) m_stopwatch->set(0);
            auto err = submitAndCollect(nullptr);
            if (err != RGY_ERR_NONE) return err;
            m_drainSent = true;
            if (m_stopwatch) m_stopwatch->add(0, 2);
        }
        if (m_stopwatch) m_stopwatch->add(0, 0);
        if (m_stopwatch) m_stopwatch->set(1);
        for (;;) {
            std::shared_ptr<RGYBitstream> bs;
            auto err = m_encoder->receive(bs);
            if (err == RGY_ERR_MORE_DATA) break;
            if (err == RGY_ERR_MORE_BITSTREAM) {
                m_receiveStatus = RGY_ERR_MORE_DATA;
                break;
            }
            if (err != RGY_ERR_NONE) return err;
            err = queueBitstream(bs);
            if (err != RGY_ERR_NONE) return err;
        }
        if (m_stopwatch) m_stopwatch->add(1, 0);
        return (m_drainSent && m_receiveStatus == RGY_ERR_MORE_DATA) ? RGY_ERR_MORE_DATA : RGY_ERR_NONE;
    }
};
#endif

class PipelineTaskMFXDecode : public PipelineTask {
protected:
    struct FrameFlags {
        int64_t timestamp;
        RGY_FRAME_FLAGS flags;

        FrameFlags() : timestamp(AV_NOPTS_VALUE), flags(RGY_FRAME_FLAG_NONE) {};
        FrameFlags(int64_t pts, RGY_FRAME_FLAGS f) : timestamp(pts), flags(f) {};
    };
    MFXVideoDECODE *m_dec;
    mfxVideoParam& m_mfxDecParams;
    RGYInput *m_input;
    bool m_skipAV1C;
    bool m_getNextBitstream;
    int m_decFrameOutCount;
    int m_decRemoveRemainingBytesWarnCount; // removing %d bytes from input bitstream not read by decoder の表示回数
    //前回のデコード出力解像度。--avhwでの解像度変更検知ログ用で、追従処理そのものは後段(MFX VPP / OpenCLフィルタ)で行う
    mfxU16 m_prevOutputCropWidth;
    mfxU16 m_prevOutputCropHeight;
    // 0: 上限寸法のままデコード, 2: デコーダを実シーケンス寸法で再初期化済み。
    // 再初期化の回数では制限しない。放送TSは1920→1280→1920のように2回以上変わる。
    // 対象はSandy BridgeとIvy Bridge。Haswell以降は上限寸法のInitのまま問題なく、ここは0のまま終わる。
    int m_decSizeFallback;
    bool m_decSubmitValid;
    mfxFrameInfo m_decSubmitInfo;
    int64_t m_firstPts;
    bool m_gotFirstPts;
    int64_t m_endPts; // 並列処理時用の終了時刻 (この時刻は含まないようにする) -1の場合は制限なし(最後まで)
    RGYBitstream m_decInputBitstream;
    RGYQueueMPMP<RGYFrameDataMetadata*> m_queueHDR10plusMetadata;
    RGYQueueMPMP<FrameFlags> m_dataFlag;
    // MPEG-2はシーケンスヘッダだけを先に渡すと DecodeFrameAsync が消費せず MORE_DATA を返す。
    // 未消費バイトを捨てると、次のシーケンスヘッダ(次GOP)まで絵が出ない。ヘッダは最初の絵と一緒に渡す。
    RGYBitstream m_mpeg2Header;
    bool m_mpeg2AppendNext;
    int m_mpeg2AppendCount;
    enum : mfxU32 {
        MPEG2_DEC_HOLD_MAX_BYTES = 2u * 1024u * 1024u
    };
    enum : int {
        MPEG2_DEC_HOLD_MAX_APPEND = 2
    };
public:
    PipelineTaskMFXDecode(MFXVideoSession *mfxSession, int outMaxQueueSize, MFXVideoDECODE *mfxdec, mfxVideoParam& decParams, bool skipAV1C, int64_t endPts, RGYInput *input, mfxVersion mfxVer, std::shared_ptr<RGYLog> log)
        : PipelineTask(PipelineTaskType::MFXDEC, outMaxQueueSize, mfxSession, mfxVer, log), m_dec(mfxdec), m_mfxDecParams(decParams), m_input(input), m_skipAV1C(skipAV1C), m_getNextBitstream(true), m_decFrameOutCount(0), m_decRemoveRemainingBytesWarnCount(0), m_prevOutputCropWidth(0), m_prevOutputCropHeight(0), m_decSizeFallback(0), m_decSubmitValid(false), m_decSubmitInfo(), m_firstPts(0), m_gotFirstPts(false), m_endPts(endPts), m_decInputBitstream(), m_queueHDR10plusMetadata(), m_dataFlag(), m_mpeg2Header(), m_mpeg2AppendNext(false), m_mpeg2AppendCount(0) {
        m_decInputBitstream.init(AVCODEC_READER_INPUT_BUF_SIZE);
        m_dataFlag.init();
        //TimeStampはQSVに自動的に計算させる
        m_decInputBitstream.setPts(MFX_TIMESTAMP_UNKNOWN);
        //ヘッダーがあれば読み込んでおく。MPEG-2は絵が揃ってから先頭に付ける。
        if (input) {
            if (m_mfxDecParams.mfx.CodecId == MFX_CODEC_MPEG2) {
                if (input->GetHeader(&m_mpeg2Header) != RGY_ERR_NONE || m_mpeg2Header.size() == 0) {
                    m_mpeg2Header.clear();
                }
            } else {
                input->GetHeader(&m_decInputBitstream);
            }
        }
        m_queueHDR10plusMetadata.init(256);
    };
    virtual ~PipelineTaskMFXDecode() {
        m_queueHDR10plusMetadata.close([](RGYFrameDataMetadata **ptr) { if (*ptr) { delete *ptr; *ptr = nullptr; }; });
        m_decInputBitstream.clear();
        m_mpeg2Header.clear();
    };
    void setDec(MFXVideoDECODE *mfxdec) { m_dec = mfxdec; };
    virtual void setStopWatch() override {
        m_stopwatch = std::make_unique<PipelineTaskStopWatch>(
            std::vector<tstring>{ _T("LoadNextFrame"), _T("getWorkSurf"), _T("DecodeFrameAsync"), _T("DecoderBusy"), _T("PushQueue") },
            std::vector<tstring>{_T("")}
        );
    }

    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override { return std::nullopt; };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override {
        mfxFrameAllocRequest allocRequest = { 0 };
        auto err = err_to_rgy(m_dec->QueryIOSurf(&m_mfxDecParams, &allocRequest));
        if (err < RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("  Failed to get required buffer size for %s: %s\n"), getPipelineTaskTypeName(m_type), get_err_mes(err));
            return std::nullopt;
        } else if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_WARN, _T("  surface alloc request for %s: %s\n"), getPipelineTaskTypeName(m_type), get_err_mes(err));
        }
        PrintMes(RGY_LOG_DEBUG, _T("  %s required buffer: %d [%s]\n"), getPipelineTaskTypeName(m_type), allocRequest.NumFrameSuggested, qsv_memtype_str(allocRequest.Type).c_str());
        return std::optional<mfxFrameAllocRequest>(allocRequest);
    }
    virtual RGY_ERR getOutputFrameInfo(mfxFrameInfo& info) override {
        info = m_mfxDecParams.mfx.FrameInfo;
        return RGY_ERR_NONE;
    }
    //データを使用すると、bitstreamのsizeを0にする
    //これを確認すること
    RGY_ERR sendFrame(RGYBitstream *bitstream) {
        if (bitstream) {
            //m_DecInputBitstream.size() > 0のときにbitstreamを連結してしまうと
            //環境によっては正常にフレームが取り出せなくなることがある
            //MPEG-2でシーケンスヘッダだけが残っているときだけ、次のアクセスユニットを後ろへ足す
            if (m_getNextBitstream && (m_decInputBitstream.size() <= 1 || m_mpeg2AppendNext)) {
                if (m_mpeg2AppendNext && m_decInputBitstream.size() > 1) {
                    appendHeldMpeg2Packet(bitstream);
                } else {
                    m_decInputBitstream.append(bitstream);
                    m_decInputBitstream.setPts(bitstream->pts());
                }
                bitstream->setSize(0);
                bitstream->setOffset(0);
            }
        } else {
            //bitstream == nullptrの場合はflush
            //ただ、m_decInputBitstreamにデータが残っている場合はまずそちらを転送する
            if (m_mpeg2AppendNext && countMpeg2StartCode(&m_decInputBitstream.bitstream(), 0x00, 1) == 0) {
                m_decInputBitstream.setSize(0);
                m_decInputBitstream.setOffset(0);
            }
            m_mpeg2AppendNext = false;
            if (m_decInputBitstream.size() == 0) {
                m_getNextBitstream = false; // m_decInputBitstreamのデータがなくなったらflushさせる
            }
        }
        return sendBitstream();
    }
    virtual RGY_ERR sendFrame([[maybe_unused]] std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (m_stopwatch) m_stopwatch->set(0);
        if (m_getNextBitstream
            //m_DecInputBitstream.size() > 0のときにbitstreamを連結してしまうと
            //環境によっては正常にフレームが取り出せなくなることがある
            //これを避けるため、m_DecInputBitstream.size() == 0のときのみbitstreamを取得する
            //これにより GetNextFrame / SetNextFrame の回数が異常となり、
            //GetNextFrameのロックが抜けれらなくなる場合がある。
            //HWデコード時、本来GetNextFrameのロックは必要ないので、
            //これを無視する実装も併せて行った。
            //MPEG-2で未消費のシーケンスヘッダを保持しているときだけ、sizeが残っていても次を連結する。
            && (m_decInputBitstream.size() <= 1 || m_mpeg2AppendNext)) {
            auto ret = m_input->LoadNextFrame(nullptr);
            if (ret != RGY_ERR_NONE && ret != RGY_ERR_MORE_DATA && ret != RGY_ERR_MORE_BITSTREAM) {
                PrintMes(RGY_LOG_ERROR, _T("Error in reader: %s.\n"), get_err_mes(ret));
                return ret;
            }
            const bool appendHeld = m_mpeg2AppendNext && m_decInputBitstream.size() > 1;
            if (appendHeld) {
                RGYBitstream next = RGYBitstreamInit();
                ret = m_input->GetNextBitstream(&next);
                if (ret == RGY_ERR_MORE_BITSTREAM) {
                    m_getNextBitstream = false;
                    m_mpeg2AppendNext = false;
                    if (countMpeg2StartCode(&m_decInputBitstream.bitstream(), 0x00, 1) == 0) {
                        m_decInputBitstream.setSize(0);
                        m_decInputBitstream.setOffset(0);
                    }
                    next.clear();
                    return ret; //入力ビットストリームは終了
                }
                if (ret != RGY_ERR_NONE) {
                    next.clear();
                    PrintMes(RGY_LOG_ERROR, _T("Error on getting video bitstream: %s.\n"), get_err_mes(ret));
                    return ret;
                }
                appendHeldMpeg2Packet(&next);
                const auto flags = FrameFlags(m_decInputBitstream.pts(), (RGY_FRAME_FLAGS)next.dataflag());
                m_dataFlag.push(flags);
                next.clear();
            } else {
            //この関数がMFX_ERR_NONE以外を返せば、入力ビットストリームは終了
            ret = m_input->GetNextBitstream(&m_decInputBitstream);
            if (ret == RGY_ERR_MORE_BITSTREAM) {
                m_getNextBitstream = false;
                return ret; //入力ビットストリームは終了
            }
            if (ret != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Error on getting video bitstream: %s.\n"), get_err_mes(ret));
                return ret;
            }
            for (auto& frameData : m_decInputBitstream.getFrameDataList()) {
                if (frameData->dataType() == RGY_FRAME_DATA_HDR10PLUS) {
                    auto ptr = dynamic_cast<RGYFrameDataHDR10plus*>(frameData);
                    if (ptr) {
                        m_queueHDR10plusMetadata.push(new RGYFrameDataHDR10plus(*ptr));
                    }
                } else if (frameData->dataType() == RGY_FRAME_DATA_DOVIRPU) {
                    auto ptr = dynamic_cast<RGYFrameDataDOVIRpu*>(frameData);
                    if (ptr) {
                        m_queueHDR10plusMetadata.push(new RGYFrameDataDOVIRpu(*ptr));
                    }
                }
            }
            const auto flags = FrameFlags(m_decInputBitstream.pts(), (RGY_FRAME_FLAGS)m_decInputBitstream.dataflag());
            m_dataFlag.push(flags);
            }
        }
        if (m_stopwatch) m_stopwatch->add(0, 0);
        return sendBitstream();
    }
protected:
    void applyDecSubmitInfo(mfxFrameSurface1 *surf) const {
        if (!surf || !m_decSubmitValid) return;
        surf->Info.Width = m_decSubmitInfo.Width;
        surf->Info.Height = m_decSubmitInfo.Height;
        surf->Info.CropX = m_decSubmitInfo.CropX;
        surf->Info.CropY = m_decSubmitInfo.CropY;
        surf->Info.CropW = m_decSubmitInfo.CropW;
        surf->Info.CropH = m_decSubmitInfo.CropH;
        surf->Info.AspectRatioW = m_decSubmitInfo.AspectRatioW;
        surf->Info.AspectRatioH = m_decSubmitInfo.AspectRatioH;
        if (m_decSubmitInfo.PicStruct) surf->Info.PicStruct = m_decSubmitInfo.PicStruct;
    }
    void storeDecSubmitInfo(const mfxFrameInfo& info) {
        m_decSubmitInfo.Width = info.Width;
        m_decSubmitInfo.Height = info.Height;
        m_decSubmitInfo.CropX = info.CropX;
        m_decSubmitInfo.CropY = info.CropY;
        m_decSubmitInfo.CropW = info.CropW;
        m_decSubmitInfo.CropH = info.CropH;
        m_decSubmitInfo.AspectRatioW = info.AspectRatioW;
        m_decSubmitInfo.AspectRatioH = info.AspectRatioH;
        m_decSubmitInfo.PicStruct = info.PicStruct;
        m_decSubmitValid = info.Width > 0 && info.Height > 0;
        m_workSurfs.setMfxInfoFrom(m_decSubmitInfo);
    }
    bool frameInfoGeometryDiffers(const mfxFrameInfo& a, const mfxFrameInfo& b) const {
        return a.Width != b.Width || a.Height != b.Height || a.CropW != b.CropW || a.CropH != b.CropH;
    }
    bool readBitstreamFrameInfo(mfxBitstream *bitstream, mfxFrameInfo& info) {
        mfxVideoParam headerParam = {};
        headerParam.mfx.CodecId = m_mfxDecParams.mfx.CodecId;
        headerParam.IOPattern = m_mfxDecParams.IOPattern;
        const auto hdrSts = m_dec->DecodeHeader(bitstream, &headerParam);
        if (hdrSts < MFX_ERR_NONE || headerParam.mfx.FrameInfo.Width == 0 || headerParam.mfx.FrameInfo.Height == 0) {
            return false;
        }
        info = headerParam.mfx.FrameInfo;
        return true;
    }
    // デコード結果を出力キューへ載せる。endPtsに達したらtrue。
    // syncPがnullの場合は、デコーダClose前にSyncOperation済みである前提。
    bool pushDecodedSurface(mfxFrameSurface1 *surfDecOut, mfxSyncPoint syncP) {
        if (surfDecOut == nullptr) return false;
        if (surfDecOut->Info.CropW != m_prevOutputCropWidth || surfDecOut->Info.CropH != m_prevOutputCropHeight) {
            PrintMes(RGY_LOG_DEBUG, _T("decoder output resolution changed: %dx%d -> %dx%d.\n"),
                (int)m_prevOutputCropWidth, (int)m_prevOutputCropHeight,
                (int)surfDecOut->Info.CropW, (int)surfDecOut->Info.CropH);
            m_prevOutputCropWidth = surfDecOut->Info.CropW;
            m_prevOutputCropHeight = surfDecOut->Info.CropH;
        }
        const int64_t surfDecOutTimestamp = (int64_t)surfDecOut->Data.TimeStamp;
        if (m_endPts >= 0 && surfDecOutTimestamp >= m_endPts) {
            m_getNextBitstream = false;
            return true;
        }
        // 最初のフレームはOpenGOPのBフレームのために投入フレーム以前のデータの場合があるので、その場合はフレームを無視する
        if (m_gotFirstPts && m_firstPts > surfDecOutTimestamp && m_decFrameOutCount == 0) {
            return false;
        }
        auto taskSurf = useTaskSurf(surfDecOut);
        const auto picstruct = taskSurf.mfx()->surf()->Info.PicStruct;
        auto flags = RGY_FRAME_FLAG_NONE;
        // RFFの場合、MFX_PICSTRUCT_PROGRESSIVEに加えて、MFX_PICSTRUCT_FIELD_TFFまたはMFX_PICSTRUCT_FIELD_BFF、MFX_PICSTRUCT_FIELD_REPEATEDが立っている
        // picstructにはprogressiveを設定し、flagsにRFF関係の情報を設定しなおす
        // この情報の取得には、m_mfxDecParams.mfx.ExtendedPicStruct = 1 としてデコーダを初期化する必要がある
        if ((picstruct & MFX_PICSTRUCT_PROGRESSIVE) && (picstruct & (MFX_PICSTRUCT_FIELD_TFF | MFX_PICSTRUCT_FIELD_BFF))) {
            taskSurf.frame()->setPicstruct(RGY_PICSTRUCT_FRAME);
            if (picstruct & MFX_PICSTRUCT_FIELD_REPEATED) {
                flags |= RGY_FRAME_FLAG_RFF;
            }
        }
        if (picstruct & MFX_PICSTRUCT_FIELD_TFF) {
            flags |= RGY_FRAME_FLAG_RFF_TFF;
        }
        if (picstruct & MFX_PICSTRUCT_FIELD_BFF) {
            flags |= RGY_FRAME_FLAG_RFF_BFF;
        }
        taskSurf.frame()->setInputFrameId(m_decFrameOutCount++);
        if (getDataFlag(surfDecOutTimestamp) & RGY_FRAME_FLAG_RFF) {
            flags |= RGY_FRAME_FLAG_RFF;
        }
        taskSurf.frame()->setFlags(flags);
        taskSurf.frame()->setDuration(0); // QSVはdurationを返さない
        taskSurf.frame()->clearDataList();
        if (auto data = getMetadata(RGY_FRAME_DATA_HDR10PLUS, surfDecOutTimestamp); data) {
            taskSurf.frame()->dataList().push_back(data);
        }
        if (auto data = getMetadata(RGY_FRAME_DATA_DOVIRPU, surfDecOutTimestamp); data) {
            taskSurf.frame()->dataList().push_back(data);
        }
        m_outQeueue.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, taskSurf, syncP));
        return false;
    }
    // Sandy/Ivyで解像度が変わるたびにデコーダをCloseする前の排出。失敗時は-1。
    // Closeは未完了の同期点を無効にし、デコーダ内部に残ったフレーム(並び替えで数枚)を捨てる。
    // これを省略すると切り替えの回数だけフレームが欠け、Haswell以降(再初期化しない側)と枚数が揃わない。
    // 手順は、キューに出したフレームを先にSyncOperationして同期点を消し、続いてbitstream=NULLの
    // DecodeFrameAsyncで内部残留を出し切ってから同期する。NULLでの排出はビットストリーム位置を動かさない。
    int drainDecoderBeforeReinit() {
        for (auto& queued : m_outQeueue) {
            if (const auto err = syncOutput(queued.get()); err != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("DecodeFrameAsync: failed to sync queued output before decoder reinit: %s.\n"), get_err_mes(err));
                return -1;
            }
        }
        int drained = 0;
        for (int i = 0; i < 64; i++) {
            auto work = getWorkSurf();
            if (work == nullptr) return -1;
            auto mfxWork = work.mfx()->surf();
            if (m_decSubmitValid) {
                applyDecSubmitInfo(mfxWork);
            }
            mfxWork->Data.TimeStamp = (mfxU64)MFX_TIMESTAMP_UNKNOWN;
            mfxWork->Data.DataFlag |= MFX_FRAMEDATA_ORIGINAL_TIMESTAMP;
            mfxStatus sts = MFX_ERR_NONE;
            mfxSyncPoint syncP = nullptr;
            mfxFrameSurface1 *surfOut = nullptr;
            for (int busy = 0; ; busy++) {
                syncP = nullptr;
                surfOut = nullptr;
                sts = m_dec->DecodeFrameAsync(nullptr, mfxWork, &surfOut, &syncP);
                if (sts != MFX_WRN_DEVICE_BUSY) break;
                if (busy > 1024) {
                    PrintMes(RGY_LOG_ERROR, _T("DecodeFrameAsync: device busy while draining decoder.\n"));
                    return -1;
                }
                sleep_hybrid(busy);
            }
            if (sts == MFX_ERR_MORE_SURFACE) continue;
            if (sts == MFX_ERR_MORE_DATA || sts < MFX_ERR_NONE) break;
            if (!surfOut || !syncP) break;
            const auto syncSts = m_mfxSession->SyncOperation(syncP, MSDK_WAIT_INTERVAL);
            if (syncSts < MFX_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("DecodeFrameAsync: failed to sync drained frame: %s.\n"), get_err_mes(syncSts));
                return -1;
            }
            if (pushDecodedSurface(surfOut, nullptr)) break;
            drained++;
        }
        return drained;
    }
    // MFX_ERR_INCOMPATIBLE_VIDEO_PARAMのとき、ビットストリームの実寸へデコーダを作り直せるならtrue。
    //
    // なぜ必要か:
    // --adapt-resolutionは、後から現れる最大解像度までデコーダInitのWidth/Heightと入力サーフェスを
    // 広げておく。Haswell以降はこのWidth/Heightをシーケンス上限とみなすので、上限以内なら
    // DecodeFrameAsyncが成功し、出力サーフェスのCropだけが変わる。追加の再初期化は要らない。
    // Sandy BridgeとIvy Bridgeは同じWidth/Heightを「現在の符号化寸法」として検査する。
    // 初期化寸法とビットストリームが違う最初の1枚でも、途中でシーケンスヘッダの寸法が変わった
    // 枚でも、DecodeFrameAsyncがMFX_ERR_INCOMPATIBLE_VIDEO_PARAMを返してデコードが止まる。
    // 確認したのはSandy Bridge (Media SDK API 1.04)。Ivy Bridgeも同じ世代差の対象で、
    // Haswell以降は従来の上限Initだけで問題になっていない。
    //
    // 対応は、確保済みの大きいプールはそのままに、デコーダだけを実シーケンスのWidth/Height/Cropで
    // CloseしてからInitし直す。渡すサーフェスInfoも実寸へ合わせる。使用中サーフェスのCropは
    // setMfxInfoFromが触らない。実寸が確保サイズを超える場合は再初期化せず失敗させる。
    //
    // 新しいヘッダの探し方:
    // DecodeFrameAsyncが止めた「呼び出し後」の位置を先にDecodeHeaderする。呼び出し前のoffsetへ
    // 戻してから読むと、同じバッファ内の古いシーケンスヘッダに当たり、寸法が変わっていないと
    // 誤認して再初期化しない。その結果、最初の切り替えで停止した。戻り位置でも違う寸法が
    // 得られないときは、保存してある範囲の後続にあるMPEG-2シーケンス開始符号(00 00 01 B3)を探す。
    // 今回問題になった放送TSはMPEG-2だった。他コーデックは呼び出し後位置のDecodeHeaderが本線。
    //
    // Closeの前にdrainDecoderBeforeReinitで古いシーケンスの滞留フレームを出す。出さずに閉じると
    // 切り替えごとにそのフレームが失われる。再初期化の回数に上限は設けない。
    bool alignDecoderToBitstream(mfxBitstream *bitstream, mfxFrameSurface1 *surf, mfxU32 savedOffset, mfxU32 savedLength) {
        if (!bitstream || !m_dec || bitstream->Data == nullptr) return false;
        const mfxU32 currentOffset = bitstream->DataOffset;
        const mfxU32 currentLength = bitstream->DataLength;
        mfxFrameInfo src = {};
        bool found = readBitstreamFrameInfo(bitstream, src) && frameInfoGeometryDiffers(src, m_mfxDecParams.mfx.FrameInfo);
        if (!found) {
            bitstream->DataOffset = savedOffset;
            bitstream->DataLength = savedLength;
            found = readBitstreamFrameInfo(bitstream, src) && frameInfoGeometryDiffers(src, m_mfxDecParams.mfx.FrameInfo);
        }
        if (!found && bitstream->Data != nullptr && savedLength > 4) {
            const mfxU8 *data = bitstream->Data;
            const mfxU32 begin = savedOffset;
            const mfxU32 end = savedOffset + savedLength;
            for (mfxU32 i = begin; i + 4 < end; i++) {
                if (data[i] != 0 || data[i + 1] != 0 || data[i + 2] != 1 || data[i + 3] != 0xB3) continue;
                if (i == savedOffset || i == currentOffset) continue;
                bitstream->DataOffset = i;
                bitstream->DataLength = end - i;
                if (readBitstreamFrameInfo(bitstream, src) && frameInfoGeometryDiffers(src, m_mfxDecParams.mfx.FrameInfo)) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            bitstream->DataOffset = currentOffset;
            bitstream->DataLength = currentLength;
            PrintMes(RGY_LOG_DEBUG, _T("DecodeFrameAsync: incompatible parameters, but no new sequence header was found.\n"));
            return false;
        }
        if (m_workSurfAllocWidth > 0
            && (src.Width > m_workSurfAllocWidth || src.Height > m_workSurfAllocHeight)) {
            PrintMes(RGY_LOG_ERROR,
                _T("DecodeFrameAsync: bitstream resolution %dx%d exceeds the allocated surface %dx%d.\n"),
                (int)src.Width, (int)src.Height, m_workSurfAllocWidth, m_workSurfAllocHeight);
            return false;
        }
        const auto& cur = m_mfxDecParams.mfx.FrameInfo;
        const int curWidth = (int)cur.Width;
        const int curHeight = (int)cur.Height;
        const int curCropW = (int)cur.CropW;
        const int curCropH = (int)cur.CropH;
        // 寸法を書き換える前に、古いシーケンスの滞留フレームを出す。
        const int drained = drainDecoderBeforeReinit();
        if (drained < 0) return false;
        PrintMes(RGY_LOG_INFO,
            _T("DecodeFrameAsync: reinit decoder %dx%d [%d,%d] -> %dx%d [%d,%d], drained %d frames.\n"),
            curWidth, curHeight, curCropW, curCropH,
            (int)src.Width, (int)src.Height, (int)src.CropW, (int)src.CropH, drained);
        auto& dst = m_mfxDecParams.mfx.FrameInfo;
        dst.Width = src.Width;
        dst.Height = src.Height;
        dst.CropX = src.CropX;
        dst.CropY = src.CropY;
        dst.CropW = src.CropW;
        dst.CropH = src.CropH;
        dst.AspectRatioW = src.AspectRatioW;
        dst.AspectRatioH = src.AspectRatioH;
        if (src.PicStruct) dst.PicStruct = src.PicStruct;
        if (src.ChromaFormat) dst.ChromaFormat = src.ChromaFormat;
        storeDecSubmitInfo(src);
        applyDecSubmitInfo(surf);
        const auto closeSts = m_dec->Close();
        if (closeSts < MFX_ERR_NONE && closeSts != MFX_ERR_NOT_INITIALIZED) {
            PrintMes(RGY_LOG_ERROR, _T("DecodeFrameAsync: failed to close decoder before reinit: %s.\n"), get_err_mes(closeSts));
            return false;
        }
        const auto initSts = m_dec->Init(&m_mfxDecParams);
        if (initSts < MFX_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("DecodeFrameAsync: failed to reinitialize decoder: %s.\n"), get_err_mes(initSts));
            return false;
        }
        m_decSizeFallback = 2;
        return true;
    }
    // memchrで0x01を高速スキャンし、必要個数に達した時点で打ち切る。
    static int countMpeg2StartCode(const mfxBitstream *bs, uint8_t code, int maxCount = INT_MAX) {
        if (!bs || !bs->Data || bs->DataLength < 4 || maxCount <= 0) return 0;
        const uint8_t *p = bs->Data + bs->DataOffset;
        const uint8_t *end = p + bs->DataLength;
        int count = 0;
        const uint8_t *cur = p + 2;
        while (cur + 1 < end) {
            const uint8_t *hit = (const uint8_t *)memchr(cur, 0x01, (size_t)((end - 1) - cur));
            if (!hit) break;
            if (hit[-2] == 0 && hit[-1] == 0 && hit[1] == code) {
                if (++count >= maxCount) return count;
            }
            cur = hit + 1;
        }
        return count;
    }
    bool isMpeg2Decode() const {
        return m_mfxDecParams.mfx.CodecId == MFX_CODEC_MPEG2;
    }
    // extradataのシーケンスヘッダを、まだB3で始まっていない最初の絵の前に付ける。
    // 絵が既にシーケンスヘッダを持っていれば、二重に付けない。
    void prependPendingMpeg2Header() {
        if (!isMpeg2Decode() || m_mpeg2Header.size() == 0 || m_decInputBitstream.size() == 0) {
            return;
        }
        auto &bs = m_decInputBitstream.bitstream();
        const uint8_t *p = bs.Data + bs.DataOffset;
        if (bs.DataLength >= 4 && p[0] == 0 && p[1] == 0 && p[2] == 1 && p[3] == 0xB3) {
            m_mpeg2Header.clear();
            return;
        }
        const mfxU32 hdr = (mfxU32)m_mpeg2Header.size();
        const mfxU32 body = bs.DataLength;
        const mfxU32 need = hdr + body;
        if (bs.MaxLength < need) {
            if (m_decInputBitstream.resize(need) != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to prepend MPEG-2 sequence header.\n"));
                return;
            }
        }
        if (bs.DataOffset > 0) {
            memmove(bs.Data, bs.Data + bs.DataOffset, bs.DataLength);
            bs.DataOffset = 0;
        }
        memmove(bs.Data + hdr, bs.Data, body);
        memcpy(bs.Data, m_mpeg2Header.data(), hdr);
        bs.DataLength = need;
        PrintMes(RGY_LOG_DEBUG, _T("Prepend MPEG-2 sequence header (%d bytes) to the first picture.\n"), (int)hdr);
        m_mpeg2Header.clear();
    }
    // ピクチャ開始符号が1つだけのバッファは1枚分なので、次の開始符号を待たせずにデコードさせる。
    void markMpeg2CompleteFrame(mfxBitstream *bs) {
        if (!bs || !isMpeg2Decode()) return;
        if (countMpeg2StartCode(bs, 0x00, 2) == 1) {
            bs->DataFlag = (mfxU16)(bs->DataFlag | MFX_BITSTREAM_COMPLETE_FRAME);
        } else {
            bs->DataFlag = (mfxU16)(bs->DataFlag & ~MFX_BITSTREAM_COMPLETE_FRAME);
        }
    }
    void appendHeldMpeg2Packet(RGYBitstream *packet) {
        // 保持したバッファにピクチャはない。連結後のPTSには次のパケットの値を使う。
        m_decInputBitstream.append(packet);
        m_decInputBitstream.setPts(packet->pts());
        m_mpeg2AppendNext = false;
        m_mpeg2AppendCount++;
        PrintMes(RGY_LOG_DEBUG, _T("Appended next MPEG-2 access unit (%d bytes) after an unconsumed sequence header.\n"), (int)packet->size());
    }
    RGY_ERR sendBitstream() {
        m_getNextBitstream |= m_decInputBitstream.size() > 0;

        //デコードも行う場合は、デコード用のフレームをpSurfVppInかpSurfEncInから受け取る
        auto surfDecWork = getWorkSurf();
        if (surfDecWork == nullptr) {
            PrintMes(RGY_LOG_ERROR, _T("failed to get work surface for decoder.\n"));
            return RGY_ERR_NOT_ENOUGH_BUFFER;
        }
        surfDecWork.frame()->clearDataList();
        mfxBitstream *inputBitstream = (m_getNextBitstream) ? &m_decInputBitstream.bitstream() : nullptr;
        auto mfxSurfDecWork = surfDecWork.mfx()->surf();
        if (m_decSubmitValid) {
            applyDecSubmitInfo(mfxSurfDecWork);
        }
        if (!m_mfxDecParams.mfx.FrameInfo.FourCC) {
            //デコード前には、デコード用のパラメータでFrameInfoを更新
            copy_crop_info(mfxSurfDecWork, &m_mfxDecParams.mfx.FrameInfo);
        }
        if (check_lib_version(m_mfxVer, MFX_LIB_VERSION_1_9)
            && (m_mfxDecParams.mfx.CodecId == MFX_CODEC_VP8 || m_mfxDecParams.mfx.CodecId == MFX_CODEC_VP9)) { // VP8/VP9ではこの処理が必要
            if (mfxSurfDecWork->Info.BitDepthLuma == 0 || mfxSurfDecWork->Info.BitDepthChroma == 0) {
                mfxSurfDecWork->Info.BitDepthLuma = m_mfxDecParams.mfx.FrameInfo.BitDepthLuma;
                mfxSurfDecWork->Info.BitDepthChroma = m_mfxDecParams.mfx.FrameInfo.BitDepthChroma;
            }
        }
        if (inputBitstream != nullptr) {
            prependPendingMpeg2Header();
            markMpeg2CompleteFrame(inputBitstream);
            if (m_skipAV1C && m_mfxDecParams.mfx.CodecId == MFX_CODEC_AV1 && inputBitstream->DataLength > 4 && (inputBitstream->Data[0] & 0x80)) {
                // AV1ではそのままのヘッダだと、Decodeに失敗する場合がある QSVEnc #122
                // その場合、4byte飛ばすと読めるかも?
                // https://github.com/FFmpeg/FFmpeg/commit/ffd1316e441a8310cf1746d86fed165e17e10018
                // https://aomediacodec.github.io/av1-isobmff/
                inputBitstream->DataOffset += 4;
                inputBitstream->DataLength -= 4;
            }
            // MFXのtimestamp fieldはunsignedだが、内部比較ではsigned timestampとして扱う。
            // 33bit wrap後の負timestampは正当値なので、UNKNOWN/AV_NOPTS_VALUEだけを未設定扱いする。
            if (inputBitstream->TimeStamp == (mfxU64)AV_NOPTS_VALUE
                || inputBitstream->TimeStamp == (mfxU64)MFX_TIMESTAMP_UNKNOWN) {
                inputBitstream->TimeStamp = (mfxU64)MFX_TIMESTAMP_UNKNOWN;
            } else if (!m_gotFirstPts) {
                m_firstPts = (int64_t)inputBitstream->TimeStamp;
                m_gotFirstPts = true;
            }
            inputBitstream->DecodeTimeStamp = MFX_TIMESTAMP_UNKNOWN;
        }
        mfxSurfDecWork->Data.TimeStamp = (mfxU64)MFX_TIMESTAMP_UNKNOWN;
        mfxSurfDecWork->Data.DataFlag |= MFX_FRAMEDATA_ORIGINAL_TIMESTAMP;
        m_inFrames++;
        if (m_stopwatch) m_stopwatch->add(0, 1);

        mfxStatus dec_sts = MFX_ERR_NONE;
        mfxSyncPoint lastSyncP = nullptr;
        mfxFrameSurface1 *surfDecOut = nullptr;
        int decReinitTries = 0;
        for (int i = 0; ; i++) {
            if (m_stopwatch) m_stopwatch->set(0);
            const auto inputDataLen = (inputBitstream) ? inputBitstream->DataLength : 0;
            const mfxU32 inputDataOffset = (inputBitstream) ? inputBitstream->DataOffset : 0;
            mfxSyncPoint decSyncPoint = nullptr;
            dec_sts = m_dec->DecodeFrameAsync(inputBitstream, mfxSurfDecWork, &surfDecOut, &decSyncPoint);
            lastSyncP = decSyncPoint;
            if (m_stopwatch) m_stopwatch->add(0, 2);

            if (MFX_ERR_NONE < dec_sts && !decSyncPoint) {
                if (MFX_WRN_DEVICE_BUSY == dec_sts) {
                    // 先行投入でデコーダが埋まったら、出力順を保ったまま最古の未同期出力を進める。
                    const auto pending = std::find_if(m_outQeueue.begin(), m_outQeueue.end(), [](const auto& output) {
                        return output->syncpoint() != nullptr;
                    });
                    if (pending != m_outQeueue.end()) {
                        if (const auto err = syncOutput(pending->get()); err != RGY_ERR_NONE) return err;
                    } else {
                        sleep_hybrid(i);
                    }
                }
                if (i > 1024 * 1024 * 30) {
                    PrintMes(RGY_LOG_ERROR, _T("device kept on busy for 30s, unknown error occurred.\n"));
                    return RGY_ERR_GPU_HANG;
                }
            } else if (MFX_ERR_NONE < dec_sts && decSyncPoint) {
                dec_sts = MFX_ERR_NONE; //出力があれば、警告は無視する
                break;
            } else if (dec_sts < MFX_ERR_NONE && (dec_sts != MFX_ERR_MORE_DATA && dec_sts != MFX_ERR_MORE_SURFACE)) {
                if (dec_sts == MFX_ERR_INCOMPATIBLE_VIDEO_PARAM && inputBitstream && decReinitTries < 4) {
                    // Sandy/Ivyだけがここへ来る。Haswell以降は上限以内の解像度変化をエラーにしない。
                    // この呼び出し自体が古いシーケンスのフレームを出している場合は、Close前にキューへ載せる。
                    // alignDecoderToBitstreamが同期点を無効化する前に載せておかないと、その1枚が消える。
                    if (surfDecOut != nullptr && decSyncPoint != nullptr) {
                        if (pushDecodedSurface(surfDecOut, decSyncPoint)) {
                            return RGY_ERR_MORE_BITSTREAM;
                        }
                        surfDecOut = nullptr;
                        lastSyncP = nullptr;
                    }
                    if (alignDecoderToBitstream(inputBitstream, mfxSurfDecWork, inputDataOffset, inputDataLen)) {
                        decReinitTries++;
                        continue;
                    }
                }
                PrintMes(RGY_LOG_ERROR, _T("DecodeFrameAsync error: %s.\n"), get_err_mes(dec_sts));
                break;
            } else {
                //pInputBitstreamの長さがDecodeFrameAsyncを経ても全く変わっていない場合は、そのデータは捨てる
                //これを行わないとデコードが止まってしまう
                //MPEG-2のシーケンスヘッダだけは捨てると先頭GOPが消える。絵の開始符号が付くまで次のパケットを足す。
                if (dec_sts == MFX_ERR_MORE_DATA && inputBitstream && inputBitstream->DataLength == inputDataLen) {
                    const bool holdMpeg2Header = isMpeg2Decode()
                        && m_getNextBitstream
                        && inputDataLen < MPEG2_DEC_HOLD_MAX_BYTES
                        && m_mpeg2AppendCount < MPEG2_DEC_HOLD_MAX_APPEND
                        // ピクチャの後ろに残った端数バイトをヘッダとして次のピクチャへ渡さない。
                        && countMpeg2StartCode(inputBitstream, 0xB3, 1) > 0
                        && countMpeg2StartCode(inputBitstream, 0x00, 1) == 0;
                    if (holdMpeg2Header) {
                        m_mpeg2AppendNext = true;
                        PrintMes(RGY_LOG_DEBUG, _T("DecodeFrameAsync: keeping %d unconsumed MPEG-2 header bytes to append the next access unit.\n"), inputDataLen);
                    } else {
                    m_mpeg2AppendNext = false;
                    PrintMes((inputDataLen >= 10) ? RGY_LOG_WARN : ((m_decRemoveRemainingBytesWarnCount >= 10) ? RGY_LOG_TRACE : RGY_LOG_DEBUG),
                        _T("DecodeFrameAsync: removing %d bytes from input bitstream not read by decoder.\n"), inputDataLen);
                    inputBitstream->DataLength = 0;
                    inputBitstream->DataOffset = 0;
                    if (m_decRemoveRemainingBytesWarnCount == 10) {
                        PrintMes(RGY_LOG_DEBUG, _T("DecodeFrameAsync:   This message was shown 10 times, will be only shown in trace log after this when removing bytes is samller than 10bytes.\n"));
                    }
                    m_decRemoveRemainingBytesWarnCount++;
                    }
                }
                break;
            }
            if (m_stopwatch) m_stopwatch->add(0, 3);
        }
        if (m_stopwatch) m_stopwatch->add(0, 3);
        //MFXデコーダは解像度変更をエラーとせず、Info.CropW/CropHを更新したサーフェスをそのまま出してくる。
        //追従は後段のMFX VPP / OpenCLフィルタで行う。
        if (surfDecOut != nullptr && lastSyncP != nullptr && pushDecodedSurface(surfDecOut, lastSyncP)) {
            return RGY_ERR_MORE_BITSTREAM; //入力ビットストリームは終了
        }
        if (m_stopwatch) m_stopwatch->add(0, 4);
        return err_to_rgy(dec_sts);
    }
    RGY_FRAME_FLAGS getDataFlag(const int64_t timestamp) {
        FrameFlags pts_flag;
        while (m_dataFlag.front_copy_no_lock(&pts_flag)) {
            if (pts_flag.timestamp < timestamp || pts_flag.timestamp == AV_NOPTS_VALUE) {
                m_dataFlag.pop();
            } else {
                break;
            }
        }
        size_t queueSize = m_dataFlag.size();
        for (uint32_t i = 0; i < queueSize; i++) {
            if (m_dataFlag.copy(&pts_flag, i, &queueSize)) {
                if (pts_flag.timestamp == timestamp) {
                    return pts_flag.flags;
                }
            }
        }
        return RGY_FRAME_FLAG_NONE;
    }
    std::shared_ptr<RGYFrameData> getMetadata(const RGYFrameDataType datatype, const int64_t timestamp) {
        std::shared_ptr<RGYFrameData> frameData;
        RGYFrameDataMetadata *frameDataPtr = nullptr;
        while (m_queueHDR10plusMetadata.front_copy_no_lock(&frameDataPtr)) {
            if (frameDataPtr->timestamp() < timestamp) {
                m_queueHDR10plusMetadata.pop();
                delete frameDataPtr;
            } else {
                break;
            }
        }
        size_t queueSize = m_queueHDR10plusMetadata.size();
        for (uint32_t i = 0; i < queueSize; i++) {
            if (m_queueHDR10plusMetadata.copy(&frameDataPtr, i, &queueSize)) {
                if (frameDataPtr->timestamp() == timestamp && frameDataPtr->dataType() == datatype) {
                    if (frameDataPtr->dataType() == RGY_FRAME_DATA_HDR10PLUS) {
                        auto ptr = dynamic_cast<RGYFrameDataHDR10plus*>(frameDataPtr);
                        if (ptr) {
                            frameData = std::make_shared<RGYFrameDataHDR10plus>(*ptr);
                        }
                    } else if (frameDataPtr->dataType() == RGY_FRAME_DATA_DOVIRPU) {
                        auto ptr = dynamic_cast<RGYFrameDataDOVIRpu*>(frameDataPtr);
                        if (ptr) {
                            frameData = std::make_shared<RGYFrameDataDOVIRpu>(*ptr);
                        }
                    }
                    break;
                }
            }
        }
        return frameData;
    };
};

class PipelineTaskCheckPTS : public PipelineTask {
protected:
    rgy_rational<int> m_srcTimebase;
    rgy_rational<int> m_outputTimebase;
    bool m_vpp_rff;
    bool m_vpp_afs_rff_aware;
    RGYAVSync m_avsync;
    bool m_timestampPassThrough;
    int64_t m_outFrameDuration; //(m_outputTimebase基準)
    int64_t m_tsOutFirst;     //(m_outputTimebase基準)
    int64_t m_tsOutEstimated; //(m_outputTimebase基準)
    int64_t m_tsPrev;         //(m_outputTimebase基準)
    static const int64_t INVALID_PTS = AV_NOPTS_VALUE;
public:
    PipelineTaskCheckPTS(MFXVideoSession *mfxSession, rgy_rational<int> srcTimebase, rgy_rational<int> outputTimebase, int64_t outFrameDuration, RGYAVSync avsync, bool timestampPassThrough, bool vpp_afs_rff_aware, mfxVersion mfxVer, std::shared_ptr<RGYLog> log) :
        PipelineTask(PipelineTaskType::CHECKPTS, /*outMaxQueueSize = */ 0 /*常に0である必要がある*/, mfxSession, mfxVer, log),
        m_srcTimebase(srcTimebase), m_outputTimebase(outputTimebase), m_vpp_rff(false), m_vpp_afs_rff_aware(vpp_afs_rff_aware), m_avsync(avsync),
        m_timestampPassThrough(timestampPassThrough), m_outFrameDuration(outFrameDuration), m_tsOutFirst(INVALID_PTS), m_tsOutEstimated(0), m_tsPrev(-1) {
    };
    virtual ~PipelineTaskCheckPTS() {};

    virtual void setStopWatch() override {
        m_stopwatch = std::make_unique<PipelineTaskStopWatch>(
            std::vector<tstring>{ _T("") },
            std::vector<tstring>{_T("")}
        );
    }
    virtual bool isPassThrough() const override {
        // そのまま渡すのでPassThrough
        return true;
    }
    static const int MAX_FORCECFR_INSERT_FRAMES = 1024; //事実上の無制限
public:
    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override {
        return std::nullopt;
    };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override {
        return std::nullopt;
    };
    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (m_stopwatch) m_stopwatch->set(0);
        if (!frame) {
            //PipelineTaskCheckPTSは、getOutputで1フレームずつしか取り出さない
            //そのためm_outQeueueにまだフレームが残っている可能性がある
            return (m_outQeueue.size() > 0) ? RGY_ERR_MORE_SURFACE : RGY_ERR_MORE_DATA;
        }
        int64_t outPtsSource = m_tsOutEstimated; //(m_outputTimebase基準)
        int64_t outDuration = m_outFrameDuration; //入力fpsに従ったduration

        PipelineTaskOutputSurf *taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
        if (taskSurf == nullptr) {
            PrintMes(RGY_LOG_ERROR, _T("Invalid frame type: failed to cast to PipelineTaskOutputSurf.\n"));
            return RGY_ERR_UNSUPPORTED;
        }

        if ((m_srcTimebase.n() > 0 && m_srcTimebase.is_valid())
            && ((m_avsync & (RGY_AVSYNC_VFR | RGY_AVSYNC_FORCE_CFR)) || m_vpp_rff || m_vpp_afs_rff_aware || m_timestampPassThrough)) {
            //CFR仮定ではなく、オリジナルの時間を見る
            const auto srcTimestamp = (int64_t)taskSurf->surf().frame()->timestamp();
            // FFmpegのAV_NOPTS_VALUEとMFX_TIMESTAMP_UNKNOWNは値が異なるため、両方を明示的に除外する。
            // 未設定値をrescaleすると巨大な負値になり、gap補正の基準と後続MFXのtimestampを破壊する。
            // 一時的にPTSが得られないフレームは、従来のCFR推定値をそのまま使う。
            if (srcTimestamp != AV_NOPTS_VALUE && (mfxU64)srcTimestamp != (mfxU64)MFX_TIMESTAMP_UNKNOWN) {
                outPtsSource = rational_rescale(srcTimestamp, m_srcTimebase, m_outputTimebase);
            }
            if (taskSurf->surf().frame()->duration() > 0 && (m_avsync | RGY_AVSYNC_FORCE_CFR) != RGY_AVSYNC_FORCE_CFR) {
                outDuration = rational_rescale(taskSurf->surf().frame()->duration(), m_srcTimebase, m_outputTimebase);
                taskSurf->surf().frame()->setDuration(outDuration);
            }
        }
        PrintMes(RGY_LOG_TRACE, _T("check_pts(%d/%d): nOutEstimatedPts %lld, outPtsSource %lld, outDuration %d\n"), taskSurf->surf().frame()->inputFrameId(), m_inFrames, m_tsOutEstimated, outPtsSource, outDuration);
        if (m_tsOutFirst == INVALID_PTS) {
            m_tsOutFirst = outPtsSource; //最初のpts
            PrintMes(RGY_LOG_TRACE, _T("check_pts: m_tsOutFirst %lld\n"), outPtsSource);
        }
        if (!m_timestampPassThrough) {
            //最初のptsを0に修正
            outPtsSource -= m_tsOutFirst;
        }

        if ((m_avsync & RGY_AVSYNC_VFR) || m_vpp_rff || m_vpp_afs_rff_aware) {
            if (m_vpp_rff || m_vpp_afs_rff_aware) {
                if (std::abs(outPtsSource - m_tsOutEstimated) >= 32 * m_outFrameDuration) {
                    PrintMes(RGY_LOG_TRACE, _T("check_pts: detected gap %lld, changing offset.\n"), outPtsSource, std::abs(outPtsSource - m_tsOutEstimated));
                    //timestampに一定以上の差があればそれを無視する
                    m_tsOutFirst += (outPtsSource - m_tsOutEstimated); //今後の位置合わせのための補正
                    outPtsSource = m_tsOutEstimated;
                    PrintMes(RGY_LOG_TRACE, _T("check_pts:   changed to m_tsOutFirst %lld, outPtsSource %lld.\n"), m_tsOutFirst, outPtsSource);
                }
                auto ptsDiff = outPtsSource - m_tsOutEstimated;
                if (ptsDiff <= std::min<int64_t>(-1, -1 * m_outFrameDuration * 7 / 8)) {
                    //間引きが必要
                    PrintMes(RGY_LOG_TRACE, _T("check_pts(%d):   skipping frame (vfr)\n"), taskSurf->surf().frame()->inputFrameId());
                    return RGY_ERR_MORE_SURFACE;
                }
                // 少しのずれはrffによるものとみなし、基準値を修正する
                m_tsOutEstimated = outPtsSource;
            }
#if 0
            if (streamIn) {
                //cuvidデコード時は、timebaseの分子はかならず1なので、streamIn->time_baseとズレているかもしれないのでオリジナルを計算
                const auto orig_pts = rational_rescale(taskSurf->surf()->Data.TimeStamp, m_srcTimebase, to_rgy(streamIn->time_base));
                //ptsからフレーム情報を取得する
                const auto framePos = pReader->GetFramePosList()->findpts(orig_pts, &nInputFramePosIdx);
                PrintMes(RGY_LOG_TRACE, _T("check_pts(%d):   estimetaed orig_pts %lld, framePos %d\n"), taskSurf->surf().frame()->inputFrameId(), orig_pts, framePos.poc);
                if (framePos.poc != FRAMEPOS_POC_INVALID && framePos.duration > 0) {
                    //有効な値ならオリジナルのdurationを使用する
                    outDuration = rational_rescale(framePos.duration, to_rgy(streamIn->time_base), m_outputTimebase);
                    PrintMes(RGY_LOG_TRACE, _T("check_pts(%d):   changing duration to original: %d\n"), taskSurf->surf().frame()->inputFrameId(), outDuration);
                }
            }
#endif
        }
        if (m_avsync & RGY_AVSYNC_FORCE_CFR) {
            if (std::abs(outPtsSource - m_tsOutEstimated) >= CHECK_PTS_MAX_INSERT_FRAMES * m_outFrameDuration) {
                //timestampに一定以上の差があればそれを無視する
                m_tsOutFirst += (outPtsSource - m_tsOutEstimated); //今後の位置合わせのための補正
                outPtsSource = m_tsOutEstimated;
                PrintMes(RGY_LOG_WARN, _T("Big Gap was found between 2 frames, avsync might be corrupted.\n"));
                PrintMes(RGY_LOG_TRACE, _T("check_pts:   changed to m_tsOutFirst %lld, outPtsSource %lld.\n"), m_tsOutFirst, outPtsSource);
            }
            auto ptsDiff = outPtsSource - m_tsOutEstimated;
            if (ptsDiff <= std::min<int64_t>(-1, -1 * m_outFrameDuration * 7 / 8)) {
                //間引きが必要
                PrintMes(RGY_LOG_DEBUG, _T("Drop frame: framepts %lld, estimated next %lld, diff %lld [%.1f]\n"), outPtsSource, m_tsOutEstimated, ptsDiff, ptsDiff / (double)m_outFrameDuration);
                return RGY_ERR_MORE_SURFACE;
            }
            while (ptsDiff >= std::max<int64_t>(1, m_outFrameDuration * 7 / 8)) {
                PrintMes(RGY_LOG_DEBUG, _T("Insert frame: framepts %lld, estimated next %lld, diff %lld [%.1f]\n"), outPtsSource, m_tsOutEstimated, ptsDiff, ptsDiff / (double)m_outFrameDuration);
                //水増しが必要
                PipelineTaskSurface surfVppOut = taskSurf->surf();
                mfxSyncPoint lastSyncPoint = taskSurf->syncpoint();
                surfVppOut.frame()->setInputFrameId(taskSurf->surf().frame()->inputFrameId());
                surfVppOut.frame()->setTimestamp(m_tsOutEstimated);
                surfVppOut.frame()->setDuration(m_outFrameDuration);
                //timestampの上書き情報
                //surfVppOut内部のmfxSurface1自体は同じデータを指すため、複数のタイムスタンプを持つことができない
                //この問題をm_outQeueueのPipelineTaskOutput(これは個別)に与えるPipelineTaskOutputDataCheckPtsの値で、
                //PipelineTaskCheckPTS::getOutput時にtimestampを変更するようにする
                //そのため、checkptsからgetOutputしたフレームは
                //(次にPipelineTaskCheckPTS::getOutputを呼ぶより前に)直ちに後続タスクに投入するよう制御する必要がある
                std::unique_ptr<PipelineTaskOutputDataCustom> timestampOverride(new PipelineTaskOutputDataCheckPts(m_tsOutEstimated));
                m_outQeueue.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, surfVppOut, lastSyncPoint, timestampOverride));
                m_tsOutEstimated += m_outFrameDuration;
                ptsDiff = outPtsSource - m_tsOutEstimated;
            }
            outPtsSource = m_tsOutEstimated;
        }
        if (m_tsPrev >= outPtsSource) {
            if (m_tsPrev - outPtsSource >= MAX_FORCECFR_INSERT_FRAMES * m_outFrameDuration) {
                PrintMes(RGY_LOG_DEBUG, _T("check_pts: previous pts %lld, current pts %lld, estimated pts %lld, m_tsOutFirst %lld, changing offset.\n"), m_tsPrev, outPtsSource, m_tsOutEstimated, m_tsOutFirst);
                //m_tsOutEstimatedはCFR仮定でoutDurationを積み上げた値のため、vfrや長尺では
                //実際の出力pts(m_tsPrev)から徐々にずれていく(長尺TSで数十フレーム分遅れる例あり)。
                //そのままm_tsOutEstimatedを採用すると出力ptsが直前のフレームより前に戻ってしまい、
                //muxerに "non monotonically increasing dts" で拒否されて出力が破綻するため、
                //必ず直前のフレームより後になる位置を選ぶ
                const auto tsOutNext = std::max(m_tsOutEstimated, m_tsPrev + m_outFrameDuration);
                m_tsOutFirst += (outPtsSource - tsOutNext); //今後の位置合わせのための補正
                outPtsSource = tsOutNext;
                m_tsOutEstimated = tsOutNext; //ずれをここで解消しておかないと、以降のフレームでも同じ逆行が起こる
                PrintMes(RGY_LOG_DEBUG, _T("check_pts:   changed to m_tsOutFirst %lld, outPtsSource %lld.\n"), m_tsOutFirst, outPtsSource);
            } else {
                if (m_avsync & RGY_AVSYNC_FORCE_CFR) {
                    //間引きが必要
                    PrintMes(RGY_LOG_WARN, _T("check_pts(%d/%d): timestamp of video frame is smaller than previous frame, skipping frame: previous pts %lld, current pts %lld.\n"),
                        taskSurf->surf().frame()->inputFrameId(), m_inFrames, m_tsPrev, outPtsSource);
                    return RGY_ERR_MORE_SURFACE;
                } else {
                    const auto origPts = outPtsSource;
                    outPtsSource = m_tsPrev + std::max<int64_t>(1, m_outFrameDuration / 4);
                    PrintMes(RGY_LOG_WARN, _T("check_pts(%d/%d): timestamp of video frame is smaller than previous frame, changing pts: %lld -> %lld (previous pts %lld).\n"),
                        taskSurf->surf().frame()->inputFrameId(), m_inFrames, origPts, outPtsSource, m_tsPrev);
                }
            }
        }

        //次のフレームのptsの予想
        m_inFrames++;
        m_tsOutEstimated += outDuration;
        m_tsPrev = outPtsSource;
        PipelineTaskSurface outSurf = taskSurf->surf();
        mfxSyncPoint lastSyncPoint = taskSurf->syncpoint();
        outSurf.frame()->setInputFrameId(taskSurf->surf().frame()->inputFrameId());
        outSurf.frame()->setTimestamp(outPtsSource);
        outSurf.frame()->setDuration(outDuration);
        std::unique_ptr<PipelineTaskOutputDataCustom> timestampOverride(new PipelineTaskOutputDataCheckPts(outPtsSource));
        m_outQeueue.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, outSurf, lastSyncPoint, timestampOverride));
        if (m_stopwatch) m_stopwatch->add(0, 0);
        return RGY_ERR_NONE;
    }
    //checkptsではtimestampを上書きするため特別に常に1フレームしか取り出さない
    //これは--avsync frocecfrでフレームを参照コピーする際、
    //mfxSurface1自体は同じデータを指すため、複数のタイムスタンプを持つことができないため、
    //1フレームずつgetOutputし、都度タイムスタンプを上書きしてすぐに後続のタスクに投入してタイムスタンプを反映させる必要があるため
    virtual RGY_ERR getOutput(const bool sync, std::vector<std::unique_ptr<PipelineTaskOutput>>& output) override {
        if (m_stopwatch) m_stopwatch->set(1);
        if ((int)m_outQeueue.size() > m_outMaxQueueSize) {
            if (sync) {
                if (const auto err = syncOutput(m_outQeueue.front().get()); err != RGY_ERR_NONE) {
                    return err;
                }
            }
            auto out = std::move(m_outQeueue.front());
            m_outQeueue.pop_front();
            out->depend_clear();
            if (out->customdata() != nullptr) {
                const auto dataCheckPts = dynamic_cast<const PipelineTaskOutputDataCheckPts *>(out->customdata());
                if (dataCheckPts == nullptr) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to get timestamp data, timestamp might be inaccurate!\n"));
                } else {
                    PipelineTaskOutputSurf *outSurf = dynamic_cast<PipelineTaskOutputSurf *>(out.get());
                    outSurf->surf().frame()->setTimestamp(dataCheckPts->timestampOverride());
                }
            }
            m_outFrames++;
            output.push_back(std::move(out));
        }
        if (output.size() > 1) {
            PrintMes(RGY_LOG_ERROR, _T("output queue more than 1, invalid!\n"));
        }
        if (m_stopwatch) m_stopwatch->add(1, 0);
        return RGY_ERR_NONE;
    }
};

class PipelineTaskAudio : public PipelineTask {
protected:
    RGYInput *m_input;
    std::map<int, std::shared_ptr<RGYOutputAvcodec>> m_pWriterForAudioStreams;
    std::map<int, RGYFilter *> m_filterForStreams;
    std::vector<std::shared_ptr<RGYInput>> m_audioReaders;
public:
    PipelineTaskAudio(RGYInput *input, std::vector<std::shared_ptr<RGYInput>>& audioReaders, std::vector<std::shared_ptr<RGYOutput>>& fileWriterListAudio, std::vector<VppVilterBlock>& vpFilters, int outMaxQueueSize, mfxVersion mfxVer, std::shared_ptr<RGYLog> log) :
        PipelineTask(PipelineTaskType::AUDIO, outMaxQueueSize, nullptr, mfxVer, log),
        m_input(input), m_audioReaders(audioReaders) {
        //streamのindexから必要なwriteへのポインタを返すテーブルを作成
        for (auto writer : fileWriterListAudio) {
            auto pAVCodecWriter = std::dynamic_pointer_cast<RGYOutputAvcodec>(writer);
            if (pAVCodecWriter) {
                auto trackIdList = pAVCodecWriter->GetStreamTrackIdList();
                for (auto trackID : trackIdList) {
                    m_pWriterForAudioStreams[trackID] = pAVCodecWriter;
                }
            }
        }
        //streamのtrackIdからパケットを送信するvppフィルタへのポインタを返すテーブルを作成
        for (auto& filterBlock : vpFilters) {
            if (filterBlock.type == VppFilterType::FILTER_OPENCL) {
                for (auto& filter : filterBlock.vppcl) {
                    const auto targetTrackId = filter->targetTrackIdx();
                    if (targetTrackId != 0) {
                        m_filterForStreams[targetTrackId] = filter.get();
                    }
                }
            }
        }
    };
    virtual ~PipelineTaskAudio() {};

    virtual bool isPassThrough() const override { return true; }

    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override { return std::nullopt; };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; };


    void flushAudio() {
        PrintMes(RGY_LOG_DEBUG, _T("Clear packets in writer...\n"));
        std::set<RGYOutputAvcodec*> writers;
        for (const auto& [ streamid, writer ] : m_pWriterForAudioStreams) {
            auto pWriter = std::dynamic_pointer_cast<RGYOutputAvcodec>(writer);
            if (pWriter != nullptr) {
                writers.insert(pWriter.get());
            }
        }
        for (const auto& writer : writers) {
            //エンコーダなどにキャッシュされたパケットを書き出す
            writer->WriteNextPacket(nullptr);
        }
    }

    RGY_ERR extractAudio(int inputFrames) {
        RGY_ERR ret = RGY_ERR_NONE;
#if ENABLE_AVSW_READER
        if ((m_pWriterForAudioStreams.size() + m_filterForStreams.size()) > 0) {
#if ENABLE_SM_READER
            RGYInputSM *pReaderSM = dynamic_cast<RGYInputSM *>(m_input);
            const int droppedInAviutl = (pReaderSM != nullptr) ? pReaderSM->droppedFrames() : 0;
#else
            const int droppedInAviutl = 0;
#endif

            auto packetList = m_input->GetStreamDataPackets(inputFrames + droppedInAviutl);

            //音声ファイルリーダーからのトラックを結合する
            for (const auto& reader : m_audioReaders) {
                vector_cat(packetList, reader->GetStreamDataPackets(inputFrames + droppedInAviutl));
            }
            //パケットを各Writerに分配する
            for (uint32_t i = 0; i < packetList.size(); i++) {
                AVPacket *pkt = packetList[i];
                const int nTrackId = pktFlagGetTrackID(pkt);
                const bool sendToFilter = m_filterForStreams.count(nTrackId) > 0;
                const bool sendToWriter = m_pWriterForAudioStreams.count(nTrackId) > 0;
                if (sendToFilter) {
                    AVPacket *pktToFilter = nullptr;
                    if (sendToWriter) {
                        pktToFilter = av_packet_clone(pkt);
                    } else {
                        std::swap(pktToFilter, pkt);
                    }
                    auto err = m_filterForStreams[nTrackId]->addStreamPacket(pktToFilter);
                    if (err != RGY_ERR_NONE) {
                        return err;
                    }
                }
                if (sendToWriter) {
                    auto pWriter = m_pWriterForAudioStreams[nTrackId];
                    if (pWriter == nullptr) {
                        PrintMes(RGY_LOG_ERROR, _T("Invalid writer found for %s track #%d\n"), char_to_tstring(trackMediaTypeStr(nTrackId)).c_str(), trackID(nTrackId));
                        return RGY_ERR_NOT_FOUND;
                    }
                    auto err = pWriter->WriteNextPacket(pkt);
                    if (err != RGY_ERR_NONE) {
                        return err;
                    }
                    pkt = nullptr;
                }
                if (pkt != nullptr) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to find writer for %s track #%d\n"), char_to_tstring(trackMediaTypeStr(nTrackId)).c_str(), trackID(nTrackId));
                    return RGY_ERR_NOT_FOUND;
                }
            }
        }
#endif //ENABLE_AVSW_READER
        return ret;
    };

    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) override {
        m_inFrames++;
        auto err = extractAudio(m_inFrames);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        if (!frame) {
            flushAudio();
            return RGY_ERR_MORE_DATA;
        }
        PipelineTaskOutputSurf *taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
        m_outQeueue.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, taskSurf->surf(), taskSurf->syncpoint()));
        return RGY_ERR_NONE;
    }
};

class PipelineTaskParallelEncBitstream : public PipelineTask {
protected:
    RGYInput *m_input;
    int m_currentChunk; // いま並列処理の何番目を処理中か
    RGYTimestamp *m_encTimestamp;
    RGYTimecode *m_timecode;
    RGYParallelEnc *m_parallelEnc;
    EncodeStatus *m_encStatus;
    rgy_rational<int> m_encFps;
    rgy_rational<int> m_outputTimebase;
    std::unique_ptr<PipelineTaskAudio> m_taskAudio;
    std::unique_ptr<FILE, fp_deleter> m_fReader;
    int64_t m_firstPts; //最初のpts
    int64_t m_maxPts; // 最後のpts
    int64_t m_ptsOffset; // 分割出力間の(2分割目以降の)ptsのオフセット
    int64_t m_encFrameOffset; // 分割出力間の(2分割目以降の)エンコードフレームのオフセット
    int64_t m_inputFrameOffset; // 分割出力間の(2分割目以降の)エンコードフレームのオフセット
    int64_t m_maxEncFrameIdx; // 最後にエンコードしたフレームのindex
    int64_t m_maxInputFrameIdx; // 最後にエンコードしたフレームのindex
    RGYBitstream m_decInputBitstream; // 映像読み込み (ダミー)
    bool m_inputBitstreamEOF; // 映像側の読み込み終了フラグ (音声処理の終了も確認する必要があるため)
    RGYListRef<RGYBitstream> m_bitStreamOut;
    RGYDurationCheck m_durationCheck;
    bool m_tsDebug;
public:
    PipelineTaskParallelEncBitstream(RGYInput *input, RGYTimestamp *encTimestamp, RGYTimecode *timecode, RGYParallelEnc *parallelEnc, EncodeStatus *encStatus,
        rgy_rational<int> encFps, rgy_rational<int> outputTimebase,
        std::unique_ptr<PipelineTaskAudio>& taskAudio, int outMaxQueueSize, mfxVersion mfxVer, std::shared_ptr<RGYLog> log) :
        PipelineTask(PipelineTaskType::PECOLLECT, outMaxQueueSize, nullptr, mfxVer, log),
        m_input(input), m_currentChunk(-1), m_encTimestamp(encTimestamp), m_timecode(timecode),
        m_parallelEnc(parallelEnc), m_encStatus(encStatus), m_encFps(encFps), m_outputTimebase(outputTimebase),
        m_taskAudio(std::move(taskAudio)), m_fReader(std::unique_ptr<FILE, fp_deleter>(nullptr, fp_deleter())),
        m_firstPts(-1), m_maxPts(-1), m_ptsOffset(0), m_encFrameOffset(0), m_inputFrameOffset(0), m_maxEncFrameIdx(-1), m_maxInputFrameIdx(-1),
        m_decInputBitstream(), m_inputBitstreamEOF(false), m_bitStreamOut(), m_durationCheck(), m_tsDebug(false) {
        m_decInputBitstream.init(AVCODEC_READER_INPUT_BUF_SIZE);
        auto reader = dynamic_cast<RGYInputAvcodec*>(input);
        if (reader) {
            // 親側で不要なデコーダを終了させる、こうしないとavsw使用時に映像が無駄にデコードされてしまう
            reader->CloseVideoDecoder();
        }
    };
    virtual ~PipelineTaskParallelEncBitstream() {
        m_decInputBitstream.clear();
    };

    virtual bool isPassThrough() const override { return true; }

    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override { return std::nullopt; };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; };
protected:
    RGY_ERR checkEncodeResult() {
        // まずそのエンコーダの終了を待機
        while (m_parallelEnc->waitProcessFinished(m_currentChunk, UPDATE_INTERVAL) != WAIT_OBJECT_0) {
            // 進捗表示の更新
            auto currentData = m_encStatus->GetEncodeData();
            m_encStatus->UpdateDisplay(currentData.progressPercent);
        }
        // 戻り値を確認
        auto procsts = m_parallelEnc->processReturnCode(m_currentChunk);
        if (!procsts.has_value()) { // そんなはずはないのだが、一応
            PrintMes(RGY_LOG_ERROR, _T("Unknown error in parallel enc: %d.\n"), m_currentChunk);
            return RGY_ERR_UNKNOWN;
        }
        if (procsts.value() != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Error in parallel enc %d: %s\n"), m_currentChunk, get_err_mes(procsts.value()));
            return procsts.value();
        }
        return RGY_ERR_NONE;
    }

    RGY_ERR openNextFile() {
        if (m_currentChunk >= 0 && m_parallelEnc->cacheMode(m_currentChunk) == RGYParamParallelEncCache::Mem) {
            // メモリモードの場合は、まだそのエンコーダの戻り値をチェックしていないので、ここでチェック
            auto procsts = checkEncodeResult();
            if (procsts != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Error in parallel enc %d: %s\n"), m_currentChunk, get_err_mes(procsts));
                return procsts;
            }
            PrintMes(RGY_LOG_DEBUG, _T("parallel enc chunk %d finished.\n"), m_currentChunk);
        }

        m_currentChunk++;
        if (m_currentChunk >= (int)m_parallelEnc->parallelCount()) {
            return RGY_ERR_MORE_BITSTREAM;
        }

        if (m_parallelEnc->cacheMode(m_currentChunk) == RGYParamParallelEncCache::File) {
            // 戻り値を確認
            auto procsts = checkEncodeResult();
            if (procsts != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Error in parallel enc %d: %s\n"), m_currentChunk, get_err_mes(procsts));
                return procsts;
            }
            // ファイルを開く
            auto tmpPath = m_parallelEnc->tmpPath(m_currentChunk);
            if (tmpPath.empty()) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to get tmp path for parallel enc %d.\n"), m_currentChunk);
                return RGY_ERR_UNKNOWN;
            }
            m_fReader = std::unique_ptr<FILE, fp_deleter>(_tfopen(tmpPath.c_str(), _T("rb")), fp_deleter());
            if (m_fReader == nullptr) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to open file: %s\n"), tmpPath.c_str());
                return RGY_ERR_FILE_OPEN;
            }
        }
        //最初のファイルに対するptsの差を取り、それをtimebaseを変換して適用する
        const auto inputFrameInfo = m_input->GetInputFrameInfo();
        const auto inputFpsTimebase = rgy_rational<int>((int)inputFrameInfo.fpsD, (int)inputFrameInfo.fpsN);
        const auto srcTimebase = (m_input->getInputTimebase().n() > 0 && m_input->getInputTimebase().is_valid()) ? m_input->getInputTimebase() : inputFpsTimebase;
        // seek結果による入力ptsを用いて計算した本来のpts offset
        const auto ptsOffsetOrig = (m_firstPts < 0) ? 0 : rational_rescale(m_parallelEnc->getVideofirstKeyPts(m_currentChunk), srcTimebase, m_outputTimebase) - m_firstPts;
        // 直前のフレームから計算したpts offset(-1フレーム分) 最低でもこれ以上のoffsetがないといけない
        const auto ptsOffsetMax = (m_firstPts < 0) ? 0 : m_maxPts - m_firstPts;
        // フレームの長さを決める
        int64_t lastDuration = 0;
        const auto frameDuration = m_durationCheck.getDuration(lastDuration);
        // frameDuration のうち、登場回数が最も多いものを探す
        int mostFrequentDuration = 0;
        int64_t mostFrequentDurationCount = 0;
        int64_t totalFrameCount = 0;
        for (const auto& [duration, count] : frameDuration) {
            if (count > mostFrequentDurationCount) {
                mostFrequentDuration = duration;
                mostFrequentDurationCount = count;
            }
            totalFrameCount += count;
        }
        // フレーム長が1つしかない場合、あるいは登場頻度の高いフレーム長がある場合、そのフレーム長を採用する
        if (frameDuration.size() == 1 || ((totalFrameCount * 9 / 10) < mostFrequentDurationCount)) {
            m_ptsOffset = ptsOffsetMax + mostFrequentDuration;
        } else if (frameDuration.size() == 2) {
            if ((totalFrameCount * 7 / 10) < mostFrequentDurationCount || lastDuration != mostFrequentDuration) {
                m_ptsOffset = ptsOffsetMax + mostFrequentDuration;
            } else {
                int otherDuration = mostFrequentDuration;
                for (auto itr = frameDuration.begin(); itr != frameDuration.end(); itr++) {
                    if (itr->first != mostFrequentDuration) {
                        otherDuration = itr->first;
                        break;
                    }
                }
                m_ptsOffset = ptsOffsetMax + otherDuration;
            }
        } else {
            // ptsOffsetOrigが必要offsetの最小値(ptsOffsetMax)より大きく、そのずれが2フレーム以内ならそれを採用する
            // そうでなければ、ptsOffsetMaxに1フレーム分の時間を足した時刻にする
            m_ptsOffset = (m_firstPts < 0) ? 0 :
                ((ptsOffsetOrig - ptsOffsetMax > 0 && ptsOffsetOrig - ptsOffsetMax <= rational_rescale(2, m_encFps.inv(), m_outputTimebase))
                    ? ptsOffsetOrig : (ptsOffsetMax + rational_rescale(1, m_encFps.inv(), m_outputTimebase)));
        }
        m_encFrameOffset = (m_currentChunk > 0) ? m_maxEncFrameIdx + 1 : 0;
        m_inputFrameOffset = (m_currentChunk > 0) ? m_maxInputFrameIdx + 1 : 0;
        PrintMes(m_tsDebug ? RGY_LOG_ERROR : RGY_LOG_TRACE, _T("Switch to next file: pts offset %lld, frame offset %d.\n")
            _T("  firstKeyPts 0: % lld, %d : % lld.\n")
            _T("  ptsOffsetOrig: %lld, ptsOffsetMax: %lld, m_maxPts: %lld\n"),
            m_ptsOffset, m_encFrameOffset,
            m_firstPts, m_currentChunk, rational_rescale(m_parallelEnc->getVideofirstKeyPts(m_currentChunk), srcTimebase, m_outputTimebase),
            ptsOffsetOrig, ptsOffsetMax, m_maxPts);
        return RGY_ERR_NONE;
    }

    void updateAndSetHeaderProperties(RGYBitstream *bsOut, RGYOutputRawPEExtHeader *header) {
        header->pts += m_ptsOffset;
        header->dts += m_ptsOffset;
        header->encodeFrameIdx += m_encFrameOffset;
        header->inputFrameIdx += m_inputFrameOffset;
        bsOut->setPts(header->pts);
        bsOut->setDts(header->dts);
        bsOut->setDuration(header->duration);
        bsOut->setFrametype(header->frameType);
        bsOut->setPicstruct(header->picstruct);
        bsOut->setFrameIdx(header->encodeFrameIdx);
        bsOut->setDataflag((RGY_FRAME_FLAGS)header->flags);
    }

    RGY_ERR getBitstreamOneFrameFromQueue(RGYBitstream *bsOut, RGYOutputRawPEExtHeader& header) {
        RGYOutputRawPEExtHeader *packet = nullptr;
        auto err = m_parallelEnc->getNextPacket(m_currentChunk, &packet);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        if (packet == nullptr) {
            return RGY_ERR_UNDEFINED_BEHAVIOR;
        }
        updateAndSetHeaderProperties(bsOut, packet);
        if (packet->size <= 0) {
            return RGY_ERR_UNDEFINED_BEHAVIOR;
        } else {
            bsOut->resize(packet->size);
            memcpy(&header, packet, sizeof(header));
            memcpy(bsOut->data(), (void *)(packet + 1), packet->size);
        }
        // メモリを使いまわすため、使い終わったパケットを回収する
        m_parallelEnc->putFreePacket(m_currentChunk, packet);
        PrintMes(RGY_LOG_TRACE, _T("Q: pts %08lld, dts %08lld, size %d.\n"), bsOut->pts(), bsOut->dts(), bsOut->size());
        return RGY_ERR_NONE;
    }

    RGY_ERR getBitstreamOneFrameFromFile(FILE *fp, RGYBitstream *bsOut, RGYOutputRawPEExtHeader& header) {
        if (fread(&header, 1, sizeof(header), fp) != sizeof(header)) {
            return RGY_ERR_MORE_BITSTREAM;
        }
        if (header.size <= 0) {
            return RGY_ERR_UNDEFINED_BEHAVIOR;
        }
        updateAndSetHeaderProperties(bsOut, &header);
        bsOut->resize(header.size);
        PrintMes(RGY_LOG_TRACE, _T("F: pts %08lld, dts %08lld, size %d.\n"), bsOut->pts(), bsOut->dts(), bsOut->size());

        if (fread(bsOut->data(), 1, bsOut->size(), fp) != bsOut->size()) {
            return RGY_ERR_UNDEFINED_BEHAVIOR;
        }
        return RGY_ERR_NONE;
    }

    RGY_ERR getBitstreamOneFrame(RGYBitstream *bsOut, RGYOutputRawPEExtHeader& header) {
        return (m_parallelEnc->cacheMode(m_currentChunk) == RGYParamParallelEncCache::File)
            ? getBitstreamOneFrameFromFile(m_fReader.get(), bsOut, header)
            : getBitstreamOneFrameFromQueue(bsOut, header);
    }

    virtual RGY_ERR getBitstream(RGYBitstream *bsOut, RGYOutputRawPEExtHeader& header) {
        if (m_currentChunk < 0) {
            if (auto err = openNextFile(); err != RGY_ERR_NONE) {
                return err;
            }
        } else if (m_currentChunk >= (int)m_parallelEnc->parallelCount()) {
            return RGY_ERR_MORE_BITSTREAM;
        }
        auto err = getBitstreamOneFrame(bsOut, header);
        if (err == RGY_ERR_MORE_BITSTREAM) {
            if ((err = openNextFile()) != RGY_ERR_NONE) {
                //PrintMes(RGY_LOG_ERROR, _T("Failed to open next chunk: %s.\n"), get_err_mes(err));
                return err;
            }
            PrintMes(RGY_LOG_DEBUG, _T("opened next chunk.\n"));
            err = getBitstreamOneFrame(bsOut, header);
        }
        return err;
    }
public:
    virtual RGY_ERR sendFrame([[maybe_unused]] std::unique_ptr<PipelineTaskOutput>& frame) override {
        m_inFrames++;
        auto ret = m_input->LoadNextFrame(nullptr); // 進捗表示用のダミー
        if (ret != RGY_ERR_NONE && ret != RGY_ERR_MORE_DATA && ret != RGY_ERR_MORE_BITSTREAM) {
            PrintMes(RGY_LOG_ERROR, _T("Error in reader: %s.\n"), get_err_mes(ret));
            return ret;
        }
        m_inputBitstreamEOF |= (ret == RGY_ERR_MORE_DATA || ret == RGY_ERR_MORE_BITSTREAM);

        // 音声等抽出のため、入力ファイルの読み込みを進める
        //この関数がMFX_ERR_NONE以外を返せば、入力ビットストリームは終了
        ret = m_input->GetNextBitstream(&m_decInputBitstream);
        m_inputBitstreamEOF |= (ret == RGY_ERR_MORE_DATA || ret == RGY_ERR_MORE_BITSTREAM);
        if (ret != RGY_ERR_NONE && ret != RGY_ERR_MORE_DATA && ret != RGY_ERR_MORE_BITSTREAM) {
            PrintMes(RGY_LOG_ERROR, _T("Error in reader: %s.\n"), get_err_mes(ret));
            return ret; //エラー
        }
        m_decInputBitstream.clear();

        if (m_taskAudio) {
            ret = m_taskAudio->extractAudio(m_inFrames);
            if (ret != RGY_ERR_NONE) {
                return ret;
            }
        }

        // 定期的に全スレッドでエラー終了したものがないかチェックする
        if ((m_inFrames & 15) == 0) {
            if ((ret = m_parallelEnc->checkAllProcessErrors()) != RGY_ERR_NONE) {
                return ret; //エラー
            }
        }

        auto bsOut = m_bitStreamOut.get([](RGYBitstream *bs) {
            auto sts = mfxBitstreamInit(bs->bsptr(), 1 * 1024 * 1024);
            if (sts != MFX_ERR_NONE) {
                return 1;
            }
            return 0;
        });
        RGYOutputRawPEExtHeader header;
        ret = getBitstream(bsOut.get(), header);
        if (ret != RGY_ERR_NONE && ret != RGY_ERR_MORE_BITSTREAM) {
            return ret;
        }
        if (ret == RGY_ERR_NONE && bsOut->size() > 0) {
            std::vector<std::shared_ptr<RGYFrameData>> metadatalist;
            const auto duration = (ENCODER_QSV) ? header.duration : bsOut->duration(); // QSVの場合、Bitstreamにdurationの値がないため、durationはheaderから取得する
            m_encTimestamp->add(bsOut->pts(), header.inputFrameIdx, header.encodeFrameIdx, duration, metadatalist);
            if (m_firstPts < 0) m_firstPts = bsOut->pts();
            m_maxPts = std::max(m_maxPts, bsOut->pts());
            m_maxEncFrameIdx = std::max(m_maxEncFrameIdx, header.encodeFrameIdx);
            m_maxInputFrameIdx = std::max(m_maxInputFrameIdx, header.inputFrameIdx);
            PrintMes(m_tsDebug ? RGY_LOG_WARN : RGY_LOG_TRACE, _T("Packet: pts %lld, dts: %lld, duration: %d, input idx: %lld, encode idx: %lld, size %lld.\n"), bsOut->pts(), bsOut->dts(), duration, header.inputFrameIdx, header.encodeFrameIdx, bsOut->size());
            if (m_timecode) {
                m_timecode->write(bsOut->pts(), m_outputTimebase);
            }
            m_durationCheck.add(bsOut->pts());
            m_outQeueue.push_back(std::make_unique<PipelineTaskOutputBitstream>(nullptr, bsOut, nullptr));
        }
        if (m_inputBitstreamEOF && ret == RGY_ERR_MORE_BITSTREAM && m_taskAudio) {
            m_taskAudio->flushAudio();
        }
        return (m_inputBitstreamEOF && ret == RGY_ERR_MORE_BITSTREAM) ? RGY_ERR_MORE_BITSTREAM : RGY_ERR_NONE;
    }
};

class PipelineTaskTrim : public PipelineTask {
protected:
    const sTrimParam &m_trimParam;
    RGYInput *m_input;
    RGYParallelEnc *m_parallelEnc;
    rgy_rational<int> m_srcTimebase;
public:
    PipelineTaskTrim(const sTrimParam &trimParam, RGYInput *input, RGYParallelEnc *parallelEnc, const rgy_rational<int>& srcTimebase, int outMaxQueueSize, mfxVersion mfxVer, std::shared_ptr<RGYLog> log) :
        PipelineTask(PipelineTaskType::TRIM, outMaxQueueSize, nullptr, mfxVer, log),
        m_trimParam(trimParam), m_input(input), m_parallelEnc(parallelEnc), m_srcTimebase(srcTimebase) {
    };
    virtual ~PipelineTaskTrim() {};

    virtual void setStopWatch() override {
        m_stopwatch = std::make_unique<PipelineTaskStopWatch>(
            std::vector<tstring>{ _T("") },
            std::vector<tstring>{_T("")}
        );
    }
    virtual bool isPassThrough() const override { return true; }
    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override { return std::nullopt; };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; };

    virtual RGY_ERR sendFrame([[maybe_unused]] std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (m_stopwatch) m_stopwatch->set(0);
        if (!frame) {
            return RGY_ERR_MORE_DATA;
        }
        m_inFrames++;
        PipelineTaskOutputSurf *taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
        // --preview-serverの窓の外のフレーム(開始時刻より前で捨てる分、上限を超えた分)は、フィルタへ渡さない。
        bool keepPreview = true;
        const auto previewErr = m_input->checkPreviewWindow(taskSurf->surf().frame()->timestamp(), m_srcTimebase, keepPreview);
        if (previewErr != RGY_ERR_NONE) return previewErr;
        if (!keepPreview) return RGY_ERR_NONE;
        if (!frame_inside_range(taskSurf->surf().frame()->inputFrameId(), m_trimParam.list).first) {
            return RGY_ERR_NONE;
        }
        const auto surfPts = (int64_t)taskSurf->surf().frame()->timestamp();
        if (m_parallelEnc) {
            auto finKeyPts = m_parallelEnc->getVideoEndKeyPts();
            if (finKeyPts >= 0 && surfPts >= finKeyPts) {
                m_parallelEnc->setVideoFinished();
                return RGY_ERR_NONE;
            }
        }
        if (!m_input->checkTimeSeekTo(surfPts, m_srcTimebase)) {
            return RGY_ERR_NONE; //seektoにより脱落させるフレーム
        }
        m_outQeueue.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, taskSurf->surf(), taskSurf->syncpoint()));
        if (m_stopwatch) m_stopwatch->add(0, 0);
        return RGY_ERR_NONE;
    }
};

class PipelineTaskMFXVpp : public PipelineTask {
protected:
    QSVVppMfx *m_vpp;
    bool m_syncOutput;
    rgy_rational<int> m_outputTimebase;
    RGYTimestamp m_timestamp;
    mfxVideoParam& m_mfxVppParams;
    bool m_bypass; // 解像度変更対応のためだけに常設されたブロックで、まだ解像度変更が起きていないため素通ししている状態
    int m_outMaxQueueSizeOrig; // バイパス解除時に戻すためのキューサイズ
public:
    // バイパス中はキューサイズを0にして、受け取ったフレームを即座に後続タスクへ渡す。
    // PipelineTaskCheckPTSは--avsync forcecfrでのフレーム水増し時に同一のmfxFrameSurface1を共有し、
    // timestampはgetOutput直後のみ有効という前提で動いているため、ここで1フレームでも抱えると
    // 次のcheckptsのgetOutputでtimestamp/durationが上書きされて壊れる。
    PipelineTaskMFXVpp(MFXVideoSession *mfxSession, int outMaxQueueSize, QSVVppMfx *mfxvpp, mfxVideoParam& vppParams, mfxVersion mfxVer, rgy_rational<int> outputTimebase, bool timestampPassThrough, bool bypass, std::shared_ptr<RGYLog> log)
        : PipelineTask(PipelineTaskType::MFXVPP, bypass ? 0 : outMaxQueueSize, mfxSession, mfxVer, log), m_vpp(mfxvpp), m_syncOutput(false), m_outputTimebase(outputTimebase), m_timestamp(RGYTimestamp(timestampPassThrough, false)), m_mfxVppParams(vppParams), m_bypass(bypass), m_outMaxQueueSizeOrig(outMaxQueueSize) {
    };
    virtual ~PipelineTaskMFXVpp() {};
    void setVpp(QSVVppMfx *mfxvpp) { m_vpp = mfxvpp; };
    void setSyncOutput(const int maxQueueSize) {
        m_syncOutput = true;
        m_outMaxQueueSizeOrig = std::max(0, maxQueueSize);
        // バイパス中は同一サーフェスの時刻を保持できないため、即座に後段へ渡す。
        if (!m_bypass) setOutputMaxQueueSize(m_outMaxQueueSizeOrig);
    }
    virtual int additionalOutputSurfaces() const override {
        // 従来の1枚保持に加えて先行投入する分を、共有サーフェスの確保に反映する。
        return m_syncOutput ? std::max(0, m_outMaxQueueSizeOrig - 1) : 0;
    }
    virtual RGY_ERR getOutput(const bool sync, std::vector<std::unique_ptr<PipelineTaskOutput>>& output) override {
        if (!m_syncOutput || m_bypass) return PipelineTask::getOutput(sync, output);
        if (m_stopwatch) m_stopwatch->set(1);
        while (!m_outQeueue.empty()) {
            // 上限以下では完了だけを確認し、未完了なら次の入力処理へ戻る。
            // 上限超過時と、上限を0にする終端処理だけは最古の出力を待つ。
            const auto wait = (int)m_outQeueue.size() > m_outMaxQueueSize ? MSDK_WAIT_INTERVAL : 0;
            const auto err = syncOutput(m_outQeueue.front().get(), wait);
            if (err == RGY_WRN_IN_EXECUTION) break;
            if (err != RGY_ERR_NONE) return err;
            auto out = std::move(m_outQeueue.front());
            m_outQeueue.pop_front();
            out->depend_clear();
            m_outFrames++;
            output.push_back(std::move(out));
        }
        if (m_stopwatch) m_stopwatch->add(1, 0);
        return RGY_ERR_NONE;
    }
    virtual bool mayBypass() const override { return m_bypass; }
    virtual void setStopWatch() override {
        m_stopwatch = std::make_unique<PipelineTaskStopWatch>(
            std::vector<tstring>{ _T("Reset"), _T("getWorkSurf"), _T("RunFrameVppAsync"), _T("DeviceBusy"), _T("PushQueue") },
            std::vector<tstring>{_T("")}
        );
    }
protected:
    RGY_ERR requiredSurfInOut(std::array<mfxFrameAllocRequest,2>& allocRequest) {
        for (auto& request : allocRequest) {
            memset(&request, 0, sizeof(request));
        }
        // allocRequest[0]はvppへの入力, allocRequest[1]はvppからの出力
        auto err = err_to_rgy(m_vpp->mfxvpp()->QueryIOSurf(&m_mfxVppParams, allocRequest.data()));
        if (err < RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("  Failed to get required buffer size for %s: %s\n"), getPipelineTaskTypeName(m_type), get_err_mes(err));
            return err;
        } else if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_WARN, _T("  surface alloc request for %s: %s\n"), getPipelineTaskTypeName(m_type), get_err_mes(err));
        }
        PrintMes(RGY_LOG_DEBUG, _T("  %s required buffer in: %d [%s], out %d [%s]\n"), getPipelineTaskTypeName(m_type),
            allocRequest[0].NumFrameSuggested, qsv_memtype_str(allocRequest[0].Type).c_str(),
            allocRequest[1].NumFrameSuggested, qsv_memtype_str(allocRequest[1].Type).c_str());
        return err;
    }
public:
    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override {
        std::array<mfxFrameAllocRequest,2> allocRequest;
        if (requiredSurfInOut(allocRequest) < RGY_ERR_NONE) { //RGY_WRN_xxx ( > 0) は無視する
            return std::nullopt;
        }
        return std::optional<mfxFrameAllocRequest>(allocRequest[0]);
    };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override {
        std::array<mfxFrameAllocRequest,2> allocRequest;
        if (requiredSurfInOut(allocRequest) < RGY_ERR_NONE) { //RGY_WRN_xxx ( > 0) は無視する
            return std::nullopt;
        }
        return std::optional<mfxFrameAllocRequest>(allocRequest[1]);
    };
    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (m_stopwatch) m_stopwatch->set(0);
        if (frame && frame->type() != PipelineTaskOutputType::SURFACE) {
            PrintMes(RGY_LOG_ERROR, _T("Invalid frame type.\n"));
            return RGY_ERR_UNSUPPORTED;
        }

        mfxStatus vpp_sts = MFX_ERR_NONE;

        const auto estDuration = rational_rescale(1, m_outputTimebase.inv(),
            rgy_rational<int>(m_mfxVppParams.vpp.In.FrameRateExtN, m_mfxVppParams.vpp.In.FrameRateExtD));

        mfxFrameSurface1 *surfVppIn = (frame) ? dynamic_cast<PipelineTaskOutputSurf *>(frame.get())->surf().mfx()->surf() : nullptr;
        const int expectedInputWidth = m_vpp->inputWidthBeforeCrop();
        const int expectedInputHeight = m_vpp->inputHeightBeforeCrop();
        // バイパスの解除は一方向で、一度解除したらバイパスへは戻らない。
        // 元の解像度に戻ったとしても、VPPは常に初期解像度へ正規化して出力するので通し続けて問題ない。
        if (m_bypass) {
            if (surfVppIn == nullptr) {
                return RGY_ERR_MORE_DATA; // バイパス中はVPP内部にフレームを溜めていないのでflushは不要
            }
            if (surfVppIn->Info.CropW != expectedInputWidth || surfVppIn->Info.CropH != expectedInputHeight) {
                PrintMes(RGY_LOG_DEBUG, _T("resolution change: MFX VPP bypass disabled: %dx%d -> %dx%d.\n"),
                    expectedInputWidth, expectedInputHeight, (int)surfVppIn->Info.CropW, (int)surfVppIn->Info.CropH);
                m_bypass = false;
                setOutputMaxQueueSize(m_outMaxQueueSizeOrig);
            } else {
                // バイパス中はフレームに一切手を加えず素通しする(MFX VPPを通さないので画質・timestampともに無変換)。
                // ただしm_timestampの内部状態(offsetの基準・last_check_pts)は通常経路と同じ順序で進めておかないと、
                // バイパス解除後の最初のcheck()がその時点のptsをoffsetの基準にしてしまい、対応関係が壊れる。
                // check()の戻り値はフレームへ書き戻さない(書き戻すとRFF等でtimestampが通常経路の補間に置き換わってしまう)。
                auto taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
                const auto input = taskSurf->surf().frame();
                m_timestamp.add(surfVppIn->Data.TimeStamp, input->inputFrameId(), m_inFrames, estDuration, input->dataList());
                m_timestamp.clean(m_timestamp.check(input->timestamp()));
                m_inFrames++;
                m_outQeueue.push_back(std::move(frame));
                if (m_stopwatch) m_stopwatch->add(0, 0);
                return RGY_ERR_NONE;
            }
        }
        if (surfVppIn != nullptr) {
            const auto picStructPrev = m_mfxVppParams.vpp.In.PicStruct;
            bool picStructChanged = false;
            // インタレ解除を使用中、入力フレームのインタレが変更になると、そのまま処理を継続すると device busyで処理がフリーズしてしまうことがある
            // そのため、インタレ解除設定が変更になった場合は、フィルタをリセットする
            if (m_vpp->isDeinterlace()) {
                const bool doubleRateDeinterlace =
                    (uint64_t)m_mfxVppParams.vpp.Out.FrameRateExtN * m_mfxVppParams.vpp.In.FrameRateExtD
                    > (uint64_t)m_mfxVppParams.vpp.In.FrameRateExtN * m_mfxVppParams.vpp.Out.FrameRateExtD;
                if (doubleRateDeinterlace && surfVppIn->Info.PicStruct == MFX_PICSTRUCT_PROGRESSIVE) {
                    // bobなどの倍速インタレ解除設定を残したまま入力だけprogressiveへResetすると、
                    // joined session全体がdevice busyのまま停止することがある。
                    surfVppIn->Info.PicStruct = m_mfxVppParams.vpp.In.PicStruct;
                }
                if ((m_vpp->deinterlaceMode() & (RGYMFX_DEINTERLACE_MODE::TFF | RGYMFX_DEINTERLACE_MODE::BFF)) != RGYMFX_DEINTERLACE_MODE::AUTO) {
                    surfVppIn->Info.PicStruct = m_mfxVppParams.vpp.In.PicStruct;
                } else if (surfVppIn->Info.PicStruct != m_mfxVppParams.vpp.In.PicStruct) {
                    picStructChanged = true;
                    PrintMes(RGY_LOG_DEBUG, _T("Change deinterlace settings input: %s -> %s.\n"), MFXPicStructToStr(picStructPrev).c_str(), MFXPicStructToStr(surfVppIn->Info.PicStruct).c_str());
                }
            }

            const auto newInputInfo = surfVppIn->Info;
            const auto picStructNext = (picStructChanged) ? newInputInfo.PicStruct : picStructPrev;
            const bool resChanged = newInputInfo.CropW != expectedInputWidth || newInputInfo.CropH != expectedInputHeight;
            if (resChanged) {
                PrintMes(RGY_LOG_DEBUG, _T("input resolution change detected in MFX VPP: %dx%d -> %dx%d, flushing filter.\n"),
                    expectedInputWidth, expectedInputHeight, (int)newInputInfo.CropW, (int)newInputInfo.CropH);
            }
            if (resChanged || picStructChanged) {
                // 入力情報変更前のフレームをすべて出力してからVPPをリセットする。
                auto sts = RGY_ERR_NONE;
                while (sts == RGY_ERR_NONE) {
                    auto flushFrame = std::unique_ptr<PipelineTaskOutput>();
                    sts = sendFrame(flushFrame);
                    if (sts == RGY_ERR_MORE_DATA) {
                        break;
                    } else if (sts != RGY_ERR_NONE) {
                        PrintMes(RGY_LOG_ERROR, _T("  Failed to flush filter on input change (resolution %dx%d -> %dx%d, PicStruct %s -> %s): %s.\n"),
                            expectedInputWidth, expectedInputHeight, (int)newInputInfo.CropW, (int)newInputInfo.CropH,
                            MFXPicStructToStr(picStructPrev).c_str(), MFXPicStructToStr(picStructNext).c_str(), get_err_mes(sts));
                        return sts;
                    }
                }

                // VPPをCloseする前に、キューに残った非同期出力を完了させる。
                // 未完了のままCloseすると、入力に使ったデコード面が解放されず後続のデコードが停止することがある。
                for (auto& output : m_outQeueue) {
                    sts = output->waitsync();
                    if (sts != RGY_ERR_NONE) {
                        PrintMes(RGY_LOG_ERROR, _T("  Failed to wait for filter output on input change (resolution %dx%d -> %dx%d, PicStruct %s -> %s): %s.\n"),
                            expectedInputWidth, expectedInputHeight, (int)newInputInfo.CropW, (int)newInputInfo.CropH,
                            MFXPicStructToStr(picStructPrev).c_str(), MFXPicStructToStr(picStructNext).c_str(), get_err_mes(sts));
                        return sts;
                    }
                }

                // PicStructを先に反映しておくことで、解像度変更と同時の場合も1回のResetに統合する。
                if (picStructChanged) {
                    m_mfxVppParams.vpp.In.PicStruct = picStructNext;
                }
                sts = (resChanged)
                    ? m_vpp->ResetInputResolution(newInputInfo)
                    : m_vpp->Reset(m_mfxVppParams.vpp.Out, m_mfxVppParams.vpp.In);
                if (sts != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("  Failed to reset filter on input change (resolution %dx%d -> %dx%d, PicStruct %s -> %s): %s.\n"),
                        expectedInputWidth, expectedInputHeight, (int)newInputInfo.CropW, (int)newInputInfo.CropH,
                        MFXPicStructToStr(picStructPrev).c_str(), MFXPicStructToStr(picStructNext).c_str(), get_err_mes(sts));
                    return sts;
                }
                if (resChanged) {
                    PrintMes(RGY_LOG_DEBUG, _T("input resolution changed in MFX VPP: %dx%d -> %dx%d, filter reset completed.\n"),
                        expectedInputWidth, expectedInputHeight, (int)newInputInfo.CropW, (int)newInputInfo.CropH);
                }
                if (picStructChanged) {
                    PrintMes(RGY_LOG_DEBUG, _T("deinterlace settings input changed: %s -> %s, filter reset completed.\n"),
                        MFXPicStructToStr(picStructPrev).c_str(), MFXPicStructToStr(picStructNext).c_str());
                }
            }
        }
        //vpp前に、vpp用のパラメータでFrameInfoを更新
        copy_crop_info(surfVppIn, &m_mfxVppParams.vpp.In);
        if (surfVppIn) {
            // durationは適用でもfpsから設定しておく --vpp-deinterlace bobでも入力がRFFやプログレッシブだと2フレーム目を投入する前にフレーム出力が出る場合があり、durationを設定しておかないとおかしくなる
            // 遅延や倍速出力でも入力フレームIDと同じ時刻の付加情報を引き継ぐ。
            const auto input = dynamic_cast<PipelineTaskOutputSurf *>(frame.get())->surf().frame();
            m_timestamp.add(surfVppIn->Data.TimeStamp, input->inputFrameId(), m_inFrames, estDuration, input->dataList());
            surfVppIn->Data.DataFlag |= MFX_FRAMEDATA_ORIGINAL_TIMESTAMP;
            m_inFrames++;
        }
        if (m_stopwatch) m_stopwatch->add(0, 0);


        bool vppMoreOutput = false;
        do {
            if (m_stopwatch) m_stopwatch->set(0);
            vppMoreOutput = false;
            auto surfVppOut = getWorkSurf();
            mfxSyncPoint lastSyncPoint = nullptr;
            if (m_stopwatch) m_stopwatch->add(0, 1);
            for (int i = 0; ; i++) {
                if (m_stopwatch) m_stopwatch->set(0);
                //bob化の際、pSurfVppInに連続で同じフレーム(同じtimestamp)を投入すると、
                //最初のフレームには設定したtimestamp、次のフレームにはMFX_TIMESTAMP_UNKNOWNが設定されて出てくる
                //特別pSurfVppOut側のTimestampを設定する必要はなさそう
                mfxSyncPoint VppSyncPoint = nullptr;
                vpp_sts = m_vpp->mfxvpp()->RunFrameVPPAsync(surfVppIn, surfVppOut.mfx()->surf(), nullptr, &VppSyncPoint);
                lastSyncPoint = VppSyncPoint;
                if (m_stopwatch) m_stopwatch->add(0, 2);

                if (MFX_ERR_NONE < vpp_sts && !VppSyncPoint) {
                    if (MFX_WRN_DEVICE_BUSY == vpp_sts) {
                        // 先行投入でVPPが埋まった場合、未同期の出力を進めて空きを作る。
                        auto pending = m_syncOutput ? std::find_if(m_outQeueue.begin(), m_outQeueue.end(), [](const auto& output) {
                            return output->syncpoint() != nullptr;
                        }) : m_outQeueue.end();
                        if (pending != m_outQeueue.end()) {
                            if (const auto err = syncOutput(pending->get()); err != RGY_ERR_NONE) return err;
                        } else {
                            sleep_hybrid(i);
                        }
                    }
                    if (i > 1024 * 1024 * 30) {
                        PrintMes(RGY_LOG_ERROR, _T("device kept on busy for 30s, unknown error occurred.\n"));
                        return RGY_ERR_GPU_HANG;
                    }
                } else if (MFX_ERR_NONE < vpp_sts && VppSyncPoint) {
                    vpp_sts = MFX_ERR_NONE;
                    break;
                } else {
                    break;
                }
                if (m_stopwatch) m_stopwatch->add(0, 3);
            }
            if (m_stopwatch) m_stopwatch->add(0, 3);

            if (surfVppIn && vpp_sts == MFX_ERR_MORE_DATA) {
                vpp_sts = MFX_ERR_NONE;
            } else if (vpp_sts == MFX_ERR_MORE_SURFACE) {
                vppMoreOutput = true;
                vpp_sts = MFX_ERR_NONE;
            } else if (vpp_sts != MFX_ERR_NONE) {
                return err_to_rgy(vpp_sts);
            }

            if (lastSyncPoint != nullptr) {
                //bob化の際に増えたフレームのTimeStampには、MFX_TIMESTAMP_UNKNOWNが設定されているのでこれを補間して修正する
                auto tsMap = m_timestamp.check(surfVppOut.frame()->timestamp());
                surfVppOut.frame()->setTimestamp(tsMap.timestamp);
                surfVppOut.frame()->setInputFrameId((int)tsMap.inputFrameId);
                surfVppOut.frame()->setDataList(tsMap.dataList);
                m_timestamp.clean(tsMap);
                // 実際のVPP出力だけを識別し、バイパス時の復号出力には追加同期しない。
                m_outQeueue.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, surfVppOut, lastSyncPoint, true));
            }
            if (m_stopwatch) m_stopwatch->add(0, 4);
        } while (vppMoreOutput);
        return err_to_rgy(vpp_sts);
    }
};

class PipelineTaskVideoQualityMetric : public PipelineTask {
private:
    std::shared_ptr<RGYOpenCLContext> m_cl;
    RGYFilterSsim *m_videoMetric;
#if ENABLE_QSV_OPENCL_INPUT_COPY
    std::unique_ptr<QSVOpenCLInputCopy> m_inputCopy;
#endif
    std::unordered_map<mfxFrameSurface1 *, std::unique_ptr<RGYCLFrameInterop>> m_surfVppInInterop;
    MemType m_memType;
public:
    PipelineTaskVideoQualityMetric(RGYFilterSsim *videoMetric, std::shared_ptr<RGYOpenCLContext> cl, MemType memType, QSVAllocator *allocator, MFXVideoSession *mfxSession, int outMaxQueueSize, mfxVersion mfxVer, std::shared_ptr<RGYLog> log)
        : PipelineTask(PipelineTaskType::VIDEOMETRIC, outMaxQueueSize, mfxSession, mfxVer, log), m_cl(cl), m_videoMetric(videoMetric), m_surfVppInInterop(), m_memType(memType) {
        m_allocator = allocator;
    };

    virtual bool isPassThrough() const override { return true; }
    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override { return std::nullopt; };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; };
    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (!frame) {
            return RGY_ERR_MORE_DATA;
        }
        //明示的に待機が必要
        frame->depend_clear();
        // このタスクはpass-throughのため、VPP(MFX)→エンコーダ(MFX)間ではパイプライン側の同期が行われない。
        // 未完了の面を読むと、前のフレームの内容と比較したりvaSyncSurfaceが失敗したりするので、ここで完了を待つ。
        if (const auto syncErr = frame->waitsync(); syncErr != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to sync input frame before video metric: %s.\n"), get_err_mes(syncErr));
            return (syncErr < RGY_ERR_NONE) ? syncErr : RGY_ERR_GPU_HANG;
        }

        RGYCLFrameInterop *clFrameInInterop = nullptr;
        PipelineTaskOutputSurf *taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
        if (taskSurf == nullptr) {
            PrintMes(RGY_LOG_ERROR, _T("Invalid task surface.\n"));
            return RGY_ERR_NULL_PTR;
        }
        RGYFrameInfo inputFrame;
        mfxFrameSurface1 *surfVppIn = taskSurf->surf().mfx()->surf();
        if (surfVppIn != nullptr) {
#if ENABLE_QSV_OPENCL_INPUT_COPY
            if (useQSVOpenCLInputCopy(m_memType, m_allocator)) {
                if (!m_inputCopy) m_inputCopy = std::make_unique<QSVOpenCLInputCopy>();
                const auto copyErr = m_inputCopy->prepare(surfVppIn, m_allocator, m_cl.get(), m_cl->queue(), m_videoMetric->GetFilterParam()->frameIn);
                if (copyErr != RGY_ERR_NONE) {
                    if (m_memType == VA_MEMORY && copyErr == RGY_ERR_UNSUPPORTED) {
                        m_inputCopy.reset();
                    } else {
                        PrintMes(RGY_LOG_ERROR, _T("Failed to copy input surface before video metric: %s.\n"), get_err_mes(copyErr));
                        return copyErr;
                    }
                } else {
                    clFrameInInterop = m_inputCopy->interop();
                }
            }
#endif
            if (!clFrameInInterop) {
                if (m_surfVppInInterop.count(surfVppIn) == 0) {
                    m_surfVppInInterop[surfVppIn] = getOpenCLFrameInterop(surfVppIn, m_memType, CL_MEM_READ_ONLY, m_allocator, m_cl.get(), m_cl->queue(), m_videoMetric->GetFilterParam()->frameIn);
                }
                clFrameInInterop = m_surfVppInInterop[surfVppIn].get();
            }
            if (!clFrameInInterop) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to get OpenCL interop [in].\n"));
                return RGY_ERR_NULL_PTR;
            }
            auto err = clFrameInInterop->acquire(m_cl->queue());
            if (err != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to acquire OpenCL interop [in]: %s.\n"), get_err_mes(err));
                return RGY_ERR_NULL_PTR;
            }
            clFrameInInterop->frame.flags = taskSurf->surf().frame()->flags();
            clFrameInInterop->frame.timestamp = taskSurf->surf().frame()->timestamp();
            clFrameInInterop->frame.inputFrameId = taskSurf->surf().frame()->inputFrameId();
            clFrameInInterop->frame.picstruct = taskSurf->surf().frame()->picstruct();
            inputFrame = clFrameInInterop->frameInfo();
        } else if (auto clframe = taskSurf->surf().cl(); clframe != nullptr) {
            //OpenCLフレームが出てきた時の場合
            inputFrame = clframe->frameInfo();
        } else {
            PrintMes(RGY_LOG_ERROR, _T("Invalid input frame.\n"));
            return RGY_ERR_NULL_PTR;
        }
        //フレームを転送
        RGYOpenCLEvent inputReleaseEvent;
        int dummy = 0;
        auto err = m_videoMetric->filter(&inputFrame, nullptr, &dummy, m_cl->queue(), &inputReleaseEvent);
        if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to send frame for video metric calcualtion: %s.\n"), get_err_mes(err));
            if (clFrameInInterop) {
                const auto releaseErr = clFrameInInterop->release(&inputReleaseEvent);
#if ENABLE_QSV_OPENCL_INPUT_COPY
                if (m_inputCopy && releaseErr == RGY_ERR_NONE) m_inputCopy->setReleaseEvent(inputReleaseEvent);
#endif
                clFrameInInterop = nullptr;
                if (releaseErr != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to release OpenCL interop [in] after metric error: %s.\n"), get_err_mes(releaseErr));
                } else if (const auto waitErr = inputReleaseEvent.wait(); waitErr != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to wait for OpenCL interop [in] release after metric error: %s.\n"), get_err_mes(waitErr));
                }
            }
            return err;
        }
        if (clFrameInInterop) {
            const auto releaseErr = clFrameInInterop->release(&inputReleaseEvent); // input frameの解放
#if ENABLE_QSV_OPENCL_INPUT_COPY
            if (m_inputCopy && releaseErr == RGY_ERR_NONE) m_inputCopy->setReleaseEvent(inputReleaseEvent);
#endif
            clFrameInInterop = nullptr;
            if (releaseErr != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to release OpenCL interop [in]: %s.\n"), get_err_mes(releaseErr));
                return releaseErr;
            }
        }
        //eventを入力フレームを使用し終わったことの合図として登録する
        taskSurf->addClEvent(inputReleaseEvent);
        m_outQeueue.push_back(std::move(frame));
        return RGY_ERR_NONE;
    }
};

class encCtrlData {
protected:
    mfxEncodeCtrl encCtrl;
    std::vector<uint8_t> dhdr10plus_sei;
    mfxPayload payLoad;
    mfxPayload *payLoads[1];
public:
    encCtrlData() : encCtrl({ 0 }), dhdr10plus_sei(), payLoad({ 0 }), payLoads() {
        payLoads[0] = &payLoad;
        encCtrl.NumPayload = 1;
        encCtrl.Payload = payLoads;
    }

    mfxEncodeCtrl *getCtrlPtr() {
        return &encCtrl;
    }

    bool hasData() const {
        return dhdr10plus_sei.size() > 0;
    }

    void setHDR10PlusPayload(const std::vector<uint8_t>& data) {
        dhdr10plus_sei.clear();
        dhdr10plus_sei.reserve(data.size() + 2);
        dhdr10plus_sei.push_back(USER_DATA_REGISTERED_ITU_T_T35);
        auto datasize = data.size();
        for (; datasize > 0xff; datasize -= 0xff)
            dhdr10plus_sei.push_back((uint8_t)0xff);
        dhdr10plus_sei.push_back((uint8_t)datasize);
        vector_cat(dhdr10plus_sei, data);

        payLoad.Type = USER_DATA_REGISTERED_ITU_T_T35;
        payLoad.Data = dhdr10plus_sei.data();
        payLoad.BufSize = (mfxU16)dhdr10plus_sei.size();
        payLoad.NumBit = (mfxU32)dhdr10plus_sei.size() * 8;
    }
};

class PipelineTaskMFXEncode : public PipelineTask {
protected:
    MFXVideoENCODE *m_encode;
    RGYTimecode *m_timecode;
    RGYTimestamp *m_encTimestamp;
    QSVVideoParam& m_encParams;
    rgy_rational<int> m_outputTimebase;
    RGYListRef<RGYBitstream> m_bitStreamOut;
    QSVRCParam m_baseRC;
    std::vector<QSVRCParam>& m_dynamicRC;
    int m_appliedDynamicRC;
    std::set<int> m_pendingKeyFrames;
    const std::vector<int64_t>& m_keyChapterPts;
    size_t m_nextKeyChapter;
    const RGYHDR10Plus *m_hdr10plus;
    const DOVIRpu *m_doviRpu;
    encCtrlData m_encCtrlData;
    const bool m_syncInput;
public:
    PipelineTaskMFXEncode(
        MFXVideoSession *mfxSession, int outMaxQueueSize, MFXVideoENCODE *mfxencode, mfxVersion mfxVer, QSVVideoParam& encParams,
        RGYTimecode *timecode, RGYTimestamp *encTimestamp, rgy_rational<int> outputTimebase, std::vector<QSVRCParam>& dynamicRC,
        const std::vector<int>& keyFrameIds, const std::vector<int64_t>& keyChapterPts,
        const RGYHDR10Plus *hdr10plus, const DOVIRpu *doviRpu, bool syncInput, std::shared_ptr<RGYLog> log)
        : PipelineTask(PipelineTaskType::MFXENCODE, outMaxQueueSize, mfxSession, mfxVer, log),
        m_encode(mfxencode), m_timecode(timecode), m_encTimestamp(encTimestamp), m_encParams(encParams), m_outputTimebase(outputTimebase), m_bitStreamOut(),
        m_baseRC(getRCParam(encParams)), m_dynamicRC(dynamicRC), m_appliedDynamicRC(-1),
        m_pendingKeyFrames(keyFrameIds.begin(), keyFrameIds.end()), m_keyChapterPts(keyChapterPts), m_nextKeyChapter(0),
        m_hdr10plus(hdr10plus), m_doviRpu(doviRpu),
        m_encCtrlData(), m_syncInput(syncInput) {
    };
    virtual ~PipelineTaskMFXEncode() {
        m_outQeueue.clear(); // m_bitStreamOutが解放されるよう前にこちらを解放する
    };
    void setEnc(MFXVideoENCODE *mfxencode) { m_encode = mfxencode; };
    virtual RGY_ERR getOutput(const bool sync, std::vector<std::unique_ptr<PipelineTaskOutput>>& output) override {
        if (!sync) {
            return PipelineTask::getOutput(sync, output);
        }
        if (m_stopwatch) m_stopwatch->set(1);
        while (!m_outQeueue.empty()) {
            // 保持上限以下でも同期APIを呼び、未開始の処理を進めつつ完了済み出力を回収する。
            // 未完了なら後続のフィルタ処理を進め、上限超過時だけ最古の出力を同期待ちする。
            // 終端処理は保持上限を0にするため、残りの出力をすべて同期待ちして回収できる。
            const auto wait = (int)m_outQeueue.size() > m_outMaxQueueSize ? MSDK_WAIT_INTERVAL : 0;
            const auto err = syncOutput(m_outQeueue.front().get(), wait);
            if (err == RGY_WRN_IN_EXECUTION) {
                break;
            }
            if (err != RGY_ERR_NONE) {
                return err;
            }
            auto out = std::move(m_outQeueue.front());
            m_outQeueue.pop_front();
            out->depend_clear();
            m_outFrames++;
            output.push_back(std::move(out));
        }
        if (m_stopwatch) m_stopwatch->add(1, 0);
        return RGY_ERR_NONE;
    }
    virtual void setStopWatch() override {
        m_stopwatch = std::make_unique<PipelineTaskStopWatch>(
            std::vector<tstring>{ _T("GetBitstream"), _T("Restart"), _T("EncodeFrameAsync"), _T("EncoderBusy") },
            std::vector<tstring>{_T("")}
        );
    }

    QSVRCParam getRCParam(const QSVVideoParam& encParams) {
        mfxExtCodingOption3 *cop3 = nullptr;
        for (size_t i = 0; i < encParams.videoPrm.NumExtParam; i++) {
            if (encParams.videoPrm.ExtParam[i]->BufferId == MFX_EXTBUFF_CODING_OPTION3) {
                cop3 = (mfxExtCodingOption3 *)encParams.videoPrm.ExtParam[i];
                break;
            }
        }
        return QSVRCParam(
            encParams.videoPrm.mfx.RateControlMethod, encParams.videoPrm.mfx.TargetKbps, encParams.videoPrm.mfx.MaxKbps, m_encParams.videoPrm.mfx.BufferSizeInKB*8,
            encParams.videoPrm.mfx.Accuracy, encParams.videoPrm.mfx.Convergence,
            { encParams.videoPrm.mfx.QPI, encParams.videoPrm.mfx.QPP, encParams.videoPrm.mfx.QPB },
            encParams.videoPrm.mfx.ICQQuality, encParams.cop3.QVBRQuality);
    }

    void setRCParam(mfxVideoParam& encParams, const QSVRCParam& rcParams) {
        // rcParams の値を encParams に反映する
        encParams.mfx.RateControlMethod = (decltype(encParams.mfx.RateControlMethod))rcParams.encMode;
        if (encParams.mfx.RateControlMethod == MFX_RATECONTROL_CQP) {
            encParams.mfx.QPI = (decltype(encParams.mfx.QPI))rcParams.qp.qpI;
            encParams.mfx.QPP = (decltype(encParams.mfx.QPP))rcParams.qp.qpP;
            encParams.mfx.QPB = (decltype(encParams.mfx.QPB))rcParams.qp.qpB;
        } else if (encParams.mfx.RateControlMethod == MFX_RATECONTROL_ICQ
                || encParams.mfx.RateControlMethod == MFX_RATECONTROL_LA_ICQ) {
            encParams.mfx.ICQQuality = (decltype(encParams.mfx.ICQQuality))rcParams.icqQuality;
            encParams.mfx.MaxKbps = 0;
        } else {
            const int maxBitrate = (encParams.mfx.RateControlMethod == MFX_RATECONTROL_CQP) ? rcParams.bitrate : ((rcParams.maxBitrate) ? rcParams.maxBitrate : QSV_DEFAULT_MAX_BITRATE);
            const auto maxRCRate = (std::max)((std::max)(rcParams.bitrate, maxBitrate),
                rcParams.vbvBufSize / 8 /*これはbyte単位の指定*/);
            m_encParams.videoPrm.mfx.BRCParamMultiplier = (maxRCRate > USHRT_MAX) ? (mfxU16)(maxRCRate / USHRT_MAX) + 1 : 1;
            encParams.mfx.TargetKbps = (decltype(encParams.mfx.TargetKbps))rcParams.bitrate / m_encParams.videoPrm.mfx.BRCParamMultiplier;
            if (encParams.mfx.RateControlMethod == MFX_RATECONTROL_AVBR) {
                if (rcParams.avbrAccuarcy > 0) {
                    encParams.mfx.Accuracy = (decltype(encParams.mfx.Accuracy))rcParams.avbrAccuarcy;
                }
                if (rcParams.avbrConvergence > 0) {
                    encParams.mfx.Convergence = (decltype(encParams.mfx.Convergence))rcParams.avbrConvergence;
                }
            } else {
                encParams.mfx.MaxKbps = (decltype(encParams.mfx.MaxKbps))maxBitrate / m_encParams.videoPrm.mfx.BRCParamMultiplier;
                if (rcParams.vbvBufSize > 0) {
                    encParams.mfx.BufferSizeInKB = (decltype(encParams.mfx.BufferSizeInKB))((rcParams.vbvBufSize / 8 /*これはbyte単位の指定*/) / m_encParams.videoPrm.mfx.BRCParamMultiplier);
                    encParams.mfx.InitialDelayInKB = encParams.mfx.BufferSizeInKB / 2;
                }
            }
            if (encParams.mfx.RateControlMethod == MFX_RATECONTROL_QVBR && rcParams.qvbrQuality > 0) {
                mfxExtCodingOption3 *cop3 = nullptr;
                for (size_t i = 0; i < encParams.NumExtParam; i++) {
                    if (encParams.ExtParam[i]->BufferId == MFX_EXTBUFF_CODING_OPTION3) {
                        cop3 = (mfxExtCodingOption3 *)encParams.ExtParam[i];
                        break;
                    }
                }
                if (cop3) {
                    cop3->QVBRQuality = (decltype(cop3->QVBRQuality))rcParams.qvbrQuality;
                }
            }
        }
    }

    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override {
        mfxFrameAllocRequest allocRequest = { 0 };
        auto err = err_to_rgy(m_encode->QueryIOSurf(&m_encParams.videoPrm, &allocRequest));
        if (err < RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("  Failed to get required buffer size for %s: %s\n"), getPipelineTaskTypeName(m_type), get_err_mes(err));
            return std::nullopt;
        } else if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_WARN, _T("  surface alloc request for %s: %s\n"), getPipelineTaskTypeName(m_type), get_err_mes(err));
        }
        PrintMes(RGY_LOG_DEBUG, _T("  %s required buffer: %d [%s]\n"), getPipelineTaskTypeName(m_type), allocRequest.NumFrameSuggested, qsv_memtype_str(allocRequest.Type).c_str());
        const int blocksz = (m_encParams.videoPrm.mfx.CodecId == MFX_CODEC_HEVC) ? 32 : 16;
        allocRequest.Info.Width  = (mfxU16)ALIGN(allocRequest.Info.Width,  blocksz);
        allocRequest.Info.Height = (mfxU16)ALIGN(allocRequest.Info.Height, blocksz);
        return std::optional<mfxFrameAllocRequest>(allocRequest);
    };

protected:
    struct FrameBoundary {
        int dynamicRCIndex;
        bool keyFrame;
        bool chapter;
    };

    template<typename T>
    static bool contains(const T value, const T begin, const std::optional<T> end = std::nullopt) {
        return begin <= value && (!end || value < *end);
    }

    FrameBoundary getFrameBoundary(const int inputFrameId, const mfxU64 outputPts) {
        FrameBoundary boundary{ -1, false, false };
        const double timeSec = m_dynamicRC.empty() ? 0.0 : outputPts * (double)m_outputTimebase.n() / m_outputTimebase.d();
        for (int i = 0; i < (int)m_dynamicRC.size(); i++) {
            const auto& prm = m_dynamicRC[i];
            bool matched;
            if (prm.startTime >= 0.0 || prm.endTime >= 0.0) {
                const double start = (prm.startTime < 0.0) ? 0.0 : prm.startTime;
                const double end = (prm.endTime < 0.0) ? std::numeric_limits<double>::max() : prm.endTime;
                matched = contains<double>(timeSec, start, end);
            } else {
                const int end = (prm.end < 0) ? std::numeric_limits<int>::max() : prm.end;
                matched = contains<int64_t>(inputFrameId, prm.start, (int64_t)end + 1);
            }
            if (matched) {
                boundary.dynamicRCIndex = i;
                break;
            }
        }
        boundary.keyFrame = m_pendingKeyFrames.erase(inputFrameId) != 0;
        while (m_nextKeyChapter < m_keyChapterPts.size() && contains(static_cast<int64_t>(outputPts), m_keyChapterPts[m_nextKeyChapter])) {
            boundary.chapter = true;
            m_nextKeyChapter++;
        }
        return boundary;
    }

    RGY_ERR restartEncoder(const int targetDynamicRC) {
        RGY_ERR sts;
        do {
            sts = encodeFrame(nullptr);
        } while (sts == RGY_ERR_NONE);
        if (sts != RGY_ERR_MORE_DATA) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to drain encoder: %s.\n"), get_err_mes(sts));
            return (sts < RGY_ERR_NONE && sts != RGY_ERR_MORE_SURFACE) ? sts : RGY_ERR_UNKNOWN;
        }
        if (m_stopwatch) m_stopwatch->set(0);
        // Closeで同期点が無効になるため、出力キューに保持したまま同期する。
        for (const auto& output : m_outQeueue) {
            if ((sts = syncOutput(output.get())) != RGY_ERR_NONE) {
                return sts;
            }
        }

        // Resetが失敗する環境があるため、CloseとInitでエンコーダを作り直す。
        sts = err_to_rgy(m_encode->Close());
        if (sts != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to close encoder before restart: %s.\n"), get_err_mes(sts));
            return (sts < RGY_ERR_NONE) ? sts : RGY_ERR_UNKNOWN;
        }

        const auto& targetRC = (targetDynamicRC >= 0) ? m_dynamicRC[targetDynamicRC] : m_baseRC;
        if (targetDynamicRC != m_appliedDynamicRC) {
            setRCParam(m_encParams.videoPrm, targetRC);
        }
        sts = err_to_rgy(m_encode->Init(&m_encParams.videoPrm));
        if (sts == RGY_WRN_INCOMPATIBLE_VIDEO_PARAM || sts == RGY_WRN_PARTIAL_ACCELERATION) {
            // 初期化は完了しているので、切替境界のフレームもそのまま投入する。
            PrintMes(RGY_LOG_WARN, _T("Encoder restarted with warning: %s.\n"), get_err_mes(sts));
        } else if (sts != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to restart encoder: %s.\n"), get_err_mes(sts));
            PrintMes(RGY_LOG_ERROR, _T("  parameter was %s.\n"), targetRC.print().c_str());
            return (sts < RGY_ERR_NONE) ? sts : RGY_ERR_UNKNOWN;
        }
        m_appliedDynamicRC = targetDynamicRC;
        if (m_stopwatch) m_stopwatch->add(0, 1);
        return RGY_ERR_NONE;
    }

public:
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; };
    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (frame && frame->type() != PipelineTaskOutputType::SURFACE) {
            PrintMes(RGY_LOG_ERROR, _T("Invalid frame type.\n"));
            return RGY_ERR_UNSUPPORTED;
        }

        // MFX VPP出力の暗黙同期で旧フレームが混入する経路では、変換完了を明示的に待つ。
        // 出力キューによる非同期実行は維持し、エンコーダへ投入する直前に変換の完了を確認する。 (#308)
        if (frame && m_syncInput && dynamic_cast<PipelineTaskOutputSurf *>(frame.get())->isMfxVppOutput()) {
            const auto err = frame->waitsync();
            if (err != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("エンコーダ入力の同期に失敗しました: %s.\n"), get_err_mes(err));
                // 時間切れの警告も停止扱いにし、入力を破棄したまま正常終了することを防ぐ。
                return (err < RGY_ERR_NONE) ? err : RGY_ERR_GPU_HANG;
            }
        }

        std::vector<std::shared_ptr<RGYFrameData>> metadatalist;
        if (m_encParams.videoPrm.mfx.CodecId == MFX_CODEC_HEVC || m_encParams.videoPrm.mfx.CodecId == MFX_CODEC_AV1) {
            if (frame) {
                metadatalist = dynamic_cast<PipelineTaskOutputSurf *>(frame.get())->surf().frame()->dataList();
            }
            if (m_hdr10plus) {
                // 外部からHDR10+を読み込む場合、metadatalist 内のHDR10+の削除
                for (auto it = metadatalist.begin(); it != metadatalist.end(); ) {
                    if ((*it)->dataType() == RGY_FRAME_DATA_HDR10PLUS) {
                        it = metadatalist.erase(it);
                    } else {
                        it++;
                    }
                }
            }
            if (m_doviRpu) {
                // 外部からdoviを読み込む場合、metadatalist 内のdovi rpuの削除
                for (auto it = metadatalist.begin(); it != metadatalist.end(); ) {
                    if ((*it)->dataType() == RGY_FRAME_DATA_DOVIRPU) {
                        it = metadatalist.erase(it);
                    } else {
                        it++;
                    }
                }
            }
        }

        //以下の処理は
        mfxFrameSurface1 *surfEncodeIn = (frame) ? dynamic_cast<PipelineTaskOutputSurf *>(frame.get())->surf().mfx()->surf() : nullptr;
        // 最後の砦。エンコーダは初期化時の解像度でしか動作できないため、上流の正規化漏れをここで検出して明示エラーとする。
        // これがないとMFXは無言で誤った絵(初期解像度の左上に新解像度の絵が貼りついた状態)をエンコードしてしまう。
        if (surfEncodeIn != nullptr
            && (surfEncodeIn->Info.CropW != m_encParams.videoPrm.mfx.FrameInfo.CropW || surfEncodeIn->Info.CropH != m_encParams.videoPrm.mfx.FrameInfo.CropH)) {
            PrintMes(RGY_LOG_ERROR, _T("input resolution changed from %dx%d to %dx%d, which is not supported yet.\n"),
                (int)m_encParams.videoPrm.mfx.FrameInfo.CropW, (int)m_encParams.videoPrm.mfx.FrameInfo.CropH,
                (int)surfEncodeIn->Info.CropW, (int)surfEncodeIn->Info.CropH);
            PrintMes(RGY_LOG_ERROR, _T("  Please split the input file at the resolution change point.\n"));
            return RGY_ERR_UNSUPPORTED;
        }
        if (surfEncodeIn) {
            const auto inputFrameId = dynamic_cast<PipelineTaskOutputSurf *>(frame.get())->surf().frame()->inputFrameId();
            if (inputFrameId < 0) {
                PrintMes(RGY_LOG_ERROR, _T("Invalid inputFrameId: %d.\n"), inputFrameId);
                return RGY_ERR_UNKNOWN;
            }

            const auto outputPts = surfEncodeIn->Data.TimeStamp;
            const auto boundary = getFrameBoundary(inputFrameId, outputPts);
            // 初期化直後の先頭フレームはキーフレームになるため、RCの変更時だけ再初期化する。
            if (boundary.dynamicRCIndex != m_appliedDynamicRC || (m_inFrames > 0 && (boundary.keyFrame || boundary.chapter))) {
                PrintMes(RGY_LOG_DEBUG, _T("Restart encoder at input frame %d, output PTS %lld (RC %d -> %d, keyfile %d, chapter %d).\n"),
                    inputFrameId, (long long)outputPts, m_appliedDynamicRC, boundary.dynamicRCIndex,
                    (int)boundary.keyFrame, (int)boundary.chapter);
                const auto sts = restartEncoder(boundary.dynamicRCIndex);
                if (sts != RGY_ERR_NONE) {
                    return sts;
                }
            }

            if (m_timecode) {
                m_timecode->write(surfEncodeIn->Data.TimeStamp, m_outputTimebase);
            }
            surfEncodeIn->Data.TimeStamp = rational_rescale(surfEncodeIn->Data.TimeStamp, m_outputTimebase, rgy_rational<int>(1, HW_TIMEBASE));
            surfEncodeIn->Data.DataFlag |= MFX_FRAMEDATA_ORIGINAL_TIMESTAMP;
            m_encTimestamp->add(surfEncodeIn->Data.TimeStamp, inputFrameId, m_inFrames, 0, metadatalist);
            m_inFrames++;
            PrintMes(RGY_LOG_TRACE, _T("send encoder %6d/%6d/%10lld.\n"), m_inFrames, inputFrameId, surfEncodeIn->Data.TimeStamp);
        }
        //エンコーダまでたどり着いたフレームについてはdataListを解放
        if (frame) {
            dynamic_cast<PipelineTaskOutputSurf *>(frame.get())->surf().frame()->clearDataList();
        }
        return encodeFrame(surfEncodeIn);
    }

protected:
    RGY_ERR encodeFrame(mfxFrameSurface1 *surfEncodeIn) {
        if (m_stopwatch) m_stopwatch->set(0);
        auto bsOut = m_bitStreamOut.get([enc = m_encode, log = m_log](RGYBitstream *bs) {
            mfxVideoParam par = { 0 };
            mfxStatus sts = enc->GetVideoParam(&par);
            if (sts != MFX_ERR_NONE) {
                log->write(RGY_LOG_ERROR, RGY_LOGT_CORE, _T("Failed to get required output buffer size from encoder: %s\n"), get_err_mes(sts));
                mfxBitstreamClear(bs->bsptr());
                return 1;
            }

            sts = mfxBitstreamInit(bs->bsptr(), par.mfx.BufferSizeInKB * 1000 * (std::max)(1, (int)par.mfx.BRCParamMultiplier));
            if (sts != MFX_ERR_NONE) {
                log->write(RGY_LOG_ERROR, RGY_LOGT_CORE, _T("Failed to allocate memory for output bufffer: %s\n"), get_err_mes(sts));
                mfxBitstreamClear(bs->bsptr());
                return 1;
            }
            return 0;
        });
        if (!bsOut) {
            return RGY_ERR_NULL_PTR;
        }
        if (m_stopwatch) m_stopwatch->add(0, 0);
        if (surfEncodeIn) {
            // タイムスタンプはエンコーダに設定させる。
            bsOut->setPts((uint64_t)MFX_TIMESTAMP_UNKNOWN);
            bsOut->setDts((uint64_t)MFX_TIMESTAMP_UNKNOWN);
        }

        std::unique_ptr<std::chrono::system_clock::time_point> device_busy;
        auto enc_sts = MFX_ERR_NONE;
        mfxSyncPoint lastSyncP = nullptr;
        bool bDeviceBusy = false;
        for (int i = 0; ; i++) {
            if (m_stopwatch) m_stopwatch->set(0);
            auto ctrlPtr = (m_encCtrlData.hasData()) ? m_encCtrlData.getCtrlPtr() : nullptr;
            enc_sts = m_encode->EncodeFrameAsync(ctrlPtr, surfEncodeIn, bsOut->bsptr(), &lastSyncP);
            bDeviceBusy = false;
            if (m_stopwatch) m_stopwatch->add(0, 2);

            if (MFX_ERR_NONE < enc_sts && lastSyncP == nullptr) {
                bDeviceBusy = true;
                if (enc_sts == MFX_WRN_DEVICE_BUSY) {
                    // 保留中の出力を同期してエンコーダの空きを作る。単に再投入を繰り返すと、
                    // 同期を待っているタスクが残ったままビジー状態から復帰できないことがある。
                    auto pending = std::find_if(m_outQeueue.begin(), m_outQeueue.end(), [](const auto& output) {
                        return output->syncpoint() != nullptr;
                    });
                    if (pending != m_outQeueue.end()) {
                        if (const auto err = syncOutput(pending->get()); err != RGY_ERR_NONE) {
                            return err;
                        }
                        device_busy.reset();
                        continue;
                    }
                    // キュー拡大時のビジー再試行でCPUを占有しないよう、短時間待ってから再投入する。
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    if (!device_busy) {
                        device_busy = std::make_unique<std::chrono::system_clock::time_point>(std::chrono::system_clock::now());
                    } else if ((i & 1023) == 0) {
                        // 15秒以上エンコーダがビジー状態が続いている場合、エンコーダが復帰しないと判断する
                        const auto now = std::chrono::system_clock::now();
                        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - *device_busy).count();
                        if (elapsed > 15) {
                            PrintMes(RGY_LOG_ERROR, _T("device kept on busy for 15s, unknown error occurred.\n"));
                            return RGY_ERR_GPU_HANG;
                        }
                    }
                }
            } else if (MFX_ERR_NONE < enc_sts && lastSyncP != nullptr) {
                enc_sts = MFX_ERR_NONE;
                break;
            } else if (enc_sts == MFX_ERR_NOT_ENOUGH_BUFFER) {
                enc_sts = mfxBitstreamExtend(bsOut->bsptr(), (uint32_t)bsOut->bufsize() * 3 / 2);
                if (enc_sts < MFX_ERR_NONE) return err_to_rgy(enc_sts);
            } else if (enc_sts < MFX_ERR_NONE && (enc_sts != MFX_ERR_MORE_DATA && enc_sts != MFX_ERR_MORE_SURFACE)) {
                PrintMes(RGY_LOG_ERROR, _T("EncodeFrameAsync error: %s.\n"), get_err_mes(enc_sts));
                break;
            } else {
                QSV_IGNORE_STS(enc_sts, MFX_ERR_MORE_BITSTREAM);
                break;
            }
            if (m_stopwatch) m_stopwatch->add(0, 3);
        }
        if (lastSyncP != nullptr) {
            m_outQeueue.push_back(std::make_unique<PipelineTaskOutputBitstream>(m_mfxSession, bsOut, lastSyncP));
        }
        return err_to_rgy(enc_sts);
    }

};

class PipelineTaskOpenCL : public PipelineTask {
protected:
    static const int OPENCL_ACQUIRE_QUEUE_DEPTH = 3;
    static const int OPENCL_RELEASE_QUEUE_DEPTH = 3;
    // 入力は4件で安定したが、出力は4件でArc B580の終盤ハングを確認したため2件に抑える。
    // いずれも1へ戻せば従来の単一フレーム処理になる。
    static const int OPENCL_ACQUIRE_BATCH_SIZE = 4;
    static const int OPENCL_RELEASE_BATCH_SIZE = 1;
    // 入力の先読みが満杯の間だけ段階的にCPUを明け渡す。
    // 1枚補充するたびに1ms休止すると供給速度に上限ができるため、復帰後8msは休止を抑える。
    class WorkerWait {
        uint32_t m_count;
        bool m_allowSleep;
        std::chrono::steady_clock::time_point& m_lastSleepEnd;
    public:
        WorkerWait(bool allowSleep, std::chrono::steady_clock::time_point& lastSleep) :
            m_count(0), m_allowSleep(allowSleep), m_lastSleepEnd(lastSleep) {}
        void wait() {
            rgy_yield();
            if ((++m_count & 255) == 0) {
                if (m_allowSleep && m_count >= 1024) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - m_lastSleepEnd >= std::chrono::milliseconds(8)) {
#if defined(_WIN32) || defined(_WIN64)
                        Sleep(1);
#else
                        const timespec duration = { 0, 1000000 };
                        nanosleep(&duration, nullptr);
#endif
                        m_lastSleepEnd = std::chrono::steady_clock::now();
                        return;
                    }
                }
#if defined(_WIN32) || defined(_WIN64)
                Sleep(0);
#else
                sched_yield();
#endif
            }
        }
    };
    struct AcquireWork {
        std::unique_ptr<PipelineTaskOutput> frame;
        RGYFrameInfo frameInfo;
        bool drain;
        bool stop;
        AcquireWork() : frame(), frameInfo(), drain(false), stop(false) {};
    };
    struct AcquireReady {
        std::unique_ptr<PipelineTaskOutput> frame;
        std::unique_ptr<RGYCLFrame> clFrame;
        RGYFrameInfo frameInfo;
        RGYOpenCLEvent readyEvent;
        bool waitReadyEvent;
        bool directYv12Converted;
        bool drain;
        AcquireReady() : frame(), clFrame(), frameInfo(), readyEvent(), waitReadyEvent(false), directYv12Converted(false), drain(false) {};
    };
    struct AcquireFrameHold {
        std::unique_ptr<RGYCLFrame> frame;
        RGYOpenCLEvent event;
        bool waitEvent;
        AcquireFrameHold(std::unique_ptr<RGYCLFrame>&& frame_, const RGYOpenCLEvent& event_, bool waitEvent_)
            : frame(std::move(frame_)), event(event_), waitEvent(waitEvent_) {};
    };
    struct ReleaseAcquireWork {
        PipelineTaskSurface surf;
        RGYFrameInfo frameOut; //acquire要求時点でのチェーン最終段の出力フレーム情報。解像度変更でチェーンを再構築するとm_vpFilters.back()が入れ替わるため、ワーカースレッド側で参照すると再構築後の値を拾ってしまう。要求時点の値をここに固定して渡す
        bool stop;
        ReleaseAcquireWork() : surf(), frameOut(), stop(false) {};
    };
    struct ReleaseReady {
        PipelineTaskSurface surf;
        RGYCLFrameInterop *interop;
        RGYOpenCLEvent acquireEvent;
        bool waitAcquireEvent;
        ReleaseReady() : surf(), interop(nullptr), acquireEvent(), waitAcquireEvent(false) {};
    };
    struct ReleaseWork {
        PipelineTaskSurface surf;
        RGYCLFrameInterop *interop;
        RGYOpenCLEvent cropDoneEvent;
        RGYFrameInfo encSurfaceInfo;
        bool waitCropDoneEvent;
        bool stop;
        ReleaseWork() : surf(), interop(nullptr), cropDoneEvent(), encSurfaceInfo(), waitCropDoneEvent(false), stop(false) {};
    };
    std::shared_ptr<RGYOpenCLContext> m_cl;
    std::vector<std::unique_ptr<RGYFilter>>& m_vpFilters;
    std::unordered_map<mfxFrameSurface1 *, std::unique_ptr<RGYCLFrameInterop>> m_surfVppInInterop;
#if ENABLE_QSV_OPENCL_INPUT_COPY
    // デコーダーの参照面をOpenCLへ渡さず、同時に処理する入力数だけ専用共有面を保持する。
    std::array<std::unique_ptr<QSVOpenCLInputCopy>, OPENCL_ACQUIRE_BATCH_SIZE> m_inputCopies;
#endif
    std::unordered_map<mfxFrameSurface1 *, std::unique_ptr<RGYCLFrameInterop>> m_surfVppOutInterop;
    std::deque<std::unique_ptr<PipelineTaskOutput>> m_prevInputFrame; //前回投入されたフレーム、完了通知を待ってから解放するため、参照を保持する
    std::deque<AcquireFrameHold> m_prevAcquireFrame;
    RGYFilterSsim *m_videoMetric;
    //以下4つは入力途中の解像度変更対応用。解像度変更を下流に伝播させないため、チェーン先頭を新解像度で作り直した直後に元の解像度へ戻す正規化resizeを挿入する
    RGYFrameInfo m_normalizeTargetFrame;                              //初期化時のチェーン先頭の出力フレーム情報。正規化resizeはここへ戻す(=下流から見た解像度は不変)
    std::shared_ptr<RGYFilterParamResize> m_normalizeResizeParam;     //正規化resizeのパラメータ雛形。qsv_pipeline.cpp側で生成されsetNormalizeResizeParam()で渡される
    int m_normalizeResizeIdx;                                         //挿入済みの正規化resizeのm_vpFilters内index。-1なら未挿入(=まだ解像度変更が起きていない)
    bool m_resChangeFlush;                                            //解像度変更に伴うフィルタのflush中かどうか。flush中はsendFrame()の出力キューの扱いを変える必要がある
    bool m_bypassActive; // VA のフィルタなし構成では、解像度が変わるまで SYS 面をそのまま渡す。
    bool m_encUploadViaHost;
    std::unique_ptr<RGYCLFrame> m_encUploadFrame;
    int m_openclTaskThreads;
    RGYParamThread m_threadParam;
    RGYOpenCLQueue m_acquireQueue;
    RGYQueueMPMP<AcquireWork *> m_acquireInQueue;
    RGYQueueMPMP<AcquireReady *> m_acquireReadyQueue;
    RGYQueueMPMP<AcquireFrameHold *> m_acquireFreeQueue;
    std::unique_ptr<std::thread> m_acquireThread;
    std::chrono::steady_clock::time_point m_acquireLastSleepEnd;
    std::atomic<RGY_ERR> m_acquireErr;
    std::atomic<bool> m_acquireThreadAbort;
    RGYOpenCLQueue m_releaseQueue;
    RGYQueueMPMP<ReleaseAcquireWork *> m_releaseAcquireQueue;
    RGYQueueMPMP<ReleaseReady *> m_releaseReadyQueue;
    RGYQueueMPMP<ReleaseWork *> m_releaseWorkQueue;
    RGYQueueMPMP<PipelineTaskOutputSurf *> m_releaseDoneQueue;
    std::unique_ptr<std::thread> m_releaseThread;
    std::atomic<RGY_ERR> m_releaseErr;
    std::atomic<bool> m_releaseThreadAbort;
    std::atomic<int> m_releaseAcquirePending;
    std::atomic<int> m_releaseWorkInFlight;
    std::atomic<int> m_releaseOutputPending;
    RGYFrameInfo m_acquireFrameInInfo;
    std::atomic<bool> m_acquireDirectYv12;
    bool m_acquireDrainSent;
    bool m_acquireDrainReady;
    bool m_acquireQueuesClosed;
    bool m_releaseQueuesClosed;
    MemType m_memType;
    bool useAcquireWorker() const {
        return m_openclTaskThreads >= 2 && m_acquireThread != nullptr;
    }
    RGY_ERR prepareInputInterop(mfxFrameSurface1 *surface, RGYOpenCLQueue& queue, const RGYFrameInfo& frameInfo,
        const size_t slot, RGYCLFrameInterop *&interop) {
        interop = nullptr;
        if (surface && (surface->Info.FourCC == MFX_FOURCC_AYUV || surface->Info.FourCC == MFX_FOURCC_Y410
            || surface->Info.FourCC == MFX_FOURCC_Y416)) {
            // packed444の入力面はinteropできない。入力側のホスト転送は別途実装が必要。
            PrintMes(RGY_LOG_ERROR, _T("packed YUV444 input surfaces cannot be shared with OpenCL. Please use --avsw.\n"));
            return RGY_ERR_UNSUPPORTED;
        }
#if ENABLE_QSV_OPENCL_INPUT_COPY
        if (useQSVOpenCLInputCopy(m_memType, m_allocator)) {
            if (slot >= m_inputCopies.size()) return RGY_ERR_INVALID_PARAM;
            auto& copy = m_inputCopies[slot];
            if (!copy) copy = std::make_unique<QSVOpenCLInputCopy>();
            const auto err = copy->prepare(surface, m_allocator, m_cl.get(), queue, frameInfo);
            if (err == RGY_ERR_NONE) {
                interop = copy->interop();
                return interop ? RGY_ERR_NONE : RGY_ERR_NULL_PTR;
            }
            if (m_memType != VA_MEMORY || err != RGY_ERR_UNSUPPORTED) return err;
            copy.reset();
        }
#endif
        auto& input = m_surfVppInInterop[surface];
        if (!input) {
            input = getOpenCLFrameInterop(surface, m_memType, CL_MEM_READ_ONLY, m_allocator, m_cl.get(), queue, frameInfo);
        }
        interop = input.get();
        return interop ? RGY_ERR_NONE : RGY_ERR_NULL_PTR;
    }
    void rememberInputRelease(RGYCLFrameInterop *interop, const RGYOpenCLEvent& event) {
#if ENABLE_QSV_OPENCL_INPUT_COPY
        for (auto& copy : m_inputCopies) {
            if (copy && copy->interop() == interop) {
                copy->setReleaseEvent(event);
                break;
            }
        }
#endif
    }
    RGY_ERR releaseInputInterop(RGYCLFrameInterop *&interop, RGYOpenCLEvent& event) {
        if (!interop) return RGY_ERR_NONE;
        const auto err = interop->release(&event);
        if (err != RGY_ERR_NONE) return err;
        rememberInputRelease(interop, event);
        interop = nullptr;
        if (!m_prevInputFrame.empty() && m_prevInputFrame.back()) {
            dynamic_cast<PipelineTaskOutputSurf *>(m_prevInputFrame.back().get())->addClEvent(event);
        }
        return RGY_ERR_NONE;
    }
    void clearInputInterop() {
        m_surfVppInInterop.clear();
#if ENABLE_QSV_OPENCL_INPUT_COPY
        for (auto& copy : m_inputCopies) copy.reset();
#endif
    }
    RGY_ERR uploadToEncSurface(mfxFrameSurface1 *surf, const RGYOpenCLEvent& filterDone) {
        if (!surf || !m_allocator || !m_encUploadFrame) return RGY_ERR_NULL_PTR;
        const auto mid = surf->Data.MemId;
        const bool allocatorD3D11 = IS_ALLOCATOR_D3D11(m_allocator);
        if (mid) {
            // MFXReadWriteMidはD3D11専用で、呼び出しが終わるまで一時オブジェクトを保持する。
            const auto err = err_to_rgy(m_allocator->Lock(m_allocator->pthis,
                allocatorD3D11 ? (mfxMemId)MFXReadWriteMid(mid, MFXReadWriteMid::write) : mid, &surf->Data));
            if (err != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to lock encoder input surface: %s.\n"), get_err_mes(err));
                return err;
            }
        }
        const auto& src = m_encUploadFrame->frameInfo();
        auto host = src;
        host.mem_type = RGY_MEM_TYPE_CPU;
        host.ptr[0] = nullptr;
        host.pitch[0] = ((uint32_t)surf->Data.PitchHigh << 16) | surf->Data.PitchLow;
        switch (surf->Info.FourCC) {
        case MFX_FOURCC_AYUV:
            host.ptr[0] = (std::min)((std::min)(surf->Data.Y, surf->Data.U), (std::min)(surf->Data.V, surf->Data.A));
            break;
        case MFX_FOURCC_Y410: host.ptr[0] = (uint8_t *)surf->Data.Y410; break;
        case MFX_FOURCC_Y416: host.ptr[0] = (uint8_t *)surf->Data.U16; break;
        default: break;
        }
        auto err = RGY_ERR_NONE;
        // copyFrameはpacked形式の行幅を画素成分1個分で計算するため、ここではバイト幅を指定して直接転送する。
        const size_t bytesPerPixel = src.csp == RGY_CSP_Y416 ? 8 : 4;
        const size_t origin[3] = { 0, 0, 0 };
        const size_t region[3] = { (size_t)src.width * bytesPerPixel, (size_t)src.height, 1 };
        if (!host.ptr[0] || host.pitch[0] < region[0] || src.pitch[0] < region[0]
            || src.width > surf->Info.Width || src.height > surf->Info.Height) {
            PrintMes(RGY_LOG_ERROR, _T("Invalid encoder input surface pointer, pitch, or allocation size.\n"));
            err = RGY_ERR_INVALID_PARAM;
        } else {
            if (!mid) {
                // システムメモリ面は確保時にLock済みなので、既存のDataへ直接書き込む。
                PrintMes(RGY_LOG_TRACE, _T("Uploading to an already locked surface with MemId=null.\n"));
            }
            const cl_event waitEvent = filterDone();
            RGYOpenCLEvent copyDone;
            err = err_cl_to_rgy(clEnqueueReadBufferRect(m_cl->queue().get(), (cl_mem)src.ptr[0], CL_FALSE,
                origin, origin, region, src.pitch[0], 0, host.pitch[0], 0, host.ptr[0],
                waitEvent ? 1 : 0, waitEvent ? &waitEvent : nullptr, copyDone.reset_ptr()));
            if (err == RGY_ERR_NONE) {
                err = copyDone.wait();
                // 待機エラー時も、Mapした領域への転送が終わるまでUnlockしない。
                if (err != RGY_ERR_NONE) m_cl->queue().finish();
            }
            if (err != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to upload to encoder input surface: %s.\n"), get_err_mes(err));
            }
        }
        if (mid) {
            const auto unlockErr = err_to_rgy(m_allocator->Unlock(m_allocator->pthis,
                allocatorD3D11 ? (mfxMemId)MFXReadWriteMid(mid, MFXReadWriteMid::write) : mid, &surf->Data));
            if (unlockErr != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to unlock encoder input surface: %s.\n"), get_err_mes(unlockErr));
                if (err == RGY_ERR_NONE) err = unlockErr;
            }
        }
        return err;
    }
    bool useReleaseWorker() const {
        return !m_encUploadViaHost && m_openclTaskThreads >= 2 && m_releaseThread != nullptr;
    }
    void setAcquireWorkerError(RGY_ERR err) {
        if (err != RGY_ERR_NONE) {
            m_acquireErr.store(err);
        }
    }
    void setReleaseWorkerError(RGY_ERR err) {
        if (err != RGY_ERR_NONE) {
            m_releaseErr.store(err);
        }
    }
    RGY_ERR checkAcquireWorkerError() {
        auto err = m_acquireErr.load();
        if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("OpenCL acquire worker failed: %s.\n"), get_err_mes(err));
        }
        return err;
    }
    RGY_ERR checkReleaseWorkerError() {
        auto err = m_releaseErr.load();
        if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("OpenCL release worker failed: %s.\n"), get_err_mes(err));
        }
        return err;
    }
    RGY_ERR checkWorkerErrors() {
        auto err = checkAcquireWorkerError();
        if (err != RGY_ERR_NONE) {
            return err;
        }
        return checkReleaseWorkerError();
    }
    void clearPrevInputFrame() {
        if (m_prevInputFrame.size() > 0) {
            // 前回投入したフレームの処理が完了していることを確認したうえで参照を破棄することでロックを解放する
            if (m_mfxSession == nullptr) {
                bool ready = false;
                const auto err = m_prevInputFrame.front()->isDependReady(ready);
                if (err != RGY_ERR_NONE || !ready) return;
            }
            auto prevframe = std::move(m_prevInputFrame.front());
            m_prevInputFrame.pop_front();
            prevframe->depend_clear();
        }
        if (m_prevAcquireFrame.size() > 0) {
            auto prevframe = std::move(m_prevAcquireFrame.front());
            m_prevAcquireFrame.pop_front();
            // mainでは待たず、最後に利用するkernelのeventごとworkerへ返して再利用させる。
            // worker側で別キューのeventを待つため、その前に発行元キューのflushが必須 (未submitのままevent待ちするとハングする)。
            if (prevframe.waitEvent) {
                m_cl->queue().flush();
            }
            auto hold = std::make_unique<AcquireFrameHold>(std::move(prevframe.frame), prevframe.event, prevframe.waitEvent);
            auto holdPtr = hold.get();
            if (useAcquireWorker() && !m_acquireThreadAbort.load() && m_acquireFreeQueue.size() < m_acquireFreeQueue.capacity() && m_acquireFreeQueue.push(holdPtr)) {
                hold.release();
            }
        }
    }
    void startAcquireWorker() {
        if (m_openclTaskThreads < 2) {
            return;
        }
        if (m_vpFilters.empty()) {
            PrintMes(RGY_LOG_WARN, _T("Failed to start OpenCL acquire worker, fallback to legacy OpenCL path.\n"));
            m_openclTaskThreads = 0;
            return;
        }
        // workerからfilterを参照しないよう、起動時点の入力フレーム情報だけをコピーして保持する。
        m_acquireFrameInInfo = m_vpFilters.front()->GetFilterParam()->frameIn;
        bool canDirectYv12 = false;
        if (m_vpFilters.size() >= 2 && m_normalizeResizeIdx < 0 && m_vpFilters.front() != nullptr
            && typeid(*m_vpFilters.front()) == typeid(RGYFilterCspCrop)) {
            if (const auto *cropParam = dynamic_cast<const RGYFilterParamCrop *>(m_vpFilters.front()->GetFilterParam())) {
                canDirectYv12 = cropParam->frameIn.csp == RGY_CSP_NV12
                    && cropParam->frameOut.csp == RGY_CSP_YV12
                    && (cropParam->frameIn.mem_type == RGY_MEM_TYPE_GPU_IMAGE || cropParam->frameIn.mem_type == RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED)
                    && cropParam->frameOut.mem_type == RGY_MEM_TYPE_GPU
                    && !cropEnabled(cropParam->crop)
                    && cropParam->frameIn.width == cropParam->frameOut.width
                    && cropParam->frameIn.height == cropParam->frameOut.height
                    && (cropParam->frameIn.width & 7) == 0
                    && (cropParam->frameIn.height & 1) == 0;
            }
        }
        m_acquireDirectYv12.store(canDirectYv12);
        // D3D11 interopを複数queueで並行実行するとIntel OpenCLドライバが異常終了するため、
        // acquireからrelease完了までをinterop mutexで直列化する。
        m_acquireQueue = m_cl->createQueue(m_cl->queue().devid(), m_cl->queue().getProperties());
        if (m_acquireQueue.get() == nullptr) {
            PrintMes(RGY_LOG_WARN, _T("Failed to create OpenCL queue for acquire worker, fallback to legacy OpenCL path.\n"));
            m_openclTaskThreads = 0;
            return;
        }
        // KFMなどの複数出力処理中はmainの入力回収が止まる。その出力数分を先読みし、
        // workerの休止中も入力消費の再開時にmainを枯らさないようにする。
        int queueSize = OPENCL_ACQUIRE_QUEUE_DEPTH + 1;
        for (const auto& filter : m_vpFilters) {
            queueSize = (std::max)(queueSize, filter->requiredOutputFrames());
        }
        m_acquireInQueue.init(queueSize, queueSize);
        m_acquireReadyQueue.init(queueSize, queueSize);
        m_acquireFreeQueue.init(queueSize + 1, queueSize + 1);
        m_acquireThread = std::make_unique<std::thread>(&PipelineTaskOpenCL::runAcquireWorker, this);
    }
    void startReleaseWorker() {
        if (m_openclTaskThreads < 2) {
            return;
        }
        if (m_vpFilters.empty()) {
            PrintMes(RGY_LOG_WARN, _T("Failed to start OpenCL release worker, fallback to legacy OpenCL path.\n"));
            m_openclTaskThreads = 0;
            return;
        }
        m_releaseQueue = m_cl->createQueue(m_cl->queue().devid(), m_cl->queue().getProperties());
        if (m_releaseQueue.get() == nullptr) {
            PrintMes(RGY_LOG_WARN, _T("Failed to create OpenCL queue for release worker, fallback to legacy OpenCL path.\n"));
            m_openclTaskThreads = 0;
            return;
        }
        m_releaseAcquireQueue.init(OPENCL_RELEASE_QUEUE_DEPTH + 1, OPENCL_RELEASE_QUEUE_DEPTH + 1);
        m_releaseReadyQueue.init(OPENCL_RELEASE_QUEUE_DEPTH + 1, OPENCL_RELEASE_QUEUE_DEPTH + 1);
        m_releaseWorkQueue.init(OPENCL_RELEASE_QUEUE_DEPTH + 1, OPENCL_RELEASE_QUEUE_DEPTH + 1);
        m_releaseDoneQueue.init(OPENCL_RELEASE_QUEUE_DEPTH + 1, OPENCL_RELEASE_QUEUE_DEPTH + 1);
        m_releaseThread = std::make_unique<std::thread>(&PipelineTaskOpenCL::runReleaseWorker, this);
    }
    void drainAcquireQueues() {
        AcquireWork *work = nullptr;
        while (m_acquireInQueue.front_copy_and_pop_no_lock(&work)) {
            delete work;
            work = nullptr;
        }
        AcquireReady *ready = nullptr;
        while (m_acquireReadyQueue.front_copy_and_pop_no_lock(&ready)) {
            delete ready;
            ready = nullptr;
        }
        AcquireFrameHold *hold = nullptr;
        while (m_acquireFreeQueue.front_copy_and_pop_no_lock(&hold)) {
            delete hold;
            hold = nullptr;
        }
    }
    void drainReleaseQueues() {
        ReleaseAcquireWork *acquire = nullptr;
        while (m_releaseAcquireQueue.front_copy_and_pop_no_lock(&acquire)) {
            delete acquire;
            acquire = nullptr;
        }
        ReleaseReady *ready = nullptr;
        while (m_releaseReadyQueue.front_copy_and_pop_no_lock(&ready)) {
            delete ready;
            ready = nullptr;
        }
        ReleaseWork *work = nullptr;
        while (m_releaseWorkQueue.front_copy_and_pop_no_lock(&work)) {
            delete work;
            work = nullptr;
        }
        PipelineTaskOutputSurf *done = nullptr;
        while (m_releaseDoneQueue.front_copy_and_pop_no_lock(&done)) {
            delete done;
            done = nullptr;
        }
    }
public:
    void stopAcquireWorker() {
        if (m_acquireThread) {
            m_acquireThreadAbort.store(true);
            if (m_acquireInQueue.size() < m_acquireInQueue.capacity()) {
                auto work = std::make_unique<AcquireWork>();
                work->stop = true;
                auto workPtr = work.get();
                if (m_acquireInQueue.push(workPtr)) {
                    work.release();
                }
            }
            while (m_acquireThread->joinable()) {
                drainAcquireQueues();
                m_acquireThread->join();
                break;
            }
            m_acquireThread.reset();
        }
        if (m_acquireQueuesClosed) {
            return;
        }
        if (m_openclTaskThreads >= 2) {
            drainAcquireQueues();
            m_acquireInQueue.close([](AcquireWork **work) {
                delete *work;
            });
            m_acquireReadyQueue.close([](AcquireReady **ready) {
                delete *ready;
            });
            m_acquireFreeQueue.close([](AcquireFrameHold **hold) {
                delete *hold;
            });
        } else {
            m_acquireInQueue.close();
            m_acquireReadyQueue.close();
            m_acquireFreeQueue.close();
        }
        m_acquireQueuesClosed = true;
    }
    void stopReleaseWorker() {
        if (m_releaseThread) {
            m_releaseThreadAbort.store(true);
            if (m_releaseAcquireQueue.size() < m_releaseAcquireQueue.capacity()) {
                auto work = std::make_unique<ReleaseAcquireWork>();
                work->stop = true;
                auto workPtr = work.get();
                if (m_releaseAcquireQueue.push(workPtr)) {
                    work.release();
                }
            }
            if (m_releaseWorkQueue.size() < m_releaseWorkQueue.capacity()) {
                auto work = std::make_unique<ReleaseWork>();
                work->stop = true;
                auto workPtr = work.get();
                if (m_releaseWorkQueue.push(workPtr)) {
                    work.release();
                }
            }
            while (m_releaseThread->joinable()) {
                drainReleaseQueues();
                m_releaseThread->join();
                break;
            }
            m_releaseThread.reset();
        }
        if (m_releaseQueuesClosed) {
            return;
        }
        if (m_openclTaskThreads >= 2) {
            drainReleaseQueues();
            m_releaseAcquireQueue.close([](ReleaseAcquireWork **work) {
                delete *work;
            });
            m_releaseReadyQueue.close([](ReleaseReady **ready) {
                delete *ready;
            });
            m_releaseWorkQueue.close([](ReleaseWork **work) {
                delete *work;
            });
            m_releaseDoneQueue.close([](PipelineTaskOutputSurf **done) {
                delete *done;
            });
        } else {
            m_releaseAcquireQueue.close();
            m_releaseReadyQueue.close();
            m_releaseWorkQueue.close();
            m_releaseDoneQueue.close();
        }
        m_releaseQueuesClosed = true;
    }
    void stopWorkers() {
        stopAcquireWorker();
        stopReleaseWorker();
    }
protected:
    bool pushAcquireReady(std::unique_ptr<AcquireReady>& ready) {
        WorkerWait queueWait(m_acquireReadyQueue.capacity() > OPENCL_ACQUIRE_QUEUE_DEPTH + 1, m_acquireLastSleepEnd);
        while (!m_acquireThreadAbort.load()) {
            if (m_acquireReadyQueue.size() < m_acquireReadyQueue.capacity()) {
                auto readyPtr = ready.get();
                if (m_acquireReadyQueue.push(readyPtr)) {
                    ready.release();
                    return true;
                }
            }
            queueWait.wait();
        }
        return false;
    }
    std::unique_ptr<RGYCLFrame> getAcquireWorkerFrame(const RGYFrameInfo& frameInfo) {
        RGYFrameInfo bufInfo = frameInfo;
        bufInfo.mem_type = RGY_MEM_TYPE_GPU;
        AcquireFrameHold *holdPtr = nullptr;
        while (m_acquireFreeQueue.front_copy_and_pop_no_lock(&holdPtr)) {
            std::unique_ptr<AcquireFrameHold> hold(holdPtr);
            if (hold->waitEvent && hold->event()) {
                hold->event.wait();
            }
            if (hold->frame && !cmpFrameInfoCspResolution(&hold->frame->frame, &bufInfo)) {
                return std::move(hold->frame);
            }
        }
        return m_cl->createFrameBuffer(bufInfo);
    }
    void runAcquireWorker() {
        m_threadParam.apply(GetCurrentThread());
        while (true) {
            std::vector<std::unique_ptr<AcquireWork>> works;
            AcquireWork *workPtr = nullptr;
            while (!m_acquireInQueue.front_copy_and_pop_no_lock(&workPtr)) {
                if (m_acquireThreadAbort.load()) {
                    return;
                }
                m_acquireInQueue.wait_for_push();
            }
            if (workPtr != nullptr) {
                works.emplace_back(workPtr);
            }
            if (works.empty()) {
                continue;
            }
            while (works.size() < OPENCL_ACQUIRE_BATCH_SIZE && !works.back()->stop && !works.back()->drain) {
                workPtr = nullptr;
                if (!m_acquireInQueue.front_copy_and_pop_no_lock(&workPtr)) {
                    break;
                }
                if (workPtr != nullptr) {
                    works.emplace_back(workPtr);
                }
            }
            bool stopAfterBatch = false;
            auto batchErr = RGY_ERR_NONE;
            std::vector<std::unique_ptr<AcquireReady>> readies;
            struct InteropAcquireItem {
                AcquireReady *ready;
                PipelineTaskOutputSurf *taskSurf;
                RGYCLFrameInterop *interop;
                RGYFrameInfo frameInfo;
                std::unique_ptr<RGYCLFrame> clFrame;
                RGYOpenCLEvent copyDoneEvent;
                bool directYv12;
            };
            std::vector<InteropAcquireItem> interopItems;
            std::set<RGYCLFrameInterop *> interopFramesInBatch;
            bool duplicateInteropFrame = false;
            {
                // D3D11 interopは単一mutexのまま、バッチ全体をacquireからrelease完了まで直列化する。
                std::unique_lock<std::recursive_mutex> interopLock(m_cl->interopMutex(), std::defer_lock);
                if (m_memType == D3D11_MEMORY) {
                    interopLock.lock();
                }
                for (auto& work : works) {
                    if (!work) {
                        continue;
                    }
                    if (work->stop) {
                        stopAfterBatch = true;
                        break;
                    }
                    auto ready = std::make_unique<AcquireReady>();
                    ready->drain = work->drain;
                    if (work->drain) {
                        readies.push_back(std::move(ready));
                        continue;
                    }
                    ready->frame = std::move(work->frame);
                    auto taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(ready->frame.get());
                    if (taskSurf == nullptr) {
                        PrintMes(RGY_LOG_ERROR, _T("Invalid task surface.\n"));
                        batchErr = RGY_ERR_NULL_PTR;
                        readies.push_back(std::move(ready));
                        continue;
                    }
                    if (taskSurf->surf().mfx()) {
                        mfxFrameSurface1 *surfVppIn = taskSurf->surf().mfx()->surf();
                        RGYCLFrameInterop *clFrameInInterop = nullptr;
                        // 複製入力も別スロットに置き、同一共有面の二重acquireを避ける。
                        const auto inputErr = prepareInputInterop(surfVppIn, m_acquireQueue, m_acquireFrameInInfo, interopItems.size(), clFrameInInterop);
                        if (inputErr != RGY_ERR_NONE) {
                            PrintMes(RGY_LOG_ERROR, _T("Failed to get OpenCL interop [in].\n"));
                            batchErr = inputErr;
                            readies.push_back(std::move(ready));
                            continue;
                        }
                        clFrameInInterop->frame.flags = work->frameInfo.flags;
                        clFrameInInterop->frame.timestamp = work->frameInfo.timestamp;
                        clFrameInInterop->frame.inputFrameId = work->frameInfo.inputFrameId;
                        clFrameInInterop->frame.picstruct = work->frameInfo.picstruct;
                        clFrameInInterop->frame.dataList = work->frameInfo.dataList;

                        auto srcFrameInfo = clFrameInInterop->frameInfo();
                        const bool useDirectYv12 = m_acquireDirectYv12.load()
                            && srcFrameInfo.csp == RGY_CSP_NV12
                            && (srcFrameInfo.mem_type == RGY_MEM_TYPE_GPU_IMAGE || srcFrameInfo.mem_type == RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED)
                            && srcFrameInfo.width == m_acquireFrameInInfo.width
                            && srcFrameInfo.height == m_acquireFrameInInfo.height;
                        RGYFrameInfo dstBufInfo = srcFrameInfo;
                        if (useDirectYv12) {
                            dstBufInfo.csp = RGY_CSP_YV12;
                        }
                        auto clFrame = getAcquireWorkerFrame(dstBufInfo);
                        if (!clFrame) {
                            PrintMes(RGY_LOG_ERROR, _T("Failed to allocate OpenCL frame for acquire worker.\n"));
                            batchErr = RGY_ERR_MEMORY_ALLOC;
                            readies.push_back(std::move(ready));
                            continue;
                        }
                        clFrame->frame.flags = clFrameInInterop->frame.flags;
                        clFrame->frame.timestamp = clFrameInInterop->frame.timestamp;
                        clFrame->frame.inputFrameId = clFrameInInterop->frame.inputFrameId;
                        clFrame->frame.picstruct = clFrameInInterop->frame.picstruct;
                        clFrame->frame.dataList = clFrameInInterop->frame.dataList;

                        auto readyPtr = ready.get();
                        readies.push_back(std::move(ready));
                        // 同じMFX面を複数の論理フレームが共有する場合に備え、timestamp等をここで固定する。
                        // 後からinterop->frameInfo()を参照すると、バッチ内の最後のフレーム情報へ上書きされている。
                        interopItems.push_back({ readyPtr, taskSurf, clFrameInInterop, srcFrameInfo, std::move(clFrame), RGYOpenCLEvent(), useDirectYv12 });
                        if (!interopFramesInBatch.insert(clFrameInInterop).second) {
                            duplicateInteropFrame = true;
                        }
                    } else if (auto clframe = taskSurf->surf().cl(); clframe != nullptr) {
                        // OpenCLフレームが来た場合はworker側で追加処理せず、そのままmainへ渡す。
                        ready->frameInfo = clframe->frameInfo();
                        readies.push_back(std::move(ready));
                    } else {
                        PrintMes(RGY_LOG_ERROR, _T("Invalid input frame.\n"));
                        batchErr = RGY_ERR_NULL_PTR;
                        readies.push_back(std::move(ready));
                    }
                }

                if (batchErr == RGY_ERR_NONE && !interopItems.empty()) {
                    // forcecfrの補間フレームなどは、同じMFX面を異なるtimestampで複数回参照する。
                    // 同一バッチ内で同じinteropを一括acquireするとcl_memが重複した未定義な要求となり、
                    // フレーム時刻が後の参照値で上書きされることがある。重複時だけ1件ずつ順序付け、
                    // 通常の異なる面だけのバッチでは従来の一括処理を維持する。
                    auto processInteropItems = [&](const size_t begin, const size_t end) {
                        std::vector<RGYCLFrameInterop *> interopFrames;
                        interopFrames.reserve(end - begin);
                        for (size_t i = begin; i < end; i++) {
                            interopFrames.push_back(interopItems[i].interop);
                        }
                        auto err = RGYCLFrameInterop::acquire(interopFrames, m_acquireQueue);
                        if (err != RGY_ERR_NONE) {
                            PrintMes(RGY_LOG_ERROR, _T("Failed to acquire OpenCL interop input batch: %s.\n"), get_err_mes(err));
                            return err;
                        }
                        auto copyErr = RGY_ERR_NONE;
                        for (size_t i = begin; i < end; i++) {
                            auto& item = interopItems[i];
                            if (item.directYv12) {
                                copyErr = m_cl->copyNv12ImgToYv12Buf(&item.clFrame->frame, &item.frameInfo, m_acquireQueue, {}, &item.copyDoneEvent, "qsv.acquire.nv12_to_yv12");
                            } else {
                                copyErr = m_cl->copyFrame(&item.clFrame->frame, &item.frameInfo, nullptr, m_acquireQueue, {}, &item.copyDoneEvent, RGYFrameCopyMode::FRAME, "qsv.acquire.copy");
                            }
                            if (copyErr != RGY_ERR_NONE) {
                                PrintMes(RGY_LOG_ERROR, _T("Failed to copy OpenCL interop input frame: %s.\n"), get_err_mes(copyErr));
                                break;
                            }
                        }
                        RGYOpenCLEvent inputReleaseEvent;
                        const auto releaseErr = RGYCLFrameInterop::release(interopFrames, &inputReleaseEvent);
                        if (releaseErr != RGY_ERR_NONE) {
                            PrintMes(RGY_LOG_ERROR, _T("Failed to release OpenCL interop input batch: %s.\n"), get_err_mes(releaseErr));
                            return releaseErr;
                        }
                        // コピー失敗時も、発行済みの解放が完了するまでは専用面を保持する。
                        for (size_t i = begin; i < end; i++) {
                            rememberInputRelease(interopItems[i].interop, inputReleaseEvent);
                        }
                        if (copyErr != RGY_ERR_NONE) {
                            return copyErr;
                        }
                        for (size_t i = begin; i < end; i++) {
                            auto& item = interopItems[i];
                            item.taskSurf->addClEvent(inputReleaseEvent);
                            // 後段のフィルタはコピー完了だけで開始できるため、interop解放完了を待たずに進める。
                            item.ready->readyEvent = item.copyDoneEvent() ? item.copyDoneEvent : inputReleaseEvent;
                            item.ready->waitReadyEvent = true;
                            item.ready->directYv12Converted = item.directYv12;
                            item.ready->frameInfo = item.clFrame->frameInfo();
                            item.ready->clFrame = std::move(item.clFrame);
                        }
                        return RGY_ERR_NONE;
                    };
                    if (duplicateInteropFrame) {
                        for (size_t i = 0; i < interopItems.size() && batchErr == RGY_ERR_NONE; i++) {
                            batchErr = processInteropItems(i, i + 1);
                        }
                    } else {
                        batchErr = processInteropItems(0, interopItems.size());
                    }
                    if (m_memType == D3D11_MEMORY) {
                        const auto finishErr = m_acquireQueue.finish();
                        if (finishErr != RGY_ERR_NONE) {
                            PrintMes(RGY_LOG_ERROR, _T("Failed to finish acquire worker queue: %s.\n"), get_err_mes(finishErr));
                            if (batchErr == RGY_ERR_NONE) {
                                batchErr = finishErr;
                            }
                        }
                    } else {
                        // 別キュー投入のコピーがメインキュー待機まで滞留しないよう即座にフラッシュする。
                        m_acquireQueue.flush();
                    }
                }
            }

            if (batchErr != RGY_ERR_NONE) {
                setAcquireWorkerError(batchErr);
            }
            for (auto& ready : readies) {
                if (!pushAcquireReady(ready)) {
                    return;
                }
            }
            if (stopAfterBatch) {
                return;
            }
        }
    }
    RGY_ERR pushAcquireWork(std::unique_ptr<PipelineTaskOutput>& frame) {
        if (frame) {
            auto work = std::make_unique<AcquireWork>();
            if (auto taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get()); taskSurf != nullptr) {
                const auto inputFrameInfo = taskSurf->surf().frame()->frameInfo();
                copyFramePropWithoutRes(&work->frameInfo, &inputFrameInfo);
            }
            work->frame = std::move(frame);
            auto workPtr = work.get();
            if (!m_acquireInQueue.push(workPtr)) {
                return RGY_ERR_MEMORY_ALLOC;
            }
            work.release();
        } else if (!m_acquireDrainSent) {
            auto work = std::make_unique<AcquireWork>();
            work->drain = true;
            auto workPtr = work.get();
            if (!m_acquireInQueue.push(workPtr)) {
                return RGY_ERR_MEMORY_ALLOC;
            }
            work.release();
            m_acquireDrainSent = true;
        }
        return RGY_ERR_NONE;
    }
    std::unique_ptr<AcquireReady> popAcquireReady(bool wait) {
        AcquireReady *readyPtr = nullptr;
        while (!m_acquireReadyQueue.front_copy_and_pop_no_lock(&readyPtr)) {
            if (!wait) {
                return nullptr;
            }
            m_acquireReadyQueue.wait_for_push();
        }
        return std::unique_ptr<AcquireReady>(readyPtr);
    }
    bool pushReleaseReady(std::unique_ptr<ReleaseReady>& ready) {
        while (!m_releaseThreadAbort.load()) {
            if (m_releaseReadyQueue.size() < m_releaseReadyQueue.capacity()) {
                auto readyPtr = ready.get();
                if (m_releaseReadyQueue.push(readyPtr)) {
                    ready.release();
                    return true;
                }
            }
            rgy_yield();
        }
        return false;
    }
    bool pushReleaseDone(std::unique_ptr<PipelineTaskOutputSurf>& done) {
        while (!m_releaseThreadAbort.load()) {
            if (m_releaseDoneQueue.size() < m_releaseDoneQueue.capacity()) {
                auto donePtr = done.get();
                if (m_releaseDoneQueue.push(donePtr)) {
                    done.release();
                    return true;
                }
            }
            rgy_yield();
        }
        return false;
    }
    void runReleaseWorker() {
        m_threadParam.apply(GetCurrentThread());
        while (!m_releaseThreadAbort.load()) {
            bool processed = false;
            bool stopAfterBatch = false;
            std::vector<std::unique_ptr<ReleaseWork>> releaseWorks;
            ReleaseWork *workPtr = nullptr;
            m_releaseWorkInFlight++;
            if (m_releaseWorkQueue.front_copy_and_pop_no_lock(&workPtr)) {
                processed = true;
                if (workPtr != nullptr && !workPtr->stop) {
                    releaseWorks.emplace_back(workPtr);
                } else {
                    m_releaseWorkInFlight--;
                    if (workPtr != nullptr) {
                        stopAfterBatch = workPtr->stop;
                        delete workPtr;
                    }
                }
                while (!stopAfterBatch && !releaseWorks.empty() && releaseWorks.size() < OPENCL_RELEASE_BATCH_SIZE) {
                    workPtr = nullptr;
                    m_releaseWorkInFlight++;
                    if (!m_releaseWorkQueue.front_copy_and_pop_no_lock(&workPtr)) {
                        m_releaseWorkInFlight--;
                        break;
                    }
                    if (workPtr != nullptr && !workPtr->stop) {
                        releaseWorks.emplace_back(workPtr);
                    } else {
                        m_releaseWorkInFlight--;
                        if (workPtr != nullptr) {
                            stopAfterBatch = workPtr->stop;
                            delete workPtr;
                        }
                    }
                }
                if (!releaseWorks.empty()) {
                    auto err = RGY_ERR_NONE;
                    for (const auto& work : releaseWorks) {
                        if (work->waitCropDoneEvent && work->cropDoneEvent()) {
                            err = m_releaseQueue.wait(work->cropDoneEvent);
                            if (err != RGY_ERR_NONE) {
                                PrintMes(RGY_LOG_ERROR, _T("Failed to wait crop event on release queue: %s.\n"), get_err_mes(err));
                                break;
                            }
                        }
                    }
                    RGYOpenCLEvent releaseEvent;
                    if (err == RGY_ERR_NONE) {
                        std::vector<RGYCLFrameInterop *> interopFrames;
                        for (const auto& work : releaseWorks) {
                            if (work->interop != nullptr) {
                                interopFrames.push_back(work->interop);
                            }
                        }
                        if (!interopFrames.empty()) {
                            std::unique_lock<std::recursive_mutex> interopLock(m_cl->interopMutex(), std::defer_lock);
                            if (m_memType == D3D11_MEMORY) {
                                interopLock.lock();
                            }
                            err = RGYCLFrameInterop::release(interopFrames, &releaseEvent);
                            if (err != RGY_ERR_NONE) {
                                PrintMes(RGY_LOG_ERROR, _T("Failed to release OpenCL interop output batch: %s.\n"), get_err_mes(err));
                            }
                            if (err == RGY_ERR_NONE && m_memType == D3D11_MEMORY) {
                                err = m_releaseQueue.finish();
                                if (err != RGY_ERR_NONE) {
                                    PrintMes(RGY_LOG_ERROR, _T("Failed to finish release worker queue: %s.\n"), get_err_mes(err));
                                }
                            }
                        }
                    }
                    if (err != RGY_ERR_NONE) {
                        setReleaseWorkerError(err);
                        m_releaseWorkInFlight.fetch_sub((int)releaseWorks.size());
                        return;
                    }
                    for (size_t i = 0; i < releaseWorks.size(); i++) {
                        auto& work = releaseWorks[i];
                        auto doneEvent = (work->interop != nullptr) ? releaseEvent : work->cropDoneEvent;
                        work->surf.frame()->setTimestamp(work->encSurfaceInfo.timestamp);
                        work->surf.frame()->setInputFrameId(work->encSurfaceInfo.inputFrameId);
                        work->surf.frame()->setPicstruct(work->encSurfaceInfo.picstruct);
                        work->surf.frame()->setFlags(work->encSurfaceInfo.flags);
                        work->surf.frame()->setDataList(work->encSurfaceInfo.dataList);
                        std::unique_ptr<PipelineTaskOutput> dependency;
                        auto done = std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, work->surf, dependency, doneEvent);
                        if (!pushReleaseDone(done)) {
                            m_releaseWorkInFlight.fetch_sub((int)(releaseWorks.size() - i));
                            return;
                        }
                        m_releaseWorkInFlight--;
                    }
                }
                if (stopAfterBatch) {
                    return;
                }
            } else {
                m_releaseWorkInFlight--;
            }

            std::vector<std::unique_ptr<ReleaseAcquireWork>> acquireWorks;
            ReleaseAcquireWork *acquirePtr = nullptr;
            if (m_releaseAcquireQueue.front_copy_and_pop_no_lock(&acquirePtr)) {
                processed = true;
                if (acquirePtr != nullptr) {
                    acquireWorks.emplace_back(acquirePtr);
                }
                while (!acquireWorks.empty() && acquireWorks.size() < OPENCL_RELEASE_BATCH_SIZE && !acquireWorks.back()->stop) {
                    acquirePtr = nullptr;
                    if (!m_releaseAcquireQueue.front_copy_and_pop_no_lock(&acquirePtr)) {
                        break;
                    }
                    if (acquirePtr != nullptr) {
                        acquireWorks.emplace_back(acquirePtr);
                    }
                }
                stopAfterBatch = false;
                if (!acquireWorks.empty() && acquireWorks.back()->stop) {
                    stopAfterBatch = true;
                    acquireWorks.pop_back();
                }

                auto batchErr = RGY_ERR_NONE;
                std::vector<std::unique_ptr<ReleaseReady>> readies;
                std::vector<RGYCLFrameInterop *> interopFrames;
                {
                    std::unique_lock<std::recursive_mutex> interopLock(m_cl->interopMutex(), std::defer_lock);
                    if (m_memType == D3D11_MEMORY) {
                        interopLock.lock();
                    }
                    for (auto& acquire : acquireWorks) {
                        auto ready = std::make_unique<ReleaseReady>();
                        ready->surf = acquire->surf;
                        if (auto mfxsurfOut = (ready->surf.mfx()) ? ready->surf.mfx()->surf() : nullptr; mfxsurfOut != nullptr) {
                            if (m_surfVppOutInterop.count(mfxsurfOut) == 0) {
                                m_surfVppOutInterop[mfxsurfOut] = getOpenCLFrameInterop(mfxsurfOut, m_memType, CL_MEM_WRITE_ONLY, m_allocator, m_cl.get(), m_releaseQueue, acquire->frameOut);
                            }
                            ready->interop = m_surfVppOutInterop[mfxsurfOut].get();
                            if (!ready->interop) {
                                PrintMes(RGY_LOG_ERROR, _T("Failed to get OpenCL interop [out].\n"));
                                batchErr = RGY_ERR_NULL_PTR;
                            } else {
                                interopFrames.push_back(ready->interop);
                            }
                        } else if (ready->surf.cl() != nullptr) {
                            // OpenCLフレームの場合はinterop処理不要。
                        } else {
                            PrintMes(RGY_LOG_ERROR, _T("Invalid work frame [out].\n"));
                            batchErr = RGY_ERR_NULL_PTR;
                        }
                        readies.push_back(std::move(ready));
                    }
                    if (batchErr == RGY_ERR_NONE && !interopFrames.empty()) {
                        RGYOpenCLEvent acquireEvent;
                        batchErr = RGYCLFrameInterop::acquire(interopFrames, m_releaseQueue, &acquireEvent);
                        if (batchErr != RGY_ERR_NONE) {
                            PrintMes(RGY_LOG_ERROR, _T("Failed to acquire OpenCL interop output batch: %s.\n"), get_err_mes(batchErr));
                        } else {
                            for (auto& ready : readies) {
                                if (ready->interop != nullptr) {
                                    ready->acquireEvent = acquireEvent;
                                    ready->waitAcquireEvent = true;
                                }
                            }
                        }
                        if (batchErr == RGY_ERR_NONE && m_memType == D3D11_MEMORY) {
                            batchErr = m_releaseQueue.finish();
                            if (batchErr != RGY_ERR_NONE) {
                                PrintMes(RGY_LOG_ERROR, _T("Failed to finish output acquire: %s.\n"), get_err_mes(batchErr));
                            }
                        }
                    }
                }
                if (batchErr != RGY_ERR_NONE) {
                    setReleaseWorkerError(batchErr);
                }
                for (auto& ready : readies) {
                    if (!pushReleaseReady(ready)) {
                        return;
                    }
                }
                if (batchErr != RGY_ERR_NONE || stopAfterBatch) {
                    return;
                }
            }
            if (!processed) {
                rgy_yield();
            }
        }
    }
    RGY_ERR feedReleaseAcquireQueue() {
        if (!useReleaseWorker()) {
            return RGY_ERR_NONE;
        }
        // workerがacquire queueから取り出した処理中の要素も含めて上限を判定し、
        // ready queueへの投入待ちでrelease処理が停止する循環待ちを防ぐ。
        while (!m_releaseThreadAbort.load()
            && m_releaseAcquirePending.load() < (int)m_releaseReadyQueue.capacity()
            && m_releaseAcquireQueue.size() < m_releaseAcquireQueue.capacity()) {
            auto surf = getWorkSurf();
            if (surf == nullptr) {
                return RGY_ERR_MORE_SURFACE;
            }
            auto work = std::make_unique<ReleaseAcquireWork>();
            work->surf = surf;
            const auto filterParam = (m_vpFilters.empty()) ? nullptr : m_vpFilters.back()->GetFilterParam();
            if (filterParam == nullptr) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to get the last OpenCL filter parameters for output surface acquisition.\n"));
                return RGY_ERR_INVALID_OPERATION;
            }
            work->frameOut = filterParam->frameOut; //チェーン再構築でm_vpFilters.back()が差し替わるので、要求時点の値をworkに固定しておく
            auto workPtr = work.get();
            m_releaseAcquirePending++;
            if (!m_releaseAcquireQueue.push(workPtr)) {
                m_releaseAcquirePending--;
                return RGY_ERR_MEMORY_ALLOC;
            }
            work.release();
        }
        return RGY_ERR_NONE;
    }
    std::unique_ptr<ReleaseReady> popReleaseReady(bool wait) {
        ReleaseReady *readyPtr = nullptr;
        while (!m_releaseReadyQueue.front_copy_and_pop_no_lock(&readyPtr)) {
            if (!wait) {
                return nullptr;
            }
            // release workerがdone queueへのバッチ投入で待っている場合に備え、
            // acquire完了待ちの間もmain側でdoneを回収して循環待ちを避ける。
            collectReleaseDone(false);
            if (m_releaseErr.load() != RGY_ERR_NONE || m_releaseThreadAbort.load()) {
                return nullptr;
            }
            rgy_yield();
        }
        m_releaseAcquirePending--;
        return std::unique_ptr<ReleaseReady>(readyPtr);
    }
    RGY_ERR pushReleaseWork(PipelineTaskSurface& surf, RGYCLFrameInterop *interop, const RGYOpenCLEvent& cropDoneEvent, const RGYFrameInfo& encSurfaceInfo) {
        auto work = std::make_unique<ReleaseWork>();
        work->surf = surf;
        work->interop = interop;
        work->cropDoneEvent = cropDoneEvent;
        work->waitCropDoneEvent = cropDoneEvent();
        work->encSurfaceInfo = encSurfaceInfo;
        auto workPtr = work.get();
        m_releaseOutputPending++;
        while (!m_releaseThreadAbort.load()) {
            if (m_releaseWorkQueue.size() < m_releaseWorkQueue.capacity()) {
                if (m_releaseWorkQueue.push(workPtr)) {
                    work.release();
                    return RGY_ERR_NONE;
                }
            }
            collectReleaseDone(false);
            rgy_yield();
        }
        m_releaseOutputPending--;
        return RGY_ERR_ABORTED;
    }
    void collectReleaseDone(bool wait) {
        if (!useReleaseWorker()) {
            return;
        }
        PipelineTaskOutputSurf *donePtr = nullptr;
        while (true) {
            while (m_releaseDoneQueue.front_copy_and_pop_no_lock(&donePtr)) {
                m_outQeueue.push_back(std::unique_ptr<PipelineTaskOutput>(donePtr));
                m_releaseOutputPending--;
                donePtr = nullptr;
            }
            if (!wait) {
                return;
            }
            if (m_outQeueue.size() > 0 || m_releaseDoneQueue.size() == 0) {
                return;
            }
            m_releaseDoneQueue.wait_for_push();
        }
    }
    bool hasReleaseWorkPending() const {
        return m_releaseOutputPending.load() > 0;
    }
    // 解像度変更に伴うflush中であることを示すフラグをRAIIで立てる。flush中はsendFrame()を再帰的に呼ぶため、
    // 途中でエラー復帰しても必ずフラグが下りるようにする必要がある。
    class ResolutionChangeFlushGuard {
        bool *m_flag;
    public:
        ResolutionChangeFlushGuard(bool& flag) : m_flag(&flag) {
            *m_flag = true;
        }
        ~ResolutionChangeFlushGuard() {
            release();
        }
        void release() {
            if (m_flag != nullptr) {
                *m_flag = false;
                m_flag = nullptr;
            }
        }
    };
    // 入力解像度変更への追従の本丸。チェーン先頭のCspCropを新解像度で再初期化し、その直後に元の解像度へ戻す正規化resizeを挿入(2回目以降は更新)する。
    // これによりチェーン2段目以降(および下流のエンコーダ)から見た解像度は初期値のまま変わらないので、それらは再初期化不要。
    // 呼び出し前にフィルタのflushが完了していること(内部に旧解像度のフレームが残っていないこと)が前提。
    RGY_ERR reconstructFilterChain(const RGYFrameInfo& newInputFrame) {
        // ---- 以下、前提が崩れている構成は追従せず明示エラーとする(無言で壊すよりエラーで止める) ----
        if (m_vpFilters.empty()) {
            PrintMes(RGY_LOG_ERROR, _T("resolution change is not supported for an empty OpenCL filter configuration.\n"));
            return RGY_ERR_UNSUPPORTED;
        }
        if (m_vpFilters.front() == nullptr || m_vpFilters.back() == nullptr) {
            PrintMes(RGY_LOG_ERROR, _T("resolution change is not supported because the OpenCL filter configuration contains a null filter.\n"));
            return RGY_ERR_UNSUPPORTED;
        }
        const auto firstFilterParam = m_vpFilters.front()->GetFilterParam();
        if (firstFilterParam == nullptr) {
            PrintMes(RGY_LOG_ERROR, _T("resolution change is not supported because the first OpenCL filter has no parameters.\n"));
            return RGY_ERR_UNSUPPORTED;
        }
        if (newInputFrame.csp != firstFilterParam->frameIn.csp) {
            PrintMes(RGY_LOG_ERROR, _T("resolution change with colorspace change is not supported: %s -> %s.\n"),
                RGY_CSP_NAMES[firstFilterParam->frameIn.csp], RGY_CSP_NAMES[newInputFrame.csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        //先頭と末尾のCspCrop(入力csp->内部csp、内部csp->出力csp)はチェーン構築時に必ず入る前提。
        //先頭の出力が3plane(=YUV planar)であることも、正規化resizeが扱えるcspであることの確認を兼ねている。
        if (m_vpFilters.size() < 2
            || typeid(*m_vpFilters.front()) != typeid(RGYFilterCspCrop)
            || typeid(*m_vpFilters.back()) != typeid(RGYFilterCspCrop)
            || RGY_CSP_PLANES[firstFilterParam->frameOut.csp] < 3) {
            PrintMes(RGY_LOG_ERROR, _T("resolution change is not supported for this OpenCL filter configuration (filters: %d, first frameOut csp: %s).\n"),
                (int)m_vpFilters.size(), RGY_CSP_NAMES[firstFilterParam->frameOut.csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        const auto oldCropParam = dynamic_cast<const RGYFilterParamCrop *>(firstFilterParam);
        if (oldCropParam == nullptr) {
            PrintMes(RGY_LOG_ERROR, _T("resolution change is not supported because the first OpenCL filter is not CspCrop.\n"));
            return RGY_ERR_UNSUPPORTED;
        }
        if (m_normalizeResizeParam == nullptr
            || m_normalizeTargetFrame.width <= 0
            || m_normalizeTargetFrame.height <= 0
            || m_normalizeTargetFrame.csp == RGY_CSP_NA) {
            PrintMes(RGY_LOG_ERROR, _T("resolution change is not supported because the OpenCL normalization resize parameters are not initialized.\n"));
            return RGY_ERR_INVALID_OPERATION;
        }

        //先頭CspCropの入力側だけを新解像度に差し替えて再初期化する。frameOutはcropParam->frameOutとしてinit内で再計算される。
        //pitchも引き継がないと、上流から来るフレームの実際のpitchとずれてコピーが崩れる。
        auto newCropParam = std::make_shared<RGYFilterParamCrop>(*oldCropParam);
        newCropParam->frameIn.width = newInputFrame.width;
        newCropParam->frameIn.height = newInputFrame.height;
        newCropParam->frameIn.picstruct = newInputFrame.picstruct;
        for (int i = 0; i < (int)_countof(newCropParam->frameIn.pitch); i++) {
            newCropParam->frameIn.pitch[i] = newInputFrame.pitch[i];
        }
        auto sts = m_vpFilters.front()->init(newCropParam, m_log);
        if (sts != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to reinitialize the first OpenCL CspCrop on resolution change (%dx%d): %s.\n"),
                newInputFrame.width, newInputFrame.height, get_err_mes(sts));
            return sts;
        }
        const auto cropParam = m_vpFilters.front()->GetFilterParam();
        if (cropParam == nullptr) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to get the reinitialized first OpenCL CspCrop parameters.\n"));
            return RGY_ERR_INVALID_OPERATION;
        }
        PrintMes(RGY_LOG_DEBUG, _T("resolution change: first OpenCL CspCrop reinitialized (frameIn: %dx%d %s, frameOut: %dx%d %s).\n"),
            cropParam->frameIn.width, cropParam->frameIn.height, RGY_CSP_NAMES[cropParam->frameIn.csp],
            cropParam->frameOut.width, cropParam->frameOut.height, RGY_CSP_NAMES[cropParam->frameOut.csp]);

        //正規化resizeは「先頭CspCropの新しい出力」から「初期化時の先頭CspCropの出力(=m_normalizeTargetFrame)」へ戻す。
        //解像度以外(csp/bitdepth/picstruct)は現在のチェーンに合わせる必要があるので、m_normalizeTargetFrameからは解像度だけを使う形になる。
        auto resizeParam = std::make_shared<RGYFilterParamResize>(*m_normalizeResizeParam);
        resizeParam->frameIn = cropParam->frameOut;
        resizeParam->frameOut = m_normalizeTargetFrame;
        resizeParam->frameOut.csp = resizeParam->frameIn.csp;
        resizeParam->frameOut.bitdepth = RGY_CSP_BIT_DEPTH[resizeParam->frameOut.csp];
        resizeParam->frameOut.picstruct = resizeParam->frameIn.picstruct;
        resizeParam->baseFps = m_normalizeResizeParam->baseFps;
        const bool insertResize = m_normalizeResizeIdx < 0; //初回の解像度変更でのみ挿入。2回目以降は同じフィルタをinitし直すだけ
        if (insertResize) {
            auto resizeFilter = std::make_unique<RGYFilterResize>(m_cl);
            sts = resizeFilter->init(resizeParam, m_log);
            if (sts != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to initialize the OpenCL normalization resize on resolution change: %s.\n"), get_err_mes(sts));
                return sts;
            }
            m_vpFilters.insert(m_vpFilters.begin() + 1, std::move(resizeFilter));
            m_normalizeResizeIdx = 1;
        } else {
            if (m_normalizeResizeIdx >= (int)m_vpFilters.size()
                || m_vpFilters[m_normalizeResizeIdx] == nullptr
                || typeid(*m_vpFilters[m_normalizeResizeIdx]) != typeid(RGYFilterResize)) {
                PrintMes(RGY_LOG_ERROR, _T("Invalid OpenCL normalization resize filter index: %d.\n"), m_normalizeResizeIdx);
                return RGY_ERR_INVALID_OPERATION;
            }
            sts = m_vpFilters[m_normalizeResizeIdx]->init(resizeParam, m_log);
            if (sts != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Failed to reinitialize the OpenCL normalization resize on resolution change: %s.\n"), get_err_mes(sts));
                return sts;
            }
        }
        PrintMes(RGY_LOG_DEBUG, _T("resolution change: OpenCL normalization resize %s (frameIn: %dx%d %s, frameOut: %dx%d %s).\n"),
            insertResize ? _T("inserted") : _T("updated"),
            resizeParam->frameIn.width, resizeParam->frameIn.height, RGY_CSP_NAMES[resizeParam->frameIn.csp],
            resizeParam->frameOut.width, resizeParam->frameOut.height, RGY_CSP_NAMES[resizeParam->frameOut.csp]);

        //2段目以降のフィルタは解像度が変わらないため再初期化不要だが、afs/nnedi/mpdecimateなど前後フレームを参照するフィルタは
        //解像度変更をまたいだ内部保持フレームを捨てさせる必要がある(そうしないと切替直後に前の絵が混ざる)。
        //ここでinitしたばかりの先頭(0)と正規化resizeは除外する。
        int temporalStateResetCount = 0;
        for (int i = 0; i < (int)m_vpFilters.size(); i++) {
            if (i != 0 && i != m_normalizeResizeIdx) {
                m_vpFilters[i]->resetTemporalState();
                temporalStateResetCount++;
            }
        }
        PrintMes(RGY_LOG_DEBUG, _T("resolution change: reset temporal state for %d OpenCL filters.\n"), temporalStateResetCount);
        PrintMes(RGY_LOG_DEBUG, _T("resolution change: OpenCL filter chain reconstruction completed.\n"));
        return RGY_ERR_NONE;
    }
public:
    PipelineTaskOpenCL(std::vector<std::unique_ptr<RGYFilter>>& vppfilters, RGYFilterSsim *videoMetric, std::shared_ptr<RGYOpenCLContext> cl, int openclTaskThreads, const RGYParamThread& threadParam, MemType memType, QSVAllocator *allocator, MFXVideoSession *mfxSession, int outMaxQueueSize, std::shared_ptr<RGYLog> log) :
        PipelineTask(PipelineTaskType::OPENCL, outMaxQueueSize, mfxSession, MFX_LIB_VERSION_0_0, log), m_cl(cl), m_vpFilters(vppfilters), m_surfVppInInterop(), m_surfVppOutInterop(), m_prevInputFrame(), m_prevAcquireFrame(), m_videoMetric(videoMetric), m_normalizeTargetFrame(), m_normalizeResizeParam(), m_normalizeResizeIdx(-1), m_resChangeFlush(false), m_bypassActive(false), m_encUploadViaHost(false), m_encUploadFrame(), m_openclTaskThreads(openclTaskThreads), m_threadParam(threadParam), m_acquireQueue(), m_acquireInQueue(), m_acquireReadyQueue(), m_acquireFreeQueue(), m_acquireThread(), m_acquireLastSleepEnd(), m_acquireErr(RGY_ERR_NONE), m_acquireThreadAbort(false), m_releaseQueue(), m_releaseAcquireQueue(), m_releaseReadyQueue(), m_releaseWorkQueue(), m_releaseDoneQueue(), m_releaseThread(), m_releaseErr(RGY_ERR_NONE), m_releaseThreadAbort(false), m_releaseAcquirePending(0), m_releaseWorkInFlight(0), m_releaseOutputPending(0), m_acquireFrameInInfo(), m_acquireDirectYv12(false), m_acquireDrainSent(false), m_acquireDrainReady(false), m_acquireQueuesClosed(false), m_releaseQueuesClosed(false), m_memType(memType) {
        m_allocator = allocator;
        //解像度変更時に「戻すべき解像度」は初期化時点のチェーン先頭の出力。ここで控えておかないと、
        //先頭CspCropを再初期化した後では取得できなくなる。
        if (!m_vpFilters.empty() && m_vpFilters.front()->GetFilterParam() != nullptr) {
            m_normalizeTargetFrame = m_vpFilters.front()->GetFilterParam()->frameOut;
        }
        startAcquireWorker();
        startReleaseWorker();
    };
    virtual ~PipelineTaskOpenCL() {
        stopWorkers();
        // VA のエラー終了時も、DtoH が SYS バッファを使い終わってから解放する。
        if (m_mfxSession == nullptr && m_cl) m_cl->queue().finish();
        m_prevInputFrame.clear();
        m_prevAcquireFrame.clear();
        clearInputInterop();
        m_surfVppOutInterop.clear();
        m_encUploadFrame.reset();
        m_acquireQueue.clear();
        m_releaseQueue.clear();
        m_cl.reset();
    };

    virtual void setStopWatch() override {
        m_stopwatch = std::make_unique<PipelineTaskStopWatch>(
            std::vector<tstring>{ _T("Sync"), _T("Interop"), _T("Filtering") },
            std::vector<tstring>{_T("")}
        );
    }
    void setVideoQualityMetricFilter(RGYFilterSsim *videoMetric) {
        m_videoMetric = videoMetric;
    }
    void setEncUploadViaHost() {
        // 設定はフレーム投入前に行い、入力側のacquireワーカーはそのまま使う。
        stopReleaseWorker();
        m_encUploadViaHost = true;
        PrintMes(RGY_LOG_DEBUG, _T("Enabled host upload to encoder input surfaces.\n"));
    }
    void setBypassUntilResolutionChange() { m_bypassActive = true; }
    virtual bool mayBypass() const override { return m_bypassActive; }
    void setNormalizeResizeParam(const std::shared_ptr<RGYFilterParamResize>& resizeParam) {
        if (resizeParam == nullptr) {
            m_normalizeResizeParam.reset();
            return;
        }
        m_normalizeResizeParam = std::make_shared<RGYFilterParamResize>(*resizeParam);
        //渡されるパラメータはOpenCLブロックが複数ある場合も共有される汎用のものなので、baseFpsだけはこのブロックの実際の値で上書きする。
        //(ブロックによってはvpp-decimate等によりfpsが変わっているため)
        if (!m_vpFilters.empty() && m_vpFilters.front()->GetFilterParam() != nullptr) {
            m_normalizeResizeParam->baseFps = m_vpFilters.front()->GetFilterParam()->baseFps;
        }
    }

    virtual RGY_ERR getOutputFrameInfo(mfxFrameInfo& info) override {
        if (m_vpFilters.size() == 0) {
            return RGY_ERR_UNKNOWN;
        }
        auto lastFilterOut = m_vpFilters.back()->GetFilterParam()->frameOut;
        auto fps = m_vpFilters.back()->GetFilterParam()->baseFps;
        info = frameinfo_rgy_to_enc(lastFilterOut, fps, rgy_rational<int>(1,1), 2);
        return RGY_ERR_NONE;
    }

    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override { return std::nullopt; };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; };
    virtual int additionalInputSurfaces() const override {
        if (!useAcquireWorker()) {
            return 0;
        }
        const auto maxWorkerInputSurfaces = m_acquireInQueue.capacity()
            + OPENCL_ACQUIRE_BATCH_SIZE
            + m_acquireReadyQueue.capacity();
        // 単一フレーム処理分は既存の基本割当で確保済みのため、その1枚を除外する。
        return static_cast<int>(maxWorkerInputSurfaces) - 1;
    }
    virtual int additionalOutputSurfaces() const override {
        int frames = 0;
        for (const auto& filter : m_vpFilters) {
            frames += filter->requiredOutputFrames();
        }
        if (m_openclTaskThreads >= 2) {
            // フィルタの出力数に応じて拡張した入力キューの滞留分も確保する。
            frames += (int)(m_acquireInQueue.capacity() + m_acquireReadyQueue.capacity()) + 2;
            frames += 2 * (OPENCL_RELEASE_QUEUE_DEPTH + 1) + 2 + (OPENCL_RELEASE_BATCH_SIZE - 1);
        }
        return frames;
    }
    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (m_stopwatch) m_stopwatch->set(0);
        if (frame && m_videoMetric) {
            frame->depend_clear();
        }
        clearPrevInputFrame();
        collectReleaseDone(false);
        if (m_stopwatch) m_stopwatch->add(0, 0);

        // バイパス中はフィルタ内に保留フレームがないため、直ちに drain 完了にする。
        if (!frame && m_bypassActive) return RGY_ERR_MORE_DATA;

        // 入力途中の解像度変更の検出と追従。上流から流れてきたフレームの解像度がチェーン先頭の期待する入力解像度と違えば、
        // (1)チェーン内に残っている旧解像度のフレームをすべて吐き出し (2)チェーンを再構築して新解像度を受け入れる、という順で処理する。
        // 再構築後は正規化resizeが入るため、この関数の出力解像度は変わらない(=下流のtaskは何も知らずに済む)。
        if (frame && !m_vpFilters.empty()) {
            auto taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
            const auto filterParam = m_vpFilters.front()->GetFilterParam();
            if (taskSurf != nullptr && filterParam != nullptr) {
                const auto inputFrame = taskSurf->surf().frame();
                if (inputFrame->width() != filterParam->frameIn.width || inputFrame->height() != filterParam->frameIn.height) {
                    const auto newInputFrame = inputFrame->frameInfo();
                    const int oldInputWidth = filterParam->frameIn.width;
                    const int oldInputHeight = filterParam->frameIn.height;
                    PrintMes(RGY_LOG_DEBUG, _T("input resolution change detected in OpenCL filter input: %dx%d -> %dx%d, flushing filter chain.\n"),
                        oldInputWidth, oldInputHeight, newInputFrame.width, newInputFrame.height);

                    ResolutionChangeFlushGuard flushGuard(m_resChangeFlush);
                    const size_t queueSizeBefore = m_outQeueue.size();
                    // flush中はm_outQeueueから取り出さないので、その増加がフィルタチェーンの前進を示す。
                    // workerの完了待ちで空回りする回数は事前に見積もれないため、
                    // 反復回数ではなく「前進しないまま連続した回数」でハングを検出する。
                    size_t queueSizeLast = queueSizeBefore;
                    int drainLoop = 0;
                    int drainStall = 0;
                    for (;;) {
                        // 空フレームを渡した再帰呼び出しでチェーン内のフレームを押し出す。
                        // このときm_resChangeFlushが立っているので、末尾のm_outQeueue処理は出力を取り出さず溜め込むだけになる。
                        std::unique_ptr<PipelineTaskOutput> nullFrame;
                        auto sts = sendFrame(nullFrame);
                        drainLoop++;
                        if (sts == RGY_ERR_MORE_DATA) {
                            break;
                        }
                        if (sts != RGY_ERR_NONE) {
                            PrintMes(RGY_LOG_ERROR, _T("Failed to drain the OpenCL filter chain on resolution change %dx%d -> %dx%d: %s.\n"),
                                oldInputWidth, oldInputHeight, newInputFrame.width, newInputFrame.height, get_err_mes(sts));
                            return sts;
                        }
                        if (m_outQeueue.size() != queueSizeLast) {
                            queueSizeLast = m_outQeueue.size();
                            drainStall = 0;
                        } else if (++drainStall > 65536) {
                            PrintMes(RGY_LOG_ERROR, _T("Failed to drain the OpenCL filter chain on resolution change: no progress after %d iterations.\n"), drainLoop);
                            return RGY_ERR_UNKNOWN;
                        } else {
                            rgy_yield();
                        }
                    }
                    collectReleaseDone(false);
                    if (hasReleaseWorkPending()) {
                        PrintMes(RGY_LOG_ERROR, _T("Failed to drain the OpenCL release worker on resolution change.\n"));
                        return RGY_ERR_UNKNOWN;
                    }
                    PrintMes(RGY_LOG_DEBUG, _T("resolution change: OpenCL filter chain drained (loops: %d, frames queued: %d).\n"),
                        drainLoop, (int)(m_outQeueue.size() - queueSizeBefore));

                    // 出力のOpenCLイベントを完了させてから、フィルタが保持するバッファを再構築する。
                    for (auto& output : m_outQeueue) {
                        output->depend_clear();
                    }
                    while (!m_prevInputFrame.empty() || !m_prevAcquireFrame.empty()) {
                        clearPrevInputFrame();
                    }
                    //入力側のinteropは旧解像度でmfxFrameSurface1と紐づいているため、破棄して次回の入力から作り直させる
                    clearInputInterop();

                    auto sts = reconstructFilterChain(newInputFrame);
                    if (sts != RGY_ERR_NONE) {
                        return sts;
                    }
                    //acquireワーカーが確保するフレームの情報も新しいものに更新する。drainフラグもflushで消費済みなので戻しておく
                    m_acquireFrameInInfo = m_vpFilters.front()->GetFilterParam()->frameIn;
                    m_acquireDirectYv12.store(false);
                    m_acquireDrainSent = false;
                    m_acquireDrainReady = false;
                    flushGuard.release();
                    m_bypassActive = false;
                    PrintMes(RGY_LOG_DEBUG, _T("resolution change: OpenCL filter processing resumed.\n"));
                } else if (m_bypassActive) {
                    m_outQeueue.push_back(std::move(frame));
                    return RGY_ERR_NONE;
                }
            }
        }

        deque<std::pair<RGYFrameInfo, uint32_t>> filterframes;
        RGYCLFrameInterop *clFrameInInterop = nullptr;
        // フィルタの途中エラーでも、入力面をacquireしたまま破棄しない。
        struct InputInteropGuard {
            PipelineTaskOpenCL *task;
            RGYCLFrameInterop *&interop;
            ~InputInteropGuard() {
                if (interop) {
                    RGYOpenCLEvent event;
                    const auto err = task->releaseInputInterop(interop, event);
                    if (err != RGY_ERR_NONE) {
                        task->PrintMes(RGY_LOG_ERROR, _T("Failed to release OpenCL input on exit: %s.\n"), get_err_mes(err));
                    }
                }
            }
        } inputInteropGuard{ this, clFrameInInterop };
        std::unique_ptr<AcquireReady> acquireReady;
        std::vector<RGYOpenCLEvent> firstFilterWaitEvents;

        bool drain = !frame;
        if (useAcquireWorker()) {
            auto err = checkWorkerErrors();
            if (err != RGY_ERR_NONE) {
                return err;
            }
            if (!m_acquireDrainReady) {
                // readyQueueが満杯のままinQueueへpushするとworkerと相互待ちになるため、先に回収する。
                acquireReady = popAcquireReady(false);
            }
            if ((err = pushAcquireWork(frame)) != RGY_ERR_NONE) {
                return err;
            }
            if (m_acquireDrainReady) {
                filterframes.push_back(std::make_pair(RGYFrameInfo(), 0u));
            } else {
                if (!acquireReady) {
                    acquireReady = popAcquireReady(drain);
                }
                if (!acquireReady) {
                    return RGY_ERR_NONE;
                }
                if ((err = checkWorkerErrors()) != RGY_ERR_NONE) {
                    return err;
                }
                if (acquireReady->drain) {
                    m_acquireDrainReady = true;
                    filterframes.push_back(std::make_pair(RGYFrameInfo(), 0u));
                } else {
                    // EOF後に残っている入力フレームを処理する間は、まだfilter chainをflushしない。
                    drain = false;
                    if (acquireReady->waitReadyEvent) {
                        firstFilterWaitEvents.push_back(acquireReady->readyEvent);
                    }
                    if (acquireReady->clFrame) {
                        const uint32_t startFilterIdx = (acquireReady->directYv12Converted && m_normalizeResizeIdx < 0 && m_vpFilters.size() >= 2) ? 1u : 0u;
                        m_prevAcquireFrame.emplace_back(std::move(acquireReady->clFrame), RGYOpenCLEvent(), false);
                        filterframes.push_back(std::make_pair(m_prevAcquireFrame.back().frame->frameInfo(), startFilterIdx));
                    } else {
                        filterframes.push_back(std::make_pair(acquireReady->frameInfo, 0u));
                    }
                    // worker側でcopy/release完了eventを入力surfaceに登録済みなので、ここでは参照保持だけ行う。
                    m_prevInputFrame.push_back(std::move(acquireReady->frame));
                }
            }
        } else if (!frame) {
            filterframes.push_back(std::make_pair(RGYFrameInfo(), 0u));
        } else {
            auto taskSurf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
            if (taskSurf == nullptr) {
                PrintMes(RGY_LOG_ERROR, _T("Invalid task surface.\n"));
                return RGY_ERR_NULL_PTR;
            }
            if (taskSurf->surf().mfx()) {
                mfxFrameSurface1 *surfVppIn = taskSurf->surf().mfx()->surf();
                const auto inputErr = prepareInputInterop(surfVppIn, m_cl->queue(), m_vpFilters.front()->GetFilterParam()->frameIn, 0, clFrameInInterop);
                if (inputErr != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to get OpenCL interop [in].\n"));
                    return inputErr;
                }
                auto err = RGY_ERR_NONE;
                {
                    err = clFrameInInterop->acquire(m_cl->queue());
                }
                if (err != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to acquire OpenCL interop [in]: %s.\n"), get_err_mes(err));
                    clFrameInInterop = nullptr;
                    return RGY_ERR_NULL_PTR;
                }
                clFrameInInterop->frame.flags = taskSurf->surf().frame()->flags();
                clFrameInInterop->frame.timestamp = taskSurf->surf().frame()->timestamp();
                clFrameInInterop->frame.inputFrameId = taskSurf->surf().frame()->inputFrameId();
                clFrameInInterop->frame.picstruct = taskSurf->surf().frame()->picstruct();
                clFrameInInterop->frame.dataList = taskSurf->surf().frame()->dataList();
                filterframes.push_back(std::make_pair(clFrameInInterop->frameInfo(), 0u));
            } else if (auto clframe = taskSurf->surf().cl(); clframe != nullptr) {
                //OpenCLフレームが出てきた時の場合
                filterframes.push_back(std::make_pair(clframe->frameInfo(), 0u));
            } else if (auto sysframe = taskSurf->surf().sys(); sysframe != nullptr) {
                // バイパス解除後も入力面は SYS のままなので、先頭 CspCrop で HtoD を行う。
                filterframes.push_back(std::make_pair(sysframe->frameInfo(), 0u));
            } else {
                PrintMes(RGY_LOG_ERROR, _T("Invalid input frame.\n"));
                return RGY_ERR_NULL_PTR;
            }
            //ここでinput frameの参照を m_prevInputFrame で保持するようにして、OpenCLによるフレームの処理が完了しているかを確認できるようにする
            //これを行わないとこのフレームが再度使われてしまうことになる
            m_prevInputFrame.push_back(std::move(frame));
        }
        if (m_stopwatch) m_stopwatch->add(0, 1);
#define FRAME_COPY_ONLY 0
#if !FRAME_COPY_ONLY
        std::vector<std::unique_ptr<PipelineTaskOutputSurf>> outputSurfs;
        // flush中に途中returnする場合もあるので、生成済み出力を失わないようqueue投入を共通化する。
        auto queueOutputSurfs = [this, &outputSurfs]() {
            collectReleaseDone(false);
            m_outQeueue.insert(m_outQeueue.end(),
                std::make_move_iterator(outputSurfs.begin()),
                std::make_move_iterator(outputSurfs.end())
            );
            outputSurfs.clear();
        };
        while (filterframes.size() > 0 || drain) {
            if (filterframes.empty() && drain) {
                // 前段filterが出し切った後も、後段の遅延filterをdrainするためnull markerを再投入する。
                filterframes.push_back(std::make_pair(RGYFrameInfo(), 0u));
            }
            //フィルタリングするならここ
            bool filterFrameConsumed = false;
            for (uint32_t ifilter = filterframes.front().second; ifilter < m_vpFilters.size() - 1; ifilter++) {
                // コピーを作ってそれをfilter関数に渡す
                // vpp-rffなどoverwirteするフィルタのときに、filterframes.pop_front -> push がうまく動作しない
                RGYFrameInfo input = filterframes.front().first;
                // ptr[0]==nullptr は通常フレームではなく、filter chainをflushするためのmarkerとして扱う。
                const bool drainFrame = input.ptr[0] == nullptr;

                int nOutFrames = 0;
                RGYFrameInfo *outInfo[16] = { 0 };
                RGYOpenCLEvent firstFilterDoneEvent;
                auto sts_filter = RGY_ERR_NONE;
                if (!firstFilterWaitEvents.empty()) {
                    sts_filter = m_vpFilters[ifilter]->filter(&input, (RGYFrameInfo **)&outInfo, &nOutFrames, m_cl->queue(), firstFilterWaitEvents, &firstFilterDoneEvent);
                    firstFilterWaitEvents.clear();
                    if (!m_prevAcquireFrame.empty() && !m_prevAcquireFrame.back().waitEvent) {
                        if (firstFilterDoneEvent()) {
                            m_prevAcquireFrame.back().event = firstFilterDoneEvent;
                            m_prevAcquireFrame.back().waitEvent = true;
                        } else if (ifilter > 0 && m_cl->queue().getmarker(m_prevAcquireFrame.back().event) == RGY_ERR_NONE) {
                            // 先頭CspCropをバイパスした遅延フィルタが今回出力を出さずevent未設定の場合も、入力読込完了後に解放する。
                            m_prevAcquireFrame.back().waitEvent = true;
                        }
                    }
                } else {
                    sts_filter = m_vpFilters[ifilter]->filter(&input, (RGYFrameInfo **)&outInfo, &nOutFrames);
                }
                if (sts_filter != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("Error while running filter \"%s\".\n"), m_vpFilters[ifilter]->name().c_str());
                    return sts_filter;
                }
                if (clFrameInInterop) {
                    RGYOpenCLEvent inputReleaseEvent;
                    const auto releaseErr = releaseInputInterop(clFrameInInterop, inputReleaseEvent);
                    if (releaseErr != RGY_ERR_NONE) return releaseErr;
                }
                if (nOutFrames == 0) {
                    if (drainFrame) {
                        // このfilterからflush出力がなければ、同じmarkerを次のfilterへ進めて後段のpendingを確認する。
                        filterframes.front().second++;
                        continue;
                    }
                    if (drain || filterframes.size() > 1 || !outputSurfs.empty()) {
                        // flush中やqueue済みフレームがある場合、遅延filterが入力だけ消費してもchain全体は継続する。
                        filterframes.pop_front();
                        filterFrameConsumed = true;
                        break;
                    }
                    return RGY_ERR_NONE;
                }
                const auto nextFilter = ifilter + 1;
                filterframes.pop_front();
                if (drainFrame) {
                    // flush markerから実フレームが出た場合でも、同じfilterのflush完了確認を続ける。
                    filterframes.push_back(std::make_pair(RGYFrameInfo(), ifilter));
                }

                //最初に出てきたフレームは先頭に追加する
                for (int jframe = nOutFrames - 1; jframe >= 0; jframe--) {
                    filterframes.push_front(std::make_pair(*outInfo[jframe], nextFilter));
                }
            }
            if (filterFrameConsumed) {
                // 出力surfaceをまだ取得していないので、そのまま残りのqueued frame / drain markerを処理する。
                continue;
            }
            if (filterframes.front().first.ptr[0] == nullptr) {
                collectReleaseDone(false);
                //通常はm_outQeueueに出力が溜まった時点でいったん呼び出し元に返すが、解像度変更のflush中は
                //呼び出し元(=このsendFrameの再帰元)が出力を取り出さないため、ここで返すとdrainが進まずハングする。
                //flush中はチェーンが空になる(RGY_ERR_MORE_DATA)まで進め続ける。
                if (useReleaseWorker() && (hasReleaseWorkPending() || (!m_resChangeFlush && m_outQeueue.size() > 0))) {
                    if (m_outQeueue.size() > 0 && m_stopwatch) m_stopwatch->add(0, 2);
                    return RGY_ERR_NONE;
                }
                if (!outputSurfs.empty()) {
                    // 出力を返した後も、呼び出し元が再度flushして残りのpendingを取りに来る。
                    queueOutputSurfs();
                    if (m_stopwatch) m_stopwatch->add(0, 2);
                    return RGY_ERR_NONE;
                }
                return RGY_ERR_MORE_DATA; //最後までdrain = trueなら、drain完了
            }
            //エンコードバッファにコピー
            auto &lastFilter = m_vpFilters[m_vpFilters.size() - 1];
            //最後のフィルタはRGYFilterCspCropでなければならない
            if (typeid(*lastFilter.get()) != typeid(RGYFilterCspCrop)) {
                PrintMes(RGY_LOG_ERROR, _T("Last filter setting invalid.\n"));
                return RGY_ERR_INVALID_PARAM;
            }
            PipelineTaskSurface surfVppOut;
            RGYCLFrameInterop *clFrameOutInterop = nullptr;
            std::unique_ptr<ReleaseReady> releaseReady;
            if (useReleaseWorker()) {
                auto err = feedReleaseAcquireQueue();
                if (err != RGY_ERR_NONE && err != RGY_ERR_MORE_SURFACE) {
                    return err;
                }
                releaseReady = popReleaseReady(true);
                if (!releaseReady) {
                    if ((err = checkWorkerErrors()) != RGY_ERR_NONE) {
                        return err;
                    }
                    return RGY_ERR_MORE_SURFACE;
                }
                if ((err = checkWorkerErrors()) != RGY_ERR_NONE) {
                    return err;
                }
                surfVppOut = releaseReady->surf;
                clFrameOutInterop = releaseReady->interop;
                if (releaseReady->waitAcquireEvent) {
                    firstFilterWaitEvents.push_back(releaseReady->acquireEvent);
                }
            } else {
                surfVppOut = getWorkSurf();
            }
            auto mfxsurfOut = (surfVppOut.mfx()) ? surfVppOut.mfx()->surf() : nullptr;
            if (m_encUploadViaHost && !mfxsurfOut) {
                PrintMes(RGY_LOG_ERROR, _T("Encoder input surface is null for host upload.\n"));
                return RGY_ERR_NULL_PTR;
            }
            if (m_encUploadViaHost && mfxsurfOut != nullptr) {
                auto frameOut = lastFilter->GetFilterParam()->frameOut;
                frameOut.mem_type = RGY_MEM_TYPE_GPU;
                if (!m_encUploadFrame || m_encUploadFrame->frameInfo().width != frameOut.width
                    || m_encUploadFrame->frameInfo().height != frameOut.height
                    || m_encUploadFrame->frameInfo().csp != frameOut.csp) {
                    m_encUploadFrame = m_cl->createFrameBuffer(frameOut);
                    if (!m_encUploadFrame) return RGY_ERR_MEMORY_ALLOC;
                }
                mfxsurfOut->Info.CropW = (mfxU16)frameOut.width;
                mfxsurfOut->Info.CropH = (mfxU16)frameOut.height;
            } else if (!useReleaseWorker() && mfxsurfOut != nullptr) {
                // 通常のmfxフレームの場合
                if (m_surfVppOutInterop.count(mfxsurfOut) == 0) {
                    m_surfVppOutInterop[mfxsurfOut] = getOpenCLFrameInterop(mfxsurfOut, m_memType, CL_MEM_WRITE_ONLY, m_allocator, m_cl.get(), m_cl->queue(), m_vpFilters.back()->GetFilterParam()->frameOut);
                }
                clFrameOutInterop = m_surfVppOutInterop[mfxsurfOut].get();
                if (!clFrameOutInterop) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to get OpenCL interop [out].\n"));
                    return RGY_ERR_NULL_PTR;
                }
                auto err = RGY_ERR_NONE;
                {
                    err = clFrameOutInterop->acquire(m_cl->queue());
                }
                if (err != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to acquire OpenCL interop [out]: %s.\n"), get_err_mes(err));
                    return RGY_ERR_NULL_PTR;
                }
            } else if (surfVppOut.sys() != nullptr) {
                // VA エンコードへの DtoH 先は SYS サーフェスのプレーンと pitch をそのまま渡す。
            } else if (surfVppOut.cl() != nullptr) {
                //OpenCLフレームが出てきた時の場合...特にすることはない
            } else if (useReleaseWorker() && clFrameOutInterop != nullptr) {
                // Releaseワーカーでacquire済みのmfxフレーム。
            } else {
                PrintMes(RGY_LOG_ERROR, _T("Invalid work frame [out].\n"));
                return RGY_ERR_NULL_PTR;
            }
            //エンコードバッファのポインタを渡す
            int nOutFrames = 0;
            auto encSurfaceInfo = m_encUploadViaHost ? m_encUploadFrame->frameInfo()
                : (clFrameOutInterop) ? clFrameOutInterop->frameInfo()
                : (surfVppOut.sys() ? surfVppOut.sys()->frameInfo() : surfVppOut.cl()->frameInfo());
            RGYFrameInfo *outInfo[1];
            outInfo[0] = &encSurfaceInfo;
            RGYOpenCLEvent clevent; // 最終フィルタの処理完了を伝えるevent
            auto sts_filter = (!firstFilterWaitEvents.empty())
                ? lastFilter->filter(&filterframes.front().first, (RGYFrameInfo **)&outInfo, &nOutFrames, m_cl->queue(), firstFilterWaitEvents, &clevent)
                : lastFilter->filter(&filterframes.front().first, (RGYFrameInfo **)&outInfo, &nOutFrames, m_cl->queue(), &clevent);
            firstFilterWaitEvents.clear();
            if (sts_filter != RGY_ERR_NONE) {
                PrintMes(RGY_LOG_ERROR, _T("Error while running filter \"%s\".\n"), lastFilter->name().c_str());
                if (clFrameOutInterop) {
                    clFrameOutInterop->release();
                }
                return sts_filter;
            }
            if (m_videoMetric) {
                //フレームを転送
                int dummy = 0;
                auto err = m_videoMetric->filter(&filterframes.front().first, nullptr, &dummy, m_cl->queue(), &clevent);
                if (err != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to send frame for video metric calcualtion: %s.\n"), get_err_mes(err));
                    if (clFrameOutInterop) {
                        clFrameOutInterop->release();
                    }
                    return err;
                }
            }
            filterframes.pop_front();

            if (m_encUploadViaHost) {
                const auto err = uploadToEncSurface(mfxsurfOut, clevent);
                if (err != RGY_ERR_NONE) return err;
            }
            if (clFrameOutInterop && !useReleaseWorker()) {
                auto err = RGY_ERR_NONE;
                {
                    err = clFrameOutInterop->release(&clevent);
                }
                if (err != RGY_ERR_NONE) {
                    PrintMes(RGY_LOG_ERROR, _T("Failed to release out frame interop after \"%s\".\n"), lastFilter->name().c_str());
                    return sts_filter;
                }
            }
            if (!m_prevAcquireFrame.empty() && !m_prevAcquireFrame.back().waitEvent && clevent()) {
                m_prevAcquireFrame.back().event = clevent;
                m_prevAcquireFrame.back().waitEvent = true;
            }

            if (useReleaseWorker() && clFrameOutInterop) {
                m_cl->queue().flush();
                auto err = pushReleaseWork(surfVppOut, clFrameOutInterop, clevent, encSurfaceInfo);
                if (err != RGY_ERR_NONE) {
                    return err;
                }
                collectReleaseDone(false);
            } else {
                surfVppOut.frame()->setTimestamp(encSurfaceInfo.timestamp);
                surfVppOut.frame()->setInputFrameId(encSurfaceInfo.inputFrameId);
                surfVppOut.frame()->setPicstruct(encSurfaceInfo.picstruct);
                surfVppOut.frame()->setFlags(encSurfaceInfo.flags);
                surfVppOut.frame()->setDataList(encSurfaceInfo.dataList);
                if (m_encUploadViaHost) {
                    // 転送は完了済みなので、出力surfaceにOpenCLのeventや入力依存を持たせる必要はない。
                    outputSurfs.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, surfVppOut, nullptr));
                } else if (surfVppOut.sys()) {
                    surfVppOut.frame()->setDuration(encSurfaceInfo.duration);
                    // 入力プールが転送完了前に再利用されないよう、出力ごとに入力の参照を保持する。
                    std::unique_ptr<PipelineTaskOutput> dependency;
                    if (!m_prevInputFrame.empty()) {
                        auto input = dynamic_cast<PipelineTaskOutputSurf *>(m_prevInputFrame.back().get());
                        if (input) {
                            dependency = std::make_unique<PipelineTaskOutputSurf>(nullptr, input->surf(), nullptr);
                            input->addClEvent(clevent);
                        }
                    }
                    outputSurfs.push_back(std::make_unique<PipelineTaskOutputSurf>(nullptr, surfVppOut, dependency, clevent));
                    const auto flushErr = m_cl->queue().flush();
                    if (flushErr != RGY_ERR_NONE) return flushErr;
                } else {
                    outputSurfs.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, surfVppOut, frame, clevent));
                }
            }
            if (drain) {
                // Flush may receive several frames from one filter call (for example KFM VFR emits up to 4).
                // Do not return while real frames are still queued locally, or they will be dropped.
                const auto drainOutputLimit = std::max<size_t>(1, std::min<size_t>(
                    4,
                    std::max<size_t>(1, m_workSurfs.bufCount() / 2)));
                if ((outputSurfs.size() + m_outQeueue.size()) >= drainOutputLimit
                    && (filterframes.empty() || filterframes.front().first.ptr[0] == nullptr)) {
                    queueOutputSurfs();
                    if (m_stopwatch) m_stopwatch->add(0, 2);
                    return RGY_ERR_NONE;
                }
            }
        }
        if (clFrameInInterop) {
            RGYOpenCLEvent clevent;
            const auto releaseErr = releaseInputInterop(clFrameInInterop, clevent);
            if (releaseErr != RGY_ERR_NONE) return releaseErr;
            for (auto& surf : outputSurfs) {
                surf->addClEvent(clevent);
            }
        }
        queueOutputSurfs();
        if (m_stopwatch) m_stopwatch->add(0, 2);
#else
        auto surfVppOut = getWorkSurf();
        if (m_surfVppOutInterop.count(surfVppOut.get()) == 0) {
            m_surfVppOutInterop[surfVppOut.get()] = getOpenCLFrameInterop(surfVppOut.get(), m_memType, CL_MEM_WRITE_ONLY, m_allocator, m_cl.get(), m_cl->queue(), m_vpFilters.front()->GetFilterParam()->frameIn);
        }
        auto clFrameOutInterop = m_surfVppOutInterop[surfVppOut.get()].get();
        if (!clFrameOutInterop) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to get OpenCL interop [out].\n"));
            return RGY_ERR_NULL_PTR;
        }
        auto err = clFrameOutInterop->acquire(m_cl->queue());
        if (err != RGY_ERR_NONE) {
            PrintMes(RGY_LOG_ERROR, _T("Failed to acquire OpenCL interop [out]: %s.\n"), get_err_mes(err));
            return RGY_ERR_NULL_PTR;
        }
        auto inputSurface = clFrameInInterop->frameInfo();
        surfVppOut->Data.TimeStamp = inputSurface.timestamp;
        surfVppOut->Data.FrameOrder = inputSurface.inputFrameId;
        surfVppOut->Info.PicStruct = picstruct_rgy_to_enc(inputSurface.picstruct);
        surfVppOut->Data.DataFlag = (mfxU16)inputSurface.flags;

        auto encSurfaceInfo = clFrameOutInterop->frameInfo();
        RGYOpenCLEvent clevent;
        m_cl->copyFrame(&encSurfaceInfo, &inputSurface, nullptr, m_cl->queue(), &clevent);
        if (clFrameInInterop) {
            const auto releaseErr = releaseInputInterop(clFrameInInterop, clevent);
            if (releaseErr != RGY_ERR_NONE) return releaseErr;
        }
        clFrameOutInterop->release(&clevent);
        m_outQeueue.push_back(std::make_unique<PipelineTaskOutputSurf>(m_mfxSession, surfVppOut, frame, clevent));
#endif
        return RGY_ERR_NONE;
    }
};

class PipelineTaskOutputRaw : public PipelineTask {
    RGYOutput *m_writer;
    RGYTimecode *m_timecode;
    rgy_rational<int> m_outputTimebase;
public:
    PipelineTaskOutputRaw(MFXVideoSession *mfxSession, RGYOutput *writer, RGYTimecode *timecode, rgy_rational<int> outputTimebase, int outMaxQueueSize, mfxVersion mfxVer, std::shared_ptr<RGYLog> log) :
        PipelineTask(PipelineTaskType::OUTPUTRAW, outMaxQueueSize, mfxSession, mfxVer, log), m_writer(writer), m_timecode(timecode), m_outputTimebase(outputTimebase) {
    };
    virtual ~PipelineTaskOutputRaw() {
        if (m_writer) {
            m_writer->WriteNextFrame((RGYFrame *)nullptr);
        }
    };

    virtual std::optional<mfxFrameAllocRequest> requiredSurfIn() override { return std::nullopt; };
    virtual std::optional<mfxFrameAllocRequest> requiredSurfOut() override { return std::nullopt; };

    virtual RGY_ERR sendFrame(std::unique_ptr<PipelineTaskOutput>& frame) override {
        if (!frame) {
            return RGY_ERR_MORE_DATA;
        }
        m_inFrames++;
        if (m_timecode) {
            auto surf = dynamic_cast<PipelineTaskOutputSurf *>(frame.get());
            if (surf == nullptr || surf->surf().frame() == nullptr) {
                return RGY_ERR_INVALID_OPERATION;
            }
            m_timecode->write(surf->surf().frame()->timestamp(), m_outputTimebase);
        }
        m_outQeueue.push_back(std::move(frame));
        return RGY_ERR_NONE;
    }
};
#endif // __QSV_PIPELINE_CTRL_H__
