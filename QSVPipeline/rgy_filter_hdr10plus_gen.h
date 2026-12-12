// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include "rgy_filter_cl.h"
#include "rgy_hdr10plus_gen.h"

class RGYFilterParamHdr10plusGen : public RGYFilterParam {
public:
    VideoVUIInfo vui;   // エンコーダが出力するVUI
    int sampleBitDepth; // エンコーダへ渡す有効ビット数。格納ビット数との差は後段の変換と同じく四捨五入して測る

    RGYFilterParamHdr10plusGen() : vui(), sampleBitDepth(0) {};
    virtual ~RGYFilterParamHdr10plusGen() {};
    tstring print() const override { return _T("dhdr10-gen"); }
};

// 各フレームの統計を測り、HDR10+のメタデータをフレームに付与する。
// 統計の読み戻しを待たずに次のフレームを投入できるよう、出力は1フレーム遅らせる。
class RGYFilterHdr10plusGen : public RGYFilter {
public:
    RGYFilterHdr10plusGen(std::shared_ptr<RGYOpenCLContext> context);
    ~RGYFilterHdr10plusGen() override;
    RGY_ERR init(std::shared_ptr<RGYFilterParam> prm, std::shared_ptr<RGYLog> log) override;

protected:
    RGY_ERR run_filter(const RGYFrameInfo *input, RGYFrameInfo **outputs, int *outputCount,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &waitEvents, RGYOpenCLEvent *event) override;
    void close() override;

private:
    static constexpr int GROUPS_X = 16;
    static constexpr int GROUPS_Y = 16;
    static constexpr int GROUPS = GROUPS_X * GROUPS_Y;
    static constexpr int THREADS = 32 * 8;
    static constexpr int STAT_WORDS = RGY_HDR10PLUS_GEN_HIST_BINS + 3 + GROUPS;

    struct Slot {
        std::array<cl_uint, STAT_WORDS> stats;
        RGYOpenCLEvent readDone;
    };

    RGY_ERR enqueueStats(size_t index, const RGYFrameInfo *input,
        RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &waitEvents);

    RGYOpenCLProgramAsync m_program;
    std::unique_ptr<RGYCLBuf> m_stats;
    std::unique_ptr<RGYCLBuf> m_eotf;
    std::array<Slot, 2> m_slots;
    int m_pending = -1;
    size_t m_next = 0;
    cl_command_queue m_queue = nullptr;
};
