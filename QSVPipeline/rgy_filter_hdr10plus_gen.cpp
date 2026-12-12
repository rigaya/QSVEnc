// SPDX-License-Identifier: MIT
#include "rgy_filter_hdr10plus_gen.h"
#include <cstring>

namespace {
float statsFloat(cl_uint word) {
    float value;
    static_assert(sizeof(word) == sizeof(value));
    memcpy(&value, &word, sizeof(value));
    return value;
}

bool hdr10plusGenSupportedCsp(const RGY_CSP csp) {
    switch (csp) {
    case RGY_CSP_YV12_16:
    case RGY_CSP_YUV444_16:
    case RGY_CSP_P010:
        return true;
    default:
        return false;
    }
}
}

RGYFilterHdr10plusGen::RGYFilterHdr10plusGen(std::shared_ptr<RGYOpenCLContext> context)
    : RGYFilter(context) {
    m_name = _T("dhdr10-gen");
    m_pathThrough = FILTER_PATHTHROUGH_NONE;
}

RGYFilterHdr10plusGen::~RGYFilterHdr10plusGen() {
    close();
}

RGY_ERR RGYFilterHdr10plusGen::init(std::shared_ptr<RGYFilterParam> prm, std::shared_ptr<RGYLog> log) {
    m_pLog = log;
    auto p = std::dynamic_pointer_cast<RGYFilterParamHdr10plusGen>(prm);
    if (!p || p->frameIn.width <= 0 || p->frameIn.height <= 0) {
        return RGY_ERR_INVALID_PARAM;
    }
    if (p->frameIn.mem_type != RGY_MEM_TYPE_GPU || !hdr10plusGenSupportedCsp(p->frameIn.csp)
        || p->sampleBitDepth < 10 || p->sampleBitDepth > RGY_CSP_BIT_DEPTH[p->frameIn.csp]) {
        AddMessage(RGY_LOG_ERROR, _T("--dhdr10-gen requires 10-bit or higher 4:2:0 or 4:4:4 YUV output: %s, %d bit.\n"),
            RGY_CSP_NAMES[p->frameIn.csp], p->sampleBitDepth);
        return RGY_ERR_UNSUPPORTED;
    }
    if (p->vui.transfer != RGY_TRANSFER_ST2084 || p->vui.matrix != RGY_MATRIX_BT2020_NCL
        || p->vui.colorprim != RGY_PRIM_BT2020) {
        AddMessage(RGY_LOG_ERROR, _T("--dhdr10-gen requires PQ, BT.2020 primaries and BT.2020 non-constant luminance.\n"));
        return RGY_ERR_INVALID_VIDEO_PARAM;
    }

    close();
    p->frameOut = p->frameIn;
    p->bOutOverwrite = false;
    auto err = AllocFrameBuf(p->frameOut, m_slots.size());
    if (err != RGY_ERR_NONE) return err;
    for (int i = 0; i < RGY_CSP_PLANES[p->frameOut.csp]; i++) {
        p->frameOut.pitch[i] = m_frameBuf[0]->frame.pitch[i];
    }
    m_stats = m_cl->createBuffer(sizeof(m_slots[0].stats));
    std::vector<float> lut(RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE + 1);
    for (int i = 0; i <= RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE; i++) {
        lut[i] = (float)rgy_hdr10plus_gen_pq_to_linear((double)i / RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE);
    }
    m_eotf = m_cl->createBuffer(lut.size() * sizeof(lut[0]), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, lut.data());
    if (!m_stats || !m_eotf) return RGY_ERR_MEMORY_ALLOC;
    const auto options = strsprintf("-D BINS=%d -D LUT_SIZE=%d -D THREADS=%d",
        RGY_HDR10PLUS_GEN_HIST_BINS, RGY_HDR10PLUS_GEN_EOTF_LUT_SIZE, THREADS);
    m_program.set(m_cl->buildResourceAsync(_T("RGY_FILTER_HDR10PLUS_GEN_CL"), _T("EXE_DATA"), options.c_str()));
    setFilterInfo(p->print());
    m_param = p;
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterHdr10plusGen::enqueueStats(size_t index, const RGYFrameInfo *input,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &waitEvents) {
    const auto &p = static_cast<const RGYFilterParamHdr10plusGen &>(*m_param);
    auto &dst = m_frameBuf[index]->frame;
    auto &slot = m_slots[index];
    auto err = m_cl->copyFrame(&dst, input, nullptr, queue, waitEvents, nullptr, RGYFrameCopyMode::FRAME, "dhdr10-gen.cache");
    if (err != RGY_ERR_NONE) return err;
    copyFramePropWithoutRes(&dst, input);
    const cl_uint zero = 0;
    err = m_cl->setBuf(&zero, sizeof(zero), (RGY_HDR10PLUS_GEN_HIST_BINS + 3) * sizeof(zero), m_stats.get(), queue);
    if (err != RGY_ERR_NONE) return err;

    const auto csp = dst.csp;
    const bool uvInterleaved = RGY_CSP_PLANES[csp] == 2;
    const int chromaShift = RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV444 ? 0 : 1;
    // 格納ビット数とエンコーダの有効ビット数の差。カーネルで後段の変換と同じく四捨五入し、エンコーダが受け取る値で測る。
    const int sampleShift = RGY_CSP_BIT_DEPTH[csp] - p.sampleBitDepth;
    const float mul = (float)(1 << (p.sampleBitDepth - 8));
    const bool fullRange = p.vui.colorrange == RGY_COLORRANGE_FULL;
    const float maxv = (float)((1 << p.sampleBitDepth) - 1);
    const float yOffset = fullRange ? 0.0f : 16.0f * mul;
    const float yScale  = fullRange ? 1.0f / maxv : 1.0f / (219.0f * mul);
    const float cOffset = 128.0f * mul;
    const float cScale  = fullRange ? 1.0f / maxv : 1.0f / (224.0f * mul);
    const auto y = getPlane(&dst, RGY_PLANE_Y);
    const auto u = getPlane(&dst, RGY_PLANE_U);
    const auto v = getPlane(&dst, uvInterleaved ? RGY_PLANE_U : RGY_PLANE_V);
    err = m_program.get()->kernel("hdr10plus_stats")
        .config(queue, RGYWorkSize(32, 8), RGYWorkSize(32 * GROUPS_X, 8 * GROUPS_Y))
        .launch((cl_mem)y.ptr[0], y.pitch[0], (cl_mem)u.ptr[0], (cl_mem)v.ptr[0], u.pitch[0], v.pitch[0],
            (int)uvInterleaved, chromaShift, chromaShift, sampleShift, y.width, y.height,
            yOffset, yScale, cOffset, cScale, m_eotf->mem(), m_stats->mem());
    if (err != RGY_ERR_NONE) return err;
    const auto clerr = clEnqueueReadBuffer(queue.get(), m_stats->mem(), CL_FALSE, 0,
        sizeof(slot.stats), slot.stats.data(), 0, nullptr, slot.readDone.reset_ptr());
    return err_cl_to_rgy(clerr);
}

RGY_ERR RGYFilterHdr10plusGen::run_filter(const RGYFrameInfo *input, RGYFrameInfo **outputs, int *outputCount,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &waitEvents, RGYOpenCLEvent *event) {
    *outputCount = 0;
    outputs[0] = nullptr;
    if (!m_program.get()) return RGY_ERR_OPENCL_CRUSH;

    const int ready = m_pending;
    if (input && input->ptr[0]) {
        if (cmpFrameInfoCspResolution(input, &m_param->frameIn)) return RGY_ERR_INVALID_VIDEO_PARAM;
        if (m_queue && m_queue != queue.get()) return RGY_ERR_INVALID_CALL;
        m_queue = queue.get();
        const auto err = enqueueStats(m_next, input, queue, waitEvents);
        if (err != RGY_ERR_NONE) {
            queue.finish();
            return err;
        }
        m_pending = (int)m_next;
        m_next = (m_next + 1) % m_slots.size();
    } else {
        m_pending = -1;
    }
    if (ready < 0) {
        if (event && m_pending >= 0) *event = m_slots[m_pending].readDone;
        return RGY_ERR_NONE;
    }

    auto &slot = m_slots[ready];
    auto err = slot.readDone.wait();
    if (err != RGY_ERR_NONE) return err;
    if (event) *event = slot.readDone;
    slot.readDone.reset();
    const auto stats = slot.stats.data();
    const auto maxWord = stats + RGY_HDR10PLUS_GEN_HIST_BINS;
    const float maxPQ[3] = { statsFloat(maxWord[0]), statsFloat(maxWord[1]), statsFloat(maxWord[2]) };
    double sum = 0.0;
    for (int i = 0; i < GROUPS; i++) sum += statsFloat(maxWord[3 + i]);
    auto &frame = m_frameBuf[ready]->frame;
    err = rgy_hdr10plus_gen_attach(frame, maxPQ, sum, stats);
    if (err != RGY_ERR_NONE) return err;
    outputs[0] = &frame;
    *outputCount = 1;
    return RGY_ERR_NONE;
}

void RGYFilterHdr10plusGen::close() {
    // 同じキュー上で後段が保持面を読み終わるまで、面を解放しない。
    if (m_queue) clFinish(m_queue);
    for (auto &slot : m_slots) slot.readDone.reset();
    m_pending = -1;
    m_next = 0;
    m_queue = nullptr;
    m_frameBuf.clear();
    m_stats.reset();
    m_eotf.reset();
}
