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

#include "rgy_filter_nnedi.h"
#include "convert_csp.h"
#include "rgy_filesystem.h"
#include "rgy_resource.h"
#include <algorithm>
#include <fstream>

namespace {

static constexpr std::array<RGYNnediNSizeDesc, 7> NNEDI_NSIZE_DESC = {
    RGYNnediNSizeDesc{  8, 6 },
    RGYNnediNSizeDesc{ 16, 6 },
    RGYNnediNSizeDesc{ 32, 6 },
    RGYNnediNSizeDesc{ 48, 6 },
    RGYNnediNSizeDesc{  8, 4 },
    RGYNnediNSizeDesc{ 16, 4 },
    RGYNnediNSizeDesc{ 32, 4 },
};

static constexpr std::array<int, 5> NNEDI_NNS_VALUE = { 16, 32, 64, 128, 256 };
static const TCHAR *NNEDI_DEFAULT_WEIGHT_FILE = _T("nnedi3_weights.bin");

struct RGYNnediWorkGroup {
    int tileGroupsX;
    int tileRows;
    int predLocalX;
    int predLocalY;
};

static constexpr RGYNnediWorkGroup NNEDI_WORKGROUP_DEFAULT = { 32, 16, 16, 32 };
// max_work_group_size=256世代(Gen9等)では128スレッド(8 HWスレッド/WG)にすることで
// Subsliceあたり7 WG(Occupancy 100%)と4行タイルの空タイル早期スキップを引き出す。
static constexpr RGYNnediWorkGroup NNEDI_WORKGROUP_256 = { 32, 4, 16, 8 };

#if ENCODER_QSV || ENCODER_VCEENC
// XMXとWMMAのB行列はK方向16要素をまとめ、SoftmaxとElliottを交互に並べる。
// 末尾にはFP32のバイアスと、入力の中心化を補正するための量子化前の重み和を置く。
static std::vector<uint16_t> nnediPackMatrixWeights(const std::vector<float>& src, int samples, int neurons) {
    const int body = samples * neurons * 2;
    std::vector<uint16_t> packed(body + 8 * neurons);
    std::vector<float> sums(2 * neurons, 0.0f);
    for (int n = 0; n < neurons; n++) {
        for (int k = 0; k < samples; k++) {
            for (int j = 0; j < 2; j++) {
                const float w = src[((n / 16 * samples + k) * 16 + n % 16) * 2 + j];
                sums[2 * n + j] += w;
                packed[((k / 16 * neurons + n) * 2 + j) * 16 + k % 16] = float2half(w);
            }
        }
    }
    memcpy(packed.data() + body, src.data() + body, 2 * neurons * sizeof(float));
    memcpy(packed.data() + body + 4 * neurons, sums.data(), 2 * neurons * sizeof(float));
    return packed;
}
#endif

static RGYNnediWorkGroup nnediWorkGroupForDevice(cl_device_id devid) {
    const auto maxWorkGroupSize = RGYOpenCLDevice(devid).info().max_work_group_size;
    return (maxWorkGroupSize > 0 && maxWorkGroupSize < (size_t)(NNEDI_WORKGROUP_DEFAULT.tileGroupsX * NNEDI_WORKGROUP_DEFAULT.tileRows))
        ? NNEDI_WORKGROUP_256
        : NNEDI_WORKGROUP_DEFAULT;
}

struct RGYNnediPlaneValueRange {
    int planeRangeMode;
    int valMin;
    int valMax;
};

static const TCHAR *nnedi_nsize_name(const int nsize) {
    static const TCHAR *names[] = {
        _T("8x6"), _T("16x6"), _T("32x6"), _T("48x6"), _T("8x4"), _T("16x4"), _T("32x4")
    };
    return (0 <= nsize && nsize < (int)_countof(names)) ? names[nsize] : _T("unknown");
}

static RGYNnediPlaneValueRange nnediPlaneValueRange(const int clamp, const RGY_CSP csp, const RGY_PLANE plane, const int bitDepth) {
    const bool isAlpha = plane == RGY_PLANE_A;
    const bool isYuv = csp != RGY_CSP_Y8 && RGY_CSP_PLANES[csp] >= 3;
    int planeRangeMode = clamp;
    if (isAlpha) {
        planeRangeMode = 1;
    } else if (clamp != 1 && clamp != 4) {
        if (isYuv) {
            planeRangeMode = (plane == RGY_PLANE_Y) ? 2 : 3;
        } else {
            planeRangeMode = (clamp == 0) ? 2 : clamp;
        }
    }

    const int fullMax = (1 << bitDepth) - 1;
    const int scale = 1 << std::max(0, bitDepth - 8);
    RGYNnediPlaneValueRange valueRange;
    valueRange.planeRangeMode = planeRangeMode;
    switch (planeRangeMode) {
    case 2:
        valueRange.valMin = 16 * scale;
        valueRange.valMax = 235 * scale;
        break;
    case 3:
        valueRange.valMin = 16 * scale;
        valueRange.valMax = 240 * scale;
        break;
    case 4:
        valueRange.valMin = 16 * scale;
        valueRange.valMax = fullMax;
        break;
    case 1:
    default:
        valueRange.valMin = 0;
        valueRange.valMax = fullMax;
        break;
    }
    return valueRange;
}

static bool nnediPlaneEnabled(const RGYNnediParam& prm, const int plane) {
    return 0 <= plane && plane < (int)prm.processPlane.size() && prm.processPlane[plane];
}

static bool nnediSupportedPlanarCsp(const RGY_CSP csp) {
    switch (csp) {
    case RGY_CSP_Y8:
    case RGY_CSP_Y16:
    case RGY_CSP_YV12:
    case RGY_CSP_YV12_16:
    case RGY_CSP_YUV422:
    case RGY_CSP_YUV422_16:
    case RGY_CSP_YUV444:
    case RGY_CSP_YUV444_16:
        return true;
    default:
        return false;
    }
}

static int nnediBytesPerSample(const RGY_CSP csp) {
    return (RGY_CSP_BIT_DEPTH[csp] > 8) ? 2 : 1;
}

static int nnediFindEnabledPlane(const RGYNnediParam& prm, const RGY_CSP csp, const bool reverse = false) {
    const int planes = RGY_CSP_PLANES[csp];
    for (int i = 0; i < planes; i++) {
        const int plane = reverse ? (planes - 1 - i) : i;
        if (nnediPlaneEnabled(prm, plane)) {
            return plane;
        }
    }
    return -1;
}

static int nnediMaxPlaneXSub(const RGY_CSP csp) {
    const auto chroma = RGY_CSP_CHROMA_FORMAT[csp];
    return (chroma == RGY_CHROMAFMT_YUV420 || chroma == RGY_CHROMAFMT_YUV422) ? 1 : 0;
}

static int nnediMaxPlaneYSub(const RGY_CSP csp) {
    return (RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV420) ? 1 : 0;
}

#if defined(_WIN32) || defined(_WIN64)
static tstring nnediDefaultWeightFilePath(HMODULE hModule) {
    const tstring filename = NNEDI_DEFAULT_WEIGHT_FILE;
    if (rgy_file_exists(filename.c_str())) {
        return filename;
    }

    const auto modulePath = getModulePath(hModule);
    if (modulePath.length() > 0) {
        const auto moduleDir = PathRemoveFileSpecFixed(modulePath).second;
        const auto path = PathCombineS(moduleDir, filename);
        if (rgy_file_exists(path.c_str())) {
            return path;
        }
    }

    const auto exeDir = getExeDir();
    if (exeDir.length() > 0) {
        const auto path = PathCombineS(exeDir, filename);
        if (rgy_file_exists(path.c_str())) {
            return path;
        }
    }

    return filename;
}
#endif

} // namespace

RGYNnediParam::RGYNnediParam() :
    enable(false),
    processPlane{ true, true, true, false },
    field(VPP_NNEDI_FIELD_BOB),
    nsize(VPP_NNEDI_NSIZE_16x6),
    nns(32),
    quality(VPP_NNEDI_QUALITY_FAST),
    precision(VPP_FP_PRECISION_FP32),
    prescreen(2),
    errortype(VPP_NNEDI_ETYPE_ABS),
    doubleHeight(false),
    weightfile(_T("")) {
    clamp = 1;
}

bool RGYNnediParam::operator==(const RGYNnediParam& x) const {
    return enable == x.enable
        && processPlane == x.processPlane
        && field == x.field
        && nsize == x.nsize
        && nns == x.nns
        && quality == x.quality
#if ENCODER_QSV || ENCODER_VCEENC
        && precision == x.precision
#endif
        && prescreen == x.prescreen
        && errortype == x.errortype
        && clamp == x.clamp
        && doubleHeight == x.doubleHeight
        && weightfile == x.weightfile;
}

bool RGYNnediParam::operator!=(const RGYNnediParam& x) const {
    return !(*this == x);
}

tstring RGYNnediParam::print() const {
    const auto nsizeIndex = (int)nsize;
    return strsprintf(
#if ENCODER_QSV || ENCODER_VCEENC
        _T("nnedi: field %s, nsize %s, nns %d, quality %s, prec %s\n")
#else
        _T("nnedi: field %s, nsize %s, nns %d, quality %s\n")
#endif
        _T("                         prescreen %d, errortype %s, clamp %d, double_height %s, weight \"%s\""),
        get_cx_desc(list_vpp_nnedi_field, field),
        nnedi_nsize_name(nsizeIndex),
        nns,
        get_cx_desc(list_vpp_nnedi_quality, quality),
#if ENCODER_QSV || ENCODER_VCEENC
        get_cx_desc(list_vpp_fp_prec, precision),
#endif
        prescreen,
        get_cx_desc(list_vpp_nnedi_error_type, errortype),
        clamp,
        doubleHeight ? _T("on") : _T("off"),
        ((weightfile.length()) ? weightfile.c_str() : _T("default")));
}

const RGYNnediNSizeDesc& rgy_nnedi_nsize_desc(const int nsize) {
    return NNEDI_NSIZE_DESC[nsize];
}

int rgy_nnedi_nns_value(const int nns) {
    return (0 <= nns && nns < (int)NNEDI_NNS_VALUE.size()) ? NNEDI_NNS_VALUE[nns] : 0;
}

int rgy_nnedi_nns_index(const int nns) {
    const auto it = std::find(NNEDI_NNS_VALUE.begin(), NNEDI_NNS_VALUE.end(), nns);
    return (it == NNEDI_NNS_VALUE.end()) ? -1 : (int)std::distance(NNEDI_NNS_VALUE.begin(), it);
}

RGYFilterParamNnedi::RGYFilterParamNnedi() :
    nnedi(),
    hModule(NULL),
    timebase(),
    skipUnprocessedChromaCopy(false) {
}

RGYFilterNnedi::RGYFilterNnedi(shared_ptr<RGYOpenCLContext> context) :
    RGYFilter(context),
    m_weights(),
    m_nnedi(),
    m_nnediBuildOptions(),
    m_refBuf(),
    m_prescreenerWeightBuf(),
    m_predictorWeightBuf(),
    m_workNNBuf(),
    m_numBlocksBuf(),
    m_directOutputFrame{ nullptr, nullptr },
    m_tileGroupsX(NNEDI_WORKGROUP_DEFAULT.tileGroupsX),
    m_tileRows(NNEDI_WORKGROUP_DEFAULT.tileRows),
    m_predLocalX(NNEDI_WORKGROUP_DEFAULT.predLocalX),
    m_predLocalY(NNEDI_WORKGROUP_DEFAULT.predLocalY),
    m_defaultTff(true) {
    m_name = _T("nnedi");
}

RGYFilterNnedi::~RGYFilterNnedi() {
    close();
}

RGY_ERR RGYFilterNnedi::validateParam(const RGYNnediParam& prm) {
    const auto field = (int)prm.field;
    if (field < -2 || 3 < field) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI invalid field=%d.\n"), field);
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm.doubleHeight && (field < -1 || 1 < field)) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI double_height=true supports only field=auto,top,bottom.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const auto nsizeIndex = (int)prm.nsize;
    if (nsizeIndex < 0 || (int)NNEDI_NSIZE_DESC.size() <= nsizeIndex) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI invalid nsize=%d.\n"), nsizeIndex);
        return RGY_ERR_INVALID_PARAM;
    }
    if (rgy_nnedi_nns_index(prm.nns) < 0) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI invalid nns=%d, expected 16, 32, 64, 128, or 256.\n"), prm.nns);
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm.quality != VPP_NNEDI_QUALITY_FAST && prm.quality != VPP_NNEDI_QUALITY_SLOW) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI invalid quality=%d.\n"), (int)prm.quality);
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm.clamp < 0 || 4 < prm.clamp) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI invalid clamp=%d, expected 0-4.\n"), prm.clamp);
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm.prescreen < 2 || 4 < prm.prescreen) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI unsupported prescreen=%d, supported prescreen values are 2, 3, and 4; prescreen=0/1 use an unsupported prescreener path.\n"), prm.prescreen);
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm.errortype < VPP_NNEDI_ETYPE_ABS || VPP_NNEDI_ETYPE_MAX <= prm.errortype) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI invalid errortype=%d.\n"), (int)prm.errortype);
        return RGY_ERR_INVALID_PARAM;
    }
    if (std::none_of(prm.processPlane.begin(), prm.processPlane.end(), [](const bool enabled) { return enabled; })) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI requires at least one target plane to be enabled.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

std::shared_ptr<const std::vector<uint8_t>> RGYFilterNnedi::readWeights(const tstring& weightFile, HMODULE hModule) {
    const auto expectedFileSize = RGYNnediParam::WEIGHTS_FILE_SIZE;
    uint64_t weightFileSize = 0;

#if !(defined(_WIN32) || defined(_WIN64))
    if (weightFile.length() == 0) {
        void *pDataPtr = nullptr;
        weightFileSize = getEmbeddedResource(&pDataPtr, _T("NNEDI_WEIGHTBIN"), _T("EXE_DATA"), hModule);
        if (pDataPtr == nullptr) {
            AddMessage(RGY_LOG_ERROR, _T("Failed to get NNEDI weights data.\n"));
            return nullptr;
        }
        if (expectedFileSize != weightFileSize) {
            AddMessage(RGY_LOG_ERROR, _T("NNEDI weights data has unexpected size %lld [expected: %u].\n"),
                (long long int)weightFileSize, expectedFileSize);
            return nullptr;
        }
        return std::make_shared<const std::vector<uint8_t>>(
            (const uint8_t *)pDataPtr, (const uint8_t *)pDataPtr + weightFileSize);
    }
    const auto weightFilePath = weightFile;
#else
    const auto weightFilePath = (weightFile.length() > 0) ? weightFile : nnediDefaultWeightFilePath(hModule);
#endif

    if (!rgy_file_exists(weightFilePath.c_str())) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI weight file \"%s\" does not exist.\n"), weightFilePath.c_str());
        return nullptr;
    }
    if (!rgy_get_filesize(weightFilePath.c_str(), &weightFileSize)) {
        AddMessage(RGY_LOG_ERROR, _T("Failed to get filesize of NNEDI weight file \"%s\".\n"), weightFilePath.c_str());
        return nullptr;
    }
    if (weightFileSize != expectedFileSize) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI weights file \"%s\" has unexpected file size %lld [expected: %u].\n"),
            weightFilePath.c_str(), (long long int)weightFileSize, expectedFileSize);
        return nullptr;
    }

    auto weights = std::make_shared<std::vector<uint8_t>>(weightFileSize);
    std::ifstream fin(weightFilePath, std::ios::in | std::ios::binary);
    if (!fin.good()) {
        AddMessage(RGY_LOG_ERROR, _T("Failed to open NNEDI weights file \"%s\".\n"), weightFilePath.c_str());
        return nullptr;
    }
    if (fin.read((char *)weights->data(), weights->size()).gcount() != (int64_t)weights->size()) {
        AddMessage(RGY_LOG_ERROR, _T("Failed to read NNEDI weights file \"%s\".\n"), weightFilePath.c_str());
        return nullptr;
    }
    return weights;
}

RGY_ERR RGYFilterNnedi::initParams(const std::shared_ptr<RGYFilterParamNnedi> prm) {
    auto err = validateParam(prm->nnedi);
    if (err != RGY_ERR_NONE) {
        return err;
    }
    const int bitDepth = RGY_CSP_BIT_DEPTH[prm->frameIn.csp];
    if (bitDepth != 8 && bitDepth != 16) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI supports only 8-bit or 16-bit planar input.\n"));
        return RGY_ERR_UNSUPPORTED;
    }

    m_weights = readWeights(prm->nnedi.weightfile, prm->hModule);
    if (!m_weights) {
        return RGY_ERR_INVALID_PARAM;
    }
    if ((m_weights->size() % sizeof(float)) != 0) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI weights data is not float-aligned.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const auto selfCheck = rgy_filter_nnedi_weights_self_check();
    if (!selfCheck.success) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI weights self-check failed: %s.\n"), char_to_tstring(selfCheck.message).c_str());
        return RGY_ERR_INVALID_PARAM;
    }
    RGYFilterNnediWeightsParam weightsParam;
    weightsParam.nsize = prm->nnedi.nsize;
    weightsParam.nns = prm->nnedi.nns;
    weightsParam.quality = prm->nnedi.quality;
    weightsParam.prescreen = prm->nnedi.prescreen;
    weightsParam.errortype = prm->nnedi.errortype;
    weightsParam.bitsPerPixel = bitDepth;
    std::string weightsError;
    if (!rgy_filter_nnedi_transform_weights(m_transformedWeights,
        reinterpret_cast<const float *>(m_weights->data()), m_weights->size() / sizeof(float), weightsParam, &weightsError)) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI weights transform failed: %s.\n"), char_to_tstring(weightsError).c_str());
        return RGY_ERR_INVALID_PARAM;
    }
    if (m_transformedWeights.prescreenerFp32.empty()) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI fp32 prescreener weights are empty.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (m_transformedWeights.predictorFp32.empty()) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI fp32 predictor weights are empty.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterNnedi::init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    m_pLog = pPrintMes;
    auto prm = std::dynamic_pointer_cast<RGYFilterParamNnedi>(pParam);
    if (!prm) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    auto err = initParams(prm);
    if (err != RGY_ERR_NONE) {
        return err;
    }

    const int bitDepth = RGY_CSP_BIT_DEPTH[prm->frameIn.csp];
    if (bitDepth != 8 && bitDepth != 16) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI supports only 8-bit or 16-bit planar input.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (!nnediSupportedPlanarCsp(prm->frameIn.csp)) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI supports only planar Y/YV12/YUV422/YUV444 8-bit or 16-bit input.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    if (nnediFindEnabledPlane(prm->nnedi, prm->frameIn.csp) < 0) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI requires at least one target plane present in the input format.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (prm->nnedi.doubleHeight) {
        const int planes = RGY_CSP_PLANES[prm->frameIn.csp];
        for (int iplane = 0; iplane < planes; iplane++) {
            if (!nnediPlaneEnabled(prm->nnedi, iplane)) {
                AddMessage(RGY_LOG_ERROR, _T("NNEDI double_height=true changes output height, so all existing input planes must be enabled; plane %d is disabled.\n"), iplane);
                return RGY_ERR_INVALID_PARAM;
            }
        }
    }
    if ((prm->frameIn.height & 1) != 0) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI requires even input height.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    m_defaultTff = (prm->frameIn.picstruct & RGY_PICSTRUCT_BFF) == 0;
    RGYNnediTopology topology;
    err = rgy_nnedi_resolve_topology(&topology, (int)prm->nnedi.field, m_defaultTff);
    if (err != RGY_ERR_NONE) {
        return err;
    }

    prm->frameOut.picstruct = RGY_PICSTRUCT_FRAME;
    if (prm->nnedi.doubleHeight) {
        prm->frameOut.height *= 2;
    }
    prm->baseFps *= topology.fpsMultiplier;
    m_pathThrough &= ~FILTER_PATHTHROUGH_PICSTRUCT;
    if (topology.doubleRate) {
        m_pathThrough &= ~FILTER_PATHTHROUGH_TIMESTAMP;
    }

    const auto &layout = m_transformedWeights.layout;
    const auto workGroup = nnediWorkGroupForDevice(m_cl->queue().devid());
    m_tileGroupsX = workGroup.tileGroupsX;
    m_tileRows = workGroup.tileRows;
    m_predLocalX = workGroup.predLocalX;
    m_predLocalY = workGroup.predLocalY;
    const auto typeName = (bitDepth > 8) ? "ushort" : "uchar";
    m_nnediBuildOptions = strsprintf("-D Type=%s -D Type2=%s2 -D Type4=%s4 -D Type8=%s8 -D NNEDI_BIT_DEPTH=%d"
        " -D NNEDI_PRED_XDIA=%d"
        " -D NNEDI_PRED_YDIA=%d"
        " -D NNEDI_PRED_K=%d"
        " -D NNEDI_PRED_NNS=%d"
        " -D NNEDI_PRED_QUAL=%d"
        " -D NNEDI_TILE_GROUPS_X=%d"
        " -D NNEDI_TILE_ROWS=%d"
        " -D NNEDI_PRED_LOCAL_X=%d"
        " -D NNEDI_PRED_LOCAL_Y=%d",
        typeName,
        typeName,
        typeName,
        typeName,
        bitDepth,
        layout.xdia,
        layout.ydia,
        layout.xdia * layout.ydia,
        layout.neurons,
        (int)prm->nnedi.quality,
        m_tileGroupsX,
        m_tileRows,
        m_predLocalX,
        m_predLocalY);
#if ENCODER_QSV || ENCODER_VCEENC
    const auto device = RGYOpenCLDevice(m_cl->queue().devid()).info();
#endif
#if ENCODER_QSV
    const bool isIntel = device.vendor_id == 0x8086;
    if (isIntel) {
        m_nnediBuildOptions += " -D NNEDI_INTEL=1";
    }
#endif
#if ENCODER_VCEENC
    if (device.vendor_id == 0x1002) {
        m_nnediBuildOptions += " -D NNEDI_AMD=1";
        const auto sgSupport = m_cl->platform()->checkSubGroupSupport(m_cl->queue().devid());
        if (sgSupport == RGYOpenCLSubGroupSupport::STD20KHR || sgSupport == RGYOpenCLSubGroupSupport::STD22) {
            m_nnediBuildOptions += " -cl-std=CL2.0 -D NNEDI_KHR_SUBGROUP=1";
        }
    }
#endif
    const auto buildFp32 = [
        cl = m_cl, log = m_pLog, buildOptions = m_nnediBuildOptions,
        predLocalX = m_predLocalX, predLocalY = m_predLocalY]() {
        auto program = cl->buildResource(_T("RGY_FILTER_NNEDI_CL"), _T("EXE_DATA"), buildOptions.c_str());
        if (!program) {
            return program;
        }
        const auto kernelName = "kernel_nnedi_predictor_network";
        const RGYWorkSize local(predLocalX, predLocalY);
        const auto subgroupSize = (int)program->kernel(kernelName).config(cl->queue(), local, local).subGroupSize();
        const bool canRequire = RGYOpenCLDevice(cl->queue().devid()).checkExtension("cl_intel_required_subgroup_size");
        if (subgroupSize != 16 && subgroupSize != 32 && !canRequire) {
            return program;
        }
        // 最適化を有効にするとIGCがSIMD幅を再選択することがある。
        // 候補リストの走査とリダクションの幅が実際の幅と一致するように固定し、ビルド後にも確認する。
        const int width = subgroupSize == 32 ? 32 : 16;
        auto subgroupBuildOptions = buildOptions;
        if (subgroupBuildOptions.find("-cl-std=CL2.0") == std::string::npos) {
            subgroupBuildOptions += " -cl-std=CL2.0";
        }
        subgroupBuildOptions += strsprintf(
            " -D NNEDI_PRED_SUBGROUP_OPT=1 -D NNEDI_PRED_SUBGROUP_SIZE=%d", width);
        if (canRequire) {
            subgroupBuildOptions += strsprintf(" -D NNEDI_PRED_REQD_SUBGROUP_SIZE=%d", width);
        }
        if (log) {
            log->write(RGY_LOG_DEBUG, RGY_LOGT_VPP,
                _T("Building RGY_FILTER_NNEDI_CL with predictor subgroup size %d.\n"), width);
        }
        auto subgroupProgram = cl->buildResource(_T("RGY_FILTER_NNEDI_CL"), _T("EXE_DATA"), subgroupBuildOptions.c_str());
        if (!subgroupProgram || (int)subgroupProgram->kernel(kernelName).config(cl->queue(), local, local).subGroupSize() != width) {
            if (log) {
                log->write(RGY_LOG_WARN, RGY_LOGT_VPP,
                    _T("failed to build subgroup RGY_FILTER_NNEDI_CL; using generic program.\n"));
            }
            return program;
        }
        return subgroupProgram;
    };
    bool useMatrix = false;
#if ENCODER_QSV || ENCODER_VCEENC
    if (prm->nnedi.precision != VPP_FP_PRECISION_FP32 && bitDepth == 8) {
        const auto buildMatrix = [&](const std::string& opts, size_t width) {
            m_nnedi.set(m_cl->threadPool()->enqueue([cl = m_cl, opts]() {
                return cl->buildResource(_T("RGY_FILTER_NNEDI_CL"), _T("EXE_DATA"), opts);
            }));
            const RGYWorkSize local(m_predLocalX, m_predLocalY);
            auto program = m_nnedi.get();
            if (!program) {
                return false;
            }
            auto kernel = program->kernel("kernel_nnedi_predictor_network");
            const auto launch = kernel.config(m_cl->queue(), local, local);
            if (launch.subGroupSize() != width || launch.subGroupCount() * width != (size_t)m_predLocalX * m_predLocalY) {
                return false;
            }
            m_nnediBuildOptions = opts;
            return true;
        };
#if ENCODER_QSV
        // Xe2以降のSIMD16版を対象とする。Xe-HPGのSIMD8版は行列の配置が異なる。
        if (isIntel && (device.ip_version_intel >> 22) >= 20 && device.checkExtension("cl_intel_subgroup_matrix_multiply_accumulate")
            && device.checkExtension("cl_khr_fp16") && device.checkExtension("cl_intel_required_subgroup_size")) {
            const auto options = m_nnediBuildOptions + " -cl-std=CL2.0 -D NNEDI_XMX=1 -D NNEDI_PRED_SUBGROUP_OPT=1"
                " -D NNEDI_PRED_SUBGROUP_SIZE=16 -D NNEDI_PRED_REQD_SUBGROUP_SIZE=16";
            // 48x6では正規化した入力だけで18個のshort8を保持するため、レジスタを増やしてスピルを抑える。
            // ドライバが拡張オプションを受け付けない場合は通常のXMX版を使用する。
            // fastの16ニューロンではレジスタ増加による並列度の低下を避ける。
            const bool largeGrf = layout.xdia == 48 && !(layout.neurons == 16 && prm->nnedi.quality == VPP_NNEDI_QUALITY_FAST);
            useMatrix = (largeGrf && buildMatrix(options + " -cl-intel-256-GRF-per-thread", 16)) || buildMatrix(options, 16);
        }
#elif ENCODER_VCEENC
        const bool rdna3 = device.name == "gfx1100" || device.name == "gfx1101"
            || device.name == "gfx1102" || device.name == "gfx1103";
        const bool rdna4 = device.name == "gfx1200" || device.name == "gfx1201";
        if (device.vendor_id == 0x1002 && (rdna3 || rdna4) && device.checkExtension("cl_khr_fp16") && device.checkExtension("cl_khr_subgroups")) {
            auto wmmaOpts = m_nnediBuildOptions;
            if (wmmaOpts.find("-cl-std=CL2.0") == std::string::npos) {
                wmmaOpts += " -cl-std=CL2.0";
            }
            useMatrix = buildMatrix(wmmaOpts + " -D NNEDI_WMMA=1"
                " -D NNEDI_PRED_SUBGROUP_OPT=1 -D NNEDI_PRED_SUBGROUP_SIZE=32" + (rdna4 ? " -D NNEDI_WMMA_GFX12=1" : ""), 32);
            if (!useMatrix) {
                AddMessage(RGY_LOG_WARN, _T("NNEDI WMMA kernel unavailable on %s.\n"), char_to_tstring(device.name).c_str());
            }
        }
#endif
    }
#if ENCODER_QSV
    if (!useMatrix && prm->nnedi.precision == VPP_FP_PRECISION_FP16) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI prec=fp16 requires Intel Xe2+ XMX and 8-bit input.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    setFilterInfo(prm->nnedi.print() + (useMatrix ? _T(" [XMX]") : _T(" [FP32]")));
#else
    if (!useMatrix && prm->nnedi.precision == VPP_FP_PRECISION_FP16) {
        AddMessage(RGY_LOG_ERROR, _T("NNEDI prec=fp16 requires RDNA 3/4 Wave32 WMMA and 8-bit input (device: %s).\n"), char_to_tstring(device.name).c_str());
        return RGY_ERR_UNSUPPORTED;
    }
    setFilterInfo(prm->nnedi.print() + (useMatrix ? _T(" [WMMA]") : _T(" [FP32]")));
#endif
#else
    setFilterInfo(prm->nnedi.print());
#endif
    if (!useMatrix) {
        m_nnedi.set(m_cl->threadPool()->enqueue(buildFp32));
    }

    const int outputSlots = topology.frameMultiplier;
    err = AllocFrameBuf(prm->frameOut, outputSlots);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate output frames: %s.\n"), get_err_mes(err));
        return err;
    }
    RGYFrameInfo refFrame = prm->frameOut;
    // chroma plane は getPlane() で縮小されるが、NNEDI の padding は各 plane で同じ値を使う。
    // ref buffer は luma 基準なので、chroma subsampling 分だけ余白を広げて確保する。
    refFrame.width += RGY_NNEDI_HPAD * 4 * (1 << nnediMaxPlaneXSub(prm->frameOut.csp));
    refFrame.height = (refFrame.height >> 1) + RGY_NNEDI_VPAD * 4 * (1 << nnediMaxPlaneYSub(prm->frameOut.csp));
    m_refBuf.clear();
    for (int i = 0; i < outputSlots; i++) {
        auto ref = m_cl->createFrameBuffer(refFrame);
        if (!ref) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate NNEDI ref buffer %d.\n"), i);
            return RGY_ERR_MEMORY_ALLOC;
        }
        m_refBuf.push_back(std::move(ref));
    }

    m_prescreenerWeightBuf = m_cl->copyDataToBuffer(m_transformedWeights.prescreenerFp32.data(),
        m_transformedWeights.prescreenerFp32.size() * sizeof(m_transformedWeights.prescreenerFp32[0]), CL_MEM_READ_ONLY, m_cl->queue().get());
    if (!m_prescreenerWeightBuf) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate NNEDI prescreener weights buffer.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }
    const auto& predictor = m_transformedWeights.predictorFp32;
#if ENCODER_QSV || ENCODER_VCEENC
    if (useMatrix) {
        // FP32版は全ネットワークの本体の後に全バイアスを格納する。
        // 各組のニューロン数は16の倍数なので、slowの2組も連続した列として変換できる。
        const int columns = layout.neurons * (int)prm->nnedi.quality;
        const auto packed = nnediPackMatrixWeights(predictor, layout.asize, columns);
        m_predictorWeightBuf = m_cl->copyDataToBuffer(packed.data(), packed.size() * sizeof(packed[0]), CL_MEM_READ_ONLY, m_cl->queue().get());
    } else
#endif
    {
        m_predictorWeightBuf = m_cl->copyDataToBuffer(predictor.data(), predictor.size() * sizeof(predictor[0]), CL_MEM_READ_ONLY, m_cl->queue().get());
    }
    if (!m_predictorWeightBuf) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate NNEDI predictor weights buffer.\n"));
        return RGY_ERR_MEMORY_ALLOC;
    }

    int maxWidth4 = 0;
    int maxHeight = 0;
    const auto planes = RGY_CSP_PLANES[prm->frameIn.csp];
    for (int iplane = 0; iplane < planes; iplane++) {
        const auto plane = getPlane(&prm->frameOut, (RGY_PLANE)iplane);
        maxWidth4 = std::max(maxWidth4, (plane.width + 3) >> 2);
        maxHeight = std::max(maxHeight, plane.height >> 1);
    }
    const int preBlockW = m_tileGroupsX;
    const int preBlockH = m_tileRows;
    const int blocksX = (maxWidth4 + preBlockW - 1) / preBlockW;
    const int blocksY = (maxHeight + preBlockH - 1) / preBlockH;
    const size_t numBlocks = std::max(1, blocksX * blocksY);
    const size_t candidateMaskBytes = numBlocks * preBlockW * preBlockH;
    const size_t numBlocksBytes = numBlocks * sizeof(int);
    m_workNNBuf.clear();
    m_numBlocksBuf.clear();
    for (int i = 0; i < outputSlots * planes; i++) {
        auto workNN = m_cl->createBuffer(candidateMaskBytes, CL_MEM_READ_WRITE);
        auto numBlock = m_cl->createBuffer(numBlocksBytes, CL_MEM_READ_WRITE);
        if (!workNN || !numBlock) {
            AddMessage(RGY_LOG_ERROR, _T("failed to allocate NNEDI prescreen work buffers.\n"));
            return RGY_ERR_MEMORY_ALLOC;
        }
        m_workNNBuf.push_back(std::move(workNN));
        m_numBlocksBuf.push_back(std::move(numBlock));
    }

    m_param = pParam;
    return RGY_ERR_NONE;
}

bool RGYFilterNnedi::getInputTff(const RGYFrameInfo *frame) const {
    if (frame) {
        if (frame->picstruct & RGY_PICSTRUCT_BFF) {
            return false;
        }
        if (frame->picstruct & RGY_PICSTRUCT_TFF) {
            return true;
        }
    }
    return m_defaultTff;
}

void RGYFilterNnedi::setDoubleRateTimestamp(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames) const {
    auto prm = std::dynamic_pointer_cast<RGYFilterParamNnedi>(m_param);
    auto frameDuration = pInputFrame->duration;
    if (frameDuration == 0 && prm && prm->timebase.is_valid()) {
        frameDuration = (decltype(frameDuration))((prm->timebase.inv() / prm->baseFps * 2).qdouble() + 0.5);
    }
    ppOutputFrames[0]->timestamp    = pInputFrame->timestamp;
    ppOutputFrames[0]->duration     = (frameDuration + 1) / 2;
    ppOutputFrames[1]->timestamp    = ppOutputFrames[0]->timestamp + ppOutputFrames[0]->duration;
    ppOutputFrames[1]->duration     = frameDuration - ppOutputFrames[0]->duration;
    ppOutputFrames[0]->inputFrameId = pInputFrame->inputFrameId;
    ppOutputFrames[1]->inputFrameId = pInputFrame->inputFrameId;
}

RGYFrameInfo *RGYFilterNnedi::outputFrameForSlot(int outputSlot) const {
    auto *fallback = &m_frameBuf[outputSlot]->frame;
    if (outputSlot >= 0 && outputSlot < (int)m_directOutputFrame.size()) {
        auto *direct = m_directOutputFrame[outputSlot];
        if (direct && direct->ptr[0]
            && !cmpFrameInfoCspResolution(direct, fallback)
            && direct->bitdepth == fallback->bitdepth) {
            return direct;
        }
    }
    return fallback;
}

RGY_ERR RGYFilterNnedi::prepareFieldReference(const RGYFrameInfo *pInputFrame, int outputSlot, const RGYNnediFrameMap& frameMap,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!m_nnedi.get()) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build/load RGY_FILTER_NNEDI_CL (options: %s).\n"),
            char_to_tstring(m_nnediBuildOptions).c_str());
        return RGY_ERR_OPENCL_CRUSH;
    }
    if (outputSlot < 0 || outputSlot >= (int)m_frameBuf.size() || outputSlot >= (int)m_refBuf.size()) {
        return RGY_ERR_INVALID_PARAM;
    }

    auto prm = std::dynamic_pointer_cast<RGYFilterParamNnedi>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    const bool doubleHeight = prm->nnedi.doubleHeight;
    auto pOutputFrame = outputFrameForSlot(outputSlot);
    const auto planes = RGY_CSP_PLANES[pInputFrame->csp];
    const int firstEnabledPlane = nnediFindEnabledPlane(prm->nnedi, pInputFrame->csp);
    const int lastEnabledPlane = nnediFindEnabledPlane(prm->nnedi, pInputFrame->csp, true);
    for (int iplane = 0; iplane < planes; iplane++) {
        if (!nnediPlaneEnabled(prm->nnedi, iplane)) {
            continue;
        }
        const auto srcPlane = getPlane(pInputFrame, (RGY_PLANE)iplane);
        auto dstPlane = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto refPlane = getPlane(&m_refBuf[outputSlot]->frame, (RGY_PLANE)iplane);
        if (srcPlane.ptr[0] == nullptr || dstPlane.ptr[0] == nullptr || refPlane.ptr[0] == nullptr) {
            continue;
        }
        const auto dstOffset = frameMap.sourceFieldOffset * dstPlane.pitch[0];
        const auto srcOffset = doubleHeight ? 0 : frameMap.sourceFieldOffset * srcPlane.pitch[0];
        const auto srcPitch = doubleHeight ? srcPlane.pitch[0] : srcPlane.pitch[0] * 2;
        const auto fieldHeight = doubleHeight ? srcPlane.height : (srcPlane.height >> 1);
        const auto refBaseHpad = (refPlane.width - srcPlane.width) >> 1;
        const auto refBaseVpad = (refPlane.height - fieldHeight) >> 1;
        const auto refOffset = refBaseVpad * refPlane.pitch[0] + refBaseHpad * nnediBytesPerSample(pInputFrame->csp);
        const auto mirrorHpad = RGY_NNEDI_HPAD;
        const auto mirrorVpad = RGY_NNEDI_VPAD;
        RGYWorkSize local(32, 8);
        RGYWorkSize global((srcPlane.width + mirrorHpad * 2 + 3) >> 2, fieldHeight + mirrorVpad * 2);
        const auto &waitHere = (iplane == firstEnabledPlane) ? wait_events : std::vector<RGYOpenCLEvent>();
        const auto kernelName = "kernel_nnedi_pad_ref_and_copy_half_scalar";
        auto err = m_nnedi.get()->kernel(kernelName).config(queue, local, global, waitHere, (iplane == lastEnabledPlane) ? event : nullptr).launch(
            (cl_mem)dstPlane.ptr[0], dstPlane.pitch[0] * 2, (int)dstOffset,
            (cl_mem)refPlane.ptr[0], refPlane.pitch[0], (int)refOffset,
            (cl_mem)srcPlane.ptr[0], (int)srcPitch, (int)srcOffset,
            srcPlane.width, fieldHeight,
            mirrorHpad, mirrorVpad);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s (plane %d): %s.\n"), char_to_tstring(kernelName).c_str(), iplane, get_err_mes(err));
            return err;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterNnedi::classifyPixelsAndSeedOutput(const RGYFrameInfo *pInputFrame, int outputSlot, const RGYNnediFrameMap& frameMap,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    if (!m_nnedi.get()) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build/load RGY_FILTER_NNEDI_CL (options: %s).\n"),
            char_to_tstring(m_nnediBuildOptions).c_str());
        return RGY_ERR_OPENCL_CRUSH;
    }
    if (!m_prescreenerWeightBuf || outputSlot < 0 || outputSlot >= (int)m_frameBuf.size() || outputSlot >= (int)m_refBuf.size()) {
        return RGY_ERR_INVALID_PARAM;
    }

    auto prm = std::dynamic_pointer_cast<RGYFilterParamNnedi>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    auto pOutputFrame = outputFrameForSlot(outputSlot);
    const auto planes = RGY_CSP_PLANES[pInputFrame->csp];
    const int firstEnabledPlane = nnediFindEnabledPlane(prm->nnedi, pInputFrame->csp);
    const int lastEnabledPlane = nnediFindEnabledPlane(prm->nnedi, pInputFrame->csp, true);
    for (int iplane = 0; iplane < planes; iplane++) {
        if (!nnediPlaneEnabled(prm->nnedi, iplane)) {
            continue;
        }
        auto dstPlane = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto refPlane = getPlane(&m_refBuf[outputSlot]->frame, (RGY_PLANE)iplane);
        if (dstPlane.ptr[0] == nullptr || refPlane.ptr[0] == nullptr) {
            continue;
        }
        const int workIndex = outputSlot * planes + iplane;
        if (workIndex < 0 || workIndex >= (int)m_workNNBuf.size() || workIndex >= (int)m_numBlocksBuf.size()) {
            return RGY_ERR_INVALID_PARAM;
        }

        const auto refBaseHpad = (refPlane.width - dstPlane.width) >> 1;
        const auto refBaseVpad = (refPlane.height - (dstPlane.height >> 1)) >> 1;
        const int bytesPerSample = nnediBytesPerSample(pInputFrame->csp);
        const auto refOriginalOffset = (refBaseVpad + RGY_NNEDI_VPAD) * refPlane.pitch[0] + (refBaseHpad + RGY_NNEDI_HPAD) * bytesPerSample;
        const auto refEvalOffset = refOriginalOffset + frameMap.evalRefOffsetY * refPlane.pitch[0] - refPlane.pitch[0] - 8 * bytesPerSample;
        const auto dstOffset = (int)frameMap.generateField * dstPlane.pitch[0];
        const int width4 = (dstPlane.width + 3) >> 2;
        const int height = dstPlane.height >> 1;
        const auto valueRange = nnediPlaneValueRange(prm->nnedi.clamp, pInputFrame->csp, (RGY_PLANE)iplane, RGY_CSP_BIT_DEPTH[pInputFrame->csp]);

        const int preLocalY = m_tileRows / 2;
        RGYWorkSize local(m_tileGroupsX, preLocalY);
        RGYWorkSize global(((width4 + m_tileGroupsX - 1) / m_tileGroupsX) * m_tileGroupsX,
            ((height + m_tileRows - 1) / m_tileRows) * preLocalY);
        const auto &waitHere = (iplane == firstEnabledPlane) ? wait_events : std::vector<RGYOpenCLEvent>();
        auto err = m_nnedi.get()->kernel("kernel_nnedi_prescreen_cubic").config(queue, local, global, waitHere, (iplane == lastEnabledPlane) ? event : nullptr).launch(
            (cl_mem)dstPlane.ptr[0], dstPlane.pitch[0] * 2, (int)dstOffset,
            (cl_mem)refPlane.ptr[0], refPlane.pitch[0], (int)refEvalOffset,
            (cl_mem)m_prescreenerWeightBuf->mem(),
            (cl_mem)m_workNNBuf[workIndex]->mem(), (cl_mem)m_numBlocksBuf[workIndex]->mem(),
            width4, dstPlane.width, height, valueRange.valMin, valueRange.valMax);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_nnedi_prescreen_cubic (plane %d): %s.\n"), iplane, get_err_mes(err));
            return err;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterNnedi::resolveClassifiedPixels(const RGYFrameInfo *pInputFrame, int outputSlot, const RGYNnediFrameMap& frameMap,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto nnediProgram = m_nnedi.get();
    if (!nnediProgram) {
        AddMessage(RGY_LOG_ERROR, _T("failed to build/load RGY_FILTER_NNEDI_CL (options: %s).\n"),
            char_to_tstring(m_nnediBuildOptions).c_str());
        return RGY_ERR_OPENCL_CRUSH;
    }
    if (!m_predictorWeightBuf || outputSlot < 0 || outputSlot >= (int)m_frameBuf.size() || outputSlot >= (int)m_refBuf.size()) {
        return RGY_ERR_INVALID_PARAM;
    }

    auto prm = std::dynamic_pointer_cast<RGYFilterParamNnedi>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }

    auto pOutputFrame = outputFrameForSlot(outputSlot);
    const auto planes = RGY_CSP_PLANES[pInputFrame->csp];
    const int firstEnabledPlane = nnediFindEnabledPlane(prm->nnedi, pInputFrame->csp);
    const int lastEnabledPlane = nnediFindEnabledPlane(prm->nnedi, pInputFrame->csp, true);
    const auto kernelName = "kernel_nnedi_predictor_network";
    RGYWorkSize local(m_predLocalX, m_predLocalY);
    for (int iplane = 0; iplane < planes; iplane++) {
        if (!nnediPlaneEnabled(prm->nnedi, iplane)) {
            continue;
        }
        auto dstPlane = getPlane(pOutputFrame, (RGY_PLANE)iplane);
        auto refPlane = getPlane(&m_refBuf[outputSlot]->frame, (RGY_PLANE)iplane);
        if (dstPlane.ptr[0] == nullptr || refPlane.ptr[0] == nullptr) {
            continue;
        }
        const int workIndex = outputSlot * planes + iplane;
        if (workIndex < 0 || workIndex >= (int)m_workNNBuf.size() || workIndex >= (int)m_numBlocksBuf.size()) {
            return RGY_ERR_INVALID_PARAM;
        }

        const auto refBaseHpad = (refPlane.width - dstPlane.width) >> 1;
        const auto refBaseVpad = (refPlane.height - (dstPlane.height >> 1)) >> 1;
        const int bytesPerSample = nnediBytesPerSample(pInputFrame->csp);
        const auto refOriginalOffset = (refBaseVpad + RGY_NNEDI_VPAD) * refPlane.pitch[0] + (refBaseHpad + RGY_NNEDI_HPAD) * bytesPerSample;
        const auto refEvalOffset = refOriginalOffset + frameMap.evalRefOffsetY * refPlane.pitch[0]
            - (((m_transformedWeights.layout.ydia >> 1) - 1) * refPlane.pitch[0] + ((m_transformedWeights.layout.xdia >> 1) - 1) * bytesPerSample);
        const auto dstOffset = (int)frameMap.generateField * dstPlane.pitch[0];
        const int width4 = (dstPlane.width + 3) >> 2;
        const int height = dstPlane.height >> 1;
        const auto valueRange = nnediPlaneValueRange(prm->nnedi.clamp, pInputFrame->csp, (RGY_PLANE)iplane, RGY_CSP_BIT_DEPTH[pInputFrame->csp]);

        RGYWorkSize global(((width4 + m_tileGroupsX - 1) / m_tileGroupsX) * m_predLocalX,
            ((height + m_tileRows - 1) / m_tileRows) * m_predLocalY);
        const auto &waitHere = (iplane == firstEnabledPlane) ? wait_events : std::vector<RGYOpenCLEvent>();
        auto err = nnediProgram->kernel(kernelName).config(queue, local, global, waitHere, (iplane == lastEnabledPlane) ? event : nullptr).launch(
            (cl_mem)dstPlane.ptr[0], dstPlane.pitch[0] * 2, (int)dstOffset,
            (cl_mem)refPlane.ptr[0], refPlane.pitch[0], (int)refEvalOffset,
            (cl_mem)m_workNNBuf[workIndex]->mem(), (cl_mem)m_numBlocksBuf[workIndex]->mem(),
            (cl_mem)m_predictorWeightBuf->mem(),
            width4, height, valueRange.valMin, valueRange.valMax);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s (plane %d): %s.\n"), char_to_tstring(kernelName).c_str(), iplane, get_err_mes(err));
            return err;
        }
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterNnedi::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum,
    RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    struct DirectOutResetGuard {
        std::array<RGYFrameInfo *, 2> &slots;
        ~DirectOutResetGuard() { slots = { nullptr, nullptr }; }
    } directOutResetGuard{ m_directOutputFrame };
    *pOutputFrameNum = 0;
    ppOutputFrames[0] = nullptr;
    ppOutputFrames[1] = nullptr;
    if (pInputFrame == nullptr || pInputFrame->ptr[0] == nullptr) {
        return RGY_ERR_NONE;
    }

    auto prm = std::dynamic_pointer_cast<RGYFilterParamNnedi>(m_param);
    if (!prm) {
        return RGY_ERR_INVALID_PARAM;
    }
    RGYNnediTopology topology;
    auto err = rgy_nnedi_resolve_topology(&topology, (int)prm->nnedi.field, getInputTff(pInputFrame));
    if (err != RGY_ERR_NONE) {
        return err;
    }

    const bool doubleHeight = prm->nnedi.doubleHeight;
    const bool autoField = prm->nnedi.field == VPP_NNEDI_FIELD_AUTO || prm->nnedi.field == VPP_NNEDI_FIELD_BOB;
    const int outputFrames = topology.frameMultiplier;
    if (!doubleHeight && autoField && (pInputFrame->picstruct & RGY_PICSTRUCT_INTERLACED) == 0) {
        for (int i = 0; i < outputFrames; i++) {
            auto pOut = outputFrameForSlot(i);
            err = m_cl->copyFrame(pOut, pInputFrame, nullptr, queue, (i == 0) ? wait_events : std::vector<RGYOpenCLEvent>(), (i == outputFrames - 1) ? event : nullptr, RGYFrameCopyMode::FRAME, "nnedi.progressive_passthrough");
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("failed to copy progressive NNEDI passthrough frame %d: %s.\n"), i, get_err_mes(err));
                return err;
            }
            copyFramePropWithoutRes(pOut, pInputFrame);
            pOut->picstruct = RGY_PICSTRUCT_FRAME;
            ppOutputFrames[i] = pOut;
        }
        *pOutputFrameNum = outputFrames;
        if (topology.doubleRate) {
            setDoubleRateTimestamp(pInputFrame, ppOutputFrames);
        }
        return RGY_ERR_NONE;
    }
    for (int i = 0; i < outputFrames; i++) {
        RGYNnediFrameMap frameMap;
        err = rgy_nnedi_map_output_frame(&frameMap, topology, i);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        bool initCopyRan = false;
        if (!doubleHeight) {
            // 処理するplaneの残すフィールドはprepareFieldReferenceでコピーする。
            // 生成側は全画素が書かれるため、ここでは処理しないplaneだけを初期化する。
            auto pOutInit = outputFrameForSlot(i);
            for (int iplane = 0; iplane < RGY_CSP_PLANES[pInputFrame->csp]; iplane++) {
                // 内部アダプターで採用しないUVだけを省き、単独使用時は従来どおり保持する。
                if (nnediPlaneEnabled(prm->nnedi, iplane)
                    || (prm->skipUnprocessedChromaCopy && (iplane == (int)RGY_PLANE_U || iplane == (int)RGY_PLANE_V))) {
                    continue;
                }
                auto dstPlane = getPlane(pOutInit, (RGY_PLANE)iplane);
                const auto srcPlane = getPlane(pInputFrame, (RGY_PLANE)iplane);
                // 同一in-orderキューなので入力待ちは最初のコピーだけに付ければよい
                err = m_cl->copyPlane(&dstPlane, &srcPlane, nullptr, queue, (i == 0 && !initCopyRan) ? wait_events : std::vector<RGYOpenCLEvent>(), nullptr, RGYFrameCopyMode::FRAME, "nnedi.output_init_copy");
                if (err != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("failed to initialize NNEDI output frame %d plane %d: %s.\n"), i, iplane, get_err_mes(err));
                    return err;
                }
                initCopyRan = true;
            }
        }
        err = prepareFieldReference(pInputFrame, i, frameMap, queue, (!initCopyRan && i == 0) ? wait_events : std::vector<RGYOpenCLEvent>(), nullptr);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        err = classifyPixelsAndSeedOutput(pInputFrame, i, frameMap, queue, {}, nullptr);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        err = resolveClassifiedPixels(pInputFrame, i, frameMap, queue, {}, (i == outputFrames - 1) ? event : nullptr);
        if (err != RGY_ERR_NONE) {
            return err;
        }
        auto pOut = outputFrameForSlot(i);
        copyFramePropWithoutRes(pOut, pInputFrame);
        pOut->picstruct = RGY_PICSTRUCT_FRAME;
        ppOutputFrames[i] = pOut;
    }
    *pOutputFrameNum = outputFrames;
    if (topology.doubleRate) {
        setDoubleRateTimestamp(pInputFrame, ppOutputFrames);
    }
    return RGY_ERR_NONE;
}

void RGYFilterNnedi::close() {
    m_directOutputFrame = { nullptr, nullptr };
    m_weights.reset();
    m_transformedWeights = RGYFilterNnediTransformedWeights();
    m_nnedi.clear();
    m_nnediBuildOptions.clear();
    m_refBuf.clear();
    m_prescreenerWeightBuf.reset();
    m_predictorWeightBuf.reset();
    m_workNNBuf.clear();
    m_numBlocksBuf.clear();
    m_tileGroupsX = NNEDI_WORKGROUP_DEFAULT.tileGroupsX;
    m_tileRows = NNEDI_WORKGROUP_DEFAULT.tileRows;
    m_predLocalX = NNEDI_WORKGROUP_DEFAULT.predLocalX;
    m_predLocalY = NNEDI_WORKGROUP_DEFAULT.predLocalY;
    m_frameBuf.clear();
}
