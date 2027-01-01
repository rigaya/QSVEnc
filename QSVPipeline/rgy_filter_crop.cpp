// -----------------------------------------------------------------------------------------
// QSVEnc/VCEEnc/rkmppenc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2019-2021 rigaya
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

#include <map>
#include <array>
#include <cstdint>
#include "rgy_filter_cl.h"

RGYOpenCLProgramAsync& RGYFilterCspCrop::requestRoundedCopy(const RGYFrameInfo& dst, const RGYFrameInfo& src, int outShift) {
    // 出口の丸め専用プログラムはこのフィルタで保持し、実行時にメモリ形式が変わった場合も作り直す。
    const auto options = m_cl->cspCopyOptions(dst, src) + strsprintf(" -D out_shift=%d", outShift);
    if (m_roundedCopyOptions != options) {
        m_roundedCopy.set(m_cl->buildResourceAsync(_T("RGY_FILTER_CL"), _T("EXE_DATA"), options.c_str()));
        m_roundedCopyOptions = options;
    }
    return m_roundedCopy;
}

RGYOpenCLProgram *RGYFilterCspCrop::getCopyProgram(const RGYFrameInfo& dst, const RGYFrameInfo& src, int outShift) {
    return outShift > 0 ? requestRoundedCopy(dst, src, outShift).get() : m_cl->getCspCopyProgram(dst, src);
}

RGY_ERR RGYFilterCspCrop::convertCspFromNV12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto pCropParam = std::dynamic_pointer_cast<RGYFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    static const auto supportedCspNV12 = make_array<RGY_CSP>(RGY_CSP_NV12, RGY_CSP_P010);
    if (pOutputFrame->csp == pInputFrame->csp
        && std::find(supportedCspNV12.begin(), supportedCspNV12.end(), pCropParam->frameOut.csp) != supportedCspNV12.end()) {
        auto err = m_cl->copyFrame(pOutputFrame, pInputFrame, &pCropParam->crop, queue, wait_events, event);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at copyFrame (convertCspFromNV12(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    }

    auto copyProgram = getCopyProgram(*pOutputFrame, *pInputFrame, pCropParam->outShift);
    if (!copyProgram) {
        AddMessage(RGY_LOG_ERROR, _T("failed to load RGY_FILTER_CL\n"));
        return RGY_ERR_OPENCL_CRUSH;
    }
    const auto isImageMemory = [](const RGY_MEM_TYPE memType) {
        return memType == RGY_MEM_TYPE_GPU_IMAGE || memType == RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED;
    };
    if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB) {
        auto planeDstR = getPlane(pOutputFrame, RGY_PLANE_R);
        auto planeDstG = getPlane(pOutputFrame, RGY_PLANE_G);
        auto planeDstB = getPlane(pOutputFrame, RGY_PLANE_B);
        auto planeSrcY = getPlane(pInputFrame, RGY_PLANE_Y);
        auto planeSrcC = getPlane(pInputFrame, RGY_PLANE_C);
        RGYWorkSize local(64, 4);
        RGYWorkSize global(pOutputFrame->width >> 1, pOutputFrame->height >> 1);
        auto err = copyProgram->kernel("kernel_crop_nv12_rgb").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstR.ptr[0], (cl_mem)planeDstG.ptr[0], (cl_mem)planeDstB.ptr[0],
            planeDstR.pitch[0], planeDstG.pitch[0], planeDstB.pitch[0], planeDstR.width, planeDstR.height,
            (cl_mem)planeSrcY.ptr[0], (cl_mem)planeSrcC.ptr[0],
            planeSrcY.pitch[0], planeSrcC.pitch[0], pInputFrame->width, pInputFrame->height, pCropParam->crop.e.left, pCropParam->crop.e.up,
            pCropParam->matrix, pCropParam->colorrange == RGY_COLORRANGE_FULL ? 1 : 0,
            pCropParam->chroma420Interpolate ? 1 : 0,
            interlaced(*pInputFrame) ? 1 : 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_nv12_rgb (convertCspFromNV12(RGB)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
        return RGY_ERR_NONE;
    }
    //Y
    auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeSrcY = getPlane(pInputFrame, RGY_PLANE_Y);
    if (pInputFrame->csp == RGY_CSP_NV12 && pOutputFrame->csp == RGY_CSP_YV12
        && pInputFrame->mem_type == RGY_MEM_TYPE_GPU && pOutputFrame->mem_type == RGY_MEM_TYPE_GPU) {
        auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
        auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
        auto planeSrcC = getPlane(pInputFrame, RGY_PLANE_C);
        const bool canFused8 = !isImageMemory(planeSrcY.mem_type) && !isImageMemory(planeSrcC.mem_type)
            && !isImageMemory(planeDstY.mem_type) && !isImageMemory(planeDstU.mem_type) && !isImageMemory(planeDstV.mem_type)
            && planeDstY.width == planeDstU.width * 2 && planeDstY.height == planeDstU.height * 2
            && planeDstU.width == planeDstV.width && planeDstU.height == planeDstV.height
            && (planeDstY.width & 15) == 0 && (planeDstY.height & 1) == 0
            && (pCropParam->crop.e.left & 15) == 0 && (pCropParam->crop.e.up & 1) == 0
            && planeDstU.pitch[0] == planeDstV.pitch[0]
            && ((planeDstY.pitch[0] | planeDstU.pitch[0] | planeSrcY.pitch[0] | planeSrcC.pitch[0]) & 15) == 0;
        if (canFused8) {
            const int widthY16 = planeDstY.width >> 4;
            RGYWorkSize local(16, 8);
            RGYWorkSize global(widthY16, planeDstY.height + planeDstU.height);
            auto err = copyProgram->kernel("kernel_crop_nv12_yv12_all").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstY.ptr[0], planeDstY.pitch[0],
                (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0], planeDstU.pitch[0],
                (cl_mem)planeSrcY.ptr[0], planeSrcY.pitch[0],
                (cl_mem)planeSrcC.ptr[0], planeSrcC.pitch[0],
                widthY16, planeDstY.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_nv12_yv12_all (convertCspFromNV12(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            }
            return err;
        }
    }
    RGY_ERR errY = RGY_ERR_NONE;
    if (pOutputFrame->csp == RGY_CSP_YUV444_F32) {
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeDstY.width, planeDstY.height);
        errY = copyProgram->kernel("kernel_crop_plane_to_yuv444_f32").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstY.ptr[0], planeDstY.pitch[0],
            (cl_mem)planeSrcY.ptr[0], planeSrcY.pitch[0], planeDstY.width, planeDstY.height,
            pCropParam->crop.e.left, pCropParam->crop.e.up);
    } else {
        errY = m_cl->copyPlane(&planeDstY, &planeSrcY, &pCropParam->crop, queue, wait_events, event);
    }
    if (errY != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("error at copyPlane(Y) (convertCspFromNV12(%s -> %s)): %s.\n"),
            RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(errY));
        return errY;
    }

    static const auto supportedCspYV12 = make_array<RGY_CSP>(RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16);
    static const auto supportedCspYUV444 = make_array<RGY_CSP>(RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16);
    if (std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pCropParam->frameOut.csp) != supportedCspYV12.end()) {
        //UV: nv12 -> yv12
        auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
        auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_C);
        //cl_image_format val;
        //clGetImageInfo((cl_mem)planeSrc.ptr[0], CL_IMAGE_FORMAT, sizeof(val), &val, nullptr);
        RGYWorkSize local(32, 8);
        const bool vectorStore = !isImageMemory(planeSrc.mem_type)
            && !isImageMemory(planeDstU.mem_type) && !isImageMemory(planeDstV.mem_type);
        RGYWorkSize global(vectorStore ? (planeDstU.width + 3) / 4 : planeDstU.width, planeDstU.height);
        auto err = copyProgram->kernel("kernel_crop_nv12_yv12").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0], planeDstU.pitch[0], planeDstV.pitch[0], (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeDstU.width, planeDstU.height,
            pCropParam->crop.e.left, pCropParam->crop.e.up);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_nv12_yv12 (convertCspFromNV12(UV)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else if (std::find(supportedCspNV12.begin(), supportedCspNV12.end(), pCropParam->frameOut.csp) != supportedCspNV12.end()) {
        auto planeDst = getPlane(pOutputFrame, RGY_PLANE_C);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_C);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeDst.width >> 1, planeDst.height);
        //LineOffset=0, LineStep=1 はフィールド分離を行わない通常のフレーム単位コピーを意味する(フィールド指定はcopyPlaneField経由でのみ使用)
        auto err = copyProgram->kernel("kernel_copy_plane_nv12").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDst.ptr[0], planeDst.pitch[0], 0, 1,
            (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], 0, 1, planeDst.width >> 1, planeDst.height,
            pCropParam->crop.e.left, pCropParam->crop.e.up);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromNV12(C)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else if (pCropParam->frameOut.csp == RGY_CSP_YUV444_F32) {
        auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
        auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_C);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeDstU.width, planeDstU.height);
        auto err = copyProgram->kernel("kernel_crop_nv12_yuv444_f32").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0], planeDstU.pitch[0], planeDstV.pitch[0], planeDstU.width, planeDstU.height,
            (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeSrc.width >> 1, planeSrc.height,
            pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_nv12_yuv444_f32 (convertCspFromNV12(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else if (std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pCropParam->frameOut.csp) != supportedCspYUV444.end()) {
        auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
        auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_C);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeSrc.width >> 1, planeSrc.height);
        auto err = copyProgram->kernel("kernel_crop_nv12_yuv444").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0], planeDstU.pitch[0], planeDstV.pitch[0], planeDstU.width, planeDstU.height,
            (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeSrc.width >> 1, planeSrc.height,
            pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromNV12(U)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterCspCrop::convertCspFromYV12(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto pCropParam = std::dynamic_pointer_cast<RGYFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    static const auto supportedCspYV12 = make_array<RGY_CSP>(RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16);
    if (pOutputFrame->csp == pInputFrame->csp
        && std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pCropParam->frameOut.csp) != supportedCspYV12.end()) {
        auto err = m_cl->copyFrame(pOutputFrame, pInputFrame, &pCropParam->crop, queue, wait_events, event);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at copyFrame (convertCspFromYV12(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    }

    auto copyProgram = getCopyProgram(*pOutputFrame, *pInputFrame, pCropParam->outShift);
    if (!copyProgram) {
        AddMessage(RGY_LOG_ERROR, _T("failed to load RGY_FILTER_CL\n"));
        return RGY_ERR_OPENCL_CRUSH;
    }
    if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB) {
        auto planeDstR = getPlane(pOutputFrame, RGY_PLANE_R);
        auto planeDstG = getPlane(pOutputFrame, RGY_PLANE_G);
        auto planeDstB = getPlane(pOutputFrame, RGY_PLANE_B);
        auto planeSrcY = getPlane(pInputFrame, RGY_PLANE_Y);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        RGYWorkSize local(64, 4);
        RGYWorkSize global(pOutputFrame->width >> 1, pOutputFrame->height >> 1);
        auto err = copyProgram->kernel("kernel_crop_yv12_rgb").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstR.ptr[0], (cl_mem)planeDstG.ptr[0], (cl_mem)planeDstB.ptr[0],
            planeDstR.pitch[0], planeDstG.pitch[0], planeDstB.pitch[0], planeDstR.width, planeDstR.height,
            (cl_mem)planeSrcY.ptr[0], (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0],
            planeSrcY.pitch[0], planeSrcU.pitch[0], planeSrcV.pitch[0], planeSrcY.width, planeSrcY.height, pCropParam->crop.e.left, pCropParam->crop.e.up,
            pCropParam->matrix, pCropParam->colorrange == RGY_COLORRANGE_FULL ? 1 : 0,
            pCropParam->chroma420Interpolate ? 1 : 0,
            interlaced(*pInputFrame) ? 1 : 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_yv12_rgb (convertCspFromYV12(RGB)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
        return RGY_ERR_NONE;
    }
    static const auto supportedCspAYUV444 = make_array<RGY_CSP>(RGY_CSP_VUYA, RGY_CSP_VUYA_16);
    if (std::find(supportedCspAYUV444.begin(), supportedCspAYUV444.end(), pCropParam->frameOut.csp) != supportedCspAYUV444.end()) {
        auto planeSrcY = getPlane(pInputFrame, RGY_PLANE_Y);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeSrcU.width, planeSrcU.height);
        auto err = copyProgram->kernel("kernel_crop_yv12_ayuv").config(queue, local, global, wait_events, event).launch(
            (cl_mem)pOutputFrame->ptr[0],
            pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
            (cl_mem)planeSrcY.ptr[0], (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0],
            planeSrcY.pitch[0], planeSrcU.pitch[0], planeSrcV.pitch[0], pInputFrame->width, pInputFrame->height,
            pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromYV12(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
        return RGY_ERR_NONE;
    }
    //Y
    if (pInputFrame->csp == RGY_CSP_YV12 && pOutputFrame->csp == RGY_CSP_NV12
        && pInputFrame->mem_type == RGY_MEM_TYPE_GPU) {
        auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
        auto planeDstC = getPlane(pOutputFrame, RGY_PLANE_C);
        auto planeSrcY = getPlane(pInputFrame, RGY_PLANE_Y);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        const auto isImgMem = [](const RGY_MEM_TYPE memType) {
            return memType == RGY_MEM_TYPE_GPU_IMAGE || memType == RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED;
        };
        if (pOutputFrame->mem_type == RGY_MEM_TYPE_GPU) {
            const bool canFused8 = !isImgMem(planeDstY.mem_type) && !isImgMem(planeDstC.mem_type)
                && !isImgMem(planeSrcY.mem_type) && !isImgMem(planeSrcU.mem_type) && !isImgMem(planeSrcV.mem_type)
                && planeDstY.width == planeSrcU.width * 2 && planeDstY.height == planeSrcU.height * 2
                && planeSrcU.width == planeSrcV.width && planeSrcU.height == planeSrcV.height
                && (planeDstY.width & 15) == 0 && (planeDstY.height & 1) == 0
                && (pCropParam->crop.e.left & 15) == 0 && (pCropParam->crop.e.up & 1) == 0
                && planeSrcU.pitch[0] == planeSrcV.pitch[0]
                && ((planeDstY.pitch[0] | planeDstC.pitch[0] | planeSrcY.pitch[0] | planeSrcU.pitch[0]) & 15) == 0;
            if (canFused8) {
                const int widthY16 = planeDstY.width >> 4;
                RGYWorkSize local(16, 8);
                RGYWorkSize global(widthY16, planeDstY.height + planeSrcU.height);
                auto err = copyProgram->kernel("kernel_crop_yv12_nv12_all").config(queue, local, global, wait_events, event).launch(
                    (cl_mem)planeDstY.ptr[0], planeDstY.pitch[0],
                    (cl_mem)planeDstC.ptr[0], planeDstC.pitch[0],
                    (cl_mem)planeSrcY.ptr[0], planeSrcY.pitch[0],
                    (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0], planeSrcU.pitch[0],
                    widthY16, planeDstY.height,
                    pCropParam->crop.e.left, pCropParam->crop.e.up);
                if (err != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_yv12_nv12_all (convertCspFromYV12(%s -> %s)): %s.\n"),
                        RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                }
                return err;
            }
        } else if (isImgMem(pOutputFrame->mem_type) && pCropParam->outShift == 0) {
            const bool canFused8Img = isImgMem(planeDstY.mem_type) && isImgMem(planeDstC.mem_type)
                && !isImgMem(planeSrcY.mem_type) && !isImgMem(planeSrcU.mem_type) && !isImgMem(planeSrcV.mem_type)
                && planeDstY.width == planeSrcU.width * 2 && planeDstY.height == planeSrcU.height * 2
                && planeSrcU.width == planeSrcV.width && planeSrcU.height == planeSrcV.height
                && (planeDstY.width & 3) == 0 && (planeDstY.height & 1) == 0
                && (pCropParam->crop.e.left & 3) == 0 && (pCropParam->crop.e.up & 1) == 0
                && planeSrcU.pitch[0] == planeSrcV.pitch[0]
                && (planeSrcY.pitch[0] & 3) == 0 && (planeSrcU.pitch[0] & 1) == 0;
            if (canFused8Img) {
                RGYWorkSize local(32, 8);
                RGYWorkSize global(planeDstY.width, planeDstY.height + divCeil(planeSrcU.height, 2));
                auto err = copyProgram->kernel("kernel_crop_yv12_nv12_all_img").config(queue, local, global, wait_events, event).launch(
                    (cl_mem)planeDstY.ptr[0],
                    (cl_mem)planeDstC.ptr[0],
                    (cl_mem)planeSrcY.ptr[0], planeSrcY.pitch[0],
                    (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0], planeSrcU.pitch[0],
                    planeDstY.width, planeDstY.height,
                    pCropParam->crop.e.left, pCropParam->crop.e.up);
                if (err != RGY_ERR_NONE) {
                    AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_yv12_nv12_all_img (convertCspFromYV12(%s -> %s)): %s.\n"),
                        RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                }
                return err;
            }
        }
    }
    if (pOutputFrame->csp == pInputFrame->csp
        || (pOutputFrame->csp != RGY_CSP_YUV444_F32
            && pInputFrame->mem_type == RGY_MEM_TYPE_GPU
            && pOutputFrame->mem_type == RGY_MEM_TYPE_GPU
            && RGY_CSP_BIT_DEPTH[pOutputFrame->csp] == RGY_CSP_BIT_DEPTH[pInputFrame->csp])) {
        auto planeDst = getPlane(pOutputFrame, RGY_PLANE_Y);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_Y);
        auto err = m_cl->copyPlane(&planeDst, &planeSrc, &pCropParam->crop, queue, wait_events);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at copyPlane(Y) (convertCspFromYV12(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else if (pOutputFrame->csp == RGY_CSP_YUV444_F32) {
        auto planeDst = getPlane(pOutputFrame, RGY_PLANE_Y);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_Y);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeDst.width, planeDst.height);
        auto err = copyProgram->kernel("kernel_crop_plane_to_yuv444_f32").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDst.ptr[0], planeDst.pitch[0],
            (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeDst.width, planeDst.height,
            pCropParam->crop.e.left, pCropParam->crop.e.up);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_plane_to_yuv444_f32 (convertCspFromYV12(Y)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else {
        auto planeDst = getPlane(pOutputFrame, RGY_PLANE_Y);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_Y);
        // normalized GPU imageへのwrite_imagefはtile形状への依存が強く、B580では16x16が32x8比で26.7%高速。
        const bool dstImage = planeDst.mem_type == RGY_MEM_TYPE_GPU_IMAGE || planeDst.mem_type == RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED;
        RGYWorkSize local = dstImage ? RGYWorkSize(16, 16) : RGYWorkSize(32, 8);
        RGYWorkSize global(planeDst.width, planeDst.height);
        //末尾の1はLineStep=1、すなわちフィールド分離を行わない通常のフレーム単位コピー(フィールド指定はcopyPlaneField経由でのみ使用)
        auto err = copyProgram->kernel("kernel_copy_plane").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDst.ptr[0], planeDst.pitch[0], 0, 0, 1,
            (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], pCropParam->crop.e.left, pCropParam->crop.e.up, 1,
            planeDst.width, planeDst.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromYV12(Y)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    }
    static const auto supportedCspNV12 = make_array<RGY_CSP>(RGY_CSP_NV12, RGY_CSP_P010);
    static const auto supportedCspYUV444 = make_array<RGY_CSP>(RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16);
    if (std::find(supportedCspNV12.begin(), supportedCspNV12.end(), pCropParam->frameOut.csp) != supportedCspNV12.end()) {
        //UV: yv12 -> nv12
        auto planeDstC = getPlane(pOutputFrame, RGY_PLANE_C);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        //cl_image_format val;
        //clGetImageInfo((cl_mem)planeDstC.ptr[0], CL_IMAGE_FORMAT, sizeof(val), &val, nullptr);
        RGYWorkSize local(32, 8);
        const auto isImageMemory = [](const RGY_MEM_TYPE memType) {
            return memType == RGY_MEM_TYPE_GPU_IMAGE || memType == RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED;
        };
        const bool vectorStore = !isImageMemory(planeDstC.mem_type)
            && !isImageMemory(planeSrcU.mem_type) && !isImageMemory(planeSrcV.mem_type);
        // 起動範囲とカーネルの境界判定は出力側の色差サイズ(crop後)を使う。
        // 入力側のサイズを渡すと、cropした分だけ出力の行幅と高さを超えて書き込む。
        const int uvWidth = planeDstC.width >> 1;
        const int uvHeight = planeDstC.height;
        RGYWorkSize global(vectorStore ? (uvWidth + 3) / 4 : uvWidth, uvHeight);
        auto err = copyProgram->kernel("kernel_crop_yv12_nv12").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstC.ptr[0], planeDstC.pitch[0],
            (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0], planeSrcU.pitch[0], planeSrcV.pitch[0], uvWidth, uvHeight,
            pCropParam->crop.e.left, pCropParam->crop.e.up);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_nv12_yv12 (convertCspFromYV12(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else if (std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pCropParam->frameOut.csp) != supportedCspYV12.end()) {
        for (int i = 1; i < 3; i++) {
            auto planeDst = getPlane(pOutputFrame, (RGY_PLANE)i);
            auto planeSrc = getPlane(pInputFrame, (RGY_PLANE)i);
            RGYWorkSize local(32, 8);
            RGYWorkSize global(planeDst.width, planeDst.height);
            auto err = copyProgram->kernel("kernel_copy_plane").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDst.ptr[0], planeDst.pitch[0], 0, 0, 1,
                (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], pCropParam->crop.e.left >> 1, pCropParam->crop.e.up >> 1, 1,
                planeDst.width, planeDst.height);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromYV12(U)(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        }
    } else if (pCropParam->frameOut.csp == RGY_CSP_YUV444_F32) {
        for (int i = 1; i < 3; i++) {
            auto planeDst = getPlane(pOutputFrame, (RGY_PLANE)i);
            auto planeSrc = getPlane(pInputFrame, (RGY_PLANE)i);
            RGYWorkSize local(32, 8);
            RGYWorkSize global(planeDst.width, planeDst.height);
            auto err = copyProgram->kernel("kernel_crop_c_yv12_yuv444_f32").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDst.ptr[0], planeDst.pitch[0], planeDst.width, planeDst.height,
                (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeSrc.width, planeSrc.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_c_yv12_yuv444_f32 (convertCspFromYV12(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        }
    } else if (std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pCropParam->frameOut.csp) != supportedCspYUV444.end()) {
        for (int i = 1; i < 3; i++) {
            auto planeDst = getPlane(pOutputFrame, (RGY_PLANE)i);
            auto planeSrc = getPlane(pInputFrame, (RGY_PLANE)i);
            RGYWorkSize local(32, 8);
            RGYWorkSize global(planeSrc.width, planeSrc.height);
            auto err = copyProgram->kernel("kernel_crop_c_yv12_yuv444").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDst.ptr[0], planeDst.pitch[0], planeDst.width, planeDst.height,
                (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeSrc.width, planeSrc.height, pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromYV12(U)(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        }
    } else {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterCspCrop::convertCspFromYUV444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto pCropParam = std::dynamic_pointer_cast<RGYFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    static const auto supportedCspYUV444 = make_array<RGY_CSP>(RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16, RGY_CSP_YUV444_F32);
    if (pOutputFrame->csp == pInputFrame->csp
        && std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pCropParam->frameOut.csp) != supportedCspYUV444.end()) {
        auto err = m_cl->copyFrame(pOutputFrame, pInputFrame, &pCropParam->crop, queue, wait_events, event);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at copyFrame (convertCspFromYUV444(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    }

    auto copyProgram = getCopyProgram(*pOutputFrame, *pInputFrame, pCropParam->outShift);
    if (!copyProgram) {
        AddMessage(RGY_LOG_ERROR, _T("failed to load RGY_FILTER_CL\n"));
        return RGY_ERR_OPENCL_CRUSH;
    }
    if (pInputFrame->csp == RGY_CSP_YUV444_F32
        && (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB
            || RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB_PACKED
            || pOutputFrame->csp == RGY_CSP_VUYA || pOutputFrame->csp == RGY_CSP_VUYA_16)) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB) {
        auto planeDstR = getPlane(pOutputFrame, RGY_PLANE_R);
        auto planeDstG = getPlane(pOutputFrame, RGY_PLANE_G);
        auto planeDstB = getPlane(pOutputFrame, RGY_PLANE_B);
        auto planeSrcY = getPlane(pInputFrame, RGY_PLANE_Y);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        RGYWorkSize local(64, 4);
        RGYWorkSize global(pOutputFrame->width, pOutputFrame->height);
        auto err = copyProgram->kernel("kernel_crop_yuv444_rgb").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstR.ptr[0], (cl_mem)planeDstG.ptr[0], (cl_mem)planeDstB.ptr[0],
            planeDstR.pitch[0], planeDstG.pitch[0], planeDstB.pitch[0], planeDstR.width, planeDstR.height,
            (cl_mem)planeSrcY.ptr[0], (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0],
            planeSrcY.pitch[0], planeSrcU.pitch[0], planeSrcV.pitch[0], planeSrcY.width, planeSrcY.height, pCropParam->crop.e.left, pCropParam->crop.e.up,
            pCropParam->matrix);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_yuv444_rgb (convertCspFromYUV444(RGB)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
        return RGY_ERR_NONE;
    }
    if (pOutputFrame->csp == RGY_CSP_Y410 || pOutputFrame->csp == RGY_CSP_Y416) {
        if (pOutputFrame->mem_type != RGY_MEM_TYPE_GPU) {
            AddMessage(RGY_LOG_ERROR, _T("packed YUV444 output requires an OpenCL buffer: %s.\n"), RGY_CSP_NAMES[pOutputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        auto planeSrcY = getPlane(pInputFrame, RGY_PLANE_Y);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        const char *kernelName = (pOutputFrame->csp == RGY_CSP_Y410)
            ? "kernel_crop_yuv444_y410"
            : "kernel_crop_yuv444_y416";
        RGYWorkSize local(32, 8);
        RGYWorkSize global(pOutputFrame->width, pOutputFrame->height);
        auto err = copyProgram->kernel(kernelName).config(queue, local, global, wait_events, event).launch(
            (cl_mem)pOutputFrame->ptr[0],
            pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
            (cl_mem)planeSrcY.ptr[0], (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0],
            planeSrcY.pitch[0], planeSrcU.pitch[0], planeSrcV.pitch[0], pInputFrame->width, pInputFrame->height,
            pCropParam->crop.e.left, pCropParam->crop.e.up);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at %s (convertCspFromYUV444(%s -> %s)): %s.\n"),
                char_to_tstring(kernelName).c_str(), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
        return RGY_ERR_NONE;
    }
    static const auto supportedCspAYUV444 = make_array<RGY_CSP>(RGY_CSP_VUYA, RGY_CSP_VUYA_16);
    if (std::find(supportedCspAYUV444.begin(), supportedCspAYUV444.end(), pCropParam->frameOut.csp) != supportedCspAYUV444.end()) {
        auto planeSrcY = getPlane(pInputFrame, RGY_PLANE_Y);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(pOutputFrame->width, pOutputFrame->height);
        auto err = copyProgram->kernel("kernel_crop_yuv444_ayuv").config(queue, local, global, wait_events, event).launch(
            (cl_mem)pOutputFrame->ptr[0],
            pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
            (cl_mem)planeSrcY.ptr[0], (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0],
            planeSrcY.pitch[0], planeSrcU.pitch[0], planeSrcV.pitch[0], pInputFrame->width, pInputFrame->height,
            pCropParam->crop.e.left, pCropParam->crop.e.up);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromYUV444(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
        return RGY_ERR_NONE;
    }
    //Y
    if (pOutputFrame->csp == pInputFrame->csp) {
        auto planeDst = getPlane(pOutputFrame, RGY_PLANE_Y);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_Y);
        auto err = m_cl->copyPlane(&planeDst, &planeSrc, &pCropParam->crop, queue, wait_events);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at copyPlane(Y) (convertCspFromYUV444(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else if (pOutputFrame->csp == RGY_CSP_YUV444_F32 || pInputFrame->csp == RGY_CSP_YUV444_F32) {
        auto planeDst = getPlane(pOutputFrame, RGY_PLANE_Y);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_Y);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeDst.width, planeDst.height);
        auto err = (pOutputFrame->csp == RGY_CSP_YUV444_F32)
            ? copyProgram->kernel("kernel_crop_plane_to_yuv444_f32").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDst.ptr[0], planeDst.pitch[0],
                (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeDst.width, planeDst.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up)
            : copyProgram->kernel("kernel_crop_plane_from_yuv444_f32").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDst.ptr[0], planeDst.pitch[0],
                (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeDst.width, planeDst.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at YUV444 float conversion (convertCspFromYUV444(Y)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else {
        auto planeDst = getPlane(pOutputFrame, RGY_PLANE_Y);
        auto planeSrc = getPlane(pInputFrame, RGY_PLANE_Y);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeDst.width, planeDst.height);
        auto err = copyProgram->kernel("kernel_copy_plane").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDst.ptr[0], planeDst.pitch[0], 0, 0, 1,
            (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], pCropParam->crop.e.left, pCropParam->crop.e.up, 1,
            planeDst.width, planeDst.height);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromYUV444(Y)(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    }

    static const auto supportedCspNV12 = make_array<RGY_CSP>(RGY_CSP_NV12, RGY_CSP_P010);
    static const auto supportedCspYV12 = make_array<RGY_CSP>(RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16);
    if (std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pCropParam->frameOut.csp) != supportedCspYUV444.end()) {
        for (int i = 1; i < 3; i++) {
            auto planeDst = getPlane(pOutputFrame, (RGY_PLANE)i);
            auto planeSrc = getPlane(pInputFrame, (RGY_PLANE)i);
            RGYWorkSize local(32, 8);
            RGYWorkSize global(planeDst.width, planeDst.height);
            auto err = (pOutputFrame->csp == RGY_CSP_YUV444_F32)
                ? copyProgram->kernel("kernel_crop_plane_to_yuv444_f32").config(queue, local, global, wait_events, event).launch(
                    (cl_mem)planeDst.ptr[0], planeDst.pitch[0],
                    (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeDst.width, planeDst.height,
                    pCropParam->crop.e.left, pCropParam->crop.e.up)
                : (pInputFrame->csp == RGY_CSP_YUV444_F32)
                    ? copyProgram->kernel("kernel_crop_plane_from_yuv444_f32").config(queue, local, global, wait_events, event).launch(
                        (cl_mem)planeDst.ptr[0], planeDst.pitch[0],
                        (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeDst.width, planeDst.height,
                        pCropParam->crop.e.left, pCropParam->crop.e.up)
                    : copyProgram->kernel("kernel_copy_plane").config(queue, local, global, wait_events, event).launch(
                        (cl_mem)planeDst.ptr[0], planeDst.pitch[0], 0, 0, 1,
                        (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], pCropParam->crop.e.left, pCropParam->crop.e.up, 1,
                        planeDst.width, planeDst.height);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromYUV444(U)(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        }
    } else if (std::find(supportedCspNV12.begin(), supportedCspNV12.end(), pCropParam->frameOut.csp) != supportedCspNV12.end()) {
        //UV: yuv444 -> nv12
        auto planeDstC = getPlane(pOutputFrame, RGY_PLANE_C);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeDstC.width >> 1, planeDstC.height);
        auto err = (pInputFrame->csp == RGY_CSP_YUV444_F32)
            ? copyProgram->kernel("kernel_crop_c_yuv444_f32_nv12").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstC.ptr[0], planeDstC.pitch[0], planeDstC.width >> 1, planeDstC.height,
                (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0], planeSrcU.pitch[0], planeSrcV.pitch[0],
                pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0)
            : copyProgram->kernel("kernel_crop_c_yuv444_nv12").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstC.ptr[0], planeDstC.pitch[0], planeDstC.width >> 1, planeDstC.height,
                (cl_mem)planeSrcU.ptr[0], (cl_mem)planeSrcV.ptr[0], planeSrcU.pitch[0], planeSrcV.pitch[0], planeSrcU.width, planeSrcU.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_c_yuv444_nv12 (convertCspFromYUV444(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else if (std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pCropParam->frameOut.csp) != supportedCspYV12.end()) {
        auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
        auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
        auto planeSrcU = getPlane(pInputFrame, RGY_PLANE_U);
        auto planeSrcV = getPlane(pInputFrame, RGY_PLANE_V);
        for (int i = 1; i < 3; i++) {
            auto planeDst = getPlane(pOutputFrame, (RGY_PLANE)i);
            auto planeSrc = getPlane(pInputFrame, (RGY_PLANE)i);
            RGYWorkSize local(32, 8);
            RGYWorkSize global(planeDst.width, planeDst.height);
            auto err = (pInputFrame->csp == RGY_CSP_YUV444_F32)
                ? copyProgram->kernel("kernel_crop_c_yuv444_f32_yv12").config(queue, local, global, wait_events, event).launch(
                    (cl_mem)planeDst.ptr[0], planeDst.pitch[0], planeDst.width, planeDst.height,
                    (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0)
                : copyProgram->kernel("kernel_crop_c_yuv444_yv12").config(queue, local, global, wait_events, event).launch(
                    (cl_mem)planeDst.ptr[0], planeDst.pitch[0], planeDst.width, planeDst.height,
                    (cl_mem)planeSrc.ptr[0], planeSrc.pitch[0], planeSrc.width, planeSrc.height,
                    pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_copy_plane (convertCspFromYUV444(U)(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        }
    } else {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterCspCrop::convertCspFromAYUVPacked444(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto pCropParam = std::dynamic_pointer_cast<RGYFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    const bool packedHighBit = pInputFrame->csp == RGY_CSP_Y410 || pInputFrame->csp == RGY_CSP_Y416;
    if (packedHighBit && pInputFrame->mem_type != RGY_MEM_TYPE_GPU) {
        AddMessage(RGY_LOG_ERROR, _T("Y410/Y416 input conversion requires an OpenCL buffer.\n"));
        return RGY_ERR_UNSUPPORTED;
    }
    static const auto supportedCspAYUV444 = make_array<RGY_CSP>(RGY_CSP_VUYA, RGY_CSP_VUYA_16);
    if (pOutputFrame->csp == pInputFrame->csp
        && std::find(supportedCspAYUV444.begin(), supportedCspAYUV444.end(), pCropParam->frameOut.csp) != supportedCspAYUV444.end()) {
        auto err = m_cl->copyFrame(pOutputFrame, pInputFrame, &pCropParam->crop, queue, wait_events, event);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at copyFrame (convertCspFromAYUVPacked444(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    }

    auto copyProgram = getCopyProgram(*pOutputFrame, *pInputFrame, pCropParam->outShift);
    if (!copyProgram) {
        AddMessage(RGY_LOG_ERROR, _T("failed to load RGY_FILTER_CL\n"));
        return RGY_ERR_OPENCL_CRUSH;
    }
    static const auto supportedCspYUV444 = make_array<RGY_CSP>(RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16);
    static const auto supportedCspYV12 = make_array<RGY_CSP>(RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16);
    auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
    auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
    auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
    if (std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pCropParam->frameOut.csp) != supportedCspYUV444.end()) {
        RGYWorkSize local(32, 8);
        RGYWorkSize global(pInputFrame->width, pInputFrame->height);
        const char *kernelName = pInputFrame->csp == RGY_CSP_Y410 ? "kernel_crop_y410_yuv444"
            : pInputFrame->csp == RGY_CSP_Y416 ? "kernel_crop_y416_yuv444" : "kernel_crop_ayuv_yuv444";
        auto err = copyProgram->kernel(kernelName).config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstY.ptr[0], (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0],
            planeDstY.pitch[0], planeDstU.pitch[0], planeDstV.pitch[0], planeDstY.width, planeDstY.height,
            (cl_mem)pInputFrame->ptr[0], pInputFrame->pitch[0], pInputFrame->width, pInputFrame->height,
            pCropParam->crop.e.left, pCropParam->crop.e.up);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at packed YUV444 conversion (convertCspFromAYUVPacked444(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else if (!packedHighBit && std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pCropParam->frameOut.csp) != supportedCspYV12.end()) {
        RGYWorkSize local(32, 8);
        RGYWorkSize global(planeDstU.width, planeDstU.height);
        auto err = copyProgram->kernel("kernel_crop_ayuv_yv12").config(queue, local, global, wait_events, event).launch(
            (cl_mem)planeDstY.ptr[0], (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0],
            planeDstY.pitch[0], planeDstU.pitch[0], planeDstV.pitch[0], planeDstY.width, planeDstY.height,
            (cl_mem)pInputFrame->ptr[0], pInputFrame->pitch[0], pInputFrame->width, pInputFrame->height,
            pCropParam->crop.e.left, pCropParam->crop.e.up,
            interlaced(*pInputFrame) ? 1 : 0);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_ayuv_yv12 (convertCspFromAYUVPacked444(%s -> %s)): %s.\n"),
                RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
            return err;
        }
    } else {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
        return RGY_ERR_UNSUPPORTED;
    }
    return RGY_ERR_NONE;
}

RGY_ERR RGYFilterCspCrop::convertCspFromRGB(RGYFrameInfo *pOutputFrame, const RGYFrameInfo *pInputFrame, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    auto pCropParam = std::dynamic_pointer_cast<RGYFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    if (RGY_CSP_CHROMA_FORMAT[pInputFrame->csp] != RGY_CHROMAFMT_RGB_PACKED
        && RGY_CSP_CHROMA_FORMAT[pInputFrame->csp] != RGY_CHROMAFMT_RGB) {
        AddMessage(RGY_LOG_ERROR, _T("Conversion from %s not supported.\n"), RGY_CSP_NAMES[pInputFrame->csp]);
        return RGY_ERR_INVALID_PARAM;
    }

    auto copyProgram = getCopyProgram(*pOutputFrame, *pInputFrame, pCropParam->outShift);
    if (!copyProgram) {
        AddMessage(RGY_LOG_ERROR, _T("failed to load RGY_FILTER_CL\n"));
        return RGY_ERR_OPENCL_CRUSH;
    }
    static const auto supportedCspYUV444 = make_array<RGY_CSP>(RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16);
    static const auto supportedCspYV12 = make_array<RGY_CSP>(RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16);
    static const auto supportedCspNV12 = make_array<RGY_CSP>(RGY_CSP_NV12, RGY_CSP_P010);
    if (RGY_CSP_CHROMA_FORMAT[pInputFrame->csp] == RGY_CHROMAFMT_RGB_PACKED) {
        auto inputRGBOrder = rgb_order_str(RGY_CSP_RGB_ORDER[pInputFrame->csp], false);
        if (!inputRGBOrder) {
            AddMessage(RGY_LOG_ERROR, _T("unsupported rgb order: %s.\n"), RGY_CSP_NAMES[pInputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
        if (std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pCropParam->frameOut.csp) != supportedCspYUV444.end()) {
            auto kernelName = tstring(_T("kernel_crop_")) + inputRGBOrder + _T("32_yuv444");
            auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
            auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
            auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
            RGYWorkSize local(32, 8);
            RGYWorkSize global(pInputFrame->width, pInputFrame->height);
            auto err = copyProgram->kernel(tchar_to_string(kernelName).c_str()).config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstY.ptr[0], (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0],
                planeDstY.pitch[0], planeDstU.pitch[0], planeDstV.pitch[0], planeDstY.width, planeDstY.height,
                (cl_mem)pInputFrame->ptr[0], pInputFrame->pitch[0],
                pInputFrame->width, pInputFrame->height,
                pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->matrix);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at %s (convertCspFromRGB(%s -> %s)): %s.\n"),
                    kernelName.c_str(), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        } else if (std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pCropParam->frameOut.csp) != supportedCspYV12.end()) {
            auto kernelName = tstring(_T("kernel_crop_")) + inputRGBOrder + _T("32_yv12");
            auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
            auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
            auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
            RGYWorkSize local(32, 8);
            RGYWorkSize global(planeDstY.width >> 1, planeDstY.height >> 1);
            auto err = copyProgram->kernel(tchar_to_string(kernelName).c_str()).config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstY.ptr[0], (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0],
                planeDstY.pitch[0], planeDstU.pitch[0], planeDstV.pitch[0],
                planeDstY.width, planeDstY.height,
                (cl_mem)pInputFrame->ptr[0], pInputFrame->pitch[0],
                pInputFrame->width, pInputFrame->height,
                pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->matrix,
                interlaced(*pInputFrame) ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at %s (convertCspFromRGB(%s -> %s)): %s.\n"),
                    kernelName.c_str(), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        } else if (std::find(supportedCspNV12.begin(), supportedCspNV12.end(), pCropParam->frameOut.csp) != supportedCspNV12.end()) {
            auto kernelName = tstring(_T("kernel_crop_")) + inputRGBOrder + _T("32_nv12");
            auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
            auto planeDstC = getPlane(pOutputFrame, RGY_PLANE_C);
            RGYWorkSize local(32, 8);
            RGYWorkSize global(planeDstY.width >> 1, planeDstY.height >> 1);
            auto err = copyProgram->kernel(tchar_to_string(kernelName).c_str()).config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstY.ptr[0], (cl_mem)planeDstC.ptr[0],
                planeDstY.pitch[0], planeDstC.pitch[0], planeDstY.width, planeDstY.height,
                (cl_mem)pInputFrame->ptr[0], pInputFrame->pitch[0],
                pInputFrame->width, pInputFrame->height,
                pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->matrix,
                interlaced(*pInputFrame) ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at %s (convertCspFromRGB(%s -> %s)): %s.\n"),
                    kernelName.c_str(), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        } else if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB) {
            auto kernelName = tstring(_T("kernel_crop_")) + inputRGBOrder + _T("32_rgb");
            auto planeDstR = getPlane(pOutputFrame, RGY_PLANE_R);
            auto planeDstG = getPlane(pOutputFrame, RGY_PLANE_G);
            auto planeDstB = getPlane(pOutputFrame, RGY_PLANE_B);
            auto planeDstA = getPlane(pOutputFrame, RGY_PLANE_A);
            // 4バイトのpacked入力からアルファ面を持つ出力へは、4バイト目をアルファとして書き出す。
            // 書かない場合もカーネル引数は必要なので、参照されないR面を代わりに渡す。
            const bool writeAlpha = planeDstA.ptr[0] != nullptr;
            if (!writeAlpha) planeDstA = planeDstR;
            RGYWorkSize local(32, 8);
            RGYWorkSize global(planeDstR.width, planeDstR.height);
            auto err = copyProgram->kernel(tchar_to_string(kernelName).c_str()).config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstR.ptr[0], (cl_mem)planeDstG.ptr[0], (cl_mem)planeDstB.ptr[0],
                planeDstR.pitch[0], planeDstG.pitch[0], planeDstB.pitch[0], planeDstR.width, planeDstR.height,
                (cl_mem)pInputFrame->ptr[0], pInputFrame->pitch[0],
                pInputFrame->width, pInputFrame->height,
                pCropParam->crop.e.left, pCropParam->crop.e.up,
                (cl_mem)planeDstA.ptr[0], planeDstA.pitch[0], writeAlpha ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at %s (convertCspFromRGB(%s -> %s)): %s.\n"),
                    kernelName.c_str(), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        } else {
            AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
    } else { //RGY_CSP_CHROMA_FORMAT[pInputFrame->csp] == RGY_CHROMAFMT_RGB
        if (std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pCropParam->frameOut.csp) != supportedCspYUV444.end()) {
            auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
            auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
            auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
            auto planeSrcR = getPlane(pInputFrame, RGY_PLANE_R);
            auto planeSrcG = getPlane(pInputFrame, RGY_PLANE_G);
            auto planeSrcB = getPlane(pInputFrame, RGY_PLANE_B);
            RGYWorkSize local(64, 4);
            RGYWorkSize global(pInputFrame->width, pInputFrame->height);
            auto err = copyProgram->kernel("kernel_crop_rgb_yuv444").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstY.ptr[0], (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0],
                planeDstY.pitch[0], planeDstU.pitch[0], planeDstV.pitch[0], planeDstY.width, planeDstY.height,
                (cl_mem)planeSrcR.ptr[0], (cl_mem)planeSrcG.ptr[0], (cl_mem)planeSrcB.ptr[0],
                planeSrcR.pitch[0], planeSrcG.pitch[0], planeSrcB.pitch[0], planeSrcR.width, planeSrcR.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->matrix);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_rgb_yuv444 (convertCspFromRGB(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        } else if (std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pCropParam->frameOut.csp) != supportedCspYV12.end()) {
            auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
            auto planeDstU = getPlane(pOutputFrame, RGY_PLANE_U);
            auto planeDstV = getPlane(pOutputFrame, RGY_PLANE_V);
            auto planeSrcR = getPlane(pInputFrame, RGY_PLANE_R);
            auto planeSrcG = getPlane(pInputFrame, RGY_PLANE_G);
            auto planeSrcB = getPlane(pInputFrame, RGY_PLANE_B);
            RGYWorkSize local(64, 4);
            RGYWorkSize global(planeDstY.width >> 1, planeDstY.height >> 1);
            auto err = copyProgram->kernel("kernel_crop_rgb_yv12").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstY.ptr[0], (cl_mem)planeDstU.ptr[0], (cl_mem)planeDstV.ptr[0],
                planeDstY.pitch[0], planeDstU.pitch[0], planeDstV.pitch[0],
                planeDstY.width, planeDstY.height,
                (cl_mem)planeSrcR.ptr[0], (cl_mem)planeSrcG.ptr[0], (cl_mem)planeSrcB.ptr[0],
                planeSrcR.pitch[0], planeSrcG.pitch[0], planeSrcB.pitch[0], planeSrcR.width, planeSrcR.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->matrix,
                pCropParam->colorrange == RGY_COLORRANGE_FULL ? 1 : 0,
                interlaced(*pInputFrame) ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_rgb_yv12 (convertCspFromRGB(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        } else if (std::find(supportedCspNV12.begin(), supportedCspNV12.end(), pCropParam->frameOut.csp) != supportedCspNV12.end()) {
            auto planeDstY = getPlane(pOutputFrame, RGY_PLANE_Y);
            auto planeDstC = getPlane(pOutputFrame, RGY_PLANE_C);
            auto planeSrcR = getPlane(pInputFrame, RGY_PLANE_R);
            auto planeSrcG = getPlane(pInputFrame, RGY_PLANE_G);
            auto planeSrcB = getPlane(pInputFrame, RGY_PLANE_B);
            RGYWorkSize local(64, 4);
            RGYWorkSize global(planeDstY.width >> 1, planeDstY.height >> 1);
            auto err = copyProgram->kernel("kernel_crop_rgb_nv12").config(queue, local, global, wait_events, event).launch(
                (cl_mem)planeDstY.ptr[0], (cl_mem)planeDstC.ptr[0],
                planeDstY.pitch[0], planeDstC.pitch[0], planeDstY.width, planeDstY.height,
                (cl_mem)planeSrcR.ptr[0], (cl_mem)planeSrcG.ptr[0], (cl_mem)planeSrcB.ptr[0],
                planeSrcR.pitch[0], planeSrcG.pitch[0], planeSrcB.pitch[0], planeSrcR.width, planeSrcR.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->matrix,
                pCropParam->colorrange == RGY_COLORRANGE_FULL ? 1 : 0,
                interlaced(*pInputFrame) ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at kernel_crop_rgb_nv12 (convertCspFromRGB(%s -> %s)): %s.\n"),
                    RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        } else if (RGY_CSP_CHROMA_FORMAT[pOutputFrame->csp] == RGY_CHROMAFMT_RGB_PACKED) {
            auto outputRGBOrder = rgb_order_str(RGY_CSP_RGB_ORDER[pOutputFrame->csp], false);
            auto kernelName = tstring(_T("kernel_crop_rgb_")) + outputRGBOrder + _T("32");
            auto planeSrcR = getPlane(pInputFrame, RGY_PLANE_R);
            auto planeSrcG = getPlane(pInputFrame, RGY_PLANE_G);
            auto planeSrcB = getPlane(pInputFrame, RGY_PLANE_B);
            auto planeSrcA = getPlane(pInputFrame, RGY_PLANE_A);
            // 入力にアルファ面があれば4バイト目に書き出す。
            // 使わない場合もカーネル引数は必要なので、参照されないR面を代わりに渡す。
            const bool hasAlpha = planeSrcA.ptr[0] != nullptr;
            if (!hasAlpha) planeSrcA = planeSrcR;
            RGYWorkSize local(64, 4);
            RGYWorkSize global(pOutputFrame->width, pOutputFrame->height);
            auto err = copyProgram->kernel(tchar_to_string(kernelName).c_str()).config(queue, local, global, wait_events, event).launch(
                (cl_mem)pOutputFrame->ptr[0], pOutputFrame->pitch[0], pOutputFrame->width, pOutputFrame->height,
                (cl_mem)planeSrcR.ptr[0], (cl_mem)planeSrcG.ptr[0], (cl_mem)planeSrcB.ptr[0],
                planeSrcR.pitch[0], planeSrcG.pitch[0], planeSrcB.pitch[0], planeSrcR.width, planeSrcR.height,
                pCropParam->crop.e.left, pCropParam->crop.e.up,
                (cl_mem)planeSrcA.ptr[0], planeSrcA.pitch[0], hasAlpha ? 1 : 0);
            if (err != RGY_ERR_NONE) {
                AddMessage(RGY_LOG_ERROR, _T("error at %s (convertCspFromRGB(%s -> %s)): %s.\n"),
                    kernelName.c_str(), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp], get_err_mes(err));
                return err;
            }
        } else {
            AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[pInputFrame->csp], RGY_CSP_NAMES[pOutputFrame->csp]);
            return RGY_ERR_UNSUPPORTED;
        }
    }
    return RGY_ERR_NONE;
}


RGYFilterCspCrop::RGYFilterCspCrop(shared_ptr<RGYOpenCLContext> context) : RGYFilter(context) {
    m_name = _T("copy/cspconv/crop");
}

RGYFilterCspCrop::~RGYFilterCspCrop() {
    close();
}

static std::pair<int, int> cropAlignMaskFromCsp(const RGY_CSP csp) {
    switch (RGY_CSP_CHROMA_FORMAT[csp]) {
    case RGY_CHROMAFMT_YUV420: return std::make_pair(1, 1);
    case RGY_CHROMAFMT_YUV422: return std::make_pair(1, 0);
    default:                   return std::make_pair(0, 0);
    }
}

static bool cropAlignedToCsp(const sInputCrop& crop, const RGY_CSP csp) {
    const auto mask = cropAlignMaskFromCsp(csp);
    return (crop.e.left & mask.first) == 0 && (crop.e.right & mask.first) == 0
        && (crop.e.up & mask.second) == 0 && (crop.e.bottom & mask.second) == 0;
}

static bool sizeAlignedToCsp(const int width, const int height, const RGY_CSP csp) {
    const auto mask = cropAlignMaskFromCsp(csp);
    return (width & mask.first) == 0 && (height & mask.second) == 0;
}

static bool cspCanUseYUV444IntermediateForCrop(const RGY_CSP csp) {
    if (rgy_csp_has_alpha(csp) || rgy_chromafmt_is_rgb(RGY_CSP_CHROMA_FORMAT[csp])) {
        return false;
    }
    return RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV420
        || RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV422
        || RGY_CSP_CHROMA_FORMAT[csp] == RGY_CHROMAFMT_YUV444;
}

static RGY_CSP yuv444IntermediateCspForCrop(const RGY_CSP csp) {
    return (RGY_CSP_BIT_DEPTH[csp] > 8) ? RGY_CSP_YUV444_16 : RGY_CSP_YUV444;
}

RGY_ERR RGYFilterCspCrop::init(shared_ptr<RGYFilterParam> pParam, shared_ptr<RGYLog> pPrintMes) {
    RGY_ERR sts = RGY_ERR_NONE;
    m_pLog = pPrintMes;
    m_cropChain.clear();
    auto pCropParam = std::dynamic_pointer_cast<RGYFilterParamCrop>(pParam);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }
    //フィルタ名の調整
    m_name = _T("");
    if (cropEnabled(pCropParam->crop)) {
        m_name += _T("crop");
    }
    if (pCropParam->frameOut.csp != pCropParam->frameIn.csp) {
        m_name += (m_name.length()) ? _T("/cspconv") : _T("cspconv");
    }
    if (m_name.length() == 0) {
        const auto memcpyKind = getMemcpyKind(pParam->frameIn.mem_type, pParam->frameOut.mem_type);
        m_name += getMemcpyKindStr(memcpyKind);
    }
    pCropParam->frameOut.picstruct = pCropParam->frameIn.picstruct;
    pCropParam->frameOut.height = pCropParam->frameIn.height - pCropParam->crop.e.bottom - pCropParam->crop.e.up;
    pCropParam->frameOut.width = pCropParam->frameIn.width - pCropParam->crop.e.left - pCropParam->crop.e.right;
    if (pCropParam->frameOut.height <= 0 || pCropParam->frameOut.width <= 0) {
        AddMessage(RGY_LOG_ERROR, _T("crop size is too big.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    // 24bitのpacked RGBや上下反転の形式を読み書きするOpenCLカーネルはない。32bit用のカーネルに振り分けると
    // 行の画素を取り違えるので、ここで断る。同じ形式のコピー/cropはカーネルを使わないので対象外。
    const auto inCsp = pCropParam->frameIn.csp;
    const auto outCsp = pCropParam->frameOut.csp;
    if (inCsp != outCsp
        && (inCsp == RGY_CSP_RGB24 || inCsp == RGY_CSP_BGR24 || inCsp == RGY_CSP_BGR24R || inCsp == RGY_CSP_BGR32R
            || outCsp == RGY_CSP_RGB24 || outCsp == RGY_CSP_BGR24)) {
        AddMessage(RGY_LOG_ERROR, _T("unsupported csp conversion: %s -> %s.\n"), RGY_CSP_NAMES[inCsp], RGY_CSP_NAMES[outCsp]);
        return RGY_ERR_UNSUPPORTED;
    }

    // CPUからGPUへ転送しながら色形式も変換する経路はないため、先に入力形式のまま全体を転送し、GPU上でcrop/変換する。
    // VA-APIの解像度変更追従では、バイパス解除後にSYSフレームがこの先頭フィルタへ入る。
    if (getMemcpyKind(pCropParam->frameIn.mem_type, pCropParam->frameOut.mem_type) == RGYCLMemcpyH2D
        && pCropParam->frameIn.csp != pCropParam->frameOut.csp) {
        auto uploadedFrame = pCropParam->frameIn;
        uploadedFrame.mem_type = pCropParam->frameOut.mem_type;
        auto uploadFilter = std::make_unique<RGYFilterCspCrop>(m_cl);
        auto uploadParam = std::make_shared<RGYFilterParamCrop>();
        uploadParam->frameIn = pCropParam->frameIn;
        uploadParam->frameOut = uploadedFrame;
        uploadParam->baseFps = pCropParam->baseFps;
        uploadParam->matrix = pCropParam->matrix;
        uploadParam->colorrange = pCropParam->colorrange;
        uploadParam->chroma420Interpolate = pCropParam->chroma420Interpolate;
        uploadParam->crop = initCrop();
        uploadParam->bOutOverwrite = pCropParam->bOutOverwrite;
        auto sts = uploadFilter->init(uploadParam, pPrintMes);
        if (sts != RGY_ERR_NONE) return sts;
        m_cropChain.push_back(std::move(uploadFilter));

        auto convertFilter = std::make_unique<RGYFilterCspCrop>(m_cl);
        auto convertParam = std::make_shared<RGYFilterParamCrop>(*pCropParam);
        convertParam->frameIn = uploadParam->frameOut;
        sts = convertFilter->init(convertParam, pPrintMes);
        if (sts != RGY_ERR_NONE) return sts;
        pCropParam->frameOut = convertParam->frameOut;
        m_cropChain.push_back(std::move(convertFilter));
        m_param = pCropParam;
        return RGY_ERR_NONE;
    }

    if (!cropAlignedToCsp(pCropParam->crop, pCropParam->frameIn.csp)) {
        if (interlaced(pCropParam->frameIn)
            || !cspCanUseYUV444IntermediateForCrop(pCropParam->frameIn.csp)
            || !cspCanUseYUV444IntermediateForCrop(pCropParam->frameOut.csp)
            || !sizeAlignedToCsp(pCropParam->frameOut.width, pCropParam->frameOut.height, pCropParam->frameOut.csp)
            || pCropParam->frameIn.mem_type != pCropParam->frameOut.mem_type) {
            AddMessage(RGY_LOG_ERROR, _T("crop not aligned to input chroma subsampling (%d,%d,%d,%d) for %s.\n"),
                pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->crop.e.right, pCropParam->crop.e.bottom,
                RGY_CSP_NAMES[pCropParam->frameIn.csp]);
            return RGY_ERR_INVALID_PARAM;
        }

        RGYFrameInfo chainFrame = pCropParam->frameIn;
        auto addCropChain = [&](const RGY_CSP outCsp, const sInputCrop& crop) {
            auto filter = std::make_unique<RGYFilterCspCrop>(m_cl);
            auto param = std::make_shared<RGYFilterParamCrop>();
            param->frameIn = chainFrame;
            param->frameOut = chainFrame;
            param->frameOut.csp = outCsp;
            param->frameOut.bitdepth = RGY_CSP_BIT_DEPTH[param->frameOut.csp];
            param->baseFps = pCropParam->baseFps;
            param->matrix = pCropParam->matrix;
            param->colorrange = pCropParam->colorrange;
            param->chroma420Interpolate = pCropParam->chroma420Interpolate;
            param->crop = crop;
            param->bOutOverwrite = pCropParam->bOutOverwrite;
            auto ret = filter->init(param, pPrintMes);
            if (ret != RGY_ERR_NONE) {
                return ret;
            }
            chainFrame = param->frameOut;
            m_cropChain.push_back(std::move(filter));
            return RGY_ERR_NONE;
        };

        const auto cropCsp = yuv444IntermediateCspForCrop(pCropParam->frameIn.csp);
        const auto noCrop = initCrop();
        sts = addCropChain(cropCsp, noCrop);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = addCropChain(cropCsp, pCropParam->crop);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        sts = addCropChain(pCropParam->frameOut.csp, noCrop);
        if (sts != RGY_ERR_NONE) {
            return sts;
        }
        pCropParam->frameOut = chainFrame;
        m_param = pCropParam;
        return RGY_ERR_NONE;
    }

    if (pCropParam->outShift > 0) {
        requestRoundedCopy(pCropParam->frameOut, pCropParam->frameIn, pCropParam->outShift);
    } else {
        m_cl->requestCSPCopy(pCropParam->frameOut, pCropParam->frameIn);
    }

    auto err = AllocFrameBuf(pCropParam->frameOut, 1);
    if (err != RGY_ERR_NONE) {
        AddMessage(RGY_LOG_ERROR, _T("failed to allocate memory: %s.\n"), get_err_mes(err));
        return RGY_ERR_MEMORY_ALLOC;
    }
    memcpy(pCropParam->frameOut.pitch, m_frameBuf[0]->frame.pitch, sizeof(m_frameBuf[0]->frame.pitch));

    //フィルタ情報の調整
    m_infoStr = _T("");
    if (cropEnabled(pCropParam->crop)) {
        m_infoStr += strsprintf(_T("crop: %d,%d,%d,%d"), pCropParam->crop.e.left, pCropParam->crop.e.up, pCropParam->crop.e.right, pCropParam->crop.e.bottom);
    }
    if (pCropParam->frameOut.csp != pCropParam->frameIn.csp) {
        m_infoStr += (m_infoStr.length()) ? _T("/cspconv") : _T("cspconv");
        m_infoStr += strsprintf(_T("(%s -> %s)"), RGY_CSP_NAMES[pCropParam->frameIn.csp], RGY_CSP_NAMES[pCropParam->frameOut.csp]);
        if (   RGY_CSP_CHROMA_FORMAT[pCropParam->frameIn.csp]  == RGY_CHROMAFMT_RGB
            || RGY_CSP_CHROMA_FORMAT[pCropParam->frameOut.csp] == RGY_CHROMAFMT_RGB) {
            if (   pCropParam->matrix == RGY_MATRIX_BT709
                || pCropParam->matrix == RGY_MATRIX_BT470_BG
                || pCropParam->matrix == RGY_MATRIX_ST170_M
                || pCropParam->matrix == RGY_MATRIX_BT2020_NCL
                || pCropParam->matrix == RGY_MATRIX_BT2020_CL) {
                //filterInfo += strsprintf(_T(" [%s]"), get_cx_desc(list_colormatrix, matrix));
            }
        }
    }
    if (m_infoStr.length() == 0) {
        m_infoStr += getMemcpyKindStr(pCropParam->frameIn.mem_type, pCropParam->frameOut.mem_type);
    }

    m_param = pCropParam;
    return sts;
}

RGY_ERR RGYFilterCspCrop::run_filter(const RGYFrameInfo *pInputFrame, RGYFrameInfo **ppOutputFrames, int *pOutputFrameNum, RGYOpenCLQueue &queue, const std::vector<RGYOpenCLEvent> &wait_events, RGYOpenCLEvent *event) {
    RGY_ERR sts = RGY_ERR_NONE;

    if (pInputFrame->ptr[0] == nullptr) {
        return sts;
    }

    auto pCropParam = std::dynamic_pointer_cast<RGYFilterParamCrop>(m_param);
    if (!pCropParam) {
        AddMessage(RGY_LOG_ERROR, _T("Invalid parameter type.\n"));
        return RGY_ERR_INVALID_PARAM;
    }

    if (m_cropChain.size() > 0) {
        RGYFrameInfo inputFrame = *pInputFrame;
        RGYFrameInfo *pChainInput = &inputFrame;
        RGYFrameInfo *pChainOutput[1] = { nullptr };
        int chainOutputNum = 0;
        std::vector<RGYOpenCLEvent> chainWaitEvents = wait_events;
        for (size_t ichain = 0; ichain < m_cropChain.size(); ichain++) {
            RGYOpenCLEvent chainEvent;
            pChainOutput[0] = nullptr;
            chainOutputNum = 0;
            auto ppOutput = (ichain + 1 == m_cropChain.size()) ? ppOutputFrames : pChainOutput;
            auto pEvent = (ichain + 1 == m_cropChain.size()) ? event : &chainEvent;
            sts = m_cropChain[ichain]->filter(pChainInput, ppOutput, &chainOutputNum, queue, chainWaitEvents, pEvent);
            if (sts != RGY_ERR_NONE) {
                return sts;
            }
            if (ichain + 1 != m_cropChain.size()) {
                chainWaitEvents = { chainEvent };
            }
            pChainInput = ppOutput[0];
        }
        *pOutputFrameNum = chainOutputNum;
        return sts;
    }

    *pOutputFrameNum = 1;
    if (ppOutputFrames[0] == nullptr) {
        auto pOutFrame = m_frameBuf[0].get();
        ppOutputFrames[0] = &pOutFrame->frame;
    }

    const auto memcpyKind = getMemcpyKind(pInputFrame->mem_type, ppOutputFrames[0]->mem_type);
    ppOutputFrames[0]->picstruct = pInputFrame->picstruct;
    if (m_param->frameOut.csp == m_param->frameIn.csp) {
        //cropがなければ、一度に転送可能
        auto err = m_cl->copyFrame(ppOutputFrames[0], pInputFrame, &pCropParam->crop, queue, wait_events, event);
        if (err != RGY_ERR_NONE) {
            AddMessage(RGY_LOG_ERROR, _T("Failed to copy frame: %s.\n"), get_err_mes(err));
            return RGY_ERR_INVALID_PARAM;
        }
    } else if (memcpyKind != RGYCLMemcpyD2D) {
        AddMessage(RGY_LOG_ERROR, _T("converting csp while copying from host to device is not supported.\n"));
        return RGY_ERR_UNSUPPORTED;
    } else {
        //色空間変換
        static const auto supportedCspNV12   = make_array<RGY_CSP>(RGY_CSP_NV12, RGY_CSP_P010);
        static const auto supportedCspYV12   = make_array<RGY_CSP>(RGY_CSP_YV12, RGY_CSP_YV12_09, RGY_CSP_YV12_10, RGY_CSP_YV12_12, RGY_CSP_YV12_14, RGY_CSP_YV12_16);
        static const auto supportedCspYUV444 = make_array<RGY_CSP>(RGY_CSP_YUV444, RGY_CSP_YUV444_09, RGY_CSP_YUV444_10, RGY_CSP_YUV444_12, RGY_CSP_YUV444_14, RGY_CSP_YUV444_16, RGY_CSP_YUV444_F32);
        static const auto supportedCspAYUV444 = make_array<RGY_CSP>(RGY_CSP_VUYA, RGY_CSP_VUYA_16);
#if 0
        static const auto supportedCspNV16   = make_array<RGY_CSP>(RGY_CSP_NV16, RGY_CSP_P210);
#endif
        static const auto supportedCspRGB    = make_array<RGY_CSP>(
            RGY_CSP_RGB32,
            RGY_CSP_RGB, RGY_CSP_RGBA, RGY_CSP_GBR, RGY_CSP_GBRA,
            RGY_CSP_RGB_16, RGY_CSP_RGBA_16, RGY_CSP_BGR_16, RGY_CSP_BGRA_16,
            RGY_CSP_RGB_F32, RGY_CSP_RGBA_F32, RGY_CSP_BGR_F32, RGY_CSP_BGRA_F32);
        if (std::find(supportedCspNV12.begin(), supportedCspNV12.end(), pCropParam->frameIn.csp) != supportedCspNV12.end()) {
            sts = convertCspFromNV12(ppOutputFrames[0], pInputFrame, queue, wait_events, event);
        } else if (std::find(supportedCspYV12.begin(), supportedCspYV12.end(), pCropParam->frameIn.csp) != supportedCspYV12.end()) {
            sts = convertCspFromYV12(ppOutputFrames[0], pInputFrame, queue, wait_events, event);
        } else if (std::find(supportedCspYUV444.begin(), supportedCspYUV444.end(), pCropParam->frameIn.csp) != supportedCspYUV444.end()) {
            sts = convertCspFromYUV444(ppOutputFrames[0], pInputFrame, queue, wait_events, event);
        } else if (pCropParam->frameIn.csp == RGY_CSP_Y410 || pCropParam->frameIn.csp == RGY_CSP_Y416
            || std::find(supportedCspAYUV444.begin(), supportedCspAYUV444.end(), pCropParam->frameIn.csp) != supportedCspAYUV444.end()) {
            sts = convertCspFromAYUVPacked444(ppOutputFrames[0], pInputFrame, queue, wait_events, event);
#if 0
        } else if (std::find(supportedCspNV16.begin(), supportedCspNV16.end(), pCropParam->frameIn.csp) != supportedCspNV16.end()) {
            sts = convertCspFromNV16(ppOutputFrames[0], pInputFrame, queue, wait_events, event);
#endif
        } else if (RGY_CSP_CHROMA_FORMAT[pInputFrame->csp] == RGY_CHROMAFMT_RGB || RGY_CSP_CHROMA_FORMAT[pInputFrame->csp] == RGY_CHROMAFMT_RGB_PACKED) {
            sts = convertCspFromRGB(ppOutputFrames[0], pInputFrame, queue, wait_events, event);
        } else {
            AddMessage(RGY_LOG_ERROR, _T("converting csp from %s is not supported.\n"), RGY_CSP_NAMES[pCropParam->frameIn.csp]);
            sts = RGY_ERR_UNSUPPORTED;
        }
    }
    return sts;
}

void RGYFilterCspCrop::close() {
    m_roundedCopy.clear();
    m_roundedCopyOptions.clear();
    m_cropChain.clear();
    m_frameBuf.clear();
    m_cl.reset();
}
