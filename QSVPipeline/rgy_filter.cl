// MEM_TYPE_SRC
// MEM_TYPE_DST
// in_bit_depth
// out_bit_depth

// RGY_MATRIX_ST170_M
// RGY_MATRIX_ST240_M
// RGY_MATRIX_BT2020_NCL
// RGY_MATRIX_BT2020_CL
// RGY_MATRIX_BT709

const sampler_t sampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;

#define RGB_ORDER_RGB (0)
#define RGB_ORDER_BGR (1)
#define RGB_ORDER_GBR (2)
#define RGB_ORDER_RBG (3)

#if in_bit_depth <= 8
#define TypeIn  uchar
#define TypeIn4 uchar4
#define convert_TypeIn4 convert_uchar4
#elif in_bit_depth <= 16
#define TypeIn  ushort
#define TypeIn4 ushort4
#define convert_TypeIn4 convert_ushort4
#elif in_bit_depth == 32
#define TypeIn  float
#define TypeIn4 float4
#define convert_TypeIn4 convert_float4
#endif

#if out_bit_depth <= 8
#define TypeOut  uchar
#define TypeOut4 uchar4
#define convert_TypeOut4 convert_uchar4
#elif out_bit_depth <= 16
#define TypeOut  ushort
#define TypeOut4 ushort4
#define convert_TypeOut4 convert_ushort4
#elif out_bit_depth == 32
#define TypeOut  float
#define TypeOut4 float4
#define convert_TypeOut4 convert_float4
#endif

// samplerでnormalizeした場合、0 -> 0.0f, 255 -> 1.0f

#define RGY_MEM_TYPE_CPU                    (0)
#define RGY_MEM_TYPE_GPU                    (1)
#define RGY_MEM_TYPE_GPU_IMAGE              (2)
#define RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED   (3)

#ifndef __OPENCL_VERSION__
#define __kernel
#define __global
#define __local
#define __read_only
#define __write_only
#define image2d_t void*
#define uchar unsigned char
#endif

#define IntegerIsSigned(intType)    ((intType)(-1) < 0)

inline int conv_bit_depth_lsft(const int bit_depth_in, const int bit_depth_out, const int shift_offset) {
    const int lsft = bit_depth_out - (bit_depth_in + shift_offset);
    return lsft < 0 ? 0 : lsft;
}

inline int conv_bit_depth_rsft(const int bit_depth_in, const int bit_depth_out, const int shift_offset) {
    const int rsft = bit_depth_in + shift_offset - bit_depth_out;
    return rsft < 0 ? 0 : rsft;
}

inline int conv_bit_depth_rsft_add(const int bit_depth_in, const int bit_depth_out, const int shift_offset) {
    const int rsft = conv_bit_depth_rsft(bit_depth_in, bit_depth_out, shift_offset);
    return (rsft - 1 >= 0) ? 1 << (rsft - 1) : 0;
}

inline int conv_bit_depth(const int c, const int bit_depth_in, const int bit_depth_out, const int shift_offset) {
    if (bit_depth_out > bit_depth_in + shift_offset) {
        return c << conv_bit_depth_lsft(bit_depth_in, bit_depth_out, shift_offset);
    } else if (bit_depth_out < bit_depth_in + shift_offset) {
        const int x = (c + conv_bit_depth_rsft_add(bit_depth_in, bit_depth_out, shift_offset)) >> conv_bit_depth_rsft(bit_depth_in, bit_depth_out, shift_offset);
        const int low = 0;
        const int high = (1 << bit_depth_out) - 1;
        return (((x) <= (high)) ? (((x) >= (low)) ? (x) : (low)) : (high));
    } else {
        return c;
    }
}

#define NORM_SCALE_IN  (float)((1<<(sizeof(TypeIn)*8))-1)
#define NORM_SCALE_OUT (1.0f/(float)((1<<(sizeof(TypeOut)*8))-1))

#ifndef out_shift
#define out_shift 0
#endif
// 色差の平均も含めて有効ビット深度に一度だけ丸め、上位詰めに戻す。
#define CONV_BIT_DEPTH_OUT(x, offset) (TypeOut)(conv_bit_depth((x), in_bit_depth, out_bit_depth - out_shift, offset) << out_shift)
#define BIT_DEPTH_CONV(x) CONV_BIT_DEPTH_OUT((x), 0)

#define BIT_DEPTH_CONV_FLOAT(x) (TypeOut)((out_bit_depth == in_bit_depth) \
    ? (x) \
    : ((out_bit_depth > in_bit_depth) \
        ? ((x) * (float)(1 << (out_bit_depth - in_bit_depth))) \
        : ((x) * (float)(1.0f / (1 << (in_bit_depth - out_bit_depth))))))

#define BIT_DEPTH_CONV_AVG(a, b) CONV_BIT_DEPTH_OUT((a)+(b), 1)

#define AVG3x1(a, b) ((((a)<<1)+(a)+(b)+2)>>2)

#if in_bit_depth < 32
#define YUV_SAMPLE_MAX_IN ((float)((1u << in_bit_depth) - 1u))
#else
#define YUV_SAMPLE_MAX_IN (1.0f)
#endif

#if out_bit_depth < 32
#define YUV_SAMPLE_MAX_OUT ((float)((1u << out_bit_depth) - 1u))
#else
#define YUV_SAMPLE_MAX_OUT (1.0f)
#endif

inline float normalize_yuv_sample(const TypeIn value) {
    return convert_float(value) / YUV_SAMPLE_MAX_IN;
}

inline TypeOut encode_yuv_sample(const float value) {
    return (TypeOut)clamp(value * YUV_SAMPLE_MAX_OUT + 0.5f, 0.0f, YUV_SAMPLE_MAX_OUT);
}

#define LOAD_IMG(src_img, ix, iy) (TypeIn)(read_imageui((src_img), sampler, (int2)((ix), (iy))).x)
#define LOAD_IMG_AYUV(src_img, ix, iy) convert_TypeIn4(read_imageui((src_img), sampler, (int2)((ix), (iy))))
#define LOAD_IMG_NV12_UV(src_img, src_u, src_v, ix, iy, cropX, cropY) { \
    uint4 ret = read_imageui((src_img), sampler, (int2)((ix) + ((cropX)>>1), (iy) + ((cropY)>>1))); \
    (src_u) = (TypeIn)ret.x; \
    (src_v) = (TypeIn)ret.y; \
}
#define LOAD_BUF(src_buf, ix, iy) *(__global TypeIn *)(&(src_buf)[(iy) * srcPitch + (ix) * sizeof(TypeIn)])
#define LOAD_BUF_AYUV(src_buf, ix, iy) *(__global TypeIn4 *)(&(src_buf)[(iy) * srcPitch + (ix) * sizeof(TypeIn4)])
#define LOAD_BUF_NV12_UV(src_buf, src_u, src_v, ix, iy, cropX, cropY) { \
    (src_u) = LOAD((src_buf), ((ix)<<1) + 0 + (cropX), (iy) + ((cropY)>>1)); \
    (src_v) = LOAD((src_buf), ((ix)<<1) + 1 + (cropX), (iy) + ((cropY)>>1)); \
}

#define LOAD_IMG_NORM(src_img, ix, iy) (TypeIn)(read_imagef((src_img), sampler, (int2)((ix), (iy))).x * NORM_SCALE_IN + 0.5f)
#define LOAD_IMG_NORM_AYUV(src_img, ix, iy) convert_TypeIn4(read_imagef((src_img), sampler, (int2)((ix), (iy))) * (float4)NORM_SCALE_IN + (float4)0.5f)
#define LOAD_IMG_NORM_NV12_UV(src_img, src_u, src_v, ix, iy, cropX, cropY) { \
    float4 ret = read_imagef((src_img), sampler, (int2)((ix) + ((cropX)>>1), (iy) + ((cropY)>>1))); \
    (src_u) = (TypeIn)(ret.x * NORM_SCALE_IN + 0.5f); \
    (src_v) = (TypeIn)(ret.y * NORM_SCALE_IN + 0.5f); \
}

#if MEM_TYPE_SRC == RGY_MEM_TYPE_GPU_IMAGE
#define IMAGE_SRC    1
#define LOAD         LOAD_IMG
#define LOAD_AYUV    LOAD_IMG_AYUV
#define LOAD_NV12_UV LOAD_IMG_NV12_UV
#elif MEM_TYPE_SRC == RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED
#define IMAGE_SRC    1
#define LOAD         LOAD_IMG_NORM
#define LOAD_AYUV    LOAD_IMG_NORM_AYUV
#define LOAD_NV12_UV LOAD_IMG_NORM_NV12_UV
#else
#define IMAGE_SRC    0
#define LOAD         LOAD_BUF
#define LOAD_AYUV    LOAD_BUF_AYUV
#define LOAD_NV12_UV LOAD_BUF_NV12_UV
#endif

#define STORE_IMG(dst_img, ix, iy, val) write_imageui((dst_img), (int2)((ix), (iy)), (val))
#define STORE_IMG_AYUV(dst_img, ix, iy, val) write_imageui((dst_img), (int2)((ix), (iy)), convert_uint4(val))
#define STORE_IMG_NV12_UV(dst_img, ix, iy, val_u, val_v) { \
    uint4 val = (uint4)(val_u, val_v, val_v, val_v); \
    write_imageui((dst_img), (int2)((ix), (iy)), (val)); \
}

#define STORE_IMG_NORM(dst_img, ix, iy, val) write_imagef(dst_img, (int2)((ix), (iy)), (val * NORM_SCALE_OUT))
#define STORE_IMG_NORM_AYUV(dst_img, ix, iy, val) write_imagef(dst_img, (int2)((ix), (iy)), (convert_float4(val) * (float4)NORM_SCALE_OUT))
#define STORE_IMG_NORM_NV12_UV(dst_img, ix, iy, val_u, val_v) { \
    float4 val = (float4)(val_u * NORM_SCALE_OUT, val_v * NORM_SCALE_OUT, val_v * NORM_SCALE_OUT, val_v * NORM_SCALE_OUT); \
    write_imagef(dst_img, (int2)((ix), (iy)), (val)); \
}
#define STORE_BUF(dst_buf, ix, iy, val)  { \
    __global TypeOut *ptr = (__global TypeOut *)(&(dst_buf)[(iy) * dstPitch + (ix) * sizeof(TypeOut)]); \
    ptr[0] = (TypeOut)(val); \
}
#define STORE_BUF_AYUV(dst_buf, ix, iy, val)  { \
    __global TypeOut4 *ptr = (__global TypeOut4 *)(&(dst_buf)[(iy) * dstPitch + (ix) * sizeof(TypeOut4)]); \
    ptr[0] = (TypeOut4)(val); \
}
#define STORE_BUF_NV12_UV(dst_buf, ix, iy, val_u, val_v) { \
    STORE(dst_buf, ((ix) << 1) + 0, (iy), val_u); \
    STORE(dst_buf, ((ix) << 1) + 1, (iy), val_v); \
}
#if MEM_TYPE_DST == RGY_MEM_TYPE_GPU_IMAGE
#define IMAGE_DST     1
#define STORE         STORE_IMG
#define STORE_AYUV    STORE_IMG_AYUV
#define STORE_NV12_UV STORE_IMG_NV12_UV
#elif MEM_TYPE_DST == RGY_MEM_TYPE_GPU_IMAGE_NORMALIZED
#define IMAGE_DST     1
#define STORE         STORE_IMG_NORM
#define STORE_AYUV    STORE_IMG_NORM_AYUV
#define STORE_NV12_UV STORE_IMG_NORM_NV12_UV
#else
#define IMAGE_DST     0
#define STORE         STORE_BUF
#define STORE_AYUV    STORE_BUF_AYUV
#define STORE_NV12_UV STORE_BUF_NV12_UV
#endif

// 420の色差を444へ拡張する。CPU側(convert_csp)と同じく、縦は3:1(上の行は前の色差行、下の行は次の色差行)で
// 補間して出力ビット深度へ丸めた後に、横の中間位置を2点平均する。平均を先に行うと丸め結果がCPUとずれる。
void conv_c_yuv420_yuv444_internal(
    int *pixDst11, int *pixDst12,
    int *pixDst21, int *pixDst22,
    int pixSrc01, int pixSrc02,
    int pixSrc11, int pixSrc12,
    int pixSrc21, int pixSrc22
) {
    const int v11 = conv_bit_depth(pixSrc11 * 3 + pixSrc01, in_bit_depth, out_bit_depth - out_shift, 2);
    const int v12 = conv_bit_depth(pixSrc12 * 3 + pixSrc02, in_bit_depth, out_bit_depth - out_shift, 2);
    const int v21 = conv_bit_depth(pixSrc11 * 3 + pixSrc21, in_bit_depth, out_bit_depth - out_shift, 2);
    const int v22 = conv_bit_depth(pixSrc12 * 3 + pixSrc22, in_bit_depth, out_bit_depth - out_shift, 2);

    *pixDst11 = v11 << out_shift;
    *pixDst12 = ((v11 + v12 + 1) >> 1) << out_shift;
    *pixDst21 = v21 << out_shift;
    *pixDst22 = ((v21 + v22 + 1) >> 1) << out_shift;
}
// 入力ビット深度のまま拡張する版。補間の順序は上と同じ。
void yuv420_yuv444_no_bitdepth_change(
    int *pixDst11, int *pixDst12,
    int *pixDst21, int *pixDst22,
    int pixSrc01, int pixSrc02,
    int pixSrc11, int pixSrc12,
    int pixSrc21, int pixSrc22
) {
    const int v11 = AVG3x1(pixSrc11, pixSrc01);
    const int v12 = AVG3x1(pixSrc12, pixSrc02);
    const int v21 = AVG3x1(pixSrc11, pixSrc21);
    const int v22 = AVG3x1(pixSrc12, pixSrc22);

    *pixDst11 = v11;
    *pixDst12 = (v11 + v12 + 1) >> 1;
    *pixDst21 = v21;
    *pixDst22 = (v21 + v22 + 1) >> 1;
}

// インタレの420色差で、輝度行lumaY(入力フレーム上の行)に使う色差の2行と重み(8分のcurWeight)を求める。
// 色差は同じフィールドの行(2行おき)だけから補間し、[cyMin, cyMax]の外になる場合は端の行を複製する。
// cropの上端が4の倍数のとき、CPU側(convert_cspのインタレ版)と同じ結果になる。
inline void chroma420_field_rows(int lumaY, int cyMin, int cyMax, int *cur, int *other, int *curWeight) {
    int line = ((lumaY >> 2) << 1) + (lumaY & 1);
    if (line < cyMin) line = min(line + 2, cyMax);
    if (line > cyMax) line = max(line - 2, cyMin);
    const int phase = lumaY & 3;
    // 4行周期の前半は前の色差行、後半は次の色差行と混ぜる。
    const int next = (phase < 2) ? line - 2 : line + 2;
    *cur = line;
    *other = (next < cyMin || next > cyMax) ? line : next;
    *curWeight = (phase == 0 || phase == 3) ? 7 : 5;
}

// インタレの420→444を出力1行分(横2画素)行う。丸めと横の平均の順はプログレッシブと同じ。
void conv_c_yuv420_yuv444_field_row(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    const int dstPitch,
    const int dst_x, const int dst_y,
    int cur1, int cur2,
    int other1, int other2,
    int curWeight
) {
    const int v1 = conv_bit_depth(cur1 * curWeight + other1 * (8 - curWeight), in_bit_depth, out_bit_depth - out_shift, 3);
    const int v2 = conv_bit_depth(cur2 * curWeight + other2 * (8 - curWeight), in_bit_depth, out_bit_depth - out_shift, 3);

    STORE(dst, dst_x+0, dst_y, (TypeOut)(v1 << out_shift));
    STORE(dst, dst_x+1, dst_y, (TypeOut)(((v1 + v2 + 1) >> 1) << out_shift));
}

// 入力ビット深度のままインタレの420→444を1行分行う版。
void yuv420_yuv444_field_row_no_bitdepth_change(
    int *pixDst1, int *pixDst2,
    int cur1, int cur2,
    int other1, int other2,
    int curWeight
) {
    const int v1 = (cur1 * curWeight + other1 * (8 - curWeight) + 4) >> 3;
    const int v2 = (cur2 * curWeight + other2 * (8 - curWeight) + 4) >> 3;

    *pixDst1 = v1;
    *pixDst2 = (v1 + v2 + 1) >> 1;
}

void conv_c_yuv420_yuv444(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    const int dstPitch,
    const int dst_x, const int dst_y,
    int pixSrc01, int pixSrc02,
    int pixSrc11, int pixSrc12,
    int pixSrc21, int pixSrc22
) {
    int pixDst11, pixDst12, pixDst21, pixDst22;
    conv_c_yuv420_yuv444_internal(
        &pixDst11, &pixDst12, &pixDst21, &pixDst22,
        pixSrc01, pixSrc02, pixSrc11, pixSrc12, pixSrc21, pixSrc22
    );

    STORE(dst, dst_x+0, dst_y+0, (TypeOut)pixDst11);
    STORE(dst, dst_x+1, dst_y+0, (TypeOut)pixDst12);
    STORE(dst, dst_x+0, dst_y+1, (TypeOut)pixDst21);
    STORE(dst, dst_x+1, dst_y+1, (TypeOut)pixDst22);
}

// xxxLineStep は 1 なら連続、2 なら1行おき(=フィールド単位)にアクセスする。
// buffer側はホスト側でpitchを2倍にすることで1行おきを表現できるため常に1が渡され、
// pitchの概念がないimage側でのみ2が渡される。(rgy_opencl.cpp copyPlaneField 参照)
__kernel void kernel_copy_plane(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstOffsetX,
    int dstOffsetY,
    int dstLineStep,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcOffsetX,
    int srcOffsetY,
    int srcLineStep,
    int width,
    int height
) {
#if IMAGE_SRC && !IMAGE_DST
    const bool vectorStore = (dstOffsetX & 3) == 0;
    const int x = get_global_id(0) * (vectorStore ? 4 : 1);
    const int y = get_global_id(1);

    if (y < height) {
        if (vectorStore && x + 3 < width) {
            const TypeIn4 pixSrc = (TypeIn4)(
                LOAD(src, x + srcOffsetX + 0, y * srcLineStep + srcOffsetY),
                LOAD(src, x + srcOffsetX + 1, y * srcLineStep + srcOffsetY),
                LOAD(src, x + srcOffsetX + 2, y * srcLineStep + srcOffsetY),
                LOAD(src, x + srcOffsetX + 3, y * srcLineStep + srcOffsetY));
            const TypeOut4 out = (TypeOut4)(
                BIT_DEPTH_CONV(pixSrc.s0),
                BIT_DEPTH_CONV(pixSrc.s1),
                BIT_DEPTH_CONV(pixSrc.s2),
                BIT_DEPTH_CONV(pixSrc.s3));
            vstore4(out, 0, ((__global TypeOut *)(dst + (y * dstLineStep + dstOffsetY) * dstPitch)) + x + dstOffsetX);
        } else {
            const int count = vectorStore ? 4 : 1;
            for (int i = 0; i < count && x + i < width; i++) {
                const TypeIn pixSrc = LOAD(src, x + i + srcOffsetX, y * srcLineStep + srcOffsetY);
                const TypeOut out = BIT_DEPTH_CONV(pixSrc);
                STORE(dst, x + i + dstOffsetX, y * dstLineStep + dstOffsetY, out);
            }
        }
    }
#else
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x < width && y < height) {
        TypeIn pixSrc = LOAD(src, x + srcOffsetX, y * srcLineStep + srcOffsetY);
        TypeOut out = BIT_DEPTH_CONV(pixSrc);
        STORE(dst, x + dstOffsetX, y * dstLineStep + dstOffsetY, out);
    }
#endif
}

__kernel void kernel_crop_plane_to_yuv444_f32(
    __global uchar *dst,
    int dstPitch,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int width,
    int height,
    int cropX,
    int cropY
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x < width && y < height) {
        const TypeIn value = LOAD(src, x + cropX, y + cropY);
        *(__global float *)(&dst[y * dstPitch + x * sizeof(float)]) = normalize_yuv_sample(value);
    }
}

__kernel void kernel_crop_plane_from_yuv444_f32(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    __global uchar *src,
    int srcPitch,
    int width,
    int height,
    int cropX,
    int cropY
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x < width && y < height) {
        const float value = *(__global float *)(&src[(y + cropY) * srcPitch + (x + cropX) * sizeof(float)]);
        STORE(dst, x, y, encode_yuv_sample(value));
    }
}

// nv12色差はLOAD/STOREマクロ側でpitch計算を行うため、pitchの2倍化で1行おきを表現できない。
// このためbuffer/imageによらず、開始行(xxxLineOffset: bottom fieldなら1)と行間隔(xxxLineStep: フィールドなら2)をkernel引数で受け取る。
__kernel void kernel_copy_plane_nv12(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstLineOffset,
    int dstLineStep,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcLineOffset,
    int srcLineStep,
    int uvWidth,
    int uvHeight,
    int cropX,     // 輝度と同じcropを想定
    int cropY      // 輝度と同じcropを想定
) {
    const int uv_x = get_global_id(0);
    const int uv_y = get_global_id(1);
    if (uv_x < uvWidth && uv_y < uvHeight) {
        TypeIn pixSrcU, pixSrcV;
        LOAD_NV12_UV(src, pixSrcU, pixSrcV, uv_x, uv_y * srcLineStep + srcLineOffset, cropX, cropY);
        TypeOut pixDstU = BIT_DEPTH_CONV(pixSrcU);
        TypeOut pixDstV = BIT_DEPTH_CONV(pixSrcV);
        STORE_NV12_UV(dst, uv_x, uv_y * dstLineStep + dstLineOffset, pixDstU, pixDstV);
    }
}

#if IMAGE_SRC && !IMAGE_DST && in_bit_depth == 8 && out_bit_depth == 8 && out_shift == 0
// 8bit GPUイメージ -> GPUバッファ向け: NV12のYとUVのコピーを1起動へ融合し、
// Yは4画素(4B)・UVは2組(4B)を1回のuint一括ストアで書き出す(無駄スレッド0)。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_copy_nv12_img_to_buf(
    __global uchar *restrict dstY, int dstPitchY,
    __global uchar *restrict dstC, int dstPitchC,
    __read_only image2d_t srcY,
    __read_only image2d_t srcC,
    int widthY4, int heightY
) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    const int heightUV = heightY >> 1;
    if (gx >= widthY4 || gy >= heightY + heightUV) {
        return;
    }
    const int x0 = gx << 2;
    if (gy < heightY) {
        const uchar4 pix = (uchar4)(
            LOAD(srcY, x0 + 0, gy),
            LOAD(srcY, x0 + 1, gy),
            LOAD(srcY, x0 + 2, gy),
            LOAD(srcY, x0 + 3, gy));
        *(__global uint *)(dstY + gy * dstPitchY + x0) = as_uint(pix);
    } else {
        const int uv_y = gy - heightY;
        const int uv_x = gx << 1;
        TypeIn u0, v0, u1, v1;
        LOAD_NV12_UV(srcC, u0, v0, uv_x + 0, uv_y, 0, 0);
        LOAD_NV12_UV(srcC, u1, v1, uv_x + 1, uv_y, 0, 0);
        *(__global uint *)(dstC + uv_y * dstPitchC + x0) = as_uint((uchar4)((uchar)u0, (uchar)v0, (uchar)u1, (uchar)v1));
    }
}
#endif

__kernel void kernel_crop_nv12_yv12(
#if IMAGE_DST
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchU,
    int dstPitchV,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int uvWidth,
    int uvHeight,
    int cropX,     // 輝度と同じcropを想定
    int cropY      // 輝度と同じcropを想定
) {
#if !IMAGE_SRC && !IMAGE_DST
    const int uv_x = get_global_id(0) * 4;
    const int uv_y = get_global_id(1);
    if (uv_y < uvHeight) {
        if (uv_x + 3 < uvWidth) {
            const __global TypeIn *srcPtr = ((__global TypeIn *)(src + (uv_y + (cropY >> 1)) * srcPitch)) + (uv_x << 1) + cropX;
            const TypeIn4 pixSrcUV01 = vload4(0, srcPtr);
            const TypeIn4 pixSrcUV23 = vload4(1, srcPtr);
            const TypeOut4 pixDstU = (TypeOut4)(
                BIT_DEPTH_CONV(pixSrcUV01.s0), BIT_DEPTH_CONV(pixSrcUV01.s2),
                BIT_DEPTH_CONV(pixSrcUV23.s0), BIT_DEPTH_CONV(pixSrcUV23.s2));
            const TypeOut4 pixDstV = (TypeOut4)(
                BIT_DEPTH_CONV(pixSrcUV01.s1), BIT_DEPTH_CONV(pixSrcUV01.s3),
                BIT_DEPTH_CONV(pixSrcUV23.s1), BIT_DEPTH_CONV(pixSrcUV23.s3));
            vstore4(pixDstU, 0, ((__global TypeOut *)(dstU + uv_y * dstPitchU)) + uv_x);
            vstore4(pixDstV, 0, ((__global TypeOut *)(dstV + uv_y * dstPitchV)) + uv_x);
        } else {
            for (int i = 0; i < 4 && uv_x + i < uvWidth; i++) {
                TypeIn pixSrcU, pixSrcV;
                LOAD_NV12_UV(src, pixSrcU, pixSrcV, uv_x + i, uv_y, cropX, cropY);
                const TypeOut pixDstU = BIT_DEPTH_CONV(pixSrcU);
                const TypeOut pixDstV = BIT_DEPTH_CONV(pixSrcV);
                int dstPitch = dstPitchU;
                STORE(dstU, uv_x + i, uv_y, pixDstU);
                dstPitch = dstPitchV;
                STORE(dstV, uv_x + i, uv_y, pixDstV);
            }
        }
    }
#else
    const int uv_x = get_global_id(0);
    const int uv_y = get_global_id(1);
    if (uv_x < uvWidth && uv_y < uvHeight) {
        TypeIn pixSrcU, pixSrcV;
        LOAD_NV12_UV(src, pixSrcU, pixSrcV, uv_x, uv_y, cropX, cropY);
        TypeOut pixDstU = BIT_DEPTH_CONV(pixSrcU);
        TypeOut pixDstV = BIT_DEPTH_CONV(pixSrcV);
        int dstPitch = dstPitchU;
        STORE(dstU, uv_x, uv_y, pixDstU);
        dstPitch = dstPitchV;
        STORE(dstV, uv_x, uv_y, pixDstV);
    }
#endif
}

#if !IMAGE_SRC && !IMAGE_DST && in_bit_depth == 8 && out_bit_depth == 8
// 8bit GPUバッファ向け: NV12 -> YV12 のYコピーとUVデインターリーブを1起動へ融合し、
// 1スレッド横16バイト(Y: uint4、UV: uint4 -> uint2 x 2)のコアレス転送で処理する。
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void kernel_crop_nv12_yv12_all(
    __global uchar *restrict dstY, int dstPitchY,
    __global uchar *restrict dstU, __global uchar *restrict dstV, int dstPitchUV,
    const __global uchar *restrict srcY, int srcPitchY,
    const __global uchar *restrict srcC, int srcPitchC,
    int widthY16, int heightY,
    int cropX, int cropY
) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    const int heightUV = heightY >> 1;
    if (x >= widthY16 || y >= heightY + heightUV) {
        return;
    }
    if (y < heightY) {
        const uint4 val = ((const __global uint4 *)(srcY + (y + cropY) * srcPitchY + cropX))[x];
        ((__global uint4 *)(dstY + y * dstPitchY))[x] = val;
    } else {
        const int uv_y = y - heightY;
        const uchar16 uv = as_uchar16(((const __global uint4 *)(srcC + (uv_y + (cropY >> 1)) * srcPitchC + cropX))[x]);
        ((__global uint2 *)(dstU + uv_y * dstPitchUV))[x] = as_uint2(uv.even);
        ((__global uint2 *)(dstV + uv_y * dstPitchUV))[x] = as_uint2(uv.odd);
    }
}
#endif

__kernel void kernel_crop_nv12_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,     // 輝度と同じcropを想定
    int cropY,
    int interlaced
) {
    const int src_x = get_global_id(0);
    const int src_y = get_global_id(1);
    const int dst_x = src_x << 1;
    const int dst_y = src_y << 1;

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = src_x + (cropX>>1);
        const int loady = src_y + (cropY>>1);

        // 補間の参照範囲はcrop後の色差領域に限る(CPU側のcrop後の端の複製と同じ)。
        const int cyMin = cropY >> 1;
        const int cxMax = min((cropX >> 1) + ((dstWidth  + 1) >> 1), srcWidth) - 1;
        const int cyMax = min((cropY >> 1) + ((dstHeight + 1) >> 1), srcHeight) - 1;
        if (interlaced) {
            const int x1 = min(loadx+1, cxMax);
            for (int i = 0; i < 2 && dst_y + i < dstHeight; i++) {
                int cur, other, curWeight;
                chroma420_field_rows(cropY + dst_y + i, cyMin, cyMax, &cur, &other, &curWeight);
                TypeIn curU1, curV1, curU2, curV2, otherU1, otherV1, otherU2, otherV2;
                LOAD_NV12_UV(src, curU1,   curV1,   loadx, cur,   0, 0);
                LOAD_NV12_UV(src, curU2,   curV2,   x1,    cur,   0, 0);
                LOAD_NV12_UV(src, otherU1, otherV1, loadx, other, 0, 0);
                LOAD_NV12_UV(src, otherU2, otherV2, x1,    other, 0, 0);
                conv_c_yuv420_yuv444_field_row(dstU, dstPitchU, dst_x, dst_y + i, curU1, curU2, otherU1, otherU2, curWeight);
                conv_c_yuv420_yuv444_field_row(dstV, dstPitchV, dst_x, dst_y + i, curV1, curV2, otherV1, otherV2, curWeight);
            }
            return;
        }
        TypeIn pixSrcU01, pixSrcV01, pixSrcU02, pixSrcV02;
        TypeIn pixSrcU11, pixSrcV11, pixSrcU12, pixSrcV12;
        TypeIn pixSrcU21, pixSrcV21, pixSrcU22, pixSrcV22;
        LOAD_NV12_UV(src, pixSrcU01, pixSrcV01,     loadx,                max(loady-1, cyMin),           0, 0);
        LOAD_NV12_UV(src, pixSrcU02, pixSrcV02, min(loadx+1, cxMax), max(loady-1, cyMin),           0, 0);
        LOAD_NV12_UV(src, pixSrcU11, pixSrcV11,     loadx,                    loady,                 0, 0);
        LOAD_NV12_UV(src, pixSrcU12, pixSrcV12, min(loadx+1, cxMax),     loady,                 0, 0);
        LOAD_NV12_UV(src, pixSrcU21, pixSrcV21,     loadx,                min(loady+1, cyMax), 0, 0);
        LOAD_NV12_UV(src, pixSrcU22, pixSrcV22, min(loadx+1, cxMax), min(loady+1, cyMax), 0, 0);

        conv_c_yuv420_yuv444(dstU, dstPitchU, dst_x, dst_y, pixSrcU01, pixSrcU02, pixSrcU11, pixSrcU12, pixSrcU21, pixSrcU22);
        conv_c_yuv420_yuv444(dstV, dstPitchV, dst_x, dst_y, pixSrcV01, pixSrcV02, pixSrcV11, pixSrcV12, pixSrcV21, pixSrcV22);
    }
}

__kernel void kernel_crop_nv12_yuv444_f32(
    __global uchar *dstU,
    __global uchar *dstV,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int interlaced
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x < dstWidth && y < dstHeight) {
        // 整数版と同じく、横は偶数位置が色差そのもので奇数位置が2点平均、縦は3:1で補間する。
        const int lumaX = x + cropX;
        const int lumaY = y + cropY;
        const int sx0 = min(lumaX >> 1, srcWidth - 1);
        const int sx1 = (lumaX & 1) ? min(sx0 + 1, min((cropX + dstWidth - 1) >> 1, srcWidth - 1)) : sx0;
        int sy0 = min(lumaY >> 1, srcHeight - 1);
        int sy1 = (lumaY & 1)
            ? min(sy0 + 1, min((cropY + dstHeight - 1) >> 1, srcHeight - 1))
            : max(sy0 - 1, cropY >> 1);
        float wy = 0.25f; // sy1の重み
        if (interlaced) {
            int curWeight;
            chroma420_field_rows(lumaY, cropY >> 1, min((cropY + dstHeight - 1) >> 1, srcHeight - 1), &sy0, &sy1, &curWeight);
            wy = (8 - curWeight) * 0.125f;
        }
        TypeIn u00, v00, u01, v01, u10, v10, u11, v11;
        LOAD_NV12_UV(src, u00, v00, sx0, sy0, 0, 0);
        LOAD_NV12_UV(src, u01, v01, sx1, sy0, 0, 0);
        LOAD_NV12_UV(src, u10, v10, sx0, sy1, 0, 0);
        LOAD_NV12_UV(src, u11, v11, sx1, sy1, 0, 0);
        const float u0 = mix(convert_float(u00), convert_float(u10), wy);
        const float u1 = mix(convert_float(u01), convert_float(u11), wy);
        const float v0 = mix(convert_float(v00), convert_float(v10), wy);
        const float v1 = mix(convert_float(v01), convert_float(v11), wy);
        *(__global float *)(&dstU[y * dstPitchU + x * sizeof(float)]) = mix(u0, u1, 0.5f) / YUV_SAMPLE_MAX_IN;
        *(__global float *)(&dstV[y * dstPitchV + x * sizeof(float)]) = mix(v0, v1, 0.5f) / YUV_SAMPLE_MAX_IN;
    }
}

// インタレの444→420で、色差行cy(出力側)に使う輝度行の組を同じフィールドから選ぶ(cropの先頭を0とした行)。
// 上フィールドは3:1、下フィールドは1:3で混ぜる。lumaHeightは出力の輝度の高さ。
inline void chroma444_field_rows(int cy, int lumaHeight, int *first, int *second, int *firstWeight) {
    *first = ((cy >> 1) << 2) + (cy & 1);
    *second = (*first + 2 < lumaHeight) ? *first + 2 : *first;
    *firstWeight = (cy & 1) ? 1 : 3;
}

__kernel void kernel_crop_c_yuv444_nv12(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcU,
    __read_only image2d_t srcV,
#else
    __global uchar *srcU,
    __global uchar *srcV,
#endif
    int srcPitchU,
    int srcPitchV,
    int srcWidth,
    int srcHeight,
    int cropX,     // 輝度と同じcropを想定
    int cropY,
    int interlaced
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int src_x = dst_x << 1;
        const int src_y = dst_y << 1;
        const int loadx = src_x + cropX;
        const int loady = src_y + cropY;
        int srcPitch = srcPitchU;
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(dst_y, dstHeight << 1, &first, &second, &weight);
            const int pixU1 = LOAD(srcU, loadx, cropY + first);
            const int pixU2 = LOAD(srcU, loadx, cropY + second);
            srcPitch = srcPitchV;
            const int pixV1 = LOAD(srcV, loadx, cropY + first);
            const int pixV2 = LOAD(srcV, loadx, cropY + second);
            const TypeOut fieldU = CONV_BIT_DEPTH_OUT(pixU1 * weight + pixU2 * (4 - weight), 2);
            const TypeOut fieldV = CONV_BIT_DEPTH_OUT(pixV1 * weight + pixV2 * (4 - weight), 2);
            STORE_NV12_UV(dst, dst_x, dst_y, fieldU, fieldV);
            return;
        }
        const TypeIn pixSrcU00 = LOAD(srcU, loadx+0, loady+0);
        const TypeIn pixSrcU10 = LOAD(srcU, loadx+0, loady+1);
        srcPitch = srcPitchV;
        const TypeIn pixSrcV00 = LOAD(srcV, loadx+0, loady+0);
        const TypeIn pixSrcV10 = LOAD(srcV, loadx+0, loady+1);
        TypeOut pixDstU = BIT_DEPTH_CONV_AVG(pixSrcU00, pixSrcU10);
        TypeOut pixDstV = BIT_DEPTH_CONV_AVG(pixSrcV00, pixSrcV10);
        STORE_NV12_UV(dst, dst_x, dst_y, pixDstU, pixDstV);
    }
}

__kernel void kernel_crop_c_yuv444_f32_nv12(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
    __global uchar *srcU,
    __global uchar *srcV,
    int srcPitchU,
    int srcPitchV,
    int cropX,
    int cropY,
    int interlaced
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x < dstWidth && y < dstHeight) {
        const int sx = (x << 1) + cropX;
        int sy = (y << 1) + cropY;
        int sy1 = sy + 1;
        float wy = 0.5f; // sy1の重み
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(y, dstHeight << 1, &first, &second, &weight);
            sy = cropY + first;
            sy1 = cropY + second;
            wy = (4 - weight) * 0.25f;
        }
        const float u00 = *(__global float *)(&srcU[sy * srcPitchU + (sx + 0) * sizeof(float)]);
        const float u01 = *(__global float *)(&srcU[sy * srcPitchU + (sx + 1) * sizeof(float)]);
        const float u10 = *(__global float *)(&srcU[sy1 * srcPitchU + (sx + 0) * sizeof(float)]);
        const float u11 = *(__global float *)(&srcU[sy1 * srcPitchU + (sx + 1) * sizeof(float)]);
        const float v00 = *(__global float *)(&srcV[sy * srcPitchV + (sx + 0) * sizeof(float)]);
        const float v01 = *(__global float *)(&srcV[sy * srcPitchV + (sx + 1) * sizeof(float)]);
        const float v10 = *(__global float *)(&srcV[sy1 * srcPitchV + (sx + 0) * sizeof(float)]);
        const float v11 = *(__global float *)(&srcV[sy1 * srcPitchV + (sx + 1) * sizeof(float)]);
        STORE_NV12_UV(dst, x, y,
            encode_yuv_sample(mix((u00 + u01) * 0.5f, (u10 + u11) * 0.5f, wy)),
            encode_yuv_sample(mix((v00 + v01) * 0.5f, (v10 + v11) * 0.5f, wy)));
    }
}

__kernel void kernel_crop_yv12_nv12(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
#if IMAGE_SRC
    __read_only image2d_t srcU,
    __read_only image2d_t srcV,
#else
    __global uchar *srcU,
    __global uchar *srcV,
#endif
    int srcPitchU,
    int srcPitchV,
    int uvWidth,
    int uvHeight,
    int cropX,     // 輝度と同じcropを想定
    int cropY      // 輝度と同じcropを想定
) {
#if !IMAGE_SRC && !IMAGE_DST
    // バッファ同士では横4画素をまとめて読み出し、NV12のUVインターリーブ8要素として一括書出しする。
    const int uv_x = get_global_id(0) * 4;
    const int uv_y = get_global_id(1);
    if (uv_y < uvHeight) {
        if (uv_x + 3 < uvWidth) {
            const int srcRow = uv_y + (cropY >> 1);
            const int srcX = uv_x + (cropX >> 1);
            const TypeIn4 pixSrcU = vload4(0, ((const __global TypeIn *)(srcU + srcRow * srcPitchU)) + srcX);
            const TypeIn4 pixSrcV = vload4(0, ((const __global TypeIn *)(srcV + srcRow * srcPitchV)) + srcX);
            const TypeOut4 pixDstUV01 = (TypeOut4)(
                BIT_DEPTH_CONV(pixSrcU.s0), BIT_DEPTH_CONV(pixSrcV.s0),
                BIT_DEPTH_CONV(pixSrcU.s1), BIT_DEPTH_CONV(pixSrcV.s1));
            const TypeOut4 pixDstUV23 = (TypeOut4)(
                BIT_DEPTH_CONV(pixSrcU.s2), BIT_DEPTH_CONV(pixSrcV.s2),
                BIT_DEPTH_CONV(pixSrcU.s3), BIT_DEPTH_CONV(pixSrcV.s3));
            __global TypeOut *dstPtr = ((__global TypeOut *)(dst + uv_y * dstPitch)) + (uv_x << 1);
            vstore4(pixDstUV01, 0, dstPtr);
            vstore4(pixDstUV23, 1, dstPtr);
        } else {
            for (int i = 0; i < 4 && uv_x + i < uvWidth; i++) {
                int srcPitch = srcPitchU;
                const TypeIn pixSrcU = LOAD(srcU, uv_x + i + (cropX >> 1), uv_y + (cropY >> 1));
                srcPitch = srcPitchV;
                const TypeIn pixSrcV = LOAD(srcV, uv_x + i + (cropX >> 1), uv_y + (cropY >> 1));
                const TypeOut pixDstU = BIT_DEPTH_CONV(pixSrcU);
                const TypeOut pixDstV = BIT_DEPTH_CONV(pixSrcV);
                STORE_NV12_UV(dst, uv_x + i, uv_y, pixDstU, pixDstV);
            }
        }
    }
#else
    const int uv_x = get_global_id(0);
    const int uv_y = get_global_id(1);

    if (uv_x < uvWidth && uv_y < uvHeight) {
        int srcPitch = srcPitchU;
        const TypeIn pixSrcU = LOAD(srcU, uv_x + (cropX>>1), uv_y + (cropY>>1));
        srcPitch = srcPitchV;
        const TypeIn pixSrcV = LOAD(srcV, uv_x + (cropX>>1), uv_y + (cropY>>1));
        const TypeOut pixDstU = BIT_DEPTH_CONV(pixSrcU);
        const TypeOut pixDstV = BIT_DEPTH_CONV(pixSrcV);
        STORE_NV12_UV(dst, uv_x, uv_y, pixDstU, pixDstV);
    }
#endif
}

#if !IMAGE_SRC && !IMAGE_DST && in_bit_depth == 8 && out_bit_depth == 8
// 8bit GPUバッファ向け: YV12 -> NV12 のYコピーとUVインターリーブを1起動へ融合し、
// 1スレッド横16バイト(Y: uint4、UV: uint2 x 2 -> uint4)のコアレス転送で処理する。
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void kernel_crop_yv12_nv12_all(
    __global uchar *restrict dstY, int dstPitchY,
    __global uchar *restrict dstC, int dstPitchC,
    const __global uchar *restrict srcY, int srcPitchY,
    const __global uchar *restrict srcU, const __global uchar *restrict srcV, int srcPitchUV,
    int widthY16, int heightY,
    int cropX, int cropY
) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    const int heightUV = heightY >> 1;
    if (x >= widthY16 || y >= heightY + heightUV) {
        return;
    }
    if (y < heightY) {
        const uint4 val = ((const __global uint4 *)(srcY + (y + cropY) * srcPitchY + cropX))[x];
        ((__global uint4 *)(dstY + y * dstPitchY))[x] = val;
    } else {
        const int uv_y = y - heightY;
        const int srcRowOff = (uv_y + (cropY >> 1)) * srcPitchUV + (cropX >> 1);
        const uchar8 u8 = as_uchar8(((const __global uint2 *)(srcU + srcRowOff))[x]);
        const uchar8 v8 = as_uchar8(((const __global uint2 *)(srcV + srcRowOff))[x]);
        const uchar16 uv = (uchar16)(
            u8.s0, v8.s0, u8.s1, v8.s1, u8.s2, v8.s2, u8.s3, v8.s3,
            u8.s4, v8.s4, u8.s5, v8.s5, u8.s6, v8.s6, u8.s7, v8.s7);
        ((__global uint4 *)(dstC + uv_y * dstPitchC))[x] = as_uint4(uv);
    }
}
#endif

#if !IMAGE_SRC && IMAGE_DST && in_bit_depth == 8 && out_bit_depth == 8 && out_shift == 0
// 8bit GPUバッファ -> GPUイメージ向け: YV12 -> NV12のYコピーとUVインターリーブを1起動へ融合する。
// 隣接スレッドが横ストライド1で1画素ずつwrite_imagefすることで2Dタイル書込を完全コアレス化し、
// 下段のUV領域も左右半分に偶奇行を詰めて無駄スレッドをゼロにする。
__attribute__((reqd_work_group_size(32, 8, 1)))
__kernel void kernel_crop_yv12_nv12_all_img(
    __write_only image2d_t dstY,
    __write_only image2d_t dstC,
    const __global uchar *restrict srcY, int srcPitchY,
    const __global uchar *restrict srcU, const __global uchar *restrict srcV, int srcPitchUV,
    int widthY, int heightY,
    int cropX, int cropY
) {
    const int gx = (int)get_global_id(0);
    const int gy = (int)get_global_id(1);
    if (gx >= widthY) {
        return;
    }
    if (gy < heightY) {
        const uchar py = srcY[(gy + cropY) * srcPitchY + gx + cropX];
        STORE(dstY, gx, gy, py);
    } else {
        const int widthUV = widthY >> 1;
        const int heightUV = heightY >> 1;
        const int halfY = gy - heightY;
        const int odd = (gx >= widthUV) ? 1 : 0;
        const int uv_x = odd ? (gx - widthUV) : gx;
        const int uv_y = (halfY << 1) + odd;
        if (uv_y < heightUV) {
            const int srcUVOff = (uv_y + (cropY >> 1)) * srcPitchUV + uv_x + (cropX >> 1);
            const uchar u = srcU[srcUVOff];
            const uchar v = srcV[srcUVOff];
            STORE_NV12_UV(dstC, uv_x, uv_y, u, v);
        }
    }
}
#endif

__kernel void kernel_crop_c_yv12_yuv444(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,     // 輝度と同じcropを想定
    int cropY,
    int interlaced
) {
    const int src_x = get_global_id(0);
    const int src_y = get_global_id(1);
    const int dst_x = src_x << 1;
    const int dst_y = src_y << 1;

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = src_x + (cropX>>1);
        const int loady = src_y + (cropY>>1);
        // 補間の参照範囲はcrop後の色差領域に限る(CPU側のcrop後の端の複製と同じ)。
        const int cyMin = cropY >> 1;
        const int cxMax = min((cropX >> 1) + ((dstWidth  + 1) >> 1), srcWidth) - 1;
        const int cyMax = min((cropY >> 1) + ((dstHeight + 1) >> 1), srcHeight) - 1;
        if (interlaced) {
            const int x1 = min(loadx+1, cxMax);
            for (int i = 0; i < 2 && dst_y + i < dstHeight; i++) {
                int cur, other, curWeight;
                chroma420_field_rows(cropY + dst_y + i, cyMin, cyMax, &cur, &other, &curWeight);
                const int cur1 = LOAD(src, loadx, cur);
                const int cur2 = LOAD(src, x1, cur);
                const int other1 = LOAD(src, loadx, other);
                const int other2 = LOAD(src, x1, other);
                conv_c_yuv420_yuv444_field_row(dst, dstPitch, dst_x, dst_y + i, cur1, cur2, other1, other2, curWeight);
            }
            return;
        }
        const int pixSrc01 = LOAD(src,     loadx,                max(loady-1, cyMin)          );
        const int pixSrc02 = LOAD(src, min(loadx+1, cxMax), max(loady-1, cyMin)          );
        const int pixSrc11 = LOAD(src,     loadx,                    loady                );
        const int pixSrc12 = LOAD(src, min(loadx+1, cxMax),     loady                );
        const int pixSrc21 = LOAD(src,     loadx,                min(loady+1, cyMax));
        const int pixSrc22 = LOAD(src, min(loadx+1, cxMax), min(loady+1, cyMax));

        conv_c_yuv420_yuv444(dst, dstPitch, dst_x, dst_y, pixSrc01, pixSrc02, pixSrc11, pixSrc12, pixSrc21, pixSrc22);
    }
}

__kernel void kernel_crop_c_yv12_yuv444_f32(
    __global uchar *dst,
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int interlaced
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x < dstWidth && y < dstHeight) {
        // 整数版と同じく、横は偶数位置が色差そのもので奇数位置が2点平均、縦は3:1で補間する。
        const int lumaX = x + cropX;
        const int lumaY = y + cropY;
        const int sx0 = min(lumaX >> 1, srcWidth - 1);
        const int sx1 = (lumaX & 1) ? min(sx0 + 1, min((cropX + dstWidth - 1) >> 1, srcWidth - 1)) : sx0;
        int sy0 = min(lumaY >> 1, srcHeight - 1);
        int sy1 = (lumaY & 1)
            ? min(sy0 + 1, min((cropY + dstHeight - 1) >> 1, srcHeight - 1))
            : max(sy0 - 1, cropY >> 1);
        float wy = 0.25f; // sy1の重み
        if (interlaced) {
            int curWeight;
            chroma420_field_rows(lumaY, cropY >> 1, min((cropY + dstHeight - 1) >> 1, srcHeight - 1), &sy0, &sy1, &curWeight);
            wy = (8 - curWeight) * 0.125f;
        }
        const float v0 = mix(convert_float(LOAD(src, sx0, sy0)), convert_float(LOAD(src, sx0, sy1)), wy);
        const float v1 = mix(convert_float(LOAD(src, sx1, sy0)), convert_float(LOAD(src, sx1, sy1)), wy);
        *(__global float *)(&dst[y * dstPitch + x * sizeof(float)]) = mix(v0, v1, 0.5f) / YUV_SAMPLE_MAX_IN;
    }
}

__kernel void kernel_crop_c_yuv444_yv12(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,     // 輝度と同じcropを想定
    int cropY,
    int interlaced
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int src_x = dst_x << 1;
        const int src_y = dst_y << 1;
        const int loadx = src_x + cropX;
        const int loady = src_y + cropY;
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(dst_y, dstHeight << 1, &first, &second, &weight);
            const int pix1 = LOAD(src, loadx, cropY + first);
            const int pix2 = LOAD(src, loadx, cropY + second);
            const TypeOut fieldPix = CONV_BIT_DEPTH_OUT(pix1 * weight + pix2 * (4 - weight), 2);
            STORE(dst, dst_x, dst_y, fieldPix);
            return;
        }
        const int pixSrc00 = LOAD(src, loadx+0, loady+0);
        const int pixSrc10 = LOAD(src, loadx+0, loady+1);
        const TypeOut pixDst = BIT_DEPTH_CONV_AVG(pixSrc00, pixSrc10);
        STORE(dst, dst_x, dst_y, pixDst);
    }
}

__kernel void kernel_crop_c_yuv444_f32_yv12(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
    __global uchar *src,
    int srcPitch,
    int cropX,
    int cropY,
    int interlaced
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x < dstWidth && y < dstHeight) {
        const int sx = (x << 1) + cropX;
        int sy = (y << 1) + cropY;
        int sy1 = sy + 1;
        float wy = 0.5f; // sy1の重み
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(y, dstHeight << 1, &first, &second, &weight);
            sy = cropY + first;
            sy1 = cropY + second;
            wy = (4 - weight) * 0.25f;
        }
        const float v00 = *(__global float *)(&src[sy * srcPitch + (sx + 0) * sizeof(float)]);
        const float v01 = *(__global float *)(&src[sy * srcPitch + (sx + 1) * sizeof(float)]);
        const float v10 = *(__global float *)(&src[sy1 * srcPitch + (sx + 0) * sizeof(float)]);
        const float v11 = *(__global float *)(&src[sy1 * srcPitch + (sx + 1) * sizeof(float)]);
        STORE(dst, x, y, encode_yuv_sample(mix((v00 + v01) * 0.5f, (v10 + v11) * 0.5f, wy)));
    }
}

#define mat(i,j) (pmat[i*3+j])

float3 conv_rgb_yuv(const float3 rgb, const int matrix) {
    const float mat_bt601[9] = {
        0.299f, 0.587f, 0.114f,
        -0.168735892f, -0.331264108f, 0.5f,
        0.5f, -0.418687589f, -0.081312411f
    };
    // U = (B-Y)/(2(1-Kb)), V = (R-Y)/(2(1-Kr))。
    const float mat_bt709[9] = {
        0.2126f, 0.7152f, 0.0722f,
        -0.114572106f, -0.385427894f, 0.5f,
        0.5f, -0.454152908f, -0.045847092f
    };
    const float mat_bt2020[9] = {
        0.2627f, 0.678f, 0.0593f,
        -0.139630063f, -0.360369937f, 0.5f,
        0.5f, -0.459785705f, -0.040214295f
    };
    const float mat_st240m[9] = {
        0.212f, 0.701f, 0.087f,
        -0.116100767f, -0.383899233f, 0.5f,
        0.5f, -0.444796954f, -0.055203046f
    };
    const float *pmat = mat_bt601;
    switch (matrix) {
        case RGY_MATRIX_BT709: pmat = mat_bt709; break;
        case RGY_MATRIX_BT2020_NCL:
        case RGY_MATRIX_BT2020_CL: pmat = mat_bt2020; break;
        case RGY_MATRIX_ST240_M: pmat = mat_st240m; break;
        case RGY_MATRIX_ST170_M:
        default: break;
    };

    float3 yuv;
    yuv.x = mat(0,0) * rgb.x + mat(0,1) * rgb.y + mat(0,2) * rgb.z;
    yuv.y = mat(1,0) * rgb.x + mat(1,1) * rgb.y + mat(1,2) * rgb.z;
    yuv.z = mat(2,0) * rgb.x + mat(2,1) * rgb.y + mat(2,2) * rgb.z;
    return yuv;
}

float3 conv_yuv_rgb(const float3 yuv, const int matrix) {
    const float mat_bt601[9] = {
        1.0f, 0.0f, 1.402f,
        1.0f, -0.344136286f, -0.714136286f,
        1.0f, 1.772f, 0.0f
    };
    // R = Y + 2(1-Kr)V, B = Y + 2(1-Kb)U。
    const float mat_bt709[9] = {
        1.0f, 0.0f, 1.5748f,
        1.0f, -0.187324273f, -0.468124273f,
        1.0f, 1.8556f, 0.0f
    };
    const float mat_bt2020[9] = {
        1.0f, 0.0f, 1.4746f,
        1.0f, -0.164553127f, -0.571353127f,
        1.0f, 1.8814f, 0.0f
    };
    const float mat_st240m[9] = {
        1.0f, 0.0f, 1.576f,
        1.0f, -0.226621969f, -0.476621969f,
        1.0f, 1.826f, 0.0f
    };
    const float *pmat = mat_bt601;
    switch (matrix) {
        case RGY_MATRIX_BT709: pmat = mat_bt709; break;
        case RGY_MATRIX_BT2020_NCL:
        case RGY_MATRIX_BT2020_CL: pmat = mat_bt2020; break;
        case RGY_MATRIX_ST240_M: pmat = mat_st240m; break;
        case RGY_MATRIX_ST170_M:
        default: break;
    };

    float3 rgb;
    rgb.x = mat(0,0) * yuv.x + mat(0,1) * yuv.y + mat(0,2) * yuv.z;
    rgb.y = mat(1,0) * yuv.x + mat(1,1) * yuv.y + mat(1,2) * yuv.z;
    rgb.z = mat(2,0) * yuv.x + mat(2,1) * yuv.y + mat(2,2) * yuv.z;
    return rgb;
}

#undef mat

TypeOut scaleRGBFloatToPix(float x) {
    if (out_bit_depth == 32) {
        return x;
    }
    const float range = (float)((1ll << out_bit_depth) - 1);
    return (TypeOut)clamp(x * range + 0.5f, 0.0f, (float)(1ll << (out_bit_depth)) - 0.5f);
}

TypeOut scaleYFloatToPix(float x) {
    if (out_bit_depth == 32) {
        return x;
    }
    const float range = (float)(219 << (out_bit_depth - 8));
    const float offset = (float)(16 << (out_bit_depth - 8));
    return (TypeOut)clamp(x * range + offset + 0.5f, 0.0f, (float)(1ll << (out_bit_depth)) - 0.5f);
}

TypeOut scaleYFloatToPixRange(float x, int fullRange) {
    if (!fullRange) return scaleYFloatToPix(x);
    if (out_bit_depth == 32) return x;
    const float range = (float)((1ll << out_bit_depth) - 1);
    return (TypeOut)clamp(x * range + 0.5f, 0.0f, range);
}

TypeOut scaleUVFloatToPix(float x) {
    if (out_bit_depth == 32) {
        return x;
    }
    const float range = (float)(224 << (out_bit_depth - 8));
    const float offset = (float)(1 << (out_bit_depth - 1));
    return (TypeOut)clamp(x * range + offset + 0.5f, 0.0f, (float)(1ll << (out_bit_depth)) - 0.5f);
}

TypeOut scaleUVFloatToPixRange(float x, int fullRange) {
    if (!fullRange) return scaleUVFloatToPix(x);
    if (out_bit_depth == 32) return x;
    const float range = (float)((1ll << out_bit_depth) - 1);
    const float offset = (float)(1 << (out_bit_depth - 1));
    return (TypeOut)clamp(x * range + offset + 0.5f, 0.0f, range);
}

float scaleRGBPixToFloat(TypeIn x) {
    if (in_bit_depth == 32) {
        return x;
    }
    const float range = (float)((1ll << in_bit_depth) - 1);
    const float range_inv = 1.0f / range;
    return clamp((float)x * range_inv, 0.0f, 1.0f);
}

float scaleYPixToFloat(TypeIn x) {
    if (in_bit_depth == 32) {
        return x;
    }
    const float range = (float)(219 << (in_bit_depth - 8));
    const float offset = (float)(16 << (in_bit_depth - 8));
    const float range_inv = 1.0f / range;
    const float offset_inv = -offset * (1.0f / range);
    return clamp((float)x * range_inv + offset_inv, 0.0f, 1.0f);
}

float scaleUVPixToFloat(TypeIn x) {
    if (in_bit_depth == 32) {
        return x;
    }
    const float range = (float)(224 << (in_bit_depth - 8));
    const float offset = (float)(1 << (in_bit_depth - 1));
    const float range_inv = 1.0f / range;
    const float offset_inv = -offset * (1.0f / range);
    return clamp((float)x * range_inv + offset_inv, -0.5f, 0.5f);
}

float3 make_float_yuv3(TypeIn y, TypeIn u, TypeIn v) {
    if (in_bit_depth == 32) {
        return (float3)(y, u, v);
    }
    return (float3)(
        scaleYPixToFloat(y),
        scaleUVPixToFloat(u),
        scaleUVPixToFloat(v));
}

float3 make_float_yuv3_range(TypeIn y, TypeIn u, TypeIn v, int fullRange) {
    if (!fullRange) return make_float_yuv3(y, u, v);
    if (in_bit_depth == 32) return (float3)(y, u, v);
    const float range = (float)((1ll << in_bit_depth) - 1);
    const float offset = (float)(1 << (in_bit_depth - 1));
    return (float3)(
        clamp((float)y / range, 0.0f, 1.0f),
        clamp(((float)u - offset) / range, -0.5f, 0.5f),
        clamp(((float)v - offset) / range, -0.5f, 0.5f));
}

float3 make_float_rgb3(TypeIn r, TypeIn g, TypeIn b) {
    if (in_bit_depth == 32) {
        return (float3)(r, g, b);
    }
    return (float3)(
        scaleRGBPixToFloat(r),
        scaleRGBPixToFloat(g),
        scaleRGBPixToFloat(b));
}

float3 make_float_rgb3_from_TypeIn4(TypeIn4 rgb) {
    if (in_bit_depth == 32) {
        return (float3)(rgb.x, rgb.y, rgb.z);
    }
    return (float3)(
        scaleRGBPixToFloat(rgb.x),
        scaleRGBPixToFloat(rgb.y),
        scaleRGBPixToFloat(rgb.z));
}

TypeIn4 bgr3_to_rgb3(TypeIn4 bgr) {
    return (TypeIn4)(bgr.z, bgr.y, bgr.x, bgr.w);
}

TypeIn4 gbr3_to_rgb3(TypeIn4 gbr) {
    return (TypeIn4)(gbr.y, gbr.z, gbr.x, gbr.w);
}

TypeIn4 rbg3_to_rgb3(TypeIn4 rbg) {
    return (TypeIn4)(rbg.x, rbg.z, rbg.y, rbg.w);
}

TypeOut4 rgb3_to_bgr3(TypeOut4 rgb) {
    return (TypeOut4)(rgb.z, rgb.y, rgb.x, rgb.w);
}

TypeOut4 rgb3_to_gbr3(TypeOut4 rgb) {
    return (TypeOut4)(rgb.y, rgb.z, rgb.x, rgb.w);
}

TypeOut4 rgb3_to_rbg3(TypeOut4 rgb) {
    return (TypeOut4)(rgb.x, rgb.z, rgb.y, rgb.w);
}

TypeIn4 rgb_packed_to_rgb3(TypeIn4 rgb_packed, int rgb_order) {
    switch (rgb_order) {
        case RGB_ORDER_BGR: return bgr3_to_rgb3(rgb_packed);
        case RGB_ORDER_GBR: return gbr3_to_rgb3(rgb_packed);
        case RGB_ORDER_RBG: return rbg3_to_rgb3(rgb_packed);
        case RGB_ORDER_RGB:
        default: return rgb_packed;
    }
}

TypeOut4 rgb3_to_rgb_packed(TypeOut4 rgb3, int rgb_order) {
    switch (rgb_order) {
        case RGB_ORDER_BGR: return rgb3_to_bgr3(rgb3);
        case RGB_ORDER_GBR: return rgb3_to_gbr3(rgb3);
        case RGB_ORDER_RBG: return rgb3_to_rbg3(rgb3);
        case RGB_ORDER_RGB: 
        default: return rgb3;
    }
}

void crop_rgb_packed_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int rgb_order
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        const TypeIn4 pixSrcRGB = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, loady), rgb_order);
        float3 yuv = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB), matrix);
        int dstPitch = dstPitchY;
        STORE(dstY, dst_x, dst_y, scaleYFloatToPix(yuv.x));
        dstPitch = dstPitchU;
        STORE(dstU, dst_x, dst_y, scaleUVFloatToPix(yuv.y));
        dstPitch = dstPitchV;
        STORE(dstV, dst_x, dst_y, scaleUVFloatToPix(yuv.z));
    }
}

__kernel void kernel_crop_rgb32_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix
) {
    crop_rgb_packed_yuv444(dstY, dstU, dstV, dstPitchY, dstPitchU, dstPitchV, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_RGB);
}

__kernel void kernel_crop_bgr32_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix
) {
    crop_rgb_packed_yuv444(dstY, dstU, dstV, dstPitchY, dstPitchU, dstPitchV, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_BGR);
}

__kernel void kernel_crop_gbr32_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix
) {
    crop_rgb_packed_yuv444(dstY, dstU, dstV, dstPitchY, dstPitchU, dstPitchV, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_GBR);
}

__kernel void kernel_crop_rbg32_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix
) {
    crop_rgb_packed_yuv444(dstY, dstU, dstV, dstPitchY, dstPitchU, dstPitchV, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_RBG);
}

// インタレのRGB→420で、色差行(cy)の色差を同じフィールドの2行(左の列)から作る。重みは444→420と同じ。
inline float2 mix_field_chroma(const float3 firstYuv, const float3 secondYuv, const int firstWeight) {
    return (firstYuv.yz * (float)firstWeight + secondYuv.yz * (float)(4 - firstWeight)) * 0.25f;
}

void crop_rgb_packed_yv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int rgb_order,
    int interlaced
) {
    const int dstC_x = get_global_id(0);
    const int dstC_y = get_global_id(1);
    const int dstY_x = dstC_x << 1;
    const int dstY_y = dstC_y << 1;

    if (dstY_x + 1 < dstWidth && dstY_y + 1 < dstHeight) {
        const int loadx = dstY_x + cropX;
        const int loady = dstY_y + cropY;
        const TypeIn4 pixSrcRGB00 = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx+0, loady+0), rgb_order) ;
        const TypeIn4 pixSrcRGB01 = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx+1, loady+0), rgb_order);
        const TypeIn4 pixSrcRGB10 = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx+0, loady+1), rgb_order);
        const TypeIn4 pixSrcRGB11 = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx+1, loady+1), rgb_order);
        const float3 yuv00 = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB00), matrix);
        const float3 yuv01 = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB01), matrix);
        const float3 yuv10 = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB10), matrix);
        const float3 yuv11 = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB11), matrix);
        int dstPitch = dstPitchY;
        STORE(dstY, dstY_x+0, dstY_y+0, scaleYFloatToPix(yuv00.x));
        STORE(dstY, dstY_x+1, dstY_y+0, scaleYFloatToPix(yuv01.x));
        STORE(dstY, dstY_x+0, dstY_y+1, scaleYFloatToPix(yuv10.x));
        STORE(dstY, dstY_x+1, dstY_y+1, scaleYFloatToPix(yuv11.x));
        // 色差の位置はCPU版の444→420と同じ左の列とし、縦の2点を平均する。
        float2 chroma = (yuv00.yz + yuv10.yz) * 0.5f;
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(dstC_y, dstHeight, &first, &second, &weight);
            const float3 yuvFirst  = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, cropY + first),  rgb_order)), matrix);
            const float3 yuvSecond = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, cropY + second), rgb_order)), matrix);
            chroma = mix_field_chroma(yuvFirst, yuvSecond, weight);
        }
        const TypeOut pixU = scaleUVFloatToPix(chroma.x);
        const TypeOut pixV = scaleUVFloatToPix(chroma.y);
        dstPitch = dstPitchU;
        STORE(dstU, dstC_x, dstC_y, pixU);
        dstPitch = dstPitchV;
        STORE(dstV, dstC_x, dstC_y, pixV);
    }
}

__kernel void kernel_crop_rgb32_yv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int interlaced
) {
    crop_rgb_packed_yv12(dstY, dstU, dstV, dstPitchY, dstPitchU, dstPitchV, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_RGB, interlaced);
}

__kernel void kernel_crop_bgr32_yv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int interlaced
) {
    crop_rgb_packed_yv12(dstY, dstU, dstV, dstPitchY, dstPitchU, dstPitchV, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_BGR, interlaced);
}

__kernel void kernel_crop_gbr32_yv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int interlaced
) {
    crop_rgb_packed_yv12(dstY, dstU, dstV, dstPitchY, dstPitchU, dstPitchV, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_GBR, interlaced);
}

__kernel void kernel_crop_rbg32_yv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int interlaced
) {
    crop_rgb_packed_yv12(dstY, dstU, dstV, dstPitchY, dstPitchU, dstPitchV, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_RBG, interlaced);
}

void crop_rgb_packed_nv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstC,
#else
    __global uchar *dstY,
    __global uchar *dstC,
#endif
    int dstPitchY,
    int dstPitchC,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int rgb_order,
    int interlaced
) {
    const int dstC_x = get_global_id(0);
    const int dstC_y = get_global_id(1);
    const int dstY_x = dstC_x << 1;
    const int dstY_y = dstC_y << 1;

    if (dstY_x < dstWidth && dstY_y < dstHeight) {
        const int loadx = dstY_x + cropX;
        const int loady = dstY_y + cropY;
        const TypeIn4 pixSrcRGB00 = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx+0, loady+0), rgb_order);
        const TypeIn4 pixSrcRGB01 = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx+1, loady+0), rgb_order);
        const TypeIn4 pixSrcRGB10 = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx+0, loady+1), rgb_order);
        const TypeIn4 pixSrcRGB11 = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx+1, loady+1), rgb_order);
        const float3 yuv00 = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB00), matrix);
        const float3 yuv01 = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB01), matrix);
        const float3 yuv10 = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB10), matrix);
        const float3 yuv11 = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(pixSrcRGB11), matrix);
        int dstPitch = dstPitchY;
        STORE(dstY, dstY_x+0, dstY_y+0, scaleYFloatToPix(yuv00.x));
        STORE(dstY, dstY_x+1, dstY_y+0, scaleYFloatToPix(yuv01.x));
        STORE(dstY, dstY_x+0, dstY_y+1, scaleYFloatToPix(yuv10.x));
        STORE(dstY, dstY_x+1, dstY_y+1, scaleYFloatToPix(yuv11.x));
        // 色差の位置はCPU版の444→420と同じ左の列とし、縦の2点を平均する。
        float2 chroma = (yuv00.yz + yuv10.yz) * 0.5f;
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(dstC_y, dstHeight, &first, &second, &weight);
            const float3 yuvFirst  = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, cropY + first),  rgb_order)), matrix);
            const float3 yuvSecond = conv_rgb_yuv(make_float_rgb3_from_TypeIn4(rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, cropY + second), rgb_order)), matrix);
            chroma = mix_field_chroma(yuvFirst, yuvSecond, weight);
        }
        const TypeOut pixU = scaleUVFloatToPix(chroma.x);
        const TypeOut pixV = scaleUVFloatToPix(chroma.y);
        dstPitch = dstPitchC;
        STORE_NV12_UV(dstC, dstC_x, dstC_y, pixU, pixV);
    }
}

__kernel void kernel_crop_rgb32_nv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstC,
#else
    __global uchar *dstY,
    __global uchar *dstC,
#endif
    int dstPitchY,
    int dstPitchC,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int interlaced
) {
    crop_rgb_packed_nv12(dstY, dstC, dstPitchY, dstPitchC, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_RGB, interlaced);
}

__kernel void kernel_crop_bgr32_nv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstC,
#else
    __global uchar *dstY,
    __global uchar *dstC,
#endif
    int dstPitchY,
    int dstPitchC,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int interlaced
) {
    crop_rgb_packed_nv12(dstY, dstC, dstPitchY, dstPitchC, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_BGR, interlaced);
}

__kernel void kernel_crop_gbr32_nv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstC,
#else
    __global uchar *dstY,
    __global uchar *dstC,
#endif
    int dstPitchY,
    int dstPitchC,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int interlaced
) {
    crop_rgb_packed_nv12(dstY, dstC, dstPitchY, dstPitchC, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_GBR, interlaced);
}

__kernel void kernel_crop_rbg32_nv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstC,
#else
    __global uchar *dstY,
    __global uchar *dstC,
#endif
    int dstPitchY,
    int dstPitchC,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int interlaced
) {
    crop_rgb_packed_nv12(dstY, dstC, dstPitchY, dstPitchC, dstWidth, dstHeight, src, srcPitch, srcWidth, srcHeight, cropX, cropY, matrix, RGB_ORDER_RBG, interlaced);
}

__kernel void kernel_crop_rgb_yv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcR,
    __read_only image2d_t srcG,
    __read_only image2d_t srcB,
#else
    __global uchar *srcR,
    __global uchar *srcG,
    __global uchar *srcB,
#endif
    int srcPitchR,
    int srcPitchG,
    int srcPitchB,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int fullRange,
    int interlaced
) {
    const int dstC_x = get_global_id(0);
    const int dstC_y = get_global_id(1);
    const int dstY_x = dstC_x << 1;
    const int dstY_y = dstC_y << 1;

    if (dstY_x+1 < dstWidth && dstY_y+1 < dstHeight) {
        const int loadx = dstY_x + cropX;
        const int loady = dstY_y + cropY;
        int srcPitch = srcPitchR;
        const TypeIn pixSrcR00 = LOAD(srcR, loadx+0, loady+0);
        const TypeIn pixSrcR01 = LOAD(srcR, loadx+1, loady+0);
        const TypeIn pixSrcR10 = LOAD(srcR, loadx+0, loady+1);
        const TypeIn pixSrcR11 = LOAD(srcR, loadx+1, loady+1);
        srcPitch = srcPitchG;
        const TypeIn pixSrcG00 = LOAD(srcG, loadx+0, loady+0);
        const TypeIn pixSrcG01 = LOAD(srcG, loadx+1, loady+0);
        const TypeIn pixSrcG10 = LOAD(srcG, loadx+0, loady+1);
        const TypeIn pixSrcG11 = LOAD(srcG, loadx+1, loady+1);
        srcPitch = srcPitchB;
        const TypeIn pixSrcB00 = LOAD(srcB, loadx+0, loady+0);
        const TypeIn pixSrcB01 = LOAD(srcB, loadx+1, loady+0);
        const TypeIn pixSrcB10 = LOAD(srcB, loadx+0, loady+1);
        const TypeIn pixSrcB11 = LOAD(srcB, loadx+1, loady+1);
        const float3 rgb00 = make_float_rgb3(pixSrcR00, pixSrcG00, pixSrcB00);
        const float3 rgb01 = make_float_rgb3(pixSrcR01, pixSrcG01, pixSrcB01);
        const float3 rgb10 = make_float_rgb3(pixSrcR10, pixSrcG10, pixSrcB10);
        const float3 rgb11 = make_float_rgb3(pixSrcR11, pixSrcG11, pixSrcB11);
        const float3 yuv00 = conv_rgb_yuv(rgb00, matrix);
        const float3 yuv01 = conv_rgb_yuv(rgb01, matrix);
        const float3 yuv10 = conv_rgb_yuv(rgb10, matrix);
        const float3 yuv11 = conv_rgb_yuv(rgb11, matrix);
        int dstPitch = dstPitchY;
        STORE(dstY, dstY_x+0, dstY_y+0, scaleYFloatToPixRange(yuv00.x, fullRange));
        STORE(dstY, dstY_x+1, dstY_y+0, scaleYFloatToPixRange(yuv01.x, fullRange));
        STORE(dstY, dstY_x+0, dstY_y+1, scaleYFloatToPixRange(yuv10.x, fullRange));
        STORE(dstY, dstY_x+1, dstY_y+1, scaleYFloatToPixRange(yuv11.x, fullRange));
        // 色差の位置はCPU版の444→420と同じ左の列とし、縦の2点を平均する。
        float2 chroma = (yuv00.yz + yuv10.yz) * 0.5f;
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(dstC_y, dstHeight, &first, &second, &weight);
            srcPitch = srcPitchR;
            const TypeIn pixR1 = LOAD(srcR, loadx, cropY + first);
            const TypeIn pixR2 = LOAD(srcR, loadx, cropY + second);
            srcPitch = srcPitchG;
            const TypeIn pixG1 = LOAD(srcG, loadx, cropY + first);
            const TypeIn pixG2 = LOAD(srcG, loadx, cropY + second);
            srcPitch = srcPitchB;
            const TypeIn pixB1 = LOAD(srcB, loadx, cropY + first);
            const TypeIn pixB2 = LOAD(srcB, loadx, cropY + second);
            chroma = mix_field_chroma(
                conv_rgb_yuv(make_float_rgb3(pixR1, pixG1, pixB1), matrix),
                conv_rgb_yuv(make_float_rgb3(pixR2, pixG2, pixB2), matrix), weight);
        }
        dstPitch = dstPitchU;
        STORE(dstU, dstC_x, dstC_y, scaleUVFloatToPixRange(chroma.x, fullRange));
        dstPitch = dstPitchV;
        STORE(dstV, dstC_x, dstC_y, scaleUVFloatToPixRange(chroma.y, fullRange));
    }
}

__kernel void kernel_crop_rgb_nv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstC,
#else
    __global uchar *dstY,
    __global uchar *dstC,
#endif
    int dstPitchY,
    int dstPitchC,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcR,
    __read_only image2d_t srcG,
    __read_only image2d_t srcB,
#else
    __global uchar *srcR,
    __global uchar *srcG,
    __global uchar *srcB,
#endif
    int srcPitchR,
    int srcPitchG,
    int srcPitchB,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int fullRange,
    int interlaced
) {
    const int dstC_x = get_global_id(0);
    const int dstC_y = get_global_id(1);
    const int dstY_x = dstC_x << 1;
    const int dstY_y = dstC_y << 1;

    if (dstY_x+1 < dstWidth && dstY_y+1 < dstHeight) {
        const int loadx = dstY_x + cropX;
        const int loady = dstY_y + cropY;
        int srcPitch = srcPitchR;
        const TypeIn pixSrcR00 = LOAD(srcR, loadx+0, loady+0);
        const TypeIn pixSrcR01 = LOAD(srcR, loadx+1, loady+0);
        const TypeIn pixSrcR10 = LOAD(srcR, loadx+0, loady+1);
        const TypeIn pixSrcR11 = LOAD(srcR, loadx+1, loady+1);
        srcPitch = srcPitchG;
        const TypeIn pixSrcG00 = LOAD(srcG, loadx+0, loady+0);
        const TypeIn pixSrcG01 = LOAD(srcG, loadx+1, loady+0);
        const TypeIn pixSrcG10 = LOAD(srcG, loadx+0, loady+1);
        const TypeIn pixSrcG11 = LOAD(srcG, loadx+1, loady+1);
        srcPitch = srcPitchB;
        const TypeIn pixSrcB00 = LOAD(srcB, loadx+0, loady+0);
        const TypeIn pixSrcB01 = LOAD(srcB, loadx+1, loady+0);
        const TypeIn pixSrcB10 = LOAD(srcB, loadx+0, loady+1);
        const TypeIn pixSrcB11 = LOAD(srcB, loadx+1, loady+1);
        const float3 rgb00 = make_float_rgb3(pixSrcR00, pixSrcG00, pixSrcB00);
        const float3 rgb01 = make_float_rgb3(pixSrcR01, pixSrcG01, pixSrcB01);
        const float3 rgb10 = make_float_rgb3(pixSrcR10, pixSrcG10, pixSrcB10);
        const float3 rgb11 = make_float_rgb3(pixSrcR11, pixSrcG11, pixSrcB11);
        const float3 yuv00 = conv_rgb_yuv(rgb00, matrix);
        const float3 yuv01 = conv_rgb_yuv(rgb01, matrix);
        const float3 yuv10 = conv_rgb_yuv(rgb10, matrix);
        const float3 yuv11 = conv_rgb_yuv(rgb11, matrix);
        int dstPitch = dstPitchY;
        STORE(dstY, dstY_x+0, dstY_y+0, scaleYFloatToPixRange(yuv00.x, fullRange));
        STORE(dstY, dstY_x+1, dstY_y+0, scaleYFloatToPixRange(yuv01.x, fullRange));
        STORE(dstY, dstY_x+0, dstY_y+1, scaleYFloatToPixRange(yuv10.x, fullRange));
        STORE(dstY, dstY_x+1, dstY_y+1, scaleYFloatToPixRange(yuv11.x, fullRange));
        // 色差の位置はCPU版の444→420と同じ左の列とし、縦の2点を平均する。
        float2 chroma = (yuv00.yz + yuv10.yz) * 0.5f;
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(dstC_y, dstHeight, &first, &second, &weight);
            srcPitch = srcPitchR;
            const TypeIn pixR1 = LOAD(srcR, loadx, cropY + first);
            const TypeIn pixR2 = LOAD(srcR, loadx, cropY + second);
            srcPitch = srcPitchG;
            const TypeIn pixG1 = LOAD(srcG, loadx, cropY + first);
            const TypeIn pixG2 = LOAD(srcG, loadx, cropY + second);
            srcPitch = srcPitchB;
            const TypeIn pixB1 = LOAD(srcB, loadx, cropY + first);
            const TypeIn pixB2 = LOAD(srcB, loadx, cropY + second);
            chroma = mix_field_chroma(
                conv_rgb_yuv(make_float_rgb3(pixR1, pixG1, pixB1), matrix),
                conv_rgb_yuv(make_float_rgb3(pixR2, pixG2, pixB2), matrix), weight);
        }
        dstPitch = dstPitchC;
        const TypeOut pixU = scaleUVFloatToPixRange(chroma.x, fullRange);
        const TypeOut pixV = scaleUVFloatToPixRange(chroma.y, fullRange);
        STORE_NV12_UV(dstC, dstC_x, dstC_y, pixU, pixV);
    }
}

__kernel void kernel_crop_rgb_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcR,
    __read_only image2d_t srcG,
    __read_only image2d_t srcB,
#else
    __global uchar *srcR,
    __global uchar *srcG,
    __global uchar *srcB,
#endif
    int srcPitchR,
    int srcPitchG,
    int srcPitchB,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchR;
        const TypeIn pixSrcR = LOAD(srcR, loadx, loady);
        srcPitch = srcPitchG;
        const TypeIn pixSrcG = LOAD(srcG, loadx, loady);
        srcPitch = srcPitchB;
        const TypeIn pixSrcB = LOAD(srcB, loadx, loady);
        const float3 rgb = make_float_rgb3(pixSrcR, pixSrcG, pixSrcB);
        const float3 yuv = conv_rgb_yuv(rgb, matrix);
        int dstPitch = dstPitchY;
        STORE(dstY, dst_x, dst_y, scaleYFloatToPix(yuv.x));
        dstPitch = dstPitchU;
        STORE(dstU, dst_x, dst_y, scaleUVFloatToPix(yuv.y));
        dstPitch = dstPitchV;
        STORE(dstV, dst_x, dst_y, scaleUVFloatToPix(yuv.z));
    }
}

__kernel void kernel_crop_yv12_rgb(
#if IMAGE_DST
    __write_only image2d_t dstR,
    __write_only image2d_t dstG,
    __write_only image2d_t dstB,
#else
    __global uchar *dstR,
    __global uchar *dstG,
    __global uchar *dstB,
#endif
    int dstPitchR,
    int dstPitchG,
    int dstPitchB,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcY,
    __read_only image2d_t srcU,
    __read_only image2d_t srcV,
#else
    __global uchar *srcY,
    __global uchar *srcU,
    __global uchar *srcV,
#endif
    int srcPitchY,
    int srcPitchU,
    int srcPitchV,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int fullRange,
    int chroma420Interpolate,
    int interlaced
) {
    const int dstC_x = get_global_id(0);
    const int dstC_y = get_global_id(1);
    const int dstY_x = dstC_x << 1;
    const int dstY_y = dstC_y << 1;

    if (dstY_x < dstWidth && dstY_y < dstHeight) {
        int loadx = dstY_x + cropX;
        int loady = dstY_y + cropY;
        int srcPitch = srcPitchY;
        const TypeIn pixSrcY11 = LOAD(srcY, loadx+0, loady+0);
        const TypeIn pixSrcY12 = LOAD(srcY, loadx+1, loady+0);
        const TypeIn pixSrcY21 = LOAD(srcY, loadx+0, loady+1);
        const TypeIn pixSrcY22 = LOAD(srcY, loadx+1, loady+1);

        const int srcWidthUV  = srcWidth  >> 1;
        const int srcHeightUV = srcHeight >> 1;
        // 色差の参照範囲はcrop後の領域に限る(CPU側の420→444と同じ端の複製)。dstWidth/dstHeightは出力の輝度のサイズ。
        const int cxMax = min((cropX >> 1) + (dstWidth  >> 1), srcWidthUV ) - 1;
        const int cyMin = cropY >> 1;
        const int cyMax = min((cropY >> 1) + (dstHeight >> 1), srcHeightUV) - 1;
        loadx = dstC_x + (cropX>>1);
        loady = dstC_y + (cropY>>1);
        srcPitch = srcPitchU;
        const int pixSrcU01 = LOAD(srcU,     loadx,                  max(loady-1, cyMin)          );
        const int pixSrcU02 = LOAD(srcU, min(loadx+1, cxMax), max(loady-1, cyMin)          );
        const int pixSrcU11 = LOAD(srcU,     loadx,                      loady                );
        const int pixSrcU12 = LOAD(srcU, min(loadx+1, cxMax),     loady                );
        const int pixSrcU21 = LOAD(srcU,     loadx,                  min(loady+1, cyMax));
        const int pixSrcU22 = LOAD(srcU, min(loadx+1, cxMax), min(loady+1, cyMax));

        int pixTmpU11, pixTmpU12, pixTmpU21, pixTmpU22;
        if (chroma420Interpolate) {
            yuv420_yuv444_no_bitdepth_change(
                &pixTmpU11, &pixTmpU12, &pixTmpU21, &pixTmpU22,
                pixSrcU01, pixSrcU02, pixSrcU11, pixSrcU12, pixSrcU21, pixSrcU22);
        } else {
            pixTmpU11 = pixSrcU11;
            pixTmpU12 = pixSrcU11;
            pixTmpU21 = pixTmpU11;
            pixTmpU22 = pixTmpU11;
        }

        srcPitch = srcPitchV;
        const int pixSrcV01 = LOAD(srcV,     loadx,                  max(loady-1, cyMin)          );
        const int pixSrcV02 = LOAD(srcV, min(loadx+1, cxMax), max(loady-1, cyMin)          );
        const int pixSrcV11 = LOAD(srcV,     loadx,                      loady                );
        const int pixSrcV12 = LOAD(srcV, min(loadx+1, cxMax),     loady                );
        const int pixSrcV21 = LOAD(srcV,     loadx,                  min(loady+1, cyMax));
        const int pixSrcV22 = LOAD(srcV, min(loadx+1, cxMax), min(loady+1, cyMax));

        int pixTmpV11, pixTmpV12, pixTmpV21, pixTmpV22;
        if (chroma420Interpolate) {
            yuv420_yuv444_no_bitdepth_change(
                &pixTmpV11, &pixTmpV12, &pixTmpV21, &pixTmpV22,
                pixSrcV01, pixSrcV02, pixSrcV11, pixSrcV12, pixSrcV21, pixSrcV22);
        } else {
            pixTmpV11 = pixSrcV11;
            pixTmpV12 = pixSrcV11;
            pixTmpV21 = pixTmpV11;
            pixTmpV22 = pixTmpV11;
        }

        if (interlaced) {
            const int x1 = min(loadx+1, cxMax);
            for (int i = 0; i < 2; i++) {
                int cur, other, curWeight;
                chroma420_field_rows(cropY + dstY_y + i, cyMin, cyMax, &cur, &other, &curWeight);
                if (!chroma420Interpolate) curWeight = 8;
                TypeIn curU1, curV1, curU2, curV2, otherU1, otherV1, otherU2, otherV2;
                int srcPitch = srcPitchU;
                curU1 = LOAD(srcU, loadx, cur);
                curU2 = LOAD(srcU, x1, cur);
                otherU1 = LOAD(srcU, loadx, other);
                otherU2 = LOAD(srcU, x1, other);
                srcPitch = srcPitchV;
                curV1 = LOAD(srcV, loadx, cur);
                curV2 = LOAD(srcV, x1, cur);
                otherV1 = LOAD(srcV, loadx, other);
                otherV2 = LOAD(srcV, x1, other);
                int *pixU1 = (i == 0) ? &pixTmpU11 : &pixTmpU21;
                int *pixU2 = (i == 0) ? &pixTmpU12 : &pixTmpU22;
                int *pixV1 = (i == 0) ? &pixTmpV11 : &pixTmpV21;
                int *pixV2 = (i == 0) ? &pixTmpV12 : &pixTmpV22;
                yuv420_yuv444_field_row_no_bitdepth_change(pixU1, pixU2, curU1, curU2, otherU1, otherU2, curWeight);
                yuv420_yuv444_field_row_no_bitdepth_change(pixV1, pixV2, curV1, curV2, otherV1, otherV2, curWeight);
                // 補間しない場合は横も左の色差をそのまま使う。
                if (!chroma420Interpolate) {
                    *pixU2 = *pixU1;
                    *pixV2 = *pixV1;
                }
            }
        }

        const float3 yuv11 = make_float_yuv3_range(pixSrcY11, pixTmpU11, pixTmpV11, fullRange);
        const float3 yuv12 = make_float_yuv3_range(pixSrcY12, pixTmpU12, pixTmpV12, fullRange);
        const float3 yuv21 = make_float_yuv3_range(pixSrcY21, pixTmpU21, pixTmpV21, fullRange);
        const float3 yuv22 = make_float_yuv3_range(pixSrcY22, pixTmpU22, pixTmpV22, fullRange);

        const float3 rgb11 = conv_yuv_rgb(yuv11, matrix);
        const float3 rgb12 = conv_yuv_rgb(yuv12, matrix);
        const float3 rgb21 = conv_yuv_rgb(yuv21, matrix);
        const float3 rgb22 = conv_yuv_rgb(yuv22, matrix);

        int dstPitch = dstPitchR;
        STORE(dstR, dstY_x+0, dstY_y+0, scaleRGBFloatToPix(rgb11.x));
        STORE(dstR, dstY_x+1, dstY_y+0, scaleRGBFloatToPix(rgb12.x));
        STORE(dstR, dstY_x+0, dstY_y+1, scaleRGBFloatToPix(rgb21.x));
        STORE(dstR, dstY_x+1, dstY_y+1, scaleRGBFloatToPix(rgb22.x));

        dstPitch = dstPitchG;
        STORE(dstG, dstY_x+0, dstY_y+0, scaleRGBFloatToPix(rgb11.y));
        STORE(dstG, dstY_x+1, dstY_y+0, scaleRGBFloatToPix(rgb12.y));
        STORE(dstG, dstY_x+0, dstY_y+1, scaleRGBFloatToPix(rgb21.y));
        STORE(dstG, dstY_x+1, dstY_y+1, scaleRGBFloatToPix(rgb22.y));

        dstPitch = dstPitchB;
        STORE(dstB, dstY_x+0, dstY_y+0, scaleRGBFloatToPix(rgb11.z));
        STORE(dstB, dstY_x+1, dstY_y+0, scaleRGBFloatToPix(rgb12.z));
        STORE(dstB, dstY_x+0, dstY_y+1, scaleRGBFloatToPix(rgb21.z));
        STORE(dstB, dstY_x+1, dstY_y+1, scaleRGBFloatToPix(rgb22.z));
    }
}

__kernel void kernel_crop_nv12_rgb(
#if IMAGE_DST
    __write_only image2d_t dstR,
    __write_only image2d_t dstG,
    __write_only image2d_t dstB,
#else
    __global uchar *dstR,
    __global uchar *dstG,
    __global uchar *dstB,
#endif
    int dstPitchR,
    int dstPitchG,
    int dstPitchB,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcY,
    __read_only image2d_t srcC,
#else
    __global uchar *srcY,
    __global uchar *srcC,
#endif
    int srcPitchY,
    int srcPitchC,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix,
    int fullRange,
    int chroma420Interpolate,
    int interlaced
) {
    const int dstC_x = get_global_id(0);
    const int dstC_y = get_global_id(1);
    const int dstY_x = dstC_x << 1;
    const int dstY_y = dstC_y << 1;

    if (dstY_x < dstWidth && dstY_y < dstHeight) {
        int loadx = dstY_x + cropX;
        int loady = dstY_y + cropY;
        int srcPitch = srcPitchY;
        const TypeIn pixSrcY11 = LOAD(srcY, loadx+0, loady+0);
        const TypeIn pixSrcY12 = LOAD(srcY, loadx+1, loady+0);
        const TypeIn pixSrcY21 = LOAD(srcY, loadx+0, loady+1);
        const TypeIn pixSrcY22 = LOAD(srcY, loadx+1, loady+1);

        const int srcWidthUV  = srcWidth  >> 1;
        const int srcHeightUV = srcHeight >> 1;
        // 色差の参照範囲はcrop後の領域に限る(CPU側の420→444と同じ端の複製)。dstWidth/dstHeightは出力の輝度のサイズ。
        const int cxMax = min((cropX >> 1) + (dstWidth  >> 1), srcWidthUV ) - 1;
        const int cyMin = cropY >> 1;
        const int cyMax = min((cropY >> 1) + (dstHeight >> 1), srcHeightUV) - 1;
        loadx = dstC_x + (cropX>>1);
        loady = dstC_y + (cropY>>1);
        // LOAD_BUF_NV12_UVはsrcPitchを使うので、色差の面のpitchに切り替える(YとCでpitchが違う場合に崩れていた)。
        srcPitch = srcPitchC;

        TypeIn pixSrcU01, pixSrcV01, pixSrcU02, pixSrcV02;
        TypeIn pixSrcU11, pixSrcV11, pixSrcU12, pixSrcV12;
        TypeIn pixSrcU21, pixSrcV21, pixSrcU22, pixSrcV22;
        LOAD_NV12_UV(srcC, pixSrcU01, pixSrcV01,     loadx,                  max(loady-1, cyMin),             0, 0);
        LOAD_NV12_UV(srcC, pixSrcU02, pixSrcV02, min(loadx+1, cxMax), max(loady-1, cyMin),             0, 0);
        LOAD_NV12_UV(srcC, pixSrcU11, pixSrcV11,     loadx,                      loady,                   0, 0);
        LOAD_NV12_UV(srcC, pixSrcU12, pixSrcV12, min(loadx+1, cxMax),     loady,                   0, 0);
        LOAD_NV12_UV(srcC, pixSrcU21, pixSrcV21,     loadx,                  min(loady+1, cyMax), 0, 0);
        LOAD_NV12_UV(srcC, pixSrcU22, pixSrcV22, min(loadx+1, cxMax), min(loady+1, cyMax), 0, 0);

        int pixTmpU11, pixTmpU12, pixTmpU21, pixTmpU22;
        if (chroma420Interpolate) {
            yuv420_yuv444_no_bitdepth_change(
                &pixTmpU11, &pixTmpU12, &pixTmpU21, &pixTmpU22,
                pixSrcU01, pixSrcU02, pixSrcU11, pixSrcU12, pixSrcU21, pixSrcU22);
        } else {
            pixTmpU11 = pixSrcU11;
            pixTmpU12 = pixSrcU11;
            pixTmpU21 = pixTmpU11;
            pixTmpU22 = pixTmpU11;
        }
        
        int pixTmpV11, pixTmpV12, pixTmpV21, pixTmpV22;
        if (chroma420Interpolate) {
            yuv420_yuv444_no_bitdepth_change(
                &pixTmpV11, &pixTmpV12, &pixTmpV21, &pixTmpV22,
                pixSrcV01, pixSrcV02, pixSrcV11, pixSrcV12, pixSrcV21, pixSrcV22);
        } else {
            pixTmpV11 = pixSrcV11;
            pixTmpV12 = pixSrcV11;
            pixTmpV21 = pixTmpV11;
            pixTmpV22 = pixTmpV11;
        }

        if (interlaced) {
            const int x1 = min(loadx+1, cxMax);
            for (int i = 0; i < 2; i++) {
                int cur, other, curWeight;
                chroma420_field_rows(cropY + dstY_y + i, cyMin, cyMax, &cur, &other, &curWeight);
                if (!chroma420Interpolate) curWeight = 8;
                TypeIn curU1, curV1, curU2, curV2, otherU1, otherV1, otherU2, otherV2;
                LOAD_NV12_UV(srcC, curU1,   curV1,   loadx, cur,   0, 0);
                LOAD_NV12_UV(srcC, curU2,   curV2,   x1,    cur,   0, 0);
                LOAD_NV12_UV(srcC, otherU1, otherV1, loadx, other, 0, 0);
                LOAD_NV12_UV(srcC, otherU2, otherV2, x1,    other, 0, 0);
                int *pixU1 = (i == 0) ? &pixTmpU11 : &pixTmpU21;
                int *pixU2 = (i == 0) ? &pixTmpU12 : &pixTmpU22;
                int *pixV1 = (i == 0) ? &pixTmpV11 : &pixTmpV21;
                int *pixV2 = (i == 0) ? &pixTmpV12 : &pixTmpV22;
                yuv420_yuv444_field_row_no_bitdepth_change(pixU1, pixU2, curU1, curU2, otherU1, otherU2, curWeight);
                yuv420_yuv444_field_row_no_bitdepth_change(pixV1, pixV2, curV1, curV2, otherV1, otherV2, curWeight);
                // 補間しない場合は横も左の色差をそのまま使う。
                if (!chroma420Interpolate) {
                    *pixU2 = *pixU1;
                    *pixV2 = *pixV1;
                }
            }
        }

        const float3 yuv11 = make_float_yuv3_range(pixSrcY11, pixTmpU11, pixTmpV11, fullRange);
        const float3 yuv12 = make_float_yuv3_range(pixSrcY12, pixTmpU12, pixTmpV12, fullRange);
        const float3 yuv21 = make_float_yuv3_range(pixSrcY21, pixTmpU21, pixTmpV21, fullRange);
        const float3 yuv22 = make_float_yuv3_range(pixSrcY22, pixTmpU22, pixTmpV22, fullRange);

        const float3 rgb11 = conv_yuv_rgb(yuv11, matrix);
        const float3 rgb12 = conv_yuv_rgb(yuv12, matrix);
        const float3 rgb21 = conv_yuv_rgb(yuv21, matrix);
        const float3 rgb22 = conv_yuv_rgb(yuv22, matrix);

        int dstPitch = dstPitchR;
        STORE(dstR, dstY_x+0, dstY_y+0, scaleRGBFloatToPix(rgb11.x));
        STORE(dstR, dstY_x+1, dstY_y+0, scaleRGBFloatToPix(rgb12.x));
        STORE(dstR, dstY_x+0, dstY_y+1, scaleRGBFloatToPix(rgb21.x));
        STORE(dstR, dstY_x+1, dstY_y+1, scaleRGBFloatToPix(rgb22.x));

        dstPitch = dstPitchG;
        STORE(dstG, dstY_x+0, dstY_y+0, scaleRGBFloatToPix(rgb11.y));
        STORE(dstG, dstY_x+1, dstY_y+0, scaleRGBFloatToPix(rgb12.y));
        STORE(dstG, dstY_x+0, dstY_y+1, scaleRGBFloatToPix(rgb21.y));
        STORE(dstG, dstY_x+1, dstY_y+1, scaleRGBFloatToPix(rgb22.y));

        dstPitch = dstPitchB;
        STORE(dstB, dstY_x+0, dstY_y+0, scaleRGBFloatToPix(rgb11.z));
        STORE(dstB, dstY_x+1, dstY_y+0, scaleRGBFloatToPix(rgb12.z));
        STORE(dstB, dstY_x+0, dstY_y+1, scaleRGBFloatToPix(rgb21.z));
        STORE(dstB, dstY_x+1, dstY_y+1, scaleRGBFloatToPix(rgb22.z));
    }
}

__kernel void kernel_crop_yuv444_rgb(
#if IMAGE_DST
    __write_only image2d_t dstR,
    __write_only image2d_t dstG,
    __write_only image2d_t dstB,
#else
    __global uchar *dstR,
    __global uchar *dstG,
    __global uchar *dstB,
#endif
    int dstPitchR,
    int dstPitchG,
    int dstPitchB,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcY,
    __read_only image2d_t srcU,
    __read_only image2d_t srcV,
#else
    __global uchar *srcY,
    __global uchar *srcU,
    __global uchar *srcV,
#endif
    int srcPitchY,
    int srcPitchU,
    int srcPitchV,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int matrix
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchY;
        const TypeIn pixSrcY = LOAD(srcY, loadx, loady);
        srcPitch = srcPitchU;
        const TypeIn pixSrcU = LOAD(srcU, loadx, loady);
        srcPitch = srcPitchV;
        const TypeIn pixSrcV = LOAD(srcV, loadx, loady);
        const float3 yuv = make_float_yuv3(pixSrcY, pixSrcU, pixSrcV);
        const float3 rgb = conv_yuv_rgb(yuv, matrix);
        int dstPitch = dstPitchR;
        STORE(dstR, dst_x, dst_y, scaleRGBFloatToPix(rgb.x));
        dstPitch = dstPitchG;
        STORE(dstG, dst_x, dst_y, scaleRGBFloatToPix(rgb.y));
        dstPitch = dstPitchB;
        STORE(dstB, dst_x, dst_y, scaleRGBFloatToPix(rgb.z));
    }
}

__kernel void kernel_crop_ayuv_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        TypeIn4 pix = LOAD_AYUV(src, loadx, loady); //RGBA = VUYA
        TypeOut pixY = (TypeOut)BIT_DEPTH_CONV(pix.z);
        TypeOut pixU = (TypeOut)BIT_DEPTH_CONV(pix.y);
        TypeOut pixV = (TypeOut)BIT_DEPTH_CONV(pix.x);
        int dstPitch = dstPitchY;
        STORE(dstY, dst_x, dst_y, pixY);
        dstPitch = dstPitchU;
        STORE(dstU, dst_x, dst_y, pixU);
        dstPitch = dstPitchV;
        STORE(dstV, dst_x, dst_y, pixV);
    }
}

__kernel void kernel_crop_y410_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
    __global uchar *src,
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        // Y410は下位からU、Y、Vの10bit成分と2bitのアルファ。
        const uint pix = ((__global uint *)(src + loady * srcPitch))[loadx];
        TypeOut pixY = (TypeOut)BIT_DEPTH_CONV((pix >> 10) & 1023u);
        TypeOut pixU = (TypeOut)BIT_DEPTH_CONV(pix & 1023u);
        TypeOut pixV = (TypeOut)BIT_DEPTH_CONV((pix >> 20) & 1023u);
        int dstPitch = dstPitchY;
        STORE(dstY, dst_x, dst_y, pixY);
        dstPitch = dstPitchU;
        STORE(dstU, dst_x, dst_y, pixU);
        dstPitch = dstPitchV;
        STORE(dstV, dst_x, dst_y, pixV);
    }
}

__kernel void kernel_crop_y416_yuv444(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
    __global uchar *src,
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        // Y416はU、Y、V、アルファの順に16bit成分を格納する。
        const ushort4 pix = ((__global ushort4 *)(src + loady * srcPitch))[loadx];
        TypeOut pixY = (TypeOut)BIT_DEPTH_CONV(pix.y);
        TypeOut pixU = (TypeOut)BIT_DEPTH_CONV(pix.x);
        TypeOut pixV = (TypeOut)BIT_DEPTH_CONV(pix.z);
        int dstPitch = dstPitchY;
        STORE(dstY, dst_x, dst_y, pixY);
        dstPitch = dstPitchU;
        STORE(dstU, dst_x, dst_y, pixU);
        dstPitch = dstPitchV;
        STORE(dstV, dst_x, dst_y, pixV);
    }
}

__kernel void kernel_crop_rgb32_rgb(
#if IMAGE_DST
    __write_only image2d_t dstR,
    __write_only image2d_t dstG,
    __write_only image2d_t dstB,
#else
    __global uchar *dstR,
    __global uchar *dstG,
    __global uchar *dstB,
#endif
    int dstPitchR,
    int dstPitchG,
    int dstPitchB,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
#if IMAGE_DST
    __write_only image2d_t dstA,
#else
    __global uchar *dstA,
#endif
    int dstPitchA,
    int writeAlpha // 出力にアルファ面があるときは、packed形式の4バイト目を書き出す
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        TypeIn4 pix = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, loady), RGB_ORDER_RGB);
        TypeOut pixR = (TypeOut)BIT_DEPTH_CONV(pix.x);
        TypeOut pixG = (TypeOut)BIT_DEPTH_CONV(pix.y);
        TypeOut pixB = (TypeOut)BIT_DEPTH_CONV(pix.z);
        int dstPitch = dstPitchR;
        STORE(dstR, dst_x, dst_y, pixR);
        dstPitch = dstPitchG;
        STORE(dstG, dst_x, dst_y, pixG);
        dstPitch = dstPitchB;
        STORE(dstB, dst_x, dst_y, pixB);
        if (writeAlpha) {
            TypeOut pixA = (TypeOut)BIT_DEPTH_CONV(pix.w);
            dstPitch = dstPitchA;
            STORE(dstA, dst_x, dst_y, pixA);
        }
    }
}

__kernel void kernel_crop_bgr32_rgb(
#if IMAGE_DST
    __write_only image2d_t dstR,
    __write_only image2d_t dstG,
    __write_only image2d_t dstB,
#else
    __global uchar *dstR,
    __global uchar *dstG,
    __global uchar *dstB,
#endif
    int dstPitchR,
    int dstPitchG,
    int dstPitchB,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
#if IMAGE_DST
    __write_only image2d_t dstA,
#else
    __global uchar *dstA,
#endif
    int dstPitchA,
    int writeAlpha // 出力にアルファ面があるときは、packed形式の4バイト目を書き出す
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        TypeIn4 pix = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, loady), RGB_ORDER_BGR);
        TypeOut pixR = (TypeOut)BIT_DEPTH_CONV(pix.x);
        TypeOut pixG = (TypeOut)BIT_DEPTH_CONV(pix.y);
        TypeOut pixB = (TypeOut)BIT_DEPTH_CONV(pix.z);
        int dstPitch = dstPitchR;
        STORE(dstR, dst_x, dst_y, pixR);
        dstPitch = dstPitchG;
        STORE(dstG, dst_x, dst_y, pixG);
        dstPitch = dstPitchB;
        STORE(dstB, dst_x, dst_y, pixB);
        if (writeAlpha) {
            TypeOut pixA = (TypeOut)BIT_DEPTH_CONV(pix.w);
            dstPitch = dstPitchA;
            STORE(dstA, dst_x, dst_y, pixA);
        }
    }
}

__kernel void kernel_crop_gbr32_rgb(
#if IMAGE_DST
    __write_only image2d_t dstR,
    __write_only image2d_t dstG,
    __write_only image2d_t dstB,
#else
    __global uchar *dstR,
    __global uchar *dstG,
    __global uchar *dstB,
#endif
    int dstPitchR,
    int dstPitchG,
    int dstPitchB,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
#if IMAGE_DST
    __write_only image2d_t dstA,
#else
    __global uchar *dstA,
#endif
    int dstPitchA,
    int writeAlpha // 出力にアルファ面があるときは、packed形式の4バイト目を書き出す
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        TypeIn4 pix = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, loady), RGB_ORDER_GBR);
        TypeOut pixR = (TypeOut)BIT_DEPTH_CONV(pix.x);
        TypeOut pixG = (TypeOut)BIT_DEPTH_CONV(pix.y);
        TypeOut pixB = (TypeOut)BIT_DEPTH_CONV(pix.z);
        int dstPitch = dstPitchR;
        STORE(dstR, dst_x, dst_y, pixR);
        dstPitch = dstPitchG;
        STORE(dstG, dst_x, dst_y, pixG);
        dstPitch = dstPitchB;
        STORE(dstB, dst_x, dst_y, pixB);
        if (writeAlpha) {
            TypeOut pixA = (TypeOut)BIT_DEPTH_CONV(pix.w);
            dstPitch = dstPitchA;
            STORE(dstA, dst_x, dst_y, pixA);
        }
    }
}

__kernel void kernel_crop_rbg32_rgb(
#if IMAGE_DST
    __write_only image2d_t dstR,
    __write_only image2d_t dstG,
    __write_only image2d_t dstB,
#else
    __global uchar *dstR,
    __global uchar *dstG,
    __global uchar *dstB,
#endif
    int dstPitchR,
    int dstPitchG,
    int dstPitchB,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
#if IMAGE_DST
    __write_only image2d_t dstA,
#else
    __global uchar *dstA,
#endif
    int dstPitchA,
    int writeAlpha // 出力にアルファ面があるときは、packed形式の4バイト目を書き出す
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        TypeIn4 pix = rgb_packed_to_rgb3(LOAD_AYUV(src, loadx, loady), RGB_ORDER_RBG);
        TypeOut pixR = (TypeOut)BIT_DEPTH_CONV(pix.x);
        TypeOut pixG = (TypeOut)BIT_DEPTH_CONV(pix.y);
        TypeOut pixB = (TypeOut)BIT_DEPTH_CONV(pix.z);
        int dstPitch = dstPitchR;
        STORE(dstR, dst_x, dst_y, pixR);
        dstPitch = dstPitchG;
        STORE(dstG, dst_x, dst_y, pixG);
        dstPitch = dstPitchB;
        STORE(dstB, dst_x, dst_y, pixB);
        if (writeAlpha) {
            TypeOut pixA = (TypeOut)BIT_DEPTH_CONV(pix.w);
            dstPitch = dstPitchA;
            STORE(dstA, dst_x, dst_y, pixA);
        }
    }
}

__kernel void kernel_crop_ayuv_yv12(
#if IMAGE_DST
    __write_only image2d_t dstY,
    __write_only image2d_t dstU,
    __write_only image2d_t dstV,
#else
    __global uchar *dstY,
    __global uchar *dstU,
    __global uchar *dstV,
#endif
    int dstPitchY,
    int dstPitchU,
    int dstPitchV,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t src,
#else
    __global uchar *src,
#endif
    int srcPitch,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int interlaced
) {
    const int dst_x_C = get_global_id(0);
    const int dst_y_C = get_global_id(1);
    const int dst_x_Y = dst_x_C << 1;
    const int dst_y_Y = dst_y_C << 1;

    if (dst_x_Y < dstWidth && dst_y_Y < dstHeight) {
        const int src_x = dst_x_Y;
        const int src_y = dst_y_Y;
        const int loadx = src_x + cropX;
        const int loady = src_y + cropY;
        const TypeIn4 pixSrc00 = LOAD_AYUV(src, loadx+0, loady+0);
        const TypeIn4 pixSrc01 = LOAD_AYUV(src, loadx+1, loady+0);
        const TypeIn4 pixSrc10 = LOAD_AYUV(src, loadx+0, loady+1);
        const TypeIn4 pixSrc11 = LOAD_AYUV(src, loadx+1, loady+1);
        TypeOut pixY00 = (TypeOut)BIT_DEPTH_CONV(pixSrc00.z);
        TypeOut pixY01 = (TypeOut)BIT_DEPTH_CONV(pixSrc01.z);
        TypeOut pixY10 = (TypeOut)BIT_DEPTH_CONV(pixSrc10.z);
        TypeOut pixY11 = (TypeOut)BIT_DEPTH_CONV(pixSrc11.z);
        TypeOut pixU   = (TypeOut)BIT_DEPTH_CONV_AVG(pixSrc00.y, pixSrc10.y);
        TypeOut pixV   = (TypeOut)BIT_DEPTH_CONV_AVG(pixSrc00.x, pixSrc10.x);
        if (interlaced) {
            int first, second, weight;
            chroma444_field_rows(dst_y_C, dstHeight, &first, &second, &weight);
            const TypeIn4 pix1 = LOAD_AYUV(src, loadx, cropY + first);
            const TypeIn4 pix2 = LOAD_AYUV(src, loadx, cropY + second);
            pixU = (TypeOut)CONV_BIT_DEPTH_OUT(pix1.y * weight + pix2.y * (4 - weight), 2);
            pixV = (TypeOut)CONV_BIT_DEPTH_OUT(pix1.x * weight + pix2.x * (4 - weight), 2);
        }
        int dstPitch = dstPitchY;
        STORE(dstY, dst_x_Y+0, dst_y_Y+0, pixY00);
        STORE(dstY, dst_x_Y+1, dst_y_Y+0, pixY01);
        STORE(dstY, dst_x_Y+0, dst_y_Y+1, pixY10);
        STORE(dstY, dst_x_Y+1, dst_y_Y+1, pixY11);
        dstPitch = dstPitchU;
        STORE(dstU, dst_x_C,   dst_y_C,   pixU);
        dstPitch = dstPitchV;
        STORE(dstV, dst_x_C,   dst_y_C,   pixV);
    }
}

__kernel void kernel_crop_yuv444_ayuv(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcY,
    __read_only image2d_t srcU,
    __read_only image2d_t srcV,
#else
    __global uchar *srcY,
    __global uchar *srcU,
    __global uchar *srcV,
#endif
    int srcPitchY,
    int srcPitchU,
    int srcPitchV,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchY;
        const int pixY = LOAD(srcY, loadx, loady);
        srcPitch = srcPitchU;
        const int pixU = LOAD(srcU, loadx, loady);
        srcPitch = srcPitchV;
        const int pixV = LOAD(srcV, loadx, loady);
        TypeOut4 pix;
        pix.w = 0;
        pix.z = BIT_DEPTH_CONV(pixY);
        pix.y = BIT_DEPTH_CONV(pixU);
        pix.x = BIT_DEPTH_CONV(pixV);
        STORE_AYUV(dst, dst_x, dst_y, pix);
    }
}

__kernel void kernel_crop_yuv444_y410(
    __global uchar *dst,
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcY,
    __read_only image2d_t srcU,
    __read_only image2d_t srcV,
#else
    __global uchar *srcY,
    __global uchar *srcU,
    __global uchar *srcV,
#endif
    int srcPitchY,
    int srcPitchU,
    int srcPitchV,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchY;
        const uint pixY = (uint)BIT_DEPTH_CONV(LOAD(srcY, loadx, loady));
        srcPitch = srcPitchU;
        const uint pixU = (uint)BIT_DEPTH_CONV(LOAD(srcU, loadx, loady));
        srcPitch = srcPitchV;
        const uint pixV = (uint)BIT_DEPTH_CONV(LOAD(srcV, loadx, loady));
        *(__global uint *)(&dst[dst_y * dstPitch + dst_x * sizeof(uint)]) = pixU | (pixY << 10) | (pixV << 20);
    }
}

__kernel void kernel_crop_yuv444_y416(
    __global uchar *dst,
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcY,
    __read_only image2d_t srcU,
    __read_only image2d_t srcV,
#else
    __global uchar *srcY,
    __global uchar *srcU,
    __global uchar *srcV,
#endif
    int srcPitchY,
    int srcPitchU,
    int srcPitchV,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchY;
        const ushort pixY = (ushort)BIT_DEPTH_CONV(LOAD(srcY, loadx, loady));
        srcPitch = srcPitchU;
        const ushort pixU = (ushort)BIT_DEPTH_CONV(LOAD(srcU, loadx, loady));
        srcPitch = srcPitchV;
        const ushort pixV = (ushort)BIT_DEPTH_CONV(LOAD(srcV, loadx, loady));
        *(__global ushort4 *)(&dst[dst_y * dstPitch + dst_x * sizeof(ushort4)]) = (ushort4)(pixU, pixY, pixV, 0);
    }
}

__kernel void kernel_crop_rgb_rgb32(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcR,
    __read_only image2d_t srcG,
    __read_only image2d_t srcB,
#else
    __global uchar *srcR,
    __global uchar *srcG,
    __global uchar *srcB,
#endif
    int srcPitchR,
    int srcPitchG,
    int srcPitchB,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
#if IMAGE_SRC
    __read_only image2d_t srcA,
#else
    __global uchar *srcA,
#endif
    int srcPitchA,
    int hasAlpha // 入力にアルファ面があるときは、packed形式の4バイト目に書き出す
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchR;
        const int pixR = LOAD(srcR, loadx, loady);
        srcPitch = srcPitchG;
        const int pixG = LOAD(srcG, loadx, loady);
        srcPitch = srcPitchB;
        const int pixB = LOAD(srcB, loadx, loady);
        TypeOut4 pixRGB;
        pixRGB.x = BIT_DEPTH_CONV(pixR);
        pixRGB.y = BIT_DEPTH_CONV(pixG);
        pixRGB.z = BIT_DEPTH_CONV(pixB);
        pixRGB.w = 0;
        if (hasAlpha) {
            srcPitch = srcPitchA;
            const int pixA = LOAD(srcA, loadx, loady);
            pixRGB.w = BIT_DEPTH_CONV(pixA);
        }
        TypeOut4 pix = rgb3_to_rgb_packed(pixRGB, RGB_ORDER_RGB);
        STORE_AYUV(dst, dst_x, dst_y, pix);
    }
}

__kernel void kernel_crop_rgb_bgr32(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcR,
    __read_only image2d_t srcG,
    __read_only image2d_t srcB,
#else
    __global uchar *srcR,
    __global uchar *srcG,
    __global uchar *srcB,
#endif
    int srcPitchR,
    int srcPitchG,
    int srcPitchB,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
#if IMAGE_SRC
    __read_only image2d_t srcA,
#else
    __global uchar *srcA,
#endif
    int srcPitchA,
    int hasAlpha // 入力にアルファ面があるときは、packed形式の4バイト目に書き出す
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchR;
        const int pixR = LOAD(srcR, loadx, loady);
        srcPitch = srcPitchG;
        const int pixG = LOAD(srcG, loadx, loady);
        srcPitch = srcPitchB;
        const int pixB = LOAD(srcB, loadx, loady);
        TypeOut4 pixRGB;
        pixRGB.x = BIT_DEPTH_CONV(pixR);
        pixRGB.y = BIT_DEPTH_CONV(pixG);
        pixRGB.z = BIT_DEPTH_CONV(pixB);
        pixRGB.w = 0;
        if (hasAlpha) {
            srcPitch = srcPitchA;
            const int pixA = LOAD(srcA, loadx, loady);
            pixRGB.w = BIT_DEPTH_CONV(pixA);
        }
        TypeOut4 pix = rgb3_to_rgb_packed(pixRGB, RGB_ORDER_BGR);
        STORE_AYUV(dst, dst_x, dst_y, pix);
    }
}

__kernel void kernel_crop_rgb_gbr32(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcR,
    __read_only image2d_t srcG,
    __read_only image2d_t srcB,
#else
    __global uchar *srcR,
    __global uchar *srcG,
    __global uchar *srcB,
#endif
    int srcPitchR,
    int srcPitchG,
    int srcPitchB,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
#if IMAGE_SRC
    __read_only image2d_t srcA,
#else
    __global uchar *srcA,
#endif
    int srcPitchA,
    int hasAlpha // 入力にアルファ面があるときは、packed形式の4バイト目に書き出す
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchR;
        const int pixR = LOAD(srcR, loadx, loady);
        srcPitch = srcPitchG;
        const int pixG = LOAD(srcG, loadx, loady);
        srcPitch = srcPitchB;
        const int pixB = LOAD(srcB, loadx, loady);
        TypeOut4 pixRGB;
        pixRGB.x = BIT_DEPTH_CONV(pixR);
        pixRGB.y = BIT_DEPTH_CONV(pixG);
        pixRGB.z = BIT_DEPTH_CONV(pixB);
        pixRGB.w = 0;
        if (hasAlpha) {
            srcPitch = srcPitchA;
            const int pixA = LOAD(srcA, loadx, loady);
            pixRGB.w = BIT_DEPTH_CONV(pixA);
        }
        TypeOut4 pix = rgb3_to_rgb_packed(pixRGB, RGB_ORDER_GBR);
        STORE_AYUV(dst, dst_x, dst_y, pix);
    }
}

__kernel void kernel_crop_rgb_rbg32(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcR,
    __read_only image2d_t srcG,
    __read_only image2d_t srcB,
#else
    __global uchar *srcR,
    __global uchar *srcG,
    __global uchar *srcB,
#endif
    int srcPitchR,
    int srcPitchG,
    int srcPitchB,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
#if IMAGE_SRC
    __read_only image2d_t srcA,
#else
    __global uchar *srcA,
#endif
    int srcPitchA,
    int hasAlpha // 入力にアルファ面があるときは、packed形式の4バイト目に書き出す
) {
    const int dst_x = get_global_id(0);
    const int dst_y = get_global_id(1);

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int loadx = dst_x + cropX;
        const int loady = dst_y + cropY;
        int srcPitch = srcPitchR;
        const int pixR = LOAD(srcR, loadx, loady);
        srcPitch = srcPitchG;
        const int pixG = LOAD(srcG, loadx, loady);
        srcPitch = srcPitchB;
        const int pixB = LOAD(srcB, loadx, loady);
        TypeOut4 pixRGB;
        pixRGB.x = BIT_DEPTH_CONV(pixR);
        pixRGB.y = BIT_DEPTH_CONV(pixG);
        pixRGB.z = BIT_DEPTH_CONV(pixB);
        pixRGB.w = 0;
        if (hasAlpha) {
            srcPitch = srcPitchA;
            const int pixA = LOAD(srcA, loadx, loady);
            pixRGB.w = BIT_DEPTH_CONV(pixA);
        }
        TypeOut4 pix = rgb3_to_rgb_packed(pixRGB, RGB_ORDER_RBG);
        STORE_AYUV(dst, dst_x, dst_y, pix);
    }
}

__kernel void kernel_crop_yv12_ayuv(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int dstWidth,
    int dstHeight,
#if IMAGE_SRC
    __read_only image2d_t srcY,
    __read_only image2d_t srcU,
    __read_only image2d_t srcV,
#else
    __global uchar *srcY,
    __global uchar *srcU,
    __global uchar *srcV,
#endif
    int srcPitchY,
    int srcPitchU,
    int srcPitchV,
    int srcWidth,
    int srcHeight,
    int cropX,
    int cropY,
    int interlaced
) {
    const int src_C_x = get_global_id(0);
    const int src_C_y = get_global_id(1);
    const int dst_x = src_C_x << 1;
    const int dst_y = src_C_y << 1;

    if (dst_x < dstWidth && dst_y < dstHeight) {
        const int load_C_x = src_C_x + (cropX>>1);
        const int load_C_y = src_C_y + (cropY>>1);
        const int srcWidthUV  = srcWidth  >> 1;
        const int srcHeightUV = srcHeight >> 1;

        // 補間の参照範囲はcrop後の色差領域に限る(CPU側のcrop後の端の複製と同じ)。
        const int cyMin = cropY >> 1;
        const int cxMax = min((cropX >> 1) + ((dstWidth  + 1) >> 1), srcWidthUV) - 1;
        const int cyMax = min((cropY >> 1) + ((dstHeight + 1) >> 1), srcHeightUV) - 1;
        // LOADマクロはsrcPitchを参照するので、面ごとに切り替える。
        int srcPitch = srcPitchU;
        const int pixSrcU01 = LOAD(srcU,     load_C_x,                  max(load_C_y-1, cyMin)            );
        const int pixSrcU02 = LOAD(srcU, min(load_C_x+1, cxMax), max(load_C_y-1, cyMin)            );
        const int pixSrcU11 = LOAD(srcU,     load_C_x,                      load_C_y                  );
        const int pixSrcU12 = LOAD(srcU, min(load_C_x+1, cxMax),     load_C_y                  );
        const int pixSrcU21 = LOAD(srcU,     load_C_x,                  min(load_C_y+1, cyMax));
        const int pixSrcU22 = LOAD(srcU, min(load_C_x+1, cxMax), min(load_C_y+1, cyMax));

        srcPitch = srcPitchV;
        const int pixSrcV01 = LOAD(srcV,     load_C_x,                  max(load_C_y-1, cyMin)            );
        const int pixSrcV02 = LOAD(srcV, min(load_C_x+1, cxMax), max(load_C_y-1, cyMin)            );
        const int pixSrcV11 = LOAD(srcV,     load_C_x,                      load_C_y                  );
        const int pixSrcV12 = LOAD(srcV, min(load_C_x+1, cxMax),     load_C_y                  );
        const int pixSrcV21 = LOAD(srcV,     load_C_x,                  min(load_C_y+1, cyMax));
        const int pixSrcV22 = LOAD(srcV, min(load_C_x+1, cxMax), min(load_C_y+1, cyMax));

        int pixDstU11, pixDstU12, pixDstU21, pixDstU22;
        conv_c_yuv420_yuv444_internal(&pixDstU11, &pixDstU12, &pixDstU21, &pixDstU22, pixSrcU01, pixSrcU02, pixSrcU11, pixSrcU12, pixSrcU21, pixSrcU22);
        
        int pixDstV11, pixDstV12, pixDstV21, pixDstV22;
        conv_c_yuv420_yuv444_internal(&pixDstV11, &pixDstV12, &pixDstV21, &pixDstV22, pixSrcV01, pixSrcV02, pixSrcV11, pixSrcV12, pixSrcV21, pixSrcV22);
        
        if (interlaced) {
            const int x1 = min(load_C_x+1, cxMax);
            for (int i = 0; i < 2 && dst_y + i < dstHeight; i++) {
                int cur, other, curWeight;
                chroma420_field_rows(cropY + dst_y + i, cyMin, cyMax, &cur, &other, &curWeight);
                srcPitch = srcPitchU;
                const int curU1 = LOAD(srcU, load_C_x, cur);
                const int curU2 = LOAD(srcU, x1, cur);
                const int otherU1 = LOAD(srcU, load_C_x, other);
                const int otherU2 = LOAD(srcU, x1, other);
                srcPitch = srcPitchV;
                const int curV1 = LOAD(srcV, load_C_x, cur);
                const int curV2 = LOAD(srcV, x1, cur);
                const int otherV1 = LOAD(srcV, load_C_x, other);
                const int otherV2 = LOAD(srcV, x1, other);
                int *pixU1 = (i == 0) ? &pixDstU11 : &pixDstU21;
                int *pixU2 = (i == 0) ? &pixDstU12 : &pixDstU22;
                int *pixV1 = (i == 0) ? &pixDstV11 : &pixDstV21;
                int *pixV2 = (i == 0) ? &pixDstV12 : &pixDstV22;
                const int u1 = conv_bit_depth(curU1 * curWeight + otherU1 * (8 - curWeight), in_bit_depth, out_bit_depth - out_shift, 3);
                const int u2 = conv_bit_depth(curU2 * curWeight + otherU2 * (8 - curWeight), in_bit_depth, out_bit_depth - out_shift, 3);
                const int v1 = conv_bit_depth(curV1 * curWeight + otherV1 * (8 - curWeight), in_bit_depth, out_bit_depth - out_shift, 3);
                const int v2 = conv_bit_depth(curV2 * curWeight + otherV2 * (8 - curWeight), in_bit_depth, out_bit_depth - out_shift, 3);
                *pixU1 = u1 << out_shift;
                *pixU2 = ((u1 + u2 + 1) >> 1) << out_shift;
                *pixV1 = v1 << out_shift;
                *pixV2 = ((v1 + v2 + 1) >> 1) << out_shift;
            }
        }
        
        const int load_Y_x = load_C_x << 1;
        const int load_Y_y = load_C_y << 1;

        srcPitch = srcPitchY;
        const int pixSrcY11 = LOAD(srcY, load_Y_x+0, load_Y_y+0);
        const int pixSrcY12 = LOAD(srcY, load_Y_x+1, load_Y_y+0);
        const int pixSrcY21 = LOAD(srcY, load_Y_x+0, load_Y_y+1);
        const int pixSrcY22 = LOAD(srcY, load_Y_x+1, load_Y_y+1);

        TypeOut4 pix11, pix12, pix21, pix22;

        pix11.w = 0;
        pix11.z = BIT_DEPTH_CONV(pixSrcY11);
        pix11.y = pixDstU11;
        pix11.x = pixDstV11;

        pix12.w = 0;
        pix12.z = BIT_DEPTH_CONV(pixSrcY12);
        pix12.y = pixDstU12;
        pix12.x = pixDstV12;

        pix21.w = 0;
        pix21.z = BIT_DEPTH_CONV(pixSrcY21);
        pix21.y = pixDstU21;
        pix21.x = pixDstV21;

        pix22.w = 0;
        pix22.z = BIT_DEPTH_CONV(pixSrcY22);
        pix22.y = pixDstU22;
        pix22.x = pixDstV22;

        STORE_AYUV(dst, dst_x+0, dst_y+0, pix11);
        STORE_AYUV(dst, dst_x+1, dst_y+0, pix12);
        STORE_AYUV(dst, dst_x+0, dst_y+1, pix21);
        STORE_AYUV(dst, dst_x+1, dst_y+1, pix22);
    }
}

__kernel void kernel_separate_fields(
    __global uchar *dst0,
    __global uchar *dst1,
    int dstPitch,
    __global uchar *src,
    int srcPitch,
    int width,
    int height_field
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x < width && y < height_field) {
        TypeIn pixSrc0 = LOAD_BUF(src, x, y*2+0);
        TypeIn pixSrc1 = LOAD_BUF(src, x, y*2+1);
        STORE_BUF(dst0, x, y, pixSrc0);
        STORE_BUF(dst1, x, y, pixSrc1);
    }
}

__kernel void kernel_merge_fields(
    __global uchar *dst,
    int dstPitch,
    __global uchar *src0,
    __global uchar *src1,
    int srcPitch,
    int width,
    int height_field
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x < width && y < height_field) {
        TypeIn pixSrc0 = LOAD_BUF(src0, x, y);
        TypeIn pixSrc1 = LOAD_BUF(src1, x, y);
        STORE_BUF(dst, x, y*2+0, pixSrc0);
        STORE_BUF(dst, x, y*2+1, pixSrc1);
    }
}

__kernel void kernel_set_plane(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int width,
    int height,
    int cropX,
    int cropY,
    int value
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);

    if (x < width && y < height) {
        STORE(dst, x + cropX, y + cropY, value);
    }
}

__kernel void kernel_set_plane_nv12(
#if IMAGE_DST
    __write_only image2d_t dst,
#else
    __global uchar *dst,
#endif
    int dstPitch,
    int uvWidth,
    int uvHeight,
    int cropX,
    int cropY,
    int valueU,
    int valueV
) {
    const int uv_x = get_global_id(0);
    const int uv_y = get_global_id(1);
    if (uv_x < uvWidth && uv_y < uvHeight) {
        TypeOut pixDstU = valueU;
        TypeOut pixDstV = valueV;
        STORE_NV12_UV(dst, uv_x + cropX, uv_y + cropY, pixDstU, pixDstV);
    }
}


// バッファ型の全planeを一度にコピーする。paddingには触れず、16byte未満の端も範囲内だけを書く。
// pitchが16byte整列していればuint4の整列アクセスを使い、未整列のvload16/vstore16を避ける。
__kernel void kernel_copy_frame_all(
    __global uchar *d0, __global uchar *d1, __global uchar *d2,
    __global const uchar *s0, __global const uchar *s1, __global const uchar *s2,
    int dp0, int dp1, int dp2, int sp0, int sp1, int sp2,
    int w0, int w1, int w2, int h0, int h1, int h2) {
    int y = (int)get_global_id(1);
    const int x = (int)get_global_id(0) * 16;
    __global uchar *dst = d0;
    __global const uchar *src = s0;
    int dstPitch = dp0, srcPitch = sp0, width = w0;
    if (y >= h0) {
        y -= h0;
        dst = d1; src = s1; dstPitch = dp1; srcPitch = sp1; width = w1;
        if (y >= h1) {
            y -= h1;
            if (y >= h2) return;
            dst = d2; src = s2; dstPitch = dp2; srcPitch = sp2; width = w2;
        }
    }
    if (x >= width) return;
    dst += (size_t)y * dstPitch + x;
    src += (size_t)y * srcPitch + x;
    if (width - x >= 16) {
        if (((dstPitch | srcPitch) & 15) == 0) {
            *(__global uint4 *)dst = *(const __global uint4 *)src;
        } else if (((dstPitch | srcPitch) & 3) == 0) {
            *(__global uint *)(dst + 0)  = *(const __global uint *)(src + 0);
            *(__global uint *)(dst + 4)  = *(const __global uint *)(src + 4);
            *(__global uint *)(dst + 8)  = *(const __global uint *)(src + 8);
            *(__global uint *)(dst + 12) = *(const __global uint *)(src + 12);
        } else {
            vstore16(vload16(0, src), 0, dst);
        }
    } else {
        for (int i = 0; i < width - x; i++) dst[i] = src[i];
    }
}

// 2Dバッファ領域コピー。Intel NEOではclEnqueueCopyBufferRectの帯域が極めて低いため、
// 非重複GPUバッファ間コピーを16byte整列uint4転送で実行する。
__kernel void kernel_copy_buffer_rect(
    __global uchar *dst,
    const ulong dstOffset,
    const int dstPitch,
    __global const uchar *src,
    const ulong srcOffset,
    const int srcPitch,
    const int rowBytes,
    const int height) {
    const int x = (int)get_global_id(0) * 16;
    const int y = (int)get_global_id(1);
    if (x >= rowBytes || y >= height) return;
    const ulong dOff = dstOffset + (ulong)y * (ulong)dstPitch + (ulong)x;
    const ulong sOff = srcOffset + (ulong)y * (ulong)srcPitch + (ulong)x;
    __global uchar *pDst = dst + dOff;
    __global const uchar *pSrc = src + sOff;
    if (rowBytes - x >= 16) {
        if (((dOff | sOff) & 15ul) == 0ul) {
            *(__global uint4 *)pDst = *(const __global uint4 *)pSrc;
        } else if (((dOff | sOff) & 3ul) == 0ul) {
            *(__global uint *)(pDst + 0)  = *(const __global uint *)(pSrc + 0);
            *(__global uint *)(pDst + 4)  = *(const __global uint *)(pSrc + 4);
            *(__global uint *)(pDst + 8)  = *(const __global uint *)(pSrc + 8);
            *(__global uint *)(pDst + 12) = *(const __global uint *)(pSrc + 12);
        } else {
            vstore16(vload16(0, pSrc), 0, pDst);
        }
    } else {
        for (int i = 0; i < rowBytes - x; i++) pDst[i] = pSrc[i];
    }
}
