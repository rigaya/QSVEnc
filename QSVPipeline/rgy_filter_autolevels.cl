// -----------------------------------------------------------------------------------------
// QSVEnc/NVEnc/VCEEnc by rigaya
// -----------------------------------------------------------------------------------------
//
// The MIT License
//
// Copyright (c) 2014-2016 rigaya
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

__kernel void autolevels_stats(
    __global const uchar *src, const int srcPitch,
    __global const uchar *prev, const int prevPitch,
    const int left, const int top, const int width, const int height,
    const int comparePrev, const int threshold, __global uint *result) {
    __local uint histogram[BINS + 1];
    const int localWidth = get_local_size(0);
    const int workers = localWidth * get_local_size(1);
    const int worker = get_local_id(1) * localWidth + get_local_id(0);
    for (int i = worker; i <= BINS; i += workers) {
        histogram[i] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int x = get_group_id(0) * (4 * localWidth) + get_local_id(0);
    const int y = get_global_id(1);
    if (y < height) {
        __global const Type *row = (__global const Type *)(src + (size_t)(top + y) * srcPitch) + left;
        __global const Type *old = (__global const Type *)(prev + (size_t)(top + y) * prevPitch) + left;
        uint changed = 0;
        for (int i = 0; i < 4 && x + i * localWidth < width; i++) {
            const int col = x + i * localWidth;
            const int value = min((int)row[col] >> SAMPLE_SHIFT, MAX_VALUE);
            atomic_inc(&histogram[value >> BIN_SHIFT]);
            if (comparePrev && abs(value - min((int)old[col] >> SAMPLE_SHIFT, MAX_VALUE)) > threshold) {
                changed++;
            }
        }
        if (changed) {
            atomic_add(&histogram[BINS], changed);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = worker; i <= BINS; i += workers) {
        if (histogram[i]) {
            atomic_add(&result[i], histogram[i]);
        }
    }
}

__kernel void autolevels_apply(
    __global uchar *dstY, const int dstPitchY, __global const uchar *srcY, const int srcPitchY,
    __global uchar *dstU, const int dstPitchU, __global const uchar *srcU, const int srcPitchU,
    __global uchar *dstV, const int dstPitchV, __global const uchar *srcV, const int srcPitchV,
    const int widthY, const int heightY, const int widthC, const int heightC,
    __global const ushort *lut) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int plane = get_global_id(2);
    if (x >= (plane == 0 ? widthY : widthC) || y >= (plane == 0 ? heightY : heightC)) {
        return;
    }
    __global uchar *dst = plane == 0 ? dstY : (plane == 1 ? dstU : dstV);
    __global const uchar *src = plane == 0 ? srcY : (plane == 1 ? srcU : srcV);
    const int dstPitch = plane == 0 ? dstPitchY : (plane == 1 ? dstPitchU : dstPitchV);
    const int srcPitch = plane == 0 ? srcPitchY : (plane == 1 ? srcPitchU : srcPitchV);
    __global Type *out = (__global Type *)(dst + (size_t)y * dstPitch);
    __global const Type *in = (__global const Type *)(src + (size_t)y * srcPitch);
    const int value = min((int)in[x] >> SAMPLE_SHIFT, MAX_VALUE);
    out[x] = (Type)(lut[(plane == 0 ? 0 : MAX_VALUE + 1) + value] << SAMPLE_SHIFT);
}
