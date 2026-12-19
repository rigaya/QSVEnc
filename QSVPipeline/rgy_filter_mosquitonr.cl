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

// 内側の2点と外側の1点を片側ずつ指定する。反対側は中心に対して点対称。
// 基本方向では内側の2点を重ね、中間方向と同じ式で近傍の重みを計算する。
__constant int2 inner_first[8] = {
    (int2)(-1, 0), (int2)(-1, -1), (int2)(0, -1), (int2)(1, -1), (int2)(-1, -1), (int2)(-1, -1), (int2)(1, -1), (int2)(1, -1)
};
__constant int2 inner_second[8] = {
    (int2)(-1, 0), (int2)(-1, -1), (int2)(0, -1), (int2)(1, -1), (int2)(-1, 0), (int2)(0, -1), (int2)(0, -1), (int2)(1, 0)
};
__constant int2 outer_offset[8] = {
    (int2)(-2, 0), (int2)(-2, -2), (int2)(0, -2), (int2)(2, -2), (int2)(-2, -1), (int2)(-1, -2), (int2)(1, -2), (int2)(2, -1)
};

inline int reflect_index(const int pos, const int length) {
    return pos < 0 ? -pos : pos >= length ? 2 * length - 2 - pos : pos;
}

inline int read_sample(__global const uchar *src, const int pitch, const int2 pos, const int width, const int height) {
    // 端の不完全なタイルでは、反射範囲を超えた未使用部分も安全な座標から読む。
    const int x = reflect_index(min(pos.x, width + 1), width);
    const int y = reflect_index(min(pos.y, height + 1), height);
    const __global Type *row = (const __global Type *)(src + y * pitch);
    return (int)row[x] << 4;
}

inline void write_sample(__global uchar *dst, const int pitch, const int2 pos, const int value) {
    __global Type *row = (__global Type *)(dst + pos.y * pitch);
    row[pos.x] = (Type)clamp((value + 8) >> 4, 0, (1 << bit_depth) - 1);
}

__attribute__((reqd_work_group_size(BLOCK_X, BLOCK_Y, 1)))
__kernel void kernel_mosquitonr_smooth(
    __global const uchar *src, const int src_pitch, const int width, const int height,
    const int strength, const int direct_output,
    __global uchar *dst, const int dst_pitch, __global int *smoothed) {
    const int2 pos = (int2)(get_global_id(0), get_global_id(1));
    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int2 origin = pos - (int2)(tx + 2, ty + 2);
    __local int tile[BLOCK_Y + 4][BLOCK_X + 4];

    // 端では出力範囲外のスレッドも周囲2画素の読み込みと同期に参加する。
    for (int y = ty; y < BLOCK_Y + 4; y += BLOCK_Y) {
        for (int x = tx; x < BLOCK_X + 4; x += BLOCK_X) {
            tile[y][x] = read_sample(src, src_pitch, origin + (int2)(x, y), width, height);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (pos.x >= width || pos.y >= height) return;

    const int x = tx + 2;
    const int y = ty + 2;
    const int center = tile[y][x];
    int best_score = INT_MAX;
    int best_weight = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int2 first = inner_first[i];
        const int2 second = inner_second[i];
        const int left = tile[y + first.y][x + first.x] + tile[y + second.y][x + second.x];
        const int right = tile[y - first.y][x - first.x] + tile[y - second.y][x - second.x];
        // 評価には片側ごとの平均を使い、平滑化には平均前の和を使う。
        int score = abs((left >> 1) - center) + abs((right >> 1) - center);
        int weight = left + right;
#if radius == 2
        const int2 outer = outer_offset[i];
        const int a = tile[y + outer.y][x + outer.x];
        const int b = tile[y - outer.y][x - outer.x];
        score += abs(a - center) + abs(b - center);
        weight += 2 * (a + b);
#endif
        // 同点の場合は表の先頭に近い方向を優先する。
        if (score < best_score) {
            best_score = score;
            best_weight = weight;
        }
    }
    const int denom = 128 * radius;
    const int value = best_score == 0 ? center
        : ((denom - 4 * radius * strength) * center + strength * best_weight + denom / 2) >> (6 + radius);
    if (direct_output) {
        write_sample(dst, dst_pitch, pos, value);
    } else {
        smoothed[pos.y * width + pos.x] = value;
    }
}

// 原画と平滑画像を対にして同じ位置の係数を求める。
// 方向探索の反射とは異なり、偶数列と奇数列に分けてから各列の端に固定する。
inline int2 vertical_pair(__global const uchar *src, const int pitch, __global const int *smoothed,
                          const int width, const int x, const int y) {
    const __global Type *row = (const __global Type *)(src + y * pitch);
    return (int2)((int)row[x] << 4, smoothed[y * width + x]);
}

inline int2 vertical_detail(__global const uchar *src, const int pitch, __global const int *smoothed,
                            const int width, const int height, const int x, const int index) {
    const int y = 2 * index;
    const int next = min(y + 2, (height - 1) & ~1);
    const int2 a = vertical_pair(src, pitch, smoothed, width, x, y);
    const int2 b = vertical_pair(src, pitch, smoothed, width, x, next);
    return vertical_pair(src, pitch, smoothed, width, x, y + 1) - ((a + b) >> 1);
}

__kernel void kernel_mosquitonr_vertical_forward(
    __global const uchar *src, const int pitch, const int width, const int height,
    __global const int *smoothed, __global int *original_low, __global int *smoothed_low,
    __global int *smoothed_high) {
    const int x = get_global_id(0);
    const int i = get_global_id(1);
    if (x >= width || 2 * i >= height) return;

    const int2 prev = vertical_detail(src, pitch, smoothed, width, height, x, max(i - 1, 0));
    const int2 curr = vertical_detail(src, pitch, smoothed, width, height, x, min(i, height / 2 - 1));
    const int2 low = vertical_pair(src, pitch, smoothed, width, x, 2 * i) + ((prev + curr) >> 2);
    const int offset = i * width + x;
    original_low[offset] = low.x;
    smoothed_low[offset] = low.y;
    if (i < height / 2) smoothed_high[offset] = curr.y;
}

inline int horizontal_detail(__global const int *row, const int width, const int index) {
    const int x = 2 * index;
    const int next = min(x + 2, (width - 1) & ~1);
    return row[x + 1] - ((row[x] + row[next]) >> 1);
}

__kernel void kernel_mosquitonr_horizontal_forward_mix(
    __global const int *original_low, __global const int *smoothed_low,
    const int width, const int low_height, const int restore,
    __global int *mixed_low, __global int *horizontal_high) {
    const int j = get_global_id(0);
    const int y = get_global_id(1);
    if (2 * j >= width || y >= low_height) return;

    const int prev = max(j - 1, 0);
    const int curr = min(j, width / 2 - 1);
    const __global int *original = original_low + y * width;
    const __global int *filtered = smoothed_low + y * width;
    const int detail = horizontal_detail(filtered, width, curr);
    if (j < width / 2) horizontal_high[y * (width / 2) + j] = detail;

    // 復元量が最大でも高域には平滑画像の係数を使う。
    int low = original[2 * j] + ((horizontal_detail(original, width, prev) + horizontal_detail(original, width, curr)) >> 2);
    if (restore != 128) {
        const int smooth_low = filtered[2 * j] + ((horizontal_detail(filtered, width, prev) + detail) >> 2);
        low = (restore * low + (128 - restore) * smooth_low + 64) >> 7;
    }
    mixed_low[y * ((width + 1) / 2) + j] = low;
}

// 横合成は隣の列、縦合成は隣の行を参照する。奇数位置には丸め前の復元偶数値を使う。
inline int inverse_even(__global const int *low, __global const int *high,
                        const int stride, const int length, const int index) {
    const int prev = max(index - 1, 0);
    const int curr = min(index, length / 2 - 1);
    return low[index * stride] - ((high[prev * stride] + high[curr * stride]) >> 2);
}

inline int inverse_sample(__global const int *low, __global const int *high,
                          const int stride, const int length, const int pos) {
    const int index = pos / 2;
    const int even = inverse_even(low, high, stride, length, index);
    if ((pos & 1) == 0) return even;
    const int next = inverse_even(low, high, stride, length, min(index + 1, (length - 1) / 2));
    return high[index * stride] + ((even + next) >> 1);
}

__kernel void kernel_mosquitonr_horizontal_inverse(
    __global const int *mixed_low, __global const int *horizontal_high,
    const int width, const int low_height, __global int *restored_low) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= low_height) return;
    restored_low[y * width + x] = inverse_sample(mixed_low + y * ((width + 1) / 2),
        horizontal_high + y * (width / 2), 1, width, x);
}

__kernel void kernel_mosquitonr_vertical_inverse_output(
    __global const int *restored_low, __global const int *smoothed_high,
    const int width, const int height, __global uchar *dst, const int pitch) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    const int value = inverse_sample(restored_low + x, smoothed_high + x, width, height, y);
    write_sample(dst, pitch, (int2)(x, y), value);
}
