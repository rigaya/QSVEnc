// SPDX-License-Identifier: MIT
// 色差は対応するサブサンプルを補間せずに使う。uvInterleavedならuに交互配置のCbCrが入る。
// 各サンプルはエンコーダが受け取る値で測る。後段のエンコーダ形式への変換(conv_bit_depth)と同じく、
// sampleShiftビット分を四捨五入して有効ビット数の最大値でクリップする。
inline float hdr10plus_sample(uint v, int sampleShift) {
    if (sampleShift <= 0) return convert_float(v);
    const uint maxv = (1u << (16 - sampleShift)) - 1u;
    return convert_float(min((v + (1u << (sampleShift - 1))) >> sampleShift, maxv));
}

__kernel void hdr10plus_stats(__global const uchar *y, int pitchY,
    __global const uchar *u, __global const uchar *v, int pitchU, int pitchV,
    int uvInterleaved, int shiftX, int shiftY, int sampleShift, int width, int height,
    float yOffset, float yScale, float cOffset, float cScale,
    __global const float *eotf, __global uint *stats) {
    __local uint scratch[BINS];
    const uint tid = get_local_id(1) * get_local_size(0) + get_local_id(0);
    for (uint i = tid; i < BINS; i += THREADS) scratch[i] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    float3 peak = (float3)(0.0f);
    float sum = 0.0f;
    for (uint row = get_global_id(1); row < (uint)height; row += get_global_size(1)) {
        for (uint x = get_global_id(0); x < (uint)width; x += get_global_size(0)) {
            const float yy = (hdr10plus_sample(((__global const ushort *)(y + (size_t)row * pitchY))[x], sampleShift) - yOffset) * yScale;
            const uint cx = x >> shiftX;
            const uint cy = row >> shiftY;
            ushort2 cbcr;
            if (uvInterleaved) {
                cbcr = vload2(cx, (__global const ushort *)(u + (size_t)cy * pitchU));
            } else {
                cbcr = (ushort2)(((__global const ushort *)(u + (size_t)cy * pitchU))[cx],
                                 ((__global const ushort *)(v + (size_t)cy * pitchV))[cx]);
            }
            const float2 c = ((float2)(hdr10plus_sample(cbcr.x, sampleShift), hdr10plus_sample(cbcr.y, sampleShift)) - (float2)(cOffset)) * cScale;
            const float3 rgb = clamp((float3)(yy + 1.4746f * c.y,
                yy - 0.1645531f * c.x - 0.5713531f * c.y, yy + 1.8814f * c.x), 0.0f, 1.0f);
            peak = fmax(peak, rgb);
            const float maximum = fmax(fmax(rgb.x, rgb.y), rgb.z);
            const float lutPos = maximum * LUT_SIZE;
            const uint lutIdx = min((uint)lutPos, (uint)LUT_SIZE - 1);
            sum += mix(eotf[lutIdx], eotf[lutIdx + 1], lutPos - (float)lutIdx);
            const uint bin = min((uint)(maximum * BINS), (uint)BINS - 1);
            atomic_inc(scratch + bin);
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = tid; i < BINS; i += THREADS) {
        if (scratch[i]) atomic_add(stats + i, scratch[i]);
    }
    // ヒストグラムと同じ共有領域で最大値と総和を縮約する。
    barrier(CLK_LOCAL_MEM_FENCE);
    scratch[tid] = as_uint(peak.x);
    scratch[tid + THREADS] = as_uint(peak.y);
    scratch[tid + 2 * THREADS] = as_uint(peak.z);
    scratch[tid + 3 * THREADS] = as_uint(sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = THREADS / 2; step > 0; step >>= 1) {
        if (tid < step) {
            for (int c = 0; c < 3; c++) {
                const uint i = tid + c * THREADS;
                scratch[i] = max(scratch[i], scratch[i + step]);
            }
            const uint i = tid + 3 * THREADS;
            scratch[i] = as_uint(as_float(scratch[i]) + as_float(scratch[i + step]));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        for (int c = 0; c < 3; c++) atomic_max(stats + BINS + c, scratch[c * THREADS]);
        stats[BINS + 3 + get_group_id(1) * get_num_groups(0) + get_group_id(0)] = scratch[3 * THREADS];
    }
}
