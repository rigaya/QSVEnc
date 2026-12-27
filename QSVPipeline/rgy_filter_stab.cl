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
//
// Camera-shake stabilisation -- Phase Correlation
// (Kuglin & Hines 1975, "The phase correlation image alignment method",
//  Proc. Int. Conf. on Cybernetics and Society).
//
// Hand-rolled radix-2 FFT in OpenCL, following the same shape as
// rigaya's rgy_filter_denoise_fft3d.cl but as a whole-frame 2D FFT
// (FFT_N x FFT_N) instead of small tiled blocks. Algorithm: 2D FFT
// done as row-FFT then column-FFT via the same kernel with a stride
// argument. The detected inter-frame translation is recovered from
// the peak of the inverse FFT of the normalised cross-spectrum.
//
// Build-time defines (set via -D from rgy_filter_stab.cpp):
//   Type        : uchar (8-bit) or ushort (>8-bit)
//   bit_depth   : source bit depth (8, 10, 12, 14, 16)
//   max_val     : (1 << bit_depth) - 1
//   FFT_N       : the FFT size; must be 256 for the bitrev trick below
//   FFT_LOG2_N  : log2(FFT_N) -- must be 8 to match the 8-bit bitrev

#ifndef M_PI_F
#define M_PI_F 3.14159265358979323846f
#endif

// 8-bit bit-reversal (matches FFT_N = 256). Three nibble-swap / pair-
// swap / bit-swap masks: same trick used in many DSP libraries.
inline int stab_bitrev8(int x) {
    x = ((x & 0xF0) >> 4) | ((x & 0x0F) << 4);
    x = ((x & 0xCC) >> 2) | ((x & 0x33) << 2);
    x = ((x & 0xAA) >> 1) | ((x & 0x55) << 1);
    return x;
}

// ---------------------------------------------------------------------------
// stab_luma_downsample: source luma plane -> FFT_N x FFT_N complex buffer,
// with imag = 0. Each output pixel is the box-filter average of the source
// rectangle it covers. Pixels outside the source clamp to the nearest edge
// implicitly (we just stop scanning at srcW / srcH).
//
// Why box-filter average instead of nearest-neighbour decimation: aliasing
// from coherent line structures in animation cels would otherwise create
// false correlation peaks at fractional pixel offsets.
// ---------------------------------------------------------------------------
__kernel void stab_luma_downsample(
    const __global uchar *pSrc, const int srcPitch,
    const int srcW, const int srcH,
    __global float2 *pDst
) {
    const int ox = get_global_id(0);
    const int oy = get_global_id(1);
    if (ox >= FFT_N || oy >= FFT_N) return;

    const float sx0_f = (float)ox       * (float)srcW * (1.0f / (float)FFT_N);
    const float sx1_f = (float)(ox + 1) * (float)srcW * (1.0f / (float)FFT_N);
    const float sy0_f = (float)oy       * (float)srcH * (1.0f / (float)FFT_N);
    const float sy1_f = (float)(oy + 1) * (float)srcH * (1.0f / (float)FFT_N);

    const int sx0 = (int)sx0_f;
    const int sy0 = (int)sy0_f;
    int sx1 = (int)sx1_f; if (sx1 <= sx0) sx1 = sx0 + 1;
    int sy1 = (int)sy1_f; if (sy1 <= sy0) sy1 = sy0 + 1;

    float sum = 0.0f;
    int   n   = 0;
    for (int sy = sy0; sy < sy1 && sy < srcH; sy++) {
        for (int sx = sx0; sx < sx1 && sx < srcW; sx++) {
            const Type p = *(const __global Type *)(pSrc + sy * srcPitch + sx * sizeof(Type));
            sum += (float)p;
            n++;
        }
    }

    const float v = (n > 0) ? (sum * (1.0f / (float)n) * (1.0f / (float)max_val)) : 0.0f;
    pDst[oy * FFT_N + ox] = (float2)(v, 0.0f);
}

// ---------------------------------------------------------------------------
// stab_fft_1d: one 2D FFT pass. Each workgroup handles one 1D FFT of size
// FFT_N. The same kernel does rows and columns; the caller picks the axis
// by setting `stride`:
//
//   stride = 1      : workgroup `wg` operates on row `wg`.
//                     Reads input[wg*FFT_N + i] for i = 0 .. FFT_N-1.
//                     Memory accesses are coalesced (consecutive threads
//                     -> consecutive addresses).
//
//   stride = FFT_N  : workgroup `wg` operates on column `wg`.
//                     Reads input[wg + i*FFT_N]. Strided global access,
//                     uncoalesced; the L2 picks up the slack on Arc A770.
//
// direction = +1.0f : forward FFT (no normalisation, twiddle sign -2pi)
// direction = -1.0f : inverse FFT (per-axis 1/FFT_N normalisation,
//                                  twiddle sign +2pi)
//
// Algorithm: Cooley-Tukey radix-2 decimation-in-time with bit-reversal at
// the load step. log2(FFT_N) = FFT_LOG2_N stages, each thread handles one
// butterfly per stage. Twiddles via inline native_cos / native_sin -- one
// trig pair per butterfly is cheap (~1024 evals per 1D FFT), and it keeps
// the kernel self-contained with no host-side twiddle table to manage.
// ---------------------------------------------------------------------------
__kernel
__attribute__((reqd_work_group_size(FFT_N / 2, 1, 1)))
void stab_fft_1d(
    const __global float2 *input,
    __global       float2 *output,
    const int   stride,
    const float direction
) {
    __local float2 sdata[FFT_N];

    const int tid  = get_local_id(0);
    const int wg   = get_group_id(0);
    const int base = (stride == 1) ? (wg * FFT_N) : wg;

    // Bit-reverse load. Each thread loads two elements; the load
    // positions are tid and tid + FFT_N/2 in the input, written into
    // sdata at the bit-reversed indices.
    {
        const int i0 = tid;
        const int i1 = tid + FFT_N / 2;
        sdata[stab_bitrev8(i0)] = input[base + i0 * stride];
        sdata[stab_bitrev8(i1)] = input[base + i1 * stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Butterfly stages. At stage s the butterfly group size is m = 2^(s+1)
    // and there are FFT_N/2 butterflies total -- one per thread.
    for (int s = 0; s < FFT_LOG2_N; s++) {
        const int bfly_half = 1 << s;
        const int m         = bfly_half << 1;
        const int k         = tid & (bfly_half - 1);
        const int group     = tid >> s;
        const int idx0      = (group << (s + 1)) + k;
        const int idx1      = idx0 + bfly_half;

        const float2 c0 = sdata[idx0];
        const float2 c1 = sdata[idx1];

        // W_m^k = exp(direction * -2pi*j * k / m)
        const float angle = direction * (-2.0f * M_PI_F) * (float)k * (1.0f / (float)m);
        float wc, ws;
        ws = sincos(angle, &wc);
        const float2 t = (float2)(wc * c1.x - ws * c1.y,
                                  wc * c1.y + ws * c1.x);

        barrier(CLK_LOCAL_MEM_FENCE);
        sdata[idx0] = c0 + t;
        sdata[idx1] = c0 - t;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store, with 1/FFT_N normalisation on the inverse pass. The 2D
    // inverse total of 1/(FFT_N*FFT_N) emerges naturally from doing 1/FFT_N
    // on each of the two passes.
    const float norm = (direction < 0.0f) ? (1.0f / (float)FFT_N) : 1.0f;
    const int o0 = tid;
    const int o1 = tid + FFT_N / 2;
    output[base + o0 * stride] = sdata[o0] * norm;
    output[base + o1 * stride] = sdata[o1] * norm;
}

// ---------------------------------------------------------------------------
// stab_cross_spectrum: pointwise G = F_cur * conj(F_prev), normalised to
// unit magnitude. This is the defining step of phase correlation -- it
// discards spectral magnitude so only the phase difference (which encodes
// translation) survives in the inverse FFT.
//
// (a + bi) * conj(c + di) = (a + bi) * (c - di)
//                         = (a*c + b*d) + (b*c - a*d)*i
// ---------------------------------------------------------------------------
__kernel void stab_cross_spectrum(
    const __global float2 *cur,
    const __global float2 *prev,
    __global       float2 *out,
    const int total_elems
) {
    const int gid = get_global_id(0);
    if (gid >= total_elems) return;

    const float2 a = cur[gid];
    const float2 b = prev[gid];
    const float2 g = (float2)(a.x * b.x + a.y * b.y,
                              a.y * b.x - a.x * b.y);
    const float mag = sqrt(g.x * g.x + g.y * g.y);
    if (mag > 1e-12f) {
        out[gid] = g * (1.0f / mag);
    } else {
        out[gid] = (float2)(0.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// stab_sample: read one source pixel with border-mode handling.
// border_mode: 0 = BLACK (return fill_value on out-of-bounds)
//              1 = CLAMP (extend the edge pixel)
//              2 = MIRROR (reflect across the edge)
//
// One conditional reflection is enough for shifts within ~one frame; the
// final clamp() is belt-and-suspenders for pathological cases.
// ---------------------------------------------------------------------------
inline float stab_sample(
    const __global uchar *pSrc, int srcPitch,
    int x, int y, int w, int h,
    int border_mode, int fill_value
) {
    if (x < 0 || x >= w || y < 0 || y >= h) {
        if (border_mode == 0) {
            return (float)fill_value;
        } else if (border_mode == 1) {
            if (x < 0) x = 0; else if (x >= w) x = w - 1;
            if (y < 0) y = 0; else if (y >= h) y = h - 1;
        } else {
            if (x < 0)  x = -x - 1;
            if (x >= w) x = 2 * w - x - 1;
            if (y < 0)  y = -y - 1;
            if (y >= h) y = 2 * h - y - 1;
            x = clamp(x, 0, w - 1);
            y = clamp(y, 0, h - 1);
        }
    }
    const Type px = *(const __global Type *)(pSrc + y * srcPitch + x * sizeof(Type));
    return (float)px;
}

// 先頭フレームでは履歴を初期化し、以降は同じキューで更新する。
// ホスト側では構造体を解釈せず、256バイトのバッファを確保する。
#define PAN_FRAMES 9
typedef struct {
    float2 correction;
    float2 previousStats;
    float2 gainBias;
    float2 history[PAN_FRAMES];
    int count;
    int next;
    float4 candidate[3];
} StabState;
typedef char StabStateSizeCheck[sizeof(StabState) <= 256 ? 1 : -1];

// 輝度の上下5%を除外して平均と標準偏差を求める。
// 相関面のピーク探索と同じ256スレッドで処理する。
__kernel void stab_prepare(__global const float2 *luma, __global const float2 *corr,
                           __global StabState *state, int first) {
    const int i = get_local_id(0);
    __local uint hist[256];
    __local int peak[256];
    hist[i] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    int best = i;
    float value = -INFINITY;
    for (int j = i; j < FFT_N * FFT_N; j += 256) {
        if (j % 7 == 0) {
            atomic_inc(&hist[convert_uint_sat_rte(clamp(luma[j].x, 0.0f, 1.0f) * 255.0f)]);
        }
        if (!first && corr[j].x > value) {
            best = j;
            value = corr[j].x;
        }
    }
    peak[i] = best;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (i != 0) return;

    const int samples = (FFT_N * FFT_N + 6) / 7;
    const int trim = samples / 20;
    int seen = 0;
    float sum = 0.0f, sum2 = 0.0f;
    int pos = 0;
    for (int j = 0; j < 256; j++) {
        const int end = seen + (int)hist[j];
        const int n = max(0, min(end, samples - trim) - max(seen, trim));
        const float v = j / 255.0f;
        sum += n * v;
        sum2 += n * v * v;
        seen = end;
        if (!first) {
            const int p = peak[j];
            if (corr[p].x > corr[pos].x || (corr[p].x == corr[pos].x && p < pos)) pos = p;
        }
    }
    const float mean = sum / (samples - 2 * trim);
    const float dev = sqrt(max(0.0f, sum2 / (samples - 2 * trim) - mean * mean));
    if (first) {
        state->count = state->next = 0;
        state->correction = 0.0f;
    } else {
        const float2 prev = state->previousStats;
        const float gain = prev.y > 0.01f ? dev / prev.y : 1.0f;
        state->gainBias = (float2)(gain, mean - gain * prev.x);
        int2 xy = (int2)(pos % FFT_N, pos / FFT_N);
        xy = select(xy, xy - FFT_N, xy > FFT_N / 2);
        state->candidate[0] = state->candidate[1] = 0.0f;
        state->candidate[2] = (float4)(convert_float2(xy), 0.0f, all(xy == 0) ? 1.0f : 0.0f);
    }
    state->previousStats = (float2)(mean, dev);
}

#define BLOCKS 900
// 各ブロックの勾配行列と残差、信頼度の分子・分母を並列に集計する。
inline float8 stab_sum(__local float8 *tmp, float8 val, int i) {
    tmp[i] = val;
    for (int step = get_local_size(0) / 2; step; step >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < step) tmp[i] += tmp[i + step];
    }
    return i == 0 ? tmp[0] : (float8)(0.0f);
}

// 8×8の外周1ブロックを除く30×30ブロック。候補は微動、原点、相関ピークの順。
__kernel void stab_measure(__global const float2 *cur, __global const float2 *prev,
                           __global const StabState *state, __global float8 *sums, int round) {
    const int group = get_group_id(0);
    const int k = group / BLOCKS, b = group % BLOCKS;
    const float4 c = state->candidate[k];
    if ((k == 0 && round < 2) || c.w != 0.0f) return;
    const int i = get_local_id(0);
    const int2 origin = (int2)(b % 30 + 1, b / 30 + 1) * 8;
    const int2 shift = convert_int2_rtn(-c.xy);
    const int2 start = origin + shift;
    const int valid = all(start >= 0) && all(start + 8 < FFT_N);
    const int p = (origin.y + i / 8) * FFT_N + origin.x + i % 8;
    const float gx = (cur[p+1].x - cur[p-1].x) * 0.5f;
    const float gy = (cur[p+FFT_N].x - cur[p-FFT_N].x) * 0.5f;
    float diff = 0.0f;
    if (valid) {
        const int q = p + shift.y * FFT_N + shift.x;
        const float2 f = -c.xy - convert_float2(shift);
        const float v = mix(mix(prev[q].x, prev[q+1].x, f.x),
                            mix(prev[q+FFT_N].x, prev[q+FFT_N+1].x, f.x), f.y);
        diff = cur[p].x - (v * state->gainBias.x + state->gainBias.y);
    }
    __local float8 tmp[64];
    float8 s = stab_sum(tmp, (float8)(gx*gx, gx*gy, gy*gy, gx*diff, gy*diff, 0, 0, 0), i);
    if (i == 0) {
        const float limit = round == 0 ? 0.5f : round == 1 ? 0.25f : round == 2 ? 0.12f : 0.08f;
        const float detail = s.s0 + s.s2;
        const float weight = 1.0f / (detail + 0.012f);
        const float dist = dot(s.s34, s.s34) / (detail * detail + 1e-12f);
        const float agree = valid ? weight * exp(-0.5f * dist / (limit * limit)) : 0.0f;
        s *= agree;
        s.s5 = agree * detail;
        s.s6 = weight * detail;
        sums[group] = s;
    }
}

__kernel void stab_refine(__global StabState *state, __global const float8 *sums, int round) {
    const int k = get_group_id(0), i = get_local_id(0);
    float4 c = state->candidate[k];
    if ((k == 0 && round < 2) || c.w != 0.0f) return;
    float8 s = 0.0f;
    for (int j = i; j < BLOCKS; j += 128) s += sums[k * BLOCKS + j];
    __local float8 tmp[128];
    s = stab_sum(tmp, s, i);
    if (i == 0) {
        const float det = s.s0 * s.s2 - s.s1 * s.s1;
        if (det < 1e-6f) {
            c.zw = (float2)(0.0f, 1.0f);
        } else {
            c.xy -= clamp((float2)(s.s2*s.s3 - s.s1*s.s4, s.s0*s.s4 - s.s1*s.s3) / det, -1.0f, 1.0f);
            c.z = s.s5 / s.s6;
        }
        state->candidate[k] = c;
    }
}

// 画面全体の移動からパン速度を除き、平滑化した位置と現在位置の差を保持する。
__kernel void stab_update(__global StabState *state, int width, int height,
                          float trust, float damping, float maxShift) {
    float4 best = state->candidate[0];
    for (int i = 1; i < 3; i++) {
        if (state->candidate[i].z > best.z + 0.1f) best = state->candidate[i];
    }
    float2 move = 0.0f;
    if (best.z < trust) {
        state->count = state->next = 0;
        if (best.z < trust * 0.5f) state->correction = 0.0f;
    } else {
        const float2 raw = best.xy * (float2)(width, height) / FFT_N;
        state->history[state->next] = raw;
        state->next = (state->next + 1) % PAN_FRAMES;
        const int n = min(state->count + 1, PAN_FRAMES);
        state->count = n;
        if (n >= 3) {
            // 単発の揺れがパン速度に残らないよう各軸の最大・最小を除く。
            float2 sum = 0.0f, lo = raw, hi = raw;
            for (int i = 0; i < n; i++) {
                const float2 v = state->history[i];
                sum += v;
                lo = min(lo, v);
                hi = max(hi, v);
            }
            move = raw - (sum - lo - hi) / (float)(n - 2);
            if (any(fabs(move) > maxShift)) {
                move = 0.0f;
                state->count = state->next = 0;
            }
        }
    }
    const float2 correction = clamp(damping * (state->correction - move), -maxShift, maxShift);
    state->correction = select(correction, (float2)(0.0f), fabs(correction) < 0.1f);
}

// ---------------------------------------------------------------------------
// stab_warp: bilinear-sample the input plane at (ox + 0.5 - shiftX,
// oy + 0.5 - shiftY), writing one output pixel per work-item.
//
// 各プレーンのサブサンプリングと補正強度を反映する。
//
// fill_value: pixel value used for out-of-bounds samples in BLACK mode.
// Luma plane should pass 0; chroma planes should pass the neutral mid-
// grey value (1 << (bit_depth - 1)) so a black border looks actually
// black rather than green-tinted.
// ---------------------------------------------------------------------------
__kernel void stab_warp(
    const __global uchar *pSrc, const int srcPitch,
    __global       uchar *pDst, const int dstPitch,
    const int width, const int height,
    __global const StabState *state, const float scaleX, const float scaleY,
    const int border_mode,
    const int fill_value
) {
    const int ox = get_global_id(0);
    const int oy = get_global_id(1);
    if (ox >= width || oy >= height) return;

    const float shiftX = state->correction.x * scaleX;
    const float shiftY = state->correction.y * scaleY;
    if (shiftX == 0.0f && shiftY == 0.0f) {
        *(__global Type *)(pDst + oy * dstPitch + ox * sizeof(Type)) =
            *(const __global Type *)(pSrc + oy * srcPitch + ox * sizeof(Type));
        return;
    }

    // Pixel-centre coordinate in the source after the inverse-of-camera
    // shift. The 2x2 patch we sample has its top-left corner at
    // (sxc, syc) = (sx_f - 0.5, sy_f - 0.5).
    const float sx_f = (float)ox + 0.5f - shiftX;
    const float sy_f = (float)oy + 0.5f - shiftY;
    const float sxc  = sx_f - 0.5f;
    const float syc  = sy_f - 0.5f;
    const int sx0 = (int)floor(sxc);
    const int sy0 = (int)floor(syc);
    const float fx = sxc - (float)sx0;
    const float fy = syc - (float)sy0;

    const float v00 = stab_sample(pSrc, srcPitch, sx0,     sy0,     width, height, border_mode, fill_value);
    const float v10 = stab_sample(pSrc, srcPitch, sx0 + 1, sy0,     width, height, border_mode, fill_value);
    const float v01 = stab_sample(pSrc, srcPitch, sx0,     sy0 + 1, width, height, border_mode, fill_value);
    const float v11 = stab_sample(pSrc, srcPitch, sx0 + 1, sy0 + 1, width, height, border_mode, fill_value);

    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx          * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx          * fy;
    const float v = v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11;

    const float vc = (v < 0.0f) ? 0.0f : ((v > (float)max_val) ? (float)max_val : v);
    *(__global Type *)(pDst + oy * dstPitch + ox * sizeof(Type)) = (Type)(vc + 0.5f);
}
