#pragma once

// Kernels for many columns: the values of kernels of qwen4exp_ops.cuh, bit for bit (native/tools/qwen4exp_check
// compares them), with less work or fewer trips to VRAM. For a few columns those are as fast or faster.

#include <cstdint>

#include "qgemm_ll.cuh"
#include "qwen4exp_ops.cuh"

namespace q4x {
namespace {

// ---- Hyper-connection mix: k_hc_post, k_hc_norm, k_gemv_ll of `up` and k_hc_pre. Those write the normed streams and
// the gates to VRAM and read them back, half of all that a column moves in a mix, and at 1,024 columns that is what they
// wait for. Here the gates stay in the block that computes them, and the normed streams are computed again from the
// residual and the inverse norms.

// k_hc_norm, but for the f32 form of the result: inv gets the stream's inverse norm. ADD: k_hc_post before it, in the
// same pass over R (o and inj are not read otherwise). inv [T][hc]. grid (hc, T), 256 threads.
template <bool ADD>
__global__ void __launch_bounds__(256) k_hc_add_norm(float* R, const float* o, const float* inj, const float* gamma,
                                                     float* inv, int8_t* xq, float* xd, float eps) {
    __shared__ float sm[8];
    const int s = blockIdx.x;
    const size_t c = blockIdx.y;
    float* x = R + c * kDH + s * kD;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x + 256 * j;
        v[j] = x[i];
        if constexpr (ADD) {
            v[j] = hc_combine(v[j], o[c * kD + i], inj[c * kHc + s]);
            x[i] = v[j];
        }
        ss = __fmaf_rn(v[j], v[j], ss);
    }
    ss = block_sum<8>(ss, sm);
    const float r = hc_inverse_norm(ss, eps);
    if (threadIdx.x == 0) inv[c * kHc + s] = r;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t base = c * kDH + s * kD + 32 * warp + 256 * j;  // this warp's 32-value block
        akd::q8_1_ll_lane(hc_normed(r, v[j], gamma[s * kD + threadIdx.x + 256 * j]), xq + base, xd + base / 32, lane);
    }
}

// The up product and k_hc_pre<true>. A block computes 32 values of cur for kHcMixCols columns: first their gates in all
// four streams, tile by tile, then the values and the q8_1 block of one column after the other. For fewer columns, loq
// and lod must be readable for kHcMixCols. grid hc_mix_grid(T), kHcMixThreads threads.
constexpr int kHcMixCols = 16;
constexpr int kHcMixRows = 128 / kHcMixCols;
constexpr int kHcMixThreads = 64;

__host__ inline dim3 hc_mix_grid(int T) { return dim3((T + kHcMixCols - 1) / kHcMixCols, kD / 32); }

template <int code>
__global__ void __launch_bounds__(kHcMixThreads)
    k_hc_mix(const float* R, const float* inv, const float* gamma, const uint8_t* up, const int8_t* loq,
             const float* lod, float* cur, int8_t* cq, float* cd, int T) {
    using F = akd::QgTile<code>;
    constexpr int C = kHcMixCols, kEach = kHcMixRows / kHc;  // values of cur that a tile makes the gates of
    constexpr int kWarps = kHcMixThreads / 32;
    constexpr size_t row_bytes = kLow / F::kGroup * F::kGroupBytes;
    __shared__ float g[C][kHc][32];
    const int c0 = min(static_cast<int>(blockIdx.x) * C, max(T - C, 0)), i0 = blockIdx.y * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const akd::QgRun<akd::QgActQ8, C, kLow> cols = {akd::QgActQ8{loq, lod}.at(static_cast<size_t>(c0) * kLow)};
#pragma unroll 1
    for (int first = warp * kEach; first < 32; first += kWarps * kEach) {
        const uint8_t* w = up + static_cast<size_t>(i0 + first) * row_bytes;
        float* to = &g[0][0][first];
        akd::qgemm_ll_tile<code, kHcMixRows, kLow>(
            [=](int r) { return w + (r / kEach * kD + r % kEach) * row_bytes; }, cols,
            [=](int r, int c, float v) { to[(c * kHc + r / kEach) * 32 + r % kEach] = v; });
    }
    __syncthreads();
    const int i = i0 + lane;
#pragma unroll 1
    for (int k = warp; k < C; k += kWarps) {
        const size_t c = c0 + k;
        if (c >= static_cast<size_t>(T)) return;
        float x[kHc], gate[kHc];
#pragma unroll
        for (int s = 0; s < kHc; ++s) {
            x[s] = hc_normed(inv[c * kHc + s], R[c * kDH + s * kD + i], gamma[s * kD + i]);
            gate[s] = g[k][s][lane];
        }
        const float v = hc_mean<true>(x, gate);
        cur[c * kD + i] = v;
        akd::q8_1_ll_lane(v, cq + c * kD + i0, cd + (c * kD + i0) / 32, lane);
    }
}

}  // namespace
}  // namespace q4x
