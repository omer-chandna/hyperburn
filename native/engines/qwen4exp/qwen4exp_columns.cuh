#pragma once

// Kernels for many columns: the values of kernels of qwen4exp_ops.cuh, bit for bit (native/tools/qwen4exp_check
// compares them), with less work or fewer trips to VRAM. For a few columns those are as fast or faster, except for
// sparse attention.

#include <cstdint>

#include "qgemm_ll.cuh"
#include "qwen4exp_kv.cuh"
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

// ---- Attention: k_attn for all query heads of a KV head at once. As there, warp w takes keys w, w + 8, ..., but
// kAttnKeys of them at a time: their dots with all heads are summed over the lanes together, and every lane computes
// the softmax step of one dot (for 32 dots 31 shuffles and 2 exponentials a lane, not 160 and 64).
constexpr int kAttnHeads = kHq / kHkv;
constexpr int kAttnKeys = 32 / kAttnHeads;

// The 8 fp16 values in raw.
__device__ __forceinline__ void half8(const uint4& raw, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(h[j]);
        f[2 * j] = v.x;
        f[2 * j + 1] = v.y;
    }
}

// SPARSE: the keys are the cells of the column's kIdxTopBlocks blocks in sel, then those after the last whole block;
// otherwise sel is not read. TIERED: reads packed 4-token blocks from `blocks` using `sel` as VRAM slot indices (and
// `tail_slots[c]` for the open-block tail when SPARSE; dense blocks 0..kKvDenseBlocks-1 live in slots 0..).
// grid (Hkv, T), 256 threads.
template <bool SPARSE, int MODE, bool TIERED>
__device__ __forceinline__ void attn_columns_impl(const float* q, KvView kv, const uint8_t* blocks, const float* qg,
                                                  const int* sel, const int* tail_slots, float* y, int pos0) {
    constexpr int H = kAttnHeads, K = kAttnKeys;
    constexpr int kMerged = 4;  // heads whose warps' sums are merged at a time: shared memory has no room for all
    __shared__ float sm_m[8][H];
    __shared__ float sm_l[8][H];
    __shared__ float sm_o[8][kMerged][kHd];
    __shared__ __align__(8) float2 step[8][H * K];
    const int g = blockIdx.x;
    const int c = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int seen = pos0 + c + 1;
    const int tail = seen & (kIdxPool - 1);  // cells after the last pooled block
    const int n_cells = SPARSE ? kIdxTopK + tail : seen;
    const int* sel_c = sel + static_cast<size_t>(c) * kIdxTopBlocks;
    [[maybe_unused]] const int tail_slot = (TIERED && SPARSE && tail > 0) ? tail_slots[c] : 0;
    [[maybe_unused]] const auto tok_at = [&](int u) {
        return SPARSE ? (u < kIdxTopK ? sel_c[u >> 2] * kIdxPool + (u & 3) : seen - tail + (u - kIdxTopK)) : u;
    };
    [[maybe_unused]] const auto tiered_at = [&](int u, KvView& out_kv, int& out_sub) {
        int slot;
        if constexpr (SPARSE) {
            if (u < kIdxTopK) {
                slot = sel_c[u >> 2];
                out_sub = u & 3;
            } else {
                slot = tail_slot;
                out_sub = u - kIdxTopK;
            }
        } else {
            slot = u >> 2;
            out_sub = u & 3;
        }
        out_kv = kv_slot_view<MODE>(blocks, slot);
    };
    float qr[H][8], acc[H][8], l[H], dots[H * K];
#pragma unroll
    for (int r = 0; r < H; ++r) {
        l[r] = 0.f;
        const float* qh = q + (static_cast<size_t>(c) * kHq + g * H + r) * kHd + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            qr[r][j] = qh[j] * 0.0625f;  // 1/sqrt(256), exact
            acc[r][j] = 0.f;
        }
    }
    const auto dot = [&](const float* k, int r) {
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d = __fmaf_rn(qr[r][j], k[j], d);
        return d;
    };
    // The online softmax takes one more value v: corr rescales what it has, p is the value's weight.
    const auto take = [&](int r, float corr, float p, const float* v) {
        l[r] = __fmaf_rn(corr, l[r], p);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][j] = __fmaf_rn(corr, acc[r][j], __fmul_rn(p, v[j]));
    };
    const int k = lane % K;  // this lane's dot is that of head lane / K and key k
    float head_max = -1.0e30f;  // of the keys taken so far, for this lane's head
    int u = warp;
#pragma unroll 1
    for (; u + 8 * (K - 1) < n_cells; u += 8 * K) {
        KvValPrefetch<MODE> vraw[K];
#pragma unroll
        for (int i = 0; i < K; ++i) {
            float kf[8];
            if constexpr (TIERED) {
                KvView bv;
                int sub;
                tiered_at(u + 8 * i, bv, sub);
                vraw[i].load(bv, sub, g, lane);
                kv_load_k8<MODE>(bv, sub, g, lane, kf);
            } else {
                const int t = tok_at(u + 8 * i);
                vraw[i].load(kv, t, g, lane);
                kv_load_k8<MODE>(kv, t, g, lane, kf);
            }
#pragma unroll
            for (int r = 0; r < H; ++r) dots[r * K + i] = dot(kf, r);
        }
        akd::qg_tile_sum<H * K, 16>(dots, lane);
        // The maximum before key k: over the head's keys before it, by doubling, and all earlier ones.
        float before = __shfl_up_sync(0xffffffff, dots[0], 1);
        if (k == 0) before = -1.0e30f;
#pragma unroll
        for (int d = 1; d < K; d *= 2) {
            const float more = __shfl_up_sync(0xffffffff, before, d);
            if (k >= d) before = fmaxf(before, more);
        }
        before = fmaxf(head_max, before);
        const float mn = fmaxf(before, dots[0]);
        step[warp][lane] = make_float2(g_exp(before - mn), g_exp(dots[0] - mn));
        head_max = __shfl_sync(0xffffffff, mn, lane | (K - 1));
        __syncwarp();
#pragma unroll
        for (int i = 0; i < K; ++i) {
            float vf[8];
            vraw[i].decode(vf);
#pragma unroll
            for (int r = 0; r < H; ++r) {
                const float2 s = step[warp][r * K + i];
                take(r, s.x, s.y, vf);
            }
        }
        __syncwarp();
    }
    float m[H];
#pragma unroll
    for (int r = 0; r < H; ++r) m[r] = __shfl_sync(0xffffffff, head_max, r * K);
#pragma unroll 1
    for (; u < n_cells; u += 8) {  // the last keys, one by one
        float kf[8], vf[8];
        if constexpr (TIERED) {
            KvView bv;
            int sub;
            tiered_at(u, bv, sub);
            kv_load_k8<MODE>(bv, sub, g, lane, kf);
            kv_load_v8<MODE>(bv, sub, g, lane, vf);
        } else {
            const int t = tok_at(u);
            kv_load_k8<MODE>(kv, t, g, lane, kf);
            kv_load_v8<MODE>(kv, t, g, lane, vf);
        }
#pragma unroll
        for (int r = 0; r < H; ++r) {
            const float d = akd::qg_warp_sum(dot(kf, r));
            const float mn = fmaxf(m[r], d);
            take(r, g_exp(m[r] - mn), g_exp(d - mn), vf);
            m[r] = mn;
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < H; ++r) {
            sm_m[warp][r] = m[r];
            sm_l[warp][r] = l[r];
        }
    }
#pragma unroll
    for (int r0 = 0; r0 < H; r0 += kMerged) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kMerged; ++r) {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_o[warp][r][lane * 8 + j] = acc[r0 + r][j];
        }
        __syncthreads();
#pragma unroll 1
        for (int r = 0; r < kMerged; ++r) {
            const int d = threadIdx.x;
            float M = -1.0e30f;
#pragma unroll
            for (int w = 0; w < 8; ++w) M = fmaxf(M, sm_m[w][r0 + r]);
            float L = 0.f, o = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float e = sm_l[w][r0 + r] > 0.f ? g_exp(sm_m[w][r0 + r] - M) : 0.f;
                L = __fmaf_rn(sm_l[w][r0 + r], e, L);
                o = __fmaf_rn(sm_o[w][r][d], e, o);
            }
            const int h = g * H + r0 + r;
            const float val = o / L;
            const float gate = qg[static_cast<size_t>(c) * kHq * 2 * kHd + h * 2 * kHd + kHd + d];
            y[static_cast<size_t>(c) * kHq * kHd + h * kHd + d] = __fmul_rn(g_sigmoid(gate), val);
        }
    }
}

template <bool SPARSE, int MODE = kKvFp16>
__global__ void __launch_bounds__(256) k_attn_columns_kv(const float* q, KvView kv, const float* qg, const int* sel,
                                                         float* y, int pos0) {
    attn_columns_impl<SPARSE, MODE, false>(q, kv, nullptr, qg, sel, nullptr, y, pos0);
}

template <bool SPARSE, int MODE = kKvFp16>
__global__ void __launch_bounds__(256) k_attn_columns_tiered(const float* q, const uint8_t* blocks, const float* qg,
                                                             const int* sel_slots, const int* tail_slots, float* y,
                                                             int pos0) {
    attn_columns_impl<SPARSE, MODE, true>(q, KvView{}, blocks, qg, sel_slots, tail_slots, y, pos0);
}

// Legacy fp16 entry point kept for check_ops.cu backward compatibility.
template <bool SPARSE>
__global__ void __launch_bounds__(256) k_attn_columns(const float* q, const __half* kc, const __half* vc,
                                                      const float* qg, const int* sel, float* y, int pos0) {
    KvView kv{};
    kv.kc = kc;
    kv.vc = vc;
    attn_columns_impl<SPARSE, kKvFp16, false>(q, kv, nullptr, qg, sel, nullptr, y, pos0);
}

}  // namespace
}  // namespace q4x
