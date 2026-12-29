#pragma once

// Kernels that do the work of several launches at once, for narrow passes of up to kFusedMaxCols columns (decode and
// verify). Two more, k_router_post and k_hand_finish, are in qwen4exp_hybrid.cuh, because they also exchange data with
// the host. A launch costs the GPU 2 to 5 us beside its work and the host about 6 us, and a layer had more than 30 of
// them.
//
// Each computes what the kernels named at it compute, bit for bit (native/tools/qwen4exp_check compares them): the
// same device functions on the same values, with every sum in the same order.
//
// The trunk's matrices must be Q8_0 (kTrunkCode), as in the published files of the model. The engine launches the
// separate kernels for any other format.

#include <cstdint>

#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_ops.cuh"
#include "qwen4exp_tc.cuh"

namespace q4x {

constexpr int kTrunkCode = akd::kQtQ8_0;
constexpr int kFusedMaxCols = 6;
static_assert(kFusedMaxCols == kGroupMaxCols, "VramGroup capacity matches kFusedMaxCols");
constexpr int kFusedThreads = 128;  // per block of the kernels made of matrix rows
constexpr int kTrunkRows = kFusedThreads / 32 * akd::qgemv_ll_rows_per_warp(kTrunkCode);  // of such a block
static_assert(kFf % kTrunkRows == 0 && kD % kTrunkRows == 0, "whole blocks make up the trunk's matrices");

// Blocks that compute `rows` rows of all kNUsed experts of one column, n_mats matrices each.
__host__ __device__ constexpr int routed_blocks(int code, int n_mats, int rows) {
    return kNUsed * n_mats * ((rows + expert_group_rows(code, n_mats) - 1) / expert_group_rows(code, n_mats));
}

namespace {

// One block's rows, from row0 on, of the trunk matrix W (rows of K values, their number a multiple of kTrunkRows) times
// NC q8_1 columns xq, xd: y[c * ystride + 0..kTrunkRows), with 32-value sums (qwen4exp_tc.cuh).
template <int NC>
__device__ __forceinline__ void trunk_rows(const uint8_t* W, int row0, int K, const int8_t* xq, const float* xd,
                                           float* y, int ystride) {
    qgemv_q8_0_s32_rows_mc<NC>(
        W + static_cast<size_t>(row0) * akd::qt_bytes(kTrunkCode, static_cast<size_t>(K)), xq, xd, y, ystride,
        kTrunkRows, K, NC);
}

// ---- Hyper-connection mix, from the down_inject product on: k_hc_lo, 32-value-sum `up` (qwen4exp_tc.cuh) and
// k_hc_pre<FUSED>, reading `up` (2.23 MB/mixer) once across all NC columns. y: rows of the down product, di_rows per
// column; inj may be null. The up product and the q8_1 form of lo are not written.
// grid (kD / 32), kHcUpThreads threads (faster than 256 or 1024 on an RTX 4060).
constexpr int kHcUpThreads = 512;

template <bool FUSED, int NC>
__global__ void __launch_bounds__(kHcUpThreads) k_hc_up_pre(const float* y, int di_rows, const uint8_t* up,
                                                            const float* xn, float* cur, int8_t* cq, float* cd,
                                                            float* inj) {
    static_assert(NC >= 1 && NC <= kFusedMaxCols, "NC out of fused range");
    __shared__ __align__(16) int8_t loq[NC][kLow];
    __shared__ float lod[NC][kLow / 32];
    __shared__ float g[NC][kHc][32];
    // 512 threads = 2 groups of kLow (256), preparing up to 2 columns of loq/lod in parallel.
    const int half = threadIdx.x >> 8;
    const int tid = threadIdx.x & 255;
    const int warp8 = tid >> 5;
    const int lane8 = tid & 31;
#pragma unroll
    for (int c = half; c < NC; c += 2) {
        const float* yc = y + static_cast<size_t>(c) * di_rows;
        const float v = __fmul_rn(0.25f, yc[tid]);
        akd::q8_1_ll_lane(g_silu(v), loq[c] + 32 * warp8, lod[c] + warp8, lane8);
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < NC * kHc) {
        const int c = threadIdx.x / kHc;
        const int s = threadIdx.x % kHc;
        inj[c * kHc + s] = hc_inject(y + static_cast<size_t>(c) * di_rows, s);
    }
    __syncthreads();
    const int i0 = blockIdx.x * 32;
    // 512 threads = 128 four-lane groups: all 4 streams x 32 rows computed in one pass with 32-value sums,
    // loading each Q8_0 weight block once for all NC columns.
    const int grp = threadIdx.x >> 2;
    const int t = threadIdx.x & 3;
    const int s = grp >> 5;
    const int row = grp & 31;
    const uint8_t* wrow =
        up + static_cast<size_t>(s * kD + i0 + row) * akd::qt_bytes(kTrunkCode, static_cast<size_t>(kLow));
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
#pragma unroll
    for (int b = 0; b < kLow / 32; b += 2) {
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            const int bi = b + o;
            const TcQ8Row w = tc_load_row(wrow + static_cast<size_t>(bi) * 34, t, o);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int2 x = *reinterpret_cast<const int2*>(loq[c] + bi * 32 + 8 * t);
                int sum = __dp4a(w.w0, x.x, 0);
                sum = __dp4a(w.w1, x.y, sum);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                if (t == 0) acc[c] = __fmaf_rn(__fmul_rn(w.d, lod[c][bi]), akd::qg_unbias(sum + akd::kQgBiasBits), acc[c]);
            }
        }
    }
    if (t == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) g[c][s][row] = acc[c];
    }
    __syncthreads();
    const int c = threadIdx.x >> 5;
    if (c >= NC) return;
    const int lane = threadIdx.x & 31;
    const float* xnc = xn + static_cast<size_t>(c) * kDH;
    float x[kHc], gate[kHc];
#pragma unroll
    for (int st = 0; st < kHc; ++st) {
        x[st] = xnc[st * kD + i0 + lane];
        gate[st] = g[c][st][lane];
    }
    const float r = hc_mean<FUSED>(x, gate);
    cur[static_cast<size_t>(c) * kD + i0 + lane] = r;
    akd::q8_1_ll_lane(r, cq + static_cast<size_t>(c) * kD + i0, cd + static_cast<size_t>(c) * (kD / 32) + i0 / 32, lane);
}

// ---- The shared expert together with the routed ones: the first blocks work on the shared expert (reading its weights
// once for all NC columns), the others on the NC * 8 pairs, as the grouped expert kernels do. The launches follow wait
// A, because the pairs need the pointer table.
constexpr int kSharedInBlocks = 1 + 2 * kFf / kTrunkRows;
constexpr int kSharedDownBlocks = kD / kTrunkRows;

// Bit-identical indirect multi-column variant of akd::qgemv_ll_rows_mc: reads each weight block of W once into
// registers and applies it to nc (1..NC) gathered input columns x_idx[c] writing gathered output slots y_idx[c]
// at stride `ystride`.
template <int code, int NC>
__device__ __forceinline__ void qgemv_ll_rows_gather(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
                                                     int ystride, int rows, int K, int nc, const int (&x_idx)[NC],
                                                     const int (&y_idx)[NC]) {
    using namespace akd;
    static_assert(code == kQtQ8_0 || code == kQtQ4_K || code == kQtQ5_K || code == kQtQ6_K || code == kQtIQ4_XS,
                  "q8_1-activation formats only");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const size_t row_bytes = qt_bytes(code, static_cast<size_t>(K));
    const int kd = K >> 5;
    if constexpr (code == kQtQ8_0) {
        const int t = lane & 3;
        const int nb = K >> 5;
        for (int row = warp; row < rows; row += nwarps) {
            const uint8_t* rowp = W + static_cast<size_t>(row) * row_bytes;
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.f;
            for (int b = lane >> 2; b < nb; b += 8) {
                const uint8_t* blk = rowp + b * 34;
                const int w0 = qg_ld_b2(blk + 2 + t * 8);
                const int w1 = qg_ld_b2(blk + 6 + t * 8);
                const float d = qg_half(blk);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < nc) {
                        const int xc = x_idx[c];
                        acc[c] = q8_ll_col(acc[c], w0, w1, d, xq + static_cast<size_t>(xc) * K + b * 32 + t * 8,
                                           xd[static_cast<size_t>(xc) * kd + b]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = qg_warp_sum(acc[c]);
                if (lane == 0 && c < nc) y[static_cast<size_t>(y_idx[c]) * ystride + row] = v;
            }
        }
    } else {
        constexpr int bb = qt_block_bytes(code);
        const int half = lane >> 4;
        const int sub = lane & 15;
        const int t = sub & 7;
        const int nb = K >> 8;
        for (int base = warp * 2; base < rows; base += nwarps * 2) {
            const int row = base + half;
            const bool valid = row < rows;
            const uint8_t* rowp = W + static_cast<size_t>(valid ? row : base) * row_bytes;
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.f;
            if (valid) {
                for (int b = sub >> 3; b < nb; b += 2) {
                    const uint8_t* blk = rowp + static_cast<size_t>(b) * bb;
                    const int8_t* xb = xq + b * 256;
                    const float* db = xd + b * 8;
                    if constexpr (code == kQtQ4_K || code == kQtQ5_K) {
                        const Q45kLl L = q45k_ll_lane<code == kQtQ5_K>(blk, t);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            if (c < nc) {
                                const int xc = x_idx[c];
                                acc[c] = q45k_ll_col(acc[c], L, xb + static_cast<size_t>(xc) * K,
                                                     db + static_cast<size_t>(xc) * kd);
                            }
                        }
                    } else if constexpr (code == kQtQ6_K) {
                        const Q6kLl L = q6k_ll_lane(blk, t);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            if (c < nc) {
                                const int xc = x_idx[c];
                                acc[c] = q6k_ll_col(acc[c], L, xb + static_cast<size_t>(xc) * K,
                                                    db + static_cast<size_t>(xc) * kd);
                            }
                        }
                    } else {
                        const Iq4xsLl L = iq4xs_ll_lane(blk, t);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            if (c < nc) {
                                const int xc = x_idx[c];
                                acc[c] = iq4xs_ll_col(acc[c], L, xb + static_cast<size_t>(xc) * K + 32 * t,
                                                      db[static_cast<size_t>(xc) * kd + t]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float v = acc[c];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (valid && sub == 0 && c < nc) y[static_cast<size_t>(y_idx[c]) * ystride + row] = v;
            }
        }
    }
    __syncthreads();
}

template <int code, int N, int NC>
__device__ __forceinline__ void expert_group_block_mc(const uint8_t* expert, int bx, size_t off0, size_t off1,
                                                      const int8_t* xq, const float* xd, float* y0, float* y1, int rows,
                                                      int K, int nc, const int (&x_idx)[NC], const int (&y_idx)[NC]) {
    static_assert(N == 1 || N == 2, "gate + up, or one matrix");
    if (!expert || nc <= 0) return;
    constexpr int per_block = expert_group_rows(code, N);
    const int blocks = (rows + per_block - 1) / per_block;
    const bool second = N == 2 && bx >= blocks;
    const int row0 = (second ? bx - blocks : bx) * per_block;
    qgemv_ll_rows_gather<code, NC>(
        expert + (second ? off1 : off0) + static_cast<size_t>(row0) * akd::qt_bytes(code, static_cast<size_t>(K)), xq,
        xd, (second ? y1 : y0) + row0, rows, min(per_block, rows - row0), K, nc, x_idx, y_idx);
}

// The shared expert's gate logit (k_fgemv, F32), gate and up (32-value-sum Q8_0), and routed VRAM experts' gate and up
// (off1: where up starts in an expert). For NC >= 2, identical VRAM experts shared across columns are deduplicated via
// `groups[0..*n_groups)` so each expert's weights are read once from VRAM for all columns that chose it.
// grid kSharedInBlocks + NC * routed_blocks(code, 2, kFf), kFusedThreads threads.
template <int code, int NC>
__global__ void __launch_bounds__(kFusedThreads)
    k_experts_in(const float* cur, const int8_t* xq, const float* xd, const uint8_t* sh_gate_inp,
                 const uint8_t* sh_gate, const uint8_t* sh_up, float* sg, float* gs, float* us,
                 const uint8_t* const* ptrs, const VramGroup* groups, const int* n_groups, size_t off1, float* eg,
                 float* eu) {
    const int b = blockIdx.x;
    if (b == 0) {
        akd::fgemv_rows_mc<akd::kQtF32, NC>(sh_gate_inp, cur, sg, 1, 1, kD, NC);
    } else if (b < kSharedInBlocks) {
        const int row = (b - 1) * kTrunkRows;
        const bool up = row >= kFf;
        const int row0 = up ? row - kFf : row;
        trunk_rows<NC>(up ? sh_up : sh_gate, row0, kD, xq, xd, (up ? us : gs) + row0, kFf);
    } else {
        constexpr int blocks = routed_blocks(code, 2, kFf) / kNUsed;  // of one expert
        const int u = (b - kSharedInBlocks) / blocks;
        if constexpr (NC == 1) {
            const size_t c = static_cast<size_t>(u / kNUsed);
            expert_group_block<code, 2>(ptrs[u], (b - kSharedInBlocks) % blocks, 0, off1, xq + c * kD,
                                        xd + c * (kD / 32), eg + static_cast<size_t>(u) * kFf,
                                        eu + static_cast<size_t>(u) * kFf, kFf, kD);
        } else {
            if (u >= *n_groups) return;
            const VramGroup g = groups[u];
            int x_idx[NC], y_idx[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const int p = i < g.n ? static_cast<int>(g.pairs[i]) : 0;
                x_idx[i] = p / kNUsed;
                y_idx[i] = p;
            }
            expert_group_block_mc<code, 2, NC>(g.ptr, (b - kSharedInBlocks) % blocks, 0, off1, xq, xd, eg, eu, kFf, kD,
                                               g.n, x_idx, y_idx);
        }
    }
}

// k_swiglu of the shared expert (blockIdx.y >= pairs) and k_swiglu_expert_group of the pairs.
// grid (kFf / 256, T * (kNUsed + 1)), 256 threads.
__global__ void __launch_bounds__(256)
    k_experts_act(const float* gs, const float* us, int8_t* swq, float* swd, const uint8_t* const* ptrs,
                  const float* eg, const float* eu, int8_t* esq, float* esd, int pairs) {
    const size_t b0 = blockIdx.x * 256;
    if (static_cast<int>(blockIdx.y) >= pairs) {
        const size_t c = static_cast<size_t>(blockIdx.y - pairs);
        const size_t at = c * kFf + b0;
        swiglu_block(gs + at, us + at, swq + at, swd + at / 32);
        return;
    }
    if (!ptrs[blockIdx.y]) return;
    const size_t at = static_cast<size_t>(blockIdx.y) * kFf + b0;
    swiglu_expert_block(eg + at, eu + at, esq + at, esd + at / 32);
}

// The down products: 32-value-sum Q8_0 of the shared expert's and deduplicated routed VRAM experts' (off: where down
// starts in an expert). grid kSharedDownBlocks + NC * routed_blocks(code, 1, kD), kFusedThreads threads.
template <int code, int NC>
__global__ void __launch_bounds__(kFusedThreads)
    k_experts_down(const uint8_t* sh_down, const int8_t* swq, const float* swd, float* sh, const uint8_t* const* ptrs,
                   const VramGroup* groups, const int* n_groups, size_t off, const int8_t* esq, const float* esd,
                   float* ybuf) {
    const int b = blockIdx.x;
    if (b < kSharedDownBlocks) {
        trunk_rows<NC>(sh_down, b * kTrunkRows, kFf, swq, swd, sh + b * kTrunkRows, kD);
        return;
    }
    constexpr int blocks = routed_blocks(code, 1, kD) / kNUsed;  // of one expert
    const int u = (b - kSharedDownBlocks) / blocks;
    if constexpr (NC == 1) {
        expert_group_block<code, 1>(ptrs[u], (b - kSharedDownBlocks) % blocks, off, 0,
                                    esq + static_cast<size_t>(u) * kFf, esd + static_cast<size_t>(u) * (kFf / 32),
                                    ybuf + static_cast<size_t>(u) * kD, nullptr, kD, kFf);
    } else {
        if (u >= *n_groups) return;
        const VramGroup g = groups[u];
        int x_idx[NC], y_idx[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const int p = i < g.n ? static_cast<int>(g.pairs[i]) : 0;
            x_idx[i] = p;
            y_idx[i] = p;
        }
        expert_group_block_mc<code, 1, NC>(g.ptr, (b - kSharedDownBlocks) % blocks, off, 0, esq, esd, ybuf, nullptr, kD,
                                           kFf, g.n, x_idx, y_idx);
    }
}

}  // namespace
}  // namespace q4x
