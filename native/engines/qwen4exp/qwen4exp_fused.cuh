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

#include "qwen4exp_ops.cuh"
#include "qwen4exp_tc.cuh"

namespace q4x {

constexpr int kTrunkCode = akd::kQtQ8_0;
constexpr int kFusedMaxCols = 4;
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
// k_hc_pre<FUSED>. Every block computes lo again, then the 4 x 32 rows of `up` that one q8_1 block of cur needs. y:
// rows of the down product, di_rows per column; inj may be null. The up product and the q8_1 form of lo are not written.
// grid (kD / 32, T), kHcUpThreads threads (faster than 256 or 1024 on an RTX 4060).
constexpr int kHcUpThreads = 512;

template <bool FUSED>
__global__ void __launch_bounds__(kHcUpThreads) k_hc_up_pre(const float* y, int di_rows, const uint8_t* up,
                                                            const float* xn, float* cur, int8_t* cq, float* cd,
                                                            float* inj) {
    __shared__ __align__(16) int8_t loq[kLow];
    __shared__ float lod[kLow / 32];
    __shared__ float g[kHc][32];
    const size_t c = blockIdx.y;
    const float* yc = y + c * di_rows;
    if (threadIdx.x < kLow) hc_lo_block(yc, loq, lod);
    if (inj && blockIdx.x == 0 && threadIdx.x < kHc) inj[c * kHc + threadIdx.x] = hc_inject(yc, threadIdx.x);
    __syncthreads();
    const int i0 = blockIdx.x * 32;
    // 512 threads = 128 four-lane groups: all 4 streams x 32 rows computed in one pass with 32-value sums.
    const int grp = threadIdx.x >> 2;
    const int t = threadIdx.x & 3;
    const int s = grp >> 5;
    const int row = grp & 31;
    const uint8_t* wrow =
        up + static_cast<size_t>(s * kD + i0 + row) * akd::qt_bytes(kTrunkCode, static_cast<size_t>(kLow));
    float acc = 0.f;
#pragma unroll
    for (int b = 0; b < kLow / 32; b += 2) {
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            const int bi = b + o;
            const TcQ8Row w = tc_load_row(wrow + static_cast<size_t>(bi) * 34, t, o);
            const int2 x = *reinterpret_cast<const int2*>(loq + bi * 32 + 8 * t);
            int sum = __dp4a(w.w0, x.x, 0);
            sum = __dp4a(w.w1, x.y, sum);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            if (t == 0) acc = __fmaf_rn(__fmul_rn(w.d, lod[bi]), akd::qg_unbias(sum + akd::kQgBiasBits), acc);
        }
    }
    if (t == 0) g[s][row] = acc;
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    const float* xnc = xn + c * kDH;
    float x[kHc], gate[kHc];
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
        x[s] = xnc[s * kD + i0 + lane];
        gate[s] = g[s][lane];
    }
    const float r = hc_mean<FUSED>(x, gate);
    cur[c * kD + i0 + lane] = r;
    akd::q8_1_ll_lane(r, cq + c * kD + i0, cd + c * (kD / 32) + i0 / 32, lane);
}

// ---- The shared expert together with the routed ones: the first blocks work on the shared expert (reading its weights
// once for all NC columns), the others on the NC * 8 pairs, as the grouped expert kernels do. The launches follow wait
// A, because the pairs need the pointer table.
constexpr int kSharedInBlocks = 1 + 2 * kFf / kTrunkRows;
constexpr int kSharedDownBlocks = kD / kTrunkRows;

// The shared expert's gate logit (k_fgemv, F32), gate and up (32-value-sum Q8_0), and k_expert_gemv_group<code, 2> of
// the pairs' gate and up (off1: where up starts in an expert). grid kSharedInBlocks + NC * routed_blocks(code, 2, kFf),
// kFusedThreads threads.
template <int code, int NC>
__global__ void __launch_bounds__(kFusedThreads)
    k_experts_in(const float* cur, const int8_t* xq, const float* xd, const uint8_t* sh_gate_inp,
                 const uint8_t* sh_gate, const uint8_t* sh_up, float* sg, float* gs, float* us,
                 const uint8_t* const* ptrs, size_t off1, float* eg, float* eu) {
    const int b = blockIdx.x;
    if (b == 0) {
        akd::fgemv_rows_mc<akd::kQtF32, NC>(sh_gate_inp, cur, sg, 1, 1, kD, NC);
    } else if (b < kSharedInBlocks) {
        const int row = (b - 1) * kTrunkRows;
        const bool up = row >= kFf;
        const int row0 = up ? row - kFf : row;
        trunk_rows<NC>(up ? sh_up : sh_gate, row0, kD, xq, xd, (up ? us : gs) + row0, kFf);
    } else {
        constexpr int blocks = routed_blocks(code, 2, kFf) / kNUsed;  // of a pair
        const int p = (b - kSharedInBlocks) / blocks;
        const size_t c = static_cast<size_t>(p / kNUsed);
        expert_group_block<code, 2>(ptrs[p], (b - kSharedInBlocks) % blocks, 0, off1, xq + c * kD, xd + c * (kD / 32),
                                    eg + static_cast<size_t>(p) * kFf, eu + static_cast<size_t>(p) * kFf, kFf, kD);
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

// The down products: 32-value-sum Q8_0 of the shared expert's and k_expert_gemv_group<code, 1> of the pairs' (off:
// where down starts in an expert). grid kSharedDownBlocks + NC * routed_blocks(code, 1, kD), kFusedThreads threads.
template <int code, int NC>
__global__ void __launch_bounds__(kFusedThreads)
    k_experts_down(const uint8_t* sh_down, const int8_t* swq, const float* swd, float* sh, const uint8_t* const* ptrs,
                   size_t off, const int8_t* esq, const float* esd, float* ybuf) {
    const int b = blockIdx.x;
    if (b < kSharedDownBlocks) {
        trunk_rows<NC>(sh_down, b * kTrunkRows, kFf, swq, swd, sh + b * kTrunkRows, kD);
        return;
    }
    constexpr int blocks = routed_blocks(code, 1, kD) / kNUsed;  // of a pair
    const int p = (b - kSharedDownBlocks) / blocks;
    expert_group_block<code, 1>(ptrs[p], (b - kSharedDownBlocks) % blocks, off, 0,
                                esq + static_cast<size_t>(p) * kFf, esd + static_cast<size_t>(p) * (kFf / 32),
                                ybuf + static_cast<size_t>(p) * kD, nullptr, kD, kFf);
}

}  // namespace
}  // namespace q4x
