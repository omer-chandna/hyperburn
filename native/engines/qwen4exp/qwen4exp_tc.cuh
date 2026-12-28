#pragma once

// Tensor-core and narrow Q8_0 matrix products for qwen4exp's trunk and draft layer (design §4.11 B, plan Task 17).
//
// Arithmetic contract (shared by every width 1..8192, narrow kernels, fused kernels, k_hc_mix_tc, and
// akd::ref::qgemv_q8_0_s32_dot bit for bit):
//   For each Q8_0 block b = 0, 1, ..., K/32 - 1 in ascending order:
//     sumi = exact int32 dot product of the 32 int8 weights and 32 int8 activations (|sumi| <= 524,288 < 2^22)
//     acc  = __fmaf_rn(__fmul_rn(wd[b], xd[b]), float(sumi), acc)
//
// Wide passes use INT8 tensor cores via PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (PTX ISA 7.0+,
// compute capability sm_80 or newer, matching the plugin's sm_80 minimum enforced in create_impl). Narrow passes
// (1..16 columns) and fused kernels use dp4a with warp-level 4-lane integer reduction and sequential block FMA, so
// narrow and wide paths produce identical bits. Routed experts keep their existing 8-value sums (qgemv.cuh /
// qgemm_ll.cuh / native/cpu).

#include <cstdint>
#include <vector>

#include "qgemm_ll.cuh"
#include "qwen4exp_ops.cuh"

namespace q4x {
namespace {

struct TcQ8Row {
    int w0, w1;
    float d;
};

// Loads 8 int8 weights (at offset 8*t within the 32-byte payload) and the fp16 scale of a Q8_0 block (34 bytes).
// Every row has K/32 even and starts 16-byte aligned:
// - even block (odd == 0): blk is 4-byte aligned, payload starts at +2 (2 mod 4); u[2] for t=3 reads the first 2 bytes
//   of block b+1, which always exists because K/32 is even.
// - odd block (odd == 1): blk is 2 mod 4, so blk + 2 + 8*t is already 4-byte aligned (two aligned 32-bit loads).
__device__ __forceinline__ TcQ8Row tc_load_row(const uint8_t* blk, int t, int odd) {
    if (odd) {
        const uint32_t* u = reinterpret_cast<const uint32_t*>(blk + 2 + 8 * t);
        return {static_cast<int>(u[0]), static_cast<int>(u[1]), akd::qg_half(blk)};
    }
    const uint32_t* u = reinterpret_cast<const uint32_t*>(blk + 8 * t);
    const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
    return {static_cast<int>(__funnelshift_rc(u0, u1, 16)), static_cast<int>(__funnelshift_rc(u1, u2, 16)),
            akd::qg_half(blk)};
}

// One m16n8k32 INT8 tensor-core multiply-add with kQgBiasBits added to the integer accumulator, returned as exact
// floats via qg_unbias (|sumi| <= 32 * 128 * 128 = 524,288 < 2^22). Requires sm_80+ (PTX ISA 7.0).
__device__ __forceinline__ void tc_mma_m16n8k32(float (&d)[4], const int (&a)[4], int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int r0, r1, r2, r3;
    const int c = akd::kQgBiasBits;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c));
    d[0] = akd::qg_unbias(r0);
    d[1] = akd::qg_unbias(r1);
    d[2] = akd::qg_unbias(r2);
    d[3] = akd::qg_unbias(r3);
#else
    // Fallback with identical 32-value integer sums if ever compiled below sm_80 (not built by the sm_80+ plugin).
    const int lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
    int r[4] = {};
    for (int col_half = 0; col_half < 2; ++col_half) {
        const int col_grp = 2 * t + col_half;
        int x0 = __shfl_sync(0xffffffff, b0, col_grp * 4 + t);
        int x1 = __shfl_sync(0xffffffff, b1, col_grp * 4 + t);
        int s0 = __dp4a(a[0], x0, 0);
        s0 = __dp4a(a[2], x1, s0);
        int s1 = __dp4a(a[1], x0, 0);
        s1 = __dp4a(a[3], x1, s1);
        for (int k = 1; k < 4; ++k) {
            const int tk = (t + k) & 3;
            const int a0k = __shfl_sync(0xffffffff, a[0], g * 4 + tk);
            const int a1k = __shfl_sync(0xffffffff, a[1], g * 4 + tk);
            const int a2k = __shfl_sync(0xffffffff, a[2], g * 4 + tk);
            const int a3k = __shfl_sync(0xffffffff, a[3], g * 4 + tk);
            const int x0k = __shfl_sync(0xffffffff, b0, col_grp * 4 + tk);
            const int x1k = __shfl_sync(0xffffffff, b1, col_grp * 4 + tk);
            s0 = __dp4a(a0k, x0k, s0);
            s0 = __dp4a(a2k, x1k, s0);
            s1 = __dp4a(a1k, x0k, s1);
            s1 = __dp4a(a3k, x1k, s1);
        }
        r[col_half] = s0;
        r[2 + col_half] = s1;
    }
    for (int i = 0; i < 4; ++i) d[i] = static_cast<float>(r[i]);
#endif
}

// Branchless 32-bit aligned loader for 8 consecutive Q8_0 blocks (272 contiguous bytes) across one warp, matching
// akd::QgTile<kQtQ8_0>::load_w: lane l reads bytes [8*(l&3), +8) of block l/4 with zero warp divergence and zero reads
// past the 8-block group. Requires g 4-byte aligned (true for any Q8_0 row with K % 256 == 0 at 8-block steps).
__device__ __forceinline__ TcQ8Row tc_load_group(const uint8_t* g, int lane) {
    const uint32_t shift = (lane & 4) ? 32 : 16;
    const uint8_t* blk = g + 34 * (lane >> 2);
    const uint32_t* u = reinterpret_cast<const uint32_t*>(blk + (2 + 8 * (lane & 3) - static_cast<int>(shift / 8)));
    const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
    return {static_cast<int>(__funnelshift_rc(u0, u1, shift)), static_cast<int>(__funnelshift_rc(u1, u2, shift)),
            akd::qg_half(blk)};
}

// ---- Narrow / fused device helper: Q8_0 rows x NC q8_1 columns with 32-value sums.
// One warp per row, streaming BATCH * 8 consecutive Q8_0 blocks per syncwarp with branchless 32-bit loads. Each
// 4-lane group computes one block's exact int32 dot product via dp4a + 2 xor shuffles and writes (wd*xd, float(sumi))
// into per-warp shared memory; lanes 0..ncols-1 then accumulate all NC columns in parallel in ascending block order.
// Bit-equal to tc_mma_m16n8k32 and akd::ref::qgemv_q8_0_s32_dot.
// Requires K % 256 == 0 and blockDim.x <= 32 * MAX_WARPS.
template <int NC, int MAX_WARPS = 4, int BATCH = 2>
__device__ __forceinline__ void qgemv_q8_0_s32_rows_mc(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
                                                       int ystride, int rows, int K, int ncols) {
    static_assert(NC >= 1 && NC <= 32, "NC must fit in one warp");
    constexpr int B = BATCH * 8;
    __shared__ float2 sm[MAX_WARPS][NC][B + 1];  // +1 avoids bank conflicts across columns
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nb = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * 34;

    for (int r = warp; r < rows; r += nwarps) {
        const uint8_t* wrow = W + static_cast<size_t>(r) * row_bytes;
        float acc = 0.f;

        for (int b0 = 0; b0 < nb; b0 += B) {
            const int n_it = min(BATCH, (nb - b0) >> 3);
            for (int it = 0; it < n_it; ++it) {
                const int base_b = b0 + it * 8;
                const int b = base_b + g;
                const TcQ8Row w = tc_load_group(wrow + static_cast<size_t>(base_b) * 34, lane);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < ncols) {
                        const int2 x = *reinterpret_cast<const int2*>(
                            xq + static_cast<size_t>(c) * K + static_cast<size_t>(b) * 32 + 8 * t);
                        int s = __dp4a(w.w0, x.x, 0);
                        s = __dp4a(w.w1, x.y, s);
                        s += __shfl_xor_sync(0xffffffff, s, 2);
                        s += __shfl_xor_sync(0xffffffff, s, 1);
                        if (t == 0) {
                            sm[warp][c][it * 8 + g] = make_float2(__fmul_rn(w.d, xd[static_cast<size_t>(c) * nb + b]),
                                                                  akd::qg_unbias(s + akd::kQgBiasBits));
                        }
                    }
                }
            }
            __syncwarp();
            if (lane < ncols) {
                const float2* p = sm[warp][lane];
                const int lim = n_it * 8;
                for (int k = 0; k < lim; ++k) {
                    const float2 v = p[k];
                    acc = __fmaf_rn(v.x, v.y, acc);
                }
            }
            __syncwarp();
        }
        if (lane < ncols) y[static_cast<size_t>(lane) * ystride + r] = acc;
    }
}

// Standalone narrow kernel: grid (ceil(rows / 4), ceil(ncols / NC)), 128 threads (4 warps = 4 rows/block).
// Used for 1-column passes (BATCH=4 streams 32 blocks = 1,088B per syncwarp) and fallback gemv_nc < 4.
template <int NC>
__global__ void __launch_bounds__(128) k_gemv_s32(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
                                                  int ystride, int rows, int K, int ncols) {
    const int row0 = static_cast<int>(blockIdx.x) * 4;
    const int col0 = static_cast<int>(blockIdx.y) * NC;
    const int nr = min(4, rows - row0);
    const int nc = min(NC, ncols - col0);
    if (nr <= 0 || nc <= 0) return;
    const size_t row_bytes = static_cast<size_t>(K >> 5) * 34;
    qgemv_q8_0_s32_rows_mc<NC, 4, (NC == 1 ? 4 : 2)>(
        W + static_cast<size_t>(row0) * row_bytes, xq + static_cast<size_t>(col0) * K,
        xd + static_cast<size_t>(col0) * (K >> 5), y + static_cast<size_t>(col0) * ystride + row0, ystride, nr, K, nc);
}

// Specialized 1-column kernel: 2 rows/warp x 4 warps = 8 rows/block, streaming 16 blocks (8 for K=256) with
// compile-time K so x is loaded once per 2 rows and lanes 0..1 accumulate both rows in parallel.
template <int K>
__global__ void __launch_bounds__(128)
    k_s32_c1(const uint8_t* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ xd,
             float* __restrict__ y, int rows) {
    static_assert(K % 256 == 0, "k_s32_c1 requires K % 256 == 0");
    constexpr int R = 2;
    constexpr int WARPS = 4;
    constexpr int NB = K / 32;
    constexpr int NIT = (NB < 16) ? (NB / 8) : 2;
    constexpr int B = NIT * 8;
    static_assert(NB % B == 0, "k_s32_c1 requires NB to be a multiple of B");
    constexpr size_t rb = static_cast<size_t>(NB) * 34;
    __shared__ float2 sm[WARPS][R][B + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = (static_cast<int>(blockIdx.x) * WARPS + warp) * R;
    if (r0 >= rows) return;

    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = W + static_cast<size_t>(min(r0 + r, rows - 1)) * rb;

    float acc = 0.f;
#pragma unroll 1
    for (int b0 = 0; b0 < NB; b0 += B) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int base_b = b0 + it * 8;
            const int b = base_b + g;
            const int2 x = *reinterpret_cast<const int2*>(xq + static_cast<size_t>(b) * 32 + 8 * t);
            const float xd_val = xd[b];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const TcQ8Row w = tc_load_group(wr[r] + static_cast<size_t>(base_b) * 34, lane);
                int s = __dp4a(w.w0, x.x, 0);
                s = __dp4a(w.w1, x.y, s);
                s += __shfl_xor_sync(0xffffffff, s, 2);
                s += __shfl_xor_sync(0xffffffff, s, 1);
                if (t == 0) {
                    sm[warp][r][it * 8 + g] = make_float2(__fmul_rn(w.d, xd_val),
                                                          akd::qg_unbias(s + akd::kQgBiasBits));
                }
            }
        }
        __syncwarp();
        if (lane < R) {
            const float2* p = sm[warp][lane];
#pragma unroll
            for (int k = 0; k < B; ++k) {
                const float2 v = p[k];
                acc = __fmaf_rn(v.x, v.y, acc);
            }
        }
        __syncwarp();
    }
    if (lane < R && r0 + lane < rows) y[r0 + lane] = acc;
}

// L2-ordered narrow tiled kernel: each warp computes R rows x C columns (R * C <= 32), streaming BATCH * 8 blocks
// before all R * C lanes accumulate their outputs in parallel. Columns sit on blockIdx.x and rows on blockIdx.y (same
// grid order as akd::k_qgemm_ll) so multi-tile widths reuse weights in L2 cache.
template <int R, int C, int K, int BATCH>
__global__ void __launch_bounds__(akd::qgemm_ll_threads(R))
    k_s32_tile(const uint8_t* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ xd,
               float* __restrict__ y, int ystride, int rows, int ncols) {
    static_assert(R * C <= 32 && K % 256 == 0, "k_s32_tile sizes");
    constexpr int WARPS = 16 / R;
    constexpr int N = R * C;
    constexpr int B = BATCH * 8;
    constexpr int NB = K / 32;
    constexpr size_t row_bytes = static_cast<size_t>(NB) * 34;
    constexpr int per_block = akd::qgemm_ll_rows_per_block(K);
    __shared__ float2 sm[WARPS][N][B + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int begin = static_cast<int>(blockIdx.y) * per_block;
    const int end = min(rows, begin + per_block);
    const int c0 = static_cast<int>(blockIdx.x) * C;

    for (int tile = begin + warp * R; tile < end; tile += 16) {
        const uint8_t* wr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wr[r] = W + static_cast<size_t>(min(tile + r, rows - 1)) * row_bytes;
        const int8_t* xqc[C];
        const float* xdc[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int col = min(c0 + c, ncols - 1);
            xqc[c] = xq + static_cast<size_t>(col) * K;
            xdc[c] = xd + static_cast<size_t>(col) * NB;
        }

        float acc = 0.f;
#pragma unroll 1
        for (int b0 = 0; b0 < NB; b0 += B) {
            const int n_it = min(BATCH, (NB - b0) >> 3);
            for (int it = 0; it < n_it; ++it) {
                const int base_b = b0 + it * 8;
                const int b = base_b + g;
                TcQ8Row w[R];
#pragma unroll
                for (int r = 0; r < R; ++r) w[r] = tc_load_group(wr[r] + static_cast<size_t>(base_b) * 34, lane);
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const int2 x = *reinterpret_cast<const int2*>(xqc[c] + static_cast<size_t>(b) * 32 + 8 * t);
                    const float xd_val = xdc[c][b];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int s = __dp4a(w[r].w0, x.x, 0);
                        s = __dp4a(w[r].w1, x.y, s);
                        s += __shfl_xor_sync(0xffffffff, s, 2);
                        s += __shfl_xor_sync(0xffffffff, s, 1);
                        if (t == 0) {
                            sm[warp][r * C + c][it * 8 + g] = make_float2(__fmul_rn(w[r].d, xd_val),
                                                                          akd::qg_unbias(s + akd::kQgBiasBits));
                        }
                    }
                }
            }
            __syncwarp();
            if (lane < N) {
                const float2* p = sm[warp][lane];
                const int lim = n_it * 8;
                for (int k = 0; k < lim; ++k) {
                    const float2 v = p[k];
                    acc = __fmaf_rn(v.x, v.y, acc);
                }
            }
            __syncwarp();
        }
        if (lane < N) {
            const int r = tile + lane / C;
            const int c = c0 + lane % C;
            if (r < rows && c < ncols) y[static_cast<size_t>(c) * ystride + r] = acc;
        }
    }
}

// ---- Wide tensor-core kernel: activations staged in shared memory, CB blocks of 32 at a time.
// A warp computes 16 rows x (8 * J) columns; a block runs MW x NW warps = (16 * MW) rows x (8 * J * NW) columns.
// Safe for any rows >= 1 and ncols >= 1 (clamps out-of-range loads, guards stores; zero duplicate writes).
// Requires K % (32 * CB) == 0 and CB even.
template <int K, int J, int MW, int NW, int CB>
__global__ void __launch_bounds__(32 * MW * NW) k_tc_q8_0(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
                                                          int ystride, int rows, int ncols) {
    static_assert(K % (32 * CB) == 0 && CB % 2 == 0, "K must be a multiple of 32 * CB with even CB");
    constexpr int N = 8 * J * NW;
    constexpr int TH = 32 * MW * NW;
    constexpr int NB = K / 32;
    constexpr size_t rb = static_cast<size_t>(NB) * 34;
    __shared__ __align__(16) int2 sq[CB][J * NW][32];
    __shared__ __align__(8) float sd[CB][J * NW][8];

    const int id = threadIdx.x;
    const int lane = id & 31;
    const int warp = id >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_base = static_cast<int>(blockIdx.y) * 16 * MW + 16 * (warp % MW);
    const int r_a = min(r_base + g, rows - 1);
    const int r_b = min(r_base + g + 8, rows - 1);
    const int cb = static_cast<int>(blockIdx.x) * N;
    const int jw = J * (warp / MW);
    const int c0 = cb + 8 * jw;
    const uint8_t* wa = W + static_cast<size_t>(r_a) * rb;
    const uint8_t* wb = W + static_cast<size_t>(r_b) * rb;

    float acc[J][4];
#pragma unroll
    for (int j = 0; j < J; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
    }

#pragma unroll 1
    for (int b0 = 0; b0 < NB; b0 += CB) {
        __syncthreads();
#pragma unroll 1
        for (int i = id; i < N * CB * 4; i += TH) {
            const int c = i / (CB * 4), v = i % (CB * 4), b = v >> 2;
            const int col = min(cb + c, ncols - 1);
            sq[b][c >> 3][(c & 7) * 4 + (v & 3)] =
                *reinterpret_cast<const int2*>(xq + static_cast<size_t>(col) * K + static_cast<size_t>(b0) * 32 + v * 8);
        }
#pragma unroll 1
        for (int i = id; i < N * CB; i += TH) {
            const int c = i / CB, b = i % CB;
            const int col = min(cb + c, ncols - 1);
            sd[b][c >> 3][c & 7] = xd[static_cast<size_t>(col) * NB + b0 + b];
        }
        __syncthreads();
#pragma unroll 1
        for (int b = 0; b < CB; b += 2) {
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                const TcQ8Row A = tc_load_row(wa + static_cast<size_t>(b0 + b + o) * 34, t, o);
                const TcQ8Row B = tc_load_row(wb + static_cast<size_t>(b0 + b + o) * 34, t, o);
                const int a[4] = {A.w0, B.w0, A.w1, B.w1};
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    const int2 x = sq[b + o][jw + j][lane];
                    float s[4];
                    tc_mma_m16n8k32(s, a, x.x, x.y);
                    const float2 d = *reinterpret_cast<const float2*>(&sd[b + o][jw + j][2 * t]);
                    acc[j][0] = __fmaf_rn(__fmul_rn(A.d, d.x), s[0], acc[j][0]);
                    acc[j][1] = __fmaf_rn(__fmul_rn(A.d, d.y), s[1], acc[j][1]);
                    acc[j][2] = __fmaf_rn(__fmul_rn(B.d, d.x), s[2], acc[j][2]);
                    acc[j][3] = __fmaf_rn(__fmul_rn(B.d, d.y), s[3], acc[j][3]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < J; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + 8 * j + 2 * t + (i & 1);
            const int r = r_base + g + (i >> 1) * 8;
            if (r < rows && c < ncols) y[static_cast<size_t>(c) * ystride + r] = acc[j][i];
        }
    }
}

// ---- Wide hyper-connection mix with Q8_0 `up` (8192 x 256) on tensor cores.
// Replaces k_hc_mix<kQtQ8_0>: computes up (32 output elements across all 4 streams = 128 rows) x kHcMixTcCols columns
// via mma.sync, then hc_mean<true> and q8_1_ll_lane without writing `up` outputs to VRAM.
// grid (ceil(T / kHcMixTcCols), kD / 32), 128 threads (4 warps, 1 warp per stream).
constexpr int kHcMixTcCols = 32;
constexpr int kHcMixTcThreads = 128;

__host__ inline dim3 hc_mix_tc_grid(int T) { return dim3((T + kHcMixTcCols - 1) / kHcMixTcCols, kD / 32); }

__global__ void __launch_bounds__(kHcMixTcThreads)
    k_hc_mix_tc(const float* R, const float* inv, const float* gamma, const uint8_t* up, const int8_t* loq,
                const float* lod, float* cur, int8_t* cq, float* cd, int T) {
    constexpr int C = kHcMixTcCols;
    constexpr int J = C / 8;  // 4
    constexpr int NB = kLow / 32;  // 8
    constexpr size_t rb = static_cast<size_t>(NB) * 34;

    __shared__ union {
        struct {
            __align__(16) int2 q[NB][J][32];
            __align__(8) float d[NB][J][8];
        } act;
        float g[C][kHc][32];
    } sm;

    const int id = threadIdx.x;
    const int lane = id & 31;
    const int warp = id >> 5;  // 0..3: one warp per stream s
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c0 = static_cast<int>(blockIdx.x) * C;
    const int i0 = static_cast<int>(blockIdx.y) * 32;

    // Stage C columns x 8 blocks of loq/lod.
#pragma unroll 1
    for (int i = id; i < C * NB * 4; i += kHcMixTcThreads) {
        const int c = i / (NB * 4), v = i % (NB * 4), b = v >> 2;
        const int col = min(c0 + c, T - 1);
        sm.act.q[b][c >> 3][(c & 7) * 4 + (v & 3)] =
            *reinterpret_cast<const int2*>(loq + static_cast<size_t>(col) * kLow + v * 8);
    }
#pragma unroll 1
    for (int i = id; i < C * NB; i += kHcMixTcThreads) {
        const int c = i / NB, b = i % NB;
        const int col = min(c0 + c, T - 1);
        sm.act.d[b][c >> 3][c & 7] = lod[static_cast<size_t>(col) * NB + b];
    }
    __syncthreads();

    // Warp `warp` computes rows [warp * kD + i0, warp * kD + i0 + 32) in two 16-row MMA tiles.
    float acc[2][J][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* wa = up + static_cast<size_t>(warp * kD + i0 + 16 * h + g) * rb;
        const uint8_t* wb = wa + 8 * rb;
#pragma unroll
        for (int j = 0; j < J; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][j][i] = 0.f;
        }
#pragma unroll
        for (int b = 0; b < NB; b += 2) {
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                const TcQ8Row A = tc_load_row(wa + static_cast<size_t>(b + o) * 34, t, o);
                const TcQ8Row B = tc_load_row(wb + static_cast<size_t>(b + o) * 34, t, o);
                const int a[4] = {A.w0, B.w0, A.w1, B.w1};
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    const int2 x = sm.act.q[b + o][j][lane];
                    float s[4];
                    tc_mma_m16n8k32(s, a, x.x, x.y);
                    const float2 d = *reinterpret_cast<const float2*>(&sm.act.d[b + o][j][2 * t]);
                    acc[h][j][0] = __fmaf_rn(__fmul_rn(A.d, d.x), s[0], acc[h][j][0]);
                    acc[h][j][1] = __fmaf_rn(__fmul_rn(A.d, d.y), s[1], acc[h][j][1]);
                    acc[h][j][2] = __fmaf_rn(__fmul_rn(B.d, d.x), s[2], acc[h][j][2]);
                    acc[h][j][3] = __fmaf_rn(__fmul_rn(B.d, d.y), s[3], acc[h][j][3]);
                }
            }
        }
    }
    __syncthreads();  // done reading sm.act before writing sm.g

#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < J; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int lc = 8 * j + 2 * t + (i & 1);
                const int lr = 16 * h + g + (i >> 1) * 8;
                sm.g[lc][warp][lr] = acc[h][j][i];
            }
        }
    }
    __syncthreads();

    const int i = i0 + lane;
#pragma unroll 1
    for (int k = warp; k < C; k += 4) {
        const size_t c = static_cast<size_t>(c0 + k);
        if (c >= static_cast<size_t>(T)) return;
        float x[kHc], gate[kHc];
#pragma unroll
        for (int s = 0; s < kHc; ++s) {
            x[s] = hc_normed(inv[c * kHc + s], R[c * kDH + s * kD + i], gamma[s * kD + i]);
            gate[s] = sm.g[k][s][lane];
        }
        const float v = hc_mean<true>(x, gate);
        cur[c * kD + i] = v;
        akd::q8_1_ll_lane(v, cq + c * kD + i0, cd + (c * kD + i0) / 32, lane);
    }
}

// Two-M-tile wide tensor-core kernel: each warp computes 32 rows x (8 * J) columns from the same staged activations,
// halving shared-memory activation reads per MMA on tall trunk matrices (rows >= 1024).
template <int K, int J, int MW, int NW, int CB>
__global__ void __launch_bounds__(32 * MW * NW)
    k_tc_q8_0_2m(const uint8_t* __restrict__ W, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                 float* __restrict__ y, int ystride, int rows, int ncols) {
    static_assert(K % (32 * CB) == 0 && CB % 2 == 0, "K must be a multiple of 32 * CB with even CB");
    constexpr int N = 8 * J * NW;
    constexpr int TH = 32 * MW * NW;
    constexpr int NB = K / 32;
    constexpr size_t rb = static_cast<size_t>(NB) * 34;
    __shared__ __align__(16) int2 sq[CB][J * NW][32];
    __shared__ __align__(8) float sd[CB][J * NW][8];

    const int id = threadIdx.x;
    const int lane = id & 31;
    const int warp = id >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_base = static_cast<int>(blockIdx.y) * 32 * MW + 32 * (warp % MW);
    const int cb = static_cast<int>(blockIdx.x) * N;
    const int jw = J * (warp / MW);
    const int c0 = cb + 8 * jw;
    const uint8_t* wa0 = W + static_cast<size_t>(min(r_base + g, rows - 1)) * rb;
    const uint8_t* wb0 = W + static_cast<size_t>(min(r_base + g + 8, rows - 1)) * rb;
    const uint8_t* wa1 = W + static_cast<size_t>(min(r_base + 16 + g, rows - 1)) * rb;
    const uint8_t* wb1 = W + static_cast<size_t>(min(r_base + 16 + g + 8, rows - 1)) * rb;

    float acc0[J][4], acc1[J][4];
#pragma unroll
    for (int j = 0; j < J; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc0[j][i] = 0.f;
            acc1[j][i] = 0.f;
        }
    }

#pragma unroll 1
    for (int b0 = 0; b0 < NB; b0 += CB) {
        __syncthreads();
#pragma unroll
        for (int i = id; i < N * CB * 4; i += TH) {
            const int c = i / (CB * 4), v = i % (CB * 4), b = v >> 2;
            const int col = min(cb + c, ncols - 1);
            sq[b][c >> 3][(c & 7) * 4 + (v & 3)] =
                *reinterpret_cast<const int2*>(xq + static_cast<size_t>(col) * K + static_cast<size_t>(b0) * 32 + v * 8);
        }
#pragma unroll
        for (int i = id; i < N * CB; i += TH) {
            const int c = i / CB, b = i % CB;
            const int col = min(cb + c, ncols - 1);
            sd[b][c >> 3][c & 7] = xd[static_cast<size_t>(col) * NB + b0 + b];
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < CB; b += 2) {
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                const size_t off = static_cast<size_t>(b0 + b + o) * 34;
                const TcQ8Row A0 = tc_load_row(wa0 + off, t, o);
                const TcQ8Row B0 = tc_load_row(wb0 + off, t, o);
                const TcQ8Row A1 = tc_load_row(wa1 + off, t, o);
                const TcQ8Row B1 = tc_load_row(wb1 + off, t, o);
                const int a0[4] = {A0.w0, B0.w0, A0.w1, B0.w1};
                const int a1[4] = {A1.w0, B1.w0, A1.w1, B1.w1};
#pragma unroll
                for (int j = 0; j < J; ++j) {
                    const int2 x = sq[b + o][jw + j][lane];
                    const float2 d = *reinterpret_cast<const float2*>(&sd[b + o][jw + j][2 * t]);
                    float s0[4], s1[4];
                    tc_mma_m16n8k32(s0, a0, x.x, x.y);
                    tc_mma_m16n8k32(s1, a1, x.x, x.y);
                    acc0[j][0] = __fmaf_rn(__fmul_rn(A0.d, d.x), s0[0], acc0[j][0]);
                    acc0[j][1] = __fmaf_rn(__fmul_rn(A0.d, d.y), s0[1], acc0[j][1]);
                    acc0[j][2] = __fmaf_rn(__fmul_rn(B0.d, d.x), s0[2], acc0[j][2]);
                    acc0[j][3] = __fmaf_rn(__fmul_rn(B0.d, d.y), s0[3], acc0[j][3]);
                    acc1[j][0] = __fmaf_rn(__fmul_rn(A1.d, d.x), s1[0], acc1[j][0]);
                    acc1[j][1] = __fmaf_rn(__fmul_rn(A1.d, d.y), s1[1], acc1[j][1]);
                    acc1[j][2] = __fmaf_rn(__fmul_rn(B1.d, d.x), s1[2], acc1[j][2]);
                    acc1[j][3] = __fmaf_rn(__fmul_rn(B1.d, d.y), s1[3], acc1[j][3]);
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < J; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = c0 + 8 * j + 2 * t + (i & 1);
            const int r0 = r_base + g + (i >> 1) * 8;
            const int r1 = r0 + 16;
            if (r0 < rows && c < ncols) y[static_cast<size_t>(c) * ystride + r0] = acc0[j][i];
            if (r1 < rows && c < ncols) y[static_cast<size_t>(c) * ystride + r1] = acc1[j][i];
        }
    }
}

// Launch helper for k_tc_q8_0 with shape-tuned (J, MW, NW, CB) from RTX 4060 measurements.
template <int K, int J, int MW, int NW, int CB>
void tc_launch_cfg(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int ncols,
                   cudaStream_t s) {
    constexpr int N = 8 * J * NW;
    constexpr int M = 16 * MW;
    const dim3 grid((ncols + N - 1) / N, (rows + M - 1) / M);
    k_tc_q8_0<K, J, MW, NW, CB><<<grid, 32 * MW * NW, 0, s>>>(W, xq, xd, y, ystride, rows, ncols);
}

template <int K, int J, int MW, int NW, int CB>
void tc2m_launch_cfg(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int ncols,
                     cudaStream_t s) {
    constexpr int N = 8 * J * NW;
    constexpr int M = 32 * MW;
    const dim3 grid((ncols + N - 1) / N, (rows + M - 1) / M);
    k_tc_q8_0_2m<K, J, MW, NW, CB><<<grid, 32 * MW * NW, 0, s>>>(W, xq, xd, y, ystride, rows, ncols);
}

template <int R, int C, int K, int BATCH>
void s32_tile_launch(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int ncols,
                     cudaStream_t s) {
    k_s32_tile<R, C, K, BATCH>
        <<<akd::qgemm_ll_grid(C, rows, K, ncols), akd::qgemm_ll_threads(R), 0, s>>>(W, xq, xd, y, ystride, rows, ncols);
}

// Launches Q8_0 trunk product with 32-value sums for any ncols >= 1 and K in {256, 512, 2048, 4096, 8192}.
// Returns false if K is not supported.
template <int K>
void launch_q8_0_s32_k(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int ncols,
                       cudaStream_t s) {
    if (ncols == 1) {
        k_s32_c1<K><<<(rows + 7) / 8, 128, 0, s>>>(W, xq, xd, y, rows);
    } else if (ncols == 2) {
        s32_tile_launch<2, 2, K, 2>(W, xq, xd, y, ystride, rows, ncols, s);
    } else if (ncols == 3) {
        s32_tile_launch<2, 3, K, 2>(W, xq, xd, y, ystride, rows, ncols, s);
    } else if (ncols == 4) {
        if (rows >= 1024) {
            s32_tile_launch<4, 4, K, 1>(W, xq, xd, y, ystride, rows, ncols, s);
        } else {
            s32_tile_launch<2, 4, K, 2>(W, xq, xd, y, ystride, rows, ncols, s);
        }
    } else if (ncols <= 6) {
        s32_tile_launch<2, 6, K, 1>(W, xq, xd, y, ystride, rows, ncols, s);
    } else if (ncols <= 8) {
        s32_tile_launch<2, 4, K, 2>(W, xq, xd, y, ystride, rows, ncols, s);
    } else if (ncols <= 16) {
        if (rows >= 1024) {
            tc_launch_cfg<K, 2, 2, 1, 4>(W, xq, xd, y, ystride, rows, ncols, s);
        } else {
            s32_tile_launch<2, 4, K, 2>(W, xq, xd, y, ystride, rows, ncols, s);
        }
    } else if (ncols < 64) {
        tc_launch_cfg<K, 4, 4, 1, 4>(W, xq, xd, y, ystride, rows, ncols, s);
    } else if (rows >= 1024) {
        tc2m_launch_cfg<K, 8, 4, 1, 2>(W, xq, xd, y, ystride, rows, ncols, s);
    } else {
        tc_launch_cfg<K, 8, 4, 1, 4>(W, xq, xd, y, ystride, rows, ncols, s);
    }
}

inline bool launch_q8_0_s32(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K,
                            int ncols, cudaStream_t s) {
    switch (K) {
        case 256: launch_q8_0_s32_k<256>(W, xq, xd, y, ystride, rows, ncols, s); return true;
        case 512: launch_q8_0_s32_k<512>(W, xq, xd, y, ystride, rows, ncols, s); return true;
        case 2048: launch_q8_0_s32_k<2048>(W, xq, xd, y, ystride, rows, ncols, s); return true;
        case 4096: launch_q8_0_s32_k<4096>(W, xq, xd, y, ystride, rows, ncols, s); return true;
        case 8192: launch_q8_0_s32_k<8192>(W, xq, xd, y, ystride, rows, ncols, s); return true;
        default: return false;
    }
}

template <int K>
inline void collect_tc_kernels_k(std::vector<const void*>& out) {
    out.insert(out.end(), {
        reinterpret_cast<const void*>(&k_s32_c1<K>),
        reinterpret_cast<const void*>(&k_s32_tile<2, 2, K, 2>),
        reinterpret_cast<const void*>(&k_s32_tile<2, 3, K, 2>),
        reinterpret_cast<const void*>(&k_s32_tile<2, 4, K, 2>),
        reinterpret_cast<const void*>(&k_s32_tile<4, 4, K, 1>),
        reinterpret_cast<const void*>(&k_s32_tile<2, 6, K, 1>),
        reinterpret_cast<const void*>(&k_tc_q8_0<K, 2, 2, 1, 4>),
    });
}

// Kernel pointers for load_kernels so lazy CUDA loading never stalls a hybrid pass (T <= kMaxCols = 16; draft_input's
// eh_proj has K = 4096 and up to 4 * kMaxCols = 64 columns). Wide-only kernels are excluded to avoid loading unused
// cubin code into the CUDA context before wide passes run.
inline void collect_tc_kernels(std::vector<const void*>& out) {
    out.push_back(reinterpret_cast<const void*>(&k_gemv_s32<1>));
    out.push_back(reinterpret_cast<const void*>(&k_tc_q8_0<4096, 4, 4, 1, 4>));
    out.push_back(reinterpret_cast<const void*>(&k_tc_q8_0_2m<4096, 8, 4, 1, 2>));
    collect_tc_kernels_k<256>(out);
    collect_tc_kernels_k<512>(out);
    collect_tc_kernels_k<2048>(out);
    collect_tc_kernels_k<4096>(out);
    collect_tc_kernels_k<8192>(out);
}

}  // namespace
}  // namespace q4x
