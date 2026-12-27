#pragma once

// Matrix products of qwen4exp for several columns: the values of qgemv.cuh's k_qgemv_ll and k_fgemv, bit for bit, 1.6
// to over 5 times as fast at 2,048 columns (RTX 4060).
//
// Those kernels give a warp one or two rows and up to 8 columns. Here it computes a tile of R rows by C columns, so a
// load of weights serves C columns and a load of activations R rows. A value keeps its arithmetic: which lane makes
// which of its calls, their order, every float operation of a call that rounds, and the order of the sum over the
// lanes. What changes is how the parts that are exact are computed:
//   - An integer becomes a float without a conversion, which has at most half the throughput of an addition. The bits
//     of 12582912.f = 1.5 * 2^23, whose last place is 1, plus an integer s are the float 12582912 + s, as long as
//     |s| < 2^22. dp4a adds, so it can start from those bits.
//   - fma(12582912 + s, k, -12582912 * k) is s * k, exact while |s * k| < 2^24, and +0 for s * k = 0, as the conversion
//     of an integer product is. It takes the place of the integer multiplication and the subtraction.
//   - Sums over activations alone are made once for the tile's rows.
// The bounds, with activations in -127..127 (what quantize_q8_1_ll_* writes), are given at each format.

#include "qgemv.cuh"

namespace akd {

constexpr int kQgBiasBits = 0x4B400000;  // of kQgBias
constexpr float kQgBias = 12582912.f;

// bits: kQgBiasBits + s, |s| < 2^22. Returns s.
__device__ __forceinline__ float qg_unbias(int bits) { return __fadd_rn(__int_as_float(bits), -kQgBias); }

// The same times a small integer k, given k_bias = -kQgBias * k: s * k, |s * k| < 2^24.
__device__ __forceinline__ float qg_unbias_mul(int bits, float k, float k_bias) {
    return __fmaf_rn(__int_as_float(bits), k, k_bias);
}

// q8_1 or f32 activations, columns K values apart.
struct QgActQ8 {
    const int8_t* q;
    const float* d;
};
struct QgActF32 {
    const float* v;
};

// How the lanes of one row divide its values, and the calls they make. Lane `sub` of kLanes begins at value first(sub)
// and goes on in steps of kStep. load_w reads what it needs of the weights at value i of a row, load_x of the
// activations at value i of the column that begins `col` values after x; add makes the lane's calls there. kMixRows:
// the lanes of a warp take the tile's rows in different orders, which makes the sums cheaper (qg_tile_sum) but spreads
// a load of weights over the rows. That pays except for F32, whose loads are the largest.
template <int code>
struct QgTile;

// Q8_0, calls as q8_ll_col. |s| <= 8 * 128 * 127 = 130048. Matrices begin at a multiple of 4 bytes.
template <>
struct QgTile<kQtQ8_0> {
    using Act = QgActQ8;
    static constexpr int kLanes = 32, kStep = 256;
    static constexpr bool kMixRows = true;
    struct W {
        int w0, w1;
        float d;
    };
    struct X {
        int2 q;
        float d;
    };
    __device__ __forceinline__ static int first(int sub) { return (sub >> 2) * 32; }
    __device__ __forceinline__ static W load_w(const uint8_t* row, int i, int sub) {
        const uint8_t* blk = row + (i >> 5) * 34;
        // 8 bytes at a 2-byte aligned address, from the three words that end with them or 2 bytes later. They begin
        // after the block's scale. They may end 2 bytes past it, but only if the block starts at a multiple of 4 bytes:
        // the last one of a matrix does not, because K is a multiple of 64 and so the number of blocks even.
        const uint8_t* p = blk + 2 + 8 * (sub & 3);
        const uint32_t shift = 32 - (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)) & 2) * 8;
        const uint32_t* u = reinterpret_cast<const uint32_t*>(p - shift / 8);
        const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
        return {static_cast<int>(__funnelshift_rc(u0, u1, shift)), static_cast<int>(__funnelshift_rc(u1, u2, shift)),
                qg_half(blk)};
    }
    __device__ __forceinline__ static X load_x(const Act& x, int col, int i, int sub) {
        return {*reinterpret_cast<const int2*>(x.q + col + i + 8 * (sub & 3)), x.d[(col >> 5) + (i >> 5)]};
    }
    __device__ __forceinline__ static float add(float acc, const W& w, const X& x) {
        const int s = __dp4a(w.w1, x.q.y, __dp4a(w.w0, x.q.x, kQgBiasBits));
        return __fmaf_rn(__fmul_rn(w.d, x.d), qg_unbias(s), acc);
    }
};

// Q4_K and Q5_K, calls as q45k_ll_call. |dot1| <= 8 * 31 * 127 = 31496 and scales <= 63: products <= 1984248.
// |dot2| <= 8 * 127 and mins <= 63: products <= 64008.
template <bool Q5>
struct QgTileQ45K {
    using Act = QgActQ8;
    static constexpr int kLanes = 16, kStep = 512;
    static constexpr bool kMixRows = true;
    struct W {
        int v[2][2][2];  // [call][sub-block][int]
        float sc[2], sc_bias[2], m[2];
        float2 dm;
    };
    struct X {
        int q[2][2][2];   // [call][sub-block][int]
        float sum[2][2];  // dot2: the sum of a call's 8 values of a sub-block
        float d[2];
    };
    __device__ __forceinline__ static int first(int sub) { return (sub >> 3) * 256; }
    __device__ __forceinline__ static W load_w(const uint8_t* row, int i, int sub) {
        const Q45kLl L = q45k_ll_lane<Q5>(row + static_cast<size_t>(i >> 8) * (Q5 ? 176 : 144), sub & 7);
        W w;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t v = (static_cast<uint32_t>(L.vl[c][j]) >> (4 * b)) & 0x0F0F0F0Fu;
                    if (Q5) v |= (static_cast<uint32_t>(L.vh[c][j] >> b) << 4) & 0x10101010u;
                    w.v[c][b][j] = static_cast<int>(v);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            w.sc[b] = static_cast<float>(L.sc[b]);
            w.sc_bias[b] = w.sc[b] * -kQgBias;
            w.m[b] = static_cast<float>(L.m[b]);
        }
        w.dm = L.dm;
        return w;
    }
    __device__ __forceinline__ static X load_x(const Act& x, int col, int i, int sub) {
        const int j = (sub & 7) >> 1;
        const int8_t* q = x.q + col + i + 64 * j + 8 * (sub & 1);
        X r;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int2 u = *reinterpret_cast<const int2*>(q + 32 * b);
            const int2 v = *reinterpret_cast<const int2*>(q + 32 * b + 16);
            r.q[0][b][0] = u.x;
            r.q[0][b][1] = v.x;
            r.q[1][b][0] = u.y;
            r.q[1][b][1] = v.y;
            r.d[b] = x.d[(col >> 5) + (i >> 5) + 2 * j + b];
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int s = __dp4a(0x01010101, r.q[c][b][1], __dp4a(0x01010101, r.q[c][b][0], kQgBiasBits));
                r.sum[c][b] = qg_unbias(s);
            }
        }
        return r;
    }
    __device__ __forceinline__ static float add(float acc, const W& w, const X& x) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float sumf_d = 0.f, sumf_m = 0.f;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int s = __dp4a(w.v[c][b][1], x.q[c][b][1], __dp4a(w.v[c][b][0], x.q[c][b][0], kQgBiasBits));
                sumf_d = __fmaf_rn(x.d[b], qg_unbias_mul(s, w.sc[b], w.sc_bias[b]), sumf_d);
                sumf_m = __fmaf_rn(x.d[b], __fmul_rn(x.sum[c][b], w.m[b]), sumf_m);
            }
            acc = __fadd_rn(acc, __fmaf_rn(sumf_d, w.dm.x, -__fmul_rn(sumf_m, w.dm.y)));
        }
        return acc;
    }
};
template <>
struct QgTile<kQtQ4_K> : QgTileQ45K<false> {};
template <>
struct QgTile<kQtQ5_K> : QgTileQ45K<true> {};

// Q6_K, calls as q6k_ll_call. |sumi| <= 8 * 32 * 127 = 32512 and |scales| <= 128: products <= 4161536. Matrices begin
// at a multiple of 4 bytes.
template <>
struct QgTile<kQtQ6_K> {
    using Act = QgActQ8;
    static constexpr int kLanes = 16, kStep = 512;
    static constexpr bool kMixRows = true;
    struct W {
        int v[2][2][2];  // [call][block][int], 0..63 per byte
        float sc[2], sc_bias[2], d;
    };
    struct X {
        int q[2][2][2];  // [call][block][int]
        int bias[2][2];  // kQgBiasBits - 32 * the sum of a call's 8 values of a block
        float d[2];
    };
    __device__ __forceinline__ static int first(int sub) { return (sub >> 3) * 256; }
    // 16 bytes at a 2-byte aligned address, from five words. The last one may lie behind them: only for bytes that are
    // followed by others of their block.
    __device__ __forceinline__ static int4 load16(const uint8_t* p) {
        const uint32_t shift = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)) & 2) * 8;
        const uint32_t* u = reinterpret_cast<const uint32_t*>(p - shift / 8);
        const uint32_t u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3], u4 = u[4];
        return make_int4(static_cast<int>(__funnelshift_r(u0, u1, shift)),
                         static_cast<int>(__funnelshift_r(u1, u2, shift)),
                         static_cast<int>(__funnelshift_r(u2, u3, shift)),
                         static_cast<int>(__funnelshift_r(u3, u4, shift)));
    }
    __device__ __forceinline__ static W load_w(const uint8_t* row, int i, int sub) {
        const uint8_t* blk = row + static_cast<size_t>(i >> 8) * 210;
        const int t = sub & 7, h = t >> 2, g = (t >> 1) & 1;
        const int4 ql = load16(blk + 16 * t), qh = load16(blk + 128 + 16 * (2 * h + (t & 1)));
        const uint32_t lo[2][2] = {{static_cast<uint32_t>(ql.x), static_cast<uint32_t>(ql.y)},
                                   {static_cast<uint32_t>(ql.z), static_cast<uint32_t>(ql.w)}};
        const uint32_t hi[2][2] = {{static_cast<uint32_t>(qh.x), static_cast<uint32_t>(qh.y)},
                                   {static_cast<uint32_t>(qh.z), static_cast<uint32_t>(qh.w)}};
        W w;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t vh = hi[c][j] >> (2 * g);
                w.v[c][0][j] = static_cast<int>((lo[c][j] & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u));
                w.v[c][1][j] = static_cast<int>(((lo[c][j] >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u));
            }
        }
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + 8 * h + (t & 3);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            w.sc[b] = static_cast<float>(sc[4 * b]);
            w.sc_bias[b] = w.sc[b] * -kQgBias;
        }
        w.d = qg_half(blk + 208);
        return w;
    }
    __device__ __forceinline__ static X load_x(const Act& x, int col, int i, int sub) {
        const int t = sub & 7, first_block = 4 * (t >> 2) + ((t >> 1) & 1);
        const int8_t* q = x.q + col + i + 32 * first_block + 16 * (t & 1);
        constexpr int minus32 = static_cast<int>(0xE0E0E0E0u);
        X r;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int4 u = *reinterpret_cast<const int4*>(q + 64 * b);
            r.q[0][b][0] = u.x;
            r.q[0][b][1] = u.y;
            r.q[1][b][0] = u.z;
            r.q[1][b][1] = u.w;
            r.bias[0][b] = __dp4a(minus32, u.y, __dp4a(minus32, u.x, kQgBiasBits));
            r.bias[1][b] = __dp4a(minus32, u.w, __dp4a(minus32, u.z, kQgBiasBits));
            r.d[b] = x.d[(col >> 5) + (i >> 5) + first_block + 2 * b];
        }
        return r;
    }
    __device__ __forceinline__ static float add(float acc, const W& w, const X& x) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float sumf = 0.f;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int s = __dp4a(w.v[c][b][1], x.q[c][b][1], __dp4a(w.v[c][b][0], x.q[c][b][0], x.bias[c][b]));
                sumf = __fmaf_rn(x.d[b], qg_unbias_mul(s, w.sc[b], w.sc_bias[b]), sumf);
            }
            acc = __fmaf_rn(w.d, sumf, acc);
        }
        return acc;
    }
};

// IQ4_XS, calls as iq4xs_ll_col. |sumi| <= 32 * 127 * 127 = 516128, below 2^22; times a scale of -32..31 it can pass
// 2^22 but not 2^24 (<= 16516096), so the product must be made from the float.
template <>
struct QgTile<kQtIQ4_XS> {
    using Act = QgActQ8;
    static constexpr int kLanes = 16, kStep = 512;
    static constexpr bool kMixRows = true;
    struct W {
        int2 v[4];
        float ls, ls_bias, d;
    };
    struct X {
        int4 a, b;
        float d;
    };
    __device__ __forceinline__ static int first(int sub) { return (sub >> 3) * 256; }
    __device__ __forceinline__ static W load_w(const uint8_t* row, int i, int sub) {
        const Iq4xsLl L = iq4xs_ll_lane(row + static_cast<size_t>(i >> 8) * 136, sub & 7);
        const float ls = static_cast<float>(L.ls - 32);
        return {{L.v[0], L.v[1], L.v[2], L.v[3]}, ls, ls * -kQgBias, L.d};
    }
    __device__ __forceinline__ static X load_x(const Act& x, int col, int i, int sub) {
        const int4* q = reinterpret_cast<const int4*>(x.q + col + i + 32 * (sub & 7));
        return {q[0], q[1], x.d[(col >> 5) + (i >> 5) + (sub & 7)]};
    }
    __device__ __forceinline__ static float add(float acc, const W& w, const X& x) {
        int s = __dp4a(w.v[0].y, x.b.x, __dp4a(w.v[0].x, x.a.x, kQgBiasBits));
        s = __dp4a(w.v[1].y, x.b.y, __dp4a(w.v[1].x, x.a.y, s));
        s = __dp4a(w.v[2].y, x.b.z, __dp4a(w.v[2].x, x.a.z, s));
        s = __dp4a(w.v[3].y, x.b.w, __dp4a(w.v[3].x, x.a.w, s));
        return __fmaf_rn(__fmul_rn(w.d, x.d), qg_unbias_mul(s, w.ls, w.ls_bias), acc);
    }
};

// F32 and BF16, the FMAs of fgemv_rows_mc.
template <int code>
struct QgTileFloat {
    using Act = QgActF32;
    static constexpr int kLanes = 32, kStep = 128;
    static constexpr bool kMixRows = code == kQtBF16;
    using W = float4;
    using X = float4;
    __device__ __forceinline__ static int first(int sub) { return 4 * sub; }
    __device__ __forceinline__ static W load_w(const uint8_t* row, int i, int) {
        return fg_w4<code>(row + static_cast<size_t>(i) * qt_block_bytes(code));
    }
    __device__ __forceinline__ static X load_x(const Act& x, int col, int i, int) {
        return *reinterpret_cast<const float4*>(x.v + col + i);
    }
    __device__ __forceinline__ static float add(float acc, const W& w, const X& x) {
        acc = __fmaf_rn(w.x, x.x, acc);
        acc = __fmaf_rn(w.y, x.y, acc);
        acc = __fmaf_rn(w.z, x.z, acc);
        return __fmaf_rn(w.w, x.w, acc);
    }
};
template <>
struct QgTile<kQtF32> : QgTileFloat<kQtF32> {};
template <>
struct QgTile<kQtBF16> : QgTileFloat<kQtBF16> {};

// The xor-shuffle sums over the L lanes of a row (distances L / 2, ..., 1), for all N = RL * C accumulators of the
// tile at once: at each level a lane keeps half of those it still has and adds its partner's share of them, while the
// partner keeps the other half. 31 shuffles for 32 values, not 160. Lane `sub` ends with the values from number
// sub * N / L on (rounded down): one, or N / L of them. Value r * C + c is row r, column c.
// n: accumulators left. o: the partner's distance. While n > mixed, the partners have the halves in swapped registers,
// so that each finds what it keeps and what it sends in the same ones and needs no select.
template <int n, int mixed, int o>
__device__ __forceinline__ void qg_tile_sum(float* a, int sub) {
    if constexpr (o > 0) {
        constexpr int h = n > 1 ? n / 2 : 1;
        if constexpr (n > mixed) {
#pragma unroll
            for (int i = 0; i < h; ++i) a[i] += __shfl_xor_sync(0xffffffff, a[i + h], o);
        } else if constexpr (n > 1) {
            const bool upper = (sub & o) != 0;
#pragma unroll
            for (int i = 0; i < h; ++i) {
                const float lo = a[i], hi = a[i + h];
                a[i] = (upper ? hi : lo) + __shfl_xor_sync(0xffffffff, upper ? lo : hi, o);
            }
        } else {
            a[0] += __shfl_xor_sync(0xffffffff, a[0], o);
        }
        qg_tile_sum<h, mixed, o / 2>(a, sub);
    }
}

// Blocks cover 16 rows, times as many as make short rows worth starting a block for. Chosen by timing (RTX 4060).
__host__ __device__ constexpr int qgemm_ll_threads(int R) { return 32 * (16 / R); }
__host__ __device__ constexpr int qgemm_ll_rows_per_block(int K) {
    return 16 * (K >= 2048 ? 1 : K >= 1024 ? 2 : K >= 512 ? 4 : 8);
}

// Columns first: a block's weights are then still in the cache when the next one, C columns on, needs them. Row by row
// a large matrix (26 MB for the GDN's input products) would come from VRAM again for every C columns.
__host__ inline dim3 qgemm_ll_grid(int C, int rows, int K, int ncols) {
    const int per_block = qgemm_ll_rows_per_block(K);
    return dim3((ncols + C - 1) / C, (rows + per_block - 1) / per_block);
}

// One block: rows [block_row, + qgemm_ll_rows_per_block(K)) on the first n of a tile's C columns. Column c begins
// col[c] values after x, and its results go to y[out(c) + row]. The columns from n on repeat an earlier one: what they
// give is not stored.
template <int code, int R, int C, class Out>
__device__ __forceinline__ void qgemm_ll_tile(const uint8_t* W, const typename QgTile<code>::Act& x,
                                              const int (&col)[C], int n, float* y, const Out& out, int block_row,
                                              int rows, int K) {
    using F = QgTile<code>;
    constexpr int L = F::kLanes;
    constexpr int RL = R / (32 / L);  // rows per lane
    constexpr int N = RL * C;
    static_assert(R <= 16 && RL >= 1 && RL <= L && (R & (R - 1)) == 0 && (C & (C - 1)) == 0, "tile sizes");
    const int lane = threadIdx.x & 31;
    const int sub = lane & (L - 1);
    const int block_end = min(rows, block_row + qgemm_ll_rows_per_block(K));
    const size_t row_bytes = qt_bytes(code, static_cast<size_t>(K));
    const int row_mix = F::kMixRows ? sub / (L / RL) : 0;
    for (int tile = block_row + (threadIdx.x >> 5) * R; tile < block_end; tile += 16) {
        const int row0 = tile + lane / L * RL;
        const uint8_t* row[RL];  // of acc[r * C ..]: see qg_tile_sum. Rows past the last one repeat it
#pragma unroll
        for (int r = 0; r < RL; ++r) {
            row[r] = W + static_cast<size_t>(min(row0 + (r ^ row_mix), rows - 1)) * row_bytes;
        }
        float acc[N];
#pragma unroll
        for (int i = 0; i < N; ++i) acc[i] = 0.f;
#pragma unroll 1
        for (int i = F::first(sub); i < K; i += F::kStep) {
            typename F::W w[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) w[r] = F::load_w(row[r], i, sub);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const typename F::X v = F::load_x(x, col[c], i, sub);
#pragma unroll
                for (int r = 0; r < RL; ++r) acc[r * C + c] = F::add(acc[r * C + c], w[r], v);
            }
        }
        qg_tile_sum<N, F::kMixRows ? C : N, L / 2>(acc, sub);
        constexpr int per_lane = N > L ? N / L : 1;
        constexpr int same = N > L ? 1 : L / N;  // lanes that hold the same value
        if (sub % same == 0) {
#pragma unroll
            for (int i = 0; i < per_lane; ++i) {
                const int k = sub / same * per_lane + i;
                const int r = row0 + k / C, c = k % C;
                if (r < rows && c < n) y[out(c) + r] = acc[i];
            }
        }
    }
}

// One block of the grid: its rows, and columns [C * blockIdx.x, + C), where x begins.
template <int code, int R, int C>
__device__ __forceinline__ void qgemm_ll_block(const uint8_t* W, const typename QgTile<code>::Act& x, float* y,
                                               int ystride, int rows, int K, int ncols) {
    const int c0 = blockIdx.x * C;
    const int block_row = blockIdx.y * qgemm_ll_rows_per_block(K);
    if (block_row >= rows || c0 >= ncols) return;
    int col[C];
#pragma unroll
    for (int c = 0; c < C; ++c) col[c] = min(c, ncols - c0 - 1) * K;
    qgemm_ll_tile<code, R, C>(
        W, x, col, ncols - c0, y, [=](int c) { return static_cast<size_t>(c0 + c) * ystride; }, block_row, rows, K);
}

// q8_1 columns: the arguments and the values of k_qgemv_ll<code, NC>. Weights aligned as there, but Q8_0 and Q6_K to 4
// bytes. grid qgemm_ll_grid(C, rows, K, ncols), qgemm_ll_threads(R) threads.
template <int code, int R, int C>
__global__ void __launch_bounds__(qgemm_ll_threads(R))
    k_qgemm_ll(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K, int ncols) {
    const size_t c0 = static_cast<size_t>(blockIdx.x) * C;
    qgemm_ll_block<code, R, C>(W, {xq + c0 * K, xd + c0 * (K >> 5)}, y, ystride, rows, K, ncols);
}

// f32 columns and F32 or BF16 weights: the arguments and the values of k_fgemv<code, NC>. Launched as k_qgemm_ll.
// No __launch_bounds__: given one, the compiler takes more registers, and F32 is 10% slower.
template <int code, int R, int C>
__global__ void k_fgemm(const uint8_t* W, const float* x, float* y, int ystride, int rows, int K, int ncols) {
    const size_t c0 = static_cast<size_t>(blockIdx.x) * C;
    qgemm_ll_block<code, R, C>(W, {x + c0 * K}, y, ystride, rows, K, ncols);
}

}  // namespace akd
