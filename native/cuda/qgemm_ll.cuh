#pragma once

// Matrix products of qwen4exp for several columns: the values of qgemv.cuh's k_qgemv_ll and k_fgemv, bit for bit, at
// 1,024 columns several times as fast.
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
//   - An activation scale is an fp16 value (quantize_q8_1_ll_* rounds it), so its product with an integer of up to 13
//     bits is exact, and may be made before the product with a weight's scale.
// The bounds, with activations in -127..127 (what quantize_q8_1_ll_* writes), are given at each format.
//
// The length K of a row is a template parameter. Rows and columns are then at constant distances, and a load finds its
// address without arithmetic of its own, which took a third of the instructions of a Q8_0 product.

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

// q8_1 or f32 activations. at: the same n values on, n a multiple of 32.
struct QgActQ8 {
    const int8_t* q;
    const float* d;
    __device__ __forceinline__ QgActQ8 at(size_t n) const { return {q + n, d + n / 32}; }
};
struct QgActF32 {
    const float* v;
    __device__ __forceinline__ QgActF32 at(size_t n) const { return {v + n}; }
};

// How the lanes of one row divide its values, and the calls they make. A row consists of groups of kGroup values
// (kGroupBytes), each the work of kGroupLanes lanes. The kLanes lanes of a row begin with one group after the other and
// go on in steps of all of these. For lane t of a group: load_w reads what it needs of the weights in the group at g,
// load_x of the activations in the group at x, and add makes its calls there.
template <int code>
struct QgTile;

// Q8_0, calls as q8_ll_col. |s| <= 8 * 128 * 127 = 130048. Matrices begin at a multiple of 4 bytes, and so does every
// group of 8 blocks.
template <>
struct QgTile<kQtQ8_0> {
    using Act = QgActQ8;
    static constexpr int kGroup = 256, kGroupLanes = 32, kLanes = 32;
    static constexpr size_t kGroupBytes = 8 * 34;
    struct W {
        int w0, w1;
        float d;
    };
    struct X {
        int2 q;
        float d;
    };
    __device__ __forceinline__ static W load_w(const uint8_t* g, int t) {
        // 8 bytes at a 2-byte aligned address, from the three words that end with them or 2 bytes later. They begin
        // after the block's scale. They end past the block only in even ones, and an odd one follows.
        const uint32_t shift = (t & 4) ? 32 : 16;
        const uint8_t* blk = g + 34 * (t >> 2);
        const uint32_t* u = reinterpret_cast<const uint32_t*>(blk + (2 + 8 * (t & 3) - static_cast<int>(shift / 8)));
        const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
        return {static_cast<int>(__funnelshift_rc(u0, u1, shift)), static_cast<int>(__funnelshift_rc(u1, u2, shift)),
                qg_half(blk)};
    }
    __device__ __forceinline__ static X load_x(const Act& x, int t) {
        return {*reinterpret_cast<const int2*>(x.q + 8 * t), x.d[t >> 2]};
    }
    __device__ __forceinline__ static float add(float acc, const W& w, const X& x) {
        const int s = __dp4a(w.w1, x.q.y, __dp4a(w.w0, x.q.x, kQgBiasBits));
        return __fmaf_rn(__fmul_rn(w.d, x.d), qg_unbias(s), acc);
    }
};

// Q4_K and Q5_K, calls as q45k_ll_call. |dot1| <= 8 * 31 * 127 = 31496 and scales <= 63: products <= 1984248.
// |dot2| <= 8 * 127 = 1016, 11 bits.
template <bool Q5>
struct QgTileQ45K {
    using Act = QgActQ8;
    static constexpr int kGroup = 256, kGroupLanes = 8, kLanes = 16;
    static constexpr size_t kGroupBytes = Q5 ? 176 : 144;
    struct W {
        int v[2][2][2];  // [call][sub-block][int]
        float sc[2], sc_bias[2], m[2];
        float2 dm;
    };
    struct X {
        int q[2][2][2];     // [call][sub-block][int]
        float d_sum[2][2];  // [call][sub-block]: the scale times dot2, the sum of a call's 8 values of a sub-block
        float d[2];
    };
    __device__ __forceinline__ static W load_w(const uint8_t* g, int t) {
        const int j = t >> 1, h = t & 1;
        W w;
        // The scales and minimums of sub-blocks 2j and 2j + 1 as q45k_ll_lane finds them, two bytes at a time.
        const uint4 head = *reinterpret_cast<const uint4*>(g);
        const uint32_t shift = 16 * (j & 1);
        const uint32_t s0 = head.y >> shift, s1 = head.z >> shift, s2 = head.w >> shift;
        const uint32_t sc = j < 2 ? s0 & 0x3F3Fu : (s2 & 0x0F0Fu) | ((s0 >> 2) & 0x3030u);
        const uint32_t m = j < 2 ? s1 & 0x3F3Fu : ((s2 >> 4) & 0x0F0Fu) | ((s1 >> 2) & 0x3030u);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            w.sc[b] = static_cast<float>((sc >> (8 * b)) & 0xFFu);
            w.sc_bias[b] = w.sc[b] * -kQgBias;
            w.m[b] = static_cast<float>((m >> (8 * b)) & 0xFFu);
        }
        w.dm = __half22float2(*reinterpret_cast<const __half2*>(&head.x));

        const uint8_t* qs = g + (kGroupBytes - 128) + 32 * j + 8 * h;
        const uint2 a = *reinterpret_cast<const uint2*>(qs), b = *reinterpret_cast<const uint2*>(qs + 16);
        const uint32_t lo[2][2] = {{a.x, b.x}, {a.y, b.y}};
        [[maybe_unused]] uint32_t hi[2][2] = {};  // bit 2j of a byte: that of sub-block 2j
        if constexpr (Q5) {
            const uint8_t* qh = g + 16 + 8 * h;
            const uint2 c = *reinterpret_cast<const uint2*>(qh), e = *reinterpret_cast<const uint2*>(qh + 16);
            hi[0][0] = c.x >> (2 * j);
            hi[0][1] = e.x >> (2 * j);
            hi[1][0] = c.y >> (2 * j);
            hi[1][1] = e.y >> (2 * j);
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t v0 = lo[c][i] & 0x0F0F0F0Fu, v1 = (lo[c][i] >> 4) & 0x0F0F0F0Fu;
                if constexpr (Q5) {
                    v0 |= (hi[c][i] << 4) & 0x10101010u;
                    v1 |= (hi[c][i] << 3) & 0x10101010u;
                }
                w.v[c][0][i] = static_cast<int>(v0);
                w.v[c][1][i] = static_cast<int>(v1);
            }
        }
        return w;
    }
    __device__ __forceinline__ static X load_x(const Act& x, int t) {
        const int j = t >> 1;
        const int8_t* q = x.q + 64 * j + 8 * (t & 1);
        const float2 d = *reinterpret_cast<const float2*>(x.d + 2 * j);
        X r;
        r.d[0] = d.x;
        r.d[1] = d.y;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int2 u = *reinterpret_cast<const int2*>(q + 32 * b);
            const int2 v = *reinterpret_cast<const int2*>(q + 32 * b + 16);
            r.q[0][b][0] = u.x;
            r.q[0][b][1] = v.x;
            r.q[1][b][0] = u.y;
            r.q[1][b][1] = v.y;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int s = __dp4a(0x01010101, r.q[c][b][1], __dp4a(0x01010101, r.q[c][b][0], kQgBiasBits));
                r.d_sum[c][b] = __fmul_rn(r.d[b], qg_unbias(s));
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
                sumf_m = __fmaf_rn(x.d_sum[c][b], w.m[b], sumf_m);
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
    static constexpr int kGroup = 256, kGroupLanes = 8, kLanes = 16;
    static constexpr size_t kGroupBytes = 210;
    struct W {
        int v[2][2][2];  // [call][block][int], 0..63 per byte
        float sc[2], sc_bias[2], d;
    };
    struct X {
        int q[2][2][2];  // [call][block][int]
        int bias[2][2];  // kQgBiasBits - 32 * the sum of a call's 8 values of a block
        float d[2];
    };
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
    __device__ __forceinline__ static W load_w(const uint8_t* g, int t) {
        const int h = t >> 2, i = (t >> 1) & 1;
        const int4 ql = load16(g + 16 * t), qh = load16(g + 128 + 16 * (2 * h + (t & 1)));
        const uint32_t lo[2][2] = {{static_cast<uint32_t>(ql.x), static_cast<uint32_t>(ql.y)},
                                   {static_cast<uint32_t>(ql.z), static_cast<uint32_t>(ql.w)}};
        const uint32_t hi[2][2] = {{static_cast<uint32_t>(qh.x), static_cast<uint32_t>(qh.y)},
                                   {static_cast<uint32_t>(qh.z), static_cast<uint32_t>(qh.w)}};
        W w;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t vh = hi[c][j] >> (2 * i);
                w.v[c][0][j] = static_cast<int>((lo[c][j] & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u));
                w.v[c][1][j] = static_cast<int>(((lo[c][j] >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u));
            }
        }
        const int8_t* sc = reinterpret_cast<const int8_t*>(g + 192) + 8 * h + (t & 3);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            w.sc[b] = static_cast<float>(sc[4 * b]);
            w.sc_bias[b] = w.sc[b] * -kQgBias;
        }
        w.d = qg_half(g + 208);
        return w;
    }
    __device__ __forceinline__ static X load_x(const Act& x, int t) {
        const int first_block = 4 * (t >> 2) + ((t >> 1) & 1);
        const int8_t* q = x.q + 32 * first_block + 16 * (t & 1);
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
            r.d[b] = x.d[first_block + 2 * b];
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
    static constexpr int kGroup = 256, kGroupLanes = 8, kLanes = 16;
    static constexpr size_t kGroupBytes = 136;
    struct W {
        int2 v[4];
        float ls, ls_bias, d;
    };
    struct X {
        int4 a, b;
        float d;
    };
    __device__ __forceinline__ static W load_w(const uint8_t* g, int t) {
        const Iq4xsLl L = iq4xs_ll_lane(g, t);
        const float ls = static_cast<float>(L.ls - 32);
        return {{L.v[0], L.v[1], L.v[2], L.v[3]}, ls, ls * -kQgBias, L.d};
    }
    __device__ __forceinline__ static X load_x(const Act& x, int t) {
        const int4* q = reinterpret_cast<const int4*>(x.q + 32 * t);
        return {q[0], q[1], x.d[t]};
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
    static constexpr int kGroup = 128, kGroupLanes = 32, kLanes = 32;
    static constexpr size_t kGroupBytes = 128 * (code == kQtF32 ? 4 : 2);
    using W = float4;
    using X = float4;
    __device__ __forceinline__ static W load_w(const uint8_t* g, int t) {
        return fg_w4<code>(g + t * (kGroupBytes / 32));
    }
    __device__ __forceinline__ static X load_x(const Act& x, int t) {
        return *reinterpret_cast<const float4*>(x.v + 4 * t);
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

// The xor-shuffle sums over the L lanes of a row (distances L / 2, ..., 1), for all N accumulators of the tile at once:
// at each level a lane keeps half of those it still has and adds its partner's share of them, while the partner keeps
// the other half. 31 shuffles for 32 values, not 160. Lane `sub` ends with the values from number sub * N / L on
// (rounded down): one, or N / L of them.
// n: accumulators left. o: the partner's distance.
template <int n, int o>
__device__ __forceinline__ void qg_tile_sum(float* a, int sub) {
    if constexpr (o > 0) {
        constexpr int h = n > 1 ? n / 2 : 1;
        if constexpr (n > 1) {
            const bool upper = (sub & o) != 0;
#pragma unroll
            for (int i = 0; i < h; ++i) {
                const float lo = a[i], hi = a[i + h];
                a[i] = (upper ? hi : lo) + __shfl_xor_sync(0xffffffff, upper ? lo : hi, o);
            }
        } else {
            a[0] += __shfl_xor_sync(0xffffffff, a[0], o);
        }
        qg_tile_sum<h, o / 2>(a, sub);
    }
}

// The C columns of a tile: one after the other from x on, or each wherever it is.
template <class Act, int C_, int K>
struct QgRun {
    static constexpr int C = C_;
    Act x;
    __device__ __forceinline__ Act col(int c) const { return x.at(c * K); }
};
template <class Act, int C_>
struct QgPick {
    static constexpr int C = C_;
    Act x[C_];
    __device__ __forceinline__ Act col(int c) const { return x[c]; }
};

// The warp's tile: R rows of K values, row r at row(r), times the columns `cols`. store(r, c, value) gets each result
// once, in some lane.
template <int code, int R, int K, class Row, class Cols, class Store>
__device__ __forceinline__ void qgemm_ll_tile(const Row& row, Cols cols, const Store& store) {
    using F = QgTile<code>;
    constexpr int L = F::kLanes, C = Cols::C;
    constexpr int RL = R / (32 / L);  // rows per lane
    constexpr int N = RL * C;
    constexpr int kStep = L / F::kGroupLanes;  // groups
    constexpr int kSteps = K / (F::kGroup * kStep);
    static_assert(RL >= 1 && (R & (R - 1)) == 0 && (C & (C - 1)) == 0, "tile sizes");
    // At K = 256, the second half of a row's 16 lanes has nothing to add to its zeros.
    constexpr int kPart = K % (F::kGroup * kStep) ? 1 : 0;
    static_assert(kPart == 0 || kSteps == 0, "K");
    const int lane = threadIdx.x & 31;
    const int sub = lane & (L - 1), t = sub & (F::kGroupLanes - 1), group = sub / F::kGroupLanes;
    const int r0 = lane / L * RL;
    float acc[N];
#pragma unroll
    for (int i = 0; i < N; ++i) acc[i] = 0.f;
    if (!kPart || group == 0) {
#pragma unroll 1
        for (int s = 0; s < kSteps + kPart; ++s) {
            typename F::W w[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) w[r] = F::load_w(row(r0 + r) + (group + s * kStep) * F::kGroupBytes, t);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const typename F::X x = F::load_x(cols.col(c).at((group + s * kStep) * F::kGroup), t);
#pragma unroll
                for (int r = 0; r < RL; ++r) acc[r * C + c] = F::add(acc[r * C + c], w[r], x);
            }
        }
    }
    qg_tile_sum<N, L / 2>(acc, sub);
    constexpr int per_lane = N > L ? N / L : 1;
    constexpr int same = N > L ? 1 : L / N;  // lanes that hold the same value
    if (sub % same == 0) {
#pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            const int k = sub / same * per_lane + i;
            store(r0 + k / C, k % C, acc[i]);
        }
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

// The block's tiles of a whole matrix times ncols columns, which begin K values apart.
template <int code, int R, int C, int K>
__device__ __forceinline__ void qgemm_ll_block(const uint8_t* W, const typename QgTile<code>::Act& x, float* y,
                                               int ystride, int rows, int ncols) {
    using F = QgTile<code>;
    using Act = typename F::Act;
    constexpr size_t row_bytes = K / F::kGroup * F::kGroupBytes;
    constexpr int per_block = qgemm_ll_rows_per_block(K);
    const int begin = blockIdx.y * per_block, end = min(rows, begin + per_block);
    const int first = blockIdx.x * C;
    for (int tile = begin + static_cast<int>(threadIdx.x >> 5) * R; tile < end; tile += 16) {
        if constexpr (R * C < 32) {
            // Any shape: what lies past the last row or column repeats it, and is not stored.
            QgPick<Act, C> cols;
#pragma unroll
            for (int c = 0; c < C; ++c) cols.x[c] = x.at(static_cast<size_t>(min(first + c, ncols - 1)) * K);
            qgemm_ll_tile<code, R, K>(
                [=](int r) { return W + static_cast<size_t>(min(tile + r, rows - 1)) * row_bytes; }, cols,
                [=](int r, int c, float v) {
                    if (tile + r >= rows || first + c >= ncols) return;
                    y[static_cast<size_t>(first + c) * ystride + tile + r] = v;
                });
        } else {
            // At least a tile's rows and columns: the last tiles begin early enough to be full. Then two blocks may
            // store a value, both the same one.
            const int r0 = min(tile, rows - R), c0 = min(first, ncols - C);
            const uint8_t* w = W + static_cast<size_t>(r0) * row_bytes;
            float* out = y + static_cast<size_t>(c0) * ystride + r0;
            qgemm_ll_tile<code, R, K>([=](int r) { return w + r * row_bytes; },
                                      QgRun<Act, C, K>{x.at(static_cast<size_t>(c0) * K)},
                                      [=](int r, int c, float v) { out[static_cast<size_t>(c) * ystride + r] = v; });
        }
    }
}

// Whether a kernel of R x C tiles can compute a product of this shape.
__host__ constexpr bool qgemm_ll_fits(int R, int C, int rows, int ncols) {
    return R * C < 32 || (rows >= R && ncols >= C);
}

// q8_1 columns: the values of k_qgemv_ll<code, NC>, and its arguments but for K. Weights aligned as there, but Q8_0
// and Q6_K to 4 bytes. For shapes that qgemm_ll_fits. grid qgemm_ll_grid(C, rows, K, ncols), qgemm_ll_threads(R)
// threads.
template <int code, int R, int C, int K>
__global__ void __launch_bounds__(qgemm_ll_threads(R))
    k_qgemm_ll(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int ncols) {
    qgemm_ll_block<code, R, C, K>(W, {xq, xd}, y, ystride, rows, ncols);
}

// f32 columns and F32 or BF16 weights: the values of k_fgemv<code, NC>. Launched as k_qgemm_ll.
template <int code, int R, int C, int K>
__global__ void __launch_bounds__(qgemm_ll_threads(R))
    k_fgemm(const uint8_t* W, const float* x, float* y, int ystride, int rows, int ncols) {
    qgemm_ll_block<code, R, C, K>(W, {x}, y, ystride, rows, ncols);
}

}  // namespace akd
