// The expert kernels for AVX2 with FMA3 and F16C. expert_kernels.h says what the bits depend on; the 16 accumulator
// lanes are two ymm registers (four for Q8_0's 32).
//
// AVX2 has no vpdpbusd. vpmaddubsw multiplies unsigned by signed bytes and adds neighbours into 16 bits with signed
// saturation, so each use must stay within +-32767. Activations are in [-127, 127]:
//   Q4_K, Q5_K  weights 0..31: a pair is at most 2 * 31 * 127 = 7,874, and two pairs added in 16 bits 15,748.
//   Q6_K        weights 0..63, 32 too large: a pair is at most 2 * 63 * 127 = 16,002, and two pairs added in 16 bits
//               32,004. What they are too large by is in ActBlock::bias_k6.
//   Q8_0        signed weights: |w| is the unsigned operand and the activation takes w's sign. |-128| = 128 is right as
//               an unsigned byte, and -x is exact because x is never -128. 2 * 128 * 127 = 32,512.
//   IQ4_XS      signed as well, |w| <= 127: 2 * 127 * 127 = 32,258.
// vpmaddwd then widens to 32 bits, multiplying by a scale or by 1; its sums are far below 2^31.
//
// Everything here has internal linkage and tables are loaded from constants inside the functions: a vector constant at
// namespace scope would be initialized with AVX code at start-up, on any CPU.

// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "cpu/expert_kernels.h"

#include <immintrin.h>

#include "core/expert_act.h"
#include "cuda/qtypes.h"

namespace hyperburn::cpu::avx2 {
namespace {

// Bytes of weights fetched ahead of the ones being multiplied; the hardware prefetcher stops at every 4 KiB page.
constexpr int kPrefetchBytes = 2048;

template <int Bytes>
inline void prefetch(const uint8_t* p) {
    const char* ahead = reinterpret_cast<const char*>(p) + kPrefetchBytes;
    for (int o = 0; o < Bytes; o += 64) _mm_prefetch(ahead + o, _MM_HINT_T0);
}

inline __m256i loadu(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

inline __m256i low_nibbles(__m256i q) { return _mm256_and_si256(q, _mm256_set1_epi8(15)); }
inline __m256i high_nibbles(__m256i q) { return low_nibbles(_mm256_srli_epi16(q, 4)); }

inline __m256 fp16x8(const uint8_t* p) {
    return _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(load_u16(p))));
}

// Lane 0 of the xor reduction over 16 lanes, 0-7 in a and 8-15 in b.
inline float xor_reduce(__m256 a, __m256 b) {
    __m256 v = _mm256_add_ps(a, b);
    v = _mm256_add_ps(v, _mm256_permute2f128_ps(v, v, 0x01));
    v = _mm256_add_ps(v, _mm256_shuffle_ps(v, v, 0x4E));
    v = _mm256_add_ps(v, _mm256_shuffle_ps(v, v, 0xB1));
    return _mm256_cvtss_f32(v);
}

// ---- The K-quants
//
// The 16 calls of a super-block fill its 8 lanes twice: calls 2t, then calls 2t + 1. The weights are put at the lanes
// of their calls, as the activations are in ActBlock: [low, high nibbles][call 2t, 2t + 1][first, last 4 of the 8
// values].

// Format::Weights holds a decoded super-block and Format::add adds one column's product with it to acc; `at` is 32 for
// a super-block in the second half of an ActBlock, else 0.
template <class Format>
void gemv_cols_k(const uint8_t* W, const ActBlock* const* acts, float* const* y, int nc, int row0, int row1, int K) {
    const int blocks = K / 256;
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * Format::kBytes;
        __m256 acc[kMaxGemvCols][2];
        for (int c = 0; c < nc; ++c) acc[c][0] = acc[c][1] = _mm256_setzero_ps();
        for (int b = 0; b < blocks; ++b, blk += Format::kBytes) {
            prefetch<Format::kBytes>(blk);
            const typename Format::Weights w(blk);
            for (int c = 0; c < nc; ++c) acc[c][b & 1] = Format::add(w, acts[c][b / 2], 32 * (b & 1), acc[c][b & 1]);
        }
        for (int c = 0; c < nc; ++c) y[c][r] = xor_reduce(acc[c][0], acc[c][1]);
    }
}

// The 16-bit sums of 2 products each, two per lane, of the 8 products of a call.
inline __m256i pair_sums(const __m256i (&w)[2], const int8_t (*x)[64], int at) {
    return _mm256_add_epi16(_mm256_maddubs_epi16(w[0], loadu(x[0] + at)), _mm256_maddubs_epi16(w[1], loadu(x[1] + at)));
}

// ---- Q4_K, Q5_K

// Ints 0, 2 (Last: 1, 3) of both halves of a and b, the lower halves first.
template <bool Last>
inline __m256i every_other(__m256i a, __m256i b) {
    return _mm256_castps_si256(
        _mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), Last ? 0xDD : 0x88));
}

// Bits `bits` of every byte, any of which stands for the value 16.
inline __m256i fifth_bits(__m256i qh, __m256i bits) {
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bits), bits), _mm256_set1_epi8(16));
}

template <bool Q5>
struct FormatQ45K {
    static constexpr int kBytes = Q5 ? 176 : 144;

    struct Weights {
        __m256i w[2][2][2];
        __m256i scale[2];  // 16 bits each, two per lane
        __m256 min[2];
        __m256 d, dmin;

        explicit Weights(const uint8_t* blk) {
            const uint8_t* q = blk + (Q5 ? 48 : 16);
            const __m256i q0 = loadu(q), q1 = loadu(q + 32), q2 = loadu(q + 64), q3 = loadu(q + 96);
            const __m256i qh = Q5 ? loadu(blk + 16) : _mm256_setzero_si256();
            split(0, every_other<false>(q0, q1), every_other<false>(q2, q3), every_other<false>(qh, qh));
            split(1, every_other<true>(q0, q1), every_other<true>(q2, q3), every_other<true>(qh, qh));

            const ScalesK4 k4 = unpack_scales_k4(blk + 4);
            const __m128i scales = _mm_cvtsi64_si128(static_cast<long long>(k4.scale));
            const __m128i mins = _mm_cvtsi64_si128(static_cast<long long>(k4.min));
            __m128i to = _mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
            for (int o = 0; o < 2; ++o) {
                scale[o] = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(scales, to));
                min[o] = _mm256_cvtepi32_ps(_mm256_srli_epi32(_mm256_cvtepu8_epi16(_mm_shuffle_epi8(mins, to)), 16));
                to = _mm_add_epi8(to, _mm_set1_epi8(1));
            }
            d = fp16x8(blk);
            dmin = fp16x8(blk + 2);
        }

        // Call 4j + k is ints k and k + 4 of the 32-byte group j: a has those of groups 0 and 1, b of 2 and 3, and h
        // the bytes with their fifth bits, which are bits 2j (low nibbles) and 2j + 1 (high).
        void split(int call, __m256i a, __m256i b, __m256i h) {
            const __m256i q[2] = {_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31)};
            const __m256i of_lane = _mm256_setr_epi32(0x01010101, 0x01010101, 0x04040404, 0x04040404, 0x10101010,
                                                      0x10101010, 0x40404040, 0x40404040);
            for (int i = 0; i < 2; ++i) {
                w[0][call][i] = low_nibbles(q[i]);
                w[1][call][i] = high_nibbles(q[i]);
                if constexpr (Q5) {
                    const __m256i part = i == 0 ? _mm256_permute2x128_si256(h, h, 0x00)
                                                : _mm256_permute2x128_si256(h, h, 0x11);
                    w[0][call][i] = _mm256_or_si256(w[0][call][i], fifth_bits(part, of_lane));
                    w[1][call][i] = _mm256_or_si256(w[1][call][i], fifth_bits(part, _mm256_add_epi8(of_lane, of_lane)));
                }
            }
        }
    };

    static inline __m256 add(const Weights& w, const ActBlock& a, int at, __m256 acc) {
        const __m256 d_even = _mm256_load_ps(a.d_k4[0] + at / 4), d_odd = _mm256_load_ps(a.d_k4[1] + at / 4);
        for (int call = 0; call < 2; ++call) {
            const auto dots = [&](int o) {
                return _mm256_cvtepi32_ps(_mm256_madd_epi16(pair_sums(w.w[o][call], a.x_k4[o][call], at), w.scale[o]));
            };
            const auto mins = [&](int o) {
                return _mm256_mul_ps(w.min[o], _mm256_load_ps(a.sum_k4[o][call] + at / 4));
            };
            const __m256 sum_d = _mm256_fmadd_ps(d_odd, dots(1), _mm256_fmadd_ps(d_even, dots(0), _mm256_setzero_ps()));
            const __m256 sum_m = _mm256_fmadd_ps(d_odd, mins(1), _mm256_fmadd_ps(d_even, mins(0), _mm256_setzero_ps()));
            acc = _mm256_add_ps(acc, _mm256_fmsub_ps(sum_d, w.d, _mm256_mul_ps(sum_m, w.dmin)));
        }
        return acc;
    }
};

// ---- Q6_K

struct FormatQ6K {
    static constexpr int kBytes = 210;

    struct Weights {
        __m256i w[2][2][2];
        __m256 scale[2], zero[2];  // zero: kBiasedZeroFloat * scale
        __m256 d;

        explicit Weights(const uint8_t* blk) {
            const __m256i h0 = loadu(blk + 128), h1 = loadu(blk + 160);
            __m256i q[4], h[4];
            in_lanes(loadu(blk), loadu(blk + 32), loadu(blk + 64), loadu(blk + 96), q);
            // The top 2 bits: for ints 0-7 of a half from bit 0 (low nibbles) and 4 (high) up, for the rest from bit 2
            // and 6 up.
            in_lanes(h0, _mm256_srli_epi16(h0, 2), h1, _mm256_srli_epi16(h1, 2), h);
            const __m256i bits_4_5 = _mm256_set1_epi8(0x30);
            for (int i = 0; i < 4; ++i) {
                w[0][i / 2][i % 2] =
                    _mm256_or_si256(low_nibbles(q[i]), _mm256_and_si256(_mm256_slli_epi16(h[i], 4), bits_4_5));
                w[1][i / 2][i % 2] = _mm256_or_si256(high_nibbles(q[i]), _mm256_and_si256(h[i], bits_4_5));
            }
            // Scales 0-3 and 8-11 are those of the low nibbles.
            const __m128i scales = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192)),
                                                     _MM_SHUFFLE(3, 1, 2, 0));
            scale[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(scales));
            scale[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(scales, 8)));
            for (int o = 0; o < 2; ++o) zero[o] = _mm256_mul_ps(scale[o], _mm256_set1_ps(kBiasedZeroFloat));
            d = fp16x8(blk + 208);
        }

        // Call 8h + m is ints 2m and 2m + 1 of the 64 bytes q[2h], q[2h + 1]. So out[i] gets int i of each 16 bytes.
        static void in_lanes(__m256i q0, __m256i q1, __m256i q2, __m256i q3, __m256i out[4]) {
            const __m256i a = _mm256_permute2x128_si256(q0, q2, 0x20), b = _mm256_permute2x128_si256(q0, q2, 0x31);
            const __m256i c = _mm256_permute2x128_si256(q1, q3, 0x20), e = _mm256_permute2x128_si256(q1, q3, 0x31);
            const __m256i ab_low = _mm256_unpacklo_epi32(a, b), ab_high = _mm256_unpackhi_epi32(a, b);
            const __m256i ce_low = _mm256_unpacklo_epi32(c, e), ce_high = _mm256_unpackhi_epi32(c, e);
            out[0] = _mm256_unpacklo_epi64(ab_low, ce_low);
            out[1] = _mm256_unpackhi_epi64(ab_low, ce_low);
            out[2] = _mm256_unpacklo_epi64(ab_high, ce_high);
            out[3] = _mm256_unpackhi_epi64(ab_high, ce_high);
        }
    };

    static inline __m256 add(const Weights& w, const ActBlock& a, int at, __m256 acc) {
        const __m256 d_low = _mm256_load_ps(a.d_k6[0] + at / 4), d_high = _mm256_load_ps(a.d_k6[1] + at / 4);
        for (int call = 0; call < 2; ++call) {
            const auto dots = [&](int o) {
                const __m256i sums =
                    _mm256_madd_epi16(pair_sums(w.w[o][call], a.x_k6[o][call], at), _mm256_set1_epi16(1));
                const __m256i biased = _mm256_add_epi32(sums, loadu(a.bias_k6[o][call] + at / 4));
                return _mm256_fmsub_ps(_mm256_castsi256_ps(biased), w.scale[o], w.zero[o]);
            };
            const __m256 sum = _mm256_fmadd_ps(d_high, dots(1), _mm256_fmadd_ps(d_low, dots(0), _mm256_setzero_ps()));
            acc = _mm256_fmadd_ps(w.d, sum, acc);
        }
        return acc;
    }
};

// ---- signed weights (IQ4_XS, Q8_0)

// Sums of 4 neighbouring products w * x, exact for w in [-128, 127] and x in [-127, 127].
inline __m256i dots_signed(__m256i w, __m256i x) {
    const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

// ---- IQ4_XS

// Multi-column IQ4_XS: unpacks each super-block's 8 signed weight vectors, 6-bit scales and fp16 d once for all nc.
void gemv_cols_iq4_xs(const uint8_t* W, const int8_t* const* xq, const float* const* xd, float* const* y, int nc,
                      int row0, int row1, int K) {
    constexpr int kBytes = 136;
    const int blocks = K / 256;
    const __m256i table =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4Values)));
    const __m256i sh_nib = _mm256_setr_epi64x(0, 0, 4, 4);
    const __m256i sh_lo = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i sh_hi = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m15 = _mm256_set1_epi32(15);
    const __m256i m3 = _mm256_set1_epi32(3);
    const __m256i c32 = _mm256_set1_epi32(32);

    const uint8_t* blk = W + static_cast<size_t>(row0) * blocks * kBytes;
    for (int r = row0; r < row1; ++r) {
        __m256 acc0[kMaxGemvCols], acc1[kMaxGemvCols];
        for (int c = 0; c < nc; ++c) {
            acc0[c] = _mm256_setzero_ps();
            acc1[c] = _mm256_setzero_ps();
        }
        for (int b = 0; b < blocks; ++b, blk += kBytes) {
            prefetch<kBytes>(blk);
            __m256i w[8];
            for (int j = 0; j < 8; ++j) {
                const __m256i q =
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 16 * j)));
                w[j] = _mm256_shuffle_epi8(table, low_nibbles(_mm256_srlv_epi64(q, sh_nib)));
            }
            const __m256i low =
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(load_u32(blk + 4))), sh_lo), m15);
            const __m256i high =
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(load_u16(blk + 2)), sh_hi), m3);
            const __m256i scale = _mm256_sub_epi32(_mm256_or_si256(low, _mm256_slli_epi32(high, 4)), c32);
            const __m256 dw = fp16x8(blk);
            __m256* dst = (b & 1) ? acc1 : acc0;
            for (int c = 0; c < nc; ++c) {
                const int8_t* x = xq[c] + 256 * b;
                const auto half_dots = [&](int t) {
                    const __m256i sums = _mm256_hadd_epi32(
                        _mm256_hadd_epi32(dots_signed(w[t], loadu(x + 32 * t)),
                                          dots_signed(w[t + 1], loadu(x + 32 * (t + 1)))),
                        _mm256_hadd_epi32(dots_signed(w[t + 2], loadu(x + 32 * (t + 2))),
                                          dots_signed(w[t + 3], loadu(x + 32 * (t + 3)))));
                    return _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
                };
                const __m256i dots = _mm256_set_m128i(half_dots(4), half_dots(0));
                const __m256 d = _mm256_mul_ps(dw, _mm256_loadu_ps(xd[c] + 8 * b));
                dst[c] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_mullo_epi32(dots, scale)), dst[c]);
            }
        }
        for (int c = 0; c < nc; ++c) y[c][r] = xor_reduce(acc0[c], acc1[c]);
    }
}

// ---- Q8_0

// The sums of neighbours: a0 + a1, a2 + a3, ..., b0 + b1, ...
inline __m256i add_pairs(__m256i a, __m256i b) {
    return _mm256_permute4x64_epi64(_mm256_hadd_epi32(a, b), _MM_SHUFFLE(3, 1, 2, 0));
}

// Multi-column Q8_0: loads 8 blocks (256 weights + 8 fp16 scales) once for all nc columns.
void gemv_cols_q8_0(const uint8_t* W, const int8_t* const* xq, const float* const* xd, float* const* y, int nc,
                    int row0, int row1, int K) {
    constexpr int kBytes = 8 * 34;
    const int steps = K / 256;
    const uint8_t* blk = W + static_cast<size_t>(row0) * steps * kBytes;
    for (int r = row0; r < row1; ++r) {
        __m256 acc[4][kMaxGemvCols];
        for (int i = 0; i < 4; ++i) {
            for (int c = 0; c < nc; ++c) acc[i][c] = _mm256_setzero_ps();
        }
        for (int b = 0; b < steps; ++b, blk += kBytes) {
            prefetch<kBytes>(blk);
            __m256i w[8];
            for (int j = 0; j < 8; ++j) w[j] = loadu(blk + 34 * j + 2);
            const auto half = [blk](int k) { return static_cast<short>(load_u16(blk + 34 * k)); };
            const __m256 dw = _mm256_cvtph_ps(
                _mm_setr_epi16(half(0), half(1), half(2), half(3), half(4), half(5), half(6), half(7)));
            for (int c = 0; c < nc; ++c) {
                const __m256 d = _mm256_mul_ps(dw, _mm256_loadu_ps(xd[c] + 8 * b));
                __m256i pair = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
                for (int i = 0; i < 4; ++i) {
                    const int8_t* x = xq[c] + 256 * b + 64 * i;
                    const __m256i sums =
                        add_pairs(dots_signed(w[2 * i], loadu(x)), dots_signed(w[2 * i + 1], loadu(x + 32)));
                    acc[i][c] = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(d, pair), _mm256_cvtepi32_ps(sums), acc[i][c]);
                    pair = _mm256_add_epi32(pair, _mm256_set1_epi32(2));
                }
            }
        }
        for (int c = 0; c < nc; ++c) {
            y[c][r] = xor_reduce(_mm256_add_ps(acc[0][c], acc[2][c]), _mm256_add_ps(acc[1][c], acc[3][c]));
        }
    }
}

// ---- The activation

// core/expert_act.h, step for step, on 8 values. The sign of a flushed zero is dropped, as no later step reads it.

inline __m256 absolute(__m256 x) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x); }

inline __m256 flush(__m256 x) {
    return _mm256_and_ps(x, _mm256_cmp_ps(absolute(x), _mm256_set1_ps(expert::kMinNormal), _CMP_GT_OQ));
}

inline __m256 swiglu(__m256 gate, __m256 up) {
    const auto k = [](float v) { return _mm256_set1_ps(v); };
    const __m256 c = _mm256_max_ps(gate, k(-expert::kExpMax));
    const __m256 y = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_min_ps(c, k(expert::kExpMax)));
    const __m256 t = _mm256_fmadd_ps(y, k(expert::kInvLn2), k(expert::kRoundInt));
    const __m256 n = _mm256_sub_ps(t, k(expert::kRoundInt));
    const __m256 r = _mm256_fnmadd_ps(n, k(expert::kLn2Lo), _mm256_fnmadd_ps(n, k(expert::kLn2Hi), y));
    __m256 p = _mm256_fmadd_ps(k(expert::kExp6), r, k(expert::kExp5));
    p = _mm256_fmadd_ps(p, r, k(expert::kExp4));
    p = _mm256_fmadd_ps(p, r, k(expert::kExp3));
    p = _mm256_fmadd_ps(p, r, k(expert::kExp2));
    p = _mm256_fmadd_ps(p, r, k(1.0f));
    p = _mm256_fmadd_ps(p, r, k(1.0f));
    // t's low bits hold n; the shift drops the rest of it.
    const __m256i exponent = _mm256_add_epi32(_mm256_castps_si256(t), _mm256_set1_epi32(127));
    const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));
    const __m256 silu = flush(_mm256_div_ps(c, _mm256_add_ps(k(1.0f), _mm256_mul_ps(p, pow2))));
    return flush(_mm256_mul_ps(flush(up), silu));
}

inline __m256i quantize(__m256 v, __m256 d) {
    const __m256 x = _mm256_div_ps(v, d);
    const __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
    return _mm256_cvttps_epi32(_mm256_add_ps(x, _mm256_or_ps(sign, _mm256_set1_ps(expert::kBelowHalf))));
}

inline float largest(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ps(m, _mm_movehdup_ps(m)));
}

}  // namespace

void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n) {
    for (int b = 0; b < n / 32; ++b, gate += 32, up += 32, q += 32) {
        __m256 v[4];
        for (int i = 0; i < 4; ++i) v[i] = swiglu(_mm256_loadu_ps(gate + 8 * i), _mm256_loadu_ps(up + 8 * i));
        const float amax = largest(_mm256_max_ps(_mm256_max_ps(absolute(v[0]), absolute(v[1])),
                                                 _mm256_max_ps(absolute(v[2]), absolute(v[3]))));
        const float scale = expert::expert_quant_scale(amax);
        d[b] = expert::expert_round_fp16(scale);
        __m256i* out = reinterpret_cast<__m256i*>(q);
        // All 0 for a scale of 0, and for an infinite one, where a quotient is 0 or NaN. d[b] does not tell: it is
        // infinite from 65,520 up, where the quotients are still ordinary numbers.
        if (!(scale > 0.0f && scale <= expert::kMaxFloat)) {
            _mm256_storeu_si256(out, _mm256_setzero_si256());
            continue;
        }
        const __m256 ds = _mm256_set1_ps(scale);
        const __m256i q01 = _mm256_packs_epi32(quantize(v[0], ds), quantize(v[1], ds));
        const __m256i q23 = _mm256_packs_epi32(quantize(v[2], ds), quantize(v[3], ds));
        // The packs work within 128-bit halves, which leaves the values in groups of 4 in the order below.
        _mm256_storeu_si256(out, _mm256_permutevar8x32_epi32(_mm256_packs_epi16(q01, q23),
                                                             _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
    }
}

void gemv_cols(int code, const uint8_t* W, const ActBlock* const* acts, const int8_t* const* xq,
               const float* const* xd, float* const* y, int nc, int row0, int row1, int K) {
    switch (code) {
        case akd::kQtQ4_K: return gemv_cols_k<FormatQ45K<false>>(W, acts, y, nc, row0, row1, K);
        case akd::kQtQ5_K: return gemv_cols_k<FormatQ45K<true>>(W, acts, y, nc, row0, row1, K);
        case akd::kQtQ6_K: return gemv_cols_k<FormatQ6K>(W, acts, y, nc, row0, row1, K);
        case akd::kQtIQ4_XS: return gemv_cols_iq4_xs(W, xq, xd, y, nc, row0, row1, K);
        case akd::kQtQ8_0: return gemv_cols_q8_0(W, xq, xd, y, nc, row0, row1, K);
        default: break;
    }
}

}  // namespace hyperburn::cpu::avx2
