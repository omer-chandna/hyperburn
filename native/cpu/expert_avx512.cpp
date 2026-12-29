// The expert kernels for AVX-512 (F, BW, DQ, VL) with VNNI. expert_kernels.h says what the bits depend on; the 16
// accumulator lanes are the lanes of one zmm register (two for Q8_0's 32).
//
// vpdpbusd multiplies unsigned by signed bytes and sums 4 products into 32 bits without saturating. Weights are its
// unsigned operand. Q6_K, Q8_0 and IQ4_XS weights are signed: they get a bias of 32, 128 and 128, and bias * (sum of
// the call's activations) is taken off the 32-bit sum, which is exact.
//
// Everything here has internal linkage and tables are loaded from constants inside the functions: a vector constant at
// namespace scope would be initialized with AVX-512 code at start-up, on any CPU.

// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "cpu/expert_kernels.h"

#include <immintrin.h>

#include "core/expert_act.h"
#include "cuda/qtypes.h"

namespace hyperburn::cpu::avx512 {
namespace {

// Bytes of weights fetched ahead of the ones being multiplied; the hardware prefetcher stops at every 4 KiB page.
constexpr int kPrefetchBytes = 1024;

template <int Bytes>
inline void prefetch(const uint8_t* p, int ahead = kPrefetchBytes) {
    const char* from = reinterpret_cast<const char*>(p) + ahead;
    for (int o = 0; o < Bytes; o += 64) _mm_prefetch(from + o, _MM_HINT_T0);
}

inline __m512i load(const int8_t* p) { return _mm512_load_si512(p); }
inline __m512i load(const int32_t* p) { return _mm512_load_si512(p); }

inline __m512i low_nibbles(__m512i q) { return _mm512_and_si512(q, _mm512_set1_epi8(15)); }
inline __m512i high_nibbles(__m512i q) { return low_nibbles(_mm512_srli_epi16(q, 4)); }

// Lane 0 of the xor reduction over 16 lanes.
inline float xor_reduce(__m512 v) {
    v = _mm512_add_ps(v, _mm512_shuffle_f32x4(v, v, 0x4E));
    v = _mm512_add_ps(v, _mm512_shuffle_f32x4(v, v, 0xB1));
    v = _mm512_add_ps(v, _mm512_shuffle_ps(v, v, 0x4E));
    v = _mm512_add_ps(v, _mm512_shuffle_ps(v, v, 0xB1));
    return _mm512_cvtss_f32(v);
}

// The same for four registers at once. The first two steps leave a quarter of the lanes to add, so that all four fit
// into one register.
inline __m128 xor_reduce(__m512 v0, __m512 v1, __m512 v2, __m512 v3) {
    const __m512 v01 = _mm512_add_ps(_mm512_shuffle_f32x4(v0, v1, 0x44), _mm512_shuffle_f32x4(v0, v1, 0xEE));
    const __m512 v23 = _mm512_add_ps(_mm512_shuffle_f32x4(v2, v3, 0x44), _mm512_shuffle_f32x4(v2, v3, 0xEE));
    __m512 v = _mm512_add_ps(_mm512_shuffle_f32x4(v01, v23, 0x88), _mm512_shuffle_f32x4(v01, v23, 0xDD));
    v = _mm512_add_ps(v, _mm512_shuffle_ps(v, v, 0x4E));
    v = _mm512_add_ps(v, _mm512_shuffle_ps(v, v, 0xB1));
    const __m512i firsts = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    return _mm512_castps512_ps128(_mm512_permutexvar_ps(firsts, v));
}

// ---- The K-quants
//
// A step takes two super-blocks, whose calls fill the 16 lanes: calls 2t of the first go to lane t and of the second to
// lane 8 + t, then calls 2t + 1 likewise. The weights are put at the lanes of their calls (as the activations are in
// ActBlock) before the nibbles are split, so every column gets its calls' sums from dpbusd alone.

// Format::step(blk, acts, b, nc, acc) adds two super-blocks at blk to the accumulators acc[c] of all columns; b counts
// the steps of a row. Rows are computed one after the other, in the order of the memory, whatever nc is: orders that
// keep the activations of many columns in the L1 cache were slower at 2 to 8 columns and gained little at 16.
template <class Format>
void gemv_cols_k(const uint8_t* W, const ActBlock* const* acts, float* const* y, int nc, int row0, int row1, int K) {
    constexpr int kStep = 2 * Format::kBytes;
    constexpr int kRows = 4;  // that share an xor_reduce
    const int blocks = K / 256;
    const uint8_t* blk = W + static_cast<size_t>(row0) * blocks * Format::kBytes;
    prefetch<kPrefetchBytes>(blk, 0);  // the start, which no step fetches ahead of its use
    for (int r = row0; r < row1; r += kRows) {
        const int rows = row1 - r < kRows ? row1 - r : kRows;
        __m512 acc[kRows][kMaxGemvCols];
        for (int i = 0; i < rows; ++i) {
            for (int c = 0; c < nc; ++c) acc[i][c] = _mm512_setzero_ps();
            for (int b = 0; b < blocks / 2; ++b, blk += kStep) {
                prefetch<2 * Format::kBytes>(blk);
                Format::step(blk, acts, b, nc, acc[i]);
            }
            if (blocks % 2 != 0) {  // zeros after the last super-block leave lanes 8 to 15 as they are
                uint8_t last[kStep] = {};
                std::memcpy(last, blk, Format::kBytes);
                Format::step(last, acts, blocks / 2, nc, acc[i]);
                blk += Format::kBytes;
            }
        }
        for (int c = 0; c < nc; ++c) {
            if (rows == kRows) {
                _mm_storeu_ps(y[c] + r, xor_reduce(acc[0][c], acc[1][c], acc[2][c], acc[3][c]));
            } else {
                for (int i = 0; i < rows; ++i) y[c][r + i] = xor_reduce(acc[i][c]);
            }
        }
    }
}

// 4 bytes of packed weights for each lane.
struct InLanes {
    __m512i first, last;  // for calls 2t, for calls 2t + 1
};

// From the 128 bytes (a0, b0) of a step's first super-block and (a1, b1) of its second. index: which of a super-block's
// 32 ints its 8 lanes get for calls 2t, then which for calls 2t + 1.
inline InLanes in_lanes(__m512i a0, __m512i b0, __m512i a1, __m512i b1, __m512i index) {
    const __m512i p0 = _mm512_permutex2var_epi32(a0, index, b0), p1 = _mm512_permutex2var_epi32(a1, index, b1);
    return {_mm512_shuffle_i64x2(p0, p1, 0x44), _mm512_shuffle_i64x2(p0, p1, 0xEE)};
}

// The sums of 8 products per lane, w0 with x[0] and w1 with x[1], as the floats kBiasedZeroFloat + sum. bias:
// kBiasedZero, less what the weights are too large by.
inline __m512 biased_dots(__m512i bias, __m512i w0, __m512i w1, const int8_t (*x)[64]) {
    return _mm512_castsi512_ps(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(bias, w0, load(x[0])), w1, load(x[1])));
}

// ---- Q4_K, Q5_K

// w plus 16 where qh has one of `bits`.
inline __m512i add_fifth_bits(__m512i w, __m512i qh, __m512i bits) {
    return _mm512_mask_add_epi8(w, _mm512_test_epi8_mask(qh, bits), w, _mm512_set1_epi8(16));
}

// A step's scales or mins as floats; index: the byte of each lane.
inline __m512 factors_k4(__m128i bytes, __m128i index) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_shuffle_epi8(bytes, index)));
}

template <bool Q5>
struct FormatQ45K {
    static constexpr int kBytes = Q5 ? 176 : 144;

    static inline void step(const uint8_t* blk, const ActBlock* const* acts, int b, int nc, __m512* acc) {
        const uint8_t* q = blk + (Q5 ? 48 : 16);
        const __m512i a0 = _mm512_loadu_si512(q), b0 = _mm512_loadu_si512(q + 64);
        const __m512i a1 = _mm512_loadu_si512(q + kBytes), b1 = _mm512_loadu_si512(q + kBytes + 64);
        // Call 4j + k is ints k and k + 4 of the 32-byte group j.
        const __m512i index = _mm512_setr_epi32(0, 2, 8, 10, 16, 18, 24, 26, 1, 3, 9, 11, 17, 19, 25, 27);
        const InLanes q0 = in_lanes(a0, b0, a1, b1, index);
        const InLanes q1 = in_lanes(a0, b0, a1, b1, _mm512_add_epi32(index, _mm512_set1_epi32(4)));
        __m512i even00 = low_nibbles(q0.first), even01 = low_nibbles(q1.first);
        __m512i even10 = low_nibbles(q0.last), even11 = low_nibbles(q1.last);
        __m512i odd00 = high_nibbles(q0.first), odd01 = high_nibbles(q1.first);
        __m512i odd10 = high_nibbles(q0.last), odd11 = high_nibbles(q1.last);
        if constexpr (Q5) {
            // Bits 2j and 2j + 1 of the 32 bytes at 16 belong to group j's low and high nibbles.
            const __m512i qh = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16))),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + kBytes + 16)), 1);
            const __m512i h = _mm512_setr_epi32(0, 2, 0, 2, 0, 2, 0, 2, 8, 10, 8, 10, 8, 10, 8, 10);
            const auto part = [&](int at) {
                return _mm512_permutexvar_epi32(_mm512_add_epi32(h, _mm512_set1_epi32(at)), qh);
            };
            const __m512i h00 = part(0), h10 = part(1), h01 = part(4), h11 = part(5);
            const __m512i even = _mm512_setr_epi32(0x01010101, 0x01010101, 0x04040404, 0x04040404, 0x10101010,
                                                   0x10101010, 0x40404040, 0x40404040, 0x01010101, 0x01010101,
                                                   0x04040404, 0x04040404, 0x10101010, 0x10101010, 0x40404040,
                                                   0x40404040);
            const __m512i odd = _mm512_add_epi8(even, even);
            even00 = add_fifth_bits(even00, h00, even);
            even01 = add_fifth_bits(even01, h01, even);
            even10 = add_fifth_bits(even10, h10, even);
            even11 = add_fifth_bits(even11, h11, even);
            odd00 = add_fifth_bits(odd00, h00, odd);
            odd01 = add_fifth_bits(odd01, h01, odd);
            odd10 = add_fifth_bits(odd10, h10, odd);
            odd11 = add_fifth_bits(odd11, h11, odd);
        }

        const ScalesK4 k0 = unpack_scales_k4(blk + 4), k1 = unpack_scales_k4(blk + kBytes + 4);
        const __m128i scales = _mm_set_epi64x(static_cast<long long>(k1.scale), static_cast<long long>(k0.scale));
        const __m128i mins = _mm_set_epi64x(static_cast<long long>(k1.min), static_cast<long long>(k0.min));
        const __m128i to_even = _mm_setr_epi8(0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14);
        const __m128i to_odd = _mm_setr_epi8(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15);
        const __m512 scale_even = factors_k4(scales, to_even), scale_odd = factors_k4(scales, to_odd);
        const __m512 min_even = factors_k4(mins, to_even), min_odd = factors_k4(mins, to_odd);
        const __m512 zero_even = _mm512_mul_ps(scale_even, _mm512_set1_ps(kBiasedZeroFloat));
        const __m512 zero_odd = _mm512_mul_ps(scale_odd, _mm512_set1_ps(kBiasedZeroFloat));
        // A broadcast, not a cast: MSVC casts through memory, and the load would wait for the store.
        const __m512 d_dmin = _mm512_broadcast_f32x4(_mm_cvtph_ps(_mm_setr_epi32(
            static_cast<int>(load_u32(blk)), static_cast<int>(load_u32(blk + kBytes)), 0, 0)));
        const __m512i blocks = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2);
        const __m512 d = _mm512_permutexvar_ps(blocks, d_dmin);
        const __m512 dmin = _mm512_permutexvar_ps(_mm512_add_epi32(blocks, _mm512_set1_epi32(1)), d_dmin);

        const __m512i bias = _mm512_set1_epi32(kBiasedZero);
        const __m512 none = _mm512_setzero_ps();
        for (int c = 0; c < nc; ++c) {
            const ActBlock& a = acts[c][b];
            const __m512 d_even = _mm512_load_ps(a.d_k4[0]), d_odd = _mm512_load_ps(a.d_k4[1]);
            // The value of a call per lane. A dot times its scale and a sum times its min are exact, however computed;
            // the other operations round.
            const auto call = [&](__m512 dots_even, __m512 dots_odd, const float* sum_even, const float* sum_odd) {
                __m512 sum_d = _mm512_fmadd_ps(d_even, _mm512_fmsub_ps(dots_even, scale_even, zero_even), none);
                sum_d = _mm512_fmadd_ps(d_odd, _mm512_fmsub_ps(dots_odd, scale_odd, zero_odd), sum_d);
                __m512 sum_m = _mm512_fmadd_ps(d_even, _mm512_mul_ps(min_even, _mm512_load_ps(sum_even)), none);
                sum_m = _mm512_fmadd_ps(d_odd, _mm512_mul_ps(min_odd, _mm512_load_ps(sum_odd)), sum_m);
                return _mm512_fmsub_ps(sum_d, d, _mm512_mul_ps(sum_m, dmin));
            };
            const __m512 c0 = call(biased_dots(bias, even00, even01, a.x_k4[0][0]),
                                   biased_dots(bias, odd00, odd01, a.x_k4[1][0]), a.sum_k4[0][0], a.sum_k4[1][0]);
            const __m512 c1 = call(biased_dots(bias, even10, even11, a.x_k4[0][1]),
                                   biased_dots(bias, odd10, odd11, a.x_k4[1][1]), a.sum_k4[0][1], a.sum_k4[1][1]);
            acc[c] = _mm512_add_ps(_mm512_add_ps(acc[c], c0), c1);
        }
    }
};

// ---- Q6_K

struct FormatQ6K {
    static constexpr int kBytes = 210;

    // The scales of a step's lanes as floats; index: the byte of each lane.
    static inline __m512 factors(__m256i bytes, __m256i index) {
        const __m256i at = _mm256_shuffle_epi8(bytes, index);
        // Each block's bytes came to the low half of its 128 bits.
        return _mm512_cvtepi32_ps(
            _mm512_cvtepi8_epi32(_mm_unpacklo_epi64(_mm256_castsi256_si128(at), _mm256_extracti128_si256(at, 1))));
    }

    static inline void step(const uint8_t* blk, const ActBlock* const* acts, int b, int nc, __m512* acc) {
        // The low 4 bits. Call 8h + m is ints 2m and 2m + 1 of the 64 bytes at 64h.
        const __m512i a0 = _mm512_loadu_si512(blk), b0 = _mm512_loadu_si512(blk + 64);
        const __m512i a1 = _mm512_loadu_si512(blk + kBytes), b1 = _mm512_loadu_si512(blk + kBytes + 64);
        const __m512i index = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 2, 6, 10, 14, 18, 22, 26, 30);
        const InLanes q0 = in_lanes(a0, b0, a1, b1, index);
        const InLanes q1 = in_lanes(a0, b0, a1, b1, _mm512_add_epi32(index, _mm512_set1_epi32(1)));
        // The top 2 bits come from the 32 bytes at 128 + 32h: for the first 8 ints of a half from bit 0 (low nibbles)
        // and 4 (high) up, for the rest from bit 2 and 6 up.
        const __m512i h0 = _mm512_loadu_si512(blk + 128), h1 = _mm512_loadu_si512(blk + kBytes + 128);
        const __m512i index_h = _mm512_setr_epi32(0, 4, 0, 4, 8, 12, 8, 12, 16, 20, 16, 20, 24, 28, 24, 28);
        const __m512i shift = _mm512_setr_epi32(0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2);
        const auto top = [&](int at) {
            const __m512i i = _mm512_add_epi32(index_h, _mm512_set1_epi32(at));
            return _mm512_srlv_epi32(_mm512_permutex2var_epi32(h0, i, h1), shift);
        };
        const __m512i top00 = top(0), top01 = top(1), top10 = top(2), top11 = top(3);
        const __m512i bits_4_5 = _mm512_set1_epi8(0x30);
        const auto low = [&](__m512i q, __m512i h) {
            return _mm512_or_si512(low_nibbles(q), _mm512_and_si512(_mm512_slli_epi16(h, 4), bits_4_5));
        };
        const auto high = [&](__m512i q, __m512i h) {
            return _mm512_or_si512(high_nibbles(q), _mm512_and_si512(h, bits_4_5));
        };
        const __m512i low00 = low(q0.first, top00), low01 = low(q1.first, top01);
        const __m512i low10 = low(q0.last, top10), low11 = low(q1.last, top11);
        const __m512i high00 = high(q0.first, top00), high01 = high(q1.first, top01);
        const __m512i high10 = high(q0.last, top10), high11 = high(q1.last, top11);

        const __m256i scales =
            _mm256_set_m128i(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + kBytes + 192)),
                             _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192)));
        const __m256i to_low = _mm256_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 8,
                                                9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m256i to_high = _mm256_add_epi8(to_low, _mm256_set1_epi8(4));
        const __m512 scale_low = factors(scales, to_low), scale_high = factors(scales, to_high);
        const __m512 zero_low = _mm512_mul_ps(scale_low, _mm512_set1_ps(kBiasedZeroFloat));
        const __m512 zero_high = _mm512_mul_ps(scale_high, _mm512_set1_ps(kBiasedZeroFloat));
        const uint32_t two_d = load_u16(blk + 208) | static_cast<uint32_t>(load_u16(blk + kBytes + 208)) << 16;
        const __m512 d_blocks =
            _mm512_broadcast_f32x4(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(two_d))));  // as for Q4_K
        const __m512 d =
            _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1), d_blocks);

        const __m512 none = _mm512_setzero_ps();
        for (int c = 0; c < nc; ++c) {
            const ActBlock& a = acts[c][b];
            const __m512 d_low = _mm512_load_ps(a.d_k6[0]), d_high = _mm512_load_ps(a.d_k6[1]);
            const auto call = [&](__m512 dots_low, __m512 dots_high) {
                const __m512 sum = _mm512_fmadd_ps(d_low, _mm512_fmsub_ps(dots_low, scale_low, zero_low), none);
                return _mm512_fmadd_ps(d_high, _mm512_fmsub_ps(dots_high, scale_high, zero_high), sum);
            };
            const __m512 c0 = call(biased_dots(load(a.bias_k6[0][0]), low00, low01, a.x_k6[0][0]),
                                   biased_dots(load(a.bias_k6[1][0]), high00, high01, a.x_k6[1][0]));
            const __m512 c1 = call(biased_dots(load(a.bias_k6[0][1]), low10, low11, a.x_k6[0][1]),
                                   biased_dots(load(a.bias_k6[1][1]), high10, high11, a.x_k6[1][1]));
            acc[c] = _mm512_fmadd_ps(d, c1, _mm512_fmadd_ps(d, c0, acc[c]));
        }
    }
};

// ---- IQ4_XS

// Multi-column IQ4_XS: unpacks each super-block's 256 weights, 6-bit scales and fp16 d once for all nc columns.
// Bit-identical to running gemv_iq4_xs per column: even super-blocks accumulate into lanes 0..7, odd into lanes 8..15.
void gemv_cols_iq4_xs(const uint8_t* W, const ActBlock* const* acts, const float* const* xd, float* const* y, int nc,
                      int row0, int row1, int K) {
    constexpr int kBytes = 136;
    constexpr int kRows = 4;
    const int blocks = K / 256;
    const __m128i values = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4Values)),
                                         _mm_set1_epi8(static_cast<char>(0x80)));
    const __m512i table = _mm512_broadcast_i32x4(values);
    const __m512i in_order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i sh_lo = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i sh_hi = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m15 = _mm256_set1_epi32(15);
    const __m256i m3 = _mm256_set1_epi32(3);
    const __m256i c32 = _mm256_set1_epi32(32);
    const __m512i zero = _mm512_setzero_si512();

    const uint8_t* blk = W + static_cast<size_t>(row0) * blocks * kBytes;
    prefetch<kPrefetchBytes>(blk, 0);
    for (int r = row0; r < row1; r += kRows) {
        const int rows = row1 - r < kRows ? row1 - r : kRows;
        __m512 acc[kRows][kMaxGemvCols];
        for (int i = 0; i < rows; ++i) {
            for (int c = 0; c < nc; ++c) acc[i][c] = _mm512_setzero_ps();
            for (int b = 0; b < blocks; ++b, blk += kBytes) {
                prefetch<kBytes>(blk);
                const __m512i q0 = _mm512_loadu_si512(blk + 8);
                const __m512i w0_lo = _mm512_shuffle_epi8(table, low_nibbles(q0));
                const __m512i w0_hi = _mm512_shuffle_epi8(table, high_nibbles(q0));
                const __m512i q1 = _mm512_loadu_si512(blk + 72);
                const __m512i w1_lo = _mm512_shuffle_epi8(table, low_nibbles(q1));
                const __m512i w1_hi = _mm512_shuffle_epi8(table, high_nibbles(q1));
                const __m256i low = _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(load_u32(blk + 4))), sh_lo), m15);
                const __m256i high =
                    _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(load_u16(blk + 2)), sh_hi), m3);
                const __m256i scale = _mm256_sub_epi32(_mm256_or_si256(low, _mm256_slli_epi32(high, 4)), c32);
                const __m256 d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(load_u16(blk))));
                const int ab = b >> 1;
                const int odd = b & 1;
                const int off_x = 256 * odd;
                const int off_s = 8 * odd;
                const int off_d = 8 * b;
                const __mmask16 mask = odd ? __mmask16{0xFF00} : __mmask16{0x00FF};
                for (int c = 0; c < nc; ++c) {
                    const int8_t* x = acts[c][ab].x_iq4 + off_x;
                    const int32_t* sum32 = acts[c][ab].sum32 + off_s;
                    const __m512i s0 =
                        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w0_lo, load(x)), w0_hi, load(x + 64));
                    const __m512i s1 =
                        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w1_lo, load(x + 128)), w1_hi, load(x + 192));
                    __m512i t = _mm512_add_epi32(_mm512_unpacklo_epi32(s0, s1), _mm512_unpackhi_epi32(s0, s1));
                    t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
                    const __m256i biased = _mm512_castsi512_si256(_mm512_permutexvar_epi32(in_order, t));
                    const __m256i bias =
                        _mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(sum32)), 7);
                    const __m256i sums = _mm256_mullo_epi32(_mm256_sub_epi32(biased, bias), scale);
                    const __m256 factors = _mm256_mul_ps(d, _mm256_loadu_ps(xd[c] + off_d));
                    const __m512 f512 = _mm512_broadcast_f32x8(factors);
                    const __m512 s512 = _mm512_cvtepi32_ps(_mm512_broadcast_i32x8(sums));
                    acc[i][c] = _mm512_mask3_fmadd_ps(f512, s512, acc[i][c], mask);
                }
            }
        }
        for (int c = 0; c < nc; ++c) {
            if (rows == kRows) {
                _mm_storeu_ps(y[c] + r, xor_reduce(acc[0][c], acc[1][c], acc[2][c], acc[3][c]));
            } else {
                for (int i = 0; i < rows; ++i) y[c][r + i] = xor_reduce(acc[i][c]);
            }
        }
    }
}

// ---- Q8_0

// Blocks b and b + 1 plus 128, as unsigned bytes.
inline __m512i weights_q8_0(const uint8_t* blk) {
    const __m512i w = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 34 + 2)), 1);
    return _mm512_xor_si512(w, _mm512_set1_epi8(static_cast<char>(0x80)));
}

// The sums of neighbours: a0 + a1, a2 + a3, ..., b0 + b1, ...
inline __m512i add_pairs(__m512i a, __m512i b) {
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
    return _mm512_add_epi32(_mm512_permutex2var_epi32(a, even, b), _mm512_permutex2var_epi32(a, odd, b));
}

// Multi-column Q8_0: unpacks 8 blocks (256 weights + 8 fp16 scales) once for all nc columns.
void gemv_cols_q8_0(const uint8_t* W, const ActBlock* const* acts, const int8_t* const* xq, const float* const* xd,
                    float* const* y, int nc, int row0, int row1, int K) {
    constexpr int kBytes = 8 * 34;
    constexpr int kRows = 4;
    const int steps = K / 256;
    const __m512i blocks_0_3 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i blocks_4_7 = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m512i zero = _mm512_setzero_si512();
    const uint8_t* blk = W + static_cast<size_t>(row0) * steps * kBytes;
    prefetch<kPrefetchBytes>(blk, 0);
    for (int r = row0; r < row1; r += kRows) {
        const int rows = row1 - r < kRows ? row1 - r : kRows;
        __m512 acc[kRows][kMaxGemvCols];
        for (int i = 0; i < rows; ++i) {
            __m512 a0_col[kMaxGemvCols], a1_col[kMaxGemvCols];
            for (int c = 0; c < nc; ++c) {
                a0_col[c] = _mm512_setzero_ps();
                a1_col[c] = _mm512_setzero_ps();
            }
            for (int b = 0; b < steps; ++b, blk += kBytes) {
                prefetch<kBytes>(blk);
                const __m512i w0 = weights_q8_0(blk);
                const __m512i w1 = weights_q8_0(blk + 68);
                const __m512i w2 = weights_q8_0(blk + 136);
                const __m512i w3 = weights_q8_0(blk + 204);
                const auto half = [blk](int k) { return static_cast<short>(load_u16(blk + 34 * k)); };
                const __m256 dw = _mm256_cvtph_ps(
                    _mm_setr_epi16(half(0), half(1), half(2), half(3), half(4), half(5), half(6), half(7)));
                const int ab = b >> 1;
                const int off_s = 32 * (b & 1);
                for (int c = 0; c < nc; ++c) {
                    const __m512 d = _mm512_castps256_ps512(_mm256_mul_ps(dw, _mm256_loadu_ps(xd[c] + 8 * b)));
                    const int8_t* x = xq[c] + 256 * b;
                    const int32_t* sum8 = acts[c][ab].sum8 + off_s;
                    const __m512i p0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(x));
                    const __m512i p1 = _mm512_dpbusd_epi32(zero, w1, _mm512_loadu_si512(x + 64));
                    const __m512 s0 =
                        _mm512_cvtepi32_ps(_mm512_sub_epi32(add_pairs(p0, p1), _mm512_slli_epi32(load(sum8), 7)));
                    const __m512i p2 = _mm512_dpbusd_epi32(zero, w2, _mm512_loadu_si512(x + 128));
                    const __m512i p3 = _mm512_dpbusd_epi32(zero, w3, _mm512_loadu_si512(x + 192));
                    const __m512 s1 =
                        _mm512_cvtepi32_ps(_mm512_sub_epi32(add_pairs(p2, p3), _mm512_slli_epi32(load(sum8 + 16), 7)));
                    a0_col[c] = _mm512_fmadd_ps(_mm512_permutexvar_ps(blocks_0_3, d), s0, a0_col[c]);
                    a1_col[c] = _mm512_fmadd_ps(_mm512_permutexvar_ps(blocks_4_7, d), s1, a1_col[c]);
                }
            }
            for (int c = 0; c < nc; ++c) acc[i][c] = _mm512_add_ps(a0_col[c], a1_col[c]);
        }
        for (int c = 0; c < nc; ++c) {
            if (rows == kRows) {
                _mm_storeu_ps(y[c] + r, xor_reduce(acc[0][c], acc[1][c], acc[2][c], acc[3][c]));
            } else {
                for (int i = 0; i < rows; ++i) y[c][r + i] = xor_reduce(acc[i][c]);
            }
        }
    }
}

// ---- The activation

// core/expert_act.h, step for step, on 16 values. The sign of a flushed zero is dropped, as no later step reads it.

inline __m512 flush(__m512 x) {
    const __mmask16 keep = _mm512_cmp_ps_mask(_mm512_abs_ps(x), _mm512_set1_ps(expert::kMinNormal), _CMP_GT_OQ);
    return _mm512_maskz_mov_ps(keep, x);
}

inline __m512 swiglu(__m512 gate, __m512 up) {
    const auto k = [](float v) { return _mm512_set1_ps(v); };
    const __m512 c = _mm512_max_ps(gate, k(-expert::kExpMax));
    const __m512 y = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_min_ps(c, k(expert::kExpMax)));
    const __m512 t = _mm512_fmadd_ps(y, k(expert::kInvLn2), k(expert::kRoundInt));
    const __m512 n = _mm512_sub_ps(t, k(expert::kRoundInt));
    const __m512 r = _mm512_fnmadd_ps(n, k(expert::kLn2Lo), _mm512_fnmadd_ps(n, k(expert::kLn2Hi), y));
    __m512 p = _mm512_fmadd_ps(k(expert::kExp6), r, k(expert::kExp5));
    p = _mm512_fmadd_ps(p, r, k(expert::kExp4));
    p = _mm512_fmadd_ps(p, r, k(expert::kExp3));
    p = _mm512_fmadd_ps(p, r, k(expert::kExp2));
    p = _mm512_fmadd_ps(p, r, k(1.0f));
    p = _mm512_fmadd_ps(p, r, k(1.0f));
    // t's low bits hold n; the shift drops the rest of it.
    const __m512i exponent = _mm512_add_epi32(_mm512_castps_si512(t), _mm512_set1_epi32(127));
    const __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(exponent, 23));
    const __m512 silu = flush(_mm512_div_ps(c, _mm512_add_ps(k(1.0f), _mm512_mul_ps(p, pow2))));
    return flush(_mm512_mul_ps(flush(up), silu));
}

inline __m128i quantize(__m512 v, __m512 d) {
    const __m512 x = _mm512_div_ps(v, d);
    const __m512 sign = _mm512_and_ps(x, _mm512_set1_ps(-0.0f));
    const __m512 y = _mm512_add_ps(x, _mm512_or_ps(sign, _mm512_set1_ps(expert::kBelowHalf)));
    return _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(y));
}

}  // namespace

void expert_swiglu_quant(const float* gate, const float* up, int8_t* q, float* d, int n) {
    for (int b = 0; b < n / 32; ++b, gate += 32, up += 32, q += 32) {
        const __m512 v0 = swiglu(_mm512_loadu_ps(gate), _mm512_loadu_ps(up));
        const __m512 v1 = swiglu(_mm512_loadu_ps(gate + 16), _mm512_loadu_ps(up + 16));
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
        const float scale = expert::expert_quant_scale(amax);
        d[b] = expert::expert_round_fp16(scale);
        __m128i* out = reinterpret_cast<__m128i*>(q);
        // All 0 for a scale of 0, and for an infinite one, where a quotient is 0 or NaN. d[b] does not tell: it is
        // infinite from 65,520 up, where the quotients are still ordinary numbers.
        if (!(scale > 0.0f && scale <= expert::kMaxFloat)) {
            _mm_storeu_si128(out, _mm_setzero_si128());
            _mm_storeu_si128(out + 1, _mm_setzero_si128());
            continue;
        }
        _mm_storeu_si128(out, quantize(v0, _mm512_set1_ps(scale)));
        _mm_storeu_si128(out + 1, quantize(v1, _mm512_set1_ps(scale)));
    }
}

void gemv_cols(int code, const uint8_t* W, const ActBlock* const* acts, const int8_t* const* xq,
               const float* const* xd, float* const* y, int nc, int row0, int row1, int K) {
    switch (code) {
        case akd::kQtQ4_K: return gemv_cols_k<FormatQ45K<false>>(W, acts, y, nc, row0, row1, K);
        case akd::kQtQ5_K: return gemv_cols_k<FormatQ45K<true>>(W, acts, y, nc, row0, row1, K);
        case akd::kQtQ6_K: return gemv_cols_k<FormatQ6K>(W, acts, y, nc, row0, row1, K);
        case akd::kQtIQ4_XS: return gemv_cols_iq4_xs(W, acts, xd, y, nc, row0, row1, K);
        case akd::kQtQ8_0: return gemv_cols_q8_0(W, acts, xq, xd, y, nc, row0, row1, K);
        default: break;
    }
}

}  // namespace hyperburn::cpu::avx512
