// The portable version of the expert kernels, and prepare_acts. expert_kernels.h says what the bits depend on.
//
// Unlike the reference, which mirrors llama.cpp call by call, this decodes a whole super-block to integers and sums all
// its products in groups of 4 values (one dp4a); the calls then pick their groups.

// The bits are defined operation by operation. An older MSVC contracts a * b + c into an FMA under /fp:precise.
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "cpu/expert_kernels.h"

#include <algorithm>
#include <cmath>

#include "cuda/qtypes.h"

namespace hyperburn::cpu {

void prepare_acts(const int8_t* xq, const float* xd, int K, ActBlock* out) {
    const int blocks = K / 256;
    if (blocks % 2 != 0) {
        ActBlock& last = out[blocks / 2];
        std::memset(&last, 0, sizeof last);
        for (auto& nibbles : last.bias_k6) {
            for (auto& call : nibbles) std::fill(call, call + 16, kBiasedZero);
        }
    }
    for (int b = 0; b < blocks; ++b, xq += 256, xd += 8) {
        ActBlock& a = out[b / 2];
        const int half = b % 2;
        int32_t sum4[64];
        for (int i = 0; i < 64; ++i) sum4[i] = xq[4 * i] + xq[4 * i + 1] + xq[4 * i + 2] + xq[4 * i + 3];
        for (int i = 0; i < 32; ++i) a.sum8[32 * half + i] = sum4[2 * i] + sum4[2 * i + 1];
        for (int t = 0; t < 8; ++t) {
            a.sum32[8 * half + t] = sum4[8 * t] + sum4[8 * t + 1] + sum4[8 * t + 2] + sum4[8 * t + 3] +
                                    sum4[8 * t + 4] + sum4[8 * t + 5] + sum4[8 * t + 6] + sum4[8 * t + 7];
            int8_t* iq4 = a.x_iq4 + 256 * half + 128 * (t / 4) + 16 * (t % 4);
            std::memcpy(iq4, xq + 32 * t, 16);
            std::memcpy(iq4 + 64, xq + 32 * t + 16, 16);
        }
        const auto copy4 = [xq](int8_t* to, int group) { std::memcpy(to, xq + 4 * group, 4); };
        for (int nibbles = 0; nibbles < 2; ++nibbles) {
            for (int t = 0; t < 8; ++t) {
                const int lane = 8 * half + t;
                a.d_k4[nibbles][lane] = xd[2 * (t / 2) + nibbles];
                a.d_k6[nibbles][lane] = xd[4 * (t / 4) + (t % 4) / 2 + 2 * nibbles];
                for (int call = 0; call < 2; ++call) {
                    // The first of the call's two groups of 4 values. The second is 4 groups on for Q4_K and Q5_K, and
                    // the next one for Q6_K.
                    const int k4 = 16 * (t / 2) + 8 * nibbles + 2 * (t % 2) + call;
                    const int k6 = 32 * (t / 4) + 16 * nibbles + 4 * (t % 4) + 2 * call;
                    copy4(a.x_k4[nibbles][call][0] + 4 * lane, k4);
                    copy4(a.x_k4[nibbles][call][1] + 4 * lane, k4 + 4);
                    copy4(a.x_k6[nibbles][call][0] + 4 * lane, k6);
                    copy4(a.x_k6[nibbles][call][1] + 4 * lane, k6 + 1);
                    a.sum_k4[nibbles][call][lane] = static_cast<float>(sum4[k4] + sum4[k4 + 4]);
                    a.bias_k6[nibbles][call][lane] = kBiasedZero - 32 * (sum4[k6] + sum4[k6 + 1]);
                }
            }
        }
    }
}

namespace scalar {
namespace {

float fp16(const uint8_t* p) {
    const uint32_t h = load_u16(p);
    const uint32_t exponent = (h >> 10) & 31, mantissa = h & 1023;
    float v;
    if (exponent == 0) {
        v = static_cast<float>(mantissa) * (1.0f / 16777216.0f);  // subnormal: units of 2^-24, exact
    } else {
        const uint32_t bits = ((exponent == 31 ? 255 : exponent + 112) << 23) | (mantissa << 13);
        std::memcpy(&v, &bits, 4);
    }
    return h >> 15 ? -v : v;
}

// The weights of a super-block (eight blocks for Q8_0) as integers, in the order of the values.
void decode_q8_0(const uint8_t* blk, int8_t w[256]) {
    for (int b = 0; b < 8; ++b) std::memcpy(w + 32 * b, blk + 34 * b + 2, 32);
}

template <bool Q5>
void decode_q45_k(const uint8_t* blk, int8_t w[256]) {
    const uint8_t* qs = blk + (Q5 ? 48 : 16);
    for (int j = 0; j < 4; ++j) {
        for (int e = 0; e < 32; ++e) {
            const int high = Q5 ? blk[16 + e] >> (2 * j) : 0;
            w[64 * j + e] = static_cast<int8_t>((qs[32 * j + e] & 15) | ((high & 1) << 4));
            w[64 * j + 32 + e] = static_cast<int8_t>((qs[32 * j + e] >> 4) | ((high & 2) << 3));
        }
    }
}

void decode_q6_k(const uint8_t* blk, int8_t w[256]) {
    for (int h = 0; h < 2; ++h) {
        for (int g = 0; g < 2; ++g) {
            for (int e = 0; e < 32; ++e) {
                const int low = blk[64 * h + 32 * g + e];
                const int high = blk[128 + 32 * h + e] >> (2 * g);
                w[128 * h + 32 * g + e] = static_cast<int8_t>(((low & 15) | ((high & 3) << 4)) - 32);
                w[128 * h + 32 * g + 64 + e] = static_cast<int8_t>(((low >> 4) | (high & 0x30)) - 32);
            }
        }
    }
}

void decode_iq4_xs(const uint8_t* blk, int8_t w[256]) {
    for (int t = 0; t < 8; ++t) {
        for (int e = 0; e < 16; ++e) {
            const uint8_t q = blk[8 + 16 * t + e];
            w[32 * t + e] = kIq4Values[q & 15];
            w[32 * t + 16 + e] = kIq4Values[q >> 4];
        }
    }
}

// g[i] = sum of w * x over values 4i .. 4i + 3.
void dot_groups(const int8_t w[256], const int8_t* x, int g[64]) {
    for (int i = 0; i < 64; ++i) {
        g[i] = w[4 * i] * x[4 * i] + w[4 * i + 1] * x[4 * i + 1] + w[4 * i + 2] * x[4 * i + 2] +
               w[4 * i + 3] * x[4 * i + 3];
    }
}

// The calls of one super-block, each folded into its lane of p. g: the super-block's dot_groups; d8: its 8 scales.
void add_q8_0(const uint8_t* blk, const int g[64], const float* d8, float* p) {
    for (int b = 0; b < 8; ++b) {
        const float d = fp16(blk + 34 * b) * d8[b];
        for (int t = 0; t < 4; ++t) {
            const int dot = g[8 * b + 2 * t] + g[8 * b + 2 * t + 1];
            p[4 * b + t] = std::fma(d, static_cast<float>(dot), p[4 * b + t]);
        }
    }
}

// a, half: where the super-block's sums of activations are.
void add_q45_k(const uint8_t* blk, const int g[64], const float* d8, const ActBlock& a, int half, float* p) {
    const ScalesK4 k4 = unpack_scales_k4(blk + 4);
    const auto byte = [](uint64_t bytes, int i) { return static_cast<int>((bytes >> (8 * i)) & 0xff); };
    const float d = fp16(blk), dmin = fp16(blk + 2);
    for (int n = 0; n < 16; ++n) {
        const int s = 2 * (n / 4);  // the even 32-value block
        const int* even = g + 8 * s + n % 4;
        const int* odd = even + 8;
        const int lane = 8 * half + n / 2;
        const int sum_even = static_cast<int>(a.sum_k4[0][n % 2][lane]);
        const int sum_odd = static_cast<int>(a.sum_k4[1][n % 2][lane]);
        float dots = std::fma(d8[s], static_cast<float>((even[0] + even[4]) * byte(k4.scale, s)), 0.0f);
        dots = std::fma(d8[s + 1], static_cast<float>((odd[0] + odd[4]) * byte(k4.scale, s + 1)), dots);
        float mins = std::fma(d8[s], static_cast<float>(sum_even * byte(k4.min, s)), 0.0f);
        mins = std::fma(d8[s + 1], static_cast<float>(sum_odd * byte(k4.min, s + 1)), mins);
        p[n / 2] += std::fma(dots, d, -(mins * dmin));
    }
}

void add_q6_k(const uint8_t* blk, const int g[64], const float* d8, float* p) {
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = fp16(blk + 208);
    for (int n = 0; n < 16; ++n) {
        const int h = n / 8, m = n % 8;
        const int* low = g + 32 * h + 2 * m;
        const int* high = low + 16;
        const int8_t* sc = scales + 8 * h + m / 2;
        const float* dx = d8 + 4 * h + m / 4;
        float dots = std::fma(dx[0], static_cast<float>((low[0] + low[1]) * sc[0]), 0.0f);
        dots = std::fma(dx[2], static_cast<float>((high[0] + high[1]) * sc[4]), dots);
        p[n / 2] = std::fma(d, dots, p[n / 2]);
    }
}

void add_iq4_xs(const uint8_t* blk, const int g[64], const float* d8, float* p) {
    const float d = fp16(blk);
    const int scales_high = load_u16(blk + 2);
    const uint32_t scales_low = load_u32(blk + 4);
    for (int t = 0; t < 8; ++t) {
        int dot = 0;
        for (int i = 0; i < 8; ++i) dot += g[8 * t + i];
        const int scale = static_cast<int>((scales_low >> (4 * t)) & 15) | (((scales_high >> (2 * t)) & 3) << 4);
        p[t] = std::fma(d * d8[t], static_cast<float>(dot * (scale - 32)), p[t]);
    }
}

float xor_reduce(float* p, int lanes) {
    // After the step with offset o, lanes l and l ^ o are equal, so half of them carry on.
    for (int o = lanes / 2; o > 0; o /= 2) {
        for (int l = 0; l < o; ++l) p[l] += p[l + o];
    }
    return p[0];
}

}  // namespace

void gemv_cols(int code, const uint8_t* W, const ActBlock* const* acts, const int8_t* const* xq,
               const float* const* xd, float* const* y, int nc, int row0, int row1, int K) {
    const int blocks = K / 256;
    const size_t block_bytes = akd::qt_bytes(code, 256);
    for (int r = row0; r < row1; ++r) {
        const uint8_t* blk = W + static_cast<size_t>(r) * blocks * block_bytes;
        float p[kMaxGemvCols][32];
        std::fill(p[0], p[0] + 32 * nc, 0.0f);
        for (int b = 0; b < blocks; ++b, blk += block_bytes) {
            int8_t w[256];
            switch (code) {
                case akd::kQtQ8_0: decode_q8_0(blk, w); break;
                case akd::kQtQ4_K: decode_q45_k<false>(blk, w); break;
                case akd::kQtQ5_K: decode_q45_k<true>(blk, w); break;
                case akd::kQtQ6_K: decode_q6_k(blk, w); break;
                case akd::kQtIQ4_XS: decode_iq4_xs(blk, w); break;
                default: return;
            }
            for (int c = 0; c < nc; ++c) {
                const float* d8 = xd[c] + 8 * b;
                float* half = p[c] + 8 * (b % 2);
                int g[64];
                dot_groups(w, xq[c] + 256 * b, g);
                switch (code) {
                    case akd::kQtQ8_0: add_q8_0(blk, g, d8, p[c]); break;
                    case akd::kQtQ6_K: add_q6_k(blk, g, d8, half); break;
                    case akd::kQtIQ4_XS: add_iq4_xs(blk, g, d8, half); break;
                    default: add_q45_k(blk, g, d8, acts[c][b / 2], b % 2, half);
                }
            }
        }
        for (int c = 0; c < nc; ++c) y[c][r] = xor_reduce(p[c], code == akd::kQtQ8_0 ? 32 : 16);
    }
}

}  // namespace scalar
}  // namespace hyperburn::cpu
