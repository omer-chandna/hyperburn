#ifndef HYPERBURN_SAMPLE_MATH_H
#define HYPERBURN_SAMPLE_MATH_H

#include <math.h>
#include <stdint.h>

#include "hyperburn/engine.h"

#ifdef __CUDACC__
#define HYPERBURN_HD __host__ __device__ __forceinline__
#else
#define HYPERBURN_HD inline
#endif

#ifdef __cplusplus
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

namespace hyperburn::sample {

inline bool validate(const hyperburn_sampling* s, const char** msg) {
    if (!s) return true;
    if (std::isnan(s->temperature) || s->temperature < 0.0f) {
        if (msg) *msg = "sampling: temperature must be >= 0 and not NaN";
        return false;
    }
    if (std::isnan(s->top_p) || s->top_p < 0.0f || s->top_p > 1.0f) {
        if (msg) *msg = "sampling: top_p must be in [0, 1]";
        return false;
    }
    if (s->top_k < 0) {
        if (msg) *msg = "sampling: top_k must be >= 0";
        return false;
    }
    return true;
}

inline bool is_greedy(const hyperburn_sampling* s) {
    return !s || s->temperature == 0.0f || s->top_p == 0.0f || s->top_k == 1;
}

HYPERBURN_HD uint32_t float_to_bits(float v) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(v);
#else
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
#endif
}

// Order-preserving bijection from IEEE-754 float (with -0.0f normalized to +0.0f) to uint32_t.
// NaN maps to 0 so it ranks below -INFINITY and all finite logits.
HYPERBURN_HD uint32_t float_to_ordered(float v) {
    if (isnan(v)) return 0u;
    if (v == 0.0f) v = 0.0f;  // collapse -0.0f to +0.0f
    const uint32_t b = float_to_bits(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Strict total order over (logit descending, token ascending): higher key is better.
HYPERBURN_HD uint64_t rank_key(float logit, int32_t token) {
    return (static_cast<uint64_t>(float_to_ordered(logit)) << 32) |
           static_cast<uint64_t>(0xffffffffu ^ static_cast<uint32_t>(token));
}

// (logit - max_logit) / temperature, NaN-free for every finite or +Inf temperature > 0
// (including subnormals and FLT_MAX under --use_fast_math).
HYPERBURN_HD float scaled_logit(float logit, float max_logit, float temperature) {
    if (!isfinite(logit)) return -INFINITY;
    if (logit == max_logit || isinf(temperature)) return 0.0f;
#ifdef __CUDA_ARCH__
    return __fdiv_rn(logit - max_logit, temperature);
#else
    return (logit - max_logit) / temperature;
#endif
}

HYPERBURN_HD int clz64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __clzll(static_cast<long long>(x));
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0;
    return _BitScanReverse64(&idx, x) ? static_cast<int>(63 - idx) : 64;
#elif defined(__GNUC__) || defined(__clang__)
    return x == 0 ? 64 : __builtin_clzll(x);
#else
    if (x == 0) return 64;
    int n = 0;
    for (uint64_t m = 1ull << 63; (x & m) == 0; m >>= 1) ++n;
    return n;
#endif
}

// Counter-based 64-bit hash of (seed, pos, token), avalanching all three inputs.
HYPERBURN_HD uint64_t counter_hash(uint64_t seed, int32_t pos, int32_t token) {
    uint64_t h = seed + 0x9e3779b97f4a7c15ull * (static_cast<uint64_t>(static_cast<uint32_t>(pos)) + 1ull);
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h += static_cast<uint64_t>(static_cast<uint32_t>(token)) * 0x94d049bb133111ebull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 31);
}

// Pure-FP32 Gumbel(0, 1) variate -ln(-ln(U)) from 64 uniform bits, exact across 63 bits of both
// lower and upper tails and strictly finite for every 64-bit value of h.
HYPERBURN_HD float gumbel_noise(uint64_t seed, int32_t pos, int32_t token) {
    constexpr float kLn2 = 0.6931471805599453094f;
    const uint64_t h = counter_hash(seed, pos, token);
    const uint64_t r = h & 0x7fffffffffffffffull;
    int z = 63;
    float f = 1.0f;
    if (r != 0) {
        z = clz64(r) - 1;  // leading zeros in the 63-bit integer r: 0..62
        const uint32_t m22 = static_cast<uint32_t>(((r << (z + 1)) & 0x7fffffffffffffffull) >> 41);
        f = 1.0f + (static_cast<float>(m22) + 0.5f) * (1.0f / 4194304.0f);  // exact in [1 + 2^-23, 2 - 2^-23]
    }
    if ((h >> 63) == 0) {
        // U = f * 2^-(z + 2) in (0, 0.5)
        const float e = static_cast<float>(z + 2) * kLn2 - logf(f);
        return -logf(e);
    }
    // U = 1 - x with x = f * 2^-(z + 2) in (0, 0.5): -ln(U) = -ln(1 - x).
    const float x = ldexpf(f, -(z + 2));
    if (z >= 12) {
        // For x < 2^-13, -ln(1 - x) = x * (1 + 0.5*x) to > 38 bits, avoiding fast-math log1pf drift.
        return static_cast<float>(z + 2) * kLn2 - logf(f) - 0.5f * x;
    }
    const float e = -log1pf(-x);
    return -logf(e);
}

// Exact CPU reference sampler (used by toy_engine and verified against the CUDA kernel).
inline int32_t sample_cpu(const float* logits, int32_t vocab, int32_t pos, const hyperburn_sampling& s) {
    int32_t argmax_t = 0;
    float max_l = -INFINITY;
    for (int32_t t = 0; t < vocab; ++t) {
        if (logits[t] > max_l) {
            max_l = logits[t];
            argmax_t = t;
        }
    }
    if (!std::isfinite(max_l) || is_greedy(&s)) return argmax_t;

    std::vector<int32_t> order(static_cast<size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return rank_key(logits[a], a) > rank_key(logits[b], b);
    });

    int32_t keep = (s.top_k > 0 && s.top_k < vocab) ? s.top_k : vocab;
    if (s.top_p < 1.0f) {
        double total = 0.0;
        for (int32_t i = 0; i < keep; ++i) {
            const float sc = scaled_logit(logits[order[i]], max_l, s.temperature);
            total += static_cast<double>(std::exp(sc));
        }
        const double target = static_cast<double>(s.top_p) * total;
        double cum = 0.0;
        int32_t m = 0;
        for (int32_t i = 0; i < keep; ++i) {
            const float sc = scaled_logit(logits[order[i]], max_l, s.temperature);
            cum += static_cast<double>(std::exp(sc));
            m = i + 1;
            if (cum >= target) break;
        }
        keep = std::max<int32_t>(1, m);
    }

    int32_t best_t = order[0];
    float best_score =
        scaled_logit(logits[best_t], max_l, s.temperature) + gumbel_noise(s.seed, pos, best_t);
    for (int32_t i = 1; i < keep; ++i) {
        const int32_t t = order[i];
        const float score = scaled_logit(logits[t], max_l, s.temperature) + gumbel_noise(s.seed, pos, t);
        if (score > best_score || (score == best_score && t < best_t)) {
            best_score = score;
            best_t = t;
        }
    }
    return best_t;
}

}  // namespace hyperburn::sample
#endif

#endif /* HYPERBURN_SAMPLE_MATH_H */
