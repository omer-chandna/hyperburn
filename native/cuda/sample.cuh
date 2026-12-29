#pragma once

// Exact GPU temperature + top-k + top-p + counter-based Gumbel-max sampling for 1..kMaxCols columns.
//
// Each CTA processes one column over `vocab` logits using 3.3 KB of static shared memory and zero
// extra device buffers:
//   - Greedy (temperature == 0, top_p == 0, top_k == 1) never invokes this kernel.
//   - Pure temperature (top_k == 0 or >= vocab, and top_p >= 1.0) runs in 2 linear scans.
//   - General top-k / top-p uses exact 64-bit radix selection on rank_key(logit, token) =
//     (ordered_u32(logit) << 32) | ~uint32_t(token), which is strictly unique for every token so
//     ties in logit always break deterministically toward smaller token IDs.

#include "sample_math.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace hyperburn::cuda {

constexpr int kSampleThreads = 1024;
constexpr int kSampleWarps = kSampleThreads / 32;

__device__ __forceinline__ void block_max_pair(float val, int idx, float* s_val, int* s_idx, float* out_val,
                                               int* out_idx) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, val, off);
        const int oi = __shfl_down_sync(0xffffffffu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = val;
        s_idx[warp] = idx;
    }
    __syncthreads();
    if (warp == 0) {
        val = lane < kSampleWarps ? s_val[lane] : -INFINITY;
        idx = lane < kSampleWarps ? s_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, val, off);
            const int oi = __shfl_down_sync(0xffffffffu, idx, off);
            if (ov > val || (ov == val && oi < idx)) {
                val = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            s_val[0] = val;
            s_idx[0] = idx;
        }
    }
    __syncthreads();
    *out_val = s_val[0];
    *out_idx = s_idx[0];
}

__device__ __forceinline__ double block_sum_double(double val, double* s_buf) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) s_buf[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = lane < kSampleWarps ? s_buf[lane] : 0.0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) s_buf[0] = val;
    }
    __syncthreads();
    return s_buf[0];
}

// grid (n_cols), block (1024). Samples column c from logits[c * vocab .. (c + 1) * vocab) at
// sequence position pos0 + c and writes the chosen token ID to out[c].
static __global__ void __launch_bounds__(kSampleThreads)
k_sample_columns(const float* logits, int32_t vocab, int32_t pos0, float temperature, float top_p, int32_t top_k,
                 uint64_t seed, int32_t* out) {
    __shared__ double s_mass[256];
    __shared__ int s_cnt[256];
    __shared__ float s_val[kSampleWarps];
    __shared__ int s_idx[kSampleWarps];
    __shared__ uint64_t s_prefix;
    __shared__ uint64_t s_mask;
    __shared__ int s_rem;
    __shared__ double s_cum;

    const int col = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t pos = pos0 + col;
    const float* row = logits + static_cast<size_t>(col) * static_cast<size_t>(vocab);

    // 1. Find max logit (tie -> smaller token id).
    float lmax = -INFINITY;
    int larg = 0x7fffffff;
    for (int t = tid; t < vocab; t += kSampleThreads) {
        const float v = row[t];
        if (v > lmax || (v == lmax && t < larg)) {
            lmax = v;
            larg = t;
        }
    }
    float max_l = 0.0f;
    int argmax_t = 0;
    block_max_pair(lmax, larg, s_val, s_idx, &max_l, &argmax_t);
    if (!isfinite(max_l)) {
        if (tid == 0) out[col] = argmax_t < vocab ? argmax_t : 0;
        return;
    }

    // 2. Exact top-k threshold on the strictly unique 64-bit key (ordered(logit) << 32) | ~token.
    uint64_t k_min_key = 0ull;
    if (top_k > 0 && top_k < vocab) {
        if (tid == 0) {
            s_prefix = 0ull;
            s_mask = 0ull;
            s_rem = top_k;
        }
        __syncthreads();
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) s_cnt[tid] = 0;
            __syncthreads();
            const uint64_t prefix = s_prefix;
            const uint64_t mask = s_mask;
            for (int t = tid; t < vocab; t += kSampleThreads) {
                const uint64_t key = hyperburn::sample::rank_key(row[t], t);
                if ((key & mask) == prefix) {
                    atomicAdd(&s_cnt[static_cast<int>((key >> shift) & 0xffu)], 1);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int rem = s_rem;
                int chosen = 0;
                for (int b = 255; b >= 0; --b) {
                    const int c = s_cnt[b];
                    if (c == 0) continue;
                    chosen = b;
                    if (rem <= c) break;
                    rem -= c;
                }
                s_rem = rem;
                s_prefix = prefix | (static_cast<uint64_t>(chosen) << shift);
                s_mask = mask | (0xffull << shift);
            }
            __syncthreads();
        }
        k_min_key = s_prefix;
    }

    // 3. Exact top-p threshold over tokens surviving top-k.
    uint64_t p_min_key = 0ull;
    if (top_p < 1.0f) {
        double local_sum = 0.0;
        for (int t = tid; t < vocab; t += kSampleThreads) {
            const float v = row[t];
            if (hyperburn::sample::rank_key(v, t) >= k_min_key) {
                const float sc = hyperburn::sample::scaled_logit(v, max_l, temperature);
                local_sum += static_cast<double>(expf(sc));
            }
        }
        const double total_mass = block_sum_double(local_sum, s_mass);
        const double target = static_cast<double>(top_p) * total_mass;
        if (tid == 0) {
            s_prefix = 0ull;
            s_mask = 0ull;
            s_cum = 0.0;
        }
        __syncthreads();
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) {
                s_cnt[tid] = 0;
                s_mass[tid] = 0.0;
            }
            __syncthreads();
            const uint64_t prefix = s_prefix;
            const uint64_t mask = s_mask;
            for (int t = tid; t < vocab; t += kSampleThreads) {
                const float v = row[t];
                const uint64_t key = hyperburn::sample::rank_key(v, t);
                if (key >= k_min_key && (key & mask) == prefix) {
                    const int b = static_cast<int>((key >> shift) & 0xffu);
                    const float sc = hyperburn::sample::scaled_logit(v, max_l, temperature);
                    atomicAdd(&s_cnt[b], 1);
                    atomicAdd(&s_mass[b], static_cast<double>(expf(sc)));
                }
            }
            __syncthreads();
            if (tid == 0) {
                double cum = s_cum;
                int chosen = 0;
                for (int b = 255; b >= 0; --b) {
                    if (s_cnt[b] == 0) continue;
                    chosen = b;
                    if (cum + s_mass[b] >= target) break;
                    cum += s_mass[b];
                }
                s_cum = cum;
                s_prefix = prefix | (static_cast<uint64_t>(chosen) << shift);
                s_mask = mask | (0xffull << shift);
            }
            __syncthreads();
        }
        p_min_key = s_prefix;
    }

    // 4. Gumbel-max over surviving tokens {t : rank_key(row[t], t) >= max(k_min_key, p_min_key)}.
    const uint64_t min_key = k_min_key > p_min_key ? k_min_key : p_min_key;
    float best_score = -INFINITY;
    int best_t = argmax_t;
    for (int t = tid; t < vocab; t += kSampleThreads) {
        const float v = row[t];
        if (min_key != 0ull && hyperburn::sample::rank_key(v, t) < min_key) continue;
        const float sc = hyperburn::sample::scaled_logit(v, max_l, temperature);
        const float score = sc + hyperburn::sample::gumbel_noise(seed, pos, t);
        if (score > best_score || (score == best_score && t < best_t)) {
            best_score = score;
            best_t = t;
        }
    }
    float win_score = 0.0f;
    int win_t = argmax_t;
    block_max_pair(best_score, best_t, s_val, s_idx, &win_score, &win_t);
    if (tid == 0) out[col] = win_t;
}

inline cudaError_t launch_sample_columns(const float* logits, int32_t vocab, int32_t n_cols, int32_t pos0,
                                         const hyperburn_sampling& s, int32_t* out, cudaStream_t stream) {
    if (n_cols <= 0) return cudaSuccess;
    k_sample_columns<<<static_cast<unsigned>(n_cols), kSampleThreads, 0, stream>>>(
        logits, vocab, pos0, s.temperature, s.top_p, s.top_k, s.seed, out);
    return cudaGetLastError();
}

}  // namespace hyperburn::cuda
