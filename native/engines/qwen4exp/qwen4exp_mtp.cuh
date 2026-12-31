#pragma once

// The draft layer (facts §3.10; "MTP"): one more layer behind the trunk, which guesses the token after next. Its entry
// at position p takes the token there and h, the trunk's residual at p - 1, and predicts the token at p + 1. Its kernels
// are those of an attention layer of the trunk, besides the ones here.
//
// Filling (mtp_fill in qwen4exp_cuda.cu): every pass, prompts included, puts its columns into the layer's attention and
// indexer caches, once the trunk's residuals are there. That takes the layer's input, its first mix and three
// projections, but no attention and no experts.
//
// Drafting (mtp_draft): one column through the whole layer. In a chain of drafts, the next one takes the layer's own
// residual for h. What drafts write to the caches lies behind the sequence. The next pass writes those positions again,
// with the trunk's residuals, and so do the pooled keys of the blocks that end there: no draft leaves a trace in a
// later one. No entry depends on what follows it either, so the caches hold good for every prefix of the sequence.
//
// With sampling, a draft is drawn as the trunk draws the token it stands for: with the same settings and the noise of
// the same position and token ids (k_draft_sample). The two agree more often then than with the most likely draft.
//
// Each draft comes with its probability, which tells the caller which drafts are not worth a column (keep_above in
// engine.h): of all the rows drafts are taken from (k_draft_p), or of the tokens it was drawn from.
//
// The state this needs besides the caches is h at the last position that counts (settle_h in qwen4exp_state.cuh).

#include <algorithm>
#include <cstdint>

#include "qwen4exp_ops.cuh"
#include "sample.cuh"

namespace q4x {
namespace {

// The layer's input before its projection, as q8_1: for each of T columns and each stream s the embedding, normalized
// and scaled, and behind it h's stream s. h is normalized over all streams at once, unlike in the hyper-connection mix.
// rows: of token_embd; h of column 0 is h0 [kDH], of column c > 0 it is h[c - 1]. xq [T][kHc][2 * kD], xd accordingly.
// grid T, 256 threads.
template <int code>
__global__ void __launch_bounds__(256) k_mtp_in(const uint8_t* rows, size_t row_bytes, const float* h0, const float* h,
                                                const float* enorm, const float* hnorm, int8_t* xq, float* xd,
                                                float eps) {
    __shared__ float sm[8];
    const size_t c = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int8_t* xqc = xq + c * kHc * 2 * kD;
    float* xdc = xd + c * kHc * (2 * kD / 32);
    const auto put = [&](int at, int j, float v) {  // this lane's j-th value of the kD from `at` on
        const int base = at + 32 * warp + 256 * j;
        akd::q8_1_ll_lane(v, xqc + base, xdc + base / 32, lane);
    };
    float x[8];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = embed_at<code>(rows + c * row_bytes, t + 256 * j);
        ss = __fmaf_rn(x[j], x[j], ss);
    }
    float inv = rsqrtf(block_sum<8>(ss, sm) / static_cast<float>(kD) + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = hc_normed(inv, x[j], enorm[t + 256 * j]);
#pragma unroll
        for (int s = 0; s < kHc; ++s) put(s * 2 * kD, j, v);
    }
    const float* hc = c == 0 ? h0 : h + (c - 1) * kDH;
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8 * kHc; ++j) ss = __fmaf_rn(hc[t + 256 * j], hc[t + 256 * j], ss);
    inv = rsqrtf(block_sum<8>(ss, sm) / static_cast<float>(kDH) + eps);
#pragma unroll
    for (int j = 0; j < 8 * kHc; ++j) {
        put(j / 8 * 2 * kD + kD, j % 8, hc_normed(inv, hc[t + 256 * j], hnorm[t + 256 * j]));
    }
}

// A draft on the GPU. The host takes both with one copy.
struct Draft {
    int32_t token;
    float p;
};

// The probability of draft->token by the logits of `vocab` tokens. grid 1, kSampleThreads threads.
__global__ void __launch_bounds__(hyperburn::cuda::kSampleThreads) k_draft_p(const float* logits, int32_t vocab,
                                                                           Draft* draft) {
    using hyperburn::cuda::kSampleThreads;
    using hyperburn::cuda::kSampleWarps;
    __shared__ float sm[kSampleWarps];
    const float best = logits[draft->token];
    float mass = 0.f;
    for (int t = threadIdx.x; t < vocab; t += kSampleThreads) mass += expf(logits[t] - best);
    mass = block_sum<kSampleWarps>(mass, sm);
    if (threadIdx.x == 0) draft->p = mass >= 1.f ? 1.f / mass : 0.f;  // not if it is NaN
}

// The most tokens that a draft is drawn from. Drafts take the best this many if the settings allow more: a token
// further down is hardly ever drawn, and a wrong draft costs time only. Measured without a top_k (temperature 1, top_p
// 0.95): the first draft is right 76.2 % of the time, against 68.9 % if it is always the draft layer's best token.
constexpr int kDraftTopK = 256;

// What follows the token at position pos, drawn from the logits of the first `vocab` tokens as k_sample_columns does
// for one column, with 0 < top_k <= kDraftTopK < vocab. That kernel reads all logits again at each of its steps
// (0.19 ms for 65,536 tokens and top_k 20); this one goes on with the top_k best, one per thread (0.03 ms). The
// probability is that among the tokens left by top_k and top_p.
// grid 1, kSampleThreads threads.
__global__ void __launch_bounds__(hyperburn::cuda::kSampleThreads)
k_draft_sample(const float* logits, int32_t vocab, int32_t pos, float temperature, float top_p, int32_t top_k,
               uint64_t seed, Draft* out) {
    using namespace hyperburn::sample;
    using hyperburn::cuda::kSampleThreads;
    __shared__ int s_count[256];
    __shared__ uint64_t s_prefix, s_mask;
    __shared__ int s_left, s_n;
    __shared__ int32_t s_token[kDraftTopK];
    __shared__ float s_logit[kDraftTopK];
    __shared__ double s_mass[kDraftTopK];
    __shared__ float s_val[hyperburn::cuda::kSampleWarps];
    __shared__ int s_idx[hyperburn::cuda::kSampleWarps];
    const int tid = threadIdx.x;

    // The smallest key of the top_k best, 8 bits at a time, until every key that starts with these bits is one of them.
    if (tid == 0) {
        s_prefix = s_mask = 0ull;
        s_left = top_k;
        s_n = 0;
    }
    __syncthreads();
    for (int shift = 56; s_left > 0; shift -= 8) {
        if (tid < 256) s_count[tid] = 0;
        __syncthreads();
        const uint64_t prefix = s_prefix, mask = s_mask;
        for (int t = tid; t < vocab; t += kSampleThreads) {
            const uint64_t key = rank_key(logits[t], t);
            if ((key & mask) == prefix) atomicAdd(&s_count[(key >> shift) & 0xffu], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int b = 255;
            while (s_count[b] < s_left) s_left -= s_count[b--];
            if (s_count[b] == s_left) s_left = 0;
            s_prefix = prefix | static_cast<uint64_t>(b) << shift;
            s_mask = mask | 0xffull << shift;
        }
        __syncthreads();
    }
    const uint64_t least = s_prefix;
    for (int t = tid; t < vocab; t += kSampleThreads) {
        if (rank_key(logits[t], t) < least) continue;
        const int i = atomicAdd(&s_n, 1);
        s_token[i] = t;
        s_logit[i] = logits[t];
    }
    __syncthreads();

    const bool mine = tid < top_k;
    const int32_t token = mine ? s_token[tid] : 0x7fffffff;
    const float logit = mine ? s_logit[tid] : -INFINITY;
    float best = 0.f;
    int best_token = 0;
    hyperburn::cuda::block_max_pair(logit, token, s_val, s_idx, &best, &best_token);
    if (!isfinite(best)) {
        if (tid == 0) *out = {best_token < vocab ? best_token : 0, 0.f};
        return;
    }

    // top_p: a token stays if those better than it have less than that share of the mass.
    const float scaled = scaled_logit(logit, best, temperature);
    if (mine) s_mass[tid] = static_cast<double>(expf(scaled));
    __syncthreads();
    bool stays = mine;
    if (mine && top_p < 1.f) {
        const uint64_t key = rank_key(logit, token);
        double all = 0.0, better = 0.0;
        for (int i = 0; i < top_k; ++i) {
            all += s_mass[i];
            if (rank_key(s_logit[i], s_token[i]) > key) better += s_mass[i];
        }
        stays = better < static_cast<double>(top_p) * all;
    }

    const float score = stays ? scaled + gumbel_noise(seed, pos, token) : -INFINITY;
    float drawn = 0.f;
    int drawn_token = 0;
    hyperburn::cuda::block_max_pair(score, token, s_val, s_idx, &drawn, &drawn_token);
    if (mine && !stays) s_mass[tid] = 0.0;
    __syncthreads();
    if (mine && token == drawn_token) {
        double all = 0.0;
        for (int i = 0; i < top_k; ++i) all += s_mass[i];
        *out = {token, static_cast<float>(s_mass[tid] / all)};
    }
}

cudaError_t launch_draft_sample(const float* logits, int32_t vocab, int32_t pos, const hyperburn_sampling& s,
                                Draft* out, cudaStream_t stream) {
    const int32_t top_k = s.top_k > 0 ? std::min<int32_t>(s.top_k, kDraftTopK) : kDraftTopK;
    k_draft_sample<<<1, hyperburn::cuda::kSampleThreads, 0, stream>>>(logits, vocab, pos, s.temperature, s.top_p, top_k,
                                                                     s.seed, out);
    return cudaGetLastError();
}

}  // namespace
}  // namespace q4x
