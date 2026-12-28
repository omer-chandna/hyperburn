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
// The state this needs besides the caches is h at the last position that counts (settle_h in qwen4exp_state.cuh).

#include <cstdint>

#include "qwen4exp_ops.cuh"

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

}  // namespace
}  // namespace q4x
