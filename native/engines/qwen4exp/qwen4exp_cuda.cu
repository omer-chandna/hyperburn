// Qwen4 35B-A3B ("qwen4exp" GGUF architecture) on CUDA: the dense trunk with hyper-connections, Gated DeltaNet,
// gated attention with the QSA sparse attention indexer, PLE n-gram injection at layer 1, MoE with VRAM slot cache /
// RAM tier / file-tier reads, and the output head. Facts: docs/specs/2026-12-18-qwen4exp-facts.md (section
// numbers below are its own).
//
// Per token column (facts §3.4): R = [x0, x0, x0, x0] (four residual streams, §3.1); at layer 1, PLE n-gram
// embedding injection (§3.6); per trunk layer
//   (a, inj) = hc_mix(R) (§3.2) -> GDN (§3.7) or QSA gated attention (§3.8) -> R = combine(R, o, inj) (§3.3)
//   (f, inj) = hc_mix(R) -> MoE + shared expert (§3.9) -> R = combine(R, o, inj)
// and logits = output . hc_mix(R) with the output head's mixer (§3.5).
//
// Quantized matrix products take llama.cpp-exact q8_1 activations, F32/BF16 weights take f32 activations (fgemv).
// The trunk's and draft layer's Q8_0 matrices use 32-value integer sums via INT8 tensor cores on wide passes and
// bit-identical dp4a kernels on narrow/fused passes (qwen4exp_tc.cuh); routed experts and non-Q8_0 matrices use the
// 8-value-sum dp4a GEMV/tiled family (qgemv.cuh *_ll, qgemm_ll.cuh). A column's arithmetic does not depend on how many
// columns a launch or a tile (gemv_cols) carries, on prefill chunking (pf_cols), or on which tier an expert starts in.
// The ops between the products are qwen4exp_ops.cuh, compiled with --use_fast_math to reproduce llama.cpp's arithmetic
// (rulings PF4 / PF5; CMake sets the flag on this file only).
//
// Rounds verify the caller's drafts (qwen4exp_state.cuh), or those of the model's own draft layer (§3.10,
// qwen4exp_mtp.cuh) if the file has one.
//
// Passes of up to kMaxCols columns compute the experts missing in VRAM on the CPU while the kernels of the whole token
// are queued (qwen4exp_hybrid.cuh). Wider passes, which read prompts, copy the most used of them to VRAM
// (qwen4exp_wide.cuh).
//
// Memory: dense trunk weights in VRAM (one allocation), expert VRAM slot cache (LFU with aging, or full preload),
// chunked RAM expert tier (pinned memory, then ordinary memory), token_embd (Q5_K, 1408 B per row) in pinned host
// memory with one row copied per token, a KV cache (`fp16`, `kv8`, or `k8v4` via `kv_mode`), fp16 pooled QSA indexer
// keys and a 32-entry raw indexer key ring for the ten attention layers and the draft layer, f32 GDN states, a 9-token
// PLE conv history, and the residual that the draft layer goes on from. Snapshots of the recurrent states plus the 0..3
// open-block raw indexer keys are in pinned memory (qwen4exp_state.cuh). Everything is read through
// hyperburn_host_io from the shards placement->files names, a pass's n-gram rows through its queue and the rest with
// read_at; the model is never mapped.
//
// This file and the headers of its folder are one translation unit: qwen4exp_model.cuh (GGUF headers, model
// description), qwen4exp_experts.cuh (the experts' memory), qwen4exp_lookahead.cuh (predicting experts),
// qwen4exp_engine.cuh (the engine's state), qwen4exp_state.cuh (the recurrent state and what is due to it),
// qwen4exp_hybrid.cuh and qwen4exp_serve.cuh (GPU and host side of the hybrid pass), qwen4exp_wide.cuh (the experts of
// a wide pass), qwen4exp_mtp.cuh (the draft layer), qwen4exp_ops.cuh (kernels), qwen4exp_fused.cuh (kernels that do
// several of those kernels' work, for decode; two more, which also exchange data with the host, are in
// qwen4exp_hybrid.cuh), qwen4exp_columns.cuh (kernels for many columns).

#include "qwen4exp_columns.cuh"
#include "qwen4exp_engine.cuh"
#include "qwen4exp_experts.cuh"
#include "sample.cuh"
#include "qwen4exp_fused.cuh"
#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_model.cuh"
#include "qwen4exp_mtp.cuh"
#include "qwen4exp_ops.cuh"
#include "qwen4exp_serve.cuh"
#include "qwen4exp_state.cuh"
#include "qwen4exp_tc.cuh"
#include "qwen4exp_wide.cuh"

#include "cpu/expert_pool.h"
#include "error.h"
#include "ple_hash.h"
#include "qgemm_ll.cuh"
#include "qtypes.h"

#include "hyperburn/engine.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace q4x;

// Groups of experts one layer of such a pass can take: the hits and the misses of each wave. A wave holds at least
// kNUsed experts (init_experts), or all that are left.
constexpr int kMaxGroups = 2 * kMaxCols;
constexpr int kPfColsDefault = 8192;
constexpr int kPfBlockDefault = 1024;
constexpr int kPfSplitDefault = 1;
constexpr int kGemvColsDefault = 8;
constexpr int kExpertComputeDefault = 1;
constexpr int kPromoteMaxDefault = 128;
constexpr int kRamMarginMibDefault = 1908;  // 2 GB, as the planner's
// Measured on an RTX 4060 with 32 GB of RAM: 2 layers ahead gain no more than 1. Every expert read in vain costs a token
// about 0.08 ms, so predicting more than kNUsed experts for a layer costs more than it finds.
constexpr int kLookaheadDefault = 1;
constexpr int kLookaheadExtraDefault = 0;
constexpr int kCpuThreadsDefault = 6;   // physical cores for narrow hybrid passes (6 beats 4 by 12-20% on multi-col verify)
constexpr int kSnapshotSlotsDefault = 4;  // as many as the prefix cache uses for one agent
constexpr int kDraftVocabDefault = 65536;
constexpr int kFlushLayers = 4;         // Windows holds launches back until something flushes them
constexpr uint64_t kReserve = 256ull << 20;   // headroom for the CUDA runtime and WDDM budget, as qwen35
constexpr size_t kLoadChunk = 32ull << 20;    // pinned staging for loading dense weights

// ------------------------------------------------------------------------------------------------
// Tunables
// ------------------------------------------------------------------------------------------------

enum { kTPfCols, kTGemvCols, kTLfuAge, kTPinLimit, kTExpertCompute, kTCpuThreads, kTPromoteMax, kTRamMargin,
       kTRamAvailable, kTRefuseVram, kTLookahead, kTLookaheadExtra, kTPfBlock, kTPfSplit, kTSnapshotSlots,
       kTDraftVocab, kTKvMode, kTKvVramMib, kTLendKv, kTCount };

const char* const kKvModeNames[] = {"fp16", "kv8", "k8v4"};

// pf_cols 1 runs a prefill one column per pass, as token-by-token forward does (tests compare the two bitwise).
// pf_block: the most columns that a pass of more than kMaxCols computes at a time (qwen4exp_wide.cuh). Larger blocks
// read long prompts faster and leave less VRAM for the experts.
// pf_split says where such a pass computes the experts missing in VRAM: 0 on the GPU, after copying them; 1 the most
// used ones there and the others on the CPU; 2 on the CPU (a test hook). With expert_compute 0 it is 0.
// gemv_cols: the widest tiles of a matrix product. From 8 on all are used, from 4 on those of 4 columns (gemv_tile).
// pin_limit_mib is a test hook: the RAM tier behaves as if the driver refused pinned memory past that many MiB
// (0 = no limit), so that a refusal can be tested on any machine. What is called a test hook here can be set like the
// others (`hyperburn bench --set`), but is no stable interface: it may change or go at any time.
// ram_margin_mib is the RAM the RAM tier leaves available when it is allocated, whatever the placement allows. The host
// sets it to the margin it planned with. The snapshot slots leave as much. ram_available_mib is a test hook: that many
// MiB were available before the slots and the RAM tier were allocated (0 = ask the system). refuse_vram is one too:
// after the n-th VRAM allocation of create (1 the weights, 2 the buffers, 3 the experts) the host memory counts as used
// up, and create fails.
// expert_compute says where passes of up to kMaxCols columns compute experts missing in VRAM: 0 on the GPU, after
// copying them; 1 on the CPU; 2 on the CPU, along with a pseudo-random half of the uses found in VRAM (a test hook).
// cpu_threads 0 is one per physical core, at most kCpuThreadsDefault. promote_max bounds the experts such a pass copies
// to VRAM in the background for later ones. None of them changes a bit of the output.
// lookahead: with expert_compute 1 or 2, how many layers ahead passes of one column predict the experts, to read them
// from the files in time: kNUsed + lookahead_extra experts for each layer. 0 = not at all. It does nothing if every
// expert has a place in RAM, or if there is no RAM tier to read into. Neither changes a bit of the output.
// snapshot_slots: 63 MiB of pinned RAM each, which the experts then lack: 8 cost 1 % of the decoding speed and up to
// 3.5 % of the reading speed. With too little RAM there are fewer.
// draft_vocab: drafts are chosen among this many tokens from the start of the vocabulary, the common ones. The draft
// layer never guesses one beyond; the trunk decides among all of them as ever.
// kv_mode (create-only enum): KV cache format (0 = fp16, 1 = kv8 symmetric int8 K/V, 2 = k8v4 int8 K + asymmetric
// uint4 V per 32-dim group). Changing it via set_tunables returns HYPERBURN_ERR_UNSUPPORTED.
// kv_vram_mib (create-only int): VRAM budget in MiB for the KV cache blocks across all attention layers (0 = keep the
// entire KV cache in VRAM). When > 0 and smaller than the full KV cache, blocks beyond the 2,052-token dense prefix
// live in pinned RAM and VRAM caches the hottest 4-token blocks (design §4.8). Bit-equal to untiered.
// lend_kv (create-only) is a test hook: 0 leaves the KV cache's memory unused behind the end of the sequence, where 1
// keeps experts until the sequence needs it. It does nothing with a KV cache in RAM or with all experts in VRAM, and
// changes no bit of the output.
//
// With expert_compute 1 or 2 the GPU waits at most 1 s (kHandWaitNs) for a layer's missing experts, file reads
// included: up to 128 of them at 16 columns. On a drive too slow for that a prefill from position 0 runs again as with
// expert_compute 0, which has no such limit; any other call fails with HYPERBURN_ERR_IO.
const hyperburn_tunable kTunables[kTCount] = {
    {"pf_cols", 0, 1, 8192, kPfColsDefault, nullptr},
    {"gemv_cols", 0, 1, kMaxCols, kGemvColsDefault, nullptr},
    {"lfu_age", 0, 0, 65536, kLfuAgeDefault, nullptr},
    {"pin_limit_mib", 0, 0, 1 << 20, 0, nullptr},
    {"expert_compute", 0, 0, 2, kExpertComputeDefault, nullptr},
    {"cpu_threads", 0, 0, 64, 0, nullptr},
    {"promote_max", 0, 0, 256, kPromoteMaxDefault, nullptr},
    {"ram_margin_mib", 0, 0, 1 << 20, kRamMarginMibDefault, nullptr},
    {"ram_available_mib", 0, 0, 1 << 20, 0, nullptr},
    {"refuse_vram", 0, 0, 3, 0, nullptr},
    {"lookahead", 0, 0, kMaxLookahead, kLookaheadDefault, nullptr},
    {"lookahead_extra", 0, 0, kMaxLookaheadExtra, kLookaheadExtraDefault, nullptr},
    {"pf_block", 0, 64, 8192, kPfBlockDefault, nullptr},
    {"pf_split", 0, 0, 2, kPfSplitDefault, nullptr},
    {"snapshot_slots", 0, 0, 16, kSnapshotSlotsDefault, nullptr},
    {"draft_vocab", 0, 1024, 1 << 20, kDraftVocabDefault, nullptr},
    {"kv_mode", 2, 0, 2, kKv8, kKvModeNames},
    {"kv_vram_mib", 0, 0, 1 << 20, 0, nullptr},
    {"lend_kv", 0, 0, 1, 1, nullptr},
};

hyperburn_status read_tunables(const int32_t* in, std::array<int32_t, kTCount>* out) {
    for (int i = 0; i < kTCount; ++i) {
        const hyperburn_tunable& t = kTunables[i];
        const int32_t v = in ? in[i] : t.def;
        if (v < t.min || v > t.max) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "qwen4exp: tunable %s = %d is outside %d..%d", t.name, v, t.min,
                                t.max);
        }
        (*out)[i] = v;
    }
    return HYPERBURN_OK;
}

// ------------------------------------------------------------------------------------------------
// Device buffers: carved twice from one layout, once to size them (plan) and once from the allocation
// ------------------------------------------------------------------------------------------------

struct Arena {
    char* base = nullptr;
    uint64_t off = 0;
    template <class T>
    T* take(uint64_t n) {
        off = align256(off);
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

// Bytes of b.ybuf for blocks of bc columns: the outputs of their experts, or those of one column and behind them at
// least one expert that the VRAM cache does not take (uncached_experts).
uint64_t ybuf_bytes(const Model& m, int bc) {
    const uint64_t column = sizeof(float) * kNUsed * kD;
    return std::max(bc * column, column + align256(uncached_expert_bytes(m)));
}

// Decides whether RAM-tiered KV is active and how many VRAM block slots each attention layer gets.
ak_status kv_tier_plan(const Model& m, int max_seq, int kv_mode, int kv_vram_mib, bool* tiered, int* n_slots) {
    *tiered = false;
    *n_slots = 0;
    if (kv_vram_mib <= 0) return AK_OK;
    int n_attn = 0;
    for (const Layer& L : m.layers) {
        if (!L.linear) ++n_attn;
    }
    const int n_blocks = (max_seq + kIdxPool - 1) / kIdxPool;
    if (n_attn == 0 || n_blocks <= kKvMinSlots) return AK_OK;
    const uint64_t blk_b = kv_block_bytes(kv_mode);
    const uint64_t full_b = static_cast<uint64_t>(n_attn) * static_cast<uint64_t>(n_blocks) * blk_b;
    const uint64_t budget_b = static_cast<uint64_t>(kv_vram_mib) << 20;
    if (full_b <= budget_b) return AK_OK;
    const uint64_t min_b = static_cast<uint64_t>(n_attn) * kKvMinSlots * blk_b;
    if (budget_b < min_b) {
        const uint64_t min_mib = (min_b + (1ull << 20) - 1) >> 20;
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "qwen4exp: kv_vram_mib %d is below the minimum %llu MiB for %s",
                            kv_vram_mib, static_cast<unsigned long long>(min_mib), kKvModeNames[kv_mode]);
    }
    *tiered = true;
    *n_slots = static_cast<int>(
        std::min<uint64_t>(static_cast<uint64_t>(n_blocks), budget_b / (static_cast<uint64_t>(n_attn) * blk_b)));
    return AK_OK;
}

constexpr int kKvStageBlocks = 512;  // 4.0 MiB for fp16; batches tiered KV H2D/D2H transfers
int kv_write_capacity(int bc) { return std::min<int>(bc / kIdxPool + 2, kKvMinDynBlocks); }

// Carves pass-temporary scratch buffers for `tc` pass columns and `bc` block columns.
// When `narrow_only` is true (`tc == kMaxCols && bc == kMaxCols`), wave/indexer scratch is sized for narrow passes
// only (~9-13 MiB total), allowing wide-pass scratch (~471-485 MiB) to overlay borrowable VRAM expert slots during
// wide passes while staying available for decode/verify expert caching outside wide passes.
// cpu: the CPU may compute experts of a wide pass.
void carve_scratch(Arena& a, const Model& m, int tc, int bc, int max_seq, bool narrow_only, bool cpu, Bufs* b) {
    // What AtColumn moves: kept for all columns of a pass.
    const uint64_t P = tc;
    b->R = a.take<float>(P * kDH);
    b->inj = a.take<float>(P * kHc);
    b->cq = a.take<int8_t>(P * kD);
    b->cd = a.take<float>(P * kD / 32);
    b->ids = a.take<int>(P * kNUsed);
    b->wts = a.take<float>(P * kNUsed);
    b->sg = a.take<float>(P);
    const uint64_t T = bc;
    b->inv = a.take<float>(T * kHc);
    b->xq = a.take<int8_t>(T * kDH);
    b->xd = a.take<float>(T * kDH / 32);
    b->y = a.take<float>(T * kInjRows);
    b->loq = a.take<int8_t>(T * kLow);
    b->lod = a.take<float>(T * kLow / 32);
    b->cur = a.take<float>(T * kD);
    const uint64_t replayed = std::max<uint64_t>(T, 2 * kMaxCols);  // up to kMaxCols come before the pass's own
    b->ba = a.take<float>(replayed * 2 * kHv);
    b->o = a.take<float>(T * kDInner);
    b->oq = a.take<int8_t>(T * kDInner);
    b->od = a.take<float>(T * kDInner / 32);
    b->blk = a.take<float>(T * kD);
    b->rlog = a.take<float>(T * kNExp);
    b->uses = narrow_only ? nullptr : a.take<int>(kWaveUses);
    b->tiles = narrow_only ? nullptr : a.take<ExpertTile>(kWaveUses);
    // Disjoint scratch union 1: qkvz + conv (live in layer_trunk / PLE) vs ybuf (live in MoE and the
    // draft_input + hc_mix phase of mtp_fill, dead before kin = b->qkvz). Saves ~64 MiB at pf_block = 1024.
    const uint64_t qkvz_end = align256(T * kQkvz * sizeof(float));
    const uint64_t trunk_qc_bytes = qkvz_end + align256(replayed * kConvC * sizeof(float));
    char* slab_qc = a.take<char>(std::max(trunk_qc_bytes, ybuf_bytes(m, bc)));
    b->qkvz = slab_qc ? reinterpret_cast<float*>(slab_qc) : nullptr;
    b->conv = slab_qc ? reinterpret_cast<float*>(slab_qc + qkvz_end) : nullptr;
    b->ybuf = slab_qc ? reinterpret_cast<float*>(slab_qc) : nullptr;
    // Disjoint scratch union 2: b->g (live in hc_mix / attn_block / PLE) vs MoE per-block/wave buffers
    // (gs/us/swq/swd/sh/eg/eu/esq/esd, live only in MoE). Saves ~30 MiB at pf_block = 1024.
    static_assert(kWaveUses >= kMaxPairs);
    const uint64_t E = narrow_only ? kMaxPairs : kWaveUses;
    const uint64_t g_start = a.off;
    b->g = a.take<float>(T * kDH);
    const uint64_t g_end = a.off;
    a.off = g_start;
    b->gs = a.take<float>(T * kFf);
    b->us = a.take<float>(T * kFf);
    b->swq = a.take<int8_t>(T * kFf);
    b->swd = a.take<float>(T * kFf / 32);
    b->sh = a.take<float>(T * kD);
    b->eg = a.take<float>(E * kFf);
    b->eu = a.take<float>(E * kFf);
    b->esq = a.take<int8_t>(E * kFf);
    b->esd = a.take<float>(E * kFf / 32);
    a.off = std::max(a.off, g_end);
    b->rows = a.take<uint8_t>(T * m.embd_row_bytes);
    b->ple_raw = a.take<uint8_t>(T * kPleHeads * m.ple_row_bytes);
    // PLE scratch runs before layer 1's hc_attn mix; alias onto disjoint scratch buffers.
    static_assert(kDInner >= kPleDim + kD, "b->o holds ple_e and ple_val");
    static_assert(kConvC >= kDH, "b->conv holds ple_nv");
    static_assert(kQkvz >= kDH, "b->qkvz holds ple_gv without overlapping b->conv");
    b->ple_e = b->o;
    b->ple_val = b->o ? b->o + T * kPleDim : nullptr;
    b->ple_gv = b->qkvz;
    b->ple_nv = b->conv;
    const uint64_t idx_cols = narrow_only ? kMaxCols : kIdxBatch;
    b->idx_scores = a.take<float>(idx_cols * (max_seq / kIdxPool));
    b->outs = narrow_only || !cpu ? nullptr : a.take<float>(std::min<uint64_t>(kCpuUses, P * kNUsed) * kD);
}

// Carves persistent buffers, states, KV caches, and shared small metadata (identical in b_narrow and b_wide).
void carve_permanent(Arena& a, const Model& m, int bc, int max_seq, int kv_mode, bool kv_tiered, int kv_n_slots,
                     Bufs* b, std::vector<Layer>* layers) {
    b->xn = a.take<float>(kMaxCols * kDH);
    b->pair_ptrs = a.take<const uint8_t*>(kMaxPairs);
    b->vram_groups = a.take<VramGroup>(kGroupMaxCols * kNUsed);
    b->n_vram_groups = a.take<int>(1);
    b->hand_idle = a.take<unsigned long long>(2);
    b->predicted = a.take<int>(kPredictStateInts);
    b->ple_conv_state = a.take<float>(static_cast<uint64_t>(kPleHist) * kDH);
    b->ple_saved = a.take<float>(static_cast<uint64_t>(kMaxCols) * kDH);
    if (m.cfg.draft_layer) {
        b->mtp_h = a.take<float>(kDH);
        b->mtp_next = a.take<float>(kDH);
    }
    b->idx_sel = a.take<int>(static_cast<uint64_t>(kIdxBatch) * kIdxTopBlocks);
    if (kv_tiered) {
        int n_attn = 0;
        for (const Layer& L : *layers) {
            if (!L.linear) ++n_attn;
        }
        b->kv_write_slots = a.take<int>(static_cast<uint64_t>(n_attn) * kv_write_capacity(bc));
        b->kv_tail_slots = a.take<int>(kIdxBatch);
        b->kv_stage = a.take<uint8_t>(static_cast<uint64_t>(kKvStageBlocks) * kv_block_bytes(kv_mode));
        b->kv_miss_slots = a.take<int>(kKvStageBlocks);
    } else {
        b->kv_write_slots = nullptr;
        b->kv_tail_slots = nullptr;
        b->kv_stage = nullptr;
        b->kv_miss_slots = nullptr;
    }
    b->logits = a.take<float>(static_cast<uint64_t>(kMaxCols) * m.cfg.vocab);
    b->best = a.take<unsigned long long>(kMaxCols);
    b->arg = a.take<int>(kMaxCols);
    for (Layer& L : *layers) {
        if (L.linear) {
            L.conv_state = a.take<float>(kLinearState);
            L.gdn_state = L.conv_state ? L.conv_state + 3 * kConvC : nullptr;
            L.saved = a.take<float>(static_cast<uint64_t>(kMaxCols) * kGdnSaved);
        } else {
            const uint64_t kv_heads = static_cast<uint64_t>(max_seq) * kHkv;
            L.kc = nullptr;
            L.vc = nullptr;
            L.kq = nullptr;
            L.ks = nullptr;
            L.vq = nullptr;
            L.vs = nullptr;
            L.vq4 = nullptr;
            L.vs4 = nullptr;
            L.kv_blocks = nullptr;
            if (kv_tiered) {
                L.kv_blocks = a.take<uint8_t>(static_cast<uint64_t>(kv_n_slots) * kv_block_bytes(kv_mode));
            } else if (kv_mode == kKvFp16) {
                L.kc = a.take<__half>(kv_heads * kHd);
                L.vc = a.take<__half>(kv_heads * kHd);
            } else if (kv_mode == kKv8) {
                L.kq = a.take<int8_t>(kv_heads * kHd);
                L.ks = a.take<__half>(kv_heads);
                L.vq = a.take<int8_t>(kv_heads * kHd);
                L.vs = a.take<__half>(kv_heads);
            } else {
                L.kq = a.take<int8_t>(kv_heads * kHd);
                L.ks = a.take<__half>(kv_heads);
                L.vq4 = a.take<uint32_t>(kv_heads * kV4WordsPerHead);
                L.vs4 = a.take<__half2>(kv_heads * kV4GroupsPerHead);
            }
            L.idx_k_raw = a.take<__half>(static_cast<uint64_t>(kIdxRawRing) * kIdxHd);
            L.idx_k_pool = a.take<__half>(static_cast<uint64_t>(max_seq / kIdxPool) * kIdxHd);
        }
    }
}

uint64_t wide_scratch_size(const Model& m, int tc, int bc, int max_seq, bool cpu) {
    if (tc <= kMaxCols) return 0;
    Arena a;
    Bufs b{};
    carve_scratch(a, m, tc, bc, max_seq, false, cpu, &b);
    return align256(a.off);
}

uint64_t perm_arena_bytes(const Model& m, int bc, int max_seq, int kv_mode, bool kv_tiered, int kv_n_slots) {
    Arena a;
    Bufs b{};
    std::vector<Layer> layers = m.layers;
    carve_permanent(a, m, bc, max_seq, kv_mode, kv_tiered, kv_n_slots, &b, &layers);
    carve_scratch(a, m, kMaxCols, kMaxCols, max_seq, true, false, &b);
    return align256(a.off);
}

uint64_t buffer_bytes(const Model& m, int tc, int bc, int max_seq, int kv_mode, bool kv_tiered, int kv_n_slots,
                      bool cpu) {
    if (tc <= kMaxCols) return perm_arena_bytes(m, bc, max_seq, kv_mode, kv_tiered, kv_n_slots);
    return perm_arena_bytes(m, bc, max_seq, kv_mode, kv_tiered, kv_n_slots) +
           wide_scratch_size(m, tc, bc, max_seq, cpu);
}

// ------------------------------------------------------------------------------------------------
// GEMV dispatch: weight code and row length x tile
// ------------------------------------------------------------------------------------------------

using LlFn = void (*)(const uint8_t*, const int8_t*, const float*, float*, int, int, int, int, cudaStream_t);
using FFn = void (*)(const uint8_t*, const float*, float*, int, int, int, int, cudaStream_t);

// A launch function and the kernel it launches, which load_kernels needs.
template <class Fn>
struct Launcher {
    Fn launch = nullptr;
    const void* kernel = nullptr;
};

template <class... A>
const void* kernel_of(void (*k)(A...)) {
    return reinterpret_cast<const void*>(k);
}

// The kernels of a matrix product: per column, or in tiles of rows by columns (qgemm_ll.cuh). The bits are the same.
// The wide tiles are 16 x 8, for short rows 8 x 16.
enum Tile { kColumn, kTile2x4, kTile8x4, kTileWide, kTiles };

template <int code>
void ll_launch(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int K, int ncols,
               cudaStream_t s) {
    const int per_block = 4 * akd::qgemv_ll_rows_per_warp(code);
    const dim3 grid((rows + per_block - 1) / per_block, ncols);
    k_gemv_ll<code, 1><<<grid, 128, 0, s>>>(W, xq, xd, y, ystride, rows, K, ncols);
}

template <int code, int R, int C, int K>
void ll_tile_launch(const uint8_t* W, const int8_t* xq, const float* xd, float* y, int ystride, int rows, int,
                    int ncols, cudaStream_t s) {
    akd::k_qgemm_ll<code, R, C, K><<<akd::qgemm_ll_grid(C, rows, K, ncols), akd::qgemm_ll_threads(R), 0, s>>>(
        W, xq, xd, y, ystride, rows, ncols);
}

using GroupFn = void (*)(const uint8_t* const*, size_t, size_t, int, const int8_t*, const float*, float*, float*, int,
                         int, int, cudaStream_t);

template <int code, int N>
void group_launch(const uint8_t* const* ptrs, size_t off0, size_t off1, int pairs_per_x, const int8_t* xq,
                  const float* xd, float* y0, float* y1, int rows, int K, int pairs, cudaStream_t s) {
    k_expert_gemv_group<code, N><<<expert_group_grid(code, N, rows, pairs), kExpertGroupThreads, 0, s>>>(
        ptrs, off0, off1, pairs_per_x, xq, xd, y0, y1, rows, K);
}

template <int code>
void f_launch(const uint8_t* W, const float* x, float* y, int ystride, int rows, int K, int ncols, cudaStream_t s) {
    k_fgemv<code, 1><<<dim3((rows + 3) / 4, ncols), 128, 0, s>>>(W, x, y, ystride, rows, K, ncols);
}

template <int code, int R, int C, int K>
void f_tile_launch(const uint8_t* W, const float* x, float* y, int ystride, int rows, int, int ncols,
                   cudaStream_t s) {
    akd::k_fgemm<code, R, C, K><<<akd::qgemm_ll_grid(C, rows, K, ncols), akd::qgemm_ll_threads(R), 0, s>>>(
        W, x, y, ystride, rows, ncols);
}

// By Tile.
template <class Fn>
using TileFns = std::array<Launcher<Fn>, kTiles>;

constexpr int wide_cols(int K) { return K <= 512 ? 16 : 8; }

// Whether a product of rows x K by ncols has room for the tile, which the kernels take for granted.
constexpr bool tile_fits(Tile tile, int rows, int K, int ncols) {
    switch (tile) {
        case kTile2x4: return akd::qgemm_ll_fits(2, 4, rows, ncols);
        case kTile8x4: return akd::qgemm_ll_fits(8, 4, rows, ncols);
        case kTileWide: return akd::qgemm_ll_fits(128 / wide_cols(K), wide_cols(K), rows, ncols);
        default: return true;
    }
}

struct LlTable {
    using Fn = LlFn;
    template <int code, int K>
    static const TileFns<Fn>* of() {
        constexpr int C = wide_cols(K), R = 128 / C;
        static const TileFns<Fn> t = {
            {{&ll_launch<code>, kernel_of(k_gemv_ll<code, 1>)},
             {&ll_tile_launch<code, 2, 4, K>, kernel_of(akd::k_qgemm_ll<code, 2, 4, K>)},
             {&ll_tile_launch<code, 8, 4, K>, kernel_of(akd::k_qgemm_ll<code, 8, 4, K>)},
             {&ll_tile_launch<code, R, C, K>, kernel_of(akd::k_qgemm_ll<code, R, C, K>)}}};
        return &t;
    }
};

struct FTable {
    using Fn = FFn;
    template <int code, int K>
    static const TileFns<Fn>* of() {
        constexpr int C = wide_cols(K), R = 128 / C;
        static const TileFns<Fn> t = {{{&f_launch<code>, kernel_of(k_fgemv<code, 1>)},
                                       {&f_tile_launch<code, 2, 4, K>, kernel_of(akd::k_fgemm<code, 2, 4, K>)},
                                       {&f_tile_launch<code, 8, 4, K>, kernel_of(akd::k_fgemm<code, 8, 4, K>)},
                                       {&f_tile_launch<code, R, C, K>, kernel_of(akd::k_fgemm<code, R, C, K>)}}};
        return &t;
    }
};

// The row lengths of the model's quantized matrices. nullptr: no kernels for this one.
template <int code>
const TileFns<LlFn>* ll_fns_of(int K) {
    switch (K) {
        case 256: return LlTable::of<code, 256>();
        case 512: return LlTable::of<code, 512>();
        case 2048: return LlTable::of<code, 2048>();
        case 4096: return LlTable::of<code, 4096>();
        case 8192: return LlTable::of<code, 8192>();
        default: return nullptr;
    }
}

const TileFns<LlFn>* ll_fns(int code, int K) {
    switch (code) {
        case akd::kQtQ8_0: return ll_fns_of<akd::kQtQ8_0>(K);
        case akd::kQtQ4_K: return ll_fns_of<akd::kQtQ4_K>(K);
        case akd::kQtQ5_K: return ll_fns_of<akd::kQtQ5_K>(K);
        case akd::kQtQ6_K: return ll_fns_of<akd::kQtQ6_K>(K);
        case akd::kQtIQ4_XS: return ll_fns_of<akd::kQtIQ4_XS>(K);
        default: return nullptr;
    }
}

// Only rows of kD values occur. Other F32 tensors (the norms) are no products, and load_kernels asks for every tensor.
const TileFns<FFn>* f_fns(int code, int K) {
    if (K != kD) return nullptr;
    switch (code) {
        case akd::kQtF32: return FTable::of<akd::kQtF32, kD>();
        case akd::kQtBF16: return FTable::of<akd::kQtBF16, kD>();
        default: return nullptr;
    }
}

template <int code, int N>
Launcher<GroupFn> group_launcher() {
    return {&group_launch<code, N>, kernel_of(k_expert_gemv_group<code, N>)};
}

template <int N>
Launcher<GroupFn> group_fn(int code) {
    switch (code) {
        case akd::kQtQ8_0: return group_launcher<akd::kQtQ8_0, N>();
        case akd::kQtQ4_K: return group_launcher<akd::kQtQ4_K, N>();
        case akd::kQtQ5_K: return group_launcher<akd::kQtQ5_K, N>();
        case akd::kQtQ6_K: return group_launcher<akd::kQtQ6_K, N>();
        case akd::kQtIQ4_XS: return group_launcher<akd::kQtIQ4_XS, N>();
        default: return {};
    }
}

// ------------------------------------------------------------------------------------------------
// Pinned host memory: token_embd in chunks (halving on failure), staging buffers
// ------------------------------------------------------------------------------------------------

// Pins `rows` rows of `row_bytes`: one allocation if the driver grants it, else chunks halving down to 1 MiB, then
// HYPERBURN_ERR_OOM naming the sizes.
ak_status pin_rows(uint64_t rows, uint64_t row_bytes, PinnedRows* p) {
    const uint64_t total = rows * row_bytes;
    uint64_t chunk_rows = rows;
    const uint64_t min_rows = (1ull << 20) / row_bytes;
    while (true) {
        bool ok = true;
        // Filled below without growing: that could throw and lose a chunk.
        p->chunks.reserve((rows + chunk_rows - 1) / chunk_rows);
        for (uint64_t r = 0; r < rows; r += chunk_rows) {
            const uint64_t n = std::min(chunk_rows, rows - r);
            void* q = try_pin(n * row_bytes);
            if (!q) {
                ok = false;
                break;
            }
            p->chunks.push_back(static_cast<uint8_t*>(q));
        }
        if (ok) {
            p->rows_per_chunk = chunk_rows;
            p->row_bytes = row_bytes;
            p->bytes = total;
            return AK_OK;
        }
        p->release();
        if (chunk_rows <= min_rows) {
            return hyperburn_fail(HYPERBURN_ERR_OOM,
                                "qwen4exp: cannot pin %.1f MiB of host memory for token_embd (refused down to %.1f MiB "
                                "chunks)",
                                total / kMiB, chunk_rows * static_cast<double>(row_bytes) / kMiB);
        }
        chunk_rows = std::max(min_rows, chunk_rows / 2);
    }
}

// ------------------------------------------------------------------------------------------------
// The engine
// ------------------------------------------------------------------------------------------------

std::atomic<bool> g_live{false};  // one instance per process (engine.h)

Q4Engine* E(hyperburn_engine* e) { return reinterpret_cast<Q4Engine*>(e); }

void destroy_engine(Q4Engine* e) {
    if (!e) return;
    e->reads.cancel();
    cudaSetDevice(e->dev);
    // Also after a call that found the GPU stuck (e->stuck): it may have finished since. If it never does, wait_idle
    // gives up after kHostWait, so this ends either way.
    if ((e->stream && !wait_idle(e->stream)) || (e->copy_stream && !wait_idle(e->copy_stream))) {
        std::fprintf(stderr, "qwen4exp: the GPU does not finish its work; its memory is not freed\n");
        e->hy.stand_in.reset();
        e->hy.pool.reset();
        return;
    }
    e->ex.release();
    e->wide.release();
    e->slots.release();
    for (KvTierCache& kc : e->kv_tier) kc.release();
    for (cudaEvent_t ev : {e->ev_ids, e->ev_fill[0], e->ev_fill[1], e->ev_staged[0], e->ev_staged[1]}) {
        if (ev) cudaEventDestroy(ev);
    }
    if (e->copy_stream) cudaStreamDestroy(e->copy_stream);
    if (e->stream) cudaStreamDestroy(e->stream);
    if (e->wblob) cudaFree(e->wblob);
    if (e->arena) cudaFree(e->arena);
    e->embd.release();
    for (void* p : {static_cast<void*>(e->h_rows), static_cast<void*>(e->h_ple_raw), static_cast<void*>(e->h_ids),
                    static_cast<void*>(e->h_pair_ptrs), static_cast<void*>(e->hy.h), static_cast<void*>(e->look.h),
                    static_cast<void*>(e->h_idx_sel), static_cast<void*>(e->h_sel_slots),
                    static_cast<void*>(e->h_tail_slots), static_cast<void*>(e->h_write_slots),
                    static_cast<void*>(e->h_kv_stage), static_cast<void*>(e->h_miss_slots)}) {
        if (p) cudaFreeHost(p);
    }
    delete e;
}

// Dense weights: read through the host I/O into two pinned staging buffers, copied to the blob as they fill.
ak_status load_weights(Q4Engine* e, const WeightPlan& wp) {
    void* stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    ak_status st = pin(kLoadChunk, "weight staging", &stage[0]);
    if (st == AK_OK) st = pin(kLoadChunk, "weight staging", &stage[1]);
    for (cudaEvent_t& x : ev) {
        if (st == AK_OK) st = ck(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    }
    int k = 0;
    for (const auto& [t, mat] : wp.list) {
        if (st != AK_OK) break;
        const uint64_t bytes = tensor_bytes(*t);
        for (uint64_t o = 0; o < bytes && st == AK_OK; o += kLoadChunk) {
            const uint64_t n = std::min<uint64_t>(kLoadChunk, bytes - o);
            st = ck(cudaEventSynchronize(ev[k]));
            if (st == AK_OK) st = read_at(e->io, t->file, t->offset + o, n, stage[k]);
            if (st == AK_OK) st = ck(cudaMemcpyAsync(e->wblob + mat->off + o, stage[k], n, cudaMemcpyHostToDevice, e->stream));
            if (st == AK_OK) st = ck(cudaEventRecord(ev[k], e->stream));
            k ^= 1;
        }
    }
    if (st == AK_OK) st = ck(cudaStreamSynchronize(e->stream));
    cudaStreamSynchronize(e->stream);
    for (cudaEvent_t x : ev) {
        if (x) cudaEventDestroy(x);
    }
    for (void* s : stage) {
        if (s) cudaFreeHost(s);
    }
    return st;
}

ak_status load_embd(Q4Engine* e) {
    const uint64_t rows = e->m.cfg.vocab;
    const uint64_t rb = e->m.embd_row_bytes;
    TRY(pin_rows(rows, rb, &e->embd));
    for (uint64_t r = 0; r < rows; r += e->embd.rows_per_chunk) {
        const uint64_t n = std::min(e->embd.rows_per_chunk, rows - r);
        uint8_t* dst = e->embd.chunks[r / e->embd.rows_per_chunk];
        for (uint64_t o = 0; o < n * rb; o += kLoadChunk) {
            const uint64_t len = std::min<uint64_t>(kLoadChunk, n * rb - o);
            TRY(read_at(e->io, e->m.embd_file, e->m.embd_offset + r * rb + o, len, dst + o));
        }
    }
    return AK_OK;
}

// Adds the recorded stall pairs to stall_ms. Only call it once the compute stream has passed every recorded event
// (after an ev_ids sync or a stream sync).
ak_status flush_stall(Q4Engine& e) {
    ExpertManager& ex = e.ex;
    for (const auto& [a, z] : ex.stall_pairs) {
        float ms = 0.f;
        TRY(ck(cudaEventElapsedTime(&ms, ex.ev_stall[a], ex.ev_stall[z])));
        e.stall_ms += static_cast<double>(ms);
    }
    ex.stall_pairs.clear();
    ex.stall_next = 0;
    return AK_OK;
}

// Records a timing event on the compute stream for the stall measurement; returns its pool index.
ak_status stall_mark(Q4Engine& e, int* at) {
    ExpertManager& ex = e.ex;
    if (ex.stall_next >= static_cast<int>(ex.ev_stall.size())) {
        return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: stall event pool exhausted");
    }
    *at = ex.stall_next++;
    return ck(cudaEventRecord(ex.ev_stall[*at], e.stream));
}

// ---- Passes
//
// Every kernel launched from here on in a pass of up to kMaxCols columns must be in load_kernels.

// The kernels for a launch of ncols columns; gemv_cols limits them. By timing on an RTX 4060, with weights that come
// from VRAM: a few columns take as long as reading the weights, and a tile of few columns wastes nothing on the rest.
Tile gemv_tile(const Q4Engine& e, const Mat& m, int ncols) {
    if (ncols == 1 || e.gemv_nc < 4) return kColumn;
    if (ncols > kMaxCols && m.rows >= 16 && e.gemv_nc >= 8) return kTileWide;
    return ncols >= 4 && m.rows >= 8 ? kTile8x4 : kTile2x4;
}

ak_status check_tile(Tile tile, const Mat& m, int ncols) {
    if (tile_fits(tile, m.rows, m.K, ncols)) return AK_OK;
    return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: no room for tile %d in a product of %d x %d by %d columns",
                        static_cast<int>(tile), m.rows, m.K, ncols);
}

ak_status gemv(const Q4Engine& e, const Mat& m, const int8_t* xq, const float* xd, float* y, int ystride, int ncols) {
    if (m.code == akd::kQtQ8_0) {
        if (m.K % 256 != 0) {
            return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: Q8_0 matrix rows of %d not a multiple of 256",
                                m.K);
        }
        if (e.gemv_nc < 4) {
            k_gemv_s32<1><<<dim3((m.rows + 3) / 4, ncols), 128, 0, e.stream>>>(m.w, xq, xd, y, ystride, m.rows, m.K,
                                                                               ncols);
            return AK_OK;
        }
        if (!launch_q8_0_s32(m.w, xq, xd, y, ystride, m.rows, m.K, ncols, e.stream)) {
            return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: no Q8_0 tensor-core GEMV for rows of %d", m.K);
        }
        return AK_OK;
    }
    const TileFns<LlFn>* t = ll_fns(m.code, m.K);
    if (!t) {
        return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: no q8_1 GEMV for weight code %d, rows of %d", m.code,
                            m.K);
    }
    const Tile tile = gemv_tile(e, m, ncols);
    TRY(check_tile(tile, m, ncols));
    (*t)[tile].launch(m.w, xq, xd, y, ystride, m.rows, m.K, ncols, e.stream);
    return AK_OK;
}

ak_status fgemv(const Q4Engine& e, const Mat& m, const float* x, float* y, int ystride, int ncols) {
    const TileFns<FFn>* t = f_fns(m.code, m.K);
    if (!t) {
        return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: no f32-activation GEMV for weight code %d, rows of %d",
                            m.code, m.K);
    }
    const Tile tile = gemv_tile(e, m, ncols);
    TRY(check_tile(tile, m, ncols));
    (*t)[tile].launch(m.w, x, y, ystride, m.rows, m.K, ncols, e.stream);
    return AK_OK;
}

const float* fp(const Mat& m) { return reinterpret_cast<const float*>(m.w); }

template <bool FUSED>
void launch_hc_up_pre(const Bufs& b, int di_rows, const uint8_t* up, float* inj, int T, cudaStream_t s) {
    switch (T) {
        case 1: k_hc_up_pre<FUSED, 1><<<kD / 32, kHcUpThreads, 0, s>>>(b.y, di_rows, up, b.xn, b.cur, b.cq, b.cd, inj); break;
        case 2: k_hc_up_pre<FUSED, 2><<<kD / 32, kHcUpThreads, 0, s>>>(b.y, di_rows, up, b.xn, b.cur, b.cq, b.cd, inj); break;
        case 3: k_hc_up_pre<FUSED, 3><<<kD / 32, kHcUpThreads, 0, s>>>(b.y, di_rows, up, b.xn, b.cur, b.cq, b.cd, inj); break;
        case 4: k_hc_up_pre<FUSED, 4><<<kD / 32, kHcUpThreads, 0, s>>>(b.y, di_rows, up, b.xn, b.cur, b.cq, b.cd, inj); break;
        case 5: k_hc_up_pre<FUSED, 5><<<kD / 32, kHcUpThreads, 0, s>>>(b.y, di_rows, up, b.xn, b.cur, b.cq, b.cd, inj); break;
        case 6: k_hc_up_pre<FUSED, 6><<<kD / 32, kHcUpThreads, 0, s>>>(b.y, di_rows, up, b.xn, b.cur, b.cq, b.cd, inj); break;
    }
}

// hc_mix (facts §3.2) on T <= kMaxCols columns of R: cur (f32 + q8_1) and, unless null, inj. fused: how the streams are
// averaged (hc_mean); all mixers but the trunk's output head do it so.
ak_status hc_mix(const Q4Engine& e, const float* R, const Mat& norm, const Mat& di, const Mat& up, bool fused,
                 float* inj, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    k_hc_norm<<<dim3(kHc, T), 256, 0, s>>>(R, fp(norm), b.xn, b.xq, b.xd, e.m.cfg.eps);
    TRY(gemv(e, di, b.xq, b.xd, b.y, di.rows, T));
    if (T <= kFusedMaxCols && up.code == kTrunkCode) {
        if (fused) {
            launch_hc_up_pre<true>(b, di.rows, up.w, inj, T, s);
        } else {
            launch_hc_up_pre<false>(b, di.rows, up.w, inj, T, s);
        }
        return AK_OK;
    }
    k_hc_lo<<<T, 256, 0, s>>>(b.y, di.rows, b.loq, b.lod, inj);
    TRY(gemv(e, up, b.loq, b.lod, b.g, kDH, T));
    if (fused) {
        k_hc_pre<true><<<dim3(kD / 256, T), 256, 0, s>>>(b.xn, b.g, b.cur, b.cq, b.cd);
    } else {
        k_hc_pre<false><<<dim3(kD / 256, T), 256, 0, s>>>(b.xn, b.g, b.cur, b.cq, b.cd);
    }
    return AK_OK;
}

using HcMixFn = void (*)(const Bufs&, const float* R, const Mat& norm, const Mat& up, int T, cudaStream_t);

template <int code>
void hc_mix_launch(const Bufs& b, const float* R, const Mat& norm, const Mat& up, int T, cudaStream_t s) {
    k_hc_mix<code><<<hc_mix_grid(T), kHcMixThreads, 0, s>>>(R, b.inv, fp(norm), up.w, b.loq, b.lod, b.cur, b.cq, b.cd,
                                                            T);
}

void hc_mix_tc_launch(const Bufs& b, const float* R, const Mat& norm, const Mat& up, int T, cudaStream_t s) {
    k_hc_mix_tc<<<hc_mix_tc_grid(T), kHcMixTcThreads, 0, s>>>(R, b.inv, fp(norm), up.w, b.loq, b.lod, b.cur, b.cq, b.cd,
                                                              T);
}

HcMixFn hc_mix_fn(int code) {
    switch (code) {
        case akd::kQtQ8_0: return hc_mix_tc_launch;
        case akd::kQtQ4_K: return hc_mix_launch<akd::kQtQ4_K>;
        case akd::kQtQ5_K: return hc_mix_launch<akd::kQtQ5_K>;
        case akd::kQtQ6_K: return hc_mix_launch<akd::kQtQ6_K>;
        case akd::kQtIQ4_XS: return hc_mix_launch<akd::kQtIQ4_XS>;
        default: return nullptr;
    }
}

// hc_mix of a layer's module on more columns. combine: first, k_hc_post of the module before, whose output is in b.blk.
ak_status hc_mix_many(const Q4Engine& e, float* R, bool combine, const Mat& norm, const Mat& di, const Mat& up, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const HcMixFn mix = hc_mix_fn(up.code);
    if (!mix || up.K != kLow) {
        return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: no up_gate kernel for weight code %d, rows of %d",
                            up.code, up.K);
    }
    if (combine) {
        k_hc_add_norm<true><<<dim3(kHc, T), 256, 0, s>>>(R, b.blk, b.inj, fp(norm), b.inv, b.xq, b.xd, e.m.cfg.eps);
    } else {
        k_hc_add_norm<false><<<dim3(kHc, T), 256, 0, s>>>(R, nullptr, nullptr, fp(norm), b.inv, b.xq, b.xd,
                                                          e.m.cfg.eps);
    }
    TRY(gemv(e, di, b.xq, b.xd, b.y, di.rows, T));
    k_hc_lo<<<T, 256, 0, s>>>(b.y, di.rows, b.loq, b.lod, b.inj);
    mix(b, R, norm, up, T, s);
    return AK_OK;
}

ak_status gdn_block(Q4Engine& e, int layer, int T, bool save, const Snaps& snaps) {
    const Layer& L = e.m.layers[layer];
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    TRY(gemv(e, L.qkvz, b.cq, b.cd, b.qkvz, kQkvz, T));
    TRY(gemv(e, L.ba, b.cq, b.cd, gdn_ba(e, layer), 2 * kHv, T));
    if (save) {
        launch_gdn_state(e, layer, 0, T, true);
    } else {
        launch_with_snaps(e, layer, T, snaps, [&](int c0, int n) { launch_gdn_state(e, layer, c0, n, false); });
    }
    k_gdn_gated_norm<<<dim3(kHv, T), 128, 0, s>>>(b.o, b.qkvz, fp(L.ssm_norm), b.oq, b.od, e.m.cfg.eps);
    return gemv(e, L.ssm_out, b.oq, b.od, b.blk, kD, T);
}

// §3.8: the QSA indexer's keys of T columns, whose mixed input is in b.cur: always computed and cached from token 0 on.
// The blocks of 4 tokens that they complete are pooled from `raw` and the ring, any interior snapshots save their 0..3
// open-block raw keys, and the tail is stored into the 32-entry ring. raw: scratch [T][kIdxHd].
ak_status indexer_keys(const Q4Engine& e, const Layer& L, int layer, int T, int pos0, float* raw,
                       const Snaps& snaps = {}) {
    cudaStream_t s = e.stream;
    TRY(fgemv(e, L.idx_k_proj, e.b.cur, raw, kIdxHd, T));
    const int b_start = pos0 / kIdxPool;
    const int b_end = (pos0 + T) / kIdxPool;
    if (b_end > b_start) {
        const int nb = b_end - b_start;
        k_idx_pool_ring<<<(nb + 3) / 4, 128, 0, s>>>(raw, L.idx_k_raw, fp(L.idx_k_norm), L.idx_k_pool, pos0, b_start,
                                                     nb, e.m.cfg.eps, e.m.cfg.theta_scale);
    }
    for (const hyperburn_snap& sn : snaps) {
        const int abs_pos = pos0 + sn.pos;
        if ((abs_pos & (kIdxPool - 1)) != 0) {
            k_idx_save_from_pass<<<1, 256, 0, s>>>(raw, L.idx_k_raw, idx_in_slot(e, sn.slot, layer), pos0, abs_pos);
        }
    }
    const int keep = std::min(T, kIdxRawRing);
    const size_t n = static_cast<size_t>(keep) * kIdxHd;
    k_idx_store_ring<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(raw, L.idx_k_raw, pos0, T);
    return AK_OK;
}

template <int MODE>
void launch_attn_prep_mode(const float* qg, const float* kin, const float* vin, const float* qw, const float* kw,
                           float* qf, KvMut kv, int T, int pos0, float eps, float theta_scale, cudaStream_t s) {
    k_attn_prep_kv<MODE><<<dim3((kHq + kHkv + 7) / 8, T), 256, 0, s>>>(qg, kin, vin, qw, kw, qf, kv, pos0, eps,
                                                                        theta_scale);
}

template <int MODE>
void launch_attn_keys_mode(const float* kin, const float* vin, const float* kw, KvMut kv, int T, int pos0, float eps,
                           float theta_scale, cudaStream_t s) {
    k_attn_keys_kv<MODE><<<T, 32 * kHkv, 0, s>>>(kin, vin, kw, kv, pos0, eps, theta_scale);
}

template <int MODE>
void launch_attn_dense_mode(const float* qf, KvView kv, const float* qg, float* ya, int c_dense, int pos0, bool wide,
                            cudaStream_t s) {
    if (wide) {
        k_attn_columns_kv<false, MODE><<<dim3(kHkv, c_dense), 256, 0, s>>>(qf, kv, qg, nullptr, ya, pos0);
    } else {
        k_attn_kv<MODE><<<dim3(kHq / kAttnNr, c_dense), 256, 0, s>>>(qf, kv, qg, ya, pos0);
    }
}

template <int MODE>
void launch_attn_sparse_mode(const float* qf, KvView kv, const float* qg, const int* sel, float* ya, int bn, int bp,
                             cudaStream_t s) {
    k_attn_columns_kv<true, MODE><<<dim3(kHkv, bn), 256, 0, s>>>(qf, kv, qg, sel, ya, bp);
}

template <int MODE>
void launch_attn_prep_tiered_mode(const float* qg, const float* kin, const float* vin, const float* qw, const float* kw,
                                  float* qf, uint8_t* blocks, const int* write_slots, int b0, int T, int pos0,
                                  float eps, float theta_scale, cudaStream_t s) {
    k_attn_prep_tiered<MODE><<<dim3((kHq + kHkv + 7) / 8, T), 256, 0, s>>>(qg, kin, vin, qw, kw, qf, blocks,
                                                                           write_slots, b0, pos0, eps, theta_scale);
}

template <int MODE>
void launch_attn_keys_tiered_mode(const float* kin, const float* vin, const float* kw, uint8_t* blocks,
                                  const int* write_slots, int b0, int T, int pos0, float eps, float theta_scale,
                                  cudaStream_t s) {
    k_attn_keys_tiered<MODE><<<T, 32 * kHkv, 0, s>>>(kin, vin, kw, blocks, write_slots, b0, pos0, eps, theta_scale);
}

template <int MODE>
void launch_attn_dense_tiered_mode(const float* qf, const uint8_t* blocks, const float* qg, float* ya, int c_dense,
                                   int pos0, bool wide, cudaStream_t s) {
    if (wide) {
        k_attn_columns_tiered<false, MODE><<<dim3(kHkv, c_dense), 256, 0, s>>>(qf, blocks, qg, nullptr, nullptr, ya,
                                                                               pos0);
    } else {
        k_attn_dense_tiered<MODE><<<dim3(kHq / kAttnNr, c_dense), 256, 0, s>>>(qf, blocks, qg, ya, pos0);
    }
}

template <int MODE>
void launch_attn_sparse_tiered_mode(const float* qf, const uint8_t* blocks, const float* qg, const int* sel_slots,
                                    const int* tail_slots, float* ya, int bn, int bp, cudaStream_t s) {
    k_attn_columns_tiered<true, MODE><<<dim3(kHkv, bn), 256, 0, s>>>(qf, blocks, qg, sel_slots, tail_slots, ya, bp);
}

// Writes T columns of K/V (and Q if prep_q) into tiered VRAM block slots and mirrors any dynamic
// blocks (>= kKvDenseBlocks) to pinned RAM. Preserves earlier sub-tokens when (pos0 & 3) != 0.
ak_status kv_tier_write(Q4Engine& e, const Layer& L, int layer, bool prep_q, const float* qg, const float* kin,
                        const float* vin, float* qf, int T, int pos0) {
    KvTierCache& kc = e.kv_tier[layer];
    cudaStream_t s = e.stream;
    int* h_ws = e.h_write_slots + static_cast<size_t>(kc.attn_idx) * e.kv_write_cap;
    int* d_ws = e.b.kv_write_slots + static_cast<size_t>(kc.attn_idx) * e.kv_write_cap;
    const int block_u4 = static_cast<int>(kc.block_bytes / 16);
    const int max_blks = std::min({kc.n_dyn, e.kv_write_cap, kKvStageBlocks});
    const int max_tok = std::max(1, (max_blks - 1) * kIdxPool);
    for (int off = 0; off < T; off += max_tok) {
        if (off > 0) TRY(ck(cudaStreamSynchronize(s)));
        const int n = std::min(max_tok, T - off);
        const int p0 = pos0 + off;
        const int b0 = p0 >> 2;
        const int b1 = (p0 + n - 1) >> 2;
        const int nw = b1 - b0 + 1;
        ++kc.epoch;
        for (int i = 0; i < nw; ++i) {
            const int blk = b0 + i;
            bool missed = false;
            const int slot = kc.pin_block(blk, &missed);
            if (slot < 0) return hyperburn_fail(HYPERBURN_ERR_OOM, "qwen4exp: tiered KV write cache full");
            h_ws[i] = slot;
            if (missed && i == 0 && ((p0 & (kIdxPool - 1)) != 0)) {
                TRY(ck(cudaMemcpyAsync(kc.vram + static_cast<size_t>(slot) * kc.block_bytes,
                                       kc.host + static_cast<size_t>(blk - kKvDenseBlocks) * kc.block_bytes,
                                       kc.block_bytes, cudaMemcpyHostToDevice, s)));
            }
        }
        TRY(ck(cudaMemcpyAsync(d_ws, h_ws, sizeof(int) * nw, cudaMemcpyHostToDevice, s)));
        const float* kin_c = kin + static_cast<size_t>(off) * kHkv * kHd;
        const float* vin_c = vin + static_cast<size_t>(off) * kHkv * kHd;
        if (prep_q) {
            const float* qg_c = qg + static_cast<size_t>(off) * kHq * 2 * kHd;
            float* qf_c = qf + static_cast<size_t>(off) * kHq * kHd;
            if (e.kv_mode == kKvFp16) {
                launch_attn_prep_tiered_mode<kKvFp16>(qg_c, kin_c, vin_c, fp(L.q_norm), fp(L.k_norm), qf_c, L.kv_blocks,
                                                      d_ws, b0, n, p0, e.m.cfg.eps, e.m.cfg.theta_scale, s);
            } else if (e.kv_mode == kKv8) {
                launch_attn_prep_tiered_mode<kKv8>(qg_c, kin_c, vin_c, fp(L.q_norm), fp(L.k_norm), qf_c, L.kv_blocks,
                                                   d_ws, b0, n, p0, e.m.cfg.eps, e.m.cfg.theta_scale, s);
            } else {
                launch_attn_prep_tiered_mode<kKvK8V4>(qg_c, kin_c, vin_c, fp(L.q_norm), fp(L.k_norm), qf_c, L.kv_blocks,
                                                      d_ws, b0, n, p0, e.m.cfg.eps, e.m.cfg.theta_scale, s);
            }
        } else {
            if (e.kv_mode == kKvFp16) {
                launch_attn_keys_tiered_mode<kKvFp16>(kin_c, vin_c, fp(L.k_norm), L.kv_blocks, d_ws, b0, n, p0,
                                                      e.m.cfg.eps, e.m.cfg.theta_scale, s);
            } else if (e.kv_mode == kKv8) {
                launch_attn_keys_tiered_mode<kKv8>(kin_c, vin_c, fp(L.k_norm), L.kv_blocks, d_ws, b0, n, p0,
                                                   e.m.cfg.eps, e.m.cfg.theta_scale, s);
            } else {
                launch_attn_keys_tiered_mode<kKvK8V4>(kin_c, vin_c, fp(L.k_norm), L.kv_blocks, d_ws, b0, n, p0,
                                                      e.m.cfg.eps, e.m.cfg.theta_scale, s);
            }
        }
        // Mirror dynamic blocks to pinned RAM in one batched D2H transfer (or a single direct copy for 1 block).
        const int b_dyn0 = std::max(b0, kKvDenseBlocks);
        const int n_dyn_wr = b1 - b_dyn0 + 1;
        if (n_dyn_wr == 1) {
            const int i = b_dyn0 - b0;
            TRY(ck(cudaMemcpyAsync(kc.host + static_cast<size_t>(b_dyn0 - kKvDenseBlocks) * kc.block_bytes,
                                   kc.vram + static_cast<size_t>(h_ws[i]) * kc.block_bytes, kc.block_bytes,
                                   cudaMemcpyDeviceToHost, s)));
        } else if (n_dyn_wr > 1) {
            const int i0 = b_dyn0 - b0;
            k_kv_gather<<<n_dyn_wr, 256, 0, s>>>(L.kv_blocks, e.b.kv_stage, d_ws + i0, block_u4);
            TRY(ck(cudaMemcpyAsync(kc.host + static_cast<size_t>(b_dyn0 - kKvDenseBlocks) * kc.block_bytes,
                                   e.b.kv_stage, static_cast<size_t>(n_dyn_wr) * kc.block_bytes,
                                   cudaMemcpyDeviceToHost, s)));
        }
    }
    return AK_OK;
}

// Sparse attention over one kIdxBatch of columns when KV is RAM-tiered: reads back the GPU-selected
// logical blocks, sub-batches columns so each sub-batch fits in `kc.n_dyn` dynamic slots, fetches
// missing blocks from pinned RAM via batched H2D + k_kv_scatter, and launches k_attn_columns_tiered.
ak_status kv_tier_sparse_batch(Q4Engine& e, const Layer& L, int layer, const float* qfc, const float* qgc, float* yac,
                               int bn, int bp) {
    KvTierCache& kc = e.kv_tier[layer];
    cudaStream_t s = e.stream;
    const int block_u4 = static_cast<int>(kc.block_bytes / 16);
    TRY(ck(cudaMemcpyAsync(e.h_idx_sel, e.b.idx_sel, sizeof(int) * bn * kIdxTopBlocks, cudaMemcpyDeviceToHost, s)));
    TRY(ck(cudaStreamSynchronize(s)));

    std::vector<int>& col_blks = e.kv_col_blks;
    std::vector<std::pair<int, int>>& misses = e.kv_misses;
    int sub0 = 0;
    while (sub0 < bn) {
        if (++e.kv_seen_gen == 0) {
            std::fill(e.kv_seen_mark.begin(), e.kv_seen_mark.end(), 0ull);
            e.kv_seen_gen = 1;
        }
        const uint64_t gen = e.kv_seen_gen;
        int unique_dyn = 0;
        int sub1 = sub0;
        for (int c = sub0; c < bn; ++c) {
            col_blks.clear();
            const int* sel_c = e.h_idx_sel + static_cast<size_t>(c) * kIdxTopBlocks;
            for (int i = 0; i < kIdxTopBlocks; ++i) {
                const int blk = sel_c[i];
                if (blk >= kKvDenseBlocks && e.kv_seen_mark[blk] != gen) col_blks.push_back(blk);
            }
            const int tail = (bp + c + 1) & (kIdxPool - 1);
            if (tail > 0) {
                const int tail_blk = (bp + c) >> 2;
                if (tail_blk >= kKvDenseBlocks && e.kv_seen_mark[tail_blk] != gen) col_blks.push_back(tail_blk);
            }
            int added = 0;
            for (const int blk : col_blks) {
                if (e.kv_seen_mark[blk] != gen) {
                    e.kv_seen_mark[blk] = gen;
                    ++added;
                }
            }
            if (c > sub0 && unique_dyn + added > kc.n_dyn) {
                break;
            }
            unique_dyn += added;
            sub1 = c + 1;
        }

        const int sub_n = sub1 - sub0;
        ++kc.epoch;
        misses.clear();
        for (int c = sub0; c < sub1; ++c) {
            const int* sel_c = e.h_idx_sel + static_cast<size_t>(c) * kIdxTopBlocks;
            int* dst_c = e.h_sel_slots + static_cast<size_t>(c - sub0) * kIdxTopBlocks;
            for (int i = 0; i < kIdxTopBlocks; ++i) {
                bool missed = false;
                const int slot = kc.pin_block(sel_c[i], &missed);
                if (slot < 0) return hyperburn_fail(HYPERBURN_ERR_OOM, "qwen4exp: tiered KV read cache full");
                dst_c[i] = slot;
                if (missed) misses.emplace_back(sel_c[i], slot);
            }
            const int tail = (bp + c + 1) & (kIdxPool - 1);
            if (tail > 0) {
                const int tail_blk = (bp + c) >> 2;
                bool missed = false;
                const int slot = kc.pin_block(tail_blk, &missed);
                if (slot < 0) return hyperburn_fail(HYPERBURN_ERR_OOM, "qwen4exp: tiered KV tail cache full");
                e.h_tail_slots[c - sub0] = slot;
                if (missed) misses.emplace_back(tail_blk, slot);
            } else {
                e.h_tail_slots[c - sub0] = 0;
            }
        }
        const size_t n_miss = misses.size();
        if (n_miss > 0 && n_miss <= 4) {
            for (const auto& [blk, slot] : misses) {
                TRY(ck(cudaMemcpyAsync(kc.vram + static_cast<size_t>(slot) * kc.block_bytes,
                                       kc.host + static_cast<size_t>(blk - kKvDenseBlocks) * kc.block_bytes,
                                       kc.block_bytes, cudaMemcpyHostToDevice, s)));
            }
        } else if (n_miss > 4) {
            for (size_t m0 = 0; m0 < n_miss; m0 += kKvStageBlocks) {
                if (m0 > 0) TRY(ck(cudaStreamSynchronize(s)));
                const size_t mn = std::min<size_t>(kKvStageBlocks, n_miss - m0);
                for (size_t j = 0; j < mn; ++j) {
                    const auto [blk, slot] = misses[m0 + j];
                    std::memcpy(e.h_kv_stage + j * kc.block_bytes,
                                kc.host + static_cast<size_t>(blk - kKvDenseBlocks) * kc.block_bytes, kc.block_bytes);
                    e.h_miss_slots[j] = slot;
                }
                TRY(ck(cudaMemcpyAsync(e.b.kv_stage, e.h_kv_stage, mn * kc.block_bytes, cudaMemcpyHostToDevice, s)));
                TRY(ck(cudaMemcpyAsync(e.b.kv_miss_slots, e.h_miss_slots, mn * sizeof(int), cudaMemcpyHostToDevice,
                                       s)));
                k_kv_scatter<<<static_cast<unsigned>(mn), 256, 0, s>>>(e.b.kv_stage, L.kv_blocks, e.b.kv_miss_slots,
                                                                       block_u4);
            }
        }
        TRY(ck(cudaMemcpyAsync(e.b.idx_sel, e.h_sel_slots, sizeof(int) * sub_n * kIdxTopBlocks,
                               cudaMemcpyHostToDevice, s)));
        TRY(ck(cudaMemcpyAsync(e.b.kv_tail_slots, e.h_tail_slots, sizeof(int) * sub_n, cudaMemcpyHostToDevice, s)));
        const float* qf_s = qfc + static_cast<size_t>(sub0) * kHq * kHd;
        const float* qg_s = qgc + static_cast<size_t>(sub0) * kHq * 2 * kHd;
        float* ya_s = yac + static_cast<size_t>(sub0) * kHq * kHd;
        if (e.kv_mode == kKvFp16) {
            launch_attn_sparse_tiered_mode<kKvFp16>(qf_s, L.kv_blocks, qg_s, e.b.idx_sel, e.b.kv_tail_slots, ya_s,
                                                    sub_n, bp + sub0, s);
        } else if (e.kv_mode == kKv8) {
            launch_attn_sparse_tiered_mode<kKv8>(qf_s, L.kv_blocks, qg_s, e.b.idx_sel, e.b.kv_tail_slots, ya_s, sub_n,
                                                 bp + sub0, s);
        } else {
            launch_attn_sparse_tiered_mode<kKvK8V4>(qf_s, L.kv_blocks, qg_s, e.b.idx_sel, e.b.kv_tail_slots, ya_s,
                                                    sub_n, bp + sub0, s);
        }
        if (sub1 < bn) TRY(ck(cudaStreamSynchronize(s)));
        sub0 = sub1;
    }
    return AK_OK;
}

ak_status attn_block(Q4Engine& e, const Layer& L, int layer, int T, int pos0, const Snaps& snaps = {}) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    float* qg = b.g;  // free once the mix is done
    float* kin = b.qkvz;
    float* vin = kin + static_cast<size_t>(T) * kHkv * kHd;
    float* idx_kraw = vin + static_cast<size_t>(T) * kHkv * kHd;
    float* idx_q = idx_kraw + static_cast<size_t>(T) * kIdxHd;
    static_assert(2 * kHkv * kHd + kIdxHd + kIdxHq * kIdxHd <= kQkvz, "b.qkvz holds k, v, idx_kraw, idx_q");
    float* qf = b.o;
    float* ya = b.conv;

    TRY(check_reserved(e, pos0 + T));
    TRY(indexer_keys(e, L, layer, T, pos0, idx_kraw, snaps));
    TRY(gemv(e, L.q, b.cq, b.cd, qg, kHq * 2 * kHd, T));
    TRY(gemv(e, L.k, b.cq, b.cd, kin, kHkv * kHd, T));
    TRY(gemv(e, L.v, b.cq, b.cd, vin, kHkv * kHd, T));
    if (e.kv_tiered) {
        TRY(kv_tier_write(e, L, layer, true, qg, kin, vin, qf, T, pos0));
    } else {
        const KvMut kvm = L.kv_mut();
        if (e.kv_mode == kKvFp16) {
            launch_attn_prep_mode<kKvFp16>(qg, kin, vin, fp(L.q_norm), fp(L.k_norm), qf, kvm, T, pos0, e.m.cfg.eps,
                                           e.m.cfg.theta_scale, s);
        } else if (e.kv_mode == kKv8) {
            launch_attn_prep_mode<kKv8>(qg, kin, vin, fp(L.q_norm), fp(L.k_norm), qf, kvm, T, pos0, e.m.cfg.eps,
                                        e.m.cfg.theta_scale, s);
        } else {
            launch_attn_prep_mode<kKvK8V4>(qg, kin, vin, fp(L.q_norm), fp(L.k_norm), qf, kvm, T, pos0, e.m.cfg.eps,
                                           e.m.cfg.theta_scale, s);
        }
    }

    // Ranks <= 2050 see <= 512 completed blocks (mathematically dense); ranks >= 2051 attend sparsely.
    constexpr int kSparseFirstRank = kIdxTopBlocks * kIdxPool + (kIdxPool - 1);  // 2051
    const int c_dense = std::min(T, std::max(0, kSparseFirstRank - pos0));
    if (c_dense > 0) {
        const bool wide = T > kMaxCols;
        if (e.kv_tiered) {
            if (e.kv_mode == kKvFp16) {
                launch_attn_dense_tiered_mode<kKvFp16>(qf, L.kv_blocks, qg, ya, c_dense, pos0, wide, s);
            } else if (e.kv_mode == kKv8) {
                launch_attn_dense_tiered_mode<kKv8>(qf, L.kv_blocks, qg, ya, c_dense, pos0, wide, s);
            } else {
                launch_attn_dense_tiered_mode<kKvK8V4>(qf, L.kv_blocks, qg, ya, c_dense, pos0, wide, s);
            }
        } else {
            const KvView kvv = L.kv_view();
            if (e.kv_mode == kKvFp16) {
                launch_attn_dense_mode<kKvFp16>(qf, kvv, qg, ya, c_dense, pos0, wide, s);
            } else if (e.kv_mode == kKv8) {
                launch_attn_dense_mode<kKv8>(qf, kvv, qg, ya, c_dense, pos0, wide, s);
            } else {
                launch_attn_dense_mode<kKvK8V4>(qf, kvv, qg, ya, c_dense, pos0, wide, s);
            }
        }
    }
    const int n_sparse = T - c_dense;
    if (n_sparse > 0) {
        const int pos_s = pos0 + c_dense;
        TRY(fgemv(e, L.idx_q_proj, b.cur + static_cast<size_t>(c_dense) * kD, idx_q, kIdxHq * kIdxHd, n_sparse));
        k_idx_q_prep<<<dim3(kIdxHq, n_sparse), 32, 0, s>>>(idx_q, fp(L.idx_q_norm), pos_s, e.m.cfg.eps,
                                                           e.m.cfg.theta_scale);
        const int score_stride = e.max_seq / kIdxPool;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(kIdxHd));
        for (int c0 = 0; c0 < n_sparse; c0 += kIdxBatch) {
            const int bn = std::min(kIdxBatch, n_sparse - c0);
            const int bp = pos_s + c0;
            launch_idx_score(idx_q + static_cast<size_t>(c0) * kIdxHq * kIdxHd, L.idx_k_pool, b.idx_scores,
                             score_stride, bp, bn, inv_sqrt_hd, s);
            k_idx_topk<<<bn, kIdxTopBlocks, 0, s>>>(b.idx_scores, score_stride, b.idx_sel, bp);
            const float* qfc = qf + static_cast<size_t>(c_dense + c0) * kHq * kHd;
            const float* qgc = qg + static_cast<size_t>(c_dense + c0) * kHq * 2 * kHd;
            float* yac = ya + static_cast<size_t>(c_dense + c0) * kHq * kHd;
            if (e.kv_tiered) {
                TRY(kv_tier_sparse_batch(e, L, layer, qfc, qgc, yac, bn, bp));
            } else {
                const KvView kvv = L.kv_view();
                if (e.kv_mode == kKvFp16) {
                    launch_attn_sparse_mode<kKvFp16>(qfc, kvv, qgc, b.idx_sel, yac, bn, bp, s);
                } else if (e.kv_mode == kKv8) {
                    launch_attn_sparse_mode<kKv8>(qfc, kvv, qgc, b.idx_sel, yac, bn, bp, s);
                } else {
                    launch_attn_sparse_mode<kKvK8V4>(qfc, kvv, qgc, b.idx_sel, yac, bn, bp, s);
                }
            }
        }
    }

    const size_t n = static_cast<size_t>(T) * kHq * kHd;
    k_quant<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(ya, b.oq, b.od, n);
    return gemv(e, L.o, b.oq, b.od, b.blk, kD, T);
}

// The launches of a group of experts in a pass of few columns, straight into ybuf: gate + up, activation and down over
// the layer's pairs, with the weights b.pair_ptrs names when they run (null: the pair is left out).
struct ExpertGroup {
    Launcher<GroupFn> gate_up, up, down;  // without `up`, gate_up computes both matrices
};

ak_status expert_group_of(const Layer& L, ExpertGroup* g) {
    const bool fused = L.e_gate.code == L.e_up.code;
    g->gate_up = fused ? group_fn<2>(L.e_gate.code) : group_fn<1>(L.e_gate.code);
    g->up = fused ? Launcher<GroupFn>{} : group_fn<1>(L.e_up.code);
    g->down = group_fn<1>(L.e_down.code);
    if (!g->gate_up.launch || !(fused || g->up.launch) || !g->down.launch) {
        return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: no grouped q8_1 GEMV for weight codes %d, %d, %d",
                            L.e_gate.code, L.e_up.code, L.e_down.code);
    }
    return AK_OK;
}

void launch_group(const Q4Engine& e, const Layer& L, const ExpertGroup& g, int pairs) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const ExpertLayout at = expert_layout(L);
    g.gate_up.launch(b.pair_ptrs, 0, at.up, kNUsed, b.cq, b.cd, b.eg, b.eu, kFf, kD, pairs, s);
    if (g.up.launch) g.up.launch(b.pair_ptrs, at.up, 0, kNUsed, b.cq, b.cd, b.eu, nullptr, kFf, kD, pairs, s);
    k_swiglu_expert_group<<<dim3(kFf / 256, pairs), 256, 0, s>>>(b.pair_ptrs, b.eg, b.eu, b.esq, b.esd);
    g.down.launch(b.pair_ptrs, at.down, 0, 1, b.esq, b.esd, b.ybuf, nullptr, kD, kFf, pairs, s);
}

// The launches that run the shared expert and T <= kFusedMaxCols columns' routed experts at once (qwen4exp_fused.cuh):
// in, activation and down, in place of launch_shared_expert and launch_group.
using ExpertsFn = void (*)(const Q4Engine&, const Layer&);

struct FusedExperts {
    Launcher<ExpertsFn> in, down;
};

template <int code, int NC>
void experts_in_launch(const Q4Engine& e, const Layer& L) {
    const Bufs& b = e.b;
    k_experts_in<code, NC><<<kSharedInBlocks + NC * routed_blocks(code, 2, kFf), kFusedThreads, 0, e.stream>>>(
        b.cur, b.cq, b.cd, L.sh_gate_inp.w, L.sh_gate.w, L.sh_up.w, b.sg, b.gs, b.us, b.pair_ptrs, b.vram_groups,
        b.n_vram_groups, expert_layout(L).up, b.eg, b.eu);
}

template <int code, int NC>
void experts_down_launch(const Q4Engine& e, const Layer& L) {
    const Bufs& b = e.b;
    k_experts_down<code, NC><<<kSharedDownBlocks + NC * routed_blocks(code, 1, kD), kFusedThreads, 0, e.stream>>>(
        L.sh_down.w, b.swq, b.swd, b.sh, b.pair_ptrs, b.vram_groups, b.n_vram_groups, expert_layout(L).down, b.esq,
        b.esd, b.ybuf);
}

template <int code, int NC>
FusedExperts fused_experts_launchers() {
    return {{&experts_in_launch<code, NC>, kernel_of(k_experts_in<code, NC>)},
            {&experts_down_launch<code, NC>, kernel_of(k_experts_down<code, NC>)}};
}

template <int code>
FusedExperts fused_experts_nc(int T) {
    switch (T) {
        case 1: return fused_experts_launchers<code, 1>();
        case 2: return fused_experts_launchers<code, 2>();
        case 3: return fused_experts_launchers<code, 3>();
        case 4: return fused_experts_launchers<code, 4>();
        case 5: return fused_experts_launchers<code, 5>();
        case 6: return fused_experts_launchers<code, 6>();
        default: return {};
    }
}

FusedExperts fused_experts_fns(int code, int T) {
    switch (code) {
        case akd::kQtQ8_0: return fused_experts_nc<akd::kQtQ8_0>(T);
        case akd::kQtQ4_K: return fused_experts_nc<akd::kQtQ4_K>(T);
        case akd::kQtQ5_K: return fused_experts_nc<akd::kQtQ5_K>(T);
        case akd::kQtQ6_K: return fused_experts_nc<akd::kQtQ6_K>(T);
        case akd::kQtIQ4_XS: return fused_experts_nc<akd::kQtIQ4_XS>(T);
        default: return {};
    }
}

// False if the layer has formats or width these kernels are not made for.
bool fused_experts_of(const Layer& L, int T, FusedExperts* f) {
    if (T < 1 || T > kFusedMaxCols || L.sh_gate_inp.code != akd::kQtF32 || L.sh_gate.code != kTrunkCode ||
        L.sh_up.code != kTrunkCode || L.sh_down.code != kTrunkCode || L.e_gate.code != L.e_up.code) {
        return false;
    }
    *f = {fused_experts_fns(L.e_gate.code, T).in, fused_experts_fns(L.e_down.code, T).down};
    return f->in.launch && f->down.launch;
}

void launch_fused_experts(const Q4Engine& e, const Layer& L, const FusedExperts& f, int T) {
    const Bufs& b = e.b;
    const int pairs = T * kNUsed;
    f.in.launch(e, L);
    k_experts_act<<<dim3(kFf / 256, pairs + T), 256, 0, e.stream>>>(b.gs, b.us, b.swq, b.swd, b.pair_ptrs, b.eg, b.eu,
                                                                    b.esq, b.esd, pairs);
    f.down.launch(e, L);
}

// Runs one group of a layer's experts on every column that chose them (T <= kMaxCols). weights[x] is expert x's place
// in VRAM, null if x is not in this group (its pairs are left to another one). group numbers the layer's groups from
// 0: each has a host table of its own, because its copy may still be queued when the next one is filled.
ak_status expert_group(const Q4Engine& e, const Layer& L, int T, int group,
                       const std::array<const uint8_t*, kNExp>& weights) {
    if (group >= kMaxGroups) {
        return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: more than %d groups of experts in a layer", kMaxGroups);
    }
    ExpertGroup g;
    TRY(expert_group_of(L, &g));
    const int pairs = T * kNUsed;
    const uint8_t** h = e.h_pair_ptrs + static_cast<size_t>(group) * kMaxPairs;
    for (int p = 0; p < pairs; ++p) h[p] = weights[e.h_ids[p]];
    TRY(ck(cudaMemcpyAsync(e.b.pair_ptrs, h, sizeof(const uint8_t*) * pairs, cudaMemcpyHostToDevice, e.stream)));
    launch_group(e, L, g, pairs);
    return AK_OK;
}

ak_status launch_router(const Q4Engine& e, const Layer& L, int T) {
    TRY(fgemv(e, L.router, e.b.cur, e.b.rlog, kNExp, T));
    k_router<<<T, 32, 0, e.stream>>>(e.b.rlog, e.b.ids, e.b.wts);
    return AK_OK;
}

// The end of a MoE layer: the sum of its experts into blk and, unless the next hc_mix_many does it, the combine (facts
// §3.3) into R.
void launch_moe_out(const Q4Engine& e, int T, bool combine = true) {
    const Bufs& b = e.b;
    k_moe_reduce<<<dim3(kD / 256, T), 256, 0, e.stream>>>(b.ybuf, b.wts, b.sh, b.sg, b.blk);
    if (combine) k_hc_post<<<dim3(kDH / 256, T), 256, 0, e.stream>>>(b.R, b.blk, b.inj);
}

ak_status launch_shared_products(const Q4Engine& e, const Layer& L, int T) {
    const Bufs& b = e.b;
    TRY(gemv(e, L.sh_gate, b.cq, b.cd, b.gs, kFf, T));
    TRY(gemv(e, L.sh_up, b.cq, b.cd, b.us, kFf, T));
    k_swiglu<<<dim3(kFf / 256, T), 256, 0, e.stream>>>(b.gs, b.us, b.swq, b.swd, kFf);
    return gemv(e, L.sh_down, b.swq, b.swd, b.sh, kD, T);
}

ak_status launch_shared_expert(const Q4Engine& e, const Layer& L, int T) {
    TRY(fgemv(e, L.sh_gate_inp, e.b.cur, e.b.sg, 1, T));
    return launch_shared_products(e, L, T);
}

// The experts of one column that are too large for the VRAM cache (slot_bytes). They are copied for this column alone,
// behind its outputs in ybuf: in groups, if there is no room for all at once. The copies are on the compute stream, so
// a group overwrites the one before only after that was computed.
ak_status uncached_experts(Q4Engine& e, const Layer& L, int layer, const std::vector<int>& used) {
    ExpertManager& ex = e.ex;
    const uint64_t eb = layer_expert_bytes(L), outputs = sizeof(float) * kNUsed * kD;
    const size_t fit = static_cast<size_t>((ybuf_bytes(e.m, kMaxCols) - outputs) / eb);
    for (size_t first = 0; first < used.size(); first += fit) {
        std::array<const uint8_t*, kNExp> weights{};
        for (size_t i = first; i < std::min(first + fit, used.size()); ++i) {
            const int x = used[i];
            const size_t key = ExpertManager::key(layer, x);
            ex.touch(key, e.lfu_age);
            const uint8_t* ram = ex.ram.find(key);
            const int tier = ram ? HYPERBURN_TIER_RAM : HYPERBURN_TIER_FILE;
            const int fi = ex.fstage_next;
            ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
            TRY(ck(cudaEventSynchronize(ex.ev_fstage_done[fi])));
            if (ram) {
                stage_ram(ex, key, eb, fi);
            } else {
                TRY(read_expert(e.io, L, x, ex.h_fstage[fi]));
            }
            uint8_t* dst = reinterpret_cast<uint8_t*>(e.b.ybuf) + outputs + (i - first) * eb;
            TRY(ck(cudaMemcpyAsync(dst, ex.h_fstage[fi], eb, cudaMemcpyHostToDevice, e.stream)));
            TRY(ck(cudaEventRecord(ex.ev_fstage_done[fi], e.stream)));
            weights[x] = dst;
            count_uses(e, layer, tier, 1);
            e.bytes_in[tier] += eb;
        }
        TRY(expert_group(e, L, 1, static_cast<int>(first / fit), weights));
    }
    return AK_OK;
}

// MoE + shared expert (facts §3.9) of a pass of up to kMaxCols columns with every expert on the GPU: VRAM slot cache
// (LFU with aging) + RAM tier + file-tier reads, all H2D copies on copy_stream with event sync before the experts'
// GEMVs. The experts run in groups (expert_group).
ak_status moe_block(Q4Engine& e, const Layer& L, int layer, int T) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    cudaStream_t cs = e.copy_stream;
    ExpertManager& ex = e.ex;
    TRY(launch_router(e, L, T));
    TRY(ck(cudaMemcpyAsync(e.h_ids, b.ids, sizeof(int) * T * kNUsed, cudaMemcpyDeviceToHost, s)));
    TRY(ck(cudaEventRecord(e.ev_ids, s)));
    // Shared expert runs on GPU while the CPU groups router ids and schedules H2D expert copies.
    TRY(launch_shared_expert(e, L, T));
    // The compute stream has passed the previous layer's stall events (they precede ev_ids on it), and the waves of a
    // wide pass before this one.
    TRY(ck(cudaEventSynchronize(e.ev_ids)));
    TRY(flush_stall(e));

    std::array<int, kNExp> count{};  // columns per expert
    for (int i = 0; i < T * kNUsed; ++i) {
        const int ex_id = e.h_ids[i];
        TRY(check_expert_id(ex_id));
        ++count[ex_id];
    }
    std::vector<int> used;  // in ascending order
    used.reserve(kNExp);
    for (int x = 0; x < kNExp; ++x) {
        if (count[x]) used.push_back(x);
    }
    const uint64_t eb = layer_expert_bytes(L);

    if (ex.full_preload) {
        std::array<const uint8_t*, kNExp> weights{};
        for (const int x : used) {
            weights[x] = ex.preload_ptr[ExpertManager::key(layer, x)];
            ++ex.uses[ExpertManager::key(layer, x)];
            count_uses(e, layer, HYPERBURN_TIER_VRAM, static_cast<uint64_t>(count[x]));
        }
        TRY(expert_group(e, L, T, 0, weights));
        launch_moe_out(e, T);
        return AK_OK;
    }

    if (!ex.cacheable(eb)) {  // in the draft layer, which computes one column
        TRY(uncached_experts(e, L, layer, used));
        launch_moe_out(e, T);
        return AK_OK;
    }

    const size_t wave_cap = static_cast<size_t>(ex.class_slots(eb));
    if (wave_cap == 0) {
        return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: no VRAM expert slots for size class");
    }
    std::vector<int> wave_slot;
    std::vector<uint8_t> wave_copied;
    wave_slot.reserve(wave_cap);
    wave_copied.reserve(wave_cap);
    // A slot is named an expert's (owner, slot_of) only once that expert's copy is enqueued, so a failed read or
    // copy leaves the slot empty, never stale. On an early return (an error) the guard also empties the slots this
    // wave filled, whose copies the compute stream never waited for (a later hit would not wait either), and on
    // any return no slot stays pinned.
    struct WaveGuard {
        ExpertManager& ex;
        const std::vector<int>& slots;
        const std::vector<uint8_t>& copied;
        bool done = false;
        ~WaveGuard() {
            for (size_t k = 0; k < slots.size(); ++k) {
                const int sl = slots[k];
                if (sl < 0) continue;
                ex.slot_pinned[sl] = 0;
                if (!done && copied[k]) ex.empty_slot(sl);
            }
        }
    } guard{ex, wave_slot, wave_copied};

    // Runs the hits (copied false) or the misses (true) of the wave starting at used[w0] as one group, if there are
    // any. Their slots may be overwritten once it has finished.
    int n_groups = 0;
    auto run_group = [&](size_t w0, bool copied) -> ak_status {
        std::array<const uint8_t*, kNExp> weights{};
        std::vector<int> slots;
        for (size_t k = 0; k < wave_slot.size(); ++k) {
            if (wave_slot[k] < 0 || (wave_copied[k] != 0) != copied) continue;
            weights[used[w0 + k]] = ex.slot_ptr(wave_slot[k]);
            slots.push_back(wave_slot[k]);
        }
        if (slots.empty()) return AK_OK;
        TRY(expert_group(e, L, T, n_groups++, weights));
        for (int sl : slots) TRY(ck(cudaEventRecord(ex.ev_slot_used[sl], s)));
        return AK_OK;
    };

    for (size_t w0 = 0; w0 < used.size(); w0 += wave_cap) {
        const size_t w1 = std::min(used.size(), w0 + wave_cap);
        const size_t wn = w1 - w0;
        wave_slot.assign(wn, -1);
        wave_copied.assign(wn, 0);

        // Pin experts in this wave that are already in VRAM so no miss in this wave evicts them.
        for (size_t k = 0; k < wn; ++k) {
            const int x = used[w0 + k];
            const int sl = ex.slot_of[ExpertManager::key(layer, x)];
            if (sl >= 0) {
                ex.slot_pinned[sl] = 1;
                wave_slot[k] = sl;
            }
        }
        const bool misses = std::find(wave_slot.begin(), wave_slot.end(), -1) != wave_slot.end();
        // The hits run now, while the host schedules the misses.
        TRY(run_group(w0, false));
        // Stall, part 1: from here until the wave's work reaches the compute stream, the stream idles once it has
        // finished the shared expert and the hits launched above (the host is scheduling misses and reading files).
        int gap0 = -1;
        if (misses) TRY(stall_mark(e, &gap0));

        // Resolve hits and schedule misses on copy_stream.
        for (size_t k = 0; k < wn; ++k) {
            const int x = used[w0 + k];
            const size_t key = ExpertManager::key(layer, x);
            ex.touch(key, e.lfu_age);

            int sl = wave_slot[k];
            if (sl >= 0) {
                ex.slot_last[sl] = ex.lfu_tick;
                count_uses(e, layer, HYPERBURN_TIER_VRAM, static_cast<uint64_t>(count[x]));
                continue;
            }

            sl = ex.coldest_slot(UINT64_MAX, eb);
            if (sl < 0) return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: no unpinned VRAM expert slot");
            // The victim's weights are about to be overwritten: it is nobody's slot until the copy is enqueued.
            ex.empty_slot(sl);
            ex.slot_pinned[sl] = 1;
            wave_slot[k] = sl;

            uint8_t* dst = ex.slot_mut(sl);
            // Do not overwrite this VRAM slot until the compute stream finishes any earlier read from it.
            TRY(ck(cudaStreamWaitEvent(cs, ex.ev_slot_used[sl], 0)));
            const uint8_t* ram = ex.ram.find(key);
            const int tier = ram ? HYPERBURN_TIER_RAM : HYPERBURN_TIER_FILE;
            if (ram && !ex.ram.ordinary(key)) {
                TRY(ck(cudaMemcpyAsync(dst, ram, eb, cudaMemcpyHostToDevice, cs)));
            } else {
                const int fi = ex.fstage_next;
                ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
                TRY(ck(cudaEventSynchronize(ex.ev_fstage_done[fi])));
                if (ram) {
                    stage_ram(ex, key, eb, fi);
                } else {
                    TRY(read_expert(e.io, L, x, ex.h_fstage[fi]));
                }
                TRY(ck(cudaMemcpyAsync(dst, ex.h_fstage[fi], eb, cudaMemcpyHostToDevice, cs)));
                TRY(ck(cudaEventRecord(ex.ev_fstage_done[fi], cs)));
            }
            TRY(ck(cudaEventRecord(ex.ev_slot_ready[sl], cs)));
            // The copy is enqueued: the slot now holds expert x.
            ex.fill_slot(sl, layer, x);
            wave_copied[k] = 1;
            count_uses(e, layer, tier, static_cast<uint64_t>(count[x]));
            e.bytes_in[tier] += eb;
        }

        if (misses) {  // stall, part 2 follows part 1 directly: the compute stream waits for every miss's copy
            for (size_t k = 0; k < wn; ++k) {
                if (wave_copied[k]) TRY(ck(cudaStreamWaitEvent(s, ex.ev_slot_ready[wave_slot[k]], 0)));
            }
            int ready = -1;
            TRY(stall_mark(e, &ready));
            ex.stall_pairs.emplace_back(gap0, ready);
            TRY(run_group(w0, true));
        }
        for (int sl : wave_slot) ex.slot_pinned[sl] = 0;
    }
    guard.done = true;
    launch_moe_out(e, T);
    return AK_OK;
}

// ---- The hybrid pass (qwen4exp_hybrid.cuh): up to kMaxCols columns, experts missing in VRAM computed on the CPU

// Predicts the experts of the layers after `layer` from R as it is now (qwen4exp_lookahead.cuh).
void launch_prediction(Q4Engine& e, const HybridPass& hp, int layer) {
    const int n = std::min(e.look.layers, e.m.cfg.n_layers - 1 - layer);
    if (n <= 0) return;
    PredictionTargets targets{};
    for (int d = 0; d < n; ++d) {
        const Layer& to = e.m.layers[layer + 1 + d];
        targets.at[d] = {fp(to.hc_ffn_norm), fp(to.router), e.look.h + d};
    }
    k_predict<<<dim3(kPredictBlocks, n, hp.T), 256, 0, e.stream>>>(e.b.R, targets, e.look.experts, e.b.rlog,
                                                                   e.b.predicted, hp.number(layer));
}

// The launches of a hybrid MoE layer. Its kernels, like all others of a hybrid pass, are loaded by load_kernels.
ak_status launch_moe_hybrid(Q4Engine& e, const Layer& L, const HybridPass& hp, int layer) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    Handoff* h = e.hy.h;
    const int pairs = hp.T * kNUsed;
    const uint64_t number = hp.number(layer);
    ExpertGroup g;
    TRY(expert_group_of(L, &g));
    const bool fuse = hp.T <= kFusedMaxCols;
    if (fuse) {
        TRY(fgemv(e, L.router, b.cur, b.rlog, kNExp, hp.T));
        k_router_post<<<1, 256, 0, s>>>(b.rlog, b.ids, b.wts, b.cq, b.cd, h, hp.T, number);
    } else {
        TRY(launch_router(e, L, hp.T));
        k_hand_post<<<1, 256, 0, s>>>(b.ids, b.cq, b.cd, h, hp.T, number);
    }
    // Up to kFusedMaxCols columns run the shared expert along with the others, after wait A: 4 launches less.
    FusedExperts f;
    const bool fused = fuse && fused_experts_of(L, hp.T, &f);
    if (!fused) TRY(launch_shared_expert(e, L, hp.T));
    k_hand_table<<<1, kMaxPairs, 0, s>>>(h, b.pair_ptrs, b.vram_groups, b.n_vram_groups, pairs, number, hp.first,
                                         b.hand_idle);
    if (fused) {
        launch_fused_experts(e, L, f, hp.T);
    } else {
        launch_group(e, L, g, pairs);
    }
    if (hp.predicts) launch_prediction(e, hp, layer);
    if (fuse) {
        k_hand_finish<<<dim3(kD / 256, hp.T), 256, 0, s>>>(h, b.pair_ptrs, b.ybuf, b.wts, b.sh, b.sg, b.inj, b.R, number,
                                                          hp.first, b.hand_idle);
        return AK_OK;
    }
    k_hand_wait<<<1, 1, 0, s>>>(h, number, hp.first, b.hand_idle);
    k_hand_fetch<<<dim3(kD / 256, pairs), 256, 0, s>>>(h, b.pair_ptrs, b.ybuf);
    launch_moe_out(e, hp.T);
    return AK_OK;
}

// §3.6: Asks the host for the 16 n-gram rows of each token, shard 2's, once per row. The rows of an earlier pass have
// left h_ple_raw: they were uploaded ahead of a layer the host has since heard from.
ak_status submit_ple_rows(Q4Engine& e, const int32_t* tokens, int T, int pos0) {
    auto tok_at = [&](int rank) -> int32_t {
        if (rank < 0) return -1;
        if (rank < pos0) return e.seq_tokens[static_cast<size_t>(rank)];
        return tokens[rank - pos0];
    };
    e.ple_repeats.clear();
    e.rows_under_way = 0;
    e.rows_asked = std::chrono::steady_clock::now();
    std::unordered_map<int32_t, size_t> seen;
    seen.reserve(static_cast<size_t>(T) * kPleHeads);
    const uint64_t rb = e.m.ple_row_bytes;
    for (int c = 0; c < T; ++c) {
        const int rank = pos0 + c;
        int32_t rows[kPleHeads];
        hyperburn::ple_rows_for(e.m.cfg.ple, tok_at(rank), tok_at(rank - 1), tok_at(rank - 2), rows);
        for (int h = 0; h < kPleHeads; ++h) {
            const size_t to = static_cast<size_t>(c) * kPleHeads + h;
            const auto [it, first] = seen.emplace(rows[h], to);
            if (!first) {
                e.ple_repeats.emplace_back(to, it->second);
                continue;
            }
            const uint64_t row = static_cast<uint64_t>(rows[h]);
            TRY(e.reads.submit(e.m.ple_file, e.m.ple_offset + row * rb, rb, e.h_ple_raw + to * rb, row));
            ++e.rows_under_way;
        }
    }
    return AK_OK;
}

// Waits until all rows are in h_ple_raw. The layers launched so far run meanwhile, and are served: their waits for the
// host give up after 1 s, and a read may take longer. That is also why nothing that needs the rows is launched before
// they are here.
ak_status await_ple_rows(Q4Engine& e, HybridPass& hp) {
    while (e.rows_under_way > 0) {
        TRY(serve(e, hp, kMaxLead));
        TRY(take_reads(e, hp.served < hp.launched ? 0 : 100));
    }
    const uint64_t rb = e.m.ple_row_bytes;
    for (const auto& [to, from] : e.ple_repeats) std::memcpy(e.h_ple_raw + to * rb, e.h_ple_raw + from * rb, rb);
    return AK_OK;
}

// §3.6: Per-layer n-gram embedding injection before layer 1's hc_attn mix, for columns [c0, c0 + T) of the pass.
// save: as for the kernels of the recurrent state; without it, snapshots may be taken at columns of the T.
ak_status ple_block(Q4Engine& e, int c0, int T, bool save, const Snaps& snaps = {}) {
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const size_t col_bytes = kPleHeads * e.m.ple_row_bytes;
    TRY(ck(cudaMemcpyAsync(b.ple_raw, e.h_ple_raw + c0 * col_bytes, T * col_bytes, cudaMemcpyHostToDevice, s)));
    if (e.m.ple_code == akd::kQtIQ4_NL) {
        k_ple_dequant<akd::kQtIQ4_NL><<<dim3(kPleHeads, T), kPleHeadDim, 0, s>>>(b.ple_raw, e.m.ple_row_bytes, b.ple_e);
    } else {
        k_ple_dequant<akd::kQtQ8_0><<<dim3(kPleHeads, T), kPleHeadDim, 0, s>>>(b.ple_raw, e.m.ple_row_bytes, b.ple_e);
    }
    TRY(fgemv(e, e.m.ple_key, b.ple_e, b.g, kDH, T));
    TRY(fgemv(e, e.m.ple_value, b.ple_e, b.ple_val, kD, T));
    k_ple_gate_norm<<<dim3(kHc, T), 256, 0, s>>>(b.g, b.ple_val, b.R, fp(e.m.ple_norm_key), fp(e.m.ple_norm_query),
                                                 fp(e.m.ple_norm_conv), b.ple_gv, b.ple_nv, e.m.cfg.eps,
                                                 1.0f / std::sqrt(static_cast<float>(kD)));
    if (save) {
        launch_ple_state(e, 0, T, true);
    } else {
        launch_with_snaps(e, e.m.cfg.n_layers, T, snaps, [&](int at, int n) { launch_ple_state(e, at, n, false); });
    }
    return AK_OK;
}

// The token_embd rows of columns [c0, c0 + T) of the pass, from h_rows to b.rows.
ak_status upload_rows(const Q4Engine& e, int c0, int T) {
    const uint64_t erb = e.m.embd_row_bytes;
    return ck(cudaMemcpyAsync(e.b.rows, e.h_rows + static_cast<size_t>(c0) * erb, static_cast<size_t>(T) * erb,
                              cudaMemcpyHostToDevice, e.stream));
}

// §3.1: the token_embd rows of columns [c0, c0 + T) of the pass (pinned host) -> four streams.
ak_status embed_block(const Q4Engine& e, const int32_t* tokens, int c0, int T) {
    const uint64_t erb = e.m.embd_row_bytes;
    uint8_t* rows = e.h_rows + static_cast<size_t>(c0) * erb;
    for (int c = 0; c < T; ++c) std::memcpy(rows + static_cast<size_t>(c) * erb, e.embd.row(tokens[c0 + c]), erb);
    TRY(upload_rows(e, c0, T));
    if (e.m.embd_code == akd::kQtQ5_K) {
        k_embed<akd::kQtQ5_K><<<T, 256, 0, e.stream>>>(e.b.rows, erb, e.b.R);
    } else {
        k_embed<akd::kQtQ6_K><<<T, 256, 0, e.stream>>>(e.b.rows, erb, e.b.R);
    }
    return AK_OK;
}

// A layer up to the input of its MoE, for T columns from position pos on. save, snaps: as for ple_block. combine: the
// layer before has left its combine to this one (combines_later).
ak_status layer_trunk(Q4Engine& e, int layer, int T, int pos, bool save, bool combine = false,
                      const Snaps& snaps = {}) {
    const Layer& L = e.m.layers[layer];
    const Bufs& b = e.b;
    const bool many = T > kMaxCols;
    if (many) {
        TRY(hc_mix_many(e, b.R, combine, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up, T));
    } else {
        TRY(hc_mix(e, b.R, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up, true, b.inj, T));
    }
    if (L.linear) {
        TRY(gdn_block(e, layer, T, save, snaps));
    } else {
        TRY(attn_block(e, L, layer, T, pos, snaps));
    }
    if (many) return hc_mix_many(e, b.R, true, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up, T);
    k_hc_post<<<dim3(kDH / 256, T), 256, 0, e.stream>>>(b.R, b.blk, b.inj);
    return hc_mix(e, b.R, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up, true, b.inj, T);
}

// The logits of the first `vocab` tokens for the n columns mixed by an output head.
ak_status head_logits(const Q4Engine& e, int n, int vocab) {
    Mat output = e.m.output;
    output.rows = vocab;
    return gemv(e, output, e.b.cq, e.b.cd, e.b.logits, vocab, n);
}

// The same, and their argmax.
ak_status lm_head(const Q4Engine& e, int n, int vocab) {
    const Bufs& b = e.b;
    TRY(head_logits(e, n, vocab));
    k_argmax<<<dim3((vocab + 4095) / 4096, n), 256, 0, e.stream>>>(b.logits, vocab, b.best);
    k_argmax_final<<<1, 32, 0, e.stream>>>(b.best, b.arg, n);
    return ck(cudaGetLastError());
}

// §3.5: output head mixer, LM head and argmax (or sampling) for the last n_out of T columns at
// positions pos0 + (T - n_out) .. pos0 + T - 1 (logits[0..n_out)).
ak_status output_head(const Q4Engine& e, int T, int pos0, int n_out) {
    const float* Rl = e.b.R + static_cast<size_t>(T - n_out) * kDH;
    TRY(hc_mix(e, Rl, e.m.out_hc_norm, e.m.out_hc_down, e.m.out_hc_up, false, nullptr, n_out));
    if (!e.sampling_on) return lm_head(e, n_out, e.m.cfg.vocab);
    const Bufs& b = e.b;
    const int vocab = e.m.cfg.vocab;
    TRY(head_logits(e, n_out, vocab));
    return ck(hyperburn::cuda::launch_sample_columns(b.logits, vocab, n_out, pos0 + (T - n_out), e.sampling, b.arg,
                                                   e.stream));
}

// ---- The draft layer (§3.10, qwen4exp_mtp.cuh)

// The residual with which n columns enter the layer, into R. Their token_embd rows are in b.rows. h0, h: see k_mtp_in.
ak_status draft_input(const Q4Engine& e, const float* h0, const float* h, int n, float* R) {
    const Bufs& b = e.b;
    const DraftMats& d = e.m.draft;
    constexpr int kIn = kHc * 2 * kD;  // values of a column
    static_assert(kNUsed * kD * sizeof(float) >= kDH * sizeof(float) + kIn + kIn / 32 * sizeof(float),
                  "b.ybuf holds a residual and the inputs of its projection");
    float* xd = b.ybuf + static_cast<size_t>(n) * kDH;
    int8_t* xq = reinterpret_cast<int8_t*>(xd + static_cast<size_t>(n) * (kIn / 32));
    if (e.m.embd_code == akd::kQtQ5_K) {
        k_mtp_in<akd::kQtQ5_K><<<n, 256, 0, e.stream>>>(b.rows, e.m.embd_row_bytes, h0, h, fp(d.enorm), fp(d.hnorm), xq,
                                                        xd, e.m.cfg.eps);
    } else {
        k_mtp_in<akd::kQtQ6_K><<<n, 256, 0, e.stream>>>(b.rows, e.m.embd_row_bytes, h0, h, fp(d.enorm), fp(d.hnorm), xq,
                                                        xd, e.m.cfg.eps);
    }
    return gemv(e, d.eh_proj, xq, xd, R, kD, n * kHc);  // a column per stream
}

// Fills the layer's caches for the T columns from position pos0 on that the trunk has just computed: their residuals
// are in b.R, their token_embd rows in h_rows and, of a narrow pass, in b.rows. b.mtp_h is that of position pos0 - 1.
ak_status mtp_fill(Q4Engine& e, int T, int pos0, const Snaps& snaps = {}, int chunk_bc = 0) {
    if (!e.m.cfg.draft_layer) return AK_OK;
    TRY(check_reserved(e, pos0 + T));
    const int layer = e.m.cfg.n_layers;
    const Layer& L = *e.m.draft_layer();
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    const int step = chunk_bc > 0 ? chunk_bc : e.bc;
    Snaps chunk_snaps;
    for (int c0 = 0; c0 < T; c0 += step) {
        const int n = std::min(step, T - c0);
        const float* h = b.R + static_cast<size_t>(c0) * kDH;
        float* R = b.ybuf;
        if (T > kMaxCols) TRY(upload_rows(e, c0, n));
        TRY(draft_input(e, c0 == 0 ? b.mtp_h : h - kDH, h, n, R));
        if (n > kMaxCols) {
            TRY(hc_mix_many(e, R, false, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up, n));
        } else {
            TRY(hc_mix(e, R, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up, true, nullptr, n));
        }
        chunk_snaps.clear();
        for (const hyperburn_snap& sn : snaps) {
            if (sn.pos > c0 && sn.pos <= c0 + n) chunk_snaps.push_back({sn.pos - c0, sn.slot});
        }
        float* kin = b.qkvz;
        float* vin = kin + static_cast<size_t>(n) * kHkv * kHd;
        TRY(indexer_keys(e, L, layer, n, pos0 + c0, vin + static_cast<size_t>(n) * kHkv * kHd, chunk_snaps));
        TRY(gemv(e, L.k, b.cq, b.cd, kin, kHkv * kHd, n));
        TRY(gemv(e, L.v, b.cq, b.cd, vin, kHkv * kHd, n));
        if (e.kv_tiered) {
            if (c0 > 0) TRY(ck(cudaStreamSynchronize(s)));
            TRY(kv_tier_write(e, L, layer, false, nullptr, kin, vin, nullptr, n, pos0 + c0));
        } else {
            const KvMut kvm = L.kv_mut();
            if (e.kv_mode == kKvFp16) {
                launch_attn_keys_mode<kKvFp16>(kin, vin, fp(L.k_norm), kvm, n, pos0 + c0, e.m.cfg.eps,
                                               e.m.cfg.theta_scale, s);
            } else if (e.kv_mode == kKv8) {
                launch_attn_keys_mode<kKv8>(kin, vin, fp(L.k_norm), kvm, n, pos0 + c0, e.m.cfg.eps, e.m.cfg.theta_scale,
                                            s);
            } else {
                launch_attn_keys_mode<kKvK8V4>(kin, vin, fp(L.k_norm), kvm, n, pos0 + c0, e.m.cfg.eps,
                                               e.m.cfg.theta_scale, s);
            }
        }
    }
    return ck(cudaGetLastError());
}

// ---- The wide pass (qwen4exp_wide.cuh)

// While one lives, the buffers that a wide pass keeps for all of its columns begin at column c0.
class AtColumn {
public:
    AtColumn(Q4Engine& engine, int c0) : e(engine), whole(engine.b) {
        const size_t c = static_cast<size_t>(c0);
        Bufs& b = e.b;
        b.R += c * kDH;
        b.inj += c * kHc;
        b.cq += c * kD;
        b.cd += c * (kD / 32);
        b.ids += c * kNUsed;
        b.wts += c * kNUsed;
        b.sg += c;
    }
    ~AtColumn() { e.b = whole; }
    AtColumn(const AtColumn&) = delete;
    AtColumn& operator=(const AtColumn&) = delete;

private:
    Q4Engine& e;
    const Bufs whole;
};

// Whether the combine that ends a layer is done by the next one, for a block of T columns: one pass over R instead of
// two. The PLE block reads R before the mix.
bool combines_later(const Q4Engine& e, int layer, int T) {
    return T > kMaxCols && layer + 1 < e.m.cfg.n_layers && layer + 1 != e.m.cfg.ple_layer;
}

// Block b of a layer up to its router, and what the host needs of it on its way there.
ak_status launch_trunk(Q4Engine& e, const WidePass& wp, const int32_t* tokens, int pos0, int layer, int b) {
    const auto& [c0, T, snaps] = wp.blocks[b];
    const AtColumn here(e, c0);
    const Bufs& d = e.b;
    cudaStream_t s = e.stream;
    Wide& w = e.wide;
    const Layer& L = e.m.layers[layer];
    if (layer == 0) TRY(embed_block(e, tokens, c0, T));
    if (layer == e.m.cfg.ple_layer) TRY(ple_block(e, c0, T, false, snaps));
    if (b > 0 && !L.linear && e.kv_tiered) TRY(ck(cudaStreamSynchronize(s)));
    TRY(layer_trunk(e, layer, T, pos0 + c0, false, layer > 0 && combines_later(e, layer - 1, T), snaps));
    TRY(launch_router(e, L, T));
    TRY(fgemv(e, L.sh_gate_inp, d.cur, d.sg, 1, T));
    const size_t c = static_cast<size_t>(c0);
    move_words(d.ids, e.h_ids + c * kNUsed, sizeof(int) * T * kNUsed, s);
    if (wp.cpu) {
        move_words(d.cq, w.h_xq + c * kD, static_cast<size_t>(T) * kD, s);
        move_words(d.cd, w.h_xd + c * (kD / 32), sizeof(float) * T * (kD / 32), s);
    }
    TRY(ck(cudaEventRecord(w.ev_routed[b], s)));
    return flush(e, s);
}

// Waits for the router of block b and notes what it chose. An expert that is in no memory is read from the files.
ak_status take_routes(Q4Engine& e, WidePass& wp, int b) {
    ExpertManager& ex = e.ex;
    Wide& w = e.wide;
    WideLayer& at = wp.at;
    const double t0 = now_ms();
    TRY(ck(cudaEventSynchronize(w.ev_routed[b])));
    const double t1 = now_ms();
    const int c0 = wp.blocks[b].c0, T = wp.blocks[b].n;
    const bool waited = t1 - t0 > 0.05;
    note_router(e, wp, b, waited, t1);

    const int* ids = e.h_ids + static_cast<size_t>(c0) * kNUsed;
    const int n = T * kNUsed;
    std::array<int, kNExp + 1>& begin = at.begin[b];
    begin.fill(0);
    for (int i = 0; i < n; ++i) {
        TRY(check_expert_id(ids[i]));
        ++begin[ids[i] + 1];
    }
    bool prefetch_ok = true;
    for (int x = 0; x < kNExp; ++x) {
        const int count = begin[x + 1];
        begin[x + 1] += begin[x];
        if (count == 0) continue;
        const size_t key = ExpertManager::key(at.layer, x);
        if (at.at[x] == At::kNowhere) {
            ++ex.lfu_tick;
            ++ex.uses[key];
            const int sl = ex.full_preload ? -1 : ex.slot_of[key];
            if (ex.full_preload || sl >= 0) {
                at.at[x] = At::kVram;
                at.tier[x] = HYPERBURN_TIER_VRAM;
                if (sl >= 0) ex.slot_last[sl] = ex.lfu_tick;
            } else {
                at.at[x] = At::kMissing;
                at.tier[x] = ex.ram.find(key) ? HYPERBURN_TIER_RAM : HYPERBURN_TIER_FILE;
                if (prefetch_ok && ex.ram.place_of[key] < 0) {
                    const int place = ram_place(e, at.layer, layer_expert_bytes(e.m.layers[at.layer]));
                    if (place >= 0) {
                        if (submit_expert(e, at.layer, x, place)) {
                            ex.ram.places[place].last = 0;  // wide-pass prefetch; decode use sets last > 0
                        } else {
                            prefetch_ok = false;  // stop evicting RAM places if the queue is refusing parts
                        }
                    }
                }
            }
        }
        count_uses(e, at.layer, at.tier[x], static_cast<uint64_t>(count));
    }
    std::array<int, kNExp + 1> next = begin;
    at.uses[b].resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) at.uses[b][next[ids[i]]++] = i;
    return AK_OK;
}

// The experts of a layer whose trunk is launched for all blocks. The next layer's trunk is launched along with them.
ak_status wide_experts(Q4Engine& e, WidePass& wp, const int32_t* tokens, int pos0, int layer) {
    ExpertManager& ex = e.ex;
    Wide& w = e.wide;
    WideLayer& at = wp.at;
    const Layer& L = e.m.layers[layer];
    const int n_blocks = static_cast<int>(wp.blocks.size());
    const int T = wp.blocks.back().c0 + wp.blocks.back().n;
    at.layer = layer;
    at.at.fill(At::kNowhere);
    std::fill(at.place.begin(), at.place.end(), -1);
    at.computed.fill(0);
    at.rounds = false;
    at.half = -1;
    at.in_half = 0;
    at.sent = 0;
    at.deferred.clear();
    if (ex.stall_next + 2 * n_blocks > static_cast<int>(ex.ev_stall.size()) && !ex.stall_pairs.empty()) {
        TRY(ck(cudaEventSynchronize(ex.ev_stall[ex.stall_pairs.back().second])));
        TRY(flush_stall(e));
    }

    std::array<bool, kNExp> launched;  // of the block being computed
    std::vector<int> experts;
    // Launches what of block b needs nothing more from the host.
    auto start_block = [&](int b) -> ak_status {
        const AtColumn here(e, wp.blocks[b].c0);
        TRY(launch_shared_products(e, L, wp.blocks[b].n));
        launched.fill(false);
        experts.clear();
        const uint64_t ended = ex.full_preload ? 0 : copies_ended(e);
        for (int x = 0; x < kNExp; ++x) {
            if (b < at.computed[x]) launched[x] = true;  // the CPU has done it
            if (at.at[x] != At::kVram || launched[x] || !uses_expert(at, b, x)) continue;
            if (!ex.full_preload && w.slot_copy[ex.slot_of[ExpertManager::key(layer, x)]] > ended) continue;
            experts.push_back(x);
            launched[x] = true;
        }
        TRY(launch_wave(e, wp, b, experts));
        return flush(e, e.stream);
    };
    // And the rest: what the CPU computes, and the experts whose copies are under way or have yet to find a slot.
    auto finish_block = [&](int b) -> ak_status {
        const AtColumn here(e, wp.blocks[b].c0);
        // The CPU may have computed some since start_block(0).
        for (int x = 0; x < kNExp; ++x) launched[x] |= b < at.computed[x];
        bool waits = false;
        for (int x = 0; x < kNExp && !waits; ++x) waits = uses_expert(at, b, x) && !launched[x];
        int gap = -1;
        if (waits) TRY(stall_mark(e, &gap));
        // Launches `experts` for when their copies have ended.
        auto launch_arriving = [&]() -> ak_status {
            if (!ex.full_preload) TRY(await_copies(e, wp, experts));
            if (gap >= 0) {
                int ready = -1;
                TRY(stall_mark(e, &ready));
                ex.stall_pairs.emplace_back(gap, ready);
                gap = -1;
            }
            return launch_wave(e, wp, b, experts);
        };
        if (wp.cpu) {
            // The experts on their way to VRAM first: the GPU computes them while the CPU is at the rest.
            experts.clear();
            for (int x = 0; x < kNExp; ++x) {
                if (at.at[x] != At::kVram || launched[x] || !uses_expert(at, b, x)) continue;
                experts.push_back(x);
                launched[x] = true;
            }
            if (!experts.empty()) {
                TRY(launch_arriving());
                TRY(flush(e, e.stream));
            }
            TRY(cpu_experts(e, wp, b));
        }
        if (!ex.full_preload) TRY(finish_deferred_copies(e, wp));
        while (waits) {
            waits = false;
            experts.clear();
            for (const bool copy : {false, true}) {
                const At where = copy ? At::kMissing : At::kVram;
                for (int x = 0; x < kNExp; ++x) {
                    if (at.at[x] != where || launched[x] || !uses_expert(at, b, x)) continue;
                    if (copy) {
                        int sl = next_slot(e, wp, false);
                        if (sl < 0) sl = next_slot(e, wp, true);
                        if (sl < 0) {
                            waits = true;  // until this wave has let go of some
                            continue;
                        }
                        TRY(copy_expert(e, wp, x, sl));
                    }
                    if (!ex.full_preload) ex.slot_pinned[ex.slot_of[ExpertManager::key(layer, x)]] = 1;
                    experts.push_back(x);
                    launched[x] = true;
                }
            }
            if (waits && experts.empty()) {
                return hyperburn_fail(HYPERBURN_ERR_OOM, "qwen4exp: no VRAM slot for an expert of layer %d", layer);
            }
            TRY(launch_arriving());
            for (const int x : experts) {
                if (!ex.full_preload) ex.slot_pinned[ex.slot_of[ExpertManager::key(layer, x)]] = 0;
            }
        }
        const int n = wp.blocks[b].n;
        launch_moe_out(e, n, !combines_later(e, layer, n));
        return ck(cudaGetLastError());
    };

    for (int b = 0; b < n_blocks; ++b) {
        TRY(take_routes(e, wp, b));
        if (b == 0) TRY(start_block(0));
        if (b + 1 < n_blocks && !ex.full_preload && e.pf_split != 2) TRY(work_ahead(e, wp, b + 1));
    }
    if (!ex.full_preload) {
        set_worth(e, layer, e.h_ids, T);  // now: the next layer's routers write there too
        TRY(split_missing(e, wp));
    }
    for (int b = 0; b < n_blocks; ++b) {
        if (b > 0) TRY(start_block(b));
        TRY(finish_block(b));
        if (layer + 1 < e.m.cfg.n_layers) TRY(launch_trunk(e, wp, tokens, pos0, layer + 1, b));
    }
    if (!ex.full_preload) lend_slots(e, layer, T);
    return AK_OK;
}

// A pass of more than kMaxCols columns.
ak_status wide_pass(Q4Engine& e, const int32_t* tokens, int T, int pos0, int n_out, const Snaps& snaps) {
    ExpertManager& ex = e.ex;
    Wide& w = e.wide;
    WidePass wp;
    wp.blocks = wide_blocks(T, e.bc, snaps);
    wp.cpu = e.hy.on && e.pf_split != 0 && !ex.full_preload;
    wp.at.uses.resize(wp.blocks.size());
    wp.at.begin.resize(wp.blocks.size());
    wp.at.place.resize(static_cast<size_t>(T) * kNUsed);
    const int n_blocks = static_cast<int>(wp.blocks.size());
    while (static_cast<int>(w.ev_routed.size()) < n_blocks) {
        w.ev_routed.push_back(nullptr);
        TRY(ck(cudaEventCreateWithFlags(&w.ev_routed.back(), cudaEventDisableTiming)));
    }
    // If the pass fails, the slots it filled are emptied: their copies may not have ended well.
    // Also restores e.b and releases borrowed decode-only expert slots on any exit path.
    struct Guard {
        Q4Engine& e;
        const uint64_t before = e.wide.copy;
        bool done = false;
        ~Guard() {
            if (!done) {
                e.hy.jobs.clear();
                e.wide.cpu_guess = 0;
                std::fill(e.ex.slot_pinned.begin(), e.ex.slot_pinned.end(), uint8_t{0});
                for (size_t sl = 0; sl < e.wide.slot_copy.size(); ++sl) {
                    if (e.wide.slot_copy[sl] > before) e.ex.empty_slot(static_cast<int>(sl));
                }
            }
            e.b = e.b_narrow;
            e.ex.wide_borrowed_end = nullptr;
        }
    } guard{e};
    int max_bn = kMaxCols;
    for (const WideBlock& blk : wp.blocks) max_bn = std::max(max_bn, blk.n);
    if (ex.wide_scratch_bytes > 0) {
        e.b_wide = e.b_narrow;
        Arena wa{reinterpret_cast<char*>(ex.vram_blob + ex.wide_scratch_off), 0};
        carve_scratch(wa, e.m, T, max_bn, e.max_seq, false, w.h_out != nullptr, &e.b_wide);
        const uint64_t needed = align256(wa.off);
        if (needed > ex.wide_scratch_bytes) {
            return hyperburn_fail(HYPERBURN_ERR_DEVICE,
                                "qwen4exp: wide scratch %llu B exceeds reserved %llu B",
                                static_cast<unsigned long long>(needed),
                                static_cast<unsigned long long>(ex.wide_scratch_bytes));
        }
        const uint8_t* borrow_end = ex.vram_blob + ex.wide_scratch_off + needed;
        TRY(ck(cudaStreamSynchronize(e.stream)));
        for (int sl = 0; sl < ex.n_slots; ++sl) {
            if (ex.slot_borrowable[sl] && ex.slot_at[sl] < borrow_end) {
                ex.empty_slot(sl);
                w.on_loan[sl] = 0;
            }
        }
        ex.wide_borrowed_end = borrow_end;
    }
    e.b = e.b_wide;
    if (wp.cpu) {
        if (e.hy.wide_pool && e.hy.pool) e.hy.pool->end();
        (e.hy.wide_pool ? e.hy.wide_pool : e.hy.pool)->begin();
    }
    if (!ex.full_preload) {
        if (w.ram_copy.size() < ex.ram.places.size()) w.ram_copy.resize(ex.ram.places.size(), 0);
        // The counts are whole numbers: among equals, what was known before decides.
        for (size_t k = 0; k < w.worth.size(); ++k) {
            w.worth[k] = static_cast<float>(ex.freq[k]) + std::min(0.01f * w.worth[k], 0.5f);
        }
        lend_slots(e, -1, T);
    }
    for (int b = 0; b < n_blocks; ++b) TRY(launch_trunk(e, wp, tokens, pos0, 0, b));
    TRY(submit_ple_rows(e, tokens, T, pos0));
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (l + 1 == e.m.cfg.ple_layer) {
            HybridPass none;
            TRY(await_ple_rows(e, none));
        }
        TRY(wide_experts(e, wp, tokens, pos0, l));
    }
    TRY(ck(cudaGetLastError()));
    if (n_out > 0) TRY(output_head(e, T, pos0, n_out));
    if (e.m.cfg.draft_layer) {
        TRY(mtp_fill(e, T, pos0, snaps, ex.wide_scratch_bytes > 0 ? max_bn : 0));
        const auto keep = [&](int pos, float* to) {
            move_words(e.b.R + static_cast<size_t>(pos - 1) * kDH, to, sizeof(float) * kDH, e.stream);
        };
        for (const hyperburn_snap& s : snaps) keep(s.pos, h_in_slot(e, s.slot));
        keep(T, e.b.mtp_h);
        if (!ex.full_preload) age_draft_experts(e, T);
        // The next pass fills h_rows, from which mtp_fill copies.
        TRY(ck(cudaStreamSynchronize(e.stream)));
    } else if (e.kv_tiered || ex.wide_scratch_bytes > 0) {
        TRY(ck(cudaStreamSynchronize(e.stream)));
    }
    guard.done = true;
    return AK_OK;
}

// The MoE of a layer of a narrow pass: hybrid, or copying what is missing in VRAM.
ak_status narrow_moe(Q4Engine& e, HybridPass& hp, bool hybrid, int layer, int T) {
    const Layer& L = e.m.layers[layer];
    if (!hybrid) return moe_block(e, L, layer, T);
    TRY(serve(e, hp, kMaxLead));  // here too, so that a posted layer does not wait for a whole one's launches
    // Before its launches: the GPU may post the layer, and wait, while one of them blocks.
    hp.launched = layer + 1;
    if (hp.predicts && layer + 1 < e.m.cfg.n_layers) ++e.look.runs;
    {
        const Away away(e);
        TRY(launch_moe_hybrid(e, L, hp, layer));
    }
    if (layer % kFlushLayers == 0) {
        TRY(flush(e, e.stream));
        hp.flushed = hp.launched;
    }
    return serve(e, hp, kMaxLead);
}

// T columns at positions pos0.. through the trunk; the output head on the last `n_out` columns (logits[0..n_out)).
// A narrow pass (T <= kMaxCols) leaves its columns out of the recurrent state: accept_columns says how many belong
// there, and which snapshots they give. A wide one takes `snaps` on its way. may_wait: it may be a hybrid one, whose
// waits for the host have a limit.
ak_status pass(Q4Engine& e, const int32_t* tokens, int T, int pos0, int n_out, bool may_wait,
               const Snaps& snaps = {}, bool fill_mtp = true) {
    TRY(reserve_kv(e, pos0 + T));
    const bool hybrid = may_wait && e.hy.on && T <= kMaxCols;
    if (hybrid) {
        if (e.hy.wide_pool) e.hy.wide_pool->end();
        e.hy.pool->begin();
    } else {
        // Passes that copy order their copies after earlier reads of a slot by events hybrid passes do not record. They
        // need not know of theirs: a narrow pass ends with the compute stream empty (narrow_pass).
        TRY(finish_promotions(e, true));
    }
    settle_h(e);
    if (T > kMaxCols) {
        TRY(flush_replay(e));
        TRY(nothing_due(e));
        return wide_pass(e, tokens, T, pos0, n_out, snaps);
    }
    TRY(embed_block(e, tokens, 0, T));
    TRY(submit_ple_rows(e, tokens, T, pos0));
    HybridPass hp;
    std::optional<Running> running;
    if (hybrid) {
        hp = begin_hybrid(e, T, 0, e.m.cfg.n_layers);
        running.emplace(e, hp);
    }
    constexpr int kSparseFirstRank = kIdxTopBlocks * kIdxPool + (kIdxPool - 1);  // 2051
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (l == e.m.cfg.ple_layer) {
            TRY(await_ple_rows(e, hp));
            const Away away(e);
            TRY(ple_block(e, 0, T, true));
        }
        // Drain pending hybrid MoE layers before a sparse tiered attention layer syncs idx_sel.
        if (hybrid && !e.m.layers[l].linear && e.kv_tiered && pos0 + T > kSparseFirstRank) {
            TRY(serve(e, hp, 0));
        }
        {
            const Away away(e);
            TRY(layer_trunk(e, l, T, pos0, true));
        }
        TRY(narrow_moe(e, hp, hybrid, l, T));
    }
    TRY(ck(cudaGetLastError()));
    {
        const Away away(e);
        if (n_out > 0) TRY(output_head(e, T, pos0, n_out));
        if (fill_mtp && e.m.cfg.draft_layer) {
            TRY(ck(cudaEventRecord(e.ev_fill[0], e.stream)));
            TRY(mtp_fill(e, T, pos0));
            TRY(ck(cudaEventRecord(e.ev_fill[1], e.stream)));
        }
    }
    return hybrid ? serve(e, hp, 0) : AK_OK;
}

// The rows of the output matrix that drafts are taken from.
int draft_rows(const Q4Engine& e) { return std::min(e.draft_vocab, e.m.cfg.vocab); }

// One column through the whole draft layer: `token` at position pos, with h. Its residual goes to b.R, its logits to
// b.logits, and their argmax to b.arg as a Draft, or with sampling what is drawn from them. may_wait: as for pass.
ak_status draft_pass(Q4Engine& e, const float* h, int32_t token, int pos, bool may_wait) {
    TRY(reserve_kv(e, pos + 1));
    const int layer = e.m.cfg.n_layers;
    const DraftMats& d = e.m.draft;
    const bool hybrid = may_wait && e.hy.on;
    if (hybrid) {
        e.hy.pool->begin();
    } else {
        TRY(finish_promotions(e, true));  // as in pass
    }
    std::memcpy(e.h_rows, e.embd.row(token), e.m.embd_row_bytes);
    TRY(upload_rows(e, 0, 1));
    TRY(draft_input(e, h, nullptr, 1, e.b.R));
    TRY(layer_trunk(e, layer, 1, pos, true));
    HybridPass hp;
    std::optional<Running> running;
    if (hybrid) {
        hp = begin_hybrid(e, 1, layer, layer + 1);
        running.emplace(e, hp);
    }
    TRY(narrow_moe(e, hp, hybrid, layer, 1));
    TRY(ck(cudaGetLastError()));
    {
        const Away away(e);
        TRY(hc_mix(e, e.b.R, d.head_norm, d.head_down, d.head_up, true, nullptr, 1));
        const int rows = draft_rows(e);
        Draft* draft = reinterpret_cast<Draft*>(e.b.arg);
        if (e.sampling_on) {
            // The position is that of the input, as in output_head: the noise is that of the trunk's column with it.
            TRY(head_logits(e, 1, rows));
            TRY(ck(launch_draft_sample(e.b.logits, rows, pos, e.sampling, draft, e.stream)));
        } else {
            TRY(lm_head(e, 1, rows));
            k_draft_p<<<1, hyperburn::cuda::kSampleThreads, 0, e.stream>>>(e.b.logits, rows, draft);
            TRY(ck(cudaGetLastError()));
        }
    }
    return hybrid ? serve(e, hp, 0) : AK_OK;
}

// Loads the kernels a hybrid pass can launch; shapes: format and row length of the dense matrices. CUDA loads a kernel
// when it is first used, and that may wait for the GPU to be idle (NVIDIA's "Lazy Loading" guide). While a kernel waits
// for the host, the GPU never is: the host would sit in the launch until the wait is given up.
ak_status load_kernels(const Model& m, const std::set<std::pair<int, int>>& shapes) {
    std::vector<const void*> kernels = {
        m.embd_code == akd::kQtQ5_K ? kernel_of(k_embed<akd::kQtQ5_K>) : kernel_of(k_embed<akd::kQtQ6_K>),
        // PLE
        m.ple_code == akd::kQtIQ4_NL ? kernel_of(k_ple_dequant<akd::kQtIQ4_NL>)
                                     : kernel_of(k_ple_dequant<akd::kQtQ8_0>),
        kernel_of(k_ple_gate_norm), kernel_of(k_ple_conv_add),
        // The draft layer's own
        m.embd_code == akd::kQtQ5_K ? kernel_of(k_mtp_in<akd::kQtQ5_K>) : kernel_of(k_mtp_in<akd::kQtQ6_K>),
        kernel_of(k_attn_keys_kv<kKvFp16>), kernel_of(k_attn_keys_kv<kKv8>), kernel_of(k_attn_keys_kv<kKvK8V4>),
        kernel_of(k_attn_keys_tiered<kKvFp16>), kernel_of(k_attn_keys_tiered<kKv8>),
        kernel_of(k_attn_keys_tiered<kKvK8V4>),
        kernel_of(k_move_words),
        // Hyper-connections
        kernel_of(k_hc_norm), kernel_of(k_hc_lo), kernel_of(k_hc_pre<false>), kernel_of(k_hc_pre<true>),
        kernel_of(k_hc_post),
        kernel_of(k_hc_up_pre<false, 1>), kernel_of(k_hc_up_pre<false, 2>), kernel_of(k_hc_up_pre<false, 3>),
        kernel_of(k_hc_up_pre<false, 4>), kernel_of(k_hc_up_pre<false, 5>), kernel_of(k_hc_up_pre<false, 6>),
        kernel_of(k_hc_up_pre<true, 1>), kernel_of(k_hc_up_pre<true, 2>), kernel_of(k_hc_up_pre<true, 3>),
        kernel_of(k_hc_up_pre<true, 4>), kernel_of(k_hc_up_pre<true, 5>), kernel_of(k_hc_up_pre<true, 6>),
        // GDN
        kernel_of(k_gdn_conv), kernel_of(k_gdn), kernel_of(k_gdn_gated_norm),
        // Attention, dense and sparse (fp16, kv8, k8v4) and raw indexer ring
        kernel_of(k_idx_pool_ring), kernel_of(k_idx_store_ring), kernel_of(k_idx_save_from_ring),
        kernel_of(k_idx_save_from_pass),
        kernel_of(k_attn_prep_kv<kKvFp16>), kernel_of(k_attn_prep_kv<kKv8>), kernel_of(k_attn_prep_kv<kKvK8V4>),
        kernel_of(k_attn_prep_tiered<kKvFp16>), kernel_of(k_attn_prep_tiered<kKv8>),
        kernel_of(k_attn_prep_tiered<kKvK8V4>),
        kernel_of(k_attn_kv<kKvFp16>), kernel_of(k_attn_kv<kKv8>), kernel_of(k_attn_kv<kKvK8V4>),
        kernel_of(k_attn_dense_tiered<kKvFp16>), kernel_of(k_attn_dense_tiered<kKv8>),
        kernel_of(k_attn_dense_tiered<kKvK8V4>),
        kernel_of(k_idx_q_prep), kernel_of(k_idx_score), kernel_of(k_idx_topk),
        kernel_of(k_attn_columns_kv<false, kKvFp16>), kernel_of(k_attn_columns_kv<false, kKv8>),
        kernel_of(k_attn_columns_kv<false, kKvK8V4>),
        kernel_of(k_attn_columns_kv<true, kKvFp16>), kernel_of(k_attn_columns_kv<true, kKv8>),
        kernel_of(k_attn_columns_kv<true, kKvK8V4>),
        kernel_of(k_attn_columns_tiered<false, kKvFp16>), kernel_of(k_attn_columns_tiered<false, kKv8>),
        kernel_of(k_attn_columns_tiered<false, kKvK8V4>),
        kernel_of(k_attn_columns_tiered<true, kKvFp16>), kernel_of(k_attn_columns_tiered<true, kKv8>),
        kernel_of(k_attn_columns_tiered<true, kKvK8V4>),
        kernel_of(k_kv_scatter), kernel_of(k_kv_gather),
        kernel_of(k_quant),
        // MoE and handoff
        kernel_of(k_router), kernel_of(k_swiglu), kernel_of(k_swiglu_expert_group), kernel_of(k_moe_reduce),
        kernel_of(k_router_post), kernel_of(k_hand_finish),
        kernel_of(k_hand_post), kernel_of(k_hand_table), kernel_of(k_hand_wait), kernel_of(k_hand_fetch),
        kernel_of(k_predict),
        // Output
        kernel_of(k_argmax), kernel_of(k_argmax_final), kernel_of(hyperburn::cuda::k_sample_columns),
        kernel_of(k_draft_p), kernel_of(k_draft_sample),
    };
    collect_tc_kernels(kernels);
    for (const auto& [code, K] : shapes) {
        for (int tile = 0; tile < kTileWide; ++tile) {
            if (code != akd::kQtQ8_0) {
                if (const auto* t = ll_fns(code, K)) kernels.push_back((*t)[tile].kernel);
            }
            if (const auto* t = f_fns(code, K)) kernels.push_back((*t)[tile].kernel);
        }
    }
    // Its input has a column per stream, so up to four times as many as the pass.
    if (m.cfg.draft_layer) {
        const Mat& in = m.draft.eh_proj;
        if (in.code != akd::kQtQ8_0) {
            if (const auto* t = ll_fns(in.code, in.K)) kernels.push_back((*t)[kTileWide].kernel);
        }
    }
    for (const Layer& L : m.layers) {
        ExpertGroup g;
        TRY(expert_group_of(L, &g));
        for (const Launcher<GroupFn>& f : {g.gate_up, g.up, g.down}) {
            if (f.kernel) kernels.push_back(f.kernel);
        }
        for (int T = 1; T <= kFusedMaxCols; ++T) {
            FusedExperts f;
            if (fused_experts_of(L, T, &f)) {
                kernels.insert(kernels.end(), {f.in.kernel, kernel_of(k_experts_act), f.down.kernel});
            }
        }
    }
    for (const void* k : kernels) {
        cudaFuncAttributes unused;  // asking for them loads the kernel
        TRY(ck(cudaFuncGetAttributes(&unused, k)));
    }
    return AK_OK;
}

// The memory and events of wide passes, and the first guess at the speed of a copy to VRAM. cpu: the engine has a CPU
// pool, so such a pass may compute experts on the CPU.
ak_status init_wide(Q4Engine& e, bool cpu) {
    Wide& w = e.wide;
    const ExpertManager& ex = e.ex;
    void* q = nullptr;
    TRY(pin(sizeof(WaveLists) * kWaves, "the lists of the experts' launches", &q));
    w.h_lists = static_cast<WaveLists*>(q);
    for (cudaEvent_t& ev : w.ev_wave) TRY(ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)));
    if (ex.full_preload) return AK_OK;
    w.on_loan.assign(ex.n_slots, 0);
    w.slot_wave.assign(ex.n_slots, 0);
    w.slot_copy.assign(ex.n_slots, 0);
    w.worth.assign(ex.freq.size(), 0.f);
    // Of several copies the last is timed: the first may find the link asleep.
    const uint64_t ybuf = ybuf_bytes(e.m, kMaxCols);
    const uint64_t bytes = std::min(ex.slot_stride, ybuf);
    double began = 0;
    for (int i = 0; i < 4; ++i) {
        began = now_ms();
        TRY(ck(cudaMemcpyAsync(e.b_narrow.ybuf, ex.h_fstage[0], bytes, cudaMemcpyHostToDevice, e.copy_stream)));
        TRY(ck(cudaStreamSynchronize(e.copy_stream)));
    }
    w.ms_per_byte = (now_ms() - began) / static_cast<double>(bytes);
    if (!cpu) return AK_OK;
    for (cudaEvent_t* ev : {&w.ev_half[0], &w.ev_half[1], &w.ev_sent}) {
        TRY(ck(cudaEventCreateWithFlags(ev, cudaEventDisableTiming)));
    }
    TRY(pin(static_cast<uint64_t>(e.tc) * kD, "the experts' inputs", &q));
    w.h_xq = static_cast<int8_t*>(q);
    TRY(pin(sizeof(float) * e.tc * (kD / 32), "the experts' inputs", &q));
    w.h_xd = static_cast<float*>(q);
    TRY(pin(sizeof(float) * 2 * kCpuUses * kD, "the CPU's outputs", &q));
    w.h_out = static_cast<float*>(q);
    return AK_OK;
}

// Sets how far the lookahead goes, unless every expert has a place in RAM or there is no RAM tier to read into: then it
// stays off. After load_ram_tier.
void set_lookahead(Q4Engine& e, int layers, int experts) {
    const bool f32 = std::all_of(e.m.layers.begin(), e.m.layers.end(),
                                 [](const Layer& L) { return L.router.code == akd::kQtF32; });
    if (!e.look.h || !f32 || !e.ex.ram.can_read_ahead()) return;
    e.look.layers = layers;
    e.look.experts = experts;
}

// Takes the results of a pass: the argmax of its n_out columns and, unless null, the logits of the last, over `vocab`
// tokens. Waits for the GPU and checks that it waited for nothing in vain. Background copies may go on.
ak_status fetch(Q4Engine& e, int n_out, int32_t* argmax, float* last_logits, int vocab) {
    if (n_out > 0) {
        TRY(ck(cudaMemcpyAsync(argmax, e.b.arg, sizeof(int32_t) * n_out, cudaMemcpyDeviceToHost, e.stream)));
    }
    if (n_out > 0 && last_logits) {
        TRY(ck(cudaMemcpyAsync(last_logits, e.b.logits + static_cast<size_t>(n_out - 1) * vocab, sizeof(float) * vocab,
                               cudaMemcpyDeviceToHost, e.stream)));
    }
    TRY(ck(cudaStreamSynchronize(e.stream)));
    note_jumps(e);
    if (gave_up(e)) return fail_gave_up(e);
    return flush_stall(e);
}

// Runs a pass of up to kMaxCols columns, or a draft, and takes its results: run(). If the GPU gave up a wait, most
// likely because the drive needs more than 1 s for the experts of a layer, it runs once more without that limit
// (call.may_wait): how long the caller waits is then up to the drive. It can, since neither changes what the first try
// found (narrow_pass, mtp_draft). what: names it in the message.
template <class Run>
ak_status try_twice(Q4Engine& e, Call& call, const std::string& what, const Run& run) {
    UseCounts& before = e.before;
    std::copy(std::begin(e.hits), std::end(e.hits), before.hits);
    before.layer_hits = e.layer_hits;
    before.cpu_uses = e.hy.cpu_uses;
    before.since.clear();
    const ak_status st = run();
    if (st == AK_OK || !call.start_over()) return st;
    std::copy(std::begin(before.hits), std::end(before.hits), e.hits);
    e.layer_hits = before.layer_hits;
    for (const size_t key : before.since) --e.ex.uses[key];
    e.hy.cpu_uses = before.cpu_uses;
    ++e.hy.repeated;
    std::fprintf(stderr, "%s; %s runs again (%llu so far)\n", hyperburn_last_error(), what.c_str(),
                 static_cast<unsigned long long>(e.hy.repeated));
    return run();
}

// A narrow pass, the argmax of its last n_out columns and, if wanted, the logits of the last of them, once the GPU has
// ended. It can run a second time, since it leaves the recurrent state as it was. What the first try replayed into the
// state belongs there, and is no longer due; what it wrote by position is written again.
ak_status narrow_pass(Q4Engine& e, Call& call, const int32_t* tokens, int T, int pos0, int n_out, int32_t* argmax,
                      float* last_logits, bool fill_mtp = true) {
    const std::string what = "the pass of " + std::to_string(T) + " tokens at " + std::to_string(pos0);
    return try_twice(e, call, what, [&]() -> ak_status {
        TRY(pass(e, tokens, T, pos0, n_out, call.may_wait, {}, fill_mtp));
        return fetch(e, n_out, argmax, last_logits, e.m.cfg.vocab);
    });
}

// §3.10: what the draft layer takes for the token after `token`, which is at position pos. h: that of the position
// before, b.mtp_h, or b.mtp_next if `token` is itself the draft made last. logits: of draft_rows tokens, may be null.
// It can run a second time, since h stays as it is until the draft is there.
ak_status mtp_draft(Q4Engine& e, Call& call, const float* h, int32_t token, int pos, Draft* out, float* logits) {
    TRY(try_twice(e, call, "the draft at " + std::to_string(pos), [&]() -> ak_status {
        TRY(draft_pass(e, h, token, pos, call.may_wait));
        if (logits) {
            const size_t bytes = sizeof(float) * draft_rows(e);
            TRY(ck(cudaMemcpyAsync(logits, e.b.logits, bytes, cudaMemcpyDeviceToHost, e.stream)));
        }
        static_assert(sizeof(Draft) == 2 * sizeof(int32_t) && kMaxCols >= 2, "a draft is two words of b.arg");
        int32_t words[2];  // of the Draft in b.arg: its token and its probability
        TRY(fetch(e, 2, words, nullptr, 0));
        std::memcpy(out, words, sizeof words);
        return AK_OK;
    }));
    move_words(e.b.R, e.b.mtp_next, sizeof(float) * kDH, e.stream);
    return ck(cudaGetLastError());
}

// How many of a chain's first n drafts are worth their columns (keep_above in engine.h): those before the first at
// which the product of the probabilities is below keep_above.
int sure_drafts(const Draft* drafts, int n, float keep_above) {
    if (!(keep_above > 0.f)) return n;
    float all = 1.f;
    for (int i = 0; i < n; ++i) {
        all *= drafts[i].p;
        if (!(all >= keep_above)) return i;
    }
    return n;
}

// Drafts [from, k) of a chain for what follows `token`, which itself follows the sequence; out has those before them.
// The chain ends with the first that is not worth its column. logits: as many drafts' as fit into a vocabulary's, may
// be null. made: how many drafts the chain has, also if one fails. The sequence stays as it is then too: what drafts
// write lies behind it.
ak_status draft_chain(Q4Engine& e, int32_t token, int from, int k, float keep_above, Draft* out, float* logits,
                      int* made, bool park_pool = true) {
    *made = from;
    if (!e.m.cfg.draft_layer) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: this model has no draft layer");
    e.seq_tokens.resize(static_cast<size_t>(e.p));  // a restore leaves more, which the drafts overwrite
    Call call(e, park_pool);
    settle_h(e);
    const int rows = draft_rows(e);
    for (int i = from; i < k && sure_drafts(out, i, keep_above) == i; ++i) {
        float* to = logits && (i + 1) * rows <= e.m.cfg.vocab ? logits + static_cast<size_t>(i) * rows : nullptr;
        const float* h = i == 0 ? e.b.mtp_h : e.b.mtp_next;
        TRY(mtp_draft(e, call, h, i == 0 ? token : out[i - 1].token, e.p + i, &out[i], to));
        *made = i + 1;
    }
    call.ok = true;
    return AK_OK;
}

// ------------------------------------------------------------------------------------------------
// Engine ABI
// ------------------------------------------------------------------------------------------------

struct Plan {
    Header h;
    Model m;
    WeightPlan wp;
    bool kv_tiered = false;
    int kv_n_slots = 0;
    uint64_t buffers = 0;
    uint64_t total = 0;
};

// The most columns of a pass, and of a block of one.
int pass_cols(const std::array<int32_t, kTCount>& t) { return std::max<int>(t[kTPfCols], kMaxCols); }
int block_cols(const std::array<int32_t, kTCount>& t) { return std::min<int>(t[kTPfBlock], pass_cols(t)); }

hyperburn_status plan(const char* gguf, int32_t max_seq, const std::array<int32_t, kTCount>& t,
                    const hyperburn_placement* placement, Plan* pl) {
    if (max_seq < kMaxCols) return hyperburn_fail(HYPERBURN_ERR_INVALID, "qwen4exp: max_seq %d is below %d", max_seq, kMaxCols);
    TRY(parse_all(gguf, placement, &pl->h));
    TRY(describe(pl->h, &pl->m, &pl->wp));
    TRY(kv_tier_plan(pl->m, max_seq, t[kTKvMode], t[kTKvVramMib], &pl->kv_tiered, &pl->kv_n_slots));
    pl->buffers = buffer_bytes(pl->m, pass_cols(t), block_cols(t), max_seq, t[kTKvMode], pl->kv_tiered, pl->kv_n_slots,
                               t[kTExpertCompute] != 0);
    pl->total = pl->wp.bytes + pl->buffers + kReserve;
    return HYPERBURN_OK;
}

hyperburn_status q_vram_bytes(const char* gguf, int32_t max_seq, const int32_t* tunables,
                            const hyperburn_placement* placement, uint64_t* out) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!gguf || !out) return hyperburn_fail(HYPERBURN_ERR_INVALID, "vram_bytes: NULL argument");
        *out = 0;
        std::array<int32_t, kTCount> t{};
        TRY(read_tunables(tunables, &t));
        Plan pl;
        TRY(plan(gguf, max_seq, t, placement, &pl));
        *out = pl.total;
        return HYPERBURN_OK;
    });
}

hyperburn_status init_device(int* dev, size_t* free_b, size_t* total_b) {
    int n = 0;
    const cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess || n < 1) {
        cudaGetLastError();
        return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: no CUDA device (%s)",
                            err != cudaSuccess ? cudaGetErrorString(err) : "none found");
    }
    *dev = 0;
    if (ck(cudaSetDevice(*dev)) != AK_OK || ck(cudaFree(nullptr)) != AK_OK) return HYPERBURN_ERR_DEVICE;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, *dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, *dev);
    if (major * 10 + minor < 80) {
        return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: needs compute capability 8.0 or newer; device %d is %d.%d",
                            *dev, major, minor);
    }
    return ck(cudaMemGetInfo(free_b, total_b)) == AK_OK ? HYPERBURN_OK : HYPERBURN_ERR_DEVICE;
}

// Checks that the device code was built with --use_fast_math (CMake's per-source flag); without it the arithmetic is
// not llama.cpp's.
hyperburn_status check_fast_math(cudaStream_t s) {
    int* d = nullptr;
    int ok = 0;
    if (ck(cudaMalloc(&d, sizeof(int))) != AK_OK) return HYPERBURN_ERR_DEVICE;
    k_fast_math_probe<<<1, 1, 0, s>>>(d);
    ak_status st = ck(cudaGetLastError());
    if (st == AK_OK) st = ck(cudaMemcpyAsync(&ok, d, sizeof(int), cudaMemcpyDeviceToHost, s));
    if (st == AK_OK) st = ck(cudaStreamSynchronize(s));
    cudaFree(d);
    if (st != AK_OK) return st;
    if (!ok) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: the plugin was built without --use_fast_math");
    return HYPERBURN_OK;
}

// Sets what a live engine can change between calls. Allocates only if the number of CPU threads changes.
void apply_tunables(Q4Engine& e, const std::array<int32_t, kTCount>& t) {
    e.tunables.assign(t.begin(), t.end());
    e.lfu_age = t[kTLfuAge];
    e.pf_split = t[kTPfSplit];
    e.draft_vocab = t[kTDraftVocab];
    Hybrid& hy = e.hy;
    if (!hy.h) return;
    const int threads = t[kTCpuThreads] > 0 ? t[kTCpuThreads]
                                            : std::min(kCpuThreadsDefault, hyperburn::cpu::physical_core_count());
    if (threads != hy.threads) {
        hy.pool.reset(new hyperburn::cpu::ExpertPool(threads));
        hy.threads = threads;
    }
    // Wide passes use modest SMT (up to +2 threads over physical cores, capped at 12) while leaving
    // logical threads free for OS/CUDA/NVMe I/O (on 6C/12T: 6 narrow threads, 8 wide threads).
    const int log_cores = hyperburn::cpu::logical_core_count();
    const int wide_default = std::min(12, std::min(log_cores, std::max(threads + 2, 8)));
    const int wide_threads = t[kTCpuThreads] > 0 ? threads : wide_default;
    if (wide_threads > threads) {
        if (wide_threads != hy.wide_threads) {
            hy.wide_pool.reset(new hyperburn::cpu::ExpertPool(wide_threads));
            hy.wide_threads = wide_threads;
        }
    } else {
        hy.wide_pool.reset();
        hy.wide_threads = 0;
    }
    hy.on = t[kTExpertCompute] != 0;
    hy.scatter = t[kTExpertCompute] == 2;
    hy.promote_max = t[kTPromoteMax];
    set_lookahead(e, t[kTLookahead], kNUsed + t[kTLookaheadExtra]);
}

hyperburn_status create_impl(const char* gguf, int32_t max_seq, const int32_t* tunables,
                           const hyperburn_placement* placement, const hyperburn_host_io* io, hyperburn_engine** out,
                           hyperburn_model_info* info) {
    std::array<int32_t, kTCount> t{};
    TRY(read_tunables(tunables, &t));
    if (!io || !io->read_at || !io->submit || !io->poll || !io->cancel) {
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "qwen4exp: create needs the host I/O (it reads the model through it)");
    }
    if (!placement || placement->n_files < 1) {
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "qwen4exp: create needs a placement naming every shard");
    }
    std::unique_ptr<Plan> pl(new Plan());
    TRY(plan(gguf, max_seq, t, placement, pl.get()));
    if (pl->m.ple_file < 0) {
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "qwen4exp: per_layer_token_embd.weight is missing (shard 2 required)");
    }
    TRY(check_inside(pl->h));
    int dev = 0;
    size_t free_b = 0, total_b = 0;
    std::set<std::pair<int, int>> shapes;
    auto collect = [&](const Mat& mm) {
        if (mm.code >= 0) shapes.insert({mm.code, mm.K});
    };
    for (const Layer& L : pl->m.layers) {
        for (const Mat* mm : {&L.hc_attn_norm, &L.hc_attn_di, &L.hc_attn_up, &L.hc_ffn_norm, &L.hc_ffn_di, &L.hc_ffn_up,
                              &L.qkvz, &L.ba, &L.conv_w, &L.dt_bias, &L.ssm_a, &L.ssm_norm, &L.ssm_out, &L.q, &L.k, &L.v,
                              &L.o, &L.q_norm, &L.k_norm, &L.idx_q_proj, &L.idx_k_proj, &L.idx_q_norm, &L.idx_k_norm,
                              &L.router, &L.sh_gate_inp, &L.sh_gate, &L.sh_up, &L.sh_down}) {
            collect(*mm);
        }
    }
    for (const Mat* mm : {&pl->m.ple_key, &pl->m.ple_value, &pl->m.ple_norm_key, &pl->m.ple_norm_query,
                          &pl->m.ple_norm_conv, &pl->m.ple_conv1d, &pl->m.out_hc_norm, &pl->m.out_hc_down,
                          &pl->m.out_hc_up, &pl->m.output}) {
        collect(*mm);
    }
    if (pl->m.cfg.draft_layer) {
        const DraftMats& d = pl->m.draft;
        for (const Mat* mm : {&d.enorm, &d.hnorm, &d.eh_proj, &d.head_norm, &d.head_down, &d.head_up}) collect(*mm);
    }
    TRY(check_reserve());
    TRY(init_device(&dev, &free_b, &total_b));
    if (t[kTExpertCompute] != 0) {
        // Preload hybrid kernels before reading free VRAM so driver code memory is accounted for on the first create.
        TRY(load_kernels(pl->m, shapes));
        TRY(ck(cudaMemGetInfo(&free_b, &total_b)));
    }
    TRY(check_reserve());
    if (pl->total > free_b) {
        return hyperburn_fail(HYPERBURN_ERR_OOM,
                            "qwen4exp: needs %.0f MiB of VRAM (dense weights %.0f MiB, buffers and caches %.0f MiB for "
                            "max_seq %d and pf_cols %d), but only %.0f MiB of %.0f MiB are free",
                            pl->total / kMiB, pl->wp.bytes / kMiB, pl->buffers / kMiB, max_seq, t[kTPfCols],
                            free_b / kMiB, total_b / kMiB);
    }
    std::unique_ptr<Q4Engine, void (*)(Q4Engine*)> e(new Q4Engine(), destroy_engine);
    e->m = pl->m;
    e->io = *io;
    e->reads.open(*io, kReadLimit);
    e->dev = dev;
    e->max_seq = max_seq;
    e->pf_cols = t[kTPfCols];
    e->gemv_nc = t[kTGemvCols];
    e->kv_mode = t[kTKvMode];
    e->kv_vram_mib = t[kTKvVramMib];
    e->kv_tiered = pl->kv_tiered;
    e->kv_n_slots = pl->kv_n_slots;
    e->tc = pass_cols(t);
    e->bc = block_cols(t);
    e->kv_write_cap = kv_write_capacity(e->bc);
    e->vram = pl->total;
    e->layer_hits.assign(static_cast<size_t>(e->m.expert_layers()) * 3, 0);
    e->due.gdn.assign(e->m.cfg.n_layers, 0);
    e->before.since.reserve(static_cast<size_t>(e->m.cfg.n_layers) * kMaxPairs);
    TRY(ck(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking)));
    TRY(ck(cudaStreamCreateWithFlags(&e->copy_stream, cudaStreamNonBlocking)));
    TRY(ck(cudaEventCreateWithFlags(&e->ev_ids, cudaEventDisableTiming)));
    for (cudaEvent_t& ev : e->ev_fill) TRY(ck(cudaEventCreate(&ev)));
    for (cudaEvent_t& ev : e->ev_staged) TRY(ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)));
    TRY(check_fast_math(e->stream));
    // Weights: Mats point into the blob (describe fills their offsets directly into e->m).
    TRY(alloc_vram(pl->wp.bytes, &e->wblob, t[kTRefuseVram] == 1));
    WeightPlan wp;
    TRY(describe(pl->h, &e->m, &wp));
    TRY(load_weights(e.get(), wp));
    auto bind = [&](Mat& mm) { mm.w = e->wblob + mm.off; };
    for (Layer& L : e->m.layers) {
        for (Mat* mm : {&L.hc_attn_norm, &L.hc_attn_di, &L.hc_attn_up, &L.hc_ffn_norm, &L.hc_ffn_di, &L.hc_ffn_up,
                        &L.qkvz, &L.ba, &L.conv_w, &L.dt_bias, &L.ssm_a, &L.ssm_norm, &L.ssm_out, &L.q, &L.k, &L.v,
                        &L.o, &L.q_norm, &L.k_norm, &L.idx_q_proj, &L.idx_k_proj, &L.idx_q_norm, &L.idx_k_norm,
                        &L.router, &L.sh_gate_inp, &L.sh_gate, &L.sh_up, &L.sh_down}) {
            if (mm->code >= 0) bind(*mm);
        }
    }
    for (Mat* mm : {&e->m.ple_key, &e->m.ple_value, &e->m.ple_norm_key, &e->m.ple_norm_query, &e->m.ple_norm_conv,
                    &e->m.ple_conv1d, &e->m.out_hc_norm, &e->m.out_hc_down, &e->m.out_hc_up, &e->m.output}) {
        bind(*mm);
    }
    if (e->m.cfg.draft_layer) {
        DraftMats& d = e->m.draft;
        for (Mat* mm : {&d.enorm, &d.hnorm, &d.eh_proj, &d.head_norm, &d.head_down, &d.head_up}) bind(*mm);
    }
    // Buffers, caches, states. When dynamic expert caching has at least one full layer of VRAM
    // (every planned placement) and wide passes are enabled (tc > kMaxCols), wide-pass scratch overlays
    // borrowable decode-only expert slots at the tail of vram_blob instead of sitting idle in arena.
    const bool cpu = t[kTExpertCompute] != 0;
    const uint64_t ws_bytes = wide_scratch_size(e->m, e->tc, e->bc, max_seq, cpu);
    const size_t total_ex = static_cast<size_t>(e->m.expert_layers()) * kNExp;
    bool all_preloaded = false;
    if (placement->expert_tier && placement->n_moe_layers == e->m.expert_layers() && placement->n_experts == kNExp) {
        all_preloaded = std::all_of(placement->expert_tier, placement->expert_tier + total_ex,
                                    [](uint8_t tier) { return tier == HYPERBURN_TIER_VRAM; });
    }
    const bool overlap_wide = ws_bytes > 0 && !all_preloaded && placement->vram_expert_bytes >= 256 * slot_bytes(e->m);
    const uint64_t perm_bb = perm_arena_bytes(e->m, e->bc, max_seq, e->kv_mode, e->kv_tiered, e->kv_n_slots);
    const uint64_t arena_bb = overlap_wide ? perm_bb : perm_bb + ws_bytes;
    TRY(alloc_vram(arena_bb, &e->arena, t[kTRefuseVram] == 2));
    Arena a{e->arena, 0};
    carve_permanent(a, e->m, e->bc, max_seq, e->kv_mode, e->kv_tiered, e->kv_n_slots, &e->b_narrow, &e->m.layers);
    carve_scratch(a, e->m, kMaxCols, kMaxCols, max_seq, true, false, &e->b_narrow);
    e->b_wide = e->b_narrow;
    if (ws_bytes > 0 && !overlap_wide) {
        a.off = align256(a.off);
        carve_scratch(a, e->m, e->tc, e->bc, max_seq, false, cpu, &e->b_wide);
    }
    e->b = e->b_narrow;
    TRY(ck(cudaMemsetAsync(e->b.best, 0, sizeof(unsigned long long) * kMaxCols, e->stream)));
    // Pinned host memory + expert tiers.
    TRY(load_embd(e.get()));
    void* q = nullptr;
    TRY(pin(static_cast<uint64_t>(e->tc) * e->m.embd_row_bytes, "embedding rows", &q));
    e->h_rows = static_cast<uint8_t*>(q);
    TRY(pin(static_cast<uint64_t>(e->tc) * kPleHeads * e->m.ple_row_bytes, "PLE rows", &q));
    e->h_ple_raw = static_cast<uint8_t*>(q);
    TRY(pin(sizeof(int) * e->tc * kNUsed, "router ids", &q));
    e->h_ids = static_cast<int*>(q);
    TRY(pin(sizeof(const uint8_t*) * kMaxGroups * kMaxPairs, "expert pair tables", &q));
    e->h_pair_ptrs = static_cast<const uint8_t**>(q);
    std::vector<KvArray> lent;
    for (const Layer& L : e->m.layers) {
        const auto lend = [&](auto* at, uint64_t values) {
            if (at && t[kTLendKv] != 0) lent.push_back({reinterpret_cast<uint8_t*>(at), kHkv * values * sizeof(*at)});
        };
        lend(L.kc, kHd);  // null: another format, or no attention layer
        lend(L.vc, kHd);
        lend(L.kq, kHd);
        lend(L.vq, kHd);
        lend(L.vq4, kV4WordsPerHead);
    }
    TRY(init_experts(e->ex, e->m, e->io, placement, e->copy_stream, free_b, total_b, t[kTRefuseVram] == 3,
                     overlap_wide ? ws_bytes : 0, lent, max_seq));
    if (overlap_wide) {
        Arena wa{reinterpret_cast<char*>(e->ex.vram_blob + e->ex.wide_scratch_off), 0};
        carve_scratch(wa, e->m, e->tc, e->bc, max_seq, false, cpu, &e->b_wide);
    }
    e->vram = pl->wp.bytes + arena_bb + e->ex.vram_bytes + kReserve;
    TRY(init_wide(*e, cpu));
    if (cpu && !e->ex.full_preload) {  // a full preload misses nothing
        TRY(pin(sizeof(Handoff), "the experts' handoff", &q));
        std::memset(q, 0, sizeof(Handoff));
        e->hy.h = static_cast<Handoff*>(q);
        e->hy.stand_in.reset(new hyperburn::cpu::StandIn(kPatience, [engine = e.get()] { serve_instead(*engine); }));
        TRY(ck(cudaMemsetAsync(e->b.hand_idle, 0, sizeof(unsigned long long) * 2, e->stream)));
        TRY(pin(sizeof(Prediction) * kMaxLookahead, "the lookahead's predictions", &q));
        std::memset(q, 0, sizeof(Prediction) * kMaxLookahead);
        e->look.h = static_cast<Prediction*>(q);
        TRY(ck(cudaMemsetAsync(e->b.predicted, 0, sizeof(int) * kPredictStateInts, e->stream)));
    }
    apply_tunables(*e, t);
    TRY(ck(cudaStreamSynchronize(e->stream)));
    // Last, so that they take what is left and not what the others need. Tiered KV RAM comes first
    // (required for the requested context), then snapshot slots, then the experts' RAM tier.
    auto mib = [&](int tunable) { return static_cast<uint64_t>(t[tunable]) << 20; };
    uint64_t available = mib(kTRamAvailable);
    if (e->kv_tiered) {
        const int n_blocks = (max_seq + kIdxPool - 1) / kIdxPool;
        const int ram_blocks = std::max(0, n_blocks - kKvDenseBlocks);
        const size_t blk_b = kv_block_bytes(e->kv_mode);
        const uint64_t per_layer_b = static_cast<uint64_t>(ram_blocks) * blk_b;
        int n_attn = 0;
        for (const Layer& L : e->m.layers) {
            if (!L.linear) ++n_attn;
        }
        e->kv_tier.resize(e->m.layers.size());
        e->kv_seen_mark.assign(static_cast<size_t>(n_blocks), 0ull);
        TRY(pin(sizeof(int) * kIdxBatch * kIdxTopBlocks, "tiered KV selected blocks", &q));
        e->h_idx_sel = static_cast<int*>(q);
        TRY(pin(sizeof(int) * kIdxBatch * kIdxTopBlocks, "tiered KV slot table", &q));
        e->h_sel_slots = static_cast<int*>(q);
        TRY(pin(sizeof(int) * kIdxBatch, "tiered KV tail slots", &q));
        e->h_tail_slots = static_cast<int*>(q);
        TRY(pin(sizeof(int) * n_attn * e->kv_write_cap, "tiered KV write slots", &q));
        e->h_write_slots = static_cast<int*>(q);
        TRY(pin(static_cast<size_t>(kKvStageBlocks) * blk_b, "tiered KV staging buffer", &q));
        e->h_kv_stage = static_cast<uint8_t*>(q);
        TRY(pin(sizeof(int) * kKvStageBlocks, "tiered KV miss slots", &q));
        e->h_miss_slots = static_cast<int*>(q);
        int aidx = 0;
        uint64_t kv_ram_total = 0;
        for (size_t l = 0; l < e->m.layers.size(); ++l) {
            if (e->m.layers[l].linear) continue;
            uint8_t* hbuf = nullptr;
            if (per_layer_b > 0) {
                TRY(pin(per_layer_b, "tiered KV cache in RAM", &q));
                hbuf = static_cast<uint8_t*>(q);
                kv_ram_total += per_layer_b;
            }
            e->kv_tier[l].init(e->m.layers[l].kv_blocks, hbuf, n_blocks, e->kv_n_slots, blk_b, aidx++);
        }
        if (available > 0) {
            available = available > kv_ram_total ? available - kv_ram_total : 1;
        }
    }
    make_slots(*e, t[kTSnapshotSlots], mib(kTRamMargin), available);
    // 0 would ask the system.
    if (available > 0) {
        available = std::max<uint64_t>(1, available - e->slots.count() * slot_floats(e->m) * sizeof(float));
    }
    TRY(load_ram_tier(e->ex, e->m, e->io, *placement, {mib(kTRamMargin), available, mib(kTPinLimit)}));
    apply_tunables(*e, t);  // again: the lookahead depends on the RAM tier. Allocates nothing now
    info->vocab = e->m.cfg.vocab;
    info->n_layers = e->m.cfg.n_layers;
    info->d_model = kD;
    info->max_seq = max_seq;
    info->has_mtp = e->m.cfg.draft_layer ? 1 : 0;
    info->max_cols = kMaxCols;
    info->n_snapshot_slots = e->slots.count();
    info->vram_bytes = e->vram;
    if (e->slots.count() > 0) {  // without a slot, nothing could go on from a loaded KV cache
        e->state_format = state_format(e->m, e->kv_mode, kKvModeNames[e->kv_mode]);
        info->slot_bytes = saved_slot_bytes(e->m);
        info->state_format = e->state_format.c_str();
    }
    *out = reinterpret_cast<hyperburn_engine*>(e.release());
    return HYPERBURN_OK;
}

hyperburn_status q_create(const char* gguf, int32_t max_seq, const int32_t* tunables, const hyperburn_placement* placement,
                        const hyperburn_host_io* io, hyperburn_engine** out, hyperburn_model_info* info) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!gguf || !out || !info) return hyperburn_fail(HYPERBURN_ERR_INVALID, "create: NULL argument");
        *out = nullptr;
        bool expect = false;
        if (!g_live.compare_exchange_strong(expect, true)) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "qwen4exp: one instance per process; destroy the live one first");
        }
        // Released unless create succeeds, also when create_impl throws (hyperburn_guard catches it above us).
        struct Release {
            bool keep = false;
            ~Release() {
                if (!keep) g_live = false;
            }
        } release;
        const hyperburn_status st = create_impl(gguf, max_seq, tunables, placement, io, out, info);
        release.keep = st == HYPERBURN_OK;
        return st;
    });
}

void q_destroy(hyperburn_engine* e) {
    if (!e) return;
    destroy_engine(E(e));
    g_live = false;
}

hyperburn_status use_device(const Q4Engine& e) {
    if (e.stuck) return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: the GPU did not finish an earlier call");
    const cudaError_t err = cudaSetDevice(e.dev);
    if (err != cudaSuccess) return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: cudaSetDevice: %s", cudaGetErrorString(err));
    return HYPERBURN_OK;
}

hyperburn_status check_tokens(const Q4Engine& e, const int32_t* tokens, int32_t n, const char* fn) {
    for (int32_t i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= e.m.cfg.vocab) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: token %d at %d outside the vocabulary", fn, tokens[i], i);
        }
    }
    return HYPERBURN_OK;
}

// After a round, nothing goes on from it before the caller has said what of it counts.
hyperburn_status check_committed(const Q4Engine& e, const char* fn) {
    if (e.round == 0) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: the previous round has not been committed (call commit)", fn);
}

// How many of seq_tokens can be gone back to or handed out. Not the columns of a round that waits for its commit: only
// that fills the draft layer's caches for them.
size_t held_tokens(const Q4Engine& e) {
    return e.round > 0 ? std::min(e.seq_tokens.size(), static_cast<size_t>(e.p)) : e.seq_tokens.size();
}

hyperburn_status check_slot(const Q4Engine& e, int32_t slot, const char* fn) {
    if (slot >= 0 && slot < e.slots.count()) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: slot %d outside 0..%d", fn, slot, e.slots.count() - 1);
}

// For the calls that name a slot, but for prefill.
hyperburn_status check_slot_call(const hyperburn_engine* eng, int32_t slot, const char* fn) {
    if (!eng) return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: NULL engine", fn);
    const Q4Engine& e = *reinterpret_cast<const Q4Engine*>(eng);
    if (e.slots.count() == 0) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "%s: this engine has no snapshot slots", fn);
    return check_slot(e, slot, fn);
}

hyperburn_status check_snaps(const Q4Engine& e, const hyperburn_snap* snaps, int32_t n_snaps, int32_t start, int32_t n) {
    if (n_snaps > 0 && e.slots.count() == 0) {
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: this engine has no snapshot slots");
    }
    int32_t before = start;
    for (int32_t i = 0; i < n_snaps; ++i) {
        const auto [pos, slot] = snaps[i];
        TRY(check_slot(e, slot, "prefill"));
        if (pos <= before || pos >= n) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: snapshot pos %d (slot %d) outside %d..%d", pos, slot,
                                before + 1, n - 1);
        }
        before = pos;
    }
    return HYPERBURN_OK;
}

hyperburn_status q_prefill(hyperburn_engine* eng, const int32_t* tokens, int32_t n, int32_t start,
                         const hyperburn_snap* snaps, int32_t n_snaps, int32_t* first, float* last_logits) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!eng || !tokens || !first || (n_snaps > 0 && !snaps)) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: NULL argument");
        }
        if (n_snaps < 0) return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: n_snaps %d", n_snaps);
        Q4Engine& e = *E(eng);
        if (n < 1 || n > e.max_seq) return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: n %d outside 1..%d", n, e.max_seq);
        if (start < 0 || start >= n) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: start %d outside 0..%d", start, n - 1);
        }
        TRY(check_snaps(e, snaps, n_snaps, start, n));
        TRY(check_tokens(e, tokens, n, "prefill"));
        // The only position to continue from is the committed end, which restore moves.
        if (start > 0) {
            if (!e.ready) return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: start %d but no sequence is loaded", start);
            TRY(check_committed(e, "prefill"));
            if (start != e.p) {
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: start %d but the engine holds %d tokens", start, e.p);
            }
            if (!std::equal(tokens, tokens + start, e.seq_tokens.begin())) {
                return hyperburn_fail(HYPERBURN_ERR_INVALID,
                                    "prefill: tokens [0, %d) differ from the sequence the engine holds", start);
            }
        }
        TRY(use_device(e));
        e.ready = false;
        for (const hyperburn_snap* s = snaps; s != snaps + n_snaps; ++s) e.slots.drop(s->slot);
        int32_t f0 = 0;
        Call call(e);
        if (start == 0) {
            e.p = 0;
            TRY(reset_state(e));
        }
        e.fill_recorded = false;
        // From here on the attention caches hold no more than the passes that ended have written.
        e.seq_tokens.resize(static_cast<size_t>(start));
        TRY(release_kv(e, n));
        const hyperburn_snap* next = snaps;
        Snaps here;
        for (int c0 = start; c0 < n; c0 += e.pf_cols) {
            const int T = std::min(e.pf_cols, n - c0);
            const bool last = c0 + T == n;
            here.clear();
            for (; next != snaps + n_snaps && next->pos <= c0 + T; ++next) here.push_back({next->pos - c0, next->slot});
            if (T > kMaxCols) {
                TRY(pass(e, tokens + c0, T, c0, last ? 1 : 0, true, here));
                if (last) TRY(fetch(e, 1, &f0, last_logits, e.m.cfg.vocab));
            } else {
                TRY(narrow_pass(e, call, tokens + c0, T, c0, last ? 1 : 0, &f0, last_logits));
                TRY(accept_with_snaps(e, c0, T, here));
            }
            e.seq_tokens.insert(e.seq_tokens.end(), tokens + c0, tokens + c0 + T);
        }
        for (const hyperburn_snap* s = snaps; s != snaps + n_snaps; ++s) {
            e.slots.prefix[s->slot].assign(tokens, tokens + s->pos);
        }
        call.ok = true;
        e.p = n;
        e.ready = true;
        e.restored = false;
        *first = f0;
        return HYPERBURN_OK;
    });
}

// A narrow pass at the end of the sequence, and the argmax of its columns. The caller says how many of them count.
hyperburn_status decode(Q4Engine& e, const int32_t* tokens, int T, int32_t* argmax, bool fill_mtp = true,
                        bool park_pool = true) {
    TRY(use_device(e));
    e.ready = false;
    e.seq_tokens.resize(static_cast<size_t>(e.p));  // a restore leaves more
    Call call(e, park_pool);
    TRY(narrow_pass(e, call, tokens, T, e.p, T, argmax, nullptr, fill_mtp));
    call.ok = true;
    e.seq_tokens.insert(e.seq_tokens.end(), tokens, tokens + T);
    e.ready = true;
    return HYPERBURN_OK;
}

hyperburn_status q_forward(hyperburn_engine* eng, const int32_t* tokens, int32_t n, int32_t pos, int32_t* argmax) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!eng || !tokens || !argmax) return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: NULL argument");
        Q4Engine& e = *E(eng);
        if (!e.ready) return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: no sequence (call prefill)");
        TRY(check_committed(e, "forward"));
        if (n < 1 || n > kMaxCols) return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: n %d outside 1..%d", n, kMaxCols);
        if (pos != e.p) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: pos %d is not the committed end %d", pos, e.p);
        }
        if (pos + n > e.max_seq) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: pos %d + n %d exceeds max_seq %d", pos, n, e.max_seq);
        }
        TRY(check_tokens(e, tokens, n, "forward"));
        TRY(decode(e, tokens, n, argmax));
        e.fill_recorded = false;
        accept_columns(e, n);
        e.p += n;
        e.restored = false;
        return HYPERBURN_OK;
    });
}

hyperburn_status q_set_tunables(hyperburn_engine* eng, const int32_t* tunables) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!eng) return hyperburn_fail(HYPERBURN_ERR_INVALID, "set_tunables: NULL argument");
        Q4Engine& e = *E(eng);
        std::array<int32_t, kTCount> t{};
        TRY(read_tunables(tunables, &t));
        for (int i = 0; i < kTCount; ++i) {
            if (t[i] == e.tunables[i]) continue;
            // About layers that miss an expert: with all of them in VRAM these change nothing.
            const bool hybrid = i == kTExpertCompute || i == kTCpuThreads || i == kTPromoteMax ||
                                i == kTLookahead || i == kTLookaheadExtra;
            if (i == kTLfuAge || i == kTPfSplit || i == kTDraftVocab ||
                (hybrid && (e.hy.h || e.ex.full_preload))) {
                continue;
            }
            return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: this engine cannot change %s after create",
                                kTunables[i].name);
        }
        e.ready = false;
        e.slots.drop_all();
        stop_reads(e);
        TRY(use_device(e));
        TRY(ck(cudaStreamSynchronize(e.stream)));
        e.fill_recorded = false;
        TRY(finish_promotions(e, true));
        TRY(release_kv(e, 0));
        TRY(reset_experts(e));
        apply_tunables(e, t);
        return HYPERBURN_OK;
    });
}

// The drafts of a round that come from the draft layer: draft_chain, and how many there are. A round goes on without
// those that fail, down to none.
int make_drafts(Q4Engine& e, int32_t g, int from, int k, float keep_above, Draft* out, bool park_pool = true) {
    int made = from;
    if (draft_chain(e, g, from, k, keep_above, out, nullptr, &made, park_pool) != AK_OK) {
        std::fprintf(stderr, "%s; the round goes on with the %d drafts before that\n", hyperburn_last_error(), made);
    }
    return made;
}

// A round makes its drafts first, from the residual of the last column that counts. Then one pass verifies them and
// fills the draft layer's caches for them. The columns that the round before left due are replayed by that pass, as by
// any other: a draft needs only the residual.
hyperburn_status q_round(hyperburn_engine* eng, const hyperburn_round_in* in, hyperburn_round_out* out) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!eng || !in || !out) return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: NULL argument");
        Q4Engine& e = *E(eng);
        if (!e.ready) return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: no sequence (call prefill)");
        TRY(check_committed(e, "round"));
        if (e.restored) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: a slot was just restored; call prefill (start = %d) or "
                                "forward first", e.p);
        }
        if (in->kind < HYPERBURN_ROUND_MTP || in->kind > HYPERBURN_ROUND_LOOKUP_GATED) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: unknown kind %d", in->kind);
        }
        if (in->k < 0 || in->k >= kMaxCols || in->k_mtp < 0 || in->k_mtp >= kMaxCols) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: k %d / k_mtp %d outside 0..%d", in->k, in->k_mtp,
                                kMaxCols - 1);
        }
        const bool gate = in->kind == HYPERBURN_ROUND_LOOKUP_GATED;
        if (gate && (in->k == 0 || in->k_mtp == 0)) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID,
                                "round: LOOKUP_GATED needs k > 0 and k_mtp > 0 (got k %d, k_mtp %d); use LOOKUP", in->k,
                                in->k_mtp);
        }
        if (in->kind != HYPERBURN_ROUND_LOOKUP && !e.m.cfg.draft_layer) {
            return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "round: this model has no draft layer (has_mtp = 0); use LOOKUP");
        }
        const int n_lookup = in->kind == HYPERBURN_ROUND_MTP ? 0 : in->k;
        const int n_mtp = in->kind == HYPERBURN_ROUND_LOOKUP ? 0 : in->k_mtp;
        if (n_lookup > 0 && !in->lookup) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: lookup is NULL with k %d", in->k);
        }
        const int widest = std::max(n_lookup, n_mtp) + 1;
        if (widest > e.max_seq - e.p) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: %d tokens + %d columns exceed max_seq %d", e.p, widest,
                                e.max_seq);
        }
        std::array<int32_t, kMaxCols> tokens{in->g};
        std::copy_n(in->lookup, n_lookup, tokens.begin() + 1);
        TRY(check_tokens(e, tokens.data(), n_lookup + 1, "round"));
        TRY(use_device(e));

        // Keep the CPU pool spinning across drafting and verification (1 wake/park per round instead of 3).
        struct PoolPark {
            Q4Engine& e;
            ~PoolPark() {
                if (e.hy.pool) e.hy.pool->end();
                if (e.hy.wide_pool) e.hy.wide_pool->end();
            }
        } pool_park{e};

        const double began = now_ms();
        double first_ms = 0.0;
        double chain_ms = 0.0;
        int k = n_lookup;
        int made = 0;  // by the draft layer, with one that is dropped
        bool rejected = false;
        std::array<float, kMaxCols> draft_p{};
        if (n_mtp > 0) {
            std::array<Draft, kMaxCols> drafts{};
            made = make_drafts(e, in->g, 0, 1, in->keep_above, drafts.data(), false);
            first_ms = now_ms() - began;
            // Previous q_commit's mtp_fill ran ahead of draft 0 on e.stream and is already included in first_ms.
            e.fill_recorded = false;
            // Without a first draft there is no gate, and the lookup's drafts stand.
            rejected = gate && made == 1 && drafts[0].token != in->lookup[0];
            if (!gate || rejected) {
                if (n_mtp > 1 && sure_drafts(drafts.data(), made, in->keep_above) == 1) {
                    const double chain_began = now_ms();
                    made = make_drafts(e, in->g, 1, n_mtp, in->keep_above, drafts.data(), false);
                    chain_ms = now_ms() - chain_began;
                }
                k = sure_drafts(drafts.data(), made, in->keep_above);
                for (int i = 0; i < k; ++i) {
                    tokens[i + 1] = drafts[i].token;
                    draft_p[i + 1] = drafts[i].p;
                }
            }
        }
        const double drafted = now_ms();
        std::array<int32_t, kMaxCols> target{};
        TRY(decode(e, tokens.data(), k + 1, target.data(), false, false));
        const double verified = now_ms();
        // When no draft ran in this round, the previous q_commit's mtp_fill ran ahead of decode on e.stream;
        // attribute its GPU time to first_ms (the fill cost) rather than verify_ms.
        float fill = 0.f;
        if (e.fill_recorded) {
            const ak_status st = ck(cudaEventElapsedTime(&fill, e.ev_fill[0], e.ev_fill[1]));
            if (st != AK_OK) {
                e.seq_tokens.resize(static_cast<size_t>(e.p));  // there is no round to commit
                return st;
            }
            e.fill_recorded = false;
        }

        *out = {};
        out->k = k;
        out->gate_rejected = rejected ? 1 : 0;
        std::copy_n(target.begin(), k + 1, out->target);
        std::copy_n(tokens.begin(), k + 1, out->draft);
        std::copy_n(draft_p.begin(), k + 1, out->draft_p);
        out->first_ms = static_cast<float>(first_ms) + fill;
        out->chain_ms = static_cast<float>(chain_ms);
        out->verify_ms = std::max(0.f, static_cast<float>(verified - drafted) - fill);
        e.round = k + 1;
        const float ms[] = {out->first_ms, out->chain_ms, out->verify_ms};
        const int count[] = {1, std::max(made - 1, 0), 1};
        for (int i = 0; i < kProfileKinds; ++i) {
            e.prof_ms[i] += ms[i];
            e.prof_n[i] += count[i];
        }
        return HYPERBURN_OK;
    });
}

hyperburn_status q_commit(hyperburn_engine* eng, int32_t n) {
    return hyperburn_guard([&]() -> hyperburn_status {
        if (!eng) return hyperburn_fail(HYPERBURN_ERR_INVALID, "commit: NULL engine");
        Q4Engine& e = *E(eng);
        if (!e.ready || e.round == 0) return hyperburn_fail(HYPERBURN_ERR_INVALID, "commit: no round to commit");
        if (n < 1 || n > e.round) return hyperburn_fail(HYPERBURN_ERR_INVALID, "commit: %d outside 1..%d", n, e.round);
        if (e.m.cfg.draft_layer) {
            TRY(use_device(e));
            TRY(ck(cudaEventRecord(e.ev_fill[0], e.stream)));
            TRY(mtp_fill(e, n, e.p));
            TRY(ck(cudaEventRecord(e.ev_fill[1], e.stream)));
            if (e.kv_tiered) {
                TRY(ck(cudaStreamSynchronize(e.stream)));
            } else {
                TRY(ck(cudaGetLastError()));
            }
            e.fill_recorded = true;
        }
        accept_columns(e, n);
        e.p += n;
        e.seq_tokens.resize(static_cast<size_t>(e.p));
        e.round = 0;
        return HYPERBURN_OK;
    });
}

hyperburn_status q_snapshot(hyperburn_engine* eng, int32_t slot) {
    return hyperburn_guard([&]() -> hyperburn_status {
        TRY(check_slot_call(eng, slot, "snapshot"));
        Q4Engine& e = *E(eng);
        if (!e.ready) return hyperburn_fail(HYPERBURN_ERR_INVALID, "snapshot: no sequence (call prefill)");
        TRY(check_committed(e, "snapshot"));
        TRY(use_device(e));
        e.slots.drop(slot);
        e.ready = false;
        Call call(e);
        TRY(flush_replay(e));
        TRY(save_states(e, slot, e.p));
        TRY(ck(cudaStreamSynchronize(e.stream)));
        call.ok = true;
        e.slots.prefix[slot].assign(e.seq_tokens.begin(), e.seq_tokens.begin() + e.p);
        e.ready = true;
        return HYPERBURN_OK;
    });
}

hyperburn_status q_restore(hyperburn_engine* eng, int32_t slot) {
    return hyperburn_guard([&]() -> hyperburn_status {
        TRY(check_slot_call(eng, slot, "restore"));
        Q4Engine& e = *E(eng);
        const std::vector<int32_t>& prefix = e.slots.prefix[slot];
        if (prefix.empty()) return hyperburn_fail(HYPERBURN_ERR_INVALID, "restore: slot %d is empty", slot);
        const size_t held = held_tokens(e);
        if (held < prefix.size() || !std::equal(prefix.begin(), prefix.end(), e.seq_tokens.begin())) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID,
                                "restore: the KV cache no longer holds the %zu tokens of slot %d (prefill them again)",
                                prefix.size(), slot);
        }
        TRY(use_device(e));
        e.ready = false;
        Call call(e);
        e.seq_tokens.resize(held);  // only now: a round stays as it was if the slot is refused
        TRY(load_states(e, slot, static_cast<int>(prefix.size())));
        TRY(ck(cudaStreamSynchronize(e.stream)));
        call.ok = true;
        accept_columns(e, 0);
        e.round = 0;
        e.fill_recorded = false;
        e.p = static_cast<int>(prefix.size());
        e.restored = true;
        e.ready = true;
        return HYPERBURN_OK;
    });
}

hyperburn_status q_drop_slot(hyperburn_engine* eng, int32_t slot) {
    TRY(check_slot_call(eng, slot, "drop_slot"));
    E(eng)->slots.drop(slot);
    return HYPERBURN_OK;
}

// ---- A conversation's state as bytes (qwen4exp_state.cuh)

hyperburn_status check_state_call(const hyperburn_engine* eng, const char* fn) {
    if (!eng) return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: NULL engine", fn);
    if (reinterpret_cast<const Q4Engine*>(eng)->slots.count() > 0) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "%s: this engine has no snapshot slots", fn);
}

hyperburn_status check_part(const Q4Engine& e, int32_t from, int32_t to, const char* fn) {
    if (from >= 0 && from % kIdxPool == 0 && from < to && to <= e.max_seq) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: a part of [%d, %d); it begins at a multiple of %d and ends by %d",
                        fn, from, to, kIdxPool, e.max_seq);
}

// What the caller's memory must have.
hyperburn_status check_bytes(const void* p, uint64_t bytes, uint64_t want, const char* fn) {
    if (!p) return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: NULL argument", fn);
    if (bytes == want) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: %llu bytes, but it takes %llu", fn,
                        static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(want));
}

// That the KV cache holds [0, pos) of the sequence.
hyperburn_status check_held(const Q4Engine& e, int32_t pos, const char* fn) {
    TRY(check_committed(e, fn));
    if (pos >= 1 && static_cast<size_t>(pos) <= e.seq_tokens.size()) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: position %d, but the engine holds %zu tokens", fn, pos,
                        e.seq_tokens.size());
}

// Waits for what earlier calls have queued: the fill of the draft layer after a commit, or the copy of a snapshot.
hyperburn_status drain(Q4Engine& e) { return ck(cudaStreamSynchronize(e.stream)); }

hyperburn_status q_kv_bytes(hyperburn_engine* eng, int32_t from, int32_t to, uint64_t* out) {
    return hyperburn_guard([&]() -> hyperburn_status {
        TRY(check_state_call(eng, "kv_bytes"));
        if (!out) return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_bytes: NULL argument");
        TRY(check_part(*E(eng), from, to, "kv_bytes"));
        kv_runs(*E(eng), from, to, out);
        return HYPERBURN_OK;
    });
}

hyperburn_status q_kv_save(hyperburn_engine* eng, int32_t from, int32_t to, void* dst, uint64_t bytes) {
    return hyperburn_guard([&]() -> hyperburn_status {
        TRY(check_state_call(eng, "kv_save"));
        Q4Engine& e = *E(eng);
        TRY(check_part(e, from, to, "kv_save"));
        TRY(check_held(e, to, "kv_save"));
        uint64_t want = 0;
        const std::vector<KvRun> runs = kv_runs(e, from, to, &want);
        TRY(check_bytes(dst, bytes, want, "kv_save"));
        TRY(use_device(e));
        const bool ready = std::exchange(e.ready, false);
        Call call(e);
        TRY(drain(e));
        StagedCopies copies(e, true);
        for (const KvRun& run : runs) TRY(copies.add(run, static_cast<uint8_t*>(dst) + run.off));
        TRY(copies.finish());
        call.ok = true;
        e.ready = ready;
        return HYPERBURN_OK;
    });
}

hyperburn_status q_kv_load(hyperburn_engine* eng, const int32_t* tokens, int32_t n, const hyperburn_kv_part* parts,
                         int32_t n_parts) {
    return hyperburn_guard([&]() -> hyperburn_status {
        TRY(check_state_call(eng, "kv_load"));
        if (!tokens || !parts || n_parts < 1) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_load: no tokens or no parts");
        }
        Q4Engine& e = *E(eng);
        std::vector<std::vector<KvRun>> runs;
        int32_t end = 0;
        for (const hyperburn_kv_part* p = parts; p != parts + n_parts; ++p) {
            TRY(check_part(e, p->from, p->to, "kv_load"));
            if (p->from > end || p->to <= end) {
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_load: a part of [%d, %d) after %d positions", p->from,
                                    p->to, end);
            }
            uint64_t want = 0;
            runs.push_back(kv_runs(e, p->from, p->to, &want));
            TRY(check_bytes(p->data, p->bytes, want, "kv_load"));
            end = p->to;
        }
        if (end != n) return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_load: %d tokens, but parts up to %d", n, end);
        TRY(check_tokens(e, tokens, n, "kv_load"));
        TRY(use_device(e));
        e.ready = false;
        e.slots.drop_all();
        e.seq_tokens.clear();
        Call call(e);
        e.p = 0;
        TRY(reset_state(e));  // leaves no block of a tiered cache in VRAM but the first ones, which are always there
        TRY(release_kv(e, n));
        TRY(reserve_kv(e, n));
        TRY(drain(e));
        StagedCopies copies(e, false);
        for (int32_t i = 0; i < n_parts; ++i) {
            // add only reads it: the copies go the other way.
            uint8_t* data = const_cast<uint8_t*>(static_cast<const uint8_t*>(parts[i].data));
            for (const KvRun& run : runs[i]) TRY(copies.add(run, data + run.off));
        }
        TRY(copies.finish());
        e.seq_tokens.assign(tokens, tokens + n);
        call.ok = true;
        e.restored = false;
        return HYPERBURN_OK;  // without e.ready: the recurrent state is that of no tokens
    });
}

hyperburn_status q_slot_save(hyperburn_engine* eng, int32_t slot, void* dst, uint64_t bytes) {
    return hyperburn_guard([&]() -> hyperburn_status {
        TRY(check_slot_call(eng, slot, "slot_save"));
        Q4Engine& e = *E(eng);
        const std::vector<int32_t>& prefix = e.slots.prefix[slot];
        if (prefix.empty()) return hyperburn_fail(HYPERBURN_ERR_INVALID, "slot_save: slot %d is empty", slot);
        TRY(check_bytes(dst, bytes, saved_slot_bytes(e.m), "slot_save"));
        TRY(use_device(e));
        const bool ready = std::exchange(e.ready, false);
        Call call(e);
        TRY(drain(e));
        call.ok = true;
        e.ready = ready;
        const hyperburn::PrefixMark mark = hyperburn::prefix_mark(prefix.data(), prefix.size());
        std::memcpy(dst, &mark, sizeof mark);
        // The slot has room for 3 raw keys of a layer. Those beyond the prefix are leftovers of another one.
        const size_t open = prefix.size() % kIdxPool;
        for (size_t l = 0; l < e.m.layers.size(); ++l) {
            if (e.m.layers[l].linear) continue;
            std::memset(idx_in_slot(e, slot, static_cast<int>(l)) + open * kIdxHd, 0,
                        (kIdxSnapKeys - open) * kIdxHd * sizeof(__half));
        }
        std::memcpy(static_cast<uint8_t*>(dst) + sizeof mark, e.slots.state[slot], bytes - sizeof mark);
        return HYPERBURN_OK;
    });
}

hyperburn_status q_slot_load(hyperburn_engine* eng, int32_t slot, int32_t pos, const void* src, uint64_t bytes) {
    return hyperburn_guard([&]() -> hyperburn_status {
        TRY(check_slot_call(eng, slot, "slot_load"));
        Q4Engine& e = *E(eng);
        TRY(check_bytes(src, bytes, saved_slot_bytes(e.m), "slot_load"));
        TRY(check_held(e, pos, "slot_load"));
        hyperburn::PrefixMark mark;
        std::memcpy(&mark, src, sizeof mark);
        if (!(mark == hyperburn::prefix_mark(e.seq_tokens.data(), static_cast<size_t>(pos)))) {
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "slot_load: this is not the state after the %d tokens held",
                                pos);
        }
        TRY(use_device(e));
        const bool ready = std::exchange(e.ready, false);
        Call call(e);
        TRY(drain(e));
        call.ok = true;
        e.ready = ready;
        e.slots.drop(slot);
        std::memcpy(e.slots.state[slot], static_cast<const uint8_t*>(src) + sizeof mark, bytes - sizeof mark);
        e.slots.prefix[slot].assign(e.seq_tokens.begin(), e.seq_tokens.begin() + pos);
        return HYPERBURN_OK;
    });
}

hyperburn_status q_profile(hyperburn_engine* eng, float* ms, int32_t* count, int32_t n_kinds) {
    if (!eng || !ms || !count || n_kinds < 0) return hyperburn_fail(HYPERBURN_ERR_INVALID, "profile: bad argument");
    const Q4Engine& e = *E(eng);
    for (int32_t i = 0; i < n_kinds; ++i) {
        ms[i] = i < kProfileKinds ? static_cast<float>(e.prof_ms[i]) : 0.0f;
        count[i] = i < kProfileKinds ? e.prof_n[i] : 0;
    }
    return HYPERBURN_OK;
}

hyperburn_status q_expert_stats(hyperburn_engine* eng, hyperburn_expert_stats* st) {
    if (!eng || !st) return hyperburn_fail(HYPERBURN_ERR_INVALID, "expert_stats: NULL argument");
    const Q4Engine& e = *E(eng);
    for (int t = 0; t < 3; ++t) {
        st->hits[t] = e.hits[t];
        st->bytes_in[t] = e.bytes_in[t];
    }
    st->stall_ms = e.stall_ms;
    if (e.hy.h) st->stall_ms += static_cast<double>(e.hy.h->idle_ns[0] + e.hy.h->idle_ns[1]) * 1e-6;
    st->cpu_ms = e.hy.cpu_ms;
    st->cpu_uses = e.hy.cpu_uses;
    st->promoted = e.hy.promoted;
    st->lookahead_runs = e.look.runs;
    st->predicted = e.look.read;
    st->predicted_used = e.look.used;
    st->direct_reads = e.direct_reads;
    st->file_waits = e.file_waits;
    st->file_wait_ms = e.file_wait_ms;
    st->ram_pinned_bytes = e.ex.pinned_bytes;
    st->ram_pageable_bytes = e.ex.ordinary_bytes;
    const int32_t n = std::max(0, std::min(st->n_layers, e.m.expert_layers()));
    if (st->layer_hits) std::copy_n(e.layer_hits.begin(), static_cast<size_t>(n) * 3, st->layer_hits);
    if (st->expert_uses && st->n_experts == kNExp) {
        std::copy_n(e.ex.uses.begin(), static_cast<size_t>(n) * kNExp, st->expert_uses);
    }
    st->n_layers = e.m.expert_layers();
    st->n_experts = kNExp;
    return HYPERBURN_OK;
}

hyperburn_status q_set_sampling(hyperburn_engine* eng, const hyperburn_sampling* s) {
    if (!eng) return hyperburn_fail(HYPERBURN_ERR_INVALID, "set_sampling: NULL engine");
    const char* msg = nullptr;
    if (!hyperburn::sample::validate(s, &msg)) return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s", msg);
    Q4Engine& e = *E(eng);
    if (hyperburn::sample::is_greedy(s)) {
        e.sampling_on = false;
        e.sampling = {};
    } else {
        e.sampling_on = true;
        e.sampling = *s;
    }
    return HYPERBURN_OK;
}

const char* const kArchitectures[] = {"qwen4exp"};

}  // namespace

const hyperburn_engine_desc& hyperburn_qwen4exp_cuda_desc() {
    static const hyperburn_engine_desc desc = {
        "qwen4exp",   "cuda",     kArchitectures, 1,          80,        kTunables, kTCount,
        q_vram_bytes, q_create,   q_destroy,      q_prefill,  q_forward, q_round,   q_commit,
        q_snapshot,   q_restore,  q_drop_slot,    q_profile,  q_expert_stats, q_set_tunables, q_set_sampling,
        q_kv_bytes,   q_kv_save,  q_kv_load,      q_slot_save, q_slot_load,
    };
    return desc;
}
