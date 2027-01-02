#pragma once

// The state of a qwen4exp engine.

#include "qwen4exp_experts.cuh"
#include "qwen4exp_hybrid.cuh"
#include "qwen4exp_lookahead.cuh"

#include "cpu/expert_pool.h"
#include "cpu/stand_in.h"
#include "host_reads.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int kProfileKinds = 3;
constexpr int kLfuAgeDefault = 4096;    // lookups between LFU counter halvings (0 = no aging)
constexpr std::chrono::seconds kHostWait{5};            // for the GPU, before the call fails
constexpr std::chrono::seconds kReadLimit{10};          // for any queued read to end, before the call fails
// How long the caller's thread may sit in the driver before the stand-in serves for it (a normal launch takes ~0.1 ms,
// while Windows WDDM driver pauses block until the GPU drains queued work). The GPU gives up after 1 s.
constexpr std::chrono::milliseconds kPatience{1};
constexpr std::chrono::milliseconds kStandInWait{10};

// Wide passes (qwen4exp_wide.cuh).
constexpr int kLoan = 256;           // slots of the VRAM cache a prompt's copies go through
constexpr int kWideMinBlocks = 2;    // a pass has as many blocks as this, unless
constexpr int kWideMinCols = 128;    // they would be smaller than this
constexpr int kWaveUses = 4096;      // uses one wave of launches computes
constexpr int kWaves = 32;           // waves the host may be ahead of the GPU
constexpr int kCpuUses = 4096;       // outputs of the CPU that one half of h_out holds, and Bufs::outs
constexpr int kCpuEarly = kCpuUses / 2;  // of these, what cpu_early may fill: the rest is split_missing's
constexpr int kCpuJobs = 64;         // jobs of one batch: few experts, so that their weights stay in the L3 cache
constexpr double kCpuBatchMs = 1.0;  // work for less than kCpuJobs jobs that is a batch as well (cpu_early)
constexpr int kRoutersAhead = 2;     // copy_early plans up to the end of the router after the next, at most
constexpr double kFirstMsPerCol = 0.02;  // GPU time of a column in one layer, until it is measured
constexpr float kWorthShare = 8.f;   // uses of an expert that all columns of a prompt chose, besides its count

struct WaveLists {
    int uses[kWaveUses];
    ExpertTile tiles[kWaveUses];
};

struct Bufs {
    float *R, *xn, *inv, *y, *inj, *g, *cur, *qkvz, *ba, *conv, *o, *blk;
    int8_t *xq, *loq, *cq, *oq;
    float *xd, *lod, *cd, *od;
    // MoE
    float *rlog, *wts, *sg, *gs, *us, *sh, *ybuf, *eg, *eu;
    int* ids;
    int* uses;          // a wave's lists [kWaveUses]
    ExpertTile* tiles;
    int8_t *swq, *esq;
    float *swd, *esd;
    float* outs;        // the CPU's outputs for a layer, from h_out [kCpuUses][kD]. Null if there are none
    const uint8_t** pair_ptrs;  // the current group's weights by pair [kMaxPairs]
    VramGroup* vram_groups;     // deduplicated VRAM experts for T <= kFusedMaxCols [kGroupMaxCols * kNUsed]
    int* n_vram_groups;         // device scalar count of vram_groups
    unsigned long long* hand_idle;  // ns spent in the hybrid pass's waits A and B [2]
    int* predicted;  // k_predict's blocks that are done [kMaxLookahead]
    // embedding rows, PLE, QSA indexer scratch, output
    uint8_t* rows;
    uint8_t* ple_raw;
    float *ple_e, *ple_val, *ple_gv, *ple_nv, *ple_conv_state;
    float* ple_saved;   // [kMaxCols][kDH]
    // The draft layer's (qwen4exp_mtp.cuh), null without one.
    float* mtp_h;     // [kDH], the trunk's residual at the last position of the sequence
    float* mtp_next;  // [kDH], the draft layer's own, for the next draft of a chain
    float* idx_scores;  // [kIdxBatch][max_seq / kIdxPool]
    int* idx_sel;       // [kIdxBatch][kIdxTopBlocks]
    int* kv_write_slots;  // tiered KV: [n_attn_layers][kv_write_cap]
    int* kv_tail_slots;   // tiered KV: [kIdxBatch]
    uint8_t* kv_stage;    // tiered KV: [kKvStageBlocks * block_bytes] staging for batched scatter/gather
    int* kv_miss_slots;   // tiered KV: [kKvStageBlocks] destination slots for k_kv_scatter
    float* logits;
    unsigned long long* best;
    int* arg;
};

struct PinnedRows {
    std::vector<uint8_t*> chunks;
    uint64_t rows_per_chunk = 0;
    uint64_t row_bytes = 0;
    uint64_t bytes = 0;
    const uint8_t* row(int tok) const {
        return chunks[tok / rows_per_chunk] + (tok % rows_per_chunk) * row_bytes;
    }
    void release() {
        for (uint8_t* c : chunks) cudaFreeHost(c);
        chunks.clear();
    }
};

struct HybridPass;

// What wide passes keep between layers and calls. The arrays by slot are empty when all experts are in VRAM.
struct Wide {
    WaveLists* h_lists = nullptr;    // pinned [kWaves]
    int8_t* h_xq = nullptr;          // pinned [tc][kD], the MoE inputs of the layer being computed
    float* h_xd = nullptr;           // pinned [tc][kD / 32]
    float* h_out = nullptr;          // pinned [2][kCpuUses][kD], the CPU's outputs, for one layer and the next
    int half = 0;
    cudaEvent_t ev_half[2] = {};     // the GPU has taken the last of a half's outputs from Bufs::outs to ybuf
    cudaEvent_t ev_sent = nullptr;   // the outputs copied to Bufs::outs so far are there
    cudaEvent_t ev_wave[kWaves] = {};
    std::vector<cudaEvent_t> ev_routed;  // by block: the router's choice is on the host, and its input in h_xq, h_xd
    uint64_t wave = 0, waves_ended = 0;  // numbers of the last wave launched, and of the last known to have ended
    uint64_t copy = 0, copies_ended = 0;
    std::deque<int> copies;              // slots of the copies not known to have ended
    std::vector<uint8_t> on_loan;        // by slot
    std::vector<uint64_t> slot_wave;     // by slot: the last wave that reads it
    std::vector<uint64_t> slot_copy;     // by slot: the copy that filled it, 0 = none of a wide pass
    std::vector<uint64_t> ram_copy;      // by RAM place: the last direct pinned copy reading it
    std::vector<float> worth;            // [n_layers * kNExp], in the unit of ExpertManager::freq
    double ms_per_byte = 0;  // of a copy to VRAM, measured when the engine is created
    // Measured, as moving averages.
    // By Layer::linear, per column: from the router of a block to that of the next. In between the GPU computes that
    // block's experts of the layer before, and its trunk.
    std::array<double, 2> ms_per_col = {kFirstMsPerCol, kFirstMsPerCol};
    double cpu_guess = 0;    // cpu_ms_for of the jobs queued
    double cpu_scale = 1;    // time of the CPU's part over cpu_ms_for's guess
    double link_free = 0;    // when the copies queued so far will have ended, by now_ms

    // Back to where create left it, between calls. The numbers of waves and copies go on.
    void forget() {
        std::fill(on_loan.begin(), on_loan.end(), uint8_t{0});
        std::fill(worth.begin(), worth.end(), 0.f);
        ms_per_col.fill(kFirstMsPerCol);
        cpu_guess = 0;
        cpu_scale = 1;
        link_free = 0;
    }

    void release() {
        for (cudaEvent_t ev : {ev_half[0], ev_half[1], ev_sent}) {
            if (ev) cudaEventDestroy(ev);
        }
        for (cudaEvent_t ev : ev_wave) {
            if (ev) cudaEventDestroy(ev);
        }
        for (cudaEvent_t ev : ev_routed) {
            if (ev) cudaEventDestroy(ev);
        }
        for (void* p : {static_cast<void*>(h_lists), static_cast<void*>(h_xq), static_cast<void*>(h_xd),
                        static_cast<void*>(h_out)}) {
            if (p) cudaFreeHost(p);
        }
    }
};

// What the hybrid pass keeps between layers and calls.
struct Hybrid {
    Handoff* h = nullptr;  // pinned
    std::unique_ptr<hyperburn::cpu::ExpertPool> pool;
    std::unique_ptr<hyperburn::cpu::ExpertPool> wide_pool;  // SMT pool for wide passes when cpu_threads == 0
    int threads = 0;        // asked of the pool
    int wide_threads = 0;   // asked of wide_pool (0 = use pool)
    bool on = false;        // expert_compute 1 or 2; needs h and pool
    std::vector<hyperburn::cpu::ExpertJob> jobs;
    bool scatter = false;   // expert_compute 2
    int promote_max = 0;
    uint64_t draws = 0;     // of scatter
    // Numbers of the handoff, from 1 on: the last layer's, the running or last pass's (its first layer's), and the
    // first one the running call may give.
    uint64_t last_layer = 0;
    uint64_t pass = 0;
    uint64_t call = 1;
    // Why a wait of the running call was given up, if one was: true from when the CPU has nothing left to compute for a
    // layer but experts the files have yet to give, until that layer's outputs are there in time.
    bool awaits_files = false;
    bool timed_out = false;  // the running call failed because a wait was given up, and not for another reason
    uint64_t repeated = 0;   // passes run again after that
    uint64_t jumps = 0;      // of the GPU's timer, seen so far (note_jumps)
    int base = 0, end = 0;  // the layers of the running or last pass
    // What the host is doing for the running pass, for the message of a wait that was given up.
    struct Progress {
        int layer = 0;        // the one it serves, or the next; from `end` on it has served them all
        bool posted = false;  // it has seen that the GPU posted the layer
        std::chrono::steady_clock::time_point since{};  // from when on: the layer is posted, or not yet
        int direct = 0;       // experts of the layer it has read directly, and how long that took
        double direct_ms = 0;
    } at;
    uint64_t cpu_uses = 0;
    uint64_t promoted = 0;
    double cpu_ms = 0;
    // Serves layers while the caller's thread is stuck in the driver (qwen4exp_serve.cuh, "Who serves").
    std::unique_ptr<hyperburn::cpu::StandIn> stand_in;
    HybridPass* running = nullptr;  // the pass under way
    hyperburn_status failed = HYPERBURN_OK;  // how the stand-in failed in this pass, and its message
    std::string failure;
};

// How often experts were used before a narrow pass, which must not depend on whether the pass takes a second try.
struct UseCounts {
    uint64_t hits[3] = {0, 0, 0};
    std::vector<uint64_t> layer_hits;
    uint64_t cpu_uses = 0;
    std::vector<size_t> since;  // the experts that ExpertManager::uses has counted once more since then, by key
};

// Snapshots of the recurrent states (qwen4exp_state.cuh).
struct Slots {
    std::vector<float*> state;                  // by slot, pinned
    std::vector<std::vector<int32_t>> prefix;   // by slot: the tokens whose state it holds, empty = none

    int count() const { return static_cast<int>(state.size()); }
    void drop(int slot) { prefix[slot].clear(); }
    void drop_all() {
        for (std::vector<int32_t>& p : prefix) p.clear();
    }
    void release() {
        for (float* p : state) cudaFreeHost(p);
        state.clear();
    }
};

// Columns of the last pass that belong to the sequence, but which a recurrent state lacks (qwen4exp_state.cuh).
struct Due {
    std::vector<int> gdn;  // by layer of the trunk, 0 for the attention layers
    int ple = 0;
    int h = 0;  // of these only the last matters: its residual, still in b.R, belongs in b.mtp_h
};

// O(1) LRU block cache for one attention layer when RAM-tiered KV is active (design §4.8).
// Logical blocks 0..kKvDenseBlocks-1 are permanently pinned in VRAM slots 0..kKvDenseBlocks-1.
// Logical blocks >= kKvDenseBlocks live in pinned RAM (`host`) and are cached in VRAM dynamic slots
// `kKvDenseBlocks .. n_slots - 1`.
struct KvTierCache {
    uint8_t* vram = nullptr;
    uint8_t* host = nullptr;  // pinned RAM for logical blocks [kKvDenseBlocks, n_blocks)
    int n_blocks = 0;
    int n_slots = 0;
    int n_dyn = 0;
    size_t block_bytes = 0;
    int attn_idx = -1;  // 0..n_attn-1
    std::vector<int32_t> blk_slot;
    std::vector<int32_t> slot_blk;
    std::vector<uint64_t> slot_epoch;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int head = -1;
    int tail = -1;
    uint64_t epoch = 0;

    void init(uint8_t* v, uint8_t* h, int blocks, int slots, size_t blk_b, int aidx) {
        vram = v;
        host = h;
        n_blocks = blocks;
        n_slots = slots;
        n_dyn = slots - kKvDenseBlocks;
        block_bytes = blk_b;
        attn_idx = aidx;
        blk_slot.resize(n_blocks);
        slot_blk.resize(n_dyn);
        slot_epoch.resize(n_dyn);
        prev.resize(n_dyn);
        next.resize(n_dyn);
        reset();
    }

    void reset() {
        for (int b = 0; b < n_blocks; ++b) blk_slot[b] = b < kKvDenseBlocks ? b : -1;
        for (int d = 0; d < n_dyn; ++d) {
            slot_blk[d] = -1;
            slot_epoch[d] = 0;
            prev[d] = d - 1;
            next[d] = d + 1 < n_dyn ? d + 1 : -1;
        }
        head = n_dyn > 0 ? 0 : -1;
        tail = n_dyn > 0 ? n_dyn - 1 : -1;
        epoch = 0;
    }

    void touch(int d) {
        if (d == head) return;
        const int p = prev[d], n = next[d];
        if (p >= 0) next[p] = n;
        if (n >= 0) prev[n] = p;
        else tail = p;
        prev[d] = -1;
        next[d] = head;
        if (head >= 0) prev[head] = d;
        head = d;
        if (tail < 0) tail = d;
    }

    // Ensures logical block `blk` is resident in VRAM and pinned for the current `epoch`.
    // Sets `*missed = true` if the block was not already in VRAM (caller must H2D-load if needed).
    // Returns its VRAM slot index, or < 0 if every dynamic slot is already pinned for `epoch`.
    int pin_block(int blk, bool* missed) {
        *missed = false;
        if (blk < kKvDenseBlocks) return blk;
        const int cur = blk_slot[blk];
        if (cur >= 0) {
            const int d = cur - kKvDenseBlocks;
            slot_epoch[d] = epoch;
            touch(d);
            return cur;
        }
        // Evict the least-recently-used dynamic slot not pinned in this epoch.
        int victim = tail;
        while (victim >= 0 && slot_epoch[victim] == epoch) victim = prev[victim];
        if (victim < 0) return -1;
        const int old = slot_blk[victim];
        if (old >= 0) blk_slot[old] = -1;
        const int slot = kKvDenseBlocks + victim;
        slot_blk[victim] = blk;
        blk_slot[blk] = slot;
        slot_epoch[victim] = epoch;
        touch(victim);
        *missed = true;
        return slot;
    }

    void release() {
        if (host) {
            cudaFreeHost(host);
            host = nullptr;
        }
    }
};

struct Q4Engine {
    Model m;
    hyperburn_host_io io{};
    hyperburn::HostReads reads;  // through the queue of `io`: n-gram rows and experts
    size_t rows_under_way = 0;  // of `reads`, the n-gram rows
    std::chrono::steady_clock::time_point rows_asked{};  // when the first of them was submitted
    int dev = 0;
    int max_seq = 0;
    int tc = 0;        // buffer columns of a pass: max(pf_cols, kMaxCols)
    int bc = 0;        // and of a block of a wide pass: between kMaxCols and pf_block
    int pf_cols = 0;
    int pf_split = 0;
    int gemv_nc = 0;
    int kv_mode = kKv8;
    int kv_vram_mib = 0;
    bool kv_tiered = false;
    int kv_n_slots = 0;
    int kv_write_cap = 0;  // per attention layer write-slot table capacity
    int lfu_age = kLfuAgeDefault;
    std::vector<int32_t> tunables;       // as set last
    uint64_t vram = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_ids = nullptr;
    cudaEvent_t ev_fill[2] = {};  // before and after a narrow pass fills the draft layer's caches
    cudaEvent_t ev_staged[2] = {};  // the copies through a half of h_rows have ended (StagedCopies)
    uint8_t* wblob = nullptr;
    char* arena = nullptr;
    Bufs b{};
    Bufs b_narrow{};  // active outside wide_pass
    Bufs b_wide{};    // active during wide_pass (points wide-only scratch into vram_blob tail when overlapped)
    PinnedRows embd;
    uint8_t* h_rows = nullptr;           // pinned [tc][kRowBytes]
    uint8_t* h_ple_raw = nullptr;        // pinned [tc][kPleHeads][ple_row_bytes]
    std::vector<std::pair<size_t, size_t>> ple_repeats;  // rows of h_ple_raw to fill from an earlier one: (to, from)
    int* h_ids = nullptr;                // pinned [tc][8]
    const uint8_t** h_pair_ptrs = nullptr;  // pinned [kMaxGroups][kMaxPairs], a layer's groups
    // RAM-tiered KV cache host state (non-null only when kv_tiered).
    std::vector<KvTierCache> kv_tier;    // indexed by layer (non-empty for attention layers)
    int* h_idx_sel = nullptr;            // pinned [kIdxBatch * kIdxTopBlocks]
    int* h_sel_slots = nullptr;          // pinned [kIdxBatch * kIdxTopBlocks]
    int* h_tail_slots = nullptr;         // pinned [kIdxBatch]
    int* h_write_slots = nullptr;        // pinned [n_attn * kv_write_cap]
    uint8_t* h_kv_stage = nullptr;       // pinned [kKvStageBlocks * block_bytes]
    int* h_miss_slots = nullptr;         // pinned [kKvStageBlocks]
    std::vector<uint64_t> kv_seen_mark;           // scratch [n_blocks] for unique-block sub-batching
    std::vector<int> kv_col_blks;                 // scratch for unique dynamic blocks in one column
    std::vector<std::pair<int, int>> kv_misses;   // scratch (blk, slot) pairs to H2D-load in one sub-batch
    uint64_t kv_seen_gen = 0;
    int draft_vocab = 0;                 // rows of the output matrix that drafts are taken from
    ExpertManager ex;
    Hybrid hy;
    Lookahead look;
    Wide wide;
    bool stuck = false;                  // the GPU did not finish its work in time: nothing may be reused or freed
    int p = 0;                           // committed positions
    int round = 0;                       // columns of a round that waits for its commit
    bool fill_recorded = false;          // ev_fill[0..1] holds an accepted-only mtp_fill queued by q_commit
    double prof_ms[kProfileKinds] = {};  // of all rounds: first, chain and verify, as hyperburn_round_out has them
    int prof_n[kProfileKinds] = {};      // rounds, drafts after a round's first, rounds
    Due due;
    // The tokens whose keys and values the attention caches hold: those of the committed positions, which PLE's n-gram
    // hashing reads too, and of such a round (but see held_tokens). After a restore, also the later committed ones,
    // until a pass or a draft writes there. Never more than ExpertManager::kv_limit.
    std::vector<int32_t> seq_tokens;
    bool ready = false;
    Slots slots;
    std::string state_format;            // of hyperburn_model_info
    bool restored = false;               // and no pass has run since
    // expert statistics by tier (VRAM = 0, RAM = 1, FILE = 2)
    uint64_t hits[3] = {0, 0, 0};
    uint64_t bytes_in[3] = {0, 0, 0};
    double stall_ms = 0;
    // of the hybrid passes
    uint64_t direct_reads = 0;  // experts read because a layer of a hybrid pass needed them
    uint64_t file_waits = 0;    // experts the host waited for with nothing else to compute
    double file_wait_ms = 0;
    std::vector<uint64_t> layer_hits;
    UseCounts before;
    bool sampling_on = false;
    hyperburn_sampling sampling{};
};

// Tags of `reads`: the number of an n-gram row, or this bit and the number of the place in the RAM tier that a part of
// an expert goes to.
constexpr uint64_t kExpertTag = 1ull << 63;

// Asks the host for an expert, into place p of the RAM tier. False if the host refused all of it, or a part: the place
// is empty then, or will be once the other parts have ended.
bool submit_expert(Q4Engine& e, int layer, int x, int p) {
    const Layer& L = e.m.layers[layer];
    const ExpertLayout at = expert_layout(L);
    hyperburn::RamCache& ram = e.ex.ram;
    uint8_t* to = ram.places[p].at;
    ram.empty(p);
    ram.fill(p, ExpertManager::key(layer, x), e.ex.lfu_tick);
    ram.places[p].asked = std::chrono::steady_clock::now();
    const std::pair<const ExpertMat*, uint64_t> parts[] = {{&L.e_gate, 0}, {&L.e_up, at.up}, {&L.e_down, at.down}};
    for (const auto& [m, off] : parts) {
        if (e.reads.submit(m->file, m->offset + static_cast<uint64_t>(x) * m->slice, m->slice, to + off,
                           kExpertTag | static_cast<uint64_t>(p)) == HYPERBURN_OK) {
            ram.begin_part(p);
            continue;
        }
        ram.refuse_part(p);
        return false;
    }
    return true;
}

// Takes the reads that have ended, waiting up to wait_ms for the first. An expert is in RAM from then on, or not if its
// read failed: a layer that needs it reads it again. An n-gram row that could not be read is an error.
ak_status take_reads(Q4Engine& e, int wait_ms) {
    ak_status failed = AK_OK;
    TRY(e.reads.poll(wait_ms, [&](uint64_t tag, hyperburn_status st) {
        if (tag & kExpertTag) {
            const int p = static_cast<int>(tag & ~kExpertTag);
            const hyperburn::RamPlace& place = e.ex.ram.places[p];
            if (e.ex.ram.end_part(p, st)) e.bytes_in[HYPERBURN_TIER_FILE] += place.bytes;
            if (place.reading == 0 && place.read_for != 0) --e.look.under_way;
            return;
        }
        --e.rows_under_way;
        if (st != HYPERBURN_OK) failed = hyperburn::HostReads::fail(tag, st);
    }));
    return failed;
}

// Ends the reads under way. An expert that was not there yet is in no memory afterwards.
void stop_reads(Q4Engine& e) {
    e.reads.cancel();
    e.ex.ram.drop_reads();
    e.look.stop();
}

// Puts the experts where they were when the engine was created, and forgets how often they were used. Between calls,
// once every background copy has ended. If it fails, no read is under way, and an expert that could not be read is in
// no memory: a layer that needs it reads it.
ak_status reset_experts(Q4Engine& e) {
    ExpertManager& ex = e.ex;
    if (ex.full_preload) return AK_OK;
    stop_reads(e);
    for (int sl = 0; sl < ex.n_slots; ++sl) ex.empty_slot(sl);
    std::fill(ex.freq.begin(), ex.freq.end(), 0u);
    ex.lfu_lookups = 0;
    e.wide.forget();
    TRY(preload_slots(ex, e.m, e.io, e.copy_stream));
    const int places = static_cast<int>(ex.ram_home.size());
    const uint64_t read = e.bytes_in[HYPERBURN_TIER_FILE];  // the statistics count what passes read
    auto away = [&](int p) { return ex.ram.places[p].key != ex.ram_home[p]; };
    auto home = [&](int p) {
        const size_t key = ex.ram_home[p];
        return std::pair(static_cast<int>(key / kNExp), static_cast<int>(key % kNExp));
    };
    for (int p = 0; p < places; ++p) {
        if (away(p)) ex.ram.empty(p);
    }
    for (int p = 0; p < places; ++p) {
        if (away(p)) (void)submit_expert(e, home(p).first, home(p).second, p);
    }
    ak_status st = AK_OK;
    while (e.reads.under_way() && st == AK_OK) st = take_reads(e, 100);
    e.bytes_in[HYPERBURN_TIER_FILE] = read;
    if (st != AK_OK) {
        e.reads.cancel();
        ex.ram.drop_reads();
        return st;
    }
    for (int p = 0; p < places; ++p) {
        if (away(p)) {  // the queue could not read it
            const auto [layer, x] = home(p);
            TRY(read_expert(e.io, e.m.layers[layer], x, ex.ram.places[p].at));
        }
        ex.ram.fill(p, ex.ram_home[p], 0);
    }
    return AK_OK;
}

// Waits until everything queued on a stream has run or failed; false if that takes longer than kHostWait. Leaves the
// last error message alone.
bool wait_idle(cudaStream_t s) {
    const auto t0 = std::chrono::steady_clock::now();
    while (cudaStreamQuery(s) == cudaErrorNotReady) {
        if (std::chrono::steady_clock::now() - t0 > kHostWait) return false;
        std::this_thread::yield();
    }
    return true;
}

}  // namespace
