#pragma once

// Rounds that can be taken back. A round verifies drafts in one pass, and only the accepted columns may count. What a
// pass writes by position (attention keys and values, the indexer's keys) needs nothing for that: the next pass writes
// the same positions again. It reads no pooled key of a rejected column either. A column sees the blocks of four tokens
// that are complete at its position, and the pass that completes a block pools it anew.
//
// The recurrent states (Gated DeltaNet of the linear layers, PLE's conv history) are different: they are sums over all
// columns before. So a pass of up to kMaxCols columns keeps its columns' inputs and leaves them out of the states, and
// the next one replays those that were accepted (qwen4exp_ops.cuh, "Columns that can be taken back"). They are `due`
// until its kernels for that state are launched. A prompt's wide passes write the states directly, after flush_replay.
//
// That a pass changes no state by itself also allows one that failed to be run again.
//
// The draft layer (qwen4exp_mtp.cuh) needs the trunk's residual one position back. For the first column of a pass, that
// is a state as well: the residual of the last column that counts, which stays in b.R until something needs it.
//
// A snapshot is a copy of the recurrent states after a prefix, in pinned memory. The attention caches are not in it:
// restore() asks whether they still hold the prefix. That goes for the indexer's pooled keys too, whatever was written
// after the prefix: the block of four tokens that is open at its end is pooled again by the pass that completes it, from
// raw keys that are either the prefix's own or written after the restore.

#include "qwen4exp_engine.cuh"
#include "qwen4exp_model.cuh"
#include "qwen4exp_ops.cuh"

#include "host_ram.h"
#include "prefix_mark.h"

#include "hyperburn/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Copies between VRAM and pinned memory, see k_move_words.
void move_words(const void* from, void* to, size_t bytes, cudaStream_t s) {
    const int n = static_cast<int>(bytes / sizeof(int));
    k_move_words<<<(n + 255) / 256, 256, 0, s>>>(static_cast<const int*>(from), static_cast<int*>(to), n);
}

// Where the caller puts beta and alpha of a layer's T columns: after those that k_gdn_conv fills in.
float* gdn_ba(const Q4Engine& e, int layer) { return e.b.ba + static_cast<size_t>(e.due.gdn[layer]) * 2 * kHv; }

// The conv and the delta rule of a linear layer, over what is due and T columns of b.qkvz from column c0 on: b.o.
// Without `save` nothing may be due (nothing_due); only then may c0 be other than 0. `from`: the first saved column that
// is due.
void launch_gdn_state(Q4Engine& e, int layer, int c0, int T, bool save, int from = 0) {
    const Layer& L = e.m.layers[layer];
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    int& due = e.due.gdn[layer];
    const size_t c = static_cast<size_t>(c0);
    float* ba = b.ba + c * 2 * kHv;
    float* conv = b.conv + c * kConvC;
    const auto f = [](const Mat& m) { return reinterpret_cast<const float*>(m.w); };
    const float eps = e.m.cfg.eps / static_cast<float>(kDk), scale = 1.0f / std::sqrt(static_cast<float>(kDk));
    const int channels = save ? kGdnSaved : kConvC;
    k_gdn_conv<<<(channels + 127) / 128, 128, 0, s>>>(b.qkvz + c * kQkvz, kQkvz, ba, L.conv_state, f(L.conv_w), conv,
                                                      T, L.saved + static_cast<size_t>(from) * kGdnSaved, due, save);
    k_gdn<<<dim3(kHv, kDk / kGdnRows), 256, 0, s>>>(conv, ba, f(L.dt_bias), f(L.ssm_a), L.gdn_state,
                                                    b.o + c * kDInner, T, eps, scale, due, save);
    due = 0;
}

// PLE's conv over what is due and T columns of b.ple_nv from column c0 on, and its addition to b.R. c0, from: as above.
void launch_ple_state(Q4Engine& e, int c0, int T, bool save, int from = 0) {
    const Bufs& b = e.b;
    const size_t at = static_cast<size_t>(c0) * kDH;
    k_ple_conv_add<<<kDH / 128, 128, 0, e.stream>>>(b.ple_nv + at, b.ple_gv + at, b.ple_conv_state,
                                                    reinterpret_cast<const __half*>(e.m.ple_conv1d.w), b.R + at, T,
                                                    b.ple_saved + static_cast<size_t>(from) * kDH, e.due.ple, save);
    e.due.ple = 0;
}

// Keeps the residual of the last column that is due, before b.R is written again. from: as below.
void settle_h(Q4Engine& e, int from = 0) {
    if (e.due.h > 0) {
        const int last = from + e.due.h - 1;
        move_words(e.b.R + static_cast<size_t>(last) * kDH, e.b.mtp_h, sizeof(float) * kDH, e.stream);
    }
    e.due.h = 0;
}

// Puts what is due into the states. They alone describe the committed sequence then. from: the first saved column that
// is due, if those before it are in the states already.
ak_status flush_replay(Q4Engine& e, int from = 0) {
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (e.due.gdn[l] > 0) launch_gdn_state(e, l, 0, 0, true, from);
    }
    if (e.due.ple > 0) launch_ple_state(e, 0, 0, true, from);
    settle_h(e, from);
    return ck(cudaGetLastError());
}

// What a pass that writes the states directly requires: the kernels would leave out columns that are due.
ak_status nothing_due(const Q4Engine& e) {
    const auto& gdn = e.due.gdn;
    const bool none = std::all_of(gdn.begin(), gdn.end(), [](int n) { return n == 0; });
    if (none && e.due.ple == 0 && e.due.h == 0) return AK_OK;
    return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: the recurrent state lacks columns of the last pass");
}

// The first n columns that the last pass computed, of up to kMaxCols, belong to the sequence.
void accept_columns(Q4Engine& e, int n) {
    for (int l = 0; l < e.m.cfg.n_layers; ++l) e.due.gdn[l] = e.m.layers[l].linear ? n : 0;
    e.due.ple = n;
    e.due.h = e.m.cfg.draft_layer ? n : 0;
}

// The state before the first token.
ak_status reset_state(Q4Engine& e) {
    for (const Layer& L : e.m.layers) {
        if (!L.linear) continue;
        TRY(ck(cudaMemsetAsync(L.conv_state, 0, sizeof(float) * kLinearState, e.stream)));
    }
    TRY(ck(cudaMemsetAsync(e.b.ple_conv_state, 0, sizeof(float) * kPleHist * kDH, e.stream)));
    if (e.m.cfg.draft_layer) TRY(ck(cudaMemsetAsync(e.b.mtp_h, 0, sizeof(float) * kDH, e.stream)));
    if (e.kv_tiered) {
        for (KvTierCache& kc : e.kv_tier) {
            if (kc.n_blocks > 0) kc.reset();
        }
    }
    accept_columns(e, 0);
    e.round = 0;
    e.fill_recorded = false;
    e.seq_tokens.clear();
    return AK_OK;
}

// ---- Snapshots
//
// A slot holds the states of the linear layers, one after the other, then PLE's history, the draft layer's residual,
// and the up to 3 open-block raw indexer keys of every attention layer (including the draft layer; design 4.7).
// The planner counts SNAPSHOT_SLOT_BYTES for a slot, ~0.87 MiB more than it has now.

// Snapshots a pass takes: at column `pos` of what it computes, counted from 1 on, into `slot`.
using Snaps = std::vector<hyperburn_snap>;

uint64_t slot_floats(const Model& m) {
    const auto linear = std::count_if(m.layers.begin(), m.layers.end(), [](const Layer& L) { return L.linear; });
    const auto attn = static_cast<uint64_t>(m.layers.size()) - static_cast<uint64_t>(linear);
    static_assert((kIdxSnapKeys * kIdxHd) % 2 == 0, "open-block raw keys fit a whole number of floats");
    return static_cast<uint64_t>(linear) * kLinearState + kPleHist * kDH + (m.cfg.draft_layer ? kDH : 0) +
           attn * (kIdxSnapKeys * kIdxHd / 2);
}

// Where a slot has the state of a layer, or for n_layers PLE's.
float* in_slot(const Q4Engine& e, int slot, int layer) {
    const auto& layers = e.m.layers;
    const auto before = std::count_if(layers.begin(), layers.begin() + layer, [](const Layer& L) { return L.linear; });
    return e.slots.state[slot] + static_cast<size_t>(before) * kLinearState;
}

float* h_in_slot(const Q4Engine& e, int slot) { return in_slot(e, slot, e.m.cfg.n_layers) + kPleHist * kDH; }

// Where a slot keeps up to 3 open-block raw indexer keys (__half[kIdxSnapKeys][kIdxHd]) for attention layer `layer`.
__half* idx_in_slot(const Q4Engine& e, int slot, int layer) {
    const auto& layers = e.m.layers;
    const auto before =
        std::count_if(layers.begin(), layers.begin() + layer, [](const Layer& L) { return !L.linear; });
    float* base = h_in_slot(e, slot) + (e.m.cfg.draft_layer ? kDH : 0);
    return reinterpret_cast<__half*>(base) + static_cast<size_t>(before) * kIdxSnapKeys * kIdxHd;
}

// Pins as many slots as were asked for and fit beside `margin` bytes of available RAM. available: as in RamLimits.
void make_slots(Q4Engine& e, int asked, uint64_t margin, uint64_t available) {
    const uint64_t bytes = slot_floats(e.m) * sizeof(float);
    e.slots.state.reserve(asked);
    while (e.slots.count() < asked) {
        uint64_t now = hyperburn::available_ram();
        if (available > 0) {
            now = available - e.slots.count() * bytes;
        } else if (now == 0) {
            now = UINT64_MAX;  // the system does not say
        }
        void* p = now >= margin && now - margin >= bytes ? try_pin(bytes) : nullptr;
        if (!p) {
            std::fprintf(stderr, "qwen4exp: too little RAM for %d snapshot slots of %.1f MiB; it has %d\n", asked,
                         bytes / kMiB, e.slots.count());
            break;
        }
        e.slots.state.push_back(static_cast<float*>(p));
    }
    e.slots.prefix.resize(e.slots.state.size());
}

// Copies one layer's state, or PLE's, to a slot once the kernels launched so far have run.
void save_state(const Q4Engine& e, int slot, int layer) {
    const bool ple = layer == e.m.cfg.n_layers;
    move_words(ple ? e.b.ple_conv_state : e.m.layers[layer].conv_state, in_slot(e, slot, layer),
               sizeof(float) * (ple ? kPleHist * kDH : kLinearState), e.stream);
}

// Copies the states (and the open-block raw indexer keys at abs_pos) to a slot, in which nothing may be due.
ak_status save_states(const Q4Engine& e, int slot, int abs_pos) {
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (e.m.layers[l].linear) save_state(e, slot, l);
    }
    save_state(e, slot, e.m.cfg.n_layers);
    if (e.m.cfg.draft_layer) move_words(e.b.mtp_h, h_in_slot(e, slot), sizeof(float) * kDH, e.stream);
    if ((abs_pos & (kIdxPool - 1)) != 0) {
        for (int l = 0; l < e.m.expert_layers(); ++l) {
            if (!e.m.layers[l].linear) {
                k_idx_save_from_ring<<<1, 256, 0, e.stream>>>(e.m.layers[l].idx_k_raw, idx_in_slot(e, slot, l),
                                                              abs_pos);
            }
        }
    }
    return ck(cudaGetLastError());
}

// And back, restoring open-block raw indexer keys into each attention layer's ring.
ak_status load_states(const Q4Engine& e, int slot, int abs_pos) {
    const auto load = [&](float* to, const float* from, size_t n) {
        return ck(cudaMemcpyAsync(to, from, n * sizeof(float), cudaMemcpyHostToDevice, e.stream));
    };
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (e.m.layers[l].linear) TRY(load(e.m.layers[l].conv_state, in_slot(e, slot, l), kLinearState));
    }
    if (e.m.cfg.draft_layer) TRY(load(e.b.mtp_h, h_in_slot(e, slot), kDH));
    TRY(load(e.b.ple_conv_state, in_slot(e, slot, e.m.cfg.n_layers), kPleHist * kDH));
    const int rem = abs_pos & (kIdxPool - 1);
    if (rem > 0) {
        const int base = abs_pos - rem;
        for (int l = 0; l < e.m.expert_layers(); ++l) {
            if (e.m.layers[l].linear) continue;
            const __half* src = idx_in_slot(e, slot, l);
            for (int r = 0; r < rem; ++r) {
                __half* dst = e.m.layers[l].idx_k_raw + static_cast<size_t>((base + r) & kIdxRawMask) * kIdxHd;
                TRY(ck(cudaMemcpyAsync(dst, src + static_cast<size_t>(r) * kIdxHd, sizeof(__half) * kIdxHd,
                                       cudaMemcpyHostToDevice, e.stream)));
            }
        }
    }
    return AK_OK;
}

// Launches the kernels of a state for T columns without saving them: launch(c0, n) up to each snapshot, whose copy
// follows it.
template <class Launch>
void launch_with_snaps(const Q4Engine& e, int layer, int T, const Snaps& snaps, const Launch& launch) {
    int c0 = 0;
    for (const hyperburn_snap& s : snaps) {
        launch(c0, s.pos - c0);
        save_state(e, s.slot, layer);
        c0 = s.pos;
    }
    if (c0 < T) launch(c0, T - c0);
}

// All T columns that a narrow pass computed at [pos0, pos0 + T) belong to the sequence, and it takes these snapshots.
ak_status accept_with_snaps(Q4Engine& e, int pos0, int T, const Snaps& snaps) {
    int c0 = 0;
    for (const hyperburn_snap& s : snaps) {
        accept_columns(e, s.pos - c0);
        TRY(flush_replay(e, c0));
        TRY(save_states(e, s.slot, pos0 + s.pos));
        c0 = s.pos;
    }
    accept_columns(e, T - c0);
    return c0 > 0 ? flush_replay(e, c0) : AK_OK;  // the next pass replays from the first saved column on
}

// ---- A conversation's state as bytes (kv_save, slot_save)
//
// A part of the KV cache has, for each attention layer, the draft layer included, each array's entries of the part's
// positions, in the order of kv_field, and then the pooled indexer keys of the blocks that end in the part. That is the
// same with KV in RAM as without, so either can load what the other saved.
//
// The pooled key of a block that is open at the end of the last part is in no part. As after any restore, the pass that
// completes the block pools it, from the raw keys that the slot brought back and its own.

// Goes up whenever the bytes, or the arithmetic they come from, change.
constexpr int kStateVersion = 1;

std::string state_format(const Model& m, int kv_mode, const char* mode_name) {
    const auto linear = std::count_if(m.layers.begin(), m.layers.end(), [](const Layer& L) { return L.linear; });
    char text[160];
    std::snprintf(text, sizeof text, "qwen4exp/%d/%s/attention=%dx%zu+%d/linear=%dx%d/d=%d/draft=%d", kStateVersion,
                  mode_name, static_cast<int>(m.layers.size()) - static_cast<int>(linear), kv_position_bytes(kv_mode),
                  kIdxHd, static_cast<int>(linear), kLinearState, kD, m.cfg.draft_layer ? 1 : 0);
    return text;
}

// One stretch of a part: rows of `width` bytes that lie `pitch` apart in the cache, and one behind the other in the part
// from `off` on.
struct KvRun {
    uint8_t* at;
    size_t pitch, width, rows;
    size_t off;
    bool in_ram;  // `at` is pinned memory, not VRAM
};

// The stretches of the part [from, to), and its size.
std::vector<KvRun> kv_runs(const Q4Engine& e, int from, int to, uint64_t* bytes) {
    std::vector<KvRun> runs;
    size_t off = 0;
    const int b0 = from / kIdxPool, b1 = to / kIdxPool;  // the blocks that end in the part
    const auto add = [&](uint8_t* at, size_t pitch, size_t width, int rows, bool in_ram = false) {
        if (rows <= 0 || width == 0) return;
        runs.push_back({at, pitch, width, static_cast<size_t>(rows), off, in_ram});
        off += width * static_cast<size_t>(rows);
    };
    for (size_t l = 0; l < e.m.layers.size(); ++l) {
        const Layer& L = e.m.layers[l];
        if (L.linear) continue;
        for (int i = 0; i < kKvMaxFields; ++i) {
            const KvField f = kv_field(e.kv_mode, i);
            if (!e.kv_tiered) {
                add(L.kv_array(e.kv_mode, i) + static_cast<size_t>(from) * f.bytes, 0,
                    static_cast<size_t>(to - from) * f.bytes, 1);
                continue;
            }
            // The first blocks are always in VRAM. Of the others, kv_tier_write has copied each one it wrote to RAM.
            const KvTierCache& kc = e.kv_tier[l];
            const auto blocks = [&](int a, int z, size_t width) {
                const int dense = std::min(z, kKvDenseBlocks);
                add(kc.vram + static_cast<size_t>(a) * kc.block_bytes + f.in_block, kc.block_bytes, width, dense - a);
                a = std::max(a, kKvDenseBlocks);
                add(kc.host + static_cast<size_t>(a - kKvDenseBlocks) * kc.block_bytes + f.in_block, kc.block_bytes,
                    width, z - a, true);
            };
            blocks(b0, b1, f.bytes * kIdxPool);
            if (to % kIdxPool != 0) blocks(b1, b1 + 1, f.bytes * static_cast<size_t>(to % kIdxPool));
        }
        add(reinterpret_cast<uint8_t*>(L.idx_k_pool + static_cast<size_t>(b0) * kIdxHd), 0,
            static_cast<size_t>(b1 - b0) * kIdxHd * sizeof(__half), 1);
    }
    *bytes = off;
    return runs;
}

// Copies between the KV cache and the caller's memory, which is not pinned, through h_rows, which no call needs beyond
// its end. While the GPU copies to or from one half of it, the host does the other. The compute stream must be empty
// before the first copy.
class StagedCopies {
public:
    StagedCopies(Q4Engine& engine, bool save)
        : e(engine), save_(save), half_(static_cast<size_t>(e.tc) * e.m.embd_row_bytes / 2 / kAlign * kAlign) {}

    // save: from the run to `host`, which is complete after finish. Otherwise from `host` to the run.
    ak_status add(const KvRun& run, uint8_t* host) {
        if (run.in_ram) {
            for (size_t r = 0; r < run.rows; ++r) {
                uint8_t* at = run.at + r * run.pitch;
                uint8_t* theirs = host + r * run.width;
                std::memcpy(save_ ? theirs : at, save_ ? at : theirs, run.width);
            }
            return AK_OK;
        }
        const size_t unit = run.rows == 1 ? 1 : run.width;  // what one copy may not divide
        for (size_t left = run.rows * run.width, done = 0; left > 0;) {
            size_t n = std::min(left, (half_ - used_) / unit * unit);
            if (n == 0) {
                TRY(turn());
                continue;
            }
            uint8_t* staged = e.h_rows + static_cast<size_t>(now_) * half_ + used_;
            if (!save_) std::memcpy(staged, host + done, n);
            TRY(launch(run, done, staged, n));
            if (save_) copies_[now_].push_back({host + done, staged, n});
            used_ = std::min(half_, (used_ + n + kAlign - 1) / kAlign * kAlign);
            queued_[now_] = true;
            done += n;
            left -= n;
        }
        return AK_OK;
    }

    ak_status finish() {
        TRY(turn());
        return turn();
    }

private:
    struct Copy {
        uint8_t* to;
        const uint8_t* from;
        size_t n;
    };
    static constexpr size_t kAlign = 64;

    ak_status launch(const KvRun& run, size_t done, uint8_t* staged, size_t n) {
        const cudaMemcpyKind kind = save_ ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        if (run.rows == 1) {
            uint8_t* at = run.at + done;
            return ck(cudaMemcpyAsync(save_ ? staged : at, save_ ? at : staged, n, kind, e.stream));
        }
        uint8_t* at = run.at + done / run.width * run.pitch;
        return ck(cudaMemcpy2DAsync(save_ ? staged : at, save_ ? run.width : run.pitch, save_ ? at : staged,
                                    save_ ? run.pitch : run.width, run.width, n / run.width, kind, e.stream));
    }

    // Goes on with the other half, once its copies have ended and the host has taken what they brought.
    ak_status turn() {
        if (queued_[now_]) {
            TRY(ck(cudaEventRecord(e.ev_staged[now_], e.stream)));
            const cudaError_t q = cudaStreamQuery(e.stream);  // makes the driver start them
            if (q != cudaErrorNotReady) TRY(ck(q));
        }
        now_ ^= 1;
        used_ = 0;
        if (!queued_[now_]) return AK_OK;
        TRY(ck(cudaEventSynchronize(e.ev_staged[now_])));
        for (const Copy& c : copies_[now_]) std::memcpy(c.to, c.from, c.n);
        copies_[now_].clear();
        queued_[now_] = false;
        return AK_OK;
    }

    Q4Engine& e;
    const bool save_;
    const size_t half_;
    int now_ = 0;
    size_t used_ = 0;  // of the half being filled
    bool queued_[2] = {false, false};
    std::vector<Copy> copies_[2];
};

// What slot_save writes: this, and the slot.
uint64_t saved_slot_bytes(const Model& m) { return sizeof(hyperburn::PrefixMark) + slot_floats(m) * sizeof(float); }

}  // namespace
