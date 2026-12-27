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

#include "torsion/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
    return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the recurrent state lacks columns of the last pass");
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
    accept_columns(e, 0);
    e.round = 0;
    e.seq_tokens.clear();
    return AK_OK;
}

// ---- Snapshots
//
// A slot holds the states of the linear layers, one after the other, then PLE's history and the draft layer's residual.
// Behind that is the place for what the attention caches may one day no longer keep, such as the indexer's raw keys of
// the open block (design 4.7). The planner counts SNAPSHOT_SLOT_BYTES for a slot, 0.9 MiB more than it has now.

// Snapshots a pass takes: at column `pos` of what it computes, counted from 1 on, into `slot`.
using Snaps = std::vector<torsion_snap>;

uint64_t slot_floats(const Model& m) {
    const auto linear = std::count_if(m.layers.begin(), m.layers.end(), [](const Layer& L) { return L.linear; });
    return static_cast<uint64_t>(linear) * kLinearState + kPleHist * kDH + (m.cfg.draft_layer ? kDH : 0);
}

// Where a slot has the state of a layer, or for n_layers PLE's.
float* in_slot(const Q4Engine& e, int slot, int layer) {
    const auto& layers = e.m.layers;
    const auto before = std::count_if(layers.begin(), layers.begin() + layer, [](const Layer& L) { return L.linear; });
    return e.slots.state[slot] + static_cast<size_t>(before) * kLinearState;
}

float* h_in_slot(const Q4Engine& e, int slot) { return in_slot(e, slot, e.m.cfg.n_layers) + kPleHist * kDH; }

// Pins as many slots as were asked for and fit beside `margin` bytes of available RAM. available: as in RamLimits.
void make_slots(Q4Engine& e, int asked, uint64_t margin, uint64_t available) {
    const uint64_t bytes = slot_floats(e.m) * sizeof(float);
    e.slots.state.reserve(asked);
    while (e.slots.count() < asked) {
        uint64_t now = torsion::available_ram();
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

// Copies the states to a slot, in which nothing may be due.
ak_status save_states(const Q4Engine& e, int slot) {
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (e.m.layers[l].linear) save_state(e, slot, l);
    }
    save_state(e, slot, e.m.cfg.n_layers);
    if (e.m.cfg.draft_layer) move_words(e.b.mtp_h, h_in_slot(e, slot), sizeof(float) * kDH, e.stream);
    return ck(cudaGetLastError());
}

// And back.
ak_status load_states(const Q4Engine& e, int slot) {
    const auto load = [&](float* to, const float* from, size_t n) {
        return ck(cudaMemcpyAsync(to, from, n * sizeof(float), cudaMemcpyHostToDevice, e.stream));
    };
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (e.m.layers[l].linear) TRY(load(e.m.layers[l].conv_state, in_slot(e, slot, l), kLinearState));
    }
    if (e.m.cfg.draft_layer) TRY(load(e.b.mtp_h, h_in_slot(e, slot), kDH));
    return load(e.b.ple_conv_state, in_slot(e, slot, e.m.cfg.n_layers), kPleHist * kDH);
}

// Launches the kernels of a state for T columns without saving them: launch(c0, n) up to each snapshot, whose copy
// follows it.
template <class Launch>
void launch_with_snaps(const Q4Engine& e, int layer, int T, const Snaps& snaps, const Launch& launch) {
    int c0 = 0;
    for (const torsion_snap& s : snaps) {
        launch(c0, s.pos - c0);
        save_state(e, s.slot, layer);
        c0 = s.pos;
    }
    if (c0 < T) launch(c0, T - c0);
}

// All T columns that a narrow pass computed belong to the sequence, and it takes these snapshots.
ak_status accept_with_snaps(Q4Engine& e, int T, const Snaps& snaps) {
    int c0 = 0;
    for (const torsion_snap& s : snaps) {
        accept_columns(e, s.pos - c0);
        TRY(flush_replay(e, c0));
        TRY(save_states(e, s.slot));
        c0 = s.pos;
    }
    accept_columns(e, T - c0);
    return c0 > 0 ? flush_replay(e, c0) : AK_OK;  // the next pass replays from the first saved column on
}

}  // namespace
