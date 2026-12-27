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

#include "qwen4exp_engine.cuh"
#include "qwen4exp_model.cuh"
#include "qwen4exp_ops.cuh"

#include <algorithm>
#include <cmath>

namespace {

// Where the caller puts beta and alpha of a layer's T columns: after those that k_gdn_conv fills in.
float* gdn_ba(const Q4Engine& e, int layer) { return e.b.ba + static_cast<size_t>(e.due.gdn[layer]) * 2 * kHv; }

// The conv and the delta rule of a linear layer, over what is due and T columns of b.qkvz: b.o. Without `save` nothing
// may be due (nothing_due).
void launch_gdn_state(Q4Engine& e, int layer, int T, bool save) {
    const Layer& L = e.m.layers[layer];
    const Bufs& b = e.b;
    cudaStream_t s = e.stream;
    int& due = e.due.gdn[layer];
    const auto f = [](const Mat& m) { return reinterpret_cast<const float*>(m.w); };
    const float eps = e.m.cfg.eps / static_cast<float>(kDk), scale = 1.0f / std::sqrt(static_cast<float>(kDk));
    const int channels = save ? kGdnSaved : kConvC;
    k_gdn_conv<<<(channels + 127) / 128, 128, 0, s>>>(b.qkvz, kQkvz, b.ba, L.conv_state, f(L.conv_w), b.conv, T,
                                                      L.saved, due, save);
    k_gdn<<<dim3(kHv, kDk / kGdnRows), 256, 0, s>>>(b.conv, b.ba, f(L.dt_bias), f(L.ssm_a), L.gdn_state, b.o, T, eps,
                                                     scale, due, save);
    due = 0;
}

// PLE's conv over what is due and T columns of b.ple_nv, and its addition to b.R.
void launch_ple_state(Q4Engine& e, int T, bool save) {
    const Bufs& b = e.b;
    k_ple_conv_add<<<kDH / 128, 128, 0, e.stream>>>(b.ple_nv, b.ple_gv, b.ple_conv_state,
                                                    reinterpret_cast<const __half*>(e.m.ple_conv1d.w), b.R, T,
                                                    b.ple_saved, e.due.ple, save);
    e.due.ple = 0;
}

// Puts what is due into the states. They alone describe the committed sequence then.
ak_status flush_replay(Q4Engine& e) {
    for (int l = 0; l < e.m.cfg.n_layers; ++l) {
        if (e.due.gdn[l] > 0) launch_gdn_state(e, l, 0, true);
    }
    if (e.due.ple > 0) launch_ple_state(e, 0, true);
    return ck(cudaGetLastError());
}

// What a pass that writes the states directly requires: the kernels would leave out columns that are due.
ak_status nothing_due(const Q4Engine& e) {
    const auto& gdn = e.due.gdn;
    if (e.due.ple == 0 && std::all_of(gdn.begin(), gdn.end(), [](int n) { return n == 0; })) return AK_OK;
    return torsion_fail(TORSION_ERR_DEVICE, "qwen4exp: the recurrent state lacks columns of the last pass");
}

// The first n columns that the last pass computed, of up to kMaxCols, belong to the sequence.
void accept_columns(Q4Engine& e, int n) {
    for (int l = 0; l < e.m.cfg.n_layers; ++l) e.due.gdn[l] = e.m.layers[l].linear ? n : 0;
    e.due.ple = n;
}

// The state before the first token.
ak_status reset_state(Q4Engine& e) {
    for (const Layer& L : e.m.layers) {
        if (!L.linear) continue;
        TRY(ck(cudaMemsetAsync(L.conv_state, 0, sizeof(float) * 3 * kConvC, e.stream)));
        TRY(ck(cudaMemsetAsync(L.gdn_state, 0, sizeof(float) * kHv * kDk * kDk, e.stream)));
    }
    TRY(ck(cudaMemsetAsync(e.b.ple_conv_state, 0, sizeof(float) * kPleHist * kDH, e.stream)));
    accept_columns(e, 0);
    e.round = 0;
    e.seq_tokens.clear();
    return AK_OK;
}

}  // namespace
