#pragma once

// Wide passes, which read prompts (docs/specs/2026-12-26-m6-speculation-kv-prefill-design.md, 4.3): one walk over the
// layers, and so over the experts, for up to pf_cols columns.
//
// A pass is cut into blocks of columns. A layer has two parts for each: its trunk, which ends with the router (T), and
// its experts (E). Only what the second needs of the first, and the residual, is kept for all columns of a pass. The
// order on the compute stream is
//   T(0, 0) T(0, 1) ..  E(0, 0) T(1, 0) E(0, 1) T(1, 1) ..  E(1, 0) T(2, 0) ..    (layer, block)
// so while the host gets the experts for a block, the GPU has the next layer's trunk to compute. The host sees what
// each block's router chose as soon as it has run, and starts to copy experts long before the first E of the layer.
//
// An expert a layer uses is computed
//   - on the GPU, if it is in VRAM or is copied there: the most used of the missing ones, as far as the time until they
//     are needed allows;
//   - on the CPU otherwise: few uses, 8 KB of output for each to copy instead of the 2 MB of the expert.
// From the first router of a layer to its last, the link takes the most used of the missing experts and the CPU the
// least used ones; what is left then is split so that both finish together. Until then the CPU fills half of its output
// buffer at most, or there would be no place left for its part of that split. The outputs are work of the link too, and
// the split counts them. The copy engine brings them to VRAM batch by batch. They queue behind the experts' copies,
// which costs nothing: a block's experts on their way are launched first, and its outputs are taken after them.
// Where, changes no bit: the kernels are equal, and the outputs of a column's 8 experts are added in its router's
// order.
//
// The host launches nothing that waits for it, so there is no limit to how long reading an expert may take.
//
// The copy engine takes its commands in the order they were queued, whatever their stream. A copy that waits for a
// kernel still to run holds up the experts' copies behind it. So what else every layer exchanges with the host goes by
// kernels that access pinned memory (move_words). The CPU's outputs need not wait: the last router of a layer runs
// after the last E of the layer before, whose outputs have left the buffer in VRAM by then, and before that the host
// looks (send_outputs). Four copies do wait: the embedding rows of a block, in layer 0, its n-gram rows, in the layer
// that takes them, an expert's whose slot a wave still reads, and the CPU's outputs between the rounds of a layer that
// has more of them than fit. Before a layer's last router has run, no such slot is taken (copy_early).
//
// Slots. Copies go to the slots of the VRAM cache that are empty or on loan. On loan are the kLoan slots worth least to
// the decoding that follows. That is reckoned again after each layer, whose uses by the prompt are then known: an
// expert copied for the prompt that proves worth more than a cached one of the layers walked so far stays, and the
// other's slot is on loan from then on. Experts of the layers to come are left alone, because the pass will use nearly
// all of them.

#include "qgemm_ll.cuh"
#include "qwen4exp_engine.cuh"
#include "qwen4exp_ops.cuh"
#include "qwen4exp_serve.cuh"
#include "qwen4exp_state.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace q4x;

// ---- Launching them

using TilesFn = void (*)(const ExpertTile*, int, const int*, size_t, size_t, const int8_t*, const float*, float*,
                         float*, int, cudaStream_t);

template <int code, int R, int C, int part>
void tiles_launch(const ExpertTile* tiles, int n, const int* uses, size_t off0, size_t off1, const int8_t* xq,
                  const float* xd, float* y0, float* y1, int rows, cudaStream_t s) {
    const int per_block = akd::qgemm_ll_rows_per_block(expert_tile_K(part));
    const dim3 grid(n, (part == kGateUp ? 2 : 1) * ((rows + per_block - 1) / per_block));
    k_expert_tiles<code, R, C, part><<<grid, akd::qgemm_ll_threads(R), 0, s>>>(tiles, uses, off0, off1, xq, xd, y0, y1,
                                                                             rows);
}

// The columns of the tiles, all of 8 rows: by measurement, 16 columns take 10% less time than twice 8, and the fewest
// uses take no longer than reading the weights.
constexpr std::array<int, 3> kTileCols = {16, 8, 4};

template <int code, int part>
constexpr std::array<TilesFn, kTileCols.size()> kTilesFns = {
    &tiles_launch<code, 8, 16, part>, &tiles_launch<code, 8, 8, part>, &tiles_launch<code, 8, 4, part>};

// By the tile's columns, for one format and part. nullptr: no kernels for the format.
template <int part>
const std::array<TilesFn, kTileCols.size()>* tiles_fns(int code) {
    switch (code) {
        case akd::kQtQ8_0: return &kTilesFns<akd::kQtQ8_0, part>;
        case akd::kQtQ4_K: return &kTilesFns<akd::kQtQ4_K, part>;
        case akd::kQtQ5_K: return &kTilesFns<akd::kQtQ5_K, part>;
        case akd::kQtQ6_K: return &kTilesFns<akd::kQtQ6_K, part>;
        case akd::kQtIQ4_XS: return &kTilesFns<akd::kQtIQ4_XS, part>;
        default: return nullptr;
    }
}

// Which of kTileCols to take for `left` columns.
int tile_kind(int left) { return left > 12 ? 0 : left > 4 ? 1 : 2; }

// ---- What a pass does with the experts of the layer it is at

struct WideBlock {
    int c0, n;    // columns [c0, c0 + n) of the pass
    Snaps snaps;  // that lie in it, columns counted from c0
};

enum class At : uint8_t {
    kNowhere,  // not used, as far as is known
    kVram,     // in a slot, or on its way there
    kCpu,      // the CPU computes all of its uses
    kMissing,  // used, and not yet decided on or without a slot
};

struct WideLayer {
    int layer = 0;
    std::array<At, kNExp> at;
    std::array<uint8_t, kNExp> tier{};  // where the expert was found when a block first chose it
    // By block: the block's uses, sorted by expert, those of expert x from begin[x] on. A use is column * 8 + k, the
    // column counted from the start of the block.
    std::vector<std::vector<int>> uses;
    std::vector<std::array<int, kNExp + 1>> begin;
    // The CPU's part. Its outputs go to one half of h_out, and from there to Bufs::outs. If they do not fit (only when
    // it must compute all), each block's are computed in rounds, with a half for each.
    std::vector<int> place;           // of the pass's uses (column * 8 + k): where in the half its output is, or -1
    std::array<int, kNExp> computed;  // the CPU has computed the uses by blocks [0, computed), wherever the expert is
    bool rounds = false;
    int half = -1;    // -1: none taken yet
    int in_half = 0;  // places taken
    int sent = 0;     // of these, the first ones, copied to Bufs::outs
    double routed_ms = 0;   // when the last router that is known to have run ended, as far as the host can tell
    bool timed = false;     // the host was waiting when the first one ended, so the time until the next can be measured
    double running_ms = 0;  // when the router the host is at was last seen not to have run
    std::vector<int> deferred;  // experts chosen for VRAM whose staging/read was not ready in split_missing
};

struct WidePass {
    std::vector<WideBlock> blocks;
    bool cpu = false;  // the CPU may compute experts
    WideLayer at;
};

bool uses_expert(const WideLayer& w, int b, int x) { return w.begin[b][x + 1] > w.begin[b][x]; }

// Uses of expert x in blocks [0, blocks) that the CPU has not computed.
int uses_left(const WideLayer& at, int x, int blocks) {
    int n = 0;
    for (int k = at.computed[x]; k < blocks; ++k) n += at.begin[k][x + 1] - at.begin[k][x];
    return n;
}

// Cuts T columns into blocks of at most `cols`, into two at least if they are not too small: what is copied and
// computed for the first while the GPU is at the second costs no time. More blocks are slower, because the GPU computes
// few columns less efficiently.
// A snapshot needs no block of its own.
std::vector<WideBlock> wide_blocks(int T, int cols, const Snaps& snaps) {
    const int n = std::max({1, (T + cols - 1) / cols, std::min(kWideMinBlocks, T / kWideMinCols)});
    const int each = std::min(cols, ((T + n - 1) / n + 15) / 16 * 16);
    std::vector<WideBlock> blocks;
    auto next = snaps.begin();
    for (int c0 = 0; c0 < T; c0 += each) {
        blocks.push_back({c0, std::min(each, T - c0), {}});
        for (; next != snaps.end() && next->pos <= c0 + each; ++next) {
            blocks.back().snaps.push_back({next->pos - c0, next->slot});
        }
    }
    return blocks;
}

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// ---- The order of waves and copies
//
// Both are numbered from 1 on for the life of the engine. A wave is a set of launches that read slots; it has ended
// when its event has. The events are used in turn, each only once the wave that had it before has ended: so all waves
// have but the last kWaves.

bool wave_ended(Wide& w, uint64_t wave) {
    if (wave <= w.waves_ended || wave + kWaves <= w.wave) return true;
    if (cudaEventQuery(w.ev_wave[wave % kWaves]) != cudaSuccess) return false;
    w.waves_ended = wave;
    return true;
}

// The last copy known to have ended. Copies end in order.
uint64_t copies_ended(Q4Engine& e) {
    Wide& w = e.wide;
    while (!w.copies.empty() && cudaEventQuery(e.ex.ev_slot_ready[w.copies.front()]) == cudaSuccess) {
        w.copies.pop_front();
        ++w.copies_ended;
    }
    return w.copies_ended;
}

// ---- Slots

// Sets the counts of a layer's experts to what they would be had the T columns, which chose `ids`, been decoded one by
// one: the last ones tell most about the tokens that follow. And how much each is worth to those: its count, and its
// share of all columns, because the few that the counts remember do not name every expert the text needs.
void set_worth(Q4Engine& e, int layer, const int* ids, int T) {
    std::array<float, kNExp> recent{}, all{};
    // The counts are halved every lfu_age lookups (0: never), of which a token makes kNUsed in each layer.
    const float keep =
        e.lfu_age > 0 ? std::exp2(static_cast<float>(-kNUsed * e.m.cfg.n_layers) / static_cast<float>(e.lfu_age)) : 1.f;
    float weight = 1.f;
    for (int c = T - 1; c >= 0; --c, weight *= keep) {
        for (int k = 0; k < kNUsed; ++k) {
            const int x = ids[c * kNUsed + k];
            recent[x] += weight;
            all[x] += 1.f;
        }
    }
    for (int x = 0; x < kNExp; ++x) {
        const size_t key = ExpertManager::key(layer, x);
        const float worth = recent[x] + weight * static_cast<float>(e.ex.freq[key]) +
                            kWorthShare * all[x] / static_cast<float>(T);
        e.wide.worth[key] = worth;
        e.ex.freq[key] = static_cast<uint32_t>(std::min(std::lround(worth), 0x7fffffffL));
    }
}

// The same for the draft layer, which a prompt fills without its experts: T tokens' worth of halving, no use.
void age_draft_experts(Q4Engine& e, int T) {
    if (!e.m.cfg.draft_layer || e.lfu_age == 0) return;
    const float lookups = static_cast<float>(kNUsed * e.m.cfg.n_layers) * static_cast<float>(T);
    const float kept = std::exp2(-lookups / static_cast<float>(e.lfu_age));
    for (int x = 0; x < kNExp; ++x) {
        uint32_t& f = e.ex.freq[ExpertManager::key(e.m.cfg.n_layers, x)];
        f = static_cast<uint32_t>(std::lround(static_cast<float>(f) * kept));
    }
}

// Lends the least-worth slots per size class. Short passes (T < 2048) only need a proportional slice of kLoan per
// class (at least 64), preserving hot decode/prefix experts; long passes (T >= 2048) touch nearly every expert and
// lend up to min(kLoan, class_slots / 2) per class so split_missing is never slot-starved on smaller classes.
void lend_slots(Q4Engine& e, int layer, int T) {
    ExpertManager& ex = e.ex;
    Wide& w = e.wide;
    std::vector<std::pair<float, int>> by_worth;
    by_worth.reserve(static_cast<size_t>(ex.n_slots));
    for (const uint64_t cap : ex.size_classes) {
        by_worth.clear();
        size_t class_slots = 0;
        for (int sl = 0; sl < ex.n_slots; ++sl) {
            if (ex.slot_cap[sl] != cap || !ex.slot_usable(sl)) continue;
            ++class_slots;
            const int owner = ex.owner_layer[sl];
            if (layer >= 0 && owner > layer && !w.on_loan[sl]) continue;
            by_worth.emplace_back(owner < 0 ? -1.f : w.worth[ExpertManager::key(owner, ex.owner_exp[sl])], sl);
            w.on_loan[sl] = 0;
        }
        int usable_slots = 0;
        for (int sl = 0; sl < ex.n_slots; ++sl) usable_slots += ex.slot_usable(sl) ? 1 : 0;
        const size_t prop =
            std::max<size_t>(64, static_cast<size_t>(kLoan) * class_slots / std::max(usable_slots, 1));
        const size_t want = T >= 2048 ? std::max(prop, class_slots / 2) : prop;
        const size_t limit = std::min<size_t>(kLoan, want);
        const size_t n = std::min(by_worth.size(), limit);
        std::nth_element(by_worth.begin(), by_worth.begin() + static_cast<std::ptrdiff_t>(n), by_worth.end());
        for (size_t i = 0; i < n; ++i) w.on_loan[by_worth[i].second] = 1;
    }
}

// Whether a copy for the current layer may go to slot sl: right size class, empty or on loan and unused by this layer.
bool can_take(const Q4Engine& e, const WidePass& wp, int sl, bool steal) {
    const ExpertManager& ex = e.ex;
    if (!ex.slot_usable(sl) || ex.slot_pinned[sl]) return false;
    if (ex.slot_cap[sl] != ex.slot_class(layer_expert_bytes(e.m.layers[wp.at.layer]))) return false;
    const int owner = ex.owner_layer[sl];
    if (owner < 0) return true;
    if (!e.wide.on_loan[sl]) return false;
    return steal || owner != wp.at.layer || wp.at.at[ex.owner_exp[sl]] != At::kVram;
}

// The slot for the next copy, -1 if there is none: an empty one, else the one whose last wave is oldest.
int next_slot(Q4Engine& e, const WidePass& wp, bool steal) {
    const ExpertManager& ex = e.ex;
    const Wide& w = e.wide;
    int best = -1;
    for (int sl = 0; sl < ex.n_slots; ++sl) {
        if (!can_take(e, wp, sl, steal)) continue;
        if (ex.owner_layer[sl] < 0) return sl;
        if (best < 0 || w.slot_wave[sl] < w.slot_wave[best]) best = sl;
    }
    return best;
}

// ---- Weights in host memory

// A place in the RAM tier for an expert of `bytes` from the files:
// 1. An empty place.
// 2. Else one whose expert is safely in VRAM as well (so VRAM + RAM hold more unique experts).
// 3. Else the coldest startup/wide-pass RAM place (`p.last == 0`) from an already-finished layer (< layer),
//    so take_routes can prefetch file experts asynchronously in parallel without evicting future layers'
//    RAM experts (> layer) or experts touched by decode/verify (`p.last > 0`).
// 4. Else the coldest such place of the farthest later layer, and only if none is left one that decode/verify touched.
//    The first layer of each expert size has none of its size behind it, and without a place its experts would be read
//    one after the other while everything waits. The later layer has places by then, so it reads what it lost through
//    the queue.
// The last layers of a size may still find none, if decoding used all that the finished ones hold and none of it is in
// VRAM as well. Their experts are then read directly. That is rare: 36 of 24,500 in a run of the coding suite with a
// RAM tier of 12 GB.
int ram_place(Q4Engine& e, int layer, uint64_t bytes) {
    ExpertManager& ex = e.ex;
    Wide& w = e.wide;
    const uint64_t ended = copies_ended(e);
    // Whether place i has the right size, and nothing reads it or writes to it.
    auto idle = [&](size_t i) {
        const hyperburn::RamPlace& p = ex.ram.places[i];
        return p.bytes == bytes && !p.copying && p.reading == 0 && (i >= w.ram_copy.size() || w.ram_copy[i] <= ended);
    };
    int best_dup = -1;
    float most_dup = -1.f;
    int best_past = -1;
    float least_past = 1e30f;
    for (size_t i = 0; i < ex.ram.places.size(); ++i) {
        if (!idle(i)) continue;
        const hyperburn::RamPlace& p = ex.ram.places[i];
        if (p.key == hyperburn::RamPlace::kEmpty) return static_cast<int>(i);
        const int owner_layer = static_cast<int>(p.key / kNExp);
        if (owner_layer == layer) continue;
        const float worth = w.worth[p.key];
        const int sl = ex.slot_of[p.key];
        if (sl >= 0 && !w.on_loan[sl] && w.slot_copy[sl] <= ended) {
            if (worth > most_dup) {
                most_dup = worth;
                best_dup = static_cast<int>(i);
            }
            continue;
        }
        if (p.last > 0 || owner_layer >= layer) continue;
        if (worth < least_past) {
            least_past = worth;
            best_past = static_cast<int>(i);
        }
    }
    if (best_dup >= 0) return best_dup;
    if (best_past >= 0) return best_past;
    int best_later = -1;
    std::tuple<bool, int, float> lowest;
    for (size_t i = 0; i < ex.ram.places.size(); ++i) {
        if (!idle(i)) continue;
        const hyperburn::RamPlace& p = ex.ram.places[i];
        const int owner_layer = static_cast<int>(p.key / kNExp);
        if (owner_layer <= layer || owner_layer >= e.m.cfg.n_layers) continue;  // the draft layer's stay
        const std::tuple<bool, int, float> rank(p.last > 0, -owner_layer, w.worth[p.key]);
        if (best_later < 0 || rank < lowest) {
            lowest = rank;
            best_later = static_cast<int>(i);
        }
    }
    return best_later;
}

// The next staging slot that no copy reads.
ak_status next_stage(Q4Engine& e, int* fi) {
    ExpertManager& ex = e.ex;
    *fi = ex.fstage_next;
    ex.fstage_next = (ex.fstage_next + 1) % kFileStage;
    return ck(cudaEventSynchronize(ex.ev_fstage_done[*fi]));
}

// Whether next_stage would not wait.
bool stage_free(const ExpertManager& ex) { return cudaEventQuery(ex.ev_fstage_done[ex.fstage_next]) == cudaSuccess; }

// Finds an expert's weights in host memory, waiting for its read if one is under way. stage: the staging slot they are
// in, -1 if they are in the RAM tier.
ak_status host_weights(Q4Engine& e, int layer, int x, const uint8_t** at, int* stage) {
    ExpertManager& ex = e.ex;
    const size_t key = ExpertManager::key(layer, x);
    *stage = -1;
    while (ex.ram.reading(key)) TRY(take_reads(e, 100));
    if ((*at = ex.ram.find(key))) return AK_OK;
    // No place in the RAM tier, or the read failed.
    TRY(next_stage(e, stage));
    TRY(read_expert(e.io, e.m.layers[layer], x, ex.h_fstage[*stage]));
    e.bytes_in[HYPERBURN_TIER_FILE] += layer_expert_bytes(e.m.layers[layer]);
    *at = ex.h_fstage[*stage];
    return AK_OK;
}

// ---- Copies to VRAM

// Copies an expert of the layer into slot sl.
ak_status copy_expert(Q4Engine& e, WidePass& wp, int x, int sl) {
    ExpertManager& ex = e.ex;
    Wide& w = e.wide;
    cudaStream_t cs = e.copy_stream;
    const int layer = wp.at.layer;
    const size_t key = ExpertManager::key(layer, x);
    const uint64_t eb = layer_expert_bytes(e.m.layers[layer]);
    const uint8_t* from = nullptr;
    int stage = -1;
    TRY(host_weights(e, layer, x, &from, &stage));
    const bool in_ram = stage < 0;
    if (in_ram && ex.ram.ordinary(key)) {
        TRY(next_stage(e, &stage));
        stage_ram(ex, key, eb, stage);
        from = ex.h_fstage[stage];
    }
    // The slot is nobody's until the copy is queued.
    if (ex.owner_layer[sl] == layer) {
        // One that no block has chosen so far stays kNowhere: if a later one does, take_routes looks where it is then.
        At& owner = wp.at.at[ex.owner_exp[sl]];
        if (owner == At::kVram) owner = At::kMissing;
    }
    ex.empty_slot(sl);
    if (!wave_ended(w, w.slot_wave[sl])) TRY(ck(cudaStreamWaitEvent(cs, w.ev_wave[w.slot_wave[sl] % kWaves], 0)));
    TRY(ck(cudaMemcpyAsync(ex.slot_mut(sl), from, eb, cudaMemcpyHostToDevice, cs)));
    if (stage >= 0) TRY(ck(cudaEventRecord(ex.ev_fstage_done[stage], cs)));
    TRY(ck(cudaEventRecord(ex.ev_slot_ready[sl], cs)));
    w.copies.push_back(sl);
    w.slot_copy[sl] = ++w.copy;
    if (in_ram && stage < 0) {
        const int p = ex.ram.place_of[key];
        if (p >= 0 && static_cast<size_t>(p) < w.ram_copy.size()) w.ram_copy[p] = w.copy;
    }
    w.slot_wave[sl] = 0;
    ex.fill_slot(sl, layer, x);
    wp.at.at[x] = At::kVram;
    if (in_ram) e.bytes_in[HYPERBURN_TIER_RAM] += eb;
    // When the link will have caught up.
    w.link_free = std::max(w.link_free, now_ms()) + static_cast<double>(eb) * w.ms_per_byte;
    return AK_OK;
}

// ---- Splitting a layer's missing experts

// ms the CPU takes for n uses of one expert: as measured once (Q4_K, 6 threads), times how this engine compares.
double cpu_ms_for(const Wide& w, int n) {
    double us = 28.2;
    if (n >= 8) {
        us = 7.0;
    } else if (n >= 4) {
        us = 8.4 - 0.35 * (n - 4);
    } else if (n > 1) {
        us = n == 2 ? 15.2 : 10.4;
    }
    return us * n * 1e-3 * w.cpu_scale;
}

// The missing experts and their uses in blocks [0, blocks) that the CPU has not computed, the most used first.
struct Missing {
    int x, left;
};
std::vector<Missing> missing_by_use(const WideLayer& at, int blocks) {
    std::vector<Missing> missing;
    for (int x = 0; x < kNExp; ++x) {
        if (at.at[x] == At::kMissing) missing.push_back({x, uses_left(at, x, blocks)});
    }
    std::stable_sort(missing.begin(), missing.end(), [](Missing a, Missing b) { return a.left > b.left; });
    return missing;
}

// Notes that the router of block b has run. waited: the host was waiting for that, and it ended at `to`. Else it ended
// between when it was last seen not to have and `to`; when in between is guessed from how long such blocks take, which
// is learned here.
void note_router(Q4Engine& e, WidePass& wp, int b, bool waited, double to) {
    WideLayer& at = wp.at;
    double& per_col = e.wide.ms_per_col[e.m.layers[at.layer].linear];
    if (b == 0) {
        at.routed_ms = to;
        at.timed = waited;
        return;
    }
    const int T = wp.blocks[b].n;
    const double from = std::max(waited ? to : at.running_ms, at.routed_ms);
    const double ended = std::clamp(at.routed_ms + T * per_col, from, std::max(from, to));
    // A block that waited for a read says little about the next: it counts as twice as long at most.
    if (at.timed) per_col += 0.3 * (std::min((ended - at.routed_ms) / T, 2 * per_col) - per_col);
    at.routed_ms = ended;
}

// While the router of block `seen` has yet to run: copies the most used of the missing experts, as far as that needs no
// waiting and the link will have done it when the last router has run. Later there is no time to spare: the first block
// would wait for the last of these copies, whatever it needs itself. The time counts from the end of the router before,
// not from now: this is called again and again until the router has run. In a pass of many blocks the copies for the
// time after the next few routers are left to the calls that will know their choices.
ak_status copy_early(Q4Engine& e, WidePass& wp, int seen) {
    ExpertManager& ex = e.ex;
    Wide& w = e.wide;
    const double per_col = w.ms_per_col[e.m.layers[wp.at.layer].linear];
    const int end = std::min(seen + kRoutersAhead, static_cast<int>(wp.blocks.size()));
    double until = wp.at.routed_ms;
    for (int k = seen; k < end; ++k) until += wp.blocks[k].n * per_col;
    const double each = static_cast<double>(layer_expert_bytes(e.m.layers[wp.at.layer])) * w.ms_per_byte;
    bool copied = false;
    for (const auto [x, left] : missing_by_use(wp.at, seen)) {
        if (left == 0 || std::max(w.link_free, now_ms()) + each > until) break;
        const uint8_t* ram = ex.ram.find(ExpertManager::key(wp.at.layer, x));
        if (!ram || (ex.ram.ordinary(ExpertManager::key(wp.at.layer, x)) && !stage_free(ex))) continue;
        const int sl = next_slot(e, wp, false);
        if (sl < 0 || !wave_ended(w, w.slot_wave[sl])) break;  // it would hold up the copies behind it
        TRY(copy_expert(e, wp, x, sl));
        copied = true;
    }
    return copied ? flush(e, e.copy_stream) : AK_OK;  // or the driver may keep them until the host waits for something
}

// Queues deferred copies whose weights are already in RAM and that will not block on a staging slot.
ak_status pump_copies(Q4Engine& e, WidePass& wp) {
    WideLayer& at = wp.at;
    if (at.deferred.empty()) return AK_OK;
    if (e.reads.under_way()) TRY(take_reads(e, 0));
    ExpertManager& ex = e.ex;
    bool copied = false;
    size_t keep = 0;
    for (size_t i = 0; i < at.deferred.size(); ++i) {
        const int x = at.deferred[i];
        if (at.at[x] != At::kMissing) continue;
        const size_t key = ExpertManager::key(at.layer, x);
        const uint8_t* ram = ex.ram.find(key);
        const bool need_stage = !ram || ex.ram.ordinary(key);
        if (!ram || (need_stage && !stage_free(ex))) {
            at.deferred[keep++] = x;
            continue;
        }
        const int sl = next_slot(e, wp, false);
        if (sl < 0) {
            at.deferred[keep++] = x;
            continue;
        }
        TRY(copy_expert(e, wp, x, sl));
        copied = true;
    }
    at.deferred.resize(keep);
    return copied ? flush(e, e.copy_stream) : AK_OK;
}

// Finishes all deferred copies that remain after the CPU has run its batch.
ak_status finish_deferred_copies(Q4Engine& e, WidePass& wp) {
    WideLayer& at = wp.at;
    if (at.deferred.empty()) return AK_OK;
    if (e.reads.under_way()) TRY(take_reads(e, 0));
    bool copied = false;
    for (size_t i = 0; i < at.deferred.size(); ++i) {
        const int x = at.deferred[i];
        if (at.at[x] != At::kMissing) continue;
        const int sl = next_slot(e, wp, false);
        if (sl < 0) break;
        TRY(copy_expert(e, wp, x, sl));
        copied = true;
    }
    at.deferred.clear();
    return copied ? flush(e, e.copy_stream) : AK_OK;
}

// After the last router: copies as many of the missing experts, the most used first, as make the link and the CPU,
// which gets the rest, finish together. Ordinary-RAM and file experts need staging or disk reads to copy to VRAM,
// while the CPU computes from ordinary RAM at full speed; so when splitting, pinned-RAM experts are preferred for the
// link, and copies that would block on a staging slot or disk read are deferred so the CPU starts immediately in
// parallel with the link.
ak_status split_missing(Q4Engine& e, WidePass& wp) {
    Wide& w = e.wide;
    WideLayer& at = wp.at;
    ExpertManager& ex = e.ex;
    at.deferred.clear();
    TRY(take_reads(e, 0));
    std::vector<Missing> missing = missing_by_use(at, static_cast<int>(wp.blocks.size()));
    const double each = static_cast<double>(layer_expert_bytes(e.m.layers[at.layer])) * w.ms_per_byte;
    // Prefer pinned RAM for the GPU link (no staging memcpy) and ordinary RAM / files for the CPU when use counts
    // are close. Already-computed experts (left == 0) always sort to the tail so they never occupy copied/slot counts.
    auto rank_for_gpu = [&](const Missing& m) -> double {
        if (m.left == 0) return -1e9;
        const size_t key = ExpertManager::key(at.layer, m.x);
        const bool in_ram = ex.ram.find(key) != nullptr;
        const double penalty = !in_ram ? 0.25 : ex.ram.ordinary(key) ? 0.12 : 0.0;
        return cpu_ms_for(w, m.left) - penalty * each;
    };
    if (wp.cpu) {
        std::stable_sort(missing.begin(), missing.end(),
                         [&](const Missing& a, const Missing& b) { return rank_for_gpu(a) > rank_for_gpu(b); });
    }
    size_t copied = missing.size();
    if (wp.cpu) {
        const double behind = std::max(0.0, w.link_free - now_ms());
        double cpu = 0.0;
        int places = at.in_half;
        size_t slots = 0;
        for (int sl = 0; sl < ex.n_slots; ++sl) slots += can_take(e, wp, sl, false);
        // The link carries the CPU's outputs too, and the first block waits for those of all blocks: the CPU computes
        // an expert's uses together.
        constexpr uint64_t kOutputBytes = kD * sizeof(float);
        // Give the CPU the least used ones for as long as that ends the layer sooner, and those that would find no
        // slot: else each block would have to copy them again.
        for (; copied > 0; --copied) {
            const auto [x, n] = missing[copied - 1];
            if (e.pf_split != 2 && copied <= slots) {
                const double link = behind + static_cast<double>(copied - 1) * each +
                                    static_cast<double>((places + n - at.sent) * kOutputBytes) * w.ms_per_byte;
                if (cpu + cpu_ms_for(w, n) > link) break;
                if (places + n > kCpuUses) break;
            }
            cpu += cpu_ms_for(w, n);
            places += n;
            at.at[x] = At::kCpu;
        }
        at.rounds = places > kCpuUses;
        if (at.rounds) {  // they take the half that holds what was computed early
            at.computed.fill(0);
            std::fill(at.place.begin(), at.place.end(), -1);
        }
    }
    // Pinned RAM copies first (never block on staging or disk), then ordinary RAM while a staging slot is free, and
    // defer any remaining staged/file copies until CPU work is running so the host does not stall the CPU on
    // ev_fstage_done.
    auto pinned_ram = [&](const Missing& m) {
        const size_t key = ExpertManager::key(at.layer, m.x);
        return ex.ram.find(key) != nullptr && !ex.ram.ordinary(key);
    };
    auto in_ram = [&](const Missing& m) { return ex.ram.find(ExpertManager::key(at.layer, m.x)) != nullptr; };
    const auto end_copy = missing.begin() + static_cast<std::ptrdiff_t>(copied);
    const auto mid_pin = std::stable_partition(missing.begin(), end_copy, pinned_ram);
    std::stable_partition(mid_pin, end_copy, in_ram);
    for (size_t k = 0; k < copied; ++k) {
        if (missing[k].left == 0) continue;  // no wave would wait for the copy
        const int x = missing[k].x;
        const size_t key = ExpertManager::key(at.layer, x);
        const uint8_t* ram = ex.ram.find(key);
        const bool need_stage = !ram || ex.ram.ordinary(key);
        if (wp.cpu && (!ram || (need_stage && !stage_free(ex)))) {
            at.deferred.push_back(x);
            continue;
        }
        const int sl = next_slot(e, wp, false);
        if (sl < 0) break;
        TRY(copy_expert(e, wp, x, sl));
    }
    return flush(e, e.copy_stream);
}

// ---- Launching a block's experts

// Makes the compute stream wait for the copies of `experts`: for the last that is not known to have ended, because they
// end in order.
ak_status await_copies(Q4Engine& e, const WidePass& wp, const std::vector<int>& experts) {
    const std::vector<uint64_t>& copy = e.wide.slot_copy;
    const uint64_t ended = copies_ended(e);
    int last = -1;
    for (const int x : experts) {
        const int sl = e.ex.slot_of[ExpertManager::key(wp.at.layer, x)];
        if (copy[sl] > ended && (last < 0 || copy[sl] > copy[last])) last = sl;
    }
    return last < 0 ? AK_OK : ck(cudaStreamWaitEvent(e.stream, e.ex.ev_slot_ready[last], 0));
}

// Launches the uses of block b by `experts`, which are in VRAM or, after await_copies, will be.
ak_status launch_wave(Q4Engine& e, WidePass& wp, int b, const std::vector<int>& experts) {
    if (experts.empty()) return AK_OK;
    ExpertManager& ex = e.ex;
    Wide& w = e.wide;
    WideLayer& at = wp.at;
    const Bufs& d = e.b;
    cudaStream_t s = e.stream;
    const Layer& L = e.m.layers[at.layer];
    const ExpertLayout lay = expert_layout(L);
    const bool fused = L.e_gate.code == L.e_up.code;
    const auto* gate = fused ? tiles_fns<kGateUp>(L.e_gate.code) : tiles_fns<kOneIn>(L.e_gate.code);
    const auto* up = tiles_fns<kOneIn>(L.e_up.code);
    const auto* down = tiles_fns<kDown>(L.e_down.code);
    if (!gate || !up || !down) {
        return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "qwen4exp: no tiled q8_1 GEMV for weight codes %d, %d, %d",
                            L.e_gate.code, L.e_up.code, L.e_down.code);
    }
    std::array<std::vector<ExpertTile>, kTileCols.size()> tiles;  // by kind
    std::vector<int> slots;  // that the wave reads
    size_t k = 0;
    int from = 0;  // uses of experts[k] launched
    while (k < experts.size()) {
        const uint64_t wave = w.wave + 1;
        const cudaEvent_t ended = w.ev_wave[wave % kWaves];
        TRY(ck(cudaEventSynchronize(ended)));  // the lists of the wave that used this place before
        WaveLists& h = w.h_lists[wave % kWaves];
        for (auto& of_kind : tiles) of_kind.clear();
        slots.clear();
        int n = 0;
        for (; k < experts.size() && n < kWaveUses; from = 0, ++k) {
            const int x = experts[k];
            const int all = at.begin[b][x + 1] - at.begin[b][x] - from;
            const int take = std::min(all, kWaveUses - n);
            const size_t key = ExpertManager::key(at.layer, x);
            const uint8_t* weights = ex.full_preload ? ex.preload_ptr[key] : ex.slot_ptr(ex.slot_of[key]);
            std::copy_n(at.uses[b].begin() + at.begin[b][x] + from, take, h.uses + n);
            for (int i = 0; i < take;) {
                const int kind = tile_kind(take - i);
                const int cols = std::min(take - i, kTileCols[kind]);
                tiles[kind].push_back({weights, n + i, cols});
                i += cols;
            }
            n += take;
            if (!ex.full_preload) slots.push_back(ex.slot_of[key]);
            if (take < all) {
                from += take;
                break;
            }
        }
        ExpertTile* end = h.tiles;
        for (const auto& of_kind : tiles) end = std::copy(of_kind.begin(), of_kind.end(), end);
        move_words(h.uses, d.uses, sizeof(int) * n, s);
        move_words(h.tiles, d.tiles, sizeof(ExpertTile) * static_cast<size_t>(end - h.tiles), s);
        auto run = [&](const std::array<TilesFn, kTileCols.size()>& fns, size_t off0, size_t off1, const int8_t* xq,
                       const float* xd, float* y0, float* y1, int rows) {
            const ExpertTile* at_kind = d.tiles;
            for (size_t kind = 0; kind < fns.size(); ++kind) {
                const int count = static_cast<int>(tiles[kind].size());
                if (count) fns[kind](at_kind, count, d.uses, off0, off1, xq, xd, y0, y1, rows, s);
                at_kind += count;
            }
        };
        run(*gate, 0, lay.up, d.cq, d.cd, d.eg, d.eu, kFf);
        if (!fused) run(*up, lay.up, 0, d.cq, d.cd, d.eu, nullptr, kFf);
        k_swiglu_expert<<<dim3(kFf / 256, n), 256, 0, s>>>(d.eg, d.eu, d.esq, d.esd, kFf);
        run(*down, lay.down, 0, d.esq, d.esd, d.ybuf, nullptr, kD);
        TRY(ck(cudaEventRecord(ended, s)));
        w.wave = wave;
        // Not before: if a launch fails, the next wave gets this number.
        for (const int sl : slots) w.slot_wave[sl] = wave;
    }
    return AK_OK;
}

// ---- The CPU's part

// Takes the other half of h_out, once the GPU needs nothing of it any more.
ak_status next_half(Q4Engine& e, WideLayer& at) {
    at.half = e.wide.half ^= 1;
    at.in_half = 0;
    at.sent = 0;
    return ck(cudaEventSynchronize(e.wide.ev_half[at.half]));
}

// Copies the outputs computed since the last call to VRAM. There is room for one half of h_out there, so the GPU must
// have taken the other's to ybuf. While routers have yet to run (early) it may not have: the copy is left to a later
// call then, because waiting in the queue it would hold up the experts behind it. Once the last router has run it has,
// except between the rounds of a layer.
ak_status send_outputs(Q4Engine& e, WideLayer& at, bool early) {
    Wide& w = e.wide;
    if (at.half < 0 || at.sent == at.in_half) return AK_OK;
    cudaStream_t cs = e.copy_stream;
    const cudaEvent_t taken = w.ev_half[at.half ^ 1];
    const cudaError_t q = cudaEventQuery(taken);
    if (q == cudaErrorNotReady) {
        if (early) return AK_OK;
        TRY(ck(cudaStreamWaitEvent(cs, taken, 0)));
    } else {
        TRY(ck(q));
    }
    const size_t from = static_cast<size_t>(at.sent) * kD;
    const uint64_t bytes = static_cast<uint64_t>(at.in_half - at.sent) * kD * sizeof(float);
    TRY(ck(cudaMemcpyAsync(e.b.outs + from, w.h_out + at.half * static_cast<size_t>(kCpuUses) * kD + from, bytes,
                           cudaMemcpyHostToDevice, cs)));
    TRY(ck(cudaEventRecord(w.ev_sent, cs)));
    at.sent = at.in_half;
    w.link_free = std::max(w.link_free, now_ms()) + static_cast<double>(bytes) * w.ms_per_byte;
    return flush(e, cs);
}

// Computes the jobs queued on the wide-pass pool (SMT threads when cpu_threads == 0).
void run_cpu_jobs(Q4Engine& e) {
    Wide& w = e.wide;
    if (e.hy.jobs.empty()) return;
    const double t0 = now_ms();
    run_jobs(e.hy, e.hy.wide_pool ? e.hy.wide_pool.get() : e.hy.pool.get());
    // The measured time against the guess, as a moving average.
    w.cpu_scale *= 1.0 + 0.1 * (std::clamp((now_ms() - t0) / w.cpu_guess, 0.25, 4.0) - 1.0);
    w.cpu_guess = 0.0;
    e.hy.jobs.clear();
}

// Queues the uses of expert x by blocks [computed, blocks) for the CPU, and computes what is queued if that is enough
// for a batch, whose outputs go to VRAM at once. early: as send_outputs. In rounds: calls full() when the half has no
// place left.
template <class Full>
ak_status queue_cpu_uses(Q4Engine& e, WidePass& wp, int x, int blocks, bool early, const Full& full) {
    Wide& w = e.wide;
    WideLayer& at = wp.at;
    const Layer& L = e.m.layers[at.layer];
    const ExpertLayout lay = expert_layout(L);
    const uint8_t* weights = nullptr;
    int stage = -1;
    TRY(host_weights(e, at.layer, x, &weights, &stage));
    int n = 0;
    for (int k = at.computed[x]; k < blocks; ++k) {
        if (!uses_expert(at, k, x)) continue;
        for (int i = at.begin[k][x]; i < at.begin[k][x + 1]; ++i) {
            if (at.in_half == kCpuUses) {
                w.cpu_guess += cpu_ms_for(w, n);
                n = 0;
                run_cpu_jobs(e);
                TRY(full());
            }
            const int use = wp.blocks[k].c0 * kNUsed + at.uses[k][i];
            const size_t c = static_cast<size_t>(use / kNUsed);
            const int place = at.in_half++;
            at.place[use] = place;
            e.hy.jobs.push_back({{weights, weights + lay.up, weights + lay.down},
                                 {L.e_gate.code, L.e_up.code, L.e_down.code},
                                 w.h_xq + c * kD,
                                 w.h_xd + c * (kD / 32),
                                 w.h_out + (at.half * static_cast<size_t>(kCpuUses) + place) * kD});
            ++n;
            ++e.hy.cpu_uses;
        }
    }
    at.computed[x] = blocks;
    w.cpu_guess += cpu_ms_for(w, n);
    if (stage >= 0 || e.hy.jobs.size() >= kCpuJobs) {
        run_cpu_jobs(e);
        TRY(send_outputs(e, at, early));
        TRY(pump_copies(e, wp));
    }
    return AK_OK;
}

// Computes uses by blocks [0, seen) of the least used of the missing experts. copy_early takes the most used ones: the
// two meet in the middle. An expert may still be copied for its uses by later blocks. Goes on until the jobs queued
// since the last batch come to kCpuBatchMs or no expert is left, 30 ms and more at times, and the host notices only
// then that a router has run. Stopping after 1 to 8 ms in all was slower at 2,048 tokens and no faster at 750.
// It leaves half of the places to split_missing. With none left, the link would have to take all that is missing then,
// while the CPU has nothing to do. An expert with more uses than the share holds waits for the split as well.
ak_status cpu_early(Q4Engine& e, WidePass& wp, int seen, bool* any) {
    WideLayer& at = wp.at;
    const std::vector<Missing> missing = missing_by_use(at, seen);
    e.hy.jobs.clear();
    *any = false;
    for (size_t i = missing.size(); i-- > 0 && e.wide.cpu_guess < kCpuBatchMs;) {
        const auto [x, left] = missing[i];
        // Not one that is being read, or has no place in RAM.
        if (left == 0 || !e.ex.ram.find(ExpertManager::key(at.layer, x))) continue;
        if (at.in_half + left > kCpuEarly) break;
        if (at.half < 0) TRY(next_half(e, at));
        TRY(queue_cpu_uses(e, wp, x, seen, true, [] { return AK_OK; }));
        *any = true;
    }
    run_cpu_jobs(e);
    return send_outputs(e, at, true);
}

// What the link and the CPU can do for the layer until the router of block `seen` has run. It goes on looking when the
// CPU has nothing left: a copy may have to wait for a staging slot, for a read or for a slot that is still in use.
ak_status work_ahead(Q4Engine& e, WidePass& wp, int seen) {
    for (;;) {
        const cudaError_t routed = cudaEventQuery(e.wide.ev_routed[seen]);
        if (routed != cudaErrorNotReady) return ck(routed);
        wp.at.running_ms = now_ms();
        if (e.reads.under_way()) TRY(take_reads(e, 0));
        TRY(copy_early(e, wp, seen));
        bool any = false;
        if (wp.cpu) TRY(cpu_early(e, wp, seen, &any));
        if (!any) std::this_thread::yield();
    }
}

// Computes what the layer, or in rounds block b, still needs of the CPU, and launches what takes block b's outputs to
// ybuf once they are in VRAM.
ak_status cpu_experts(Q4Engine& e, WidePass& wp, int b) {
    Wide& w = e.wide;
    WideLayer& at = wp.at;
    std::array<bool, kNExp> mine;
    std::vector<int> todo;
    bool any = false;
    const int blocks = at.rounds ? b + 1 : static_cast<int>(wp.blocks.size());
    for (int x = 0; x < kNExp; ++x) {
        mine[x] = (at.at[x] == At::kCpu || b < at.computed[x]) && uses_expert(at, b, x);
        any |= mine[x];
        if (at.at[x] == At::kCpu && uses_expert(at, b, x) && uses_left(at, x, blocks) > 0) todo.push_back(x);
    }
    if (!any) return AK_OK;
    auto place_of = [&](int use) -> int& { return at.place[wp.blocks[b].c0 * kNUsed + use]; };
    // Launches that for the outputs which are in the half.
    auto take_outputs = [&]() -> ak_status {
        TRY(send_outputs(e, at, false));
        std::vector<int2> take;
        for (int x = 0; x < kNExp; ++x) {
            if (!mine[x]) continue;
            for (int i = at.begin[b][x]; i < at.begin[b][x + 1]; ++i) {
                const int use = at.uses[b][i];
                if (place_of(use) >= 0) take.push_back({place_of(use), use});
            }
        }
        TRY(ck(cudaStreamWaitEvent(e.stream, w.ev_sent, 0)));
        for (size_t i = 0; i < take.size(); i += kWaveUses) {
            const int n = static_cast<int>(std::min<size_t>(kWaveUses, take.size() - i));
            const uint64_t wave = w.wave + 1;
            TRY(ck(cudaEventSynchronize(w.ev_wave[wave % kWaves])));
            // In the place of the tiles of a wave that computes.
            static_assert(sizeof(ExpertTile) >= sizeof(int2));
            int2* h = reinterpret_cast<int2*>(w.h_lists[wave % kWaves].tiles);
            std::copy_n(take.begin() + static_cast<std::ptrdiff_t>(i), n, h);
            int2* d = reinterpret_cast<int2*>(e.b.tiles);
            move_words(h, d, sizeof(int2) * n, e.stream);
            k_cpu_outputs<<<dim3(kD / 256, n), 256, 0, e.stream>>>(e.b.outs, d, e.b.ybuf);
            TRY(ck(cudaEventRecord(w.ev_wave[wave % kWaves], e.stream)));
            w.wave = wave;
        }
        return ck(cudaEventRecord(w.ev_half[at.half], e.stream));
    };

    if (!todo.empty()) {
        e.hy.jobs.clear();
        if (at.half < 0 || at.rounds) TRY(next_half(e, at));
        // Those still being read last: the CPU has work until they are there.
        TRY(take_reads(e, 0));
        std::stable_partition(todo.begin(), todo.end(),
                              [&](int x) { return e.ex.ram.find(ExpertManager::key(at.layer, x)) != nullptr; });
        for (const int x : todo) {
            if (at.rounds) at.computed[x] = b;
            TRY(queue_cpu_uses(e, wp, x, blocks, false, [&]() -> ak_status {
                TRY(take_outputs());
                for (const int use : at.uses[b]) place_of(use) = -1;
                return next_half(e, at);
            }));
        }
        run_cpu_jobs(e);
    }
    return take_outputs();
}

}  // namespace
