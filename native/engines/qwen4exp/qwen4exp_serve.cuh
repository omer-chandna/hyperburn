#pragma once

// The host side of the hybrid pass (qwen4exp_hybrid.cuh has the GPU's): up to kMaxCols columns, experts missing in VRAM
// computed on the CPU. The engine launches the kernels of a layer and calls serve, which answers the layers posted.
//
// Who serves: the caller's thread, which also launches. But a call of the CUDA driver may not return for seconds. When
// another program takes video memory, a thread of the driver (seen on Windows) locks launches out and waits until the
// GPU has done all it was given. If that includes a layer the host has not served, each waits for the other until the
// GPU gives up. So around every driver call it makes while layers may be waiting, the caller's thread lets go of the
// turn (class Away). If it does not come back soon, the stand-in serves the layers launched so far. It does not call
// the driver, so it starts no background copies.
//
// Everything the host keeps (ExpertManager, Lookahead, HybridPass, the counts, `reads`, the CPU pool) belongs to
// whoever has the turn. After an Away, layers may have been served, and what was known of the caches may be wrong.

#include "qwen4exp_engine.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

// By how much more than its victim an expert in RAM must have been used to be copied to VRAM by a hybrid pass, also one
// that was just read into RAM. The kernels that run beside a copy lose about 0.35 ms (RTX 4060, PCIe 3.0 x4), and the
// CPU computes such an expert in 0.04 ms, so only a lasting user pays. One that found no place in RAM would have to be
// read again, which takes 0.9 ms: one more use than its victim is enough.
constexpr uint32_t kRamPromoteMargin = 4;
// Layers whose kernels may be queued beyond the one the host serves. A launch blocks once about 1,020 commands are
// queued (measured on Windows), and a wait at the head of a full queue would then wait for a host that cannot answer.
// A layer has at most about 35 commands.
constexpr int kMaxLead = 16;
constexpr std::chrono::milliseconds kHostCheck{10};     // between looks at the stream's state during such a wait
constexpr int kMaxReadsAhead = 4;  // experts being read for a prediction
constexpr int kReadPollMs = 10;  // between looks at whether the GPU has given up, while the host waits for experts

ak_status check_expert_id(int x) {
    if (x >= 0 && x < kNExp) return AK_OK;
    return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: router chose expert %d", x);
}

void count_uses(Q4Engine& e, int layer, int tier, uint64_t n) {
    e.hits[tier] += n;
    e.layer_hits[static_cast<size_t>(layer) * 3 + tier] += n;
}

// One hybrid pass, over the trunk's layers or the draft layer alone. Layers are launched first and served by the host
// in the same order, up to kMaxLead behind.
struct HybridPass {
    int T = 0;
    int base = 0;        // its first layer
    uint64_t first = 0;  // that layer's number, and the pass's
    int launched = 0, served = 0;  // the layers before these are: from its handoff's first kernel on, and altogether
    int flushed = 0;               // launched, at the last flush
    int promoted = 0;    // background copies started by this pass
    bool predicts = false;  // its layers predict the experts of later ones

    uint64_t number(int layer) const { return first + static_cast<uint64_t>(layer - base); }
};

// While one lives, another thread may serve. For calls of the driver, and nothing that uses the host's state.
class Away {
public:
    explicit Away(Q4Engine& e) : stand_in(e.hy.running ? e.hy.stand_in.get() : nullptr) {
        if (stand_in) stand_in->leave();
    }
    ~Away() {
        if (stand_in) stand_in->come_back();
    }
    Away(const Away&) = delete;
    Away& operator=(const Away&) = delete;

private:
    hyperburn::cpu::StandIn* stand_in;
};

// A hybrid pass is under way as long as one lives.
class Running {
public:
    Running(Q4Engine& engine, HybridPass& hp) : e(engine) {
        e.hy.stand_in->begin();
        e.hy.running = &hp;
    }
    ~Running() {
        e.hy.running = nullptr;
        e.hy.stand_in->end();
        e.hy.failed = HYPERBURN_OK;  // or the next pass would fail as well, if it is a wide one
    }
    Running(const Running&) = delete;
    Running& operator=(const Running&) = delete;

private:
    Q4Engine& e;
    bool park_pool_;
};

// Layers [base, end) for T columns.
HybridPass begin_hybrid(Q4Engine& e, int T, int base, int end) {
    Hybrid& hy = e.hy;
    HybridPass hp;
    hp.T = T;
    hp.base = hp.launched = hp.served = hp.flushed = base;
    hp.first = hy.last_layer + 1;
    hp.predicts = e.look.layers > 0 && T <= kMaxPredictCols && end - base > 1;
    hy.last_layer += static_cast<uint64_t>(end - base);
    hy.pass = hp.first;
    hy.base = base;
    hy.end = end;
    hy.at = {};
    hy.at.layer = base;
    hy.at.since = std::chrono::steady_clock::now();
    return hp;
}

// True if a wait of the running call was given up. Its later results are useless.
bool gave_up(const Q4Engine& e) { return e.hy.h && hand_load(e.hy.h->aborted) >= e.hy.call; }

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Notes the jumps of the GPU's timer (WaitClock) and logs the first of the process. For a pass that has ended.
void note_jumps(Q4Engine& e) {
    if (!e.hy.h) return;
    const volatile Handoff& h = *e.hy.h;
    if (h.jumps == e.hy.jumps) return;
    e.hy.jumps = h.jumps;
    static std::atomic<bool> logged{false};
    if (logged.exchange(true)) return;
    std::fprintf(stderr,
                 "qwen4exp: the GPU's timer went on by %.6f ms between two looks of a wait: it jumped, or the GPU was "
                 "suspended. That is harmless and logged only once\n",
                 static_cast<double>(h.jump_ns) * 1e-6);
}

// Which layer's wait was given up, and what the host was doing. The longest step and the number of looks tell whether
// the GPU really waited: 50,000 looks or more, some us apart.
std::string describe_give_up(const Q4Engine& e) {
    const Hybrid& hy = e.hy;
    const volatile HandFlag& aborted = hy.h->aborted;
    const int by = hy.base + static_cast<int>(aborted.by - hy.pass);
    const double since = ms_since(hy.at.since);
    char host[96];
    if (hy.at.posted) {
        std::snprintf(host, sizeof(host), "at layer %d, posted %.0f ms before", hy.at.layer, since);
    } else if (hy.at.layer < hy.end) {
        std::snprintf(host, sizeof(host), "at layer %d, its post not seen for %.0f ms", hy.at.layer, since);
    } else {
        std::snprintf(host, sizeof(host), "done with all layers for %.0f ms", since);
    }
    double oldest = e.rows_under_way > 0 ? ms_since(e.rows_asked) : 0;
    for (const hyperburn::RamPlace& place : e.ex.ram.places) {
        if (place.reading > 0) oldest = std::max(oldest, ms_since(place.asked));
    }
    char reads[64] = "";
    if (e.reads.under_way()) std::snprintf(reads, sizeof(reads), ", the oldest for %.0f ms", oldest);
    char text[448];
    std::snprintf(text, sizeof(text),
                  "the GPU gave up at layer %d; the host was %s; reads under way: %llu%s; read directly: %d in "
                  "%.0f ms; the GPU looked %llu times, at most %.3f ms apart; jumps of its timer so far: %llu",
                  by, host, static_cast<unsigned long long>(e.reads.count()), reads, hy.at.direct, hy.at.direct_ms,
                  static_cast<unsigned long long>(aborted.looks), static_cast<double>(aborted.longest_ns) * 1e-6,
                  static_cast<unsigned long long>(aborted.jumps));
    return text;
}

// The error of a call one of whose waits was given up. A drive that is too slow is no fault of the device: a server
// throws the model away after one, and would load it again from the same drive. The pass runs again (try_twice), so a
// caller gets this error only if the GPU does not end the first try (Call::start_over). If it is stuck, the next call
// fails with HYPERBURN_ERR_DEVICE.
ak_status fail_gave_up(Q4Engine& e) {
    e.hy.timed_out = true;
    constexpr double kSeconds = static_cast<double>(kHandWaitNs) * 1e-9;
    if (e.hy.awaits_files) {
        return hyperburn_fail(HYPERBURN_ERR_IO,
                            "qwen4exp: reading experts from the model files took longer than %.1f s; is the drive slow "
                            "or asleep? (%s)",
                            kSeconds, describe_give_up(e).c_str());
    }
    return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: the GPU gave up waiting for experts after %.1f s (%s)", kSeconds,
                        describe_give_up(e).c_str());
}

// Makes the driver start what is queued on a stream.
ak_status flush(Q4Engine& e, cudaStream_t s) {
    const Away away(e);
    const cudaError_t q = cudaStreamQuery(s);
    return q == cudaErrorNotReady ? AK_OK : ck(q);
}

// Takes the predictions that `layer`, served, has made for later ones, if they are there. What of them is in RAM stays
// there until then, what is only in the files is wanted.
void take_predictions(Q4Engine& e, const HybridPass& hp, int layer) {
    Lookahead& la = e.look;
    ExpertManager& ex = e.ex;
    const uint64_t number = hp.number(layer);
    for (int d = 1; d <= la.layers && layer + d < e.m.cfg.n_layers; ++d) {
        const Prediction& made = la.h[d - 1];
        if (la.taken[d - 1] == number || hand_load(made.posted) != number) continue;
        la.taken[d - 1] = number;
        const uint64_t by = number + static_cast<uint64_t>(d);
        size_t at = la.replace(by);
        // Count how many columns predict each expert (for T > 1, multi-column consensus is highest confidence;
        // single-column guesses are limited to top-6 ranks unless lookahead_extra explicitly asks for more).
        const int max_rank = hp.T > 1 && la.experts == kNUsed ? 6 : la.experts;
        std::array<uint8_t, kNExp> votes{};
        std::array<int, kNExp> best_rank{};
        best_rank.fill(kNExp);
        for (int i = 0; i < la.experts; ++i) {
            for (int c = 0; c < hp.T; ++c) {
                const int x = static_cast<const volatile int*>(made.ids)[c * la.experts + i];
                if (x < 0 || x >= kNExp) continue;
                ++votes[x];
                if (i < best_rank[x]) best_rank[x] = i;
            }
        }
        auto emit = [&](int x) {
            const size_t key = ExpertManager::key(layer + d, x);
            if (ex.slot_of[key] >= 0) return;
            if (ex.ram.place_of[key] >= 0) {
                ex.ram.places[ex.ram.place_of[key]].wanted_by = by;
                return;
            }
            la.wanted.insert(la.wanted.begin() + static_cast<std::ptrdiff_t>(at++), {by, layer + d, x});
        };
        // First emit experts agreed upon by >= 2 columns (ascending best rank), then top-ranked single-column guesses.
        std::array<uint8_t, kNExp> emitted{};
        for (int pass_multi = 1; pass_multi >= 0; --pass_multi) {
            const int lim = pass_multi ? la.experts : max_rank;
            for (int i = 0; i < lim; ++i) {
                for (int c = 0; c < hp.T; ++c) {
                    const int x = static_cast<const volatile int*>(made.ids)[c * la.experts + i];
                    if (x < 0 || x >= kNExp || emitted[x]) continue;
                    if (pass_multi && votes[x] < 2) continue;
                    emitted[x] = 1;
                    emit(x);
                }
            }
        }
    }
}

// What the host does for later layers while it has none to serve: takes the reads that have ended and starts those of
// wanted experts, a few at a time, because the disk shares its speed among them and what a layer turns out to need.
ak_status look_ahead(Q4Engine& e, const HybridPass& hp) {
    if (!hp.predicts || hp.served == hp.base) return AK_OK;
    if (e.reads.under_way()) TRY(take_reads(e, 0));
    take_predictions(e, hp, hp.served - 1);
    Lookahead& la = e.look;
    ExpertManager& ex = e.ex;
    const uint64_t number = hp.number(hp.served - 1);
    size_t done = 0;
    for (; done < la.wanted.size() && la.under_way < kMaxReadsAhead; ++done) {
        const Lookahead::Wanted& w = la.wanted[done];
        const size_t key = ExpertManager::key(w.layer, w.x);
        if (w.by <= number || ex.slot_of[key] >= 0 || ex.ram.place_of[key] >= 0) continue;
        const int place = ex.ram.coldest_place(layer_expert_bytes(e.m.layers[w.layer]), UINT64_MAX, number, ex.freq);
        if (place < 0 || !submit_expert(e, w.layer, w.x, place)) continue;
        ex.ram.places[place].wanted_by = w.by;
        ex.ram.places[place].read_for = w.by;
        ++la.under_way;
        ++la.read;
    }
    la.wanted.erase(la.wanted.begin(), la.wanted.begin() + static_cast<std::ptrdiff_t>(done));
    return AK_OK;
}

// Waits until the GPU has posted the next layer to serve, `number`, which must be launched and flushed, or until the
// stand-in has served it or failed.
ak_status await_post(Q4Engine& e, const HybridPass& hp, uint64_t number) {
    auto t0 = std::chrono::steady_clock::now();
    auto check = t0 + kHostCheck;
    for (unsigned round = 1; hand_load(e.hy.h->posted) != number; ++round) {
        hyperburn::cpu::cpu_pause();
        if (round % 64 == 0) TRY(look_ahead(e, hp));
        if (round % 256 != 0) continue;
        if (gave_up(e)) return fail_gave_up(e);
        const auto now = std::chrono::steady_clock::now();
        if (now < check) continue;
        TRY(flush(e, e.stream));  // also reports a failed kernel
        if (hp.number(hp.served) != number || e.hy.failed != HYPERBURN_OK) return AK_OK;
        if (now - t0 > kHostWait) return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: the GPU does not respond");
        // The time the driver kept this thread is not the GPU's.
        const auto back = std::chrono::steady_clock::now();
        t0 += back - now;
        check = back + kHostCheck;
    }
    return AK_OK;
}

// Turns the background copies that are done into hits. wait: all of them, waiting for the rest.
ak_status finish_promotions(Q4Engine& e, bool wait) {
    ExpertManager& ex = e.ex;
    while (!ex.promotions.empty()) {
        const ExpertManager::Promotion c = ex.promotions.front();
        const cudaEvent_t done = ex.ev_slot_ready[c.slot];
        cudaError_t q;
        {
            const Away away(e);  // the stand-in neither starts nor ends a copy
            q = wait ? cudaEventSynchronize(done) : cudaEventQuery(done);
        }
        if (q == cudaErrorNotReady) return AK_OK;
        TRY(ck(q));
        ex.end_promotion(c);
        ex.promotions.pop_front();
    }
    return AK_OK;
}

// ---- The KV cache's memory, which holds experts where no sequence needs it (lend_kv_memory)
//
// Only the caller's thread moves the limit, and only between passes: no kernel that waits for the host is queued then,
// so however long this takes, no wait is given up. An expert that loses its slot needs no copy back, since the files
// have it, and often RAM.

// The limit that leaves the KV cache at least n positions.
int kv_limit_for(const Q4Engine& e, int n) { return std::min(e.max_seq, (n + kKvStep - 1) / kKvStep * kKvStep); }

// Makes positions [0, n) of the KV cache writable, whatever lies there. The only way to do so: every pass and draft
// asks first, for all of its columns, also those that will be rejected. A kernel launched earlier may still read an
// expert there. It is on the compute stream, before those that will write. Copies are on another one, so they have to
// end now. Inside a Call, which cleans up if one of them failed.
ak_status reserve_kv(Q4Engine& e, int n) {
    ExpertManager& ex = e.ex;
    if (n <= ex.kv_limit) return AK_OK;
    const int limit = kv_limit_for(e, n);
    const auto reached = [&](int sl) { return ex.slot_from[sl] < limit && ex.slot_usable(sl); };
    for (int sl = 0; sl < ex.n_slots; ++sl) {
        if (!reached(sl)) continue;
        if (ex.slot_copying[sl]) TRY(finish_promotions(e, true));
        TRY(ck(cudaEventSynchronize(ex.ev_slot_ready[sl])));  // a copy of another kind of pass
        ex.empty_slot(sl);
        e.wide.on_loan[sl] = 0;
    }
    ex.kv_limit = limit;
    return AK_OK;
}

// Leaves the KV cache the first n positions, if it has more: the sequence does not go further, and what was behind it
// is given up. Experts may be copied there next, on a stream of their own. The fill of the draft layer that q_commit
// has queued may still write there, so the compute stream has to run empty first.
ak_status release_kv(Q4Engine& e, int n) {
    ExpertManager& ex = e.ex;
    const int limit = kv_limit_for(e, n);
    if (limit >= ex.kv_limit) return AK_OK;
    if (e.seq_tokens.size() > static_cast<size_t>(limit)) e.seq_tokens.resize(static_cast<size_t>(limit));
    TRY(ck(cudaStreamSynchronize(e.stream)));
    ex.kv_limit = limit;
    return AK_OK;
}

// For what is about to write keys and values of positions [0, end): that a pass has reserved them.
ak_status check_reserved(const Q4Engine& e, int end) {
    if (end <= e.ex.kv_limit) return AK_OK;
    return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: position %d of the KV cache is not reserved", end - 1);
}

// An expert of the layer being served that is not in VRAM, and the staging slot holding its weights (-1: none).
struct Missed {
    int x;
    int stage;
};

// A layer that has been served.
struct Served {
    int layer = 0;
    uint64_t tick = 0;  // of its first use of an expert
    int n_missed = 0;
    std::array<Missed, kMaxPairs> missed{};
};

// Starts background copies of a layer's missed experts to slots of experts used less: those of the file tier first,
// then the most used. Nothing on the GPU reads such a slot: the kernels of earlier layers are done, this layer does not
// use it (it was not used since `tick`), and later layers get their pointers from the cache as it is when they are
// served.
ak_status promote(Q4Engine& e, HybridPass& hp, Served& of) {
    ExpertManager& ex = e.ex;
    const int layer = of.layer;
    TRY(finish_promotions(e, false));
    // The stand-in has served since: the staging slots may hold other experts now, and the ticks are old.
    if (hp.served != layer + 1 || e.hy.failed != HYPERBURN_OK) return AK_OK;
    // The budget is that of a pass through the trunk, spread over its layers, or the first ones would use it up. The
    // draft layer gets as much as one of those.
    const int NL = e.m.cfg.n_layers;
    const int budget = (e.hy.promote_max * (layer + 1 - hp.base) + NL - 1) / NL;
    if (hp.promoted >= budget || of.n_missed == 0) return AK_OK;
    const uint64_t eb = layer_expert_bytes(e.m.layers[layer]);
    if (!ex.cacheable(eb)) return AK_OK;
    auto uses = [&](const Missed& m) { return ex.freq[ExpertManager::key(layer, m.x)]; };
    auto in_ram = [&](const Missed& m) { return ex.ram.find(ExpertManager::key(layer, m.x)) != nullptr; };
    auto free_stage = [&] {
        return static_cast<int>(std::find(ex.stage_busy, ex.stage_busy + kFileStage, false) - ex.stage_busy);
    };
    Missed* const m_begin = of.missed.data();
    Missed* const m_end = m_begin + of.n_missed;
    std::stable_sort(m_begin, m_end, [&](const Missed& a, const Missed& b) {
        return in_ram(a) != in_ram(b) ? in_ram(b) : uses(a) > uses(b);
    });
    // A copy holds on to its staging slot. Leave enough of them for the next reads, which may not wait for a copy.
    int stages = kFileStage - kNUsed;
    for (const bool busy : ex.stage_busy) stages -= busy ? 1 : 0;
    struct Copy {
        uint8_t* to;
        const uint8_t* from;
        cudaEvent_t done;
    };
    std::array<Copy, kMaxPairs> copies;  // the last ones of ex.promotions
    int n_copies = 0;
    for (Missed* mp = m_begin; mp != m_end; ++mp) {
        const Missed& m = *mp;
        if (hp.promoted >= budget) break;
        if (ex.promotions.size() >= static_cast<size_t>(e.hy.promote_max)) break;
        const size_t key = ExpertManager::key(layer, m.x);
        if (ex.slot_of[key] >= 0) continue;  // its copy is still under way
        const uint8_t* ram = ex.ram.find(key);
        const bool staged = !ram || ex.ram.ordinary(key);
        if (staged && stages <= 0) continue;
        if (!ram && m.stage < 0) continue;
        // A RAM-backed promotion never evicts a VRAM-only expert (which would turn a VRAM hit into an SSD miss).
        const int victim = ex.coldest_slot(of.tick, eb, ram != nullptr);
        if (victim < 0) continue;
        if (ex.owner_layer[victim] >= 0) {
            const uint32_t owner = ex.freq[ExpertManager::key(ex.owner_layer[victim], ex.owner_exp[victim])];
            if (ex.freq[key] <= owner + (ram ? kRamPromoteMargin : 0)) continue;
        }
        // An expert in ordinary memory may take any slot no copy is reading, also one this layer read an expert of the
        // files into: the CPU is done with those, and their own copies, if any, came first and marked them busy.
        const int stage = !staged ? -1 : ram ? free_stage() : m.stage;
        if (staged && ram) stage_ram(ex, key, eb, stage);
        uint8_t* dst = ex.slot_mut(victim);
        const int place = staged ? -1 : ex.ram.place_of[key];
        // First what may throw: whatever is marked below is in `promotions`, where Call::abandon finds it.
        ex.promotions.push_back({victim, stage, place, false});
        copies[n_copies++] = {dst, staged ? ex.h_fstage[stage] : ram, ex.ev_slot_ready[victim]};
        ex.empty_slot(victim);
        ex.fill_slot(victim, layer, m.x);
        ex.slot_copying[victim] = 1;
        if (place >= 0) ex.ram.places[place].copying = true;
        if (ram) e.bytes_in[HYPERBURN_TIER_RAM] += eb;
        if (staged) {
            ex.stage_busy[stage] = true;
            --stages;
        }
        ++hp.promoted;
        ++e.hy.promoted;
    }
    if (n_copies == 0) return AK_OK;
    // Marked as under way, a copy keeps its slot and its source from everyone until finish_promotions has seen its end.
    size_t started = 0;
    ak_status st = AK_OK;
    {
        const Away away(e);
        for (int i = 0; i < n_copies; ++i) {
            const Copy& c = copies[i];
            st = ck(cudaMemcpyAsync(c.to, c.from, eb, cudaMemcpyHostToDevice, e.copy_stream));
            if (st == AK_OK) st = ck(cudaEventRecord(c.done, e.copy_stream));
            if (st != AK_OK) break;
            ++started;
        }
    }
    const auto first = ex.promotions.end() - static_cast<std::ptrdiff_t>(n_copies);
    std::for_each(first, first + static_cast<std::ptrdiff_t>(started),
                  [](ExpertManager::Promotion& c) { c.started = true; });
    return st == AK_OK ? flush(e, e.copy_stream) : st;  // if it fails, so does the call, which empties the other slots
}

// A pseudo-random bit: splitmix64 of n.
bool coin(uint64_t n) {
    uint64_t z = (n + 1) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return ((z ^ (z >> 31)) & 1) != 0;
}

void run_jobs(Hybrid& hy, hyperburn::cpu::ExpertPool* pool = nullptr) {
    if (hy.jobs.empty()) return;
    hyperburn::cpu::ExpertPool* p = pool ? pool : hy.pool.get();
    const auto t0 = std::chrono::steady_clock::now();
    p->run(hy.jobs.data(), static_cast<int>(hy.jobs.size()));
    hy.cpu_ms += ms_since(t0);
    hy.jobs.clear();
}

// The host's part of the next layer, which the GPU has posted: tells the GPU which experts it has in VRAM and computes
// the others meanwhile. Does not call the driver.
ak_status serve_layer(Q4Engine& e, HybridPass& hp, Served* out) {
    Hybrid& hy = e.hy;
    ExpertManager& ex = e.ex;
    Handoff& h = *hy.h;
    const int layer = hp.served;
    const Layer& L = e.m.layers[layer];
    const uint64_t number = hp.number(layer);
    const int pairs = hp.T * kNUsed;
    const uint64_t layer_tick = ex.lfu_tick + 1;
    hy.at = {layer, true, std::chrono::steady_clock::now(), 0, 0};

    constexpr int kUnseen = -2;
    std::array<int, kNExp> slot;      // of each expert used here, -1 = not in VRAM
    slot.fill(kUnseen);
    std::array<int, kMaxPairs> ids;
    std::array<int, kMaxPairs> reads;  // experts to read from the files
    int n_reads = 0;
    std::array<int, kMaxPairs> waiting;  // the pairs that need them
    int n_waiting = 0;
    out->layer = layer;
    out->tick = layer_tick;
    out->n_missed = 0;

    const ExpertLayout at = expert_layout(L);
    auto add_job = [&](int p, const uint8_t* w) {
        const int c = p / kNUsed;
        hy.jobs.push_back({{w, w + at.up, w + at.down},
                           {L.e_gate.code, L.e_up.code, L.e_down.code},
                           h.xq + static_cast<size_t>(c) * kD,
                           h.xd + static_cast<size_t>(c) * (kD / 32),
                           h.out + static_cast<size_t>(p) * kD});
    };

    // The GPU overwrites them after `table`.
    if (hp.predicts && layer > hp.base) take_predictions(e, hp, layer - 1);
    hy.jobs.clear();
    for (int p = 0; p < pairs; ++p) {
        const int x = static_cast<const volatile int*>(h.ids)[p];
        ids[p] = x;
        TRY(check_expert_id(x));
        const size_t key = ExpertManager::key(layer, x);
        const int place = ex.ram.place_of[key];  // where it is in RAM, or is being read to
        if (slot[x] == kUnseen) {
            ex.touch(key, e.lfu_age);
            e.before.since.push_back(key);
            slot[x] = ex.slot_of[key];
            if (slot[x] >= 0 && ex.slot_copying[slot[x]]) slot[x] = -1;
            if (slot[x] >= 0) {
                ex.slot_last[slot[x]] = ex.lfu_tick;
            } else {
                out->missed[out->n_missed++] = {x, -1};
            }
            if (place >= 0 && slot[x] < 0 && ex.ram.places[place].read_for == number) ++e.look.used;
        }
        const uint8_t* ram = ex.ram.find(key);
        count_uses(e, layer, slot[x] >= 0 ? HYPERBURN_TIER_VRAM : ram ? HYPERBURN_TIER_RAM : HYPERBURN_TIER_FILE, 1);
        const bool scattered = hy.scatter && coin(hy.draws++);
        if (slot[x] >= 0 && !scattered) {
            h.ptrs[p] = ex.slot_ptr(slot[x]);
            continue;
        }
        h.ptrs[p] = nullptr;
        ++hy.cpu_uses;
        if (place >= 0) ex.ram.places[place].last = ex.lfu_tick;
        if (ram) {
            add_job(p, ram);
            continue;
        }
        if (std::find(reads.begin(), reads.begin() + n_reads, x) == reads.begin() + n_reads) reads[n_reads++] = x;
        waiting[n_waiting++] = p;
    }
    // Group VRAM hits by identical weight pointer for T = 2..kGroupMaxCols so fused verify kernels read each
    // shared expert's weights once across all columns that routed to it.
    int n_uniq = 0;
    if (hp.T > 1 && hp.T <= kGroupMaxCols) {
        for (int p = 0; p < pairs; ++p) {
            const uint8_t* ptr = h.ptrs[p];
            if (!ptr) continue;
            int found = -1;
            for (int u = 0; u < n_uniq; ++u) {
                if (h.uniq[u].ptr == ptr && h.uniq[u].n < hp.T) {
                    found = u;
                    break;
                }
            }
            if (found >= 0) {
                h.uniq[found].pairs[h.uniq[found].n++] = static_cast<uint8_t>(p);
            } else {
                h.uniq[n_uniq] = {ptr, 1, {static_cast<uint8_t>(p)}};
                ++n_uniq;
            }
        }
    }
    h.n_uniq = n_uniq;
    hand_store(h.table, number);

    auto add_jobs = [&](int x, const uint8_t* w) {
        for (int i = 0; i < n_waiting; ++i) {
            if (ids[waiting[i]] == x) add_job(waiting[i], w);
        }
    };
    // The experts the files have to give are asked for all at once, into the RAM tier, where they stay. They come while
    // the CPU computes the others. What the queue cannot do, for want of a place or because a read failed, is read
    // directly afterwards.
    const uint64_t eb = layer_expert_bytes(L);
    std::array<int, kMaxPairs> direct;
    int n_direct = 0;
    int n_queued = 0;
    for (int r = 0; r < n_reads; ++r) {
        const int x = reads[r];
        if (ex.ram.reading(ExpertManager::key(layer, x))) {  // predicted, and on its way
            reads[n_queued++] = x;
            continue;
        }
        ++e.direct_reads;
        const int place = ex.ram.coldest_place(eb, layer_tick, number, ex.freq);
        if (place >= 0 && submit_expert(e, layer, x, place)) {
            reads[n_queued++] = x;
        } else {
            direct[n_direct++] = x;
        }
    }
    run_jobs(hy);
    for (bool wait = false; n_queued > 0; wait = true) {
        const auto t0 = std::chrono::steady_clock::now();
        TRY(take_reads(e, wait ? kReadPollMs : 0));
        if (wait) e.file_wait_ms += ms_since(t0);
        int left = 0;
        for (int r = 0; r < n_queued; ++r) {
            const int x = reads[r];
            const size_t key = ExpertManager::key(layer, x);
            if (const uint8_t* w = ex.ram.find(key)) {
                if (wait) ++e.file_waits;
                add_jobs(x, w);
            } else if (ex.ram.reading(key)) {
                reads[left++] = x;
            } else {
                direct[n_direct++] = x;
            }
        }
        n_queued = left;
        // Reads that ended while the CPU computed held nothing up.
        if (n_queued + n_direct > 0) hy.awaits_files = true;
        if (gave_up(e)) return fail_gave_up(e);
        run_jobs(hy);
    }
    // One after the other, which is slower than through the queue. That is rare with a RAM tier; without one it is how
    // every expert that is missing in VRAM is read.
    if (n_direct > 0) hy.awaits_files = true;
    e.file_waits += static_cast<uint64_t>(n_direct);
    int fi = -1;
    for (int r = 0; r < n_direct; ++r) {
        if (gave_up(e)) return fail_gave_up(e);  // the rest would be read in vain
        const int x = direct[r];
        const size_t key = ExpertManager::key(layer, x);
        const int place = ex.ram.coldest_place(eb, layer_tick, number, ex.freq);
        const uint8_t* w = nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        if (place >= 0) {
            ex.ram.empty(place);
            TRY(read_expert(e.io, L, x, ex.ram.places[place].at));
            ex.ram.fill(place, key, ex.lfu_tick);
            w = ex.ram.places[place].at;
        } else {
            // The next free staging slot. If more experts are read than there are, the first ones lose theirs.
            for (int i = 0; i < kFileStage; ++i) {
                fi = (fi + 1) % kFileStage;
                if (!ex.stage_busy[fi]) break;
            }
            if (ex.stage_busy[fi]) return hyperburn_fail(HYPERBURN_ERR_DEVICE, "qwen4exp: no free staging");
            for (int mi = 0; mi < out->n_missed; ++mi) {
                Missed& m = out->missed[mi];
                if (m.stage == fi) m.stage = -1;
                if (m.x == x) m.stage = fi;
            }
            TRY(read_expert(e.io, L, x, ex.h_fstage[fi]));
            w = ex.h_fstage[fi];
        }
        const double took = ms_since(t0);
        ++hy.at.direct;
        hy.at.direct_ms += took;
        e.file_wait_ms += took;
        e.bytes_in[HYPERBURN_TIER_FILE] += eb;
        add_jobs(x, w);
        run_jobs(hy);
    }
    hand_store(h.outputs, number);
    ++hp.served;
    // If the GPU gave up meanwhile, the message is about this layer, though the host is done with it.
    if (!gave_up(e)) {
        hy.awaits_files = false;
        hy.at = {hp.served, false, std::chrono::steady_clock::now(), 0, 0};
    }
    return AK_OK;
}

// What the stand-in does: serves the layers launched so far as the GPU posts them, until the caller's thread is back.
// If the GPU does not post one soon, it is still computing or not launched yet; there is another call then.
void serve_instead(Q4Engine& e) {
    Hybrid& hy = e.hy;
    if (!hy.running || hy.failed != HYPERBURN_OK) return;
    HybridPass& hp = *hy.running;
    hyperburn::cpu::set_default_float_env();
    const hyperburn_status st = hyperburn_guard([&]() -> hyperburn_status {
        while (hp.served < hp.launched) {
            const uint64_t number = hp.number(hp.served);
            const auto t0 = std::chrono::steady_clock::now();
            while (hand_load(hy.h->posted) != number) {
                if (hy.stand_in->wanted() || std::chrono::steady_clock::now() - t0 > kStandInWait) return HYPERBURN_OK;
                hyperburn::cpu::cpu_pause();
            }
            if (hy.stand_in->wanted() || gave_up(e)) return HYPERBURN_OK;
            Served unused;
            TRY(serve_layer(e, hp, &unused));
        }
        return HYPERBURN_OK;
    });
    // A wait that was given up is for the caller's thread to find: it stays given up.
    if (st == HYPERBURN_OK || std::exchange(hy.timed_out, false)) return;
    hy.failed = st;
    hy.failure = hyperburn_last_error();
    hand_store(hy.h->aborted, hy.pass);  // or the driver, and with it the caller's thread, would wait for the GPU
}

// Serves the launched layers in order: those already posted, and the next ones too until at most `lead` are left.
ak_status serve(Q4Engine& e, HybridPass& hp, int lead) {
    for (;;) {
        if (e.hy.failed != HYPERBURN_OK) return hyperburn_fail(e.hy.failed, "%s", e.hy.failure.c_str());
        if (hp.served == hp.launched) return AK_OK;
        const int layer = hp.served;
        const uint64_t number = hp.number(layer);
        if (hand_load(e.hy.h->posted) != number) {
            TRY(look_ahead(e, hp));
            if (hp.launched - hp.served <= lead) return AK_OK;
            TRY(ck(cudaGetLastError()));  // a launch that failed: its layer may never be posted
            if (hp.flushed < hp.launched) {
                TRY(flush(e, e.stream));
                hp.flushed = hp.launched;
                continue;
            }
            TRY(await_post(e, hp, number));
            if (hp.served != layer || e.hy.failed != HYPERBURN_OK) continue;
        }
        if (gave_up(e)) return fail_gave_up(e);
        Served done;
        TRY(serve_layer(e, hp, &done));
        // k_predict for the layer just served ran during Wait B; submit async file reads for layer + 1 immediately
        // so they overlap with promote(), GPU layer_trunk(layer + 1), and RAM CPU experts of layer + 1.
        TRY(look_ahead(e, hp));
        TRY(promote(e, hp, done));
    }
}

// One prefill or forward call, or a chain of drafts. However it ends, the pool's workers go to sleep. If it fails,
// every queued wait is released, the reads under way are ended and both streams run empty first, so that the next call
// finds the buffers unused.
class Call {
public:
    explicit Call(Q4Engine& engine, bool park_pool = true) : e(engine), park_pool_(park_pool) { begin(); }
    ~Call() {
        if (!ok) {
            abandon();
            cudaGetLastError();  // a failed launch would fail the next call as well
        }
        if (park_pool_) {
            if (e.hy.pool) e.hy.pool->end();
            if (e.hy.wide_pool) e.hy.wide_pool->end();
        }
    }
    Call(const Call&) = delete;
    Call& operator=(const Call&) = delete;
    bool ok = false;

    bool may_wait = true;  // for the host, in narrow passes

    // After a pass that failed: true if it may be run again, because all that went wrong is that the GPU gave up a
    // wait. Nothing of the first try is under way then, and the call's passes wait no more: they copy the experts to
    // VRAM, for however long that takes. Leaves the error message as it is.
    bool start_over() {
        if (!e.hy.timed_out || cudaPeekAtLastError() != cudaSuccess || !abandon()) return false;
        if (cudaStreamQuery(e.stream) != cudaSuccess || cudaStreamQuery(e.copy_stream) != cudaSuccess) return false;
        if (e.hy.pool) e.hy.pool->end();  // passes that do not wait do not need it
        if (e.hy.wide_pool) e.hy.wide_pool->end();
        begin();
        may_wait = false;
        return true;
    }

private:
    void begin() {
        e.hy.call = e.hy.last_layer + 1;
        e.hy.awaits_files = false;
        e.hy.timed_out = false;
    }

    // Sets no error message: the caller has the one that matters. False if the GPU does not finish.
    bool abandon() {
        if (e.stuck) return false;
        if (e.hy.h) hand_store(e.hy.h->aborted, e.hy.pass);
        stop_reads(e);
        if (!wait_idle(e.stream) || !wait_idle(e.copy_stream)) {
            e.stuck = true;
            return false;
        }
        ExpertManager& ex = e.ex;
        for (const ExpertManager::Promotion& c : ex.promotions) {
            // The event of a copy that was never started may tell of an older one that is done.
            if (!c.started || cudaEventQuery(ex.ev_slot_ready[c.slot]) != cudaSuccess) ex.empty_slot(c.slot);
            ex.end_promotion(c);
        }
        ex.promotions.clear();
        return true;
    }

    Q4Engine& e;
    bool park_pool_;
};

}  // namespace
