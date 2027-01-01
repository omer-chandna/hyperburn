// CPU "toy" engine: a deterministic fake language model that implements the engine ABI, so CI can
// test the FFI, the runtime and the server without a GPU.
//
//   vocab 64. The next token at position p is (31*t[p-1] + 7*t[p-2] + t[p-3] + p) % 64
//   (tokens before position 0 count as 0).
//   Its "MTP head" predicts that token, except when p % 5 == 4, where it predicts one more
//   (mod 64): partial acceptance, deterministically. It gives a draft the probability 0.9, and 0.4
//   where it is wrong.
//   Fixed timings: first 3 ms (every round kind), chain step 2 ms, verify 20 + k ms.
//   State is the token history, so a snapshot copies the history up to pos. Like a real engine's, a
//   slot holds no KV cache: `kv` records the tokens whose KV entries the passes wrote, and restore
//   and prefill(start > 0) refuse what qwen35 refuses when that record no longer matches.
//   For kv_save and slot_save it has a state besides the tokens: an entry for each position that attention would read,
//   and a sum over the sequence that stands for the recurrent state. A restore takes the tokens from the entries, not
//   from the record, and every output is off by what the sum does not agree with. So a wrong load changes the output.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

#include "error.h"
#include "host_reads.h"
#include "prefix_mark.h"
#include "sample_math.h"

namespace {

constexpr int32_t kVocab = 64;
constexpr int32_t kMaxCols = 16;
constexpr int32_t kSlots = 8;
constexpr int32_t kProfileKinds = 3;  // first, chain, verify
constexpr int32_t kRowBytes = 10;     // read per token through the host's queue
constexpr std::chrono::seconds kReadLimit{2};
constexpr char kStateFormat[] = "toy/1";

struct ToySlot {
    bool used = false;
    std::vector<int32_t> prefix;
    int64_t sum = 0;
};

// What slot_save writes.
struct SavedSlot {
    hyperburn::PrefixMark mark;
    int64_t sum;
};

}  // namespace

struct hyperburn_engine {
    int32_t max_seq = 0;
    // "toy_greedy" reports no MTP head and no snapshot slots, like qwen4exp: round, commit, snapshot,
    // restore and drop_slot are unsupported.
    bool greedy = false;
    // ABI v3 test hooks. Created with a placement and a host io, the engine reads 100 bytes at offset
    // 1120 (not sector aligned) of file 0 through io.read_at, and expert_stats reports: hits[0] = the
    // sum of those bytes, hits[1] = experts the placement starts in RAM, hits[2] = reads done,
    // bytes_in[2] = bytes read, layer_hits = the placement's tier counts per layer, and the placement's
    // two RAM sizes as allocated.
    bool has_io = false;
    uint64_t probe_sum = 0, reads = 0, read_bytes = 0, tier_ram = 0;
    uint64_t ram_pinned = 0, ram_pageable = 0;
    std::vector<uint64_t> layer_tiers;  // [n_moe_layers * 3]
    // Every pass "uses" expert (token + layer) % n_experts of each layer, once for each of its tokens; expert_stats
    // reports the passes by expert.
    int32_t n_experts = 0;
    std::vector<uint64_t> uses;  // [n_moe_layers * n_experts]
    // The host's read queue. A prefill or forward pass reads a row of 10 bytes at offset 97 * token + 1 of file 0 for
    // each of its tokens, and leaves the read for the token it chose under way for the next pass. expert_stats reports
    // bytes_in[0] = the sum of the bytes of these rows, bytes_in[1] = rows read.
    std::vector<unsigned char> rows;
    std::array<unsigned char, kRowBytes> ahead_row{};
    int32_t ahead = -1;       // the token whose row is being read ahead
    uint64_t row_sum = 0, rows_read = 0;
    hyperburn::HostReads queue;  // after the buffers: destroyed, and its requests ended, before them
    int32_t max_seq_unused = 0;

    std::vector<int32_t> hist;  // committed tokens, positions [0, hist.size())
    // kv[i]: the token a pass last wrote at position i (qwen35's KV record). A pass truncates it at its
    // first column, so it outlives restores and keeps a round's rejected columns past the committed end.
    std::vector<int32_t> kv;
    std::vector<uint32_t> entries;  // entries[i]: what attention keeps of position i, written along with kv[i]
    int32_t held = 0;               // positions of kv and entries that can be handed out: no rejected column
    int32_t skew = 0;               // what every output is off by: 0 unless a wrong state was loaded
    bool stateless = false;         // kv_load ran: no recurrent state until a restore or a prefill from 0
    int32_t pending = 0;            // columns written by `round` and not yet committed
    bool restored = false;          // restore ran; prefill or forward must come before a round
    std::array<ToySlot, kSlots> slots;
    std::array<float, kProfileKinds> prof_ms{};
    std::array<int32_t, kProfileKinds> prof_n{};
    bool sampling_on = false;
    hyperburn_sampling sampling{};
};

namespace {

int32_t tok(const std::vector<int32_t> &t, int64_t i) { return i >= 0 ? t[static_cast<size_t>(i)] : 0; }

// What attention keeps of a token, and the token it is taken for. An entry of another position, or none at all, gives
// any token.
uint32_t entry_mask(size_t pos) { return (static_cast<uint32_t>(pos) + 1) * 2654435761u; }
uint32_t entry_of(int32_t token, size_t pos) { return static_cast<uint32_t>(token) ^ entry_mask(pos); }
int32_t token_of(uint32_t entry, size_t pos) {
    const uint32_t v = entry ^ entry_mask(pos);
    return static_cast<int32_t>((v ^ (v >> 10) ^ (v >> 20)) % kVocab);
}

// Writes tokens [0, n) at the end of kv and entries.
void write_kv(hyperburn_engine *e, const int32_t *tokens, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        e->entries.push_back(entry_of(tokens[i], e->entries.size()));
        e->kv.push_back(tokens[i]);
    }
}

// A pass begins at position pos: what comes after it in the KV cache is rewritten.
void cut_kv(hyperburn_engine *e, size_t pos) {
    e->kv.resize(pos);
    e->entries.resize(pos);
}

// The recurrent state after the first n tokens of hist.
int64_t sum_at(const hyperburn_engine *e, size_t n) {
    return std::accumulate(e->hist.begin(), e->hist.begin() + static_cast<std::ptrdiff_t>(n), int64_t{0}) - e->skew;
}

void take_snapshot(hyperburn_engine *e, int32_t slot, size_t n) {
    ToySlot &s = e->slots[static_cast<size_t>(slot)];
    s.prefix.assign(e->kv.begin(), e->kv.begin() + static_cast<std::ptrdiff_t>(n));
    s.sum = sum_at(e, n);
    s.used = true;
}

// Next token at position t.size(), given the tokens before it.
int32_t next_token(const hyperburn_engine *e, const std::vector<int32_t> &t) {
    const int64_t p = static_cast<int64_t>(t.size());
    return static_cast<int32_t>((31 * tok(t, p - 1) + 7 * tok(t, p - 2) + tok(t, p - 3) + p + e->skew) % kVocab);
}

// Synthetic logits over kVocab whose unique maximum is next_token(e, t), so greedy argmax stays exact
// while non-zero temperature samples across the vocabulary.
void toy_logits(const hyperburn_engine *e, const std::vector<int32_t> &t, float out[kVocab]) {
    const int32_t best = next_token(e, t);
    for (int32_t i = 0; i < kVocab; ++i) {
        const int32_t rank = (i - best + kVocab) % kVocab;
        out[i] = rank == 0 ? 4.0f : 2.5f - 0.12f * static_cast<float>(rank);
    }
}

int32_t pick_token(const hyperburn_engine *e, const std::vector<int32_t> &t) {
    if (!e->sampling_on) return next_token(e, t);
    float logits[kVocab];
    toy_logits(e, t, logits);
    const int32_t pos = static_cast<int32_t>(t.size()) - 1;
    return hyperburn::sample::sample_cpu(logits, kVocab, pos, e->sampling);
}

// What the MTP head predicts for position t.size().
int32_t mtp_token(const hyperburn_engine *e, const std::vector<int32_t> &t) {
    const int32_t v = next_token(e, t);
    return t.size() % 5 == 4 ? (v + 1) % kVocab : v;
}

// The probability it gives that token.
float mtp_p(const std::vector<int32_t> &t) { return t.size() % 5 == 4 ? 0.4f : 0.9f; }

hyperburn_status submit_row(hyperburn_engine *e, int32_t token, unsigned char *dst) {
    return e->queue.submit(0, static_cast<uint64_t>(token) * 97 + 1, kRowBytes, dst, static_cast<uint64_t>(token));
}

hyperburn_status finish_rows(hyperburn_engine *e, const int32_t *tokens, int32_t n) {
    for (int32_t i = 0; i < n; ++i)
        if (hyperburn_status s = submit_row(e, tokens[i], e->rows.data() + static_cast<size_t>(i) * kRowBytes)) return s;
    return e->queue.finish();
}

// Reads the rows of a pass's tokens. If that fails, no read is left under way.
hyperburn_status read_rows(hyperburn_engine *e, const int32_t *tokens, int32_t n) {
    if (!e->has_io) return HYPERBURN_OK;
    const int32_t have = e->ahead == tokens[0] ? 1 : 0;
    if (!have) e->queue.cancel();
    e->ahead = -1;
    e->rows.resize(static_cast<size_t>(n) * kRowBytes);
    if (hyperburn_status s = finish_rows(e, tokens + have, n - have)) {
        e->queue.cancel();
        return s;
    }
    for (int32_t i = 0; i < (n - have) * kRowBytes; ++i) e->row_sum += e->rows[static_cast<size_t>(i)];
    if (have)
        for (unsigned char b : e->ahead_row) e->row_sum += b;
    e->rows_read += static_cast<uint64_t>(n);
    return HYPERBURN_OK;
}

// Starts reading the row of the token the next pass will probably take. If the host refuses, that pass reads it.
void read_ahead(hyperburn_engine *e, int32_t token) {
    if (e->has_io && submit_row(e, token, e->ahead_row.data()) == HYPERBURN_OK) e->ahead = token;
}

void count_uses(hyperburn_engine *e, const int32_t *tokens, int32_t n) {
    for (size_t i = 0; i < e->uses.size(); ++i) {
        const int32_t layer = static_cast<int32_t>(i) / e->n_experts, x = static_cast<int32_t>(i) % e->n_experts;
        if (std::any_of(tokens, tokens + n, [&](int32_t t) { return (t + layer) % e->n_experts == x; })) ++e->uses[i];
    }
}

bool token_ok(int32_t t) { return t >= 0 && t < kVocab; }

hyperburn_status check_state(const hyperburn_engine *e, const char *fn) {
    if (!e->stateless) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_INVALID, 
                        "%s: no recurrent state after kv_load (restore a slot, or prefill from 0)", fn);
}

hyperburn_status check_slot(int32_t slot) {
    if (slot < 0 || slot >= kSlots)
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "slot %d out of range (0..%d)", slot, kSlots - 1);
    return HYPERBURN_OK;
}

hyperburn_status check_max_seq(int32_t max_seq) {
    if (max_seq < kMaxCols) return hyperburn_fail(HYPERBURN_ERR_INVALID, "max_seq %d is below %d", max_seq, kMaxCols);
    return HYPERBURN_OK;
}

hyperburn_status toy_vram_bytes(const char *, int32_t max_seq, const int32_t *, const hyperburn_placement *,
                              uint64_t *out) {
    if (out == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "out is NULL");
    if (hyperburn_status s = check_max_seq(max_seq)) return s;
    *out = static_cast<uint64_t>(max_seq) * sizeof(int32_t);
    return HYPERBURN_OK;
}

hyperburn_status create_impl(bool greedy, int32_t max_seq, const hyperburn_placement *placement,
                           const hyperburn_host_io *io, hyperburn_engine **out, hyperburn_model_info *info) {
    return hyperburn_guard([&] {
        if (out == nullptr || info == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "out or info is NULL");
        if (hyperburn_status s = check_max_seq(max_seq)) return s;
        auto e = std::make_unique<hyperburn_engine>();
        e->max_seq = max_seq;
        e->greedy = greedy;
        if (placement != nullptr && io != nullptr) {
            if (io->read_at == nullptr || io->submit == nullptr || io->poll == nullptr || io->cancel == nullptr)
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "create: a function of the host io is NULL");
            if (placement->n_files < 1 || placement->files == nullptr)
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "create: the placement lists no files");
            unsigned char probe[100];
            if (hyperburn_status s = io->read_at(io->ctx, 0, 1120, sizeof probe, probe))
                return hyperburn_fail(s, "create: reading 100 bytes at 1120 of file 0 failed");
            for (unsigned char b : probe) e->probe_sum += b;
            e->has_io = true;
            e->queue.open(*io, kReadLimit);
            e->reads = 1;
            e->read_bytes = sizeof probe;
            e->ram_pinned = placement->ram_expert_bytes;
            e->ram_pageable = placement->ram_pageable_bytes;
            if (placement->expert_tier != nullptr && placement->n_moe_layers > 0 && placement->n_experts > 0) {
                e->layer_tiers.assign(static_cast<size_t>(placement->n_moe_layers) * 3, 0);
                e->n_experts = placement->n_experts;
                e->uses.assign(static_cast<size_t>(placement->n_moe_layers) * placement->n_experts, 0);
                for (int32_t l = 0; l < placement->n_moe_layers; ++l)
                    for (int32_t x = 0; x < placement->n_experts; ++x) {
                        const uint8_t t = placement->expert_tier[static_cast<size_t>(l) * placement->n_experts + x];
                        if (t > HYPERBURN_TIER_FILE) return hyperburn_fail(HYPERBURN_ERR_INVALID, "create: tier %u outside 0..2", t);
                        e->layer_tiers[static_cast<size_t>(l) * 3 + t] += 1;
                        if (t == HYPERBURN_TIER_RAM) e->tier_ram += 1;
                    }
            }
        }
        *out = e.release();
        info->vocab = kVocab;
        info->n_layers = 1;
        info->d_model = 1;
        info->max_seq = max_seq;
        info->has_mtp = greedy ? 0 : 1;
        info->max_cols = kMaxCols;
        info->n_snapshot_slots = greedy ? 0 : kSlots;
        info->vram_bytes = static_cast<uint64_t>(max_seq) * sizeof(int32_t);
        info->slot_bytes = greedy ? 0 : sizeof(SavedSlot);
        info->state_format = greedy ? nullptr : kStateFormat;
        return HYPERBURN_OK;
    });
}

hyperburn_status toy_create(const char *, int32_t max_seq, const int32_t *, const hyperburn_placement *placement,
                          const hyperburn_host_io *io, hyperburn_engine **out, hyperburn_model_info *info) {
    return create_impl(false, max_seq, placement, io, out, info);
}

hyperburn_status toy_greedy_create(const char *, int32_t max_seq, const int32_t *,
                                 const hyperburn_placement *placement, const hyperburn_host_io *io,
                                 hyperburn_engine **out, hyperburn_model_info *info) {
    return create_impl(true, max_seq, placement, io, out, info);
}

void toy_destroy(hyperburn_engine *e) { delete e; }

hyperburn_status toy_prefill(hyperburn_engine *e, const int32_t *tokens, int32_t n, int32_t start,
                           const hyperburn_snap *snaps, int32_t n_snaps, int32_t *first, float *last_logits) {
    return hyperburn_guard([&] {
        if (e == nullptr || tokens == nullptr || first == nullptr || (n_snaps > 0 && snaps == nullptr))
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: NULL argument");
        if (n < 1 || n > e->max_seq) return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: n %d outside 1..%d", n, e->max_seq);
        if (start < 0 || start >= n) return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: start %d outside 0..%d", start, n - 1);
        if (start > 0)
            if (hyperburn_status s = check_state(e, "prefill")) return s;
        if (start > 0 && e->pending != 0)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: the previous round has not been committed (call commit)");
        if (start > 0 && static_cast<int32_t>(e->hist.size()) != start)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: start %d but the engine holds %zu tokens (restore a slot first)",
                                start, e->hist.size());
        if (start > 0 && !std::equal(tokens, tokens + start, e->kv.begin()))
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: tokens [0, %d) differ from the sequence the engine holds", start);
        for (int32_t i = 0; i < n; ++i)
            if (!token_ok(tokens[i])) return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: token %d at %d outside the vocabulary", tokens[i], i);
        if (e->greedy && n_snaps > 0) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "prefill: this engine has no snapshot slots");
        for (int32_t i = 0; i < n_snaps; ++i) {
            if (hyperburn_status s = check_slot(snaps[i].slot)) return s;
            if (snaps[i].pos <= start || snaps[i].pos >= n)
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: snapshot pos %d (slot %d) outside (%d, %d)",
                                    snaps[i].pos, snaps[i].slot, start, n);
            if (i > 0 && snaps[i].pos <= snaps[i - 1].pos)
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "prefill: snapshot pos %d (slot %d) is not after pos %d",
                                    snaps[i].pos, snaps[i].slot, snaps[i - 1].pos);
        }
        if (hyperburn_status s = read_rows(e, tokens + start, n - start)) return s;
        count_uses(e, tokens + start, n - start);
        if (start == 0) e->skew = 0;
        e->hist.resize(static_cast<size_t>(start));
        e->hist.insert(e->hist.end(), tokens + start, tokens + n);
        cut_kv(e, static_cast<size_t>(start));
        write_kv(e, tokens + start, n - start);
        e->held = n;
        e->stateless = false;
        e->pending = 0;
        e->restored = false;
        for (int32_t i = 0; i < n_snaps; ++i) take_snapshot(e, snaps[i].slot, static_cast<size_t>(snaps[i].pos));
        const int32_t next = pick_token(e, e->hist);
        read_ahead(e, next);
        *first = next;
        if (last_logits != nullptr) {
            toy_logits(e, e->hist, last_logits);
        }
        return HYPERBURN_OK;
    });
}

hyperburn_status toy_forward(hyperburn_engine *e, const int32_t *tokens, int32_t n, int32_t pos, int32_t *argmax) {
    return hyperburn_guard([&] {
        if (e == nullptr || tokens == nullptr || argmax == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: NULL argument");
        if (e->pending != 0)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: the previous round has not been committed (call commit)");
        if (hyperburn_status s = check_state(e, "forward")) return s;
        if (n < 1 || n > kMaxCols) return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: n %d outside 1..%d", n, kMaxCols);
        if (pos != static_cast<int32_t>(e->hist.size()))
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: pos %d is not the committed end %zu (restore a slot to go back)",
                                pos, e->hist.size());
        if (pos + n > e->max_seq) return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: pos %d + n %d exceeds max_seq %d", pos, n, e->max_seq);
        for (int32_t i = 0; i < n; ++i)
            if (!token_ok(tokens[i])) return hyperburn_fail(HYPERBURN_ERR_INVALID, "forward: token %d outside the vocabulary", tokens[i]);
        if (hyperburn_status s = read_rows(e, tokens, n)) return s;
        count_uses(e, tokens, n);
        cut_kv(e, e->hist.size());
        write_kv(e, tokens, n);
        for (int32_t i = 0; i < n; ++i) {
            e->hist.push_back(tokens[i]);
            argmax[i] = pick_token(e, e->hist);
        }
        e->held = pos + n;
        read_ahead(e, argmax[n - 1]);
        e->restored = false;
        return HYPERBURN_OK;
    });
}

hyperburn_status toy_round(hyperburn_engine *e, const hyperburn_round_in *in, hyperburn_round_out *out) {
    return hyperburn_guard([&] {
        if (e == nullptr || in == nullptr || out == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: NULL argument");
        if (e->greedy) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "round: this engine is greedy-only");
        if (e->pending != 0)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: the previous round has not been committed (call commit)");
        if (hyperburn_status s = check_state(e, "round")) return s;
        if (e->hist.empty()) return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: no prefill yet");
        if (e->restored)
            return hyperburn_fail(HYPERBURN_ERR_INVALID,
                                "round: the engine was just restored; call prefill (start = %zu) or forward first",
                                e->hist.size());
        if (in->kind < HYPERBURN_ROUND_MTP || in->kind > HYPERBURN_ROUND_LOOKUP_GATED)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: unknown kind %d", in->kind);
        if (in->k < 0 || in->k >= kMaxCols || in->k_mtp < 0 || in->k_mtp >= kMaxCols)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: k %d / k_mtp %d outside 0..%d", in->k, in->k_mtp, kMaxCols - 1);
        if (!token_ok(in->g)) return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: g %d outside the vocabulary", in->g);
        const bool uses_lookup = in->kind != HYPERBURN_ROUND_MTP;
        if (in->kind == HYPERBURN_ROUND_LOOKUP_GATED && (in->k <= 0 || in->k_mtp <= 0))
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: LOOKUP_GATED needs k > 0 and k_mtp > 0 (got k %d, k_mtp %d); use LOOKUP",
                                in->k, in->k_mtp);
        if (uses_lookup && in->k > 0) {
            if (in->lookup == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: lookup is NULL with k %d", in->k);
            for (int32_t i = 0; i < in->k; ++i)
                if (!token_ok(in->lookup[i])) return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: lookup token %d outside the vocabulary", in->lookup[i]);
        }

        std::vector<int32_t> h = e->hist;
        h.push_back(in->g);  // column 0 (position hist.size())

        // Draft: from lookup, or a chain from the MTP head.
        int32_t k = 0;
        int32_t gate_rejected = 0;
        std::vector<int32_t> drafts;
        std::vector<float> draft_p;
        int32_t made = 0;  // by the MTP head, with one that is dropped
        bool from_lookup = in->kind == HYPERBURN_ROUND_LOOKUP;
        if (in->kind == HYPERBURN_ROUND_LOOKUP_GATED) {
            if (mtp_token(e, h) == in->lookup[0]) {
                from_lookup = true;
            } else {
                gate_rejected = 1;
            }
        }
        if (from_lookup) {
            drafts.assign(in->lookup, in->lookup + in->k);
            draft_p.assign(drafts.size(), 0.0f);
        } else {
            std::vector<int32_t> c = h;
            float sure = 1.0f;
            while (made < in->k_mtp) {
                const int32_t d = mtp_token(e, c);
                const float p = mtp_p(c);
                ++made;
                sure *= p;
                if (sure < in->keep_above) break;
                drafts.push_back(d);
                draft_p.push_back(p);
                c.push_back(d);
            }
        }
        k = static_cast<int32_t>(drafts.size());
        if (static_cast<int64_t>(e->hist.size()) + k + 1 > e->max_seq)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "round: %zu tokens + %d columns exceed max_seq %d", e->hist.size(), k + 1, e->max_seq);

        out->k = k;
        out->gate_rejected = gate_rejected;
        std::memset(out->target, 0, sizeof out->target);
        std::memset(out->draft, 0, sizeof out->draft);
        out->draft[0] = in->g;
        std::memset(out->draft_p, 0, sizeof out->draft_p);
        for (int32_t i = 0; i < k; ++i) {
            out->draft[i + 1] = drafts[i];
            out->draft_p[i + 1] = draft_p[i];
        }
        // Verify: column i holds draft[i]; target[i] is the chosen token after it.
        for (int32_t i = 0; i <= k; ++i) {
            if (i > 0) h.push_back(out->draft[i]);
            out->target[i] = pick_token(e, h);
        }
        out->first_ms = 3.0f;  // the MTP fill pass runs on every round
        const int32_t chain = made > 1 ? made - 1 : 0;
        out->chain_ms = 2.0f * static_cast<float>(chain);
        out->verify_ms = 20.0f + static_cast<float>(k);

        cut_kv(e, e->hist.size());
        write_kv(e, out->draft, k + 1);
        e->hist = std::move(h);
        e->pending = k + 1;
        e->prof_ms[0] += out->first_ms;
        e->prof_ms[1] += out->chain_ms;
        e->prof_ms[2] += out->verify_ms;
        e->prof_n[0] += 1;
        e->prof_n[1] += chain;
        e->prof_n[2] += 1;
        return HYPERBURN_OK;
    });
}

hyperburn_status toy_commit(hyperburn_engine *e, int32_t n) {
    if (e == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "commit: NULL engine");
    if (e->greedy) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "commit: this engine is greedy-only");
    if (e->pending == 0) return hyperburn_fail(HYPERBURN_ERR_INVALID, "commit: no round to commit");
    if (n < 1 || n > e->pending) return hyperburn_fail(HYPERBURN_ERR_INVALID, "commit: %d outside 1..%d", n, e->pending);
    e->hist.resize(e->hist.size() - static_cast<size_t>(e->pending - n));
    e->held = static_cast<int32_t>(e->hist.size());
    e->pending = 0;
    return HYPERBURN_OK;
}

hyperburn_status toy_snapshot(hyperburn_engine *e, int32_t slot) {
    return hyperburn_guard([&] {
        if (e == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "snapshot: NULL engine");
        if (e->greedy) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "snapshot: this engine is greedy-only");
        if (hyperburn_status s = check_slot(slot)) return s;
        if (e->pending != 0) return hyperburn_fail(HYPERBURN_ERR_INVALID, "snapshot: the previous round has not been committed (call commit)");
        if (hyperburn_status s = check_state(e, "snapshot")) return s;
        take_snapshot(e, slot, e->hist.size());
        return HYPERBURN_OK;
    });
}

hyperburn_status toy_restore(hyperburn_engine *e, int32_t slot) {
    return hyperburn_guard([&] {
        if (e == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "restore: NULL engine");
        if (e->greedy) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "restore: this engine is greedy-only");
        if (hyperburn_status s = check_slot(slot)) return s;
        if (!e->slots[slot].used) return hyperburn_fail(HYPERBURN_ERR_INVALID, "restore: slot %d is empty", slot);
        const std::vector<int32_t> &pre = e->slots[slot].prefix;
        if (e->kv.size() < pre.size() || !std::equal(pre.begin(), pre.end(), e->kv.begin()))
            return hyperburn_fail(HYPERBURN_ERR_INVALID,
                                "restore: the KV cache no longer holds the %zu tokens of slot %d (prefill them again)",
                                pre.size(), slot);
        e->hist.resize(pre.size());
        int64_t sum = 0;
        for (size_t i = 0; i < pre.size(); ++i) {
            e->hist[i] = token_of(e->entries[i], i);
            sum += e->hist[i];
        }
        e->skew = static_cast<int32_t>(((sum - e->slots[slot].sum) % kVocab + kVocab) % kVocab);
        e->stateless = false;
        e->pending = 0;
        e->restored = true;
        return HYPERBURN_OK;
    });
}

hyperburn_status toy_drop_slot(hyperburn_engine *e, int32_t slot) {
    if (e == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "drop_slot: NULL engine");
    if (e->greedy) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "drop_slot: this engine is greedy-only");
    if (hyperburn_status s = check_slot(slot)) return s;
    e->slots[slot] = {};
    return HYPERBURN_OK;
}

hyperburn_status toy_profile(hyperburn_engine *e, float *ms, int32_t *count, int32_t n_kinds) {
    if (e == nullptr || ms == nullptr || count == nullptr || n_kinds < 0)
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "profile: bad argument");
    for (int32_t i = 0; i < n_kinds; ++i) {
        ms[i] = i < kProfileKinds ? e->prof_ms[i] : 0.0f;
        count[i] = i < kProfileKinds ? e->prof_n[i] : 0;
    }
    return HYPERBURN_OK;
}

hyperburn_status toy_expert_stats(hyperburn_engine *e, hyperburn_expert_stats *st) {
    if (e == nullptr || st == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "expert_stats: NULL argument");
    if (!e->has_io) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "expert_stats: the toy engine has no experts");
    std::memset(st->hits, 0, sizeof st->hits);
    std::memset(st->bytes_in, 0, sizeof st->bytes_in);
    st->hits[HYPERBURN_TIER_VRAM] = e->probe_sum;
    st->hits[HYPERBURN_TIER_RAM] = e->tier_ram;
    st->hits[HYPERBURN_TIER_FILE] = e->reads;
    st->bytes_in[HYPERBURN_TIER_VRAM] = e->row_sum;
    st->bytes_in[HYPERBURN_TIER_RAM] = e->rows_read;
    st->bytes_in[HYPERBURN_TIER_FILE] = e->read_bytes;
    st->stall_ms = 0.0;
    st->cpu_ms = 0.0;
    st->cpu_uses = 0;
    st->promoted = 0;
    st->lookahead_runs = 0;
    st->predicted = 0;
    st->predicted_used = 0;
    st->direct_reads = 0;
    st->file_waits = 0;
    st->file_wait_ms = 0;
    st->ram_pinned_bytes = e->ram_pinned;
    st->ram_pageable_bytes = e->ram_pageable;
    const int32_t have = static_cast<int32_t>(e->layer_tiers.size() / 3);
    const int32_t cap = st->layer_hits != nullptr ? st->n_layers : 0;
    for (int32_t i = 0; i < std::min(cap, have) * 3; ++i) st->layer_hits[i] = e->layer_tiers[static_cast<size_t>(i)];
    if (st->expert_uses != nullptr && st->n_experts == e->n_experts)
        std::copy_n(e->uses.begin(), static_cast<size_t>(std::min(std::max(st->n_layers, 0), have)) * e->n_experts, st->expert_uses);
    st->n_layers = have;
    st->n_experts = e->n_experts;
    return HYPERBURN_OK;
}

hyperburn_status toy_set_sampling(hyperburn_engine *e, const hyperburn_sampling *s) {
    if (e == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "set_sampling: NULL engine");
    const char *msg = nullptr;
    if (!hyperburn::sample::validate(s, &msg)) return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s", msg);
    if (hyperburn::sample::is_greedy(s)) {
        e->sampling_on = false;
        e->sampling = {};
    } else {
        e->sampling_on = true;
        e->sampling = *s;
    }
    return HYPERBURN_OK;
}

uint64_t kv_size(int32_t from, int32_t to) { return static_cast<uint64_t>(to - from) * sizeof(uint32_t); }

hyperburn_status check_part(const hyperburn_engine *e, int32_t from, int32_t to, const char *fn) {
    if (from >= 0 && from % 4 == 0 && from < to && to <= e->max_seq) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: positions [%d, %d) of %d, from a multiple of 4 on", fn, from, to,
                        e->max_seq);
}

hyperburn_status check_hands_out(const hyperburn_engine *e, const char *fn) {
    if (e == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: NULL engine", fn);
    if (e->greedy) return hyperburn_fail(HYPERBURN_ERR_UNSUPPORTED, "%s: this engine is greedy-only", fn);
    return HYPERBURN_OK;
}

hyperburn_status check_committed(const hyperburn_engine *e, const char *fn) {
    if (e->pending == 0) return HYPERBURN_OK;
    return hyperburn_fail(HYPERBURN_ERR_INVALID, "%s: the previous round has not been committed (call commit)", fn);
}

hyperburn_status toy_kv_bytes(hyperburn_engine *e, int32_t from, int32_t to, uint64_t *out) {
    if (hyperburn_status s = check_hands_out(e, "kv_bytes")) return s;
    if (out == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_bytes: NULL argument");
    if (hyperburn_status s = check_part(e, from, to, "kv_bytes")) return s;
    *out = kv_size(from, to);
    return HYPERBURN_OK;
}

hyperburn_status toy_kv_save(hyperburn_engine *e, int32_t from, int32_t to, void *dst, uint64_t bytes) {
    if (hyperburn_status s = check_hands_out(e, "kv_save")) return s;
    if (dst == nullptr) return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_save: NULL argument");
    if (hyperburn_status s = check_part(e, from, to, "kv_save")) return s;
    if (hyperburn_status s = check_committed(e, "kv_save")) return s;
    if (to > e->held)
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_save: up to %d, but the engine holds %d tokens", to, e->held);
    if (bytes != kv_size(from, to)) return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_save: wrong size");
    std::memcpy(dst, e->entries.data() + from, static_cast<size_t>(bytes));
    return HYPERBURN_OK;
}

hyperburn_status toy_kv_load(hyperburn_engine *e, const int32_t *tokens, int32_t n, const hyperburn_kv_part *parts,
                           int32_t n_parts) {
    return hyperburn_guard([&] {
        if (hyperburn_status s = check_hands_out(e, "kv_load")) return s;
        if (tokens == nullptr || parts == nullptr || n_parts < 1)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_load: no tokens or no parts");
        int32_t end = 0;
        for (const hyperburn_kv_part *p = parts; p != parts + n_parts; ++p) {
            if (hyperburn_status s = check_part(e, p->from, p->to, "kv_load")) return s;
            if (p->from > end || p->to <= end || (end == 0 && p->from != 0))
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_load: a part of [%d, %d) after %d positions", p->from,
                                    p->to, end);
            if (p->data == nullptr || p->bytes != kv_size(p->from, p->to))
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_load: the part of [%d, %d) has a wrong size", p->from,
                                    p->to);
            end = p->to;
        }
        if (end != n) return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_load: %d tokens, but parts up to %d", n, end);
        for (int32_t i = 0; i < n; ++i)
            if (!token_ok(tokens[i]))
                return hyperburn_fail(HYPERBURN_ERR_INVALID, "kv_load: token %d at %d outside the vocabulary", tokens[i],
                                    i);
        e->hist.clear();
        e->kv.assign(tokens, tokens + n);
        e->entries.assign(static_cast<size_t>(n), 0);
        for (const hyperburn_kv_part *p = parts; p != parts + n_parts; ++p)
            std::memcpy(e->entries.data() + p->from, p->data, static_cast<size_t>(p->bytes));
        e->held = n;
        e->slots.fill({});
        e->pending = 0;
        e->restored = false;
        e->stateless = true;
        return HYPERBURN_OK;
    });
}

hyperburn_status toy_slot_save(hyperburn_engine *e, int32_t slot, void *dst, uint64_t bytes) {
    if (hyperburn_status s = check_hands_out(e, "slot_save")) return s;
    if (hyperburn_status s = check_slot(slot)) return s;
    const ToySlot &from = e->slots[static_cast<size_t>(slot)];
    if (!from.used) return hyperburn_fail(HYPERBURN_ERR_INVALID, "slot_save: slot %d is empty", slot);
    if (dst == nullptr || bytes != sizeof(SavedSlot))
        return hyperburn_fail(HYPERBURN_ERR_INVALID, "slot_save: wrong size");
    const SavedSlot out{hyperburn::prefix_mark(from.prefix.data(), from.prefix.size()), from.sum};
    std::memcpy(dst, &out, sizeof out);
    return HYPERBURN_OK;
}

hyperburn_status toy_slot_load(hyperburn_engine *e, int32_t slot, int32_t pos, const void *src, uint64_t bytes) {
    return hyperburn_guard([&] {
        if (hyperburn_status s = check_hands_out(e, "slot_load")) return s;
        if (hyperburn_status s = check_slot(slot)) return s;
        if (hyperburn_status s = check_committed(e, "slot_load")) return s;
        if (src == nullptr || bytes != sizeof(SavedSlot))
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "slot_load: wrong size");
        if (pos < 1 || pos > e->held)
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "slot_load: position %d, but the engine holds %d tokens", pos,
                                e->held);
        SavedSlot in;
        std::memcpy(&in, src, sizeof in);
        if (!(in.mark == hyperburn::prefix_mark(e->kv.data(), static_cast<size_t>(pos))))
            return hyperburn_fail(HYPERBURN_ERR_INVALID, "slot_load: not the state after these %d tokens", pos);
        ToySlot &to = e->slots[static_cast<size_t>(slot)];
        to.prefix.assign(e->kv.begin(), e->kv.begin() + pos);
        to.sum = in.sum;
        to.used = true;
        return HYPERBURN_OK;
    });
}

const char *const kArchitectures[] = {"toy"};
const char *const kGreedyArchitectures[] = {"toy-greedy"};
const hyperburn_tunable kGreedyTunables[] = {{"cpu_threads", 0, 0, 16, 0, nullptr}};

}  // namespace

const hyperburn_engine_desc &hyperburn_toy_engine_desc() {
    static const hyperburn_engine_desc desc = {
        "toy",           "cpu",       kArchitectures, 1,
        0,               nullptr,     0,              toy_vram_bytes,
        toy_create,      toy_destroy, toy_prefill,    toy_forward,
        toy_round,       toy_commit,  toy_snapshot,   toy_restore,
        toy_drop_slot,   toy_profile, toy_expert_stats, nullptr,
        toy_set_sampling, toy_kv_bytes, toy_kv_save,  toy_kv_load,
        toy_slot_save,   toy_slot_load,
    };
    return desc;
}

// The toy engine as a greedy-only engine (has_mtp = 0, n_snapshot_slots = 0), for the runtime tests. It has a tunable
// of the kind `hyperburn tune` measures, which does nothing, for the tests of how a stored result is found.
const hyperburn_engine_desc &hyperburn_toy_greedy_engine_desc() {
    static const hyperburn_engine_desc desc = {
        "toy_greedy",    "cpu",       kGreedyArchitectures, 1,
        0,               kGreedyTunables, 1,          toy_vram_bytes,
        toy_greedy_create, toy_destroy, toy_prefill,  toy_forward,
        toy_round,       toy_commit,  toy_snapshot,   toy_restore,
        toy_drop_slot,   toy_profile, toy_expert_stats, nullptr,
        toy_set_sampling, toy_kv_bytes, toy_kv_save,  toy_kv_load,
        toy_slot_save,   toy_slot_load,
    };
    return desc;
}
