#ifndef HYPERBURN_ENGINE_H
#define HYPERBURN_ENGINE_H

#include <stdint.h>

/* The hyperburn_cuda plugin is compiled with HYPERBURN_BUILDING_PLUGIN and exports the functions marked
 * HYPERBURN_PLUGIN_EXPORT; everywhere else the macro is empty. */
#ifndef HYPERBURN_PLUGIN_EXPORT
#if defined(HYPERBURN_BUILDING_PLUGIN) && defined(_WIN32)
#define HYPERBURN_PLUGIN_EXPORT __declspec(dllexport)
#elif defined(HYPERBURN_BUILDING_PLUGIN)
#define HYPERBURN_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define HYPERBURN_PLUGIN_EXPORT
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HYPERBURN_ABI_VERSION 7u

/* ABI version of the native library; the host refuses to run on a mismatch. */
uint32_t hyperburn_abi_version(void);

/* Version of the native library (the version CMake received as HYPERBURN_VERSION). */
const char *hyperburn_native_version(void);

typedef enum {
    HYPERBURN_OK = 0,
    HYPERBURN_ERR_INVALID,
    HYPERBURN_ERR_OOM,
    HYPERBURN_ERR_DEVICE,
    HYPERBURN_ERR_IO,
    HYPERBURN_ERR_UNSUPPORTED
} hyperburn_status;

/* Message for the last failed call on this thread; valid until the next call into the library.
 * The plugin exports its own copy, covering calls into the plugin. */
HYPERBURN_PLUGIN_EXPORT const char *hyperburn_last_error(void);

typedef struct {
    const char *name;
    int32_t kind; /* 0 int, 1 bool, 2 enum */
    int32_t min, max, def;
    const char *const *enum_names; /* kind 2 only: max + 1 names */
} hyperburn_tunable;

/* What create tells about the model. The caller passes it zeroed.
 * slot_bytes and state_format are for an engine that hands out a conversation's state (kv_save, slot_save) and keep
 * their zeros otherwise. slot_bytes: what slot_save writes. state_format: names all that the saved bytes depend on
 * besides the model's weights: the engine, the version of its format, the kind of its KV cache, the model's shape. What
 * one engine has saved, another one takes back if its state_format is the same and its weights are. The string is valid
 * until the engine is destroyed. */
typedef struct {
    int32_t vocab, n_layers, d_model, max_seq, has_mtp, max_cols, n_snapshot_slots;
    uint64_t vram_bytes;
    uint64_t slot_bytes;
    const char *state_format;
} hyperburn_model_info;

/* Token sampling settings for set_sampling (temperature == 0, top_p == 0 or top_k == 1 is greedy). */
typedef struct {
    float temperature, top_p;
    int32_t top_k;
    uint64_t seed;
} hyperburn_sampling;

/* Take a snapshot of the sequence prefix [0, pos) into `slot`. */
typedef struct {
    int32_t pos, slot;
} hyperburn_snap;

/* What attention keeps for the positions [from, to) of a sequence, as kv_save wrote it. */
typedef struct {
    int32_t from, to;
    const void *data;
    uint64_t bytes;
} hyperburn_kv_part;

enum { HYPERBURN_ROUND_MTP = 0, HYPERBURN_ROUND_LOOKUP = 1, HYPERBURN_ROUND_LOOKUP_GATED = 2 };

/* Threads: engines have no thread affinity. Every entry point may be called from any thread, one
 * thread at a time per engine instance. Descriptor functions (vram_bytes, create) may be called
 * from any thread. A CUDA engine must make its device current at the start of each call.
 * An engine type may limit how many instances live at once: qwen35 allows one live instance per
 * process at a time (it captures CUDA graphs in global capture mode, which another instance's CUDA
 * calls would break), and so does qwen4exp, so destroy one before creating the next. */

/* One speculative round. It runs at the committed end of the sequence (there is no pos: going
 * back means restore).
 *   g       the last token chosen, not yet fed to the engine (column 0).
 *   kind    where the drafts come from:
 *             MTP           k_mtp drafts from the engine's own MTP head (k is ignored);
 *             LOOKUP        k drafts taken from `lookup` (k_mtp is ignored);
 *             LOOKUP_GATED  requires k > 0 and k_mtp > 0 (else HYPERBURN_ERR_INVALID; send LOOKUP).
 *                           The MTP head proposes the first draft; if it equals lookup[0] the
 *                           k lookup drafts are used, otherwise the round falls back to k_mtp
 *                           MTP drafts and sets gate_rejected.
 *   lookup  k tokens (NULL when unused).
 *   keep_above  stops the MTP head when it is unsure (0 = never): as soon as the product of the
 *           probabilities (draft_p) of the round's MTP drafts is below it, the last of them is
 *           dropped and no more are made, down to a round without drafts. The gate still sees the
 *           first one. Lookup drafts are always used. An engine may ignore it.
 * Each draft count is 0..15, so a round has at most 16 columns. */
typedef struct {
    int32_t g, kind, k, k_mtp;
    const int32_t *lookup;
    float keep_above;
} hyperburn_round_in;

/* k is the number of drafts used: of the MTP head's there may be fewer than asked for. first_ms is the
 * time of the MTP fill / first-draft pass, reported on every round kind; chain_ms includes a draft that
 * keep_above dropped. gate_rejected is set only by a gate that ran. target[i] is the argmax of
 * column i (0..k); draft[i] is the token fed at column i (draft[0] = g). draft_p[i], i >= 1, is the
 * probability the MTP head gave draft[i], with sampling that in the distribution the draft was drawn
 * from; 0 for lookup drafts, and from an engine that does not tell. */
typedef struct {
    int32_t k, gate_rejected;
    int32_t target[16], draft[16];
    float draft_p[16];
    float first_ms, chain_ms, verify_ms;
} hyperburn_round_out;

typedef struct hyperburn_engine hyperburn_engine;

/* A request of hyperburn_host_io.submit that has ended. */
typedef struct {
    uint64_t tag;
    hyperburn_status status;
} hyperburn_read_done;

/* Host reads: how an engine reads the parts of the model files it leaves on disk (an expert the RAM
 * budget cannot hold, a large embedding table). The host provides it to create(), with every function
 * set. All of them are thread-safe: the engine may call them from several threads at once, and
 * read_at also while requests of the queue are under way. None of them unwinds or throws across the
 * boundary.
 *   read_at   synchronous read of exactly `len` bytes at `offset` of file `file` (0 = the first
 *             shard, 1 = the second, ...) into `dst`. Any offset and length are accepted (they need
 *             not be sector aligned); a read that reaches past the end of the file fails with
 *             HYPERBURN_ERR_IO and `dst` is then unspecified.
 * The queue, for many reads at once. Its requests run in any order, several at a time, whether or not
 * the engine polls. One queue belongs to one `ctx`: every poll sees the completions of all of its
 * requests, which the engine tells apart by `tag`, a number of its choice.
 *   submit    accepts a read as read_at would do it, and returns without waiting for any I/O;
 *             requests the host cannot start yet wait in the queue. HYPERBURN_OK: accepted, and exactly
 *             one completion with this tag will come. Any other status: refused (HYPERBURN_ERR_INVALID
 *             for a file that does not exist), none will come and `dst` is not used. A range that
 *             reaches past the end of the file is accepted and completes with HYPERBURN_ERR_IO.
 *             `dst` belongs to the host from the call on, until poll has returned the completion or a
 *             later cancel has returned: until then the engine neither reads, writes nor frees it.
 *   poll      writes up to `cap` completions to `done` and their number to `n`. A completion with
 *             HYPERBURN_OK means that all `len` bytes are in `dst`; the only other status is
 *             HYPERBURN_ERR_IO, and `dst` is then unspecified. If there is none yet, it waits up to
 *             `wait_ms` for the first, but never when no request is outstanding; 0 does not wait. If
 *             poll itself fails, `n` is 0 and completions may be lost: the engine then cancels.
 *   cancel    ends every request accepted before the call, read or not. When it returns, the host
 *             writes to none of their `dst` any more, now or later, and their completions (those not
 *             polled yet) are ready: a poll with wait_ms 0 returns them, the requests that were not
 *             read with HYPERBURN_ERR_IO. It may wait for reads the system has already started. The
 *             queue can be used again afterwards. destroy() must not return, nor free any `dst`,
 *             before the requests under way have ended.
 * Lifetime: create() copies this struct; `ctx` and the functions must stay valid until the engine is
 * destroyed (the host keeps them alive for exactly that long). */
typedef struct {
    void *ctx;
    hyperburn_status (*read_at)(void *ctx, int32_t file, uint64_t offset, uint64_t len, void *dst);
    hyperburn_status (*submit)(void *ctx, int32_t file, uint64_t offset, uint64_t len, void *dst, uint64_t tag);
    hyperburn_status (*poll)(void *ctx, int32_t wait_ms, hyperburn_read_done *done, int32_t cap, int32_t *n);
    void (*cancel)(void *ctx);
} hyperburn_host_io;

enum { HYPERBURN_TIER_VRAM = 0, HYPERBURN_TIER_RAM = 1, HYPERBURN_TIER_FILE = 2 };

/* Where the experts of an engine live. Engines without experts ignore it.
 * RAM tier: ram_expert_bytes is its pinned part only, ram_pageable_bytes its part in ordinary memory. Their sum bounds
 * the tier; a host that leaves the second at 0 gets a tier of pinned memory alone. The experts that start in RAM must
 * fit the sum. They take the pinned part first, in the order expert 0 of every layer, expert 1 of every layer, ..., and
 * the ordinary part from the first one that no longer fits. The engine may allocate less, if RAM has become short since
 * the placement was made or an allocation is refused: the last experts of that order then start in the file tier, and
 * hyperburn_expert_stats tells the sizes allocated.
 * Lifetime: valid for the duration of vram_bytes() / create() only; an engine copies what it keeps.
 * (The Rust host keeps the backing arrays alive until the engine is destroyed anyway.) */
typedef struct {
    uint64_t vram_expert_bytes; /* VRAM for the expert slot cache; 0 = engine without experts */
    uint64_t ram_expert_bytes;  /* pinned RAM the engine may allocate for the RAM tier */
    uint64_t ram_pageable_bytes; /* ordinary RAM it may allocate for the RAM tier in addition */
    const uint8_t *expert_tier; /* [n_moe_layers * n_experts] starting tier (VRAM = preload), or NULL */
    int32_t n_moe_layers, n_experts;
    const char *const *files; /* UTF-8 paths of every shard, files[0] = the gguf passed to create */
    int32_t n_files;
} hyperburn_placement;

/* Expert traffic since create. Per-layer detail: the caller sets `n_layers` to the capacity (in
 * layers) of `layer_hits` and `expert_uses` (NULL = no detail) and `n_experts` to the experts per layer
 * of `expert_uses`. The engine always sets both to its real counts and fills min(capacity, count) layers
 * of the arrays that are not NULL; expert_uses only if `n_experts` was its real count.
 * A pass of any call (prefill, forward, round) may run a second time if experts took too long to come. The counts of
 * uses (hits, layer_hits, cpu_uses, expert_uses) are then those of the second time alone; all others are of what was
 * really done. */
typedef struct {
    /* By the tier the expert was found in (HYPERBURN_TIER_*), wherever it was then computed. hits counts uses, one per
     * column and chosen expert. bytes_in[RAM] was copied to VRAM, bytes_in[FILE] was read from the files. */
    uint64_t hits[3], bytes_in[3];
    /* Time the GPU's compute stream stood still for experts: waiting for their copies, for the host to find, read or
     * schedule them, or for the CPU to compute them. Passes that read prompts count only the first wait of each block
     * of columns: until the copies already under way have ended or, if there are none, until the host and the CPU are
     * done. What a block waits after that, for the CPU's results above all, is left out. */
    double stall_ms;
    double cpu_ms;     /* time the CPU spent computing experts, file reads excluded */
    uint64_t cpu_uses; /* uses computed on the CPU, a part of the sum of hits */
    uint64_t promoted; /* experts copied to VRAM in the background, for later tokens */
    /* The experts that passes of few columns, as decoding runs them, read from the files, counted when their read
     * starts. Passes that read prompts predict nothing and are left out, or they would hide how good predictions are. A
     * read that fails while its layer waits for it is repeated, which is not counted again. An expert under way when
     * its layer is served was found in the files, as hits counts it, although its read had begun. */
    uint64_t lookahead_runs; /* layers in which the GPU predicted the experts of later ones */
    uint64_t predicted;      /* experts read because they were predicted for a layer */
    uint64_t predicted_used; /* of those, chosen by that layer. predicted_used / predicted is how often a predicted
                              * read was right, predicted_used / (predicted_used + direct_reads) the share of the
                              * experts needed from the files that was predicted. */
    uint64_t direct_reads;   /* experts read because a layer had chosen them: not in VRAM, in RAM or under way */
    uint64_t file_waits;     /* experts, predicted or not, that the host still waited for after it had computed all
                              * others of their layer */
    double file_wait_ms;     /* the time it waited for them */
    /* The RAM tier as allocated, at most what the placement allowed: pinned and ordinary memory. */
    uint64_t ram_pinned_bytes, ram_pageable_bytes;
    int32_t n_layers, n_experts;
    uint64_t *layer_hits;  /* [n_layers * 3] */
    uint64_t *expert_uses; /* [n_layers * n_experts] how many passes used the expert, each counted once however many of
                            * its columns chose the expert: what it costs to have it in the wrong place */
} hyperburn_expert_stats;

typedef struct hyperburn_engine_desc {
    const char *name;
    const char *backend;
    const char *const *architectures;
    int32_t n_architectures;
    int32_t min_compute;
    const hyperburn_tunable *tunables;
    int32_t n_tunables;
    /* gguf: the model file's path in UTF-8, on every platform (on Windows an engine opens it as a
     * wide path, never through the ANSI code page).
     * tunables: one value per entry of `tunables` above, or NULL for the defaults.
     * placement, io: NULL for engines without experts (qwen35, toy) and for a plain load. vram_bytes
     * reports the VRAM the engine needs besides placement->vram_expert_bytes.
     * An engine that makes no drafts itself reports has_mtp = 0. It may still verify the caller's: then
     * round takes LOOKUP and refuses the other kinds. If it cannot, round and commit return
     * HYPERBURN_ERR_UNSUPPORTED. An engine that reports n_snapshot_slots = 0 returns that from snapshot,
     * restore and drop_slot. Every engine decodes with forward. */
    hyperburn_status (*vram_bytes)(const char *gguf, int32_t max_seq, const int32_t *tunables,
                                 const hyperburn_placement *placement, uint64_t *out);
    hyperburn_status (*create)(const char *gguf, int32_t max_seq, const int32_t *tunables,
                             const hyperburn_placement *placement, const hyperburn_host_io *io,
                             hyperburn_engine **out, hyperburn_model_info *info);
    void (*destroy)(hyperburn_engine *);
    /* tokens[0, n) is the WHOLE sequence; the engine computes columns [start, n).
     * start == 0 resets the engine. start > 0: the caller has just restored a slot holding
     * [0, start), and tokens[0, start) must equal the sequence the engine holds, with no round
     * pending (else HYPERBURN_ERR_INVALID). Snapshot positions lie strictly inside (start, n) and strictly
     * increase (else HYPERBURN_ERR_INVALID); each is taken inside the pass when the pass reaches pos.
     * A snapshot at n is a snapshot() call after prefill. `first` is the argmax after the last
     * column. last_logits (vocab floats) may be NULL. */
    hyperburn_status (*prefill)(hyperburn_engine *, const int32_t *tokens, int32_t n, int32_t start,
                              const hyperburn_snap *snaps, int32_t n_snaps, int32_t *first,
                              float *last_logits);
    /* Runs n columns at pos..pos+n and writes the argmax of each. Plain greedy, reference only.
     * pos must equal the committed end, else HYPERBURN_ERR_INVALID (the message names both
     * positions); going back means restore. */
    hyperburn_status (*forward)(hyperburn_engine *, const int32_t *tokens, int32_t n, int32_t pos,
                              int32_t *argmax);
    hyperburn_status (*round)(hyperburn_engine *, const hyperburn_round_in *, hyperburn_round_out *);
    /* After a round, the caller counts accepted columns and calls commit(n) before the next round or
     * forward: n = accepted drafts + 1, or fewer, but at least 1, to keep only the first n columns, as
     * at the end of a reply. */
    hyperburn_status (*commit)(hyperburn_engine *, int32_t n_accepted);
    hyperburn_status (*snapshot)(hyperburn_engine *, int32_t slot);
    /* Brings back the state a slot saved, at the slot's position. The next pass must be prefill
     * (start = that position) or forward; a round before either is HYPERBURN_ERR_INVALID, since an
     * engine may need a target pass to rebuild its draft state.
     * A slot need not hold the attention KV cache, so restore fails with HYPERBURN_ERR_INVALID once
     * the KV cache no longer holds the slot's prefix: a later pass (prefill, forward or round) that
     * began before the prefix's end wrote other tokens there or stopped short of it. An engine may
     * count only the committed columns of a round. Passes that begin at or after the prefix's end
     * leave the slot restorable. */
    hyperburn_status (*restore)(hyperburn_engine *, int32_t slot);
    hyperburn_status (*drop_slot)(hyperburn_engine *, int32_t slot);
    /* Fills ms_by_kind / count_by_kind for the first n_kinds kinds (unused kinds read 0). */
    hyperburn_status (*profile)(hyperburn_engine *, float *ms_by_kind, int32_t *count_by_kind,
                              int32_t n_kinds);
    /* Expert statistics. May be NULL, which the host treats as HYPERBURN_ERR_UNSUPPORTED; an engine
     * without experts may also return HYPERBURN_ERR_UNSUPPORTED. */
    hyperburn_status (*expert_stats)(hyperburn_engine *, hyperburn_expert_stats *);
    /* Makes of a live engine what create would have made with these tunables (one value per entry
     * of `tunables`, or NULL for the defaults), without loading the model again: the engine holds no
     * sequence, and its expert caches hold what they held after create, whatever has run since. So
     * measurements that each start with it do not depend on their order. The statistics go on
     * counting.
     * Changes nothing, and keeps the sequence, if it fails with HYPERBURN_ERR_INVALID (the engine is
     * NULL or a value is out of range) or HYPERBURN_ERR_UNSUPPORTED (a tunable that changes can only be
     * set by create; the message names it). May be NULL, which the host treats as the latter.
     * After any other failure the engine holds no sequence, has no read of the host's queue under
     * way, and runs with the old tunables or the new ones. Experts may be missing from its caches:
     * what it computes is right, but slower. It can be used, asked again or destroyed. */
    hyperburn_status (*set_tunables)(hyperburn_engine *, const int32_t *tunables);
    /* Sets how prefill, forward and round choose each output token from a column's logits; NULL
     * restores greedy decoding (the default after create). temperature == 0, top_p == 0 or
     * top_k == 1 is greedy. Rejects NaN, negative temperature, top_p outside [0, 1] or negative
     * top_k with HYPERBURN_ERR_INVALID without changing the active setting. */
    hyperburn_status (*set_sampling)(hyperburn_engine *, const hyperburn_sampling *);
    /* A conversation's state as bytes in the caller's memory, and back: what attention keeps, in parts by position, and
     * snapshot slots, which have all the rest. An engine without this has NULL here, which the host treats as
     * HYPERBURN_ERR_UNSUPPORTED, or returns that. kv_save and slot_load refuse while a round waits for its commit;
     * kv_load ends it. What is refused with HYPERBURN_ERR_INVALID has changed nothing.
     *
     * Sizes and positions are checked, contents are not: bytes that are damaged, or parts that belong to other tokens,
     * load without an error and give wrong output. Whoever keeps them outside of memory must check them.
     *
     * After a device error in kv_save, slot_save or slot_load the engine has no recurrent state, as after kv_load: it
     * refuses forward, round and snapshot until a restore or a prefill from 0. It keeps its tokens, what attention
     * keeps of them, and its slots, also the one that slot_load was to fill. `dst` is unspecified. If the device did
     * not end its work or is lost, every later call that needs it fails too.
     *
     * Parts. A part begins at a multiple of 4, since an engine may keep something for blocks of 4 positions, and ends
     * anywhere. What it keeps for a block is in the part that holds the whole block. So if a part ends inside a block,
     * the next one, saved when the sequence has grown, begins again at that block: at the end rounded down to a
     * multiple of 4. The last block of the last part may stay incomplete. What the engine keeps for it is then made by
     * the pass that completes it, after a restore, for which the slot has what is needed. */
    /* Bytes of what attention keeps for positions [from, to). `from` is a multiple of 4. */
    hyperburn_status (*kv_bytes)(hyperburn_engine *, int32_t from, int32_t to, uint64_t *out);
    /* Copies it to `dst`; bytes: as kv_bytes says. The engine must hold [0, to): the committed sequence or, after a
     * restore, what restore would still find. */
    hyperburn_status (*kv_save)(hyperburn_engine *, int32_t from, int32_t to, void *dst, uint64_t bytes);
    /* Makes [0, n) of `tokens` the engine's sequence, from parts that kv_save made of the same tokens, in order and
     * without gaps: the first begins at 0, each of the others at or before the end of the one before and ends after it,
     * the last ends at n. Where two overlap, the later one counts. Every slot is dropped. The engine has no recurrent
     * state after it: slot_load and restore come next, or a prefill from 0. Until then it refuses forward, round and
     * snapshot. If it fails with anything but HYPERBURN_ERR_INVALID or HYPERBURN_ERR_UNSUPPORTED, the engine holds no
     * sequence. */
    hyperburn_status (*kv_load)(hyperburn_engine *, const int32_t *tokens, int32_t n, const hyperburn_kv_part *parts,
                              int32_t n_parts);
    /* A snapshot slot as bytes; bytes: slot_bytes of hyperburn_model_info. */
    hyperburn_status (*slot_save)(hyperburn_engine *, int32_t slot, void *dst, uint64_t bytes);
    /* And back into a slot, whichever: the state after [0, pos), which the engine must hold (as for kv_save). Bytes
     * that slot_save made of another prefix are refused with HYPERBURN_ERR_INVALID. The sequence stays as it is. */
    hyperburn_status (*slot_load)(hyperburn_engine *, int32_t slot, int32_t pos, const void *src, uint64_t bytes);
} hyperburn_engine_desc;

/* Engines built into the static library: the CPU toy engine. */
const hyperburn_engine_desc *hyperburn_builtin_engines(int32_t *n);
/* Exported by the hyperburn_cuda plugin. */
HYPERBURN_PLUGIN_EXPORT const hyperburn_engine_desc *hyperburn_plugin_engines(int32_t *n);

#ifdef __cplusplus
}
#endif

#endif /* HYPERBURN_ENGINE_H */
