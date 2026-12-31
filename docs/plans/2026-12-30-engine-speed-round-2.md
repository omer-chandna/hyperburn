# Engine speed, round 2 — Plan

> **Status:** approved on 2026-12-30 and being built. Phase A is done: A1 to A5 are built, A6 is rejected, of A7 only the
> longer matches are built. Results, rejected ideas included: `docs/perf/2026-12-30-engine-speed-round-2.md`. Each task gets
> its detailed steps in a plan of its phase and is built with one implementer and one independent reviewer.

**Goal:** make Qwen4 35B-A3B faster in real use and close the open v1.0 speed goals, without changing a token of the
output. Then clean up.

**Done means:** every candidate below is kept or rejected with numbers, and a last profile shows no untried idea that is
worth 2 % or more.

## 1. Where it stands (2026-12-30, `UD-Q4_K_M`, `--ctx 32768`, untuned, best of 2, a desktop in normal use)

| | Today | v1.0 goal |
|---|---:|---:|
| Coding decode, greedy, thinking on | 63.6 tok/s (66.9 on 2026-12-29) | 75 |
| The same prompts through the server, greedy | 63.3 tok/s | - |
| The same with the model's default sampling (temperature 1.0, top-k 20, top-p 0.95), 3 seeds | 54.1 / 55.7 / 55.1 tok/s | - |
| First 6,144 tokens | 6.47 s | 6.0 s |
| 150 new tokens | 0.46 s | 0.5 s |
| 750 new tokens | 1.15 s | 1.0 s |
| Next turn after a reply of 1,500 tokens, its reasoning kept | 1.75 s (1,524 tokens read) | - |
| Next turn, its reasoning dropped by the client | 0.18 s (24 tokens read) | - |
| Decode at 256K against 32K (2026-12-29) | -21 % | -15 % at most |

What the numbers say:
- **A round takes 36.7 ms:** first draft 1.3, further drafts 1.5, verify 33.8, host 0.1. Only the verify pass matters.
- **A round makes 2.33 drafts and 57 % are right.** So about one column in every verify pass is computed in vain.
- **The expert cache in VRAM is 2.8 GiB** beside about 0.4 GiB of KV cache that a short conversation hardly uses.
- **2,440 of 10,496 experts were on the SSD,** because other programs held the RAM. The same 6K prompt took 5.46 s when
  more RAM was free.

## 2. Approaches

1. **Same output, real use first (chosen).** Reuse what was already computed, waste fewer drafts, use idle VRAM. No pinned
   hash changes. Some of it does not show in today's benchmark, so the benchmark grows first.
2. **New expert arithmetic first.** Sums over 32 values allow tensor cores for the experts. It changes the last bits of
   every logit and the logit distance has little room (0.3778 of 0.3886). Kept as the last step, behind a separate OK.
3. **More kernel tuning as before.** The last two passes took most of it. Only what a new profile points to is tried.

## 3. Rules

- Speculative output equals plain output token for token, greedy and sampled. Pinned hashes, the bound 0.3886 and the
  reference data stay as they are.
- A change is kept if it gains at least 2 % on its target, in runs that alternate old and new, and costs no other
  measurement more than 1 %. Rejected ideas are written down with their numbers.
- `qwen35` keeps its bits and speed. Nothing is written to disk during inference, with one exception that the user has to
  turn on: saved conversations (B4), and those never while a reply is made.
- One GPU job at a time, at least 1.5 GB of RAM left free, every allocation counted by the planner.
- One branch and one pull request per phase, conventional commits, CI green. Merging needs the author's OK.
- All gains below are estimates until measured.

## 4. Tasks

### Phase A: less waste in decoding and agent turns

**A1. Measure what users feel.** `hyperburn bench`: `--sampling` (the file's defaults, fixed seeds), a `session` suite (an
agent loop in which replies and tool calls go back into the prompt), two conversations in turn, and the time from request
to first token after a load. Report free RAM and VRAM with each run. A scratch recorder of routed experts and draft
probabilities feeds A4 and A6.
*Files:* `crates/hyperburn-cli/src/commands/bench.rs`, tests in `crates/hyperburn-cli/tests/cli.rs`.

**A2. Keep the state at the end of a reply.** Today a snapshot is only taken inside the prompt, so the next turn reads the
last reply again. Commit a finished generation up to its stop token, snapshot there, and let the prefix cache find it.
Used only if the next prompt starts with exactly these tokens; clients that rewrite the reply fall back to today's path.
*Expected:* about 1 ms saved per reply token that comes back; 1.75 s to about 0.2 s in the case above.
*Files:* `crates/hyperburn-runtime/src/{generate,prefix}.rs`, `crates/hyperburn-server/src/model.rs`.
*Tests:* restored equals fresh, stop token in the middle of a round, cancelled reply, changed reply, tool calls.

**A3. Draft with the same dice.** With sampling on, the target picks each token with noise fixed by seed, position and
token, while the draft layer still takes its most likely one. Give the draft the same noise, temperature, top-k and top-p.
Output for a seed does not change; more drafts are right.
*Expected:* part of the 13 % that sampling costs today, 4 to 10 % on sampled requests. None on greedy ones.
*Files:* `qwen4exp_cuda.cu` (`draft_pass`, `lm_head`). *Tests:* fixed seed with drafts equals plain, for all round kinds.

**A4. Stop drafting when unsure.** The policy picks a length from averages. The draft layer's own probability says for each
draft how likely it is right. Return it, stop a chain below a threshold learned from the measured times, go on longer
above it.
*Expected:* 4 to 8 % of decode. The limit with perfect foresight is about 15 to 20 %.
*Files:* `qwen4exp_cuda.cu`, `native/include/hyperburn/engine.h` (ABI 6), `crates/hyperburn-sys/src/engine.rs`,
`crates/hyperburn-runtime/src/learned.rs`, the toy engine.
*First step:* replay the recorded probabilities against the policy. Below 2 % in the replay, it is not built.

**A5. KV memory on demand.** Give the part of the KV cache that a conversation has not reached to the expert cache, and
take it back in steps as the conversation grows, as wide passes already borrow slots.
*Expected:* 3 to 4 % at 32K. Much more at `--ctx 262144` with a short conversation, where the KV cache takes about 3 GB.
It does not help a context that is really full.
*Files:* `qwen4exp_cuda.cu` (`carve_permanent`), `qwen4exp_experts.cuh`, `crates/hyperburn-plan/src/lib.rs`.
*Tests:* same logits while the cache grows, shrinks, is restored and is refused memory.

**A6. Better choice of cached experts.** Replay recorded routes against the current policy, alternatives (recency and
frequency mixed, a share per layer, the draft layer apart, other copy budgets) and perfect foresight. Build the best one if
the replay shows at least 2 points more hits in VRAM.
*Expected:* open, 0 to 5 %. On 2026-12-25 LRU and LFU were equal at 70 % and perfect foresight reached 84.5 %.
*Files:* `qwen4exp_experts.cuh`, `qwen4exp_serve.cuh`.

**A7. Lookup drafts for edits.** Longer matches, several candidates checked against the draft layer, and faster passes of
7 to 12 columns.
*Expected:* little on the benchmark (3 % of its rounds), 5 to 15 % where a reply repeats code from the prompt.
*Files:* `crates/hyperburn-runtime/src/lookup.rs`, `learned.rs`, `qwen4exp_fused.cuh`.

### Phase B: reading prompts

**B1. Read SSD experts ahead of the layer.** A long prompt uses nearly every expert of every layer. So the ones on the SSD can
be read one or two layers ahead without knowing the router's choice, into places of layers already done.
*Expected:* 0.4 to 0.8 s of the 6.47 s when RAM is short; more on `UD-Q6_K`. Nothing when all experts are in RAM.
*Files:* `qwen4exp_wide.cuh`, `qwen4exp_cuda.cu` (`take_routes`, `wide_experts`).

**B2. Follow-ups of 300 to 1,500 tokens.** Profile them again, then try what it points to: the number of blocks, the split
between link and CPU, the wait at the end of a layer.
*Expected:* 1.15 s to 1.0 s or slightly below, together with B1.
*Files:* `qwen4exp_wide.cuh`.

**B3. Long prompts: score the index for many columns at once.** Every column loads all pooled keys on its own. One load can
serve 8 or 16 columns, as in the matrix kernels.
*Expected:* up to 40 to 60 s of the 380 s at 256K, about 3 % at 32K.
*Files:* `qwen4exp_ops.cuh` (`k_idx_score`), `native/tools/qwen4exp_check/check_ops.cu`.

**B4. Switch between conversations.** There is one KV cache, so two agents in turn read everything but the shared start
again. Keep the KV entries of the last conversations and copy them back, exactly as they were. Two places for them:
- **RAM,** always on. The RAM is missing for experts, so it gets a fixed small budget, and none when experts would move to
  the SSD.
- **SSD, as a setting that is off by default** (decided by the author on 2026-12-31). It helps when the RAM is short, and a
  conversation can go on after a restart.

Rules for the SSD part:
- Off means that no file is ever made. The help text says that conversations are then stored on the drive, unencrypted, in
  a folder that other users of the PC cannot open.
- It writes when the engine changes to another conversation or unloads, never while a reply is made, and only what is new
  since the last time. About 180 MB for 10K tokens: 12 KB per token and 63 MiB of recurrent state.
- It has a size limit, drops the conversation used longest ago first, and leaves room on the drive. One command deletes all.
- A file is used only if model file, KV format, engine version, tokens and checksum all fit. Anything else, a cut-off file
  included, is ignored and the prompt is read as today. A full drive or a failed write never fails a request.

*Expected:* a switch of 10K tokens from about 7 to 10 s to about 0.1 s from RAM and 0.1 to 0.3 s from the SSD.
*Files:* `qwen4exp_state.cuh`, `engine.h`, `crates/hyperburn-runtime/src/prefix.rs`, the planner, the server's settings.
The design counts "no KV cache on disk" among its anti-goals (`docs/specs/2026-12-12-hyperburn-design.md`). That line and
the user documentation change in the same pull request, not before.
*Tests:* restored equals fresh from both places, after a restart, for all KV formats; off writes nothing; damaged, foreign
and cut-off files; full drive; the limit; two agents in turn.

**B5. Experts instead of KV entries at 256K.** The KV cache can already lie partly in RAM without changing the output, but
that was measured with the fp16 format only. Measure it with the default 8-bit format at `--ctx 262144`: by estimate it
frees 2 GB of VRAM for experts and takes 2.8 GB of pinned RAM. If it pays, load the blocks that the last selection used
early and check them against the real one, so that the output stays exact.
*Expected:* open. Measured first, built only if it reaches the 2 %. It comes from a look at HorizonKV, whose own way (blocks
chosen for several tokens at once) changes the output and is not taken over.
*Files:* the planner, `qwen4exp_cuda.cu`.

### Phase C: only if goals are still missed, and only with a separate OK

**C1. Experts with sums over 32 values,** on GPU (tensor cores) and CPU alike. Step one is a measurement without adopting it:
speed of the kernels and the logit distance. The result goes to the author. Adopting it means making Hyperburn's own
pinned hashes anew, once.
*Expected:* 0.4 to 0.8 s of a 6K prompt, and less CPU time for experts shared by several columns.

### Phase D: finish

**D1. Last profile and measurements.** All suites on `UD-Q4_K_M` and `UD-Q6_K`, against llama.cpp on the same day. New ideas worth
2 % or more go back into the list.

**D2. Clean-up.** Remove dead code and unused settings, split files that have grown too large (`qwen4exp_cuda.cu` has 3,338
lines), correct comments and documents, update `AGENT_MEMORY.md`, list merged branches for the author to delete. No
behavior changes; every pinned hash and benchmark is checked before and after.

## 5. Order

A1, A2, A3, A4, A5, A6, A7, B1, B2, B3, B4, B5, D1, (C1), D2. Tasks run one after the other: they share files and the GPU.

## 6. Can the goals be reached?

- **6K prompt in 6.0 s and 750 tokens in 1.0 s:** likely, with B1 and B2.
- **75 tok/s:** possible, not certain. It needs 12 to 18 % more; A4, A5 and A6 together give 7 to 17 % by estimate.
- **At most 15 % slower at 256K:** uncertain. A full context leaves little VRAM for experts, and A5 does not help there. A5
  also makes the 32K number better, which widens this gap on paper.

## 7. Already tried, not repeated

Drafts that stop at missing experts, drafts overlapping the verify pass, a persistent kernel, copying experts for the next
layer over the link before its router has run, more CPU threads for decoding, finer KV scales, other tile shapes, 16-byte
transfer kernels, a smaller VRAM reserve. Numbers: `docs/perf/2026-12-26-m6.md`.
