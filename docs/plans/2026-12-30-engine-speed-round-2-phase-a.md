# Engine speed round 2, phase A — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan
> task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Qwen4 35B-A3B decodes faster and answers follow-ups sooner in real use, with the same output.

**Architecture:** The benchmark first learns to measure what agents do. Then the runtime keeps the state at the end of a
reply, the draft layer draws with the target's noise and stops when it is unsure, and VRAM that the KV cache does not
need yet holds experts.

**Tech Stack:** Rust 2024 workspace; C++17 with AVX-512 / AVX2; CUDA 12.8 plugin.

**Spec:** `docs/plans/2026-12-30-engine-speed-round-2.md` (approved on 2026-12-30), extending
`docs/specs/2026-12-26-m6-speculation-kv-prefill-design.md`. Model facts: `docs/specs/2026-12-18-qwen4exp-facts.md`.

## Global Constraints

- Speculative output equals plain output token for token, greedy and sampled. Never edit pinned hashes, the logit bound
  (0.3886) or reference data.
- `qwen35` keeps its bits and speed: no change to its translation unit or to functions it uses in `native/cuda/`.
- A speed change is kept only if it gains at least 2 % on its target in runs that alternate old and new (at least 3 pairs), and
  costs no other suite more than 1 %. Otherwise it is taken out, and its numbers go into the report.
- Nothing is written to disk during inference. Every VRAM and pinned allocation is counted by `vram_bytes` or the planner.
- A GPU wait for the host gives up after 1 s; nothing may make a healthy wait longer than that.
- The static library builds and its tests pass on x86-64 Windows and Linux and on arm64 macOS.
- One GPU job at a time. Leave at least 1.5 GB of RAM free. Stop only processes you started, by id.
- Files are LF, 120 columns. Conventional commits, one concern each. No attribution to any tool or assistant. No personal
  paths and no email address in committed files. Stage files by name.
- Never commit `crates/*/tests/zz_*.rs` or `.superpowers/`. Never touch `crates/torsion-sys/tests/zz_pf_profile.rs`.
- Every task ends with `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`; for native code also clippy with `--features cuda`, `check_ops`, and the `qwen4exp_gpu` suites of
  `hyperburn-sys` and `hyperburn-server`.

## Review Focus

- A client drops the reasoning or rewrites the reply before its next turn: the older snapshot is found, output equals a fresh
  run (Task 2).
- The stop token lies in the middle of a round: what is kept ends right before it (Task 2).
- `top_k: 1`, `top_p: 0` or temperature 0: still greedy, with the draft layer's old path (Task 3).
- Every draft of a round is unsure: the round is a plain step, not a failure (Task 4).
- A conversation grows past a borrowed slot while a background copy fills it: no copy lands in the KV cache (Task 5).

---

### Task 1: Benchmarks for real agent use

**Files:**
- Move: `crates/hyperburn-cli/src/commands/bench.rs` to `crates/hyperburn-cli/src/commands/bench/mod.rs`
- Create: `crates/hyperburn-cli/src/commands/bench/session.rs`
- Modify: `crates/hyperburn-cli/src/commands/mod.rs` (`encode` takes template variables)
- Test: `#[cfg(test)]` in both bench files, on the toy engine

**Interfaces — produces:**
- `commands::encode(gguf, conversations, kwargs: &serde_json::Value)`; callers of today pass `&json!({})`.
- `hyperburn bench --sampling`: requests carry `Sampling` made from the file's `general.sampling.*` defaults with seed = the
  run's number, 1 to `reps`. A task's speed is all tokens after the first over all decode time of its runs. Runs are not
  compared with each other. Allowed with `coding` and `edit`; an error with the other suites, and for a file without defaults.
- `--suite edit`: the tasks `refactor` and `add comments` of the coding prompts with `enable_thinking: false`, 512 tokens.
- `--suite session`: `run_session_suite(engine, first: &[i32], deltas: &[Vec<i32>], n_reply: usize, reps: u32)`. One
  conversation of 4 turns: 6,144 tokens, then each turn's prompt is the last prompt, the reply's tokens and 150 new ones;
  replies of 400 tokens. Then two conversations in turn (A, B, A, B), 6,144 tokens each, the first 1,024 shared. Snapshot
  points as in `run_agent_suite`. JSON per turn: `name`, `prompt_tokens`, `cached_tokens`, `new_prompt_tokens`, `prompt_ms`,
  `prompt_ms_runs`, `decode_tps`; totals `followup_ms` (mean of turns 2 to 4) and `switch_ms` (mean of the second A and B).
- Every suite prints and writes `load_s` (engine creation), `free_ram_mib` and `free_vram_mib` (before it).

- [ ] Failing tests: `session_suite_counts_the_reply_as_new_prompt_today` (toy engine: turn 2 has
  `new_prompt_tokens == reply + delta + 4`, `cached_tokens == first - 4`), `sampling_runs_use_seeds_from_one`,
  `sampling_is_refused_for_the_agent_suite`, `edit_suite_has_two_tasks_without_thinking`.
- [ ] Implement; `hyperburn bench --help` names the new options.
- [ ] Run all suites once on `UD-Q4_K_M` and `coding --sampling --reps 3`. The numbers are the baseline of this plan: put them
  into the report as a table.
- [ ] Commits: `refactor(cli): give the bench suites files of their own`, `feat(cli): bench with sampling, edits and agent sessions`.

### Task 2: Keep the state at the end of a reply

**Files:**
- Modify: `crates/hyperburn-runtime/src/generate.rs`, `prefix.rs`; `crates/hyperburn-server/src/model.rs` if a reply does not come
  back as the same tokens
- Test: `crates/hyperburn-runtime/tests/{toy,prefix}.rs`, `crates/hyperburn-server/tests/qwen4exp_gpu.rs`

**Interfaces — produces:**
- `Reuse { restore, start, snaps, end: Option<usize> }`: the slot for the state at the end of the generation.
- `GenOutput { .., kept: Option<usize> }`: how many tokens of prompt + output the slot `end` holds; `None` if there was no
  snapshot. After `Stop` that is `prompt + tokens` (the stop token is not in it), after `Length` or `Cancelled` one less.
- `PrefixCache::committed(&mut self, ids: &[i32], reuse: &Reuse, out: &GenOutput)`.

**Rules:**
- The round that finds the stop token at `target[t]` commits `t + 1` columns; one that reaches `max_new` commits as many as it
  emits. What the caller sees does not change. `stops_on_stop_token` then asserts `fed == j`.
- The snapshot is taken with `Engine::snapshot` after the last tokens have been reported. If it fails, the reply stands: one
  line on stderr, `kept` is `None`, the slot counts as empty. No snapshot if no token was generated.
- The slot for `end`: an empty or no longer valid one; else the restored slot, if it was itself an `end` slot; else the least
  recently used one that is neither the restored slot nor one of this request's points. None left: no snapshot.
- 4 slots stay the default. `four_slots_serve_an_agent` must hold for clients that send replies back unchanged and for those
  that drop the reasoning.

- [ ] Failing tests on the toy engine: `a_reply_that_comes_back_is_not_read_again` (second prompt = first prompt + output + stop
  token + 5 more: `cached_tokens == first prompt + output`), `the_end_of_a_reply_equals_a_fresh_run` (stop token at every place
  of a round, `Length`, `Cancelled`), `a_changed_reply_falls_back`, `a_failed_end_snapshot_keeps_the_reply`.
- [ ] Implement.
- [ ] GPU test `replies_come_back_as_the_same_tokens`: through the server, a chat of 3 turns and a tool loop of 3 steps with
  `reasoning_content` sent back; the prompt tokens read anew are the new message and the template's tokens around it. If a
  reply comes back as other tokens, find out why and report it before building anything for it.
- [ ] Measure `session` (`followup_ms`), and the time from the last token to the end of the response.
- [ ] Commit: `perf(runtime): keep the state at the end of a reply`.

### Task 3: Drafts that follow the sampling settings

**Files:**
- Modify: `native/engines/qwen4exp/qwen4exp_cuda.cu` (`draft_pass`, `lm_head`)
- Test: `crates/hyperburn-sys/tests/qwen4exp_gpu.rs` (`qwen4exp_sampling_with_drafts_equals_plain_for_a_seed`)

**Rules:** with `sampling_on`, `draft_pass` chooses its token with `launch_sample_columns` over the `draft_rows(e)` logits at
the position of its input column, the same `pos` that `output_head` uses for the column with that input. Greedy requests take
today's path, bit for bit. The gate of a lookup round compares the sampled draft.

- [ ] Failing test: for 3 seeds at the file's defaults, 256 tokens each, the share of right first drafts is higher than with
  greedy drafts on the same tokens. Record today's shares first; they go into the report.
- [ ] Extend the seed test to all round kinds and k = 1, 3, 7: tokens equal plain `forward`.
- [ ] Implement. Time the sampler over 65,536 logits; if it takes more than 0.1 ms, try a cheaper exact form (top-k first, the
  rest over the survivors) and check it against `sample_cpu`.
- [ ] Measure `coding --sampling --reps 3` and `coding`, 3 alternating pairs.
- [ ] Commit: `perf(qwen4exp): draw drafts with the noise of the token they stand for`.

### Task 4: Stop drafting when unsure

**Files:**
- Modify: `native/include/hyperburn/engine.h` (ABI 6), `native/engines/qwen4exp/qwen4exp_cuda.cu`, `qwen4exp_ops.cuh`,
  `native/core/toy_engine.cpp`, `native/engines/qwen35/qwen35_cuda.cu` (fills the new fields, nothing else),
  `crates/hyperburn-sys/src/engine.rs`, `crates/hyperburn-runtime/src/{learned,policy,generate}.rs`

**Interfaces — produces:**
- `hyperburn_round_in.keep_above` (float, 0 = never stop): before each further draft and before the verify pass, the engine
  drops the last draft and ends the chain if the product of the probabilities so far is below it.
- `hyperburn_round_out.draft_p[16]`: the draft layer's probability of `draft[i]`, i >= 1; 0 for lookup drafts. Under sampling,
  that of the distribution the draft was drawn from. `RoundIn::keep_above: f32`, `RoundOut::draft_p: Vec<f32>`.
- An engine that ignores `keep_above` (qwen35, toy) stays correct: a round may always have fewer drafts than planned.

**Policy:** a further column pays if P(it counts) > (expected tokens per ms) x (ms of a further column). `Learned` computes that
threshold from its `Estimate`, and corrects the engine's probabilities by what it has seen: right drafts by probability in 8
classes, each starting at its middle, greedy and sampled apart.

- [ ] **Replay first, without changing the engine for good.** A scratch build prints `draft_p` and what was accepted for the
  six coding prompts and the `edit` suite. A scratch program replays today's policy and the new one with the measured times. If
  the new one gains less than 2 %, stop here and report: the task ends as rejected.
- [ ] Failing tests: `learned.rs` simulation with drafts whose probability tells the truth (gain over the best fixed length),
  tells nothing (no loss over 1 %), and is too high throughout (corrected within 200 rounds); `rounds_with_every_draft_unsure`
  on the toy engine.
- [ ] Implement engine, bindings, policy. GPU test: `keep_above` at 0, 0.3, 0.9 and 1.0 gives the plain tokens, and at 1.0
  rounds without drafts.
- [ ] Measure `coding`, `coding --sampling`, `edit`, 3 alternating pairs each; `qwen35` speed once before and after.
- [ ] Commits: `feat(engine): report how sure a draft is (ABI 6)`, `perf(runtime): stop drafting when a draft is unsure`.

### Task 5: Experts in KV memory that is not used yet

**Files:**
- Modify: `native/engines/qwen4exp/qwen4exp_experts.cuh` (slots by address instead of offset), `qwen4exp_cuda.cu`,
  `qwen4exp_serve.cuh`, `qwen4exp_wide.cuh`
- Test: `crates/hyperburn-sys/tests/qwen4exp_gpu.rs`

**Design:** the KV arrays of a layer (`kc`/`vc`, `kq`/`vq`, `vq4`) are indexed by position, so everything behind the longest
sequence is free. Each array takes as many slots as fit, packed from its far end. A slot knows the first position whose
entries it covers (`slot_from`); `ExpertManager::slot_usable` is false for a slot with `slot_from < kv_limit`.
- `kv_limit` is the number of positions the KV cache must keep: before a pass or a draft writes position p, `reserve_kv(p + 1)`
  raises it in steps of 256, empties the slots it reaches and waits for copies under way into them.
- It falls when a prefill rewrites the sequence, to what that prefill needs. `seq_tokens` is cut to `kv_limit` whenever a slot
  behind it is filled, so `restore` never trusts overwritten entries.
- Not with `kv_vram_mib` (tiered) and not when all experts are in VRAM. `vram_bytes` does not change: no new memory.

- [ ] Failing GPU tests, for `fp16`, `kv8`, `k8v4`: `kv_memory_lent_to_experts_changes_no_bit` (logits of 6,000 tokens and 512
  decoded ones equal an engine without lending, while slots are given back), `a_restore_after_lending_equals_a_fresh_prefill`,
  `a_copy_under_way_never_lands_in_the_kv_cache` (`promote_max` 256, decoding across a slot's first position), filling `max_seq`
  exactly. A create-only test hook tunable `lend_kv` (0 or 1, default 1) switches it.
- [ ] Implement.
- [ ] Measure `coding`, `agent`, `session` at 32K and `coding` at `--ctx 262144`, `lend_kv` 0 against 1, 3 alternating pairs. Report
  the slots gained.
- [ ] Commits: `refactor(qwen4exp): address expert slots by pointer`, `perf(qwen4exp): keep experts in KV memory not used yet`.

### Task 6: Which experts to keep in VRAM

**Files:**
- Modify (only if the replay says so): `native/engines/qwen4exp/qwen4exp_experts.cuh`, `qwen4exp_serve.cuh`, `qwen4exp_wide.cuh`

- [ ] A scratch build records, for each pass, its layer, columns and chosen experts, over `coding`, `edit` and `session`.
- [ ] A scratch program replays them with the slots and copy budget of today: today's policy (it must come within 1 point of
  the hit rate the engine reports), LRU, frequency with other ageing (`lfu_age` 1,024 to 65,536), frequency and recency mixed,
  a fixed share per layer, the draft layer's experts apart, margins 1 to 8, copy budgets 64 to 512, and perfect foresight.
- [ ] If the best one that needs no foresight finds at least 2 points more in VRAM, build it with its tests and measure `coding`
  and `session`, 3 alternating pairs. If not, report the table: the task ends as rejected.
- [ ] Commit: `perf(qwen4exp): <what was built>`.

### Task 7: Drafts for repeated code

**Files:**
- Modify: `crates/hyperburn-runtime/src/lookup.rs`, `learned.rs`, `policy.rs`; `native/engines/qwen4exp/qwen4exp_hybrid.cuh`,
  `qwen4exp_fused.cuh`, `qwen4exp_cuda.cu` for wider fused passes

**Interfaces — produces:** `lookup_long(h: &[i32], n_min: usize, n_max: usize) -> Option<(usize, usize)>` for the learned policy,
with matches up to 32 tokens; `lookup` stays as it is for `qwen35`.

- [ ] **Replay first:** on the token sequences of `edit`, `coding` and `session`, compare today's lookup with longer matches, with
  a class for matches of 8 and more, and with the candidate that agrees with the first draft, by accepted tokens per round.
  Less than 2 % on `edit`: rejected.
- [ ] Failing tests: `the_longest_match_wins_over_the_latest`, a history of 260,000 tokens is searched in under 0.2 ms.
- [ ] Implement what the replay chose.
- [ ] Then time passes of 7 to 12 columns with the fused kernels extended to 12 (`check_ops` for every width and format). Keep it
  only if `edit` gains 2 % and `coding` loses nothing.
- [ ] Commits: `perf(runtime): follow longer matches`, `perf(qwen4exp): fused passes of up to 12 columns`.

### After Task 7

Whole-branch review, all GPU suites on `UD-Q4_K_M` and the smoke tests on `UD-Q6_K`, results in
`docs/perf/2026-12-30-engine-speed-round-2.md` with every rejected idea, then a pull request with the GPU results. Phase B gets
its own plan from the profile taken then.
