# Engine speed, round 2 — Handoff (2027-01-02)

For the agent that goes on with this work. Read this first, then the plan (`docs/plans/2026-12-30-engine-speed-round-2.md`) and
phase B's plan (`docs/plans/2026-12-31-engine-speed-round-2-phase-b.md`). Results: `docs/perf/2026-12-30-engine-speed-round-2.md`.

## Where things stand

| Part | State |
|---|---|
| Phase A | Merged, PR #25 and #26 |
| Phase B, prompts (Tasks 1-5, 9-11) | Merged, PR #27 (`51b25e7`), all four CI jobs green |
| Phase B, Task 6: conversations kept in RAM | **Built, not reviewed, not pushed as a PR.** Branch `feat/keep-conversations` |
| Phase B, Task 7: conversations on the SSD, opt-in | Not begun |
| Phase B, Task 8: tiered `kv8` at 256K | Not begun, a measurement |
| Phase C, D1, D2, new review, spike | Not begun |

Nothing runs in the background. Nothing is uncommitted.

## Next steps, in order

1. **Finish Task 6** (`feat/keep-conversations`, `crates/hyperburn-runtime/src/kept.rs` and `prefix.rs`).
   - Measure: three alternating pairs; only one is done. It says: going back to another conversation 5,008 -> 430 ms with
     `keep_ram` 1 GiB, and no change with the setting off. The price where experts lie on the SSD, as on the author's PC: coding
     decode -9 %, 150-token turns +12 %. `auto` is therefore 0 there. Say this price in the README.
   - Independent review. Look at: bits equal after load, the budget, memory that is refused, device errors, `6ea86da` (the first
     snapshot moved behind the whole system prompt), the next turn of a conversation that is not saved on purpose, a system
     prompt that ends where no user message follows.
   - State as of the stop: 837 CPU tests, 7 of 7 server GPU tests, clippy and fmt passed, before `main` was merged in. Run the CPU tests again.
2. **Task 7, conversations on the SSD.** The author decided: opt-in, off by default. The rules are in section B4 of the plan and
   apply word for word. Notes:
   - The engine checks sizes and positions, not contents: checksums are needed, and `kv_load` does not notice parts of other tokens.
   - Raise `kStateVersion` (`qwen4exp_state.cuh`) whenever the saved bytes or the arithmetic change, and add a test that ties the two.
   - `PrefixCache::switch` is the one place where conversations change. An unload has no hook yet.
   - Parts begin at multiples of 1,024 tokens, so a file changes only if it was the last part.
   - The design's anti-goal "no KV cache on disk" changes in the same pull request.
3. **Pull request for Tasks 6 and 7:** full GPU suites, a review of the whole branch, CI, merge.
4. **Task 8:** measure only, build only what gains 2 %.
5. **Phase C: measure only.** Adopting it needs the author's separate OK, since pinned hashes would change.
6. **D1:** all suites on `UD-Q4_K_M` and `UD-Q6_K`, against llama.cpp on the same day. **D2:** the clean-up list below.
7. **New review of the engine for more speed, then a spike of the best ideas** on a branch of its own, labelled throwaway, not merged.
8. **Final report to the author:** what was merged, speeds, dropped ideas, all rulings with what they cost if wrong, open minors.

## Rules

- Each needs the author's own OK: tags and releases, force-pushes, package names, adopting Phase C. The author allowed merging this
  work's own pull requests once reviewed and green; ask again if in doubt. Other agents' pull requests are not covered.
- Never edit pinned hashes, the logit bound (0.3886) or reference data to make a test pass. The output must not change by a bit.
- A speed change stays only with at least 2 % on its target in 3 or more alternating old/new pairs, and at most 1 % cost elsewhere.
- One GPU job at a time, no build beside a timing run, at least 1.5 GB of RAM free.
- Conventional commits, one concern each. No attribution to a tool or assistant. No personal paths or email addresses: the repo is
  public. Stage files by name. Never commit `crates/*/tests/zz_*.rs` or `.superpowers/`.
- `crates/torsion-sys/` in the main checkout is the author's own and untracked: do not commit, change or delete it.
- The main checkout is shared with other agents: no stash, reset or branch switch there.
- The model files lie in the private storage of the Claude desktop app. Uninstalling that app deletes them.

## Running things

The git-ignored folder `.superpowers/sdd/` of this worktree holds the working files. Do not run `git clean -x`.
- `2026-12-31-engine-speed-round-2-phase-b/`: `progress.md` (log with every decision, marked "Ruling:"), `common.md` (commands and
  rules), `env.sh` (source it before builds and tests), `task-6-report.md`, `task-7-brief.md`, `branch-review.md`.
- `2026-12-30-engine-speed-round-2-phase-a/`: `progress.md`, and in `build/`: `pairs.sh` (alternating pairs), `suites-b.sh` (all GPU
  suites, about two hours), old builds (`b3-final` is `main`'s engine, `c6-base` and `c6-final` are before and after Task 6), `c6/measure.sh` and `c6/sum.py` (Task 6's measurements).
- Prompts need real text: `bench --text`. The built-in text repeats itself. Differences below 2 % are settled with counters.

## Clean-up list (D2)

- `overlapped.rs`: a helper whose files cannot be opened fails the whole queue; the first failing port stops the loop at shutdown.
- The toy engine accepts a restore over columns of an uncommitted round, the GPU engine refuses it.
- Plain sums such as `qg_warp_sum` depend on the CUDA compiler's order. `check_ops` holds no infinities or NaNs in index data.
- The split never learns the time per column if the host is always late to a prompt's first block.
- No test lets a read fail for an expert that took a later layer's place.
- Slow GPU tests: `kv_tiered` (twice 450 s), prompt shapes (361 s), lent KV memory (312 s). Split `qwen4exp_cuda.cu`.
- `qwen35` without a draft head uses longer lookup matches, which was never measured.
- From phase A: round timings include taking back a slot, T7b's eviction is measured but not asserted, the planner's cache figure leaves
  out lent slots.
- Remove the worktree `speed2-b1` and the old test builds (made by this work). List merged branches for the author to delete, and mention the local
  branch `p40-prefix-restore-exactness`, which has two commits that are not on `main`.

## Ideas for the new review

- Cheaper copies of experts to VRAM: each costs the pass beside it 0.25 to 0.30 ms.
- Fewer or fused launches (bound: 6 to 11 %). Restore a snapshot while the first layers run (20 ms).
- A limited read-ahead for turns of 150 to 300 tokens: 2 to 9 % with little RAM.
- Two slot sizes at 256K with one pool each, a faster sampler for the trunk (0.65 ms a round), a list of RAM places by size (at most 1 %).
- A draft policy that does not answer changes of 1 to 2 % in a pass. The newest builds decode about 1 % slower after 150 tokens, cause unknown.
