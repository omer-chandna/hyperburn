# M6: prompt reading, speculation, saved state and long context — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan
> task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Qwen4 35B-A3B reads prompts several times faster, reuses prefixes, decodes speculatively and holds 256K of context.

**Architecture:** New matrix kernels with the old arithmetic serve prompt and verify passes on GPU and CPU. A prompt pass
walks the experts once and splits them between VRAM, copies and the CPU. Rounds save their inputs and the next pass replays
what was accepted; snapshots go to pinned RAM. KV entries are quantized per token and tiered by the model's own indexer.

**Tech Stack:** Rust 2024 workspace; C++17 with AVX2 / AVX-512 intrinsics; CUDA 12.8 plugin.

**Spec:** `docs/specs/2026-12-26-m6-speculation-kv-prefill-design.md`, extending `docs/specs/2026-12-12-hyperburn-design.md`.
Model facts: `docs/specs/2026-12-18-qwen4exp-facts.md`.

## Global Constraints

- Where, in what width and in which chunk something is computed never changes a bit of any logit. Pinned hashes stay, except
  that Task 17 makes them anew once (author's decision, 2026-12-27).
- The logit gate stays met: `qwen4exp_logits_are_within_llama_cpp_spread` (bound 0.3886). Never edit the bound or the
  reference data.
- `qwen35` gives the same bits and speed: no change to its translation unit or to functions it uses in `native/cuda/`, except
  for sampling (Task 9), whose greedy path stays as it is.
- Speculative output equals plain greedy output, token for token.
- Nothing is written to disk during inference. File reads are read-only direct I/O.
- A GPU wait for the host gives up after 1 s. Every VRAM and pinned allocation is counted by `vram_bytes` or the planner.
- Portable: the static library builds and its tests pass on x86-64 Windows and Linux and on arm64 macOS. AVX code is compiled
  per file and called only after a CPUID check.
- A change made for speed is kept only if measured faster, with before and after in the task's report.
- Files are LF. Conventional commits, one concern each. No AI attribution anywhere. No personal paths in committed files.
- Never commit `crates/*/tests/zz_*.rs` or `.superpowers/`. Never touch `crates/hyperburn-sys/tests/zz_pf_profile.rs`.
- GPU jobs run one at a time. Leave at least 1.5 GB of RAM free.
- Every task ends with `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`, and for GPU code the `qwen4exp_gpu` suite (the `qwen35` suites too if shared code changed), then a
  push and green CI.

## Review Focus

- A client disconnects in the middle of a round, and its next request shares the prefix: same output as fresh (Task 5).
- A prompt grows by 1 token, or by none beyond a snapshot: restored correctly, no empty pass (Task 5).
- A follow-up arrives after an unrelated request overwrote the KV cache: read from the start, never a wrong prefix (Task 5).
- The context fills up during a round: the round shortens its drafts and the output ends with "length" (Task 7).
- `temperature: 0`, `top_p: 0`, `top_k: 1` or a huge temperature: greedy, greedy, greedy, and no NaN (Task 9).

---

### Task 1: Wide matrix products on the GPU

**Files:** Create `native/cuda/qgemm_ll.cuh`. Modify `native/engines/qwen4exp/qwen4exp_cuda.cu` (`gemv`, `gemv_ind`, `fgemv`,
`load_kernels`), `native/tools/qwen4exp_check/check_ops.cu`.

**Interfaces — produces** (`namespace akd`):
- `template <int code, int R, int C> __global__ void k_qgemm_ll(const uint8_t* W, const int8_t* xq, const float* xd, float* y,
  int ystride, int rows, int K, int ncols)`: the values of `k_qgemv_ll<code, NC>`, codes `kQtQ8_0, kQtQ4_K, kQtQ5_K, kQtQ6_K,
  kQtIQ4_XS`; an indirect form for experts as `k_gemv_ll_ind`; `template <int code, int R, int C> k_fgemm` for F32 / BF16.
- `gemv` / `gemv_ind` / `fgemv` pick a kernel and rows per launch by `ncols`; signatures unchanged.

- [ ] Add failing checks to `check_ops`: every code, K in {256, 512, 2048, 4096, 8192} where the format allows, rows that do
  and do not fill a tile, ncols in {1, 2, 3, 7, 8, 9, 31, 2048}: `y` equals `qgemv_ll_rows_mc` bitwise; activations all ±127.
- [ ] Implement as design §4.1. Choose R, C and rows per launch per code by timing.
- [ ] Gate: at 2,048 columns at least 3 T multiply-adds per second on each trunk shape and 2.5 T on the experts' (RTX 4060).
- [ ] `qwen4exp_gpu` passes with the pinned hashes; report `prefill` seconds for 96, 2,048 and 6,144 tokens before and after.
- [ ] Commit `perf(qwen4exp): compute wide matrix products in tiles`.

### Task 2: CPU experts for several columns

**Files:** Modify `native/cpu/expert_kernels.h`, `expert_scalar.cpp`, `expert_avx2.cpp`, `expert_avx512.cpp`, `dispatch.cpp`,
`expert_pool.{h,cpp}`, `native/include/hyperburn/cpu.h`, `crates/hyperburn-sys/src/cpu.rs`. Test:
`crates/hyperburn-sys/tests/cpu_kernels.rs`, `cpu_pool.rs`.

**Interfaces — produces:**
- `constexpr int kMaxGemvCols = 16;` `void gemv_cols(Isa, int code, const uint8_t* W, const ActBlock* const* acts, const
  int8_t* const* xq, const float* const* xd, float* const* y, int nc, int row0, int row1, int K);` equal to `nc` calls of `gemv`.
- `ExpertPool::run` unchanged; it groups consecutive jobs with the same `w` and any number of columns.

- [ ] Failing tests: `gemv_cols` equals `gemv` bitwise for every code, ISA and nc in 1..=16; a pool batch with experts of 1, 2,
  16, 17 and 300 columns in mixed order equals the same jobs run singly.
- [ ] Implement; weights decoded once per super-block and used by all columns.
- [ ] Gate (6 threads, Q4_K, experts out of cache): one column no slower than today (32 µs); at most 10 µs per use at 8.
- [ ] Commit `perf(cpu): decode an expert's weights once for all its columns`.

### Task 3: Read prompts in one walk over the experts

**Files:** Create `native/engines/qwen4exp/qwen4exp_wide.cuh`. Modify `qwen4exp_cuda.cu`, `qwen4exp_engine.cuh`,
`qwen4exp_experts.cuh`, `qwen4exp_serve.cuh`; `crates/hyperburn-plan/src/lib.rs` if buffer sizes are assumed there. Test:
`crates/hyperburn-sys/tests/qwen4exp_gpu.rs`.

**Interfaces — consumes:** Tasks 1 and 2. **Produces:** tunables `pf_cols` (max 8192), `pf_block` (default 1024), `pf_split`
(0 copy all, 1 by cost (default), 2 CPU for all misses; 2 is a test hook).

- [ ] Failing test `qwen4exp_prompt_passes_do_not_depend_on_their_shape`: the pinned prefill logits for `pf_cols` in {64, 1024,
  4096}, `pf_block` in {64, 1024}, every `pf_split`, and lengths 17, 96, 1,000 and 5,000.
- [ ] Test `qwen4exp_prompt_passes_keep_the_vram_cache`: after a prompt, a one-column pass finds as many experts in VRAM as
  before it.
- [ ] Implement design §4.3. The ring's slots come out of the VRAM the planner gives the experts.
- [ ] Measure 96, 150, 750, 2,048 and 6,144 tokens; choose the defaults; try copy-ahead for the next layer.
- [ ] Commit `perf(qwen4exp): read a prompt in one walk over the experts`.

### Task 16: Faster math on the GPU (built right after Task 3)

**Files:** Modify `native/engines/qwen4exp/qwen4exp_ops.cuh`, `qwen4exp_fused.cuh`, `qwen4exp_cuda.cu`, `qwen4exp_wide.cuh`,
`native/cuda/qgemm_ll.cuh`; create a header for new wide kernels if `qwen4exp_ops.cuh` would grow by more than 200 lines. Test:
`native/tools/qwen4exp_check/check_ops.cu`, `qwen4exp_gpu.rs`.

**Interfaces — consumes:** Task 3's block loop. **Produces:** the same results as the kernels it replaces, bit for bit. Task 4
adds save / replay forms to `k_gdn_conv`, `k_gdn` and `k_ple_conv_add`: keep the recurrent state's reads and writes in one
place per kernel.

- [ ] Time every part of a 6,144-token prompt and of a one-column pass, products apart from the rest, best of 2; write the table
  into the report. Work on the parts in the order of what they can give.
- [ ] For each new kernel, first a failing `check_ops` case that compares it bit by bit with the kernels it replaces: 1, 2, 7,
  16, 1,000 and 1,024 columns, and for attention positions on both sides of the switch to sparse.
- [ ] Design §4.11 A: hyper-connection mix, attention, experts' products, GDN. Keep a change if it gains 2 % or more of the
  6,144-token prompt or of a one-column pass and makes neither slower; list the rejected ones with numbers.
- [ ] Goal (an estimate, not a bound): the GPU's work for 6,144 tokens from 6.9 s to 5.7 s or less.
- [ ] `qwen4exp_gpu` passes with the pinned hashes; report 150, 750, 2,048 and 6,144 tokens and decoding, before and after, back
  to back.
- [ ] Design §4.11 B, as an experiment outside the committed code: T multiply-adds per second of both tensor-core forms on the
  trunk's Q8_0 shapes, and the logit distance with 32-value sums. Report what it would give; change no committed bit.
- [ ] Commit each gain on its own as `perf(qwen4exp): ...`.

### Task 4: Rounds that can be taken back

**Files:** Create `native/engines/qwen4exp/qwen4exp_state.cuh`. Modify `qwen4exp_ops.cuh` (`k_gdn_conv`, `k_gdn`,
`k_ple_conv_add`), `qwen4exp_engine.cuh`, `qwen4exp_cuda.cu` (`q_round`, `q_commit`). Remove the `TODO(M6)` hooks. Test:
`check_ops.cu`, `qwen4exp_gpu.rs`.

**Interfaces — produces:** `round` for `HYPERBURN_ROUND_LOOKUP` and `commit` as `engine.h` defines them; kernels with a save /
replay form driven by a control block `{pos, commit, par}` (as `qwen35_cuda.cu`'s `k_conv` / `k_gdn`); `ak_status
flush_replay(Q4Engine&)`, after which the state alone describes `[0, p)`.

- [ ] Failing `check_ops` cases: n of T columns committed, then a pass, equals the same columns run plainly, for all three
  kernels and n in 1..=T.
- [ ] Failing GPU test `qwen4exp_rounds_equal_plain_decoding`: over 128 tokens from ranks 60, 2,040 and 4,000, with drafts all
  right, all wrong and right up to a random point, k in {0, 1, 2, 5, 11}: tokens and final logits equal `forward`.
- [ ] Implement; the one-column plain pass stays as fast as before (within 1 %).
- [ ] A decode step or round whose wait for the host was given up after 1 s is taken back and run once more, as a prompt from
  position 0 already is. Failing test first, with late reads in a decode step: same tokens and logits as without the delay.
- [ ] When a wait is given up, the message says what the host was doing: the layer, whether it had seen the GPU's post and how long
  ago, the reads outstanding and the age of the oldest. (Seen once in a suite run, cause unknown; the drive's slowest of
  334,000 reads took 5 ms.)
- [ ] Commit `feat(qwen4exp): verify drafts and commit what was accepted`, `fix(qwen4exp): run a stalled step again`.

### Task 5: Snapshots and the prefix cache

**Files:** Modify `qwen4exp_state.cuh`, `qwen4exp_cuda.cu` (`q_prefill` snaps and `start`, `q_snapshot`, `q_restore`,
`q_drop_slot`), `crates/hyperburn-plan/src/lib.rs` (RAM of the slots). Test: `qwen4exp_gpu.rs`,
`crates/hyperburn-server/tests/`.

**Interfaces — produces:** `info->n_snapshot_slots` up to 8 (tunable `snapshot_slots`, 0..16), slots in pinned RAM.

- [ ] Failing GPU tests, each comparing tokens and logits with a fresh prefill: a snapshot at every offset 0..3 of an indexer
  block, inside a pass, at a pass's edge and after rounds; `restore` refused once the prefix was overwritten; a prompt that
  goes on by 1 token; two sessions taking turns; a generation cancelled in the middle of a round.
- [ ] Implement design §4.4; fewer slots if pinned RAM is short.
- [ ] Commit `feat(qwen4exp): keep snapshots and reuse prompt prefixes`.

### Task 6: The draft layer

**Files:** Create `native/engines/qwen4exp/qwen4exp_mtp.cuh`. Modify `qwen4exp_model.cuh` (load `blk.40` and `nextn.*`),
`qwen4exp_experts.cuh` (41 expert layers), `qwen4exp_cuda.cu`, `crates/hyperburn-plan/src/lib.rs`. Test: `check_ops.cu`,
`qwen4exp_gpu.rs`.

**Interfaces — produces:** `ak_status mtp_fill(Q4Engine&, int n, const float* h, const int32_t* tokens, int pos0)` (KV and indexer
only); `ak_status mtp_draft(Q4Engine&, const float* h, int32_t token, int pos, int32_t* out)`; tunable `draft_vocab` (65536).

- [ ] Failing test: the draft layer's logits agree with a scalar reference of facts §3.10 written in `qwen4exp_ref.cpp`, and a
  fill in chunks leaves the KV of one fill. Trace the (h, token) position pairing in llama.cpp's source and write it into
  the facts document.
- [ ] Test: on the six prompts the first draft equals the next greedy token at least 50 % of the time (llama.cpp: 50 to 66 %).
- [ ] Implement; the fill runs in every pass, prompts included, and its cost is reported.
- [ ] Commit `feat(qwen4exp): run the model's draft layer`.

### Task 7: Speculative decoding on

**Files:** Modify `qwen4exp_cuda.cu` (`q_round` for all kinds, `has_mtp = 1`, `q_profile`), `crates/hyperburn-runtime/src/policy.rs`,
`generate.rs`. Test: `crates/hyperburn-runtime/src/`, `crates/hyperburn-runtime/tests/`, `qwen4exp_gpu.rs`.

**Interfaces — consumes:** Tasks 4 and 6. **Produces:** `Policy::new_for(info: &ModelInfo)`; `qwen35` keeps its present constants
and plans.

- [ ] Failing runtime tests with a simulated engine whose verify costs 22 ms plus 8 ms per column: the policy settles on k = 0
  when drafts fail, on longer drafts when they succeed, and never stays slower than plain decoding by more than 3 %.
- [ ] Failing GPU test: `generate` equals `greedy_reference` on the six prompts for 256 tokens, thinking on and off, and up to
  `max_seq` exactly.
- [ ] Implement; make the fused one-column kernels take up to 4 columns if that is faster.
- [ ] Measure the coding benchmark; try drafts that stop at missing experts and keep them only if faster.
- [ ] Commit `feat(qwen4exp): decode speculatively`.

### Task 17: Tensor cores for the trunk's products (built right after Task 7)

The author decided on 2026-12-27 to use them, knowing that the last bits of the logits change and every pinned hash is made
again. Design §4.11 B.

**Files:** Create a header for the kernels in `native/engines/qwen4exp/`. Modify `qwen4exp_cuda.cu`, `qwen4exp_ops.cuh` (`k_hc_mix`),
`qwen4exp_fused.cuh`, the scalar reference in `native/core/ref/`, `CONTRIBUTING.md`. Test: `check_ops.cu`, `check_draft.cu`,
`qwen4exp_gpu.rs`, `bench/data/qwen4_35b_reference.json` (only Hyperburn's own hashes). Not `native/cuda/` functions that `qwen35` uses.

**Interfaces — produces:** one order of sums for the trunk's Q8_0 products, 32 values to an integer sum, at every width.

- [ ] Its own commits, begun after Task 7 is committed and reviewed with today's hashes: a fault of Task 7 must not hide behind
  new ones.
- [ ] Failing `check_ops` cases: the tensor-core kernel equals a scalar reference with sums of 32 bit for bit, on every Q8_0 shape
  of the trunk and the draft layer, at 1, 2, 3, 4, 7, 16, 17, 1,000 and 1,024 columns, with extreme scales and activations.
- [ ] Every path that computes such a product takes the same order in the same commit: wide passes, narrow passes, the fused
  one-column kernels, `k_hc_mix`, the draft layer. Narrow passes need not use the tensor cores, only the same sums.
- [ ] The routed experts keep today's sums, on the GPU and on the CPU.
- [ ] A card without these instructions gets a kernel with the same sums, or `create` refuses it with a clear message, whichever
  fits the plugin's minimum; say which. Look the instructions up in NVIDIA's PTX manual.
- [ ] The width and chunk tests pass before any hash is touched. Then make Hyperburn's own hashes anew in one commit that does
  nothing else: `PROMPT_SHAS`, and `logits_sha256` / `prefill_logits_sha256` in the reference file. llama.cpp's tokens and logits,
  and the bound 0.3886, stay as they are. The logit distance must pass (0.3700 in the experiment).
- [ ] Measure old against new by turns: prompts of 150, 750, 2,048 and 6,144 tokens; decoding, plain and speculative; passes of
  1, 2, 3, 4, 6 and 12 columns; the Q6_K file. Expected: about 1.1 s less at 6,144 tokens, nothing for decoding. If a one-column pass
  gets more than 1 % slower, or 6,144 tokens gain less than 5 %, stop and ask the author before the hashes are changed.
- [ ] Commits `perf(qwen4exp): multiply the trunk's matrices on the tensor cores`, `test(qwen4exp): pin the logits of the new sums`.

### Task 8: Measure, then tune what is slowest

- [ ] Profile a verify pass and a prompt pass again as in design §2; write the table into `docs/perf/2026-12-26-m6.md`.
- [ ] Work on the largest part; repeat while a change gains 2 % or more. Consider approach B of design §3 only if products are
  still the largest part of a prompt pass; it needs a ruling in the ledger and the logit gate.
- [ ] Commit each gain on its own as `perf(...)`.

### Task 9: Sampling

**Files:** Modify `native/include/hyperburn/engine.h` (ABI 5: `hyperburn_sampling`, `set_sampling`), both CUDA engines, the toy
engine, `crates/hyperburn-sys/src/engine.rs`, `hyperburn-runtime` (`GenRequest::sampling`), `hyperburn-server` (all three APIs),
`hyperburn-gguf` (`general.sampling.*`). Create `native/cuda/sample.cuh`.

**Interfaces — produces:** `hyperburn_status (*set_sampling)(hyperburn_engine*, const hyperburn_sampling*)` (NULL = greedy), used by
`prefill`, `forward` and `round`.

- [ ] Failing tests: a seed gives the same tokens with and without drafts; over 20,000 draws from fixed logits the frequencies
  pass a chi-squared test for top-k, top-p and both; the edge values of the Review Focus; a server request's values reach the
  engine, and the file's defaults where it has none.
- [ ] Implement design §4.6; the greedy path is unchanged.
- [ ] Commit `feat: sample with temperature, top-p and top-k`.

### Task 10: Compressed KV cache

**Files:** Create `native/engines/qwen4exp/qwen4exp_kv.cuh`. Modify `qwen4exp_ops.cuh` (`k_attn_prep`, `k_attn`,
`k_attn_columns`, `k_idx_store_raw`, `k_idx_pool`), `qwen4exp_cuda.cu`, `qwen4exp_state.cuh`, planner. Test: `check_ops.cu`,
`qwen4exp_gpu.rs`.

**Interfaces — produces:** tunable `kv_mode` (0 fp16, 1 kv8, 2 k8v4); raw indexer keys in a ring.

- [ ] Failing tests: round trip error per format; every mode is independent of chunking; rounds equal plain decoding and restored
  equals fresh in every mode; fp16 keeps the pinned hashes.
- [ ] Implement design §4.7. Commit `feat(qwen4exp): store the KV cache in 8 and 4 bits`.

### Task 11: KV quality suite and the default mode

**Files:** Create `crates/hyperburn-sys/tests/qwen4exp_kv_quality.rs`, `bench/kv_quality.py` or a Rust equivalent, `bench/data/`
inputs. Modify the catalog and the tunable's default.

- [ ] Logit correlation with fp16 at 4K, 32K and 128K (bound 0.999); needle and multi-key retrieval at 32K to 256K, pass rate no
  lower than fp16's; an agent session replayed.
- [ ] Set the default to the smallest mode that passes; write the results into the perf document.
- [ ] Commit `test(qwen4exp): judge the KV modes`, `feat(qwen4exp): default to <mode>`.

### Task 12: Long context: the KV cache in RAM

**Files:** Modify `qwen4exp_kv.cuh`, `qwen4exp_cuda.cu`, `crates/hyperburn-plan/src/lib.rs`, `crates/hyperburn-cli` (`recommend`).

**Interfaces — produces:** tunable `kv_vram_mib` (0 = all in VRAM); planner fields for KV bytes in VRAM and RAM.

- [ ] Failing tests: tiered equals untiered bitwise over 512 tokens from 8K and 30K, with a cache of the smallest legal size,
  through rounds and restores; the planner plans 256K on the author's hardware profile.
- [ ] Implement design §4.8. Measure decoding at 32K and 256K.
- [ ] Commit `feat(qwen4exp): keep the KV cache in RAM for long contexts`.

### Task 13: Remaining speed candidates

- [ ] Evaluate each candidate of design §4.9 not decided yet; keep or reject it with numbers. Let `hyperburn tune` sweep the new
  tunables that do not change the arithmetic. Commit what is kept.

### Task 14: Release workflow

**Files:** Create `.github/workflows/release.yml`; modify `CONTRIBUTING.md`, `README.md`.

- [ ] On `v*` tags and on demand: Windows x64 and Linux x64 archives with the plugin and checksums; on demand uploads artifacts
  only. A smoke test runs `hyperburn --version` and `hyperburn recommend` from the archive. No tag is pushed.
- [ ] Commit `ci: build release archives`.

### Task 15: Benchmark suites and documents

**Files:** Modify `crates/hyperburn-cli` (`bench --suite coding|agent|long`), `docs/perf/2026-12-26-m6.md`, the main design (§2
measured values, §6.8, §8), `README.md`, `AGENT_MEMORY.md`.

- [ ] Failing test for the agent suite's report on the toy engine; implement it (6K first prompt, follow-ups of 150 and 750).
- [ ] Run coding, agent and long suites on Q4_K_M and Q6_K, 2 repetitions, and llama.cpp's best on the same day, its
  speculation included; Magnitude if it runs this model; an OpenCode session.
- [ ] State every criterion of the main design's §2 as met or missed with its number.
- [ ] Commit `docs(perf): record M6`.
