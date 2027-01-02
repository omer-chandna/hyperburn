# M6: prompt reading, speculation, saved state and long context for Qwen4 35B-A3B — Design

- **Status:** follows the approved design `docs/specs/2026-12-12-hyperburn-design.md` (§2, §6.5, §6.7, §6.8, §7, §8), whose
  scope for M6 it fills in. What it adds or changes is marked **(my call)**.
- **Model facts:** `docs/specs/2026-12-18-qwen4exp-facts.md`. **The engine today:**
  `docs/specs/2026-12-25-hybrid-experts-design.md`.

## 1. Intent

`qwen4exp` decodes greedily at 42.8 tok/s and reads prompts at about 180 tok/s. A coding agent sends long prompts, then many
short follow-ups, and waits for each. M6 makes that usable: read prompts fast, never read the same prefix twice, draft and
verify several tokens per pass, and hold long contexts on an 8 GB card.

## 2. What was measured first (2026-12-26, `UD-Q4_K_M`, `--ctx 32768`, RTX 4060 on PCIe 3.0 x4)

**Reading a prompt** (4,096 tokens in passes of 2,048, 22.8 s, each part timed with the GPU idle around it):

| Part | Seconds |
|---|---:|
| Copying experts to VRAM | 11.0 |
| Matrix products of the experts | 3.3 |
| Matrix products of the trunk (GDN, attention, hyper-connections, shared expert, router) | 7.7 |
| Everything else on the GPU | 0.8 |

- 6,144 tokens take 34.2 s, 16.4 s of it stalled on copies. A pass of 4,096 columns copies as much as one of 2,048 (17.7 GB
  against 16.8 GB): the cost is per pass, not per token.
- **No prompt pass ever finds an expert in VRAM.** The passes walk all layers in turn, and the least-frequently-used cache
  evicts each expert before its layer comes round again.
- The matrix products run at 0.6 to 1.2 T multiply-adds per second. A test kernel with the same arithmetic, bit for bit,
  reached 2.6 to 5.0 T on five shapes of the trunk (Q8_0, 2,048 columns, tiles of 4 rows by 8 columns): 2.3 to 5.3 times as
  fast. The slowest of them, 12,288 rows, streams 26 MB of weights once per tile of columns; smaller launches should help.

**A pass over a few tokens** (as a verify pass would run; mean of three prompts):

| Columns | 1 | 2 | 3 | 4 | 6 | 8 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ms per pass | 22.8 | 35.8 | 43.7 | 52.5 | 69.8 | 88.5 | 159.1 |
| of which the GPU waits for the CPU | 5.5 | 14.1 | 20.0 | 26.6 | 39.0 | 52.3 | 98.1 |

**Experts on the CPU** (6 threads, random weights in RAM, Q4_K): 32 µs per use when each expert has one column, 15 µs when
16 columns share it. The first is the speed of the RAM, the second that of the arithmetic, which decodes the weights again
for every column.

### What follows

- A round of 2 drafts must cost less than about 26 ms for 75 tok/s if 60 % of the drafts are accepted. A 3-column pass costs
  43.7 ms today. So the kernels come first, and speculation after them.
- 6K tokens in 6 s needs all three of: products 3 to 4 times as fast, one walk over the experts instead of three, and
  experts that stay in VRAM or are computed on the CPU instead of being copied.
- **Whether both goals can be met on this machine is open.** The link runs at PCIe 3.0 x4 and the RAM at 4800 MT/s; the
  criteria of §2 assume 4.0 x8. Results are reported as measured, and no criterion is lowered.

## 3. Approaches considered

**Making products faster.**
- *A. New kernels with the same arithmetic (chosen).* Measured above. Every pinned hash stays.
- *B. Tensor cores or a coarser sum order.* Exact 32-value integer sums fit the int8 tensor-core instructions and could be
  several times faster again, but they change the last bits of every logit on the GPU and the CPU. The logit gate has little
  room (0.366 of 0.389). Only considered if A leaves the products the largest part of a prompt pass.

**Experts missing in VRAM while a prompt is read.**
- *A. Copy them all, in wider passes.* Simple, but limited by the link: about 5.5 s per walk.
- *B. Compute them all on the CPU.* 320 uses per token at 7 to 15 µs is 2 to 5 ms per token: too slow.
- *C. Split by use count (chosen).* Few experts have most of the uses. Those are copied, the rest are computed on the CPU at
  the same time, and what is in VRAM stays there.

**Going back after a rejected draft.**
- *A. Copy the recurrent state before every verify.* 66 MB per round.
- *B. Save the inputs and replay the accepted columns in the next pass (chosen).* As `qwen35` does. Costs about 62 MB of VRAM
  and no time.

**Sampling with speculation.**
- *A. The textbook accept/resample rule on the host.* Needs the target's probabilities of every column on the host.
- *B. Sample each column on the GPU with noise fixed by (seed, position, token) and accept a draft that equals the sample
  (chosen).* For a draft that is one definite token this is the textbook rule: it is accepted with the target's probability
  of it. And the output for a seed does not depend on the drafts, so "speculative equals plain" stays testable bit for bit.

## 4. Design

### 4.1 Wide matrix products

`native/cuda/qgemm_ll.cuh`: products of Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS weights with q8_1 columns, and of F32 / BF16
weights with f32 columns. Each value equals that of `qgemv_ll_rows_mc` / `fgemv_rows_mc` bit for bit. What makes them fast:
- a warp computes a tile of rows by columns, so each load of weights serves all its columns, and of activations all its rows;
- integers become floats by adding them to the bits of 12,582,912.0 and subtracting it, which is exact below 2^22;
- the sums over a warp's lanes are made for all accumulators of the tile at once: 31 shuffles for 32 values, not 160;
- launches cover blocks of rows small enough that their weights stay in the GPU's cache.
The engine uses them wherever they are measured faster, including verify passes.

### 4.2 CPU kernels for several columns

`gemv_cols` takes one block of rows and up to 16 columns, decodes the weights once and computes every column, with the bits
of `gemv`. The pool groups the jobs of one expert. Aim: 8 µs per use or less at 8 columns and more.

### 4.3 Reading prompts: one walk over the experts

A pass of more than 16 columns reads up to `pf_cols` of them (8,192). It goes layer by layer, in blocks of up to
`pf_block` columns (1,024) that share their scratch buffers, two blocks at least from 256 columns on. A layer has two
parts for each block: its trunk, up to the router, and its experts. The residual, the experts' inputs and the router's
results (about 35 KB per column) are kept for all columns.
- **Order.** The GPU computes the next layer's trunk of a block right after the block's experts. So while it is at the
  later blocks, the host already knows what the first ones chose.
- **Split** (`pf_split` 1). An expert in VRAM is computed there. Of the missing ones the link takes the most used and
  the CPU the least used, both from the first router of a layer on. What is left after the last router is divided so
  that both finish together, from the time of a copy (measured at create) and of the CPU (an average while running).
  `pf_split` 0 copies all, 2 computes all missing ones on the CPU, for tests.
- **The CPU's outputs.** An output is 8 KB, and a buffer holds 4,096 of them for a layer. Before the last router the CPU
  fills half of it at most: with no place left, the link would have to take all that is still missing while the CPU has
  nothing to do (with the limit 6,144 tokens take 16 % less time). The copy engine brings the outputs to a buffer of
  32 MiB in VRAM, and the split counts them as work of the link. That buffer is part of the scratch memory that a pass
  borrows from the slots, so decoding has as many slots as without it. There are two exceptions, where the scratch has
  memory of its own: with a cache of fewer than 256 slots the 32 MiB are missing from it for good (some 17 slots), and
  with every expert in VRAM they are allocated but never used. It holds one layer's outputs: those of the next are sent
  once the GPU has taken the last block's. Until 2027-01 a kernel read them over PCIe. The GPU could do nothing else
  meanwhile, and prompts of 750 tokens and more took 1 to 7 % longer.
- **Slots.** There is no ring of its own. Copies go through the 256 slots of the VRAM cache that are worth least,
  reckoned again after each layer. An expert's worth is its count as if the prompt had been decoded token by token, plus
  its share of the whole prompt. When the same text was read once more, the tokens decoded next found more experts in
  VRAM than without that. For new text it was not measured.
- **Copy engine.** It takes commands in the order they were queued, whatever their stream. A queued copy that waits for
  a kernel holds up all experts behind it. So the router's results and the CPU's inputs go by kernels that access
  pinned memory. The CPU's outputs go by copies. Four copies still wait for kernels: a block's embedding rows (layer 0),
  its n-gram rows (layer 1), an expert's whose slot is still read, which is only taken after a layer's last router, and
  the CPU's outputs of a layer that has more than 4,096. Those are computed in rounds, and a round's wait until the GPU
  has taken those of the round before.
- The sum of a column's 8 experts keeps its order, so the bits do not change.

Tried and slower: copies for the next layer before its router has run, four or more blocks for a short prompt, and
hybrid passes of 16 columns for prompts of 48 columns or more (up to 32 there is no difference).

Tried and not built (2027-01): reading experts from the SSD a layer before their router has run. The read queue already
fetches them while the GPU is busy with other blocks.
- **26 % of the experts on the SSD:** prompts of 750, 1,500 and 6,144 tokens took as long as before, those of 150 and
  300 tokens 2 % less.
- **42 %:** 150, 300 and 750 tokens took 9, 4 and 2 % less time, 1,500 and 6,144 tokens less than 1 %.
- **A perfect guess** of the next layer's experts saved nothing from 750 tokens on, at either share. But only two tokens
  were decoded between those prompts. After 128 decoded tokens a prompt of 750 waits some 40 ms for reads with 42 % on the
  SSD, and there a good guess may save more.

### 4.4 Saved state

- **Commit.** Passes of a round leave the recurrent state as it was and save their inputs: GDN convolution inputs, normalized
  k, v, decay and beta, and the n-gram convolution's inputs, in one of two buffers. The next pass replays the accepted
  columns first. Attention keys and values are indexed by position and simply overwritten. A pooled indexer key is only read
  once its 4 positions are complete, and is made again when they are written again.
- **Snapshots.** Up to 16 slots of 66 MB (tunable `snapshot_slots`), 4 by default. They live in pinned RAM, not VRAM, and
  the planner counts them. A copy takes 20 ms in either direction.
  - *How many.* Their RAM is missing for experts: 8 slots cost 1 % of the decoding speed and up to 3.5 % of the prompt
    speed on the author's machine, 4 about 1 %, not settled yet. There is one KV sequence, and the prefix cache asks for
    at most three points of it, so an agent's tool loop uses four: those and the one it goes on from.
  - *Inside a prompt pass.* Only the recurrent state's kernels are launched in parts, up to the snapshot's column and from
    it on, with the copy in between. Blocks of columns stay as they are. In a narrow pass the saved columns are replayed up
    to it instead.
  - *Copies out* go by a kernel on the pass's own stream, not by the copy engine (4.3). Copying to VRAM first and from there
    on another stream was tried and is no faster.
- `restore` keeps the contract of `engine.h`: it fails once the KV cache no longer holds the prefix. The engine keeps the
  tokens whose keys and values are there, which after a restore may be more than the sequence. Pooled indexer keys need no
  saving: the block that is open at the prefix's end is pooled again by the pass that completes it.
- The generic prefix cache of `hyperburn-runtime` then works unchanged.

### 4.5 Speculative decoding

- **The draft layer** (facts §3.10) becomes layer 40 of the expert tiers: its 256 experts take part in the cache, the RAM
  tier and the CPU path. Its KV cache is filled for every token of the sequence; filling needs only the layer's inputs and
  its k, v and indexer projections, neither its attention nor its experts.
- **Drafts** score the first 65,536 rows of the output matrix (`draft_vocab`, as in `qwen35`).
- **Rounds** follow `engine.h`: MTP, lookup, gated lookup. Verify passes take up to 12 columns.
- **Policy.** `hyperburn-runtime`'s policy learns the time of a verify by its width. **(my call)** For an engine with experts
  outside VRAM its first guess comes from the engine's own one-column time, not from a constant, and a width is only used if
  its expected tokens per millisecond beat the plain pass. So speculation never makes a prompt slower for long.
- **Expert-aware drafts** (stop drafting when a draft's experts are mostly missing) are tried and kept only if faster.
- Output equals plain greedy decoding token for token.

### 4.6 Sampling

- ABI 5: `hyperburn_sampling { float temperature, top_p; int32_t top_k; uint64_t seed; }`, set per request.
- Temperature 0 is greedy. Otherwise a column's token is the one with the highest `logit / T + gumbel(seed, position, token)`
  among those that top-k and top-p leave. Both engines.
- The server passes a request's values on; what a request leaves out comes from the file's `general.sampling.*`, else greedy.
  `hyperburn bench` and the test suites always run greedy.

### 4.7 KV cache

- **Modes** `fp16`, `kv8`, `k8v4` (create-time tunable `kv_mode`), quantized per token, so that chunking never changes a
  stored value. Keys: 8 bits with a scale per head and token. Values: 8 bits likewise, or 4 bits with a scale per group of 32.
- The indexer's raw keys are only read until their block is pooled. **(my call)** Only the last few stay (a snapshot saves up
  to 3), which frees 256 bytes per layer and token in every mode.
- **Quality suite** (§7 of the main design). `k8v4` becomes the default if it passes, else `kv8`, else `fp16`. The logit gate
  and the pinned hashes stay on `fp16`.

### 4.8 KV tiering

From a context where the KV cache would take more VRAM than the planner allows (tunable `kv_vram_mib`):
- VRAM keeps the pooled indexer keys of all positions and a cache of KV blocks (4 tokens); pinned RAM keeps every block.
- A sparse layer selects its 512 blocks per column on the GPU; the host copies the missing ones of all columns at once.
  Attention reads through a table from block to place.
- The first 2,050 positions attend densely and stay in VRAM. There is no "recent tail" beyond the open block (this corrects
  §6.8 of the main design; facts §3.8).
- Logits are bit-equal to the untiered cache of the same mode.
- The planner takes the KV cache's RAM off the experts' and reports it; `recommend` shows the usable context.

### 4.9 Speed candidates

Each is adopted only if measured faster, and the result is written down either way: fused kernels for verify passes;
copy-ahead in prompt passes; expert-aware drafts; a persistent megakernel; approach B of the products. Not pursued **(my
call)**: a repacked expert file (decoding reads no experts from the files on this machine), and `dflash`, unless a drafter
trained for this model is published.

### 4.10 Release

A workflow that builds Windows and Linux binaries with the CUDA plugin when a `v*` tag is pushed, and a dry run on demand.
Tagging and publishing v1.0 stay with the author, as do the live gates of Agent Connect.

### 4.11 Faster math on the GPU

After §4.3 the GPU's own work is what limits a long prompt: about 6.9 s of the 7.5 s that 6,144 tokens take. By part, in ms:
experts' gate and up products 1,422, attention 1,040, GDN input products 955, hyper-connection mix 923, experts' down
products 722, moving the CPU's outputs 396, delta rule 328, rest of the GDN 317, all others about 600.

What the numbers say, before any change:
- **Products** run at about 4.9 T multiply-adds per second for the GDN's input, 2.9 T for the experts and 2.3 T for the
  hyper-connections (their norm and mean included). So there is room in the last two.
- **Hyper-connections** move about 190 KB per column and mix, because the normalized residual and the gates go through VRAM
  between kernels. That is 92 GB for 6,144 columns, a third of a second at the card's 272 GB/s.
- **Attention** loads each key and value once per group of 4 heads and column, although 8 heads share them.

**(my call)** Two steps:
- *A. Same bits.* The hyper-connection's up product, gates and mean in one kernel for many columns, as `k_hc_up_pre` does for
  one; loads of keys and values shared by more heads or by neighboring columns; cheaper decoding of the experts' formats;
  the GDN's convolution, rule and gated norm with fewer trips through VRAM.
- *B. Tensor cores, as an experiment.* The card has them for 8-bit integers (compute capability 8.9), and a kernel reaches them
  through inline PTX (`mma.sync`, m16n8k32). Their sums cover 32 values where today's cover 8, so the last bits of the logits change,
  unless the sums are split with zeros, at four times the work. Both forms are timed on the trunk's Q8_0 products, and the
  distance to llama.cpp's logits (0.366 now, bound 0.3886) is measured with the longer sums. The routed experts would need
  the same sums on the CPU. **Adopting anything that changes the bits is the author's decision**, because every pinned hash
  would have to be made again.
- *Decided on 2026-12-27: sums of 32 for the trunk's Q8_0 products* (plan Task 17). At 1,024 columns they took 1.7 to 3.9 times
  less time than today's kernels; the form split with zeros is slower on long rows. Estimated gain: 1.1 s of the 5.7 s of
  6,144 tokens, none for decoding. The logit distance with them was 0.3700, measured with an emulation. The routed experts
  keep their sums, so the CPU's kernels do not change.

## 5. Errors and limits

- A failed or given-up pass leaves no sequence; the next request reads its prompt from the start. Snapshots of other
  prefixes stay usable only if the KV cache still holds them.
- Out of VRAM for the save buffers or the draft layer: `create` fails with the sizes, as today; the planner counts them, so
  a planned placement fits.
- A file without the draft layer: `has_mtp = 0`; lookup drafts still work.
- Not enough RAM for the snapshot slots: fewer slots, down to none, reported in `ModelInfo`. They are allocated before the
  RAM tier.

## 6. Tests

- Kernels: bit equality with the reference for every format, width and tile, on GPU and CPU, extremes included.
- Prompt passes: the pinned logits for every `pf_cols`, `pf_block` and split of the experts.
- Rounds: speculative equals plain greedy on the six prompts, for forced drafts that are all right, all wrong and mixed, at
  every width, across the change from dense to sparse attention and across pooled-block boundaries.
- Prefix cache: restored equals fresh, bit for bit, in every KV mode, for snapshots at any offset in a block and a pass.
- Sampling: the same tokens for a seed with and without drafts; frequencies agree with the target's probabilities.
- KV tiering equals no tiering. The quality suite at 4K, 32K and 128K.
- The logit gate (0.3886) after every GPU task.
- Benchmarks: the six coding prompts, an agent session (6K, then follow-ups), decoding at 32K and 256K; Q4_K_M and Q6_K,
  against llama.cpp's best on the same day.
