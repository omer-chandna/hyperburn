# Hybrid experts and SSD lookahead (M5, M4): results

What `docs/specs/2026-12-25-hybrid-experts-design.md` brought, measured on 2026-12-26 with the finished branch (native code
of `6acddb0`). How each part was chosen, with its own measurements, is in the design document.

**Machine:** RTX 4060 8 GB (PCIe 3.0 x4, 3.3 GB/s), Ryzen 5 7600X, 32 GB DDR5-4800, Samsung 980 PRO, Windows 11: the one of
`2026-12-14-baselines.md`. At the start 20.8 GiB of RAM were free and the desktop held 572 MiB of VRAM.

**Method:** the six coding prompts, thinking on (the template's default), 256 tokens greedy, `--ctx 32768`, best of 2 runs
per prompt, geometric mean over the prompts. llama.cpp is `b13259`, driven by `bench/llama_baseline.py --server --reps 2`
with `-ngl 99 -fa on` (its automatic placement: without `-ngl`). `hyperburn bench` also reads and decodes a few tokens of each
prompt before it measures; `llama_baseline.py` does not. The runs were made one after the other on the same morning, with
nothing else running on purpose. The first six alternated between Hyperburn and llama.cpp; the other llama.cpp placements,
its best ones among them, ran after all of Hyperburn's.

## Decode

Tokens per second:

| `UD-Q4_K_M` | write tests | refactor | explain | add comments | implement | to python | **geomean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Hyperburn, run 1** | 40.4 | 43.1 | 42.8 | 42.6 | 44.6 | 42.7 | **42.7** |
| **Hyperburn, run 2** | 40.7 | 43.0 | 43.0 | 43.0 | 44.3 | 43.5 | **42.9** |
| llama.cpp, `--n-cpu-moe 40` | 31.6 | 31.7 | 31.3 | 31.7 | 31.6 | 31.6 | 31.6 |
| llama.cpp, `--n-cpu-moe 35` | 33.6 | 33.4 | 33.6 | 33.8 | 34.1 | 33.8 | 33.7 |
| llama.cpp, `--n-cpu-moe 34` | 33.7 | 33.8 | 34.1 | 34.1 | 34.5 | 34.2 | 34.0 |
| **llama.cpp, `--n-cpu-moe 33`** | 34.0 | 34.2 | 34.0 | 34.1 | 34.6 | 34.2 | **34.2** |
| llama.cpp, `--n-cpu-moe 32` | 8.7 | 8.8 | 8.7 | 8.9 | 9.1 | 8.8 | 8.8 |
| llama.cpp, automatic placement | 33.0 | 33.0 | 33.0 | 33.1 | 33.3 | 33.1 | 33.1 |

| `UD-Q6_K` | write tests | refactor | explain | add comments | implement | to python | **geomean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Hyperburn, one run** | 37.1 | 39.0 | 38.3 | 38.8 | 41.0 | 38.9 | **38.8** |
| llama.cpp, `--n-cpu-moe 35` | 30.5 | 30.4 | 30.4 | 30.7 | 31.2 | 30.0 | 30.5 |
| **llama.cpp, `--n-cpu-moe 34`** | 30.8 | 30.9 | 30.8 | 30.9 | 30.6 | 30.8 | **30.8** |
| llama.cpp, `--n-cpu-moe 33` | 8.5 | 8.7 | 8.6 | 8.7 | 8.9 | 8.7 | 8.7 |

- **Hyperburn decodes 25 % faster than llama.cpp's best setup of the day on `UD-Q4_K_M` (42.8 against 34.2 tok/s) and 26 %
  faster on `UD-Q6_K` (38.8 against 30.8).** M3 was 2.9 times slower than llama.cpp.
- llama.cpp was faster than on 2026-12-14 (31.5 on `UD-Q4_K_M`, 27.9 on `UD-Q6_K`). The cause was not looked into; about
  15 GB of RAM were free then, 20.8 GiB now. So its placement was searched again, from `--n-cpu-moe 35` down until it got
  slower: at 32 (`UD-Q4_K_M`) and 33 (`UD-Q6_K`) decode collapses, as it did at 34 on 2026-12-14 (`UD-Q6_K`),
  when VRAM was full.
- llama.cpp's own speculative decoding was not measured again. On 2026-12-14 it was slower than its greedy decoding on this
  model and card (28.8 against 31.5 tok/s on `UD-Q4_K_M`).
- Hyperburn's `UD-Q4_K_M` runs used what `hyperburn tune` had stored: the default settings, and the most used experts in RAM.
  Without it the bench gave the same speed on an earlier build of the branch (43.2 and 43.2 tok/s without, 43.2 and 43.3
  with); it helps the first tokens after a load. `UD-Q6_K` ran untuned.
- The v1.0 target is 75 tok/s, with speculative decoding (M6). Greedy decode is at 57 % of it.

Where the gain on `UD-Q4_K_M` came from, geomean with the default placement. The runs were made at different times, so
differences in free RAM and VRAM are in them (the last 0.6 tok/s were not looked into):

| Step | tok/s |
|---|---:|
| M3: all experts on the GPU | 10.7 |
| Hybrid pass: missing experts on the CPU, the token queued ahead | 27.4 |
| RAM tier beyond Windows' pinning limit | 33.5 |
| Dense part: fewer launches (1,370 to 848 per token), one-column kernels | 36.2 |
| Asynchronous file reads for the n-gram rows | 39.5 |
| Read experts stay in RAM, a layer's reads at once, lookahead | 43.4 |
| This measurement | 42.8 |

## Reading prompts

Tokens per second, from the same runs. For llama.cpp `--n-cpu-moe 34`, which reads the five longer prompts fastest of the
setups above:

| | write tests (2378) | refactor (1148) | explain (1690) | add comments (1083) | implement (96) | to python (994) |
|---|---:|---:|---:|---:|---:|---:|
| `UD-Q4_K_M`, Hyperburn (run 1) | 139.5 | 138.7 | 168.2 | 133.6 | 25.8 | 128.7 |
| `UD-Q4_K_M`, llama.cpp, `--n-cpu-moe 34` | 115.8 | 111.6 | 117.4 | 111.1 | 34.5 | 127.8 |
| `UD-Q6_K`, Hyperburn | 121.3 | 120.0 | 149.0 | 115.8 | 21.3 | 111.2 |
| `UD-Q6_K`, llama.cpp, `--n-cpu-moe 34` | 88.6 | 86.1 | 90.1 | 84.7 | 26.9 | 98.1 |

- **Short prompts are slower than llama.cpp's.** The 96 tokens of "implement" take Hyperburn 3.7 s and llama.cpp 2.8 s
  (`UD-Q4_K_M`). Why was not measured. A likely part of it: in a prompt of more than 16 tokens, every expert that is not in
  VRAM is still copied there, over a 3.3 GB/s link.
- On the five longer prompts Hyperburn is 1 to 43 % faster on `UD-Q4_K_M` and 13 to 65 % on `UD-Q6_K`.
- The agent-turn criterion (6K tokens in 6 s) was not measured. If the rates of the longer prompts hold, such a prompt
  takes about 35 to 55 s.

## Where the experts came from

Share of the expert uses found in VRAM / RAM / the files, over a whole bench (which is mostly prompt reading), and what
decoding had to read:

| | VRAM / RAM / files | experts needed from the files in decode | of those predicted | predicted reads that were used | waiting for them |
|---|---|---:|---:|---:|---:|
| `UD-Q4_K_M`, run 1 | 7.5 / 91.7 / 0.8 % | 376 | 32.2 % | 20.3 % | 157 ms |
| `UD-Q4_K_M`, run 2 | 7.5 / 92.2 / 0.3 % | 136 | 30.1 % | 16.7 % | 53 ms |
| `UD-Q6_K` | 7.2 / 84.2 / 8.6 % | 2,930 | 36.3 % | 24.1 % | 1,107 ms |

- Counts and times are totals of the whole bench, about 3,000 decoded tokens.
- The RAM tier held 18.1 to 18.5 GiB on `UD-Q4_K_M` (13.6 GiB pinned), all but 166 to 373 of the 10,240 experts, and 18.9
  GiB on `UD-Q6_K`, all but 2,021.

Per layer on `UD-Q6_K`, VRAM / RAM / files in %. "Decode": the first 8 tokens after each prompt, measured on 2026-12-25 with
1,700 MiB of VRAM cache. "Bench": this measurement.

| Layer | Decode | Bench | Layer | Decode | Bench |
|---:|---|---|---:|---|---|
| 0 | 0.0 / 89.6 / 10.4 | 0.4 / 95.3 / 4.3 | 20 | 0.0 / 95.8 / 4.2 | 7.8 / 88.8 / 3.4 |
| 1 | 0.3 / 94.8 / 4.9 | 6.1 / 89.1 / 4.8 | 21 | 0.0 / 90.6 / 9.4 | 3.6 / 92.8 / 3.6 |
| 2 | 0.5 / 94.8 / 4.7 | 3.3 / 91.6 / 5.1 | 22 | 0.0 / 94.8 / 5.2 | 2.3 / 93.4 / 4.2 |
| 3 | 0.0 / 95.8 / 4.2 | 21.8 / 74.9 / 3.3 | 23 | 0.0 / 93.8 / 6.2 | 3.4 / 91.0 / 5.6 |
| 4 | 0.0 / 95.6 / 4.4 | 5.2 / 90.9 / 3.9 | 24 | 0.0 / 94.5 / 5.5 | 8.3 / 88.4 / 3.3 |
| 5 | 0.0 / 94.5 / 5.5 | 6.9 / 88.9 / 4.2 | 25 | 0.0 / 96.1 / 3.9 | 5.1 / 91.3 / 3.7 |
| 6 | 0.3 / 96.1 / 3.6 | 22.7 / 74.6 / 2.7 | 26 | 0.0 / 91.9 / 8.1 | 1.0 / 96.3 / 2.7 |
| 7 | 0.0 / 94.3 / 5.7 | 18.1 / 79.0 / 2.9 | 27 | 0.0 / 93.5 / 6.5 | 6.5 / 89.5 / 4.0 |
| 8 | 0.0 / 94.0 / 6.0 | 9.0 / 86.3 / 4.7 | 28 | 0.0 / 95.6 / 4.4 | 4.4 / 91.6 / 4.0 |
| 9 | 0.0 / 93.0 / 7.0 | 4.6 / 90.3 / 5.1 | 29 | 0.0 / 95.1 / 4.9 | 3.5 / 91.6 / 5.0 |
| 10 | 0.0 / 95.6 / 4.4 | 7.9 / 88.3 / 3.8 | 30 | 0.0 / 95.3 / 4.7 | 3.5 / 90.1 / 6.4 |
| 11 | 0.0 / 94.5 / 5.5 | 4.1 / 88.5 / 7.4 | 31 | 0.0 / 96.4 / 3.6 | 7.9 / 86.6 / 5.5 |
| 12 | 0.0 / 94.5 / 5.5 | 2.9 / 89.7 / 7.5 | 32 | 0.0 / 94.5 / 5.5 | 9.0 / 85.6 / 5.4 |
| 13 | 0.0 / 95.1 / 4.9 | 2.9 / 90.4 / 6.7 | 33 | 0.0 / 94.8 / 5.2 | 7.5 / 85.4 / 7.1 |
| 14 | 0.0 / 91.4 / 8.6 | 0.1 / 95.9 / 4.0 | 34 | 0.0 / 94.3 / 5.7 | 10.6 / 74.9 / 14.5 |
| 15 | 0.0 / 95.3 / 4.7 | 6.1 / 88.8 / 5.1 | 35 | 10.2 / 85.2 / 4.7 | 13.3 / 64.5 / 22.2 |
| 16 | 0.0 / 96.1 / 3.9 | 4.9 / 91.8 / 3.3 | 36 | 28.6 / 68.2 / 3.1 | 13.8 / 62.4 / 23.7 |
| 17 | 0.0 / 94.5 / 5.5 | 2.8 / 93.0 / 4.2 | 37 | 65.1 / 32.8 / 2.1 | 13.3 / 43.1 / 43.7 |
| 18 | 0.5 / 93.5 / 6.0 | 1.2 / 95.3 / 3.4 | 38 | 67.4 / 29.4 / 3.1 | 13.1 / 43.7 / 43.3 |
| 19 | 0.0 / 96.4 / 3.6 | 7.8 / 89.3 / 2.9 | 39 | 58.9 / 39.3 / 1.8 | 11.4 / 44.3 / 44.2 |

All layers: 5.8 / 89.0 / 5.2 in decode, 7.2 / 84.2 / 8.6 in the bench. Two things stand out and were not looked into: early
in decode, layers 0 to 34 find next to nothing in the VRAM cache, and in a bench, layers 35 to 39 find up to 44 % of their
experts only in the files.

## Acceptance

| Item (design document) | Result |
|---|---|
| CPU and GPU expert outputs are bytewise equal, every format, ISA and column count | met; activations too large for a finite scale (65,520 and up) are not compared |
| Logits are bitwise equal with experts on the GPU, on the CPU and at random | met (`qwen4exp_gpu`, 35 of 35) |
| The logit gate of spec §2 | met: 0.366, the bound is 0.389 |
| `UD-Q4_K_M` decodes faster than 31.5 tok/s | met: 42.7 and 42.9 (llama.cpp's best today: 34.2) |
| `UD-Q6_K` runs, hit rates per layer and of the predictor reported | met, above; its logits were not compared with a reference |

**What turned out differently than planned**
- Lookahead brings about 1 to 3 %. In that step, keeping read experts in RAM and reading a layer's missing ones all at once
  brought nearly all the gain, and left little for prediction to hide. It looks one layer ahead by default: two were no
  faster.
- The fitted correction of the predictor was evaluated, not built. On top of a costlier predictor than the one built, it
  finds 4 to 9 points more of the experts that are only in the files. At most about 1 ms per token of waiting is left to
  save, and its weights would have to be fitted for every model file.
- The tuner finds nothing faster than the defaults on this machine (best 0.6 %, 1 % is asked for). Placing the most used
  experts in RAM shortens the first 64 tokens after a load by 5 % (`UD-Q4_K_M`) and 12 % (`UD-Q6_K`).

## When other programs use the graphics card

Before the stand-in thread, decoding could fail with "the GPU gave up waiting for experts after 1.0 s". The cause was not a
busy CPU, but other programs taking or freeing video memory: the driver then holds launches back until the GPU is idle,
while the GPU waits for the host. When much video memory is taken, Windows also suspends the GPU in the middle of a wait, and
the wait gave up although the answer was there. The stand-in thread solves the first; for the second, a wait now looks at its
flag once more before it gives up. Failed tokens before and after:

| Situation | Before | After |
|---|---:|---:|
| Another program takes 256 MiB of VRAM again and again | 15 of 1,161 | 0 of 7,941 |
| The same with 1,500 MiB | 5 of 69 | 0 of 5,429 |
| PC left alone, some desktop program using the GPU | 11 of 357 | 0 of 1,280 |
| CPU load only (12 threads) | 0 of 2,474 | 0 of 2,720 |

Most of the 7,941 tokens and those of the last row were measured with the stand-in alone. The 1,500 MiB case needs both: with
the stand-in alone, 7 of 1,293 failed.

Decoding still pauses for 0.6 to 3.5 s while the other program takes the memory. Through `hyperburn serve`, 400 tokens took
17.8 s instead of 11.3 s with a program taking and freeing 256 MiB about once a second; the text was the same.

## Limits

- **Slow drives.** The GPU waits for an expert for at most 1 s. On a drive that cannot deliver a layer's experts in that
  time, a prompt that is read from its start is read a second time in a way without the limit. A prompt that continues an
  earlier one, and decoding, fail with an error that names the drive; the model stays loaded. Tested with delayed reads, not
  with a real slow drive. Keep model files on an SSD.
- **Windows' commit limit.** Loading commits up to 52 GB with other programs open, more than this machine's RAM, so Windows
  grows the page file. With a page file of fixed size the RAM tier gets less (tested only with a limit set on the process).
  If other programs use up the limit after the model is loaded, the NVIDIA driver can crash Hyperburn.
- **Not run on real hardware:** a card that holds every expert (about 24 GB), a PC that holds every expert in RAM, other
  GPUs, and the GPU tests on Linux and macOS.
- **Not measured:** decode at long contexts, and with thinking off.

## Commands

`$N` was fastest at 33 for `UD-Q4_K_M` and at 34 for `UD-Q6_K`.

```powershell
hyperburn bench $MODEL --ctx 32768
python bench/llama_baseline.py --server --reps 2 --bin $LLAMA --path-add $CUDA --model $MODEL --ctx 32768 -- --n-cpu-moe $N
python bench/llama_baseline.py --server --reps 2 --auto-fit --bin $LLAMA --path-add $CUDA --model $MODEL --ctx 32768
```
