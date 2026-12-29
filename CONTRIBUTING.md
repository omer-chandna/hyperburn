# Contributing to Hyperburn

## Workflow

- Branch from `main`. Name branches with a prefix: `feat/`, `fix/`, `docs/` or `perf/`
  (for example `feat/m2-cuda-kernels`).
- Use [conventional commit](https://www.conventionalcommits.org/) messages
  (`feat:`, `fix:`, `docs:`, `perf:`, `build:`, `test:`, `refactor:`, `chore:`).
- One concern per commit.
- Open pull requests into `main`. CI must be green before merging.
- Pull requests that touch GPU code must paste GPU test results into the PR description,
  since CI runners have no GPU.

## Checks

CI runs these on Linux, Windows and macOS:

```
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Tests never touch the real network.

## Building with CUDA

The CUDA backend is a separate plugin (`hyperburn_cuda.dll` / `libhyperburn_cuda.so`) that the
main binary loads at run time, so Hyperburn still works without CUDA. It is off by default.
Enable it with the `cuda` cargo feature (`cargo build --features cuda`); it needs:

- a CUDA toolkit 12.8 or newer with `nvcc`, CMake 3.24+ and Ninja (on Windows also the MSVC build tools);
- `HYPERBURN_CUDA_PATH` (or legacy `TORSION_CUDA_PATH`), the toolkit folder. Without it `CUDA_PATH` is used. The build refuses an
  `nvcc` older than 12.8 and names the path and version it found;
- optionally `HYPERBURN_CUDA_ARCHS` (or legacy `TORSION_CUDA_ARCHS`), in CMake syntax (default `native`, the GPU in this machine).
  CI and releases use `80-real;86-real;89-real;90-real;120-real;120-virtual`. Pre-Ampere GPUs
  (sm_75 and older) are not built.

The plugin is copied next to the `hyperburn` binary in `target/<profile>/`. CI has a compile-only CUDA
job (no GPU).

## Release archives

`.github/workflows/release.yml` builds Windows x64 (`.zip`) and Linux x64 (`.tar.gz`) release
archives containing the `hyperburn` binary, the CUDA plugin (`hyperburn_cuda.dll` / `libhyperburn_cuda.so`,
compiled for `HYPERBURN_CUDA_ARCHS="80-real;86-real;89-real;90-real;120-real;120-virtual"`), `LICENSE`,
and `README.md`, alongside `SHA256SUMS.txt`. Each build extracts the archive into a clean directory
and smoke-tests `hyperburn --version` and `hyperburn recommend`.

- **Dry run (on demand):** trigger the `Release` workflow manually (`workflow_dispatch`) to build,
  smoke-test, and upload the archives and `SHA256SUMS.txt` as workflow artifacts without publishing a
  GitHub Release.
- **Publish (tag push):** pushing a `v*` tag (e.g. `v1.0.0`) runs the same builds and publishes the
  archives and `SHA256SUMS.txt` as a GitHub Release. Tagging and publishing stay with the maintainer.

## GPU and model tests

Tests that need an NVIDIA GPU, a real model or llama.cpp are `#[ignore]`d, so `cargo test` skips
them. They read these environment variables:

| Variable | Purpose |
| --- | --- |
| `HYPERBURN_QWEN35_GGUF` | Path to the Qwen3.8 9B Q4_K_M GGUF that the `qwen35` tests and the frozen reference in `bench/data/qwen38_9b_reference.json` use (GGUF sha256 `c7f6915f1d9c…`). Tests that need it panic naming it when it is unset. |
| `HYPERBURN_QWEN4_GGUF` | Path to shard 1 of the Qwen4 35B-A3B `UD-Q4_K_M` GGUF (architecture `qwen4exp`, shard 2 beside it). Used by `qwen4exp_gpu` (panics if unset) and the tokenizer/chat-template tests against `bench/data/qwen4_35b_reference.json` (print a note and pass when unset). |
| `LLAMA_CPP_BIN` | llama.cpp's `build/bin` folder. The tokenizer test compares with `llama-tokenize` and the runtime test with `llama-completion`; both skip that comparison when it is unset. |
| `LLAMA_CPP_DLL_DIR` | On Windows, the folder of the CUDA runtime DLLs that llama.cpp was built against. The runtime test puts it on `llama-completion`'s PATH. `llama-tokenize` does not get it, so put the folder on PATH yourself too. |
| `HYPERBURN_TEST_GGUF` | Any GGUF file, for `hyperburn-gguf`'s `reads_real_model_header`. |

Run them with the `cuda` feature, in release, one test at a time (the `qwen35` engine allows one
live instance per process, and the 9B model fills most of an 8 GB card, so run one suite at a time
too):

```
cargo test --release --features cuda -p hyperburn-sys --test qwen35_gpu -- --ignored --test-threads=1
cargo test --release --features cuda -p hyperburn-sys --test qwen4exp_gpu -- --ignored --test-threads=1
cargo test --release --features cuda -p hyperburn-runtime --test qwen35_gpu -- --ignored --test-threads=1
cargo test --release -p hyperburn-runtime --test prefix -- --ignored --test-threads=1
cargo test --release --features cuda -p hyperburn-server --test qwen35_gpu -- --ignored --test-threads=1
cargo test --release -p hyperburn-tokenizer --test qwen35_model -- --ignored --test-threads=1
```

`cargo test --release --features cuda -- --ignored --test-threads=1` runs all of them, including
the hardware measurements in `hyperburn-hw`, whose thresholds are for the author's machine.

Kernel bit-equality checks: `native/tools/qgemm_bitcheck/` holds two standalone programs that compare the unpacked-tile int8 GEMMs (`k_mmq4u`, `k_mmq6u`) with the kernels they must equal bit for bit (`k_mmq4`, `k_mmq6`) on random weights, over every tile shape the engine runs, partial tiles, split K and the fused gate + up. They need a GPU and are not part of the cargo or CMake builds. Run them after touching `native/cuda/qgemm.cuh`; each prints `OK: 0 mismatches` and exits 0 (so does `check_qgemv` below):

```
nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda -o check_mmq4u native/tools/qgemm_bitcheck/check_mmq4u.cu && ./check_mmq4u
nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda -o check_mmq6u native/tools/qgemm_bitcheck/check_mmq6u.cu && ./check_mmq6u
```

`native/tools/qgemv_bitcheck/check_qgemv.cu` checks the qwen4exp weight-format kernels against the scalar CPU reference in `native/core/ref/quant_ref.cpp`, bit for bit: row dequantization (Q5_K, IQ4_XS, IQ4_NL, BF16, F16) against values frozen from ggml's own `dequantize_row_*` (`data/README`), the llama.cpp-exact q8_1 activation quantization, and the column-batched GEMVs (Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS with q8_1 activations; BF16 and F32 with f32 activations) at batch widths 1, 2, 7, 16 and 64, each column also against the other widths. Run it from the repository root after touching `native/cuda/qgemv.cuh`, `native/cuda/dequant.cuh` or the reference:

```
nvcc -O3 -std=c++17 -arch=sm_89 -I native/cuda -I native/core/ref -o check_qgemv native/tools/qgemv_bitcheck/check_qgemv.cu native/core/ref/quant_ref.cpp && ./check_qgemv
```

`native/tools/qwen4exp_check/check_ops.cu` checks every `qwen4exp` device op (`qwen4exp_ops.cuh`: hyper-connection mix/combine, GDN conv/delta/gated norm, gated attention, QSA indexer pool/q_prep/score/topk/sparse attention, MoE router/SwiGLU/reduce, PLE dequant/gate/dilated conv, `Q5_K`/`Q6_K` token embeddings, and argmax) against the scalar CPU reference in `native/core/ref/qwen4exp_ref.cpp`. It also checks the routed experts' activation (`native/core/expert_act.h`) against its CPU version in `native/cpu/expert_act.cpp`, the grouped expert kernels and the tiled ones of wide passes against one GEMV per use, the lookahead kernel (`qwen4exp_lookahead.cuh`) against the same prediction computed on the CPU, the fused decode kernels (`qwen4exp_fused.cuh`, and `k_router_post` and `k_hand_finish` in `qwen4exp_hybrid.cuh`) and the kernels for many columns (`qwen4exp_columns.cuh`) against the kernels they replace, the tiled matrix products (`native/cuda/qgemm_ll.cuh`) against the GEMVs of `qgemv.cuh`, the trunk's Q8_0 32-value-sum and INT8 tensor-core products (`qwen4exp_tc.cuh`, `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, sm_80+) against `akd::ref::qgemv_q8_0_s32_dot`, passes whose columns are taken back in part (the kernels of the recurrent state) against the same columns without the others, and the draft layer's own kernels (`qwen4exp_mtp.cuh`). Build it with `--use_fast_math` (matching `qwen4exp_cuda.cu`):

```
nvcc -O3 -std=c++17 --use_fast_math -arch=sm_89 -I native -I native/include -I native/core -I native/cuda -I native/core/ref -I native/engines/qwen4exp -o check_ops native/tools/qwen4exp_check/check_ops.cu native/core/ref/qwen4exp_ref.cpp native/core/ref/quant_ref.cpp native/cpu/expert_act.cpp && ./check_ops
```

(`-arch` is your GPU's compute capability, at least `sm_80`; on Windows run from a shell with the MSVC environment loaded. With GCC or Clang as the host compiler add `-Xcompiler -ffp-contract=off` to the `check_ops` command: the CPU's bits are defined without contraction. The sources turn it off themselves for MSVC.)

`native/tools/qwen4exp_check/check_draft.cu` runs the whole engine on a real model and compares its draft layer, from the caches that a prompt fills to a chain of three drafts, with the scalar reference's `draft_layer`. Run it after touching the draft layer or anything it shares with the trunk:

```
nvcc -O3 -std=c++17 --use_fast_math -arch=sm_89 -I native/include -I native/cuda -I native/core -I native -I native/core/ref -I native/engines/qwen4exp -o check_draft native/tools/qwen4exp_check/check_draft.cu native/core/ref/qwen4exp_ref.cpp native/core/ref/quant_ref.cpp native/core/error.cpp native/core/host_ram.cpp native/cpu/dispatch.cpp native/cpu/expert_act.cpp native/cpu/expert_pool.cpp native/cpu/expert_scalar.cpp native/cpu/stand_in.cpp && ./check_draft <shard 1> <shard 2>
```

The order of the `-I` options matters: the engine's `error.h` is the one in `native/cuda`. The CPU kernels are the scalar ones here, which give the same bits as the others. With GCC or Clang add the option named above here too.

Prompt-reading speed: `cargo run --release --features cuda -p hyperburn-sys --example prompt_timing -- [--reps N] [--set name=value]...` prints Hyperburn's prefill times as JSON, and `python bench/prompt_speed.py --model <gguf> --llama-bin <llama.cpp build/bin>` compares them with `llama-bench` in interleaved rounds.

Decode speed: `hyperburn bench <model> --ctx 32768`, on an otherwise idle PC, and `python bench/llama_baseline.py --server --reps 2 --bin <llama.cpp build/bin> --path-add <CUDA bin> --model <gguf> -- --n-cpu-moe <N>` for llama.cpp on the same prompts. Try several `N`: which one is fastest depends on the free VRAM. What another program holds in VRAM or RAM is missing for the experts, so compare runs of the same day, in turn.

## Test hooks

These environment variables exist so tests and developers can control the environment:

| Variable | Purpose |
| --- | --- |
| `HYPERBURN_HOME` | Overrides the Hyperburn config and data directory (legacy `TORSION_HOME` is also accepted as a fallback). Without it, Windows keeps `config.toml` in `%APPDATA%\hyperburn` and `models\` and `hw.json` in `%LOCALAPPDATA%\hyperburn`; Linux and macOS use `~/.hyperburn`, automatically falling back to legacy `torsion` directories when the Hyperburn directory does not exist yet. |
| `HYPERBURN_HW_PROFILE` | Path to a JSON hardware profile that replaces detection; the measurement cache is ignored (legacy `TORSION_HW_PROFILE` fallback). |
| `HYPERBURN_CATALOG` | Path to a TOML catalog that replaces the embedded one (legacy `TORSION_CATALOG` fallback). |
| `HYPERBURN_DISK_FREE` | Free disk space in bytes, replacing the real value (download space checks only; `recommend` ignores free space; legacy `TORSION_DISK_FREE` fallback). |
| `HF_ENDPOINT` | Overrides the Hugging Face download endpoint (tests point it at a local server). |

Tests that run the CLI also set `HF_TOKEN=""` and `HF_HOME` to a temp directory, so a real Hugging Face token never reaches a test server, and point `OLLAMA_MODELS`, `LLAMA_CACHE` and `HF_HUB_CACHE` (plus every `paths.*` config key a test does not use) at empty temp directories, so `hyperburn models` never scans the real user's model folders.

## License

By contributing you agree that your contributions are licensed under the Apache License 2.0.
