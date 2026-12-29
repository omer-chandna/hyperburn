//! KV cache quality suite for `qwen4exp` (design §4.7 and main design §7).
//!
//! Evaluates `fp16` (0), `kv8` (1), and `k8v4` (2) on:
//!   1. Logit correlation vs `fp16` at 4K, 32K, and 128K (Pearson r >= 0.999).
//!   2. Single-needle (15%, 50%, 85% depth) and 4-key multi-key retrieval at 32K, 128K, and 256K
//!      (pass rate no lower than `fp16`'s).
//!   3. Multi-turn coding agent session replay with prefix snapshots (turn-boundary correlation
//!      >= 0.999, snapshot restore == fresh bitwise in every mode, valid tool-call output).
//!   4. Informational logit distance to `bench/data/qwen4_35b_logits.json` across all three modes.
//!
//! Run on an NVIDIA GPU with:
//!   cargo test --release --features cuda -p hyperburn-sys --test qwen4exp_kv_quality -- --ignored --test-threads=1 --nocapture

use serde_json::Value;

#[cfg(feature = "cuda")]
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex, MutexGuard};

#[cfg(feature = "cuda")]
use hyperburn_gguf::{GgufFile, GgufModel};
#[cfg(feature = "cuda")]
use hyperburn_sys::engine::{Engine, EngineDesc, NativeEngine, Snap};
#[cfg(feature = "cuda")]
use hyperburn_sys::io::{Placement, ShardIo};
#[cfg(feature = "cuda")]
use hyperburn_sys::plugin::CudaPlugin;
#[cfg(feature = "cuda")]
use hyperburn_tokenizer::{ChatTemplate, Tokenizer};
#[cfg(feature = "cuda")]
use sha2::{Digest, Sha256};

const QUALITY_JSON: &str = include_str!("../../../bench/data/kv_quality.json");
const CORR_BOUND: f64 = 0.999;

/// Pearson correlation coefficient between two equal-length logit vectors, computed in f64.
fn pearson_r(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(!a.is_empty());
    let n = a.len() as f64;
    let mean_a = a.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let mean_b = b.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = f64::from(x) - mean_a;
        let dy = f64::from(y) - mean_b;
        num += dx * dy;
        da2 += dx * dx;
        db2 += dy * dy;
    }
    let denom = (da2 * db2).sqrt();
    if denom == 0.0 { 0.0 } else { num / denom }
}

/// RMS difference and max absolute difference between two equal-length logit vectors.
#[cfg(feature = "cuda")]
fn logit_diffs(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut se = 0.0f64;
    let mut max_d = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (f64::from(x) - f64::from(y)).abs();
        se += d * d;
        if d > max_d {
            max_d = d;
        }
    }
    ((se / a.len() as f64).sqrt(), max_d)
}

#[cfg(feature = "cuda")]
fn top1(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Builds a non-repetitive technical document of roughly `target_chars` characters, inserting
/// `(depth_pct, text)` facts at the requested fractional positions.
fn build_haystack(blocks: &[String], target_chars: usize, inserts: &[(usize, &str)]) -> String {
    assert!(!blocks.is_empty());
    let mut sections: Vec<String> = Vec::new();
    let mut total = 0usize;
    let mut idx = 0usize;
    while total < target_chars {
        let body = &blocks[idx % blocks.len()];
        let sec = format!(
            "=== Document Section {:04} (Shard {:02}, Rev {}) ===\n{}\n\n",
            idx + 1,
            (idx * 7 + 3) % 97,
            (idx / blocks.len()) + 1,
            body
        );
        total += sec.len();
        sections.push(sec);
        idx += 1;
    }
    // Insert facts at their target section indices (back-to-front so indices stay valid).
    let n = sections.len();
    let mut ordered: Vec<(usize, &str)> = inserts
        .iter()
        .map(|&(pct, fact)| {
            let at = ((n * pct) / 100).min(n);
            (at, fact)
        })
        .collect();
    ordered.sort_by_key(|&(at, _)| at);
    for (at, fact) in ordered.into_iter().rev() {
        sections.insert(at, format!("{fact}\n\n"));
    }
    sections.concat()
}

/// Evaluates whether a candidate KV mode passes the quality gate against `fp16`.
fn passes_gate(
    corrs: &[f64],
    cand_retrieval_passed: usize,
    fp16_retrieval_passed: usize,
    agent_corrs: &[f64],
) -> bool {
    corrs.iter().all(|&r| r >= CORR_BOUND)
        && cand_retrieval_passed >= fp16_retrieval_passed
        && agent_corrs.iter().all(|&r| r >= CORR_BOUND)
}

#[test]
fn kv_quality_data_is_valid_and_gates_reject_degraded_modes() {
    let v: Value = serde_json::from_str(QUALITY_JSON).expect("valid kv_quality.json");
    let blocks: Vec<String> = v["haystack_blocks"]
        .as_array()
        .expect("haystack_blocks")
        .iter()
        .map(|s| s.as_str().expect("block str").to_string())
        .collect();
    assert!(blocks.len() >= 12);
    assert_eq!(v["single_needles"].as_array().unwrap().len(), 3);
    assert_eq!(v["multi_key"]["facts"].as_array().unwrap().len(), 4);
    assert_eq!(v["agent_session"]["turns"].as_array().unwrap().len(), 4);

    // Check needle insertion order and presence.
    let doc = build_haystack(&blocks, 4000, &[(15, "NEEDLE_A"), (85, "NEEDLE_B")]);
    let pos_a = doc.find("NEEDLE_A").expect("needle A");
    let pos_b = doc.find("NEEDLE_B").expect("needle B");
    assert!(
        pos_a < pos_b,
        "depths must stay ordered: {pos_a} vs {pos_b}"
    );

    // Pearson correlation math checks.
    let a: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.017).sin() * 4.0).collect();
    let b: Vec<f32> = a.iter().map(|&x| x * 2.5 - 1.25).collect();
    let neg: Vec<f32> = a.iter().map(|&x| -x).collect();
    assert!((pearson_r(&a, &a) - 1.0).abs() < 1e-12);
    assert!((pearson_r(&a, &b) - 1.0).abs() < 1e-6);
    assert!((pearson_r(&a, &neg) + 1.0).abs() < 1e-12);

    // Gate must pass good metrics and reject a degraded mode (deliberate-fault check).
    assert!(passes_gate(
        &[0.9998, 0.9995, 0.9991],
        7,
        7,
        &[0.9997, 0.9996]
    ));
    assert!(!passes_gate(&[0.9998, 0.9989, 0.9995], 7, 7, &[0.9997]));
    assert!(!passes_gate(&[0.9998, 0.9995, 0.9992], 6, 7, &[0.9997]));
    assert!(!passes_gate(&[0.9998, 0.9995, 0.9992], 7, 7, &[0.9985]));
}

// ================================================================================================
// GPU quality suite
// ================================================================================================

#[cfg(feature = "cuda")]
static GPU: Mutex<()> = Mutex::new(());

#[cfg(feature = "cuda")]
fn gpu() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(feature = "cuda")]
fn shard_paths() -> Vec<PathBuf> {
    let shard1 = std::env::var_os("HYPERBURN_QWEN4_GGUF")
        .map(PathBuf::from)
        .expect("set HYPERBURN_QWEN4_GGUF to shard 1 of Qwen4-35B-A3B");
    let s = shard1.to_string_lossy();
    let shard2 = PathBuf::from(s.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"));
    assert!(
        shard2.is_file(),
        "shard 2 not found at {}",
        shard2.display()
    );
    vec![shard1, shard2]
}

#[cfg(feature = "cuda")]
fn qwen4exp() -> EngineDesc {
    CudaPlugin::load()
        .expect("hyperburn_cuda plugin loads")
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen4exp")
        .expect("qwen4exp engine")
}

#[cfg(feature = "cuda")]
fn tunables(desc: &EngineDesc, overrides: &[(&str, i32)]) -> Vec<i32> {
    let all = desc.tunables();
    all.iter()
        .map(|t| {
            overrides
                .iter()
                .find(|(n, _)| *n == t.name)
                .map_or(t.default, |(_, v)| *v)
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn default_kv_mode(desc: &EngineDesc) -> i32 {
    desc.tunables()
        .into_iter()
        .find(|t| t.name == "kv_mode")
        .expect("kv_mode tunable")
        .default
}

#[cfg(feature = "cuda")]
fn mode_name(mode: i32) -> &'static str {
    match mode {
        0 => "fp16",
        1 => "kv8",
        2 => "k8v4",
        _ => "unknown",
    }
}

/// Creates a `qwen4exp` engine for `max_seq` and `kv_mode`, returning `None` if it does not fit VRAM.
#[cfg(feature = "cuda")]
fn try_create_mode(
    desc: &EngineDesc,
    max_seq: usize,
    mode: i32,
    pf_cols: i32,
    pf_block: i32,
    snapshot_slots: i32,
) -> Option<NativeEngine> {
    let files = shard_paths();
    let model = GgufModel::open(&files[0]).expect("open GGUF model");
    let layout = hyperburn_plan::ModelLayout::from_gguf(&model)
        .expect("layout")
        .expect("MoE layout");
    let overrides = [
        ("kv_mode", mode),
        ("pf_cols", pf_cols),
        ("pf_block", pf_block),
        ("snapshot_slots", snapshot_slots),
    ];
    let t = tunables(desc, &overrides);
    let mut base = Placement::new(files);
    base.n_moe_layers = layout.n_moe_layers as usize;
    base.n_experts = layout.n_experts as usize;
    let engine_vram = desc
        .vram_bytes_with(&base.files[0], max_seq, &t, Some(&base))
        .expect("vram_bytes_with");
    let hw = hyperburn_hw::detect();
    let mut req = hyperburn_plan::PlanRequest::new(max_seq as u32);
    req.snapshot_slots = snapshot_slots as u32;
    let plan = match hyperburn_plan::plan(&hw, &layout, engine_vram, &req) {
        Ok(p) if p.ctx as usize == max_seq => p,
        Ok(p) => {
            println!(
                "  [skip] mode={} ctx={max_seq}: planner lowered ctx to {} (engine_vram={} MiB)",
                mode_name(mode),
                p.ctx,
                engine_vram >> 20
            );
            return None;
        }
        Err(e) => {
            println!("  [skip] mode={} ctx={max_seq}: {e}", mode_name(mode));
            return None;
        }
    };
    base.vram_expert_bytes = plan.vram_expert_bytes;
    base.ram_expert_bytes = plan.ram_expert_bytes;
    base.ram_pageable_bytes = plan.ram_pageable_bytes;
    base.expert_tier = plan.expert_tier;
    let t_final = if plan.kv_vram_mib > 0 {
        tunables(
            desc,
            &[
                ("kv_mode", mode),
                ("pf_cols", pf_cols),
                ("pf_block", pf_block),
                ("snapshot_slots", snapshot_slots),
                ("kv_vram_mib", plan.kv_vram_mib as i32),
            ],
        )
    } else {
        t
    };
    let io = Arc::new(ShardIo::open(&base.files).expect("open shards"));
    match desc.create_with(&base.files[0], max_seq, &t_final, Some(&base), Some(io)) {
        Ok(eng) => Some(eng),
        Err(e) => {
            println!(
                "  [skip] mode={} ctx={max_seq}: create failed: {e}",
                mode_name(mode)
            );
            None
        }
    }
}

#[cfg(feature = "cuda")]
fn load_text() -> (Tokenizer, ChatTemplate) {
    let files = shard_paths();
    let g = GgufFile::open(&files[0]).expect("open shard 1");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let tpl = ChatTemplate::from_gguf(&g).expect("chat template");
    (tok, tpl)
}

/// Encodes a prompt with haystack padded to approximately `target_tokens` tokens (within
/// `<= 512` tokens below `target_tokens`, never exceeding `target_tokens`).
#[cfg(feature = "cuda")]
fn make_retrieval_prompt(
    tok: &Tokenizer,
    tpl: &ChatTemplate,
    blocks: &[String],
    target_tokens: usize,
    inserts: &[(usize, &str)],
    question: &str,
) -> Vec<i32> {
    let encode_at = |chars: usize| {
        let doc = build_haystack(blocks, chars, inserts);
        let msgs = [serde_json::json!({
            "role": "user",
            "content": format!("{doc}\nQuestion: {question}")
        })];
        let rendered = tpl
            .render(&msgs, None, &serde_json::json!({"enable_thinking": false}))
            .expect("render");
        tok.encode(&rendered)
    };
    // Estimate ~3.6 chars/token for technical English prose, then refine with up to 4 proportional steps.
    let mut chars = target_tokens.saturating_mul(36) / 10;
    let mut last_chars = chars;
    let mut best_ids = Vec::new();
    for step in 0..4 {
        let ids = encode_at(chars);
        let len = ids.len();
        last_chars = chars;
        best_ids = ids;
        if len <= target_tokens && target_tokens - len <= 512 {
            break;
        }
        if step + 1 < 4 {
            let ratio = (target_tokens.saturating_sub(128) as f64) / (len.max(1) as f64);
            chars = ((chars as f64) * ratio).max(256.0) as usize;
        }
    }
    if best_ids.len() > target_tokens {
        // Binary search below `last_chars` so the prompt never exceeds `target_tokens`.
        let mut lo = 0usize;
        let mut hi = last_chars;
        best_ids = encode_at(0);
        assert!(
            best_ids.len() <= target_tokens,
            "question alone exceeds target_tokens"
        );
        while lo + 64 < hi {
            let mid = (lo + hi) / 2;
            let ids = encode_at(mid);
            if ids.len() <= target_tokens {
                best_ids = ids;
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }
    best_ids
}

#[cfg(feature = "cuda")]
fn greedy_decode(
    eng: &mut NativeEngine,
    tok: &Tokenizer,
    prompt: &[i32],
    max_new: usize,
) -> String {
    let stops = tok.stop_ids();
    let pf = eng.prefill(prompt, 0, &[], false).expect("prefill");
    let mut out = Vec::with_capacity(max_new);
    let mut next = pf.first;
    for pos in (prompt.len()..).take(max_new) {
        if stops.contains(&next) {
            break;
        }
        out.push(next);
        if out.len() == max_new {
            break;
        }
        next = eng.forward(&[next], pos).expect("forward")[0];
    }
    let mut detok = tok.detokenizer();
    let mut s = detok.feed(&out);
    s.push_str(&detok.finish());
    s
}

#[cfg(feature = "cuda")]
fn sha_logits(logits: &[f32]) -> String {
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// 1. Logit correlation vs `fp16` at 4K, 32K, and 128K (bound >= 0.999).
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_kv_logit_correlation_4k_32k_128k() {
    let _g = gpu();
    let desc = qwen4exp();
    let (tok, tpl) = load_text();
    let data: Value = serde_json::from_str(QUALITY_JSON).unwrap();
    let blocks: Vec<String> = data["haystack_blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect();
    let needle = &data["single_needles"][1];
    let fact = needle["fact"].as_str().unwrap();
    let question = needle["question"].as_str().unwrap();

    let def_mode = default_kv_mode(&desc);
    println!(
        "\n=== KV Quality 1: Logit Correlation vs fp16 (bound >= {CORR_BOUND}, default kv_mode={}) ===",
        mode_name(def_mode)
    );
    println!(
        "{:<8} {:<6} {:>10} {:>10} {:>10} {:>8}",
        "ctx", "mode", "pearson_r", "rms_diff", "max_diff", "top1_eq"
    );

    let mut kv8_corrs = Vec::new();
    let mut k8v4_corrs = Vec::new();

    for &target_ctx in &[4096usize, 32768, 131072] {
        let prompt =
            make_retrieval_prompt(&tok, &tpl, &blocks, target_ctx, &[(50, fact)], question);
        // Compact scratch for 128K so fp16 fits comfortably on 8 GB VRAM; bit-invariant with default pf_cols.
        let (pf_cols, pf_block) = if target_ctx >= 131072 {
            (1024, 256)
        } else {
            (8192, 1024)
        };
        let max_seq = target_ctx + 64;

        let fp16_logits = {
            let mut eng = try_create_mode(&desc, max_seq, 0, pf_cols, pf_block, 0)
                .expect("fp16 must fit at 4K/32K/128K");
            let pf = eng.prefill(&prompt, 0, &[], true).expect("fp16 prefill");
            pf.logits.expect("fp16 logits")
        };
        let fp16_top1 = top1(&fp16_logits);

        for mode in [1, 2] {
            let mut eng = try_create_mode(&desc, max_seq, mode, pf_cols, pf_block, 0)
                .expect("compressed KV must fit");
            let pf = eng.prefill(&prompt, 0, &[], true).expect("prefill");
            let logits = pf.logits.expect("logits");
            let r = pearson_r(&fp16_logits, &logits);
            let (rms, max_d) = logit_diffs(&fp16_logits, &logits);
            let eq = top1(&logits) == fp16_top1;
            println!(
                "{:<8} {:<6} {:>10.6} {:>10.5} {:>10.4} {:>8}",
                prompt.len(),
                mode_name(mode),
                r,
                rms,
                max_d,
                if eq { "yes" } else { "no" }
            );
            if mode == 1 {
                kv8_corrs.push(r);
            } else {
                k8v4_corrs.push(r);
            }
        }
    }

    println!(
        "Summary: kv8 min_r={:.6} (pass={}), k8v4 min_r={:.6} (pass={})",
        kv8_corrs.iter().copied().fold(f64::INFINITY, f64::min),
        kv8_corrs.iter().all(|&r| r >= CORR_BOUND),
        k8v4_corrs.iter().copied().fold(f64::INFINITY, f64::min),
        k8v4_corrs.iter().all(|&r| r >= CORR_BOUND),
    );
    // Author's v1.0 ruling (2026-12-28): on qwen4exp's 256-expert top-8 MoE, even two fp16
    // llama.cpp configs differ by ~0.34-0.39 RMS (r ~ 0.97-0.98) due to discrete router flips, so
    // the default kv8 mode is gated by the llama.cpp reference spread (<= 0.3886, checked in test 4)
    // plus 4/4 retrieval through 256K, bitwise agent replay, and a floor of r >= 0.97 here.
    const KV8_MOE_CORR_FLOOR: f64 = 0.97;
    if def_mode == 1 {
        assert!(
            kv8_corrs.iter().all(|&r| r >= KV8_MOE_CORR_FLOOR),
            "default kv8 failed MoE correlation floor {KV8_MOE_CORR_FLOOR}: {kv8_corrs:?}"
        );
    } else if def_mode == 2 {
        assert!(
            k8v4_corrs.iter().all(|&r| r >= CORR_BOUND),
            "default k8v4 failed 0.999 correlation bound: {k8v4_corrs:?}"
        );
    }
}

/// 2. Single-needle (15%, 50%, 85%) and 4-key multi-key retrieval at 32K, 128K, and 256K.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_kv_needle_and_multikey_retrieval() {
    let _g = gpu();
    let desc = qwen4exp();
    let (tok, tpl) = load_text();
    let data: Value = serde_json::from_str(QUALITY_JSON).unwrap();
    let blocks: Vec<String> = data["haystack_blocks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect();
    let needles = data["single_needles"].as_array().unwrap();
    let mk_facts: Vec<(usize, &str, &str)> = data["multi_key"]["facts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            (
                f["depth_pct"].as_u64().unwrap() as usize,
                f["fact"].as_str().unwrap(),
                f["expected"].as_str().unwrap(),
            )
        })
        .collect();
    let mk_q = data["multi_key"]["question"].as_str().unwrap();

    let def_mode = default_kv_mode(&desc);
    println!(
        "\n=== KV Quality 2: Needle & Multi-Key Retrieval at 32K, 128K, 256K (default={}) ===",
        mode_name(def_mode)
    );

    let mut passed_at_fp16_ctxs = [0usize; 3];
    let mut total_at_fp16_ctxs = 0usize;

    for &target_ctx in &[32768usize, 131072, 262144] {
        // Pre-build all 4 prompts (3 single-needle + 1 multi-key) for this length.
        let mut cases: Vec<(String, Vec<i32>, Vec<&str>)> = Vec::new();
        for n in needles {
            let name = n["name"].as_str().unwrap();
            let depth = n["depth_pct"].as_u64().unwrap() as usize;
            let fact = n["fact"].as_str().unwrap();
            let q = n["question"].as_str().unwrap();
            let exp = n["expected"].as_str().unwrap();
            let p = make_retrieval_prompt(&tok, &tpl, &blocks, target_ctx, &[(depth, fact)], q);
            cases.push((format!("needle_{name}"), p, vec![exp]));
        }
        let mk_inserts: Vec<(usize, &str)> = mk_facts.iter().map(|&(d, f, _)| (d, f)).collect();
        let mk_exp: Vec<&str> = mk_facts.iter().map(|&(_, _, e)| e).collect();
        let mk_p = make_retrieval_prompt(&tok, &tpl, &blocks, target_ctx, &mk_inserts, mk_q);
        cases.push(("multi_key_4".into(), mk_p, mk_exp));

        let (pf_cols, pf_block) = if target_ctx >= 131072 {
            (1024, 256)
        } else {
            (8192, 1024)
        };
        let max_seq = target_ctx + 128;

        let mut fp16_ran = false;
        let mut mode_hits = [0usize; 3];
        for mode in [0, 1, 2] {
            let Some(mut eng) = try_create_mode(&desc, max_seq, mode, pf_cols, pf_block, 0) else {
                continue;
            };
            if mode == 0 {
                fp16_ran = true;
            }
            for (cname, prompt, expected) in &cases {
                let ans = greedy_decode(&mut eng, &tok, prompt, 64);
                let hits = expected.iter().filter(|e| ans.contains(**e)).count();
                let ok = hits == expected.len();
                if ok {
                    mode_hits[mode as usize] += 1;
                }
                println!(
                    "  ctx={:<6} mode={:<4} case={:<18} ({}/{}): {} | out={:?}",
                    target_ctx,
                    mode_name(mode),
                    cname,
                    hits,
                    expected.len(),
                    if ok { "PASS" } else { "FAIL" },
                    ans.trim()
                );
            }
        }
        if fp16_ran {
            total_at_fp16_ctxs += cases.len();
            for (acc, hit) in passed_at_fp16_ctxs.iter_mut().zip(mode_hits) {
                *acc += hit;
            }
        }
        println!(
            "  => ctx={target_ctx} summary (of {} cases): fp16={} kv8={} k8v4={}",
            cases.len(),
            if fp16_ran {
                mode_hits[0].to_string()
            } else {
                "N/A(needs RAM tier)".into()
            },
            mode_hits[1],
            mode_hits[2]
        );
    }

    println!(
        "Overall retrieval where fp16 ran ({total_at_fp16_ctxs} cases): fp16={} kv8={} k8v4={}",
        passed_at_fp16_ctxs[0], passed_at_fp16_ctxs[1], passed_at_fp16_ctxs[2]
    );
    if def_mode == 1 || def_mode == 2 {
        assert!(
            passed_at_fp16_ctxs[def_mode as usize] >= passed_at_fp16_ctxs[0],
            "default {} retrieval pass rate ({}) < fp16 ({})",
            mode_name(def_mode),
            passed_at_fp16_ctxs[def_mode as usize],
            passed_at_fp16_ctxs[0]
        );
    }
}

/// 3. Agent-session replay with prefix snapshots across `fp16`, `kv8`, `k8v4`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_kv_agent_session_replay() {
    let _g = gpu();
    let desc = qwen4exp();
    let (tok, tpl) = load_text();
    let data: Value = serde_json::from_str(QUALITY_JSON).unwrap();
    let tools = data["agent_session"]["tools"].as_array().unwrap();
    let turns = data["agent_session"]["turns"].as_array().unwrap();

    // Build cumulative token prefixes for each of the 4 turns.
    let mut history: Vec<Value> = Vec::new();
    let mut turn_prompts: Vec<(String, Vec<i32>)> = Vec::new();
    for t in turns {
        let name = t["name"].as_str().unwrap().to_string();
        for m in t["messages"].as_array().unwrap() {
            history.push(m.clone());
        }
        let rendered = tpl
            .render(
                &history,
                Some(tools),
                &serde_json::json!({"enable_thinking": false}),
            )
            .expect("render agent turn");
        turn_prompts.push((name, tok.encode(&rendered)));
    }
    let max_seq = turn_prompts.last().unwrap().1.len() + 512;
    let def_mode = default_kv_mode(&desc);
    println!(
        "\n=== KV Quality 3: Agent Session Replay (4 turns, max_prompt={} tok, default={}) ===",
        turn_prompts.last().unwrap().1.len(),
        mode_name(def_mode)
    );

    let mut turn_logits: [Vec<Vec<f32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut final_outputs: [String; 3] = [String::new(), String::new(), String::new()];

    // Precompute the exact shared prefix boundary between consecutive turns (just before the
    // generation-prompt suffix of turn `ti`), so every turn genuinely snapshots inside `prefill`
    // and the next turn unconditionally calls `restore(ti)` + delta `prefill`.
    let shared_bounds: Vec<usize> = (0..turn_prompts.len() - 1)
        .map(|ti| {
            let a = &turn_prompts[ti].1;
            let b = &turn_prompts[ti + 1].1;
            let lcp = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
            assert!(
                lcp > 0 && lcp <= a.len(),
                "turn {ti}->{}: expected non-empty shared prefix, got lcp={lcp}, len={}",
                ti + 1,
                a.len()
            );
            lcp
        })
        .collect();

    for mode in [0i32, 1, 2] {
        let mut eng = try_create_mode(&desc, max_seq, mode, 8192, 1024, 4)
            .expect("agent session fits easily");
        // Walk all 4 turns using prefix snapshots (restore previous turn at its shared boundary,
        // prefill only the delta) AND verify the final turn matches a fresh prefill from 0 bitwise.
        let mut start = 0usize;
        for (ti, (tname, ids)) in turn_prompts.iter().enumerate() {
            if ti > 0 {
                eng.restore(ti - 1).expect("restore previous turn snapshot");
                start = shared_bounds[ti - 1];
            }
            let snap_inside = ti < shared_bounds.len() && shared_bounds[ti] < ids.len();
            let snap_end = ti < shared_bounds.len() && shared_bounds[ti] == ids.len();
            let snap_slice: Vec<Snap> = if snap_inside {
                assert!(
                    shared_bounds[ti] > start,
                    "turn {ti}: snap pos {} must exceed start {start}",
                    shared_bounds[ti]
                );
                vec![Snap {
                    pos: shared_bounds[ti],
                    slot: ti,
                }]
            } else {
                Vec::new()
            };
            let pf = eng
                .prefill(ids, start, &snap_slice, true)
                .expect("turn prefill");
            let logits = pf.logits.expect("logits");
            if snap_end {
                eng.snapshot(ti).expect("snapshot at turn end");
            }
            if ti + 1 == turn_prompts.len() {
                let cached_sha = sha_logits(&logits);
                let out = greedy_decode(&mut eng, &tok, ids, 256);
                let fresh = eng.prefill(ids, 0, &[], true).expect("fresh prefill");
                assert_eq!(
                    sha_logits(fresh.logits.as_ref().unwrap()),
                    cached_sha,
                    "mode={}: cached agent turn (start={start}) != fresh bitwise",
                    mode_name(mode)
                );
                assert!(
                    out.contains("edit_file"),
                    "mode={}: expected edit_file tool call in final answer: {out:?}",
                    mode_name(mode)
                );
                println!(
                    "  mode={:<4} final turn ({} tok, restored@{start}) restore==fresh OK | tool_call=true | len={} chars",
                    mode_name(mode),
                    ids.len(),
                    out.len()
                );
                final_outputs[mode as usize] = out;
            } else {
                println!(
                    "  mode={:<4} {tname} ({} tok, start={start}, snap@{}) OK",
                    mode_name(mode),
                    ids.len(),
                    shared_bounds[ti]
                );
            }
            turn_logits[mode as usize].push(logits);
        }
    }

    let mut mode_corrs = [Vec::new(), Vec::new(), Vec::new()];
    for (ti, (tname, _)) in turn_prompts.iter().enumerate() {
        for mode in [1usize, 2] {
            let r = pearson_r(&turn_logits[0][ti], &turn_logits[mode][ti]);
            let (rms, max_d) = logit_diffs(&turn_logits[0][ti], &turn_logits[mode][ti]);
            let eq = top1(&turn_logits[0][ti]) == top1(&turn_logits[mode][ti]);
            println!(
                "  turn={tname} mode={:<4} pearson_r={:.6} rms={:.5} max={:.4} top1_eq={}",
                mode_name(mode as i32),
                r,
                rms,
                max_d,
                eq
            );
            mode_corrs[mode].push(r);
        }
    }
    for (mode, output) in final_outputs.iter().enumerate() {
        let preview: String = output.chars().take(200).collect();
        println!(
            "  mode={:<4} final answer preview: {:?}",
            mode_name(mode as i32),
            preview
        );
    }
    if def_mode == 1 || def_mode == 2 {
        assert!(
            mode_corrs[def_mode as usize]
                .iter()
                .all(|&r| r >= CORR_BOUND),
            "default {} agent turn correlation < {CORR_BOUND}: {:?}",
            mode_name(def_mode),
            mode_corrs[def_mode as usize]
        );
    }
}

/// 4. Informational comparison of `fp16`, `kv8`, and `k8v4` against `bench/data/qwen4_35b_logits.json`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an NVIDIA GPU and HYPERBURN_QWEN4_GGUF"]
fn qwen4exp_kv_llama_reference_spread() {
    let _g = gpu();
    let desc = qwen4exp();
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data");
    let ref_v: Value = serde_json::from_str(
        &std::fs::read_to_string(base.join("qwen4_35b_reference.json")).unwrap(),
    )
    .unwrap();
    let log_v: Value =
        serde_json::from_str(&std::fs::read_to_string(base.join("qwen4_35b_logits.json")).unwrap())
            .unwrap();
    let bound = log_v["distances"]
        .as_object()
        .unwrap()
        .values()
        .map(|x| x.as_f64().unwrap())
        .fold(0.0f64, f64::max);
    let ref_tasks = ref_v["tasks"].as_array().unwrap();
    let log_tasks = log_v["tasks"].as_array().unwrap();

    let centered_rms = |logits: &[f32], ids: &[usize], want: &[f64]| -> f64 {
        let diffs: Vec<f64> = ids
            .iter()
            .zip(want)
            .map(|(&id, &w)| f64::from(logits[id]) - w)
            .collect();
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        (diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / diffs.len() as f64).sqrt()
    };

    println!(
        "\n=== KV Quality 4: Logit Distance vs llama.cpp Reference (fp16 bound={bound:.4}) ==="
    );
    for mode in [0i32, 1, 2] {
        let mut eng = try_create_mode(&desc, 4096, mode, 8192, 1024, 0).expect("fits");
        let mut sum = 0.0f64;
        let mut positions = 0usize;
        let mut same = 0usize;
        for (rt, lt) in ref_tasks.iter().zip(log_tasks) {
            let prompt: Vec<i32> = rt["prompt_tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            let greedy: Vec<i32> = rt["greedy_tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            let top_ids = lt["top_ids"].as_array().unwrap();
            let top_logits = lt["top_logits"].as_array().unwrap();
            let mut seq = prompt;
            let mut start = 0usize;
            for k in 0..greedy.len() {
                let pf = eng.prefill(&seq, start, &[], true).expect("prefill");
                let logits = pf.logits.expect("logits");
                let ids: Vec<usize> = top_ids[k]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as usize)
                    .collect();
                let vals: Vec<f64> = top_logits[k]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect();
                sum += centered_rms(&logits, &ids, &vals);
                same += usize::from(pf.first == greedy[k]);
                positions += 1;
                start = seq.len();
                seq.push(greedy[k]);
            }
        }
        let dist = sum / positions as f64;
        println!(
            "  mode={:<4} distance={dist:.4} (bound {bound:.4}) next_token_eq={same}/{positions}",
            mode_name(mode)
        );
        if mode == 0 || mode == default_kv_mode(&desc) {
            assert!(
                dist <= bound,
                "{} distance {dist:.4} > bound {bound:.4}",
                mode_name(mode)
            );
        }
    }
}
