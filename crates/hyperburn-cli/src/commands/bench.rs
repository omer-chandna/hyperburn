use crate::model_source::CliModelSource;
use crate::{commands, paths};
use anyhow::{Context, Result, bail};
use clap::Parser;
use hyperburn_runtime::{Costs, GenOutput, GenRequest, PrefixCache, SpecStats, generate_with};
use hyperburn_server::placement::{PlaceRequest, place};
use hyperburn_server::settings::{ram_margin, settings};
use hyperburn_sys::engine::{Engine, Tunable};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::cell::OnceCell;
use std::ops::ControlFlow;
use std::path::PathBuf;

/// The six coding prompts, as `bench/llama_baseline.py` and qwen-coder-kernel's
/// `decode_bench.py` use them.
const CODING_PROMPTS: &str = include_str!("../../../../bench/data/coding_prompts.json");
/// Embedded technical haystack blocks used to build deterministic long / agent-session prompts.
const KV_QUALITY_DATA: &str = include_str!("../../../../bench/data/kv_quality.json");

/// The context the speed baseline ran at (`decode_bench.py --ctx 32768`).
const CTX: usize = 32768;
/// Prompt tokens of the warm-up run before each task, and the tokens it generates.
const WARMUP_PROMPT: usize = 64;
const WARMUP_NEW: usize = 8;
/// Default generation lengths for the `agent` and `long` suites.
const AGENT_FIRST_TOKENS: usize = 6144;
const AGENT_FOLLOWUP_150: usize = 150;
const AGENT_FOLLOWUP_750: usize = 750;
const AGENT_N_GEN: usize = 128;
const LONG_N_GEN: usize = 128;

/// Measure decode and prompt speed on a model with the `coding`, `agent`, or `long` suite.
#[derive(Parser)]
pub struct Args {
    /// A name from `hyperburn models`, a catalog id of a downloaded model, or the absolute path of a
    /// `.gguf` file.
    model: String,
    /// The benchmark suite (`coding`, `agent`, or `long`).
    #[arg(long, default_value = "coding", value_parser = ["coding", "agent", "long"])]
    suite: String,
    /// Runs per prompt; best decode speed (`coding`/`long`) or lowest prompt latency (`agent`) counts.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..))]
    reps: u32,
    /// Write the results (per task speed and generated tokens) to this JSON file.
    #[arg(long)]
    output: Option<PathBuf>,
    /// RAM for the experts' RAM tier, in GB (models with routed experts), pinned and ordinary memory
    /// together. Default: the RAM available at load minus `memory.ram_safety_gb` and what the engine
    /// takes for itself. The tier gets less if it would leave less than that margin free.
    #[arg(long, value_name = "GB", value_parser = commands::parse_ram_budget)]
    ram_budget: Option<u64>,
    /// Context length in tokens (default: 32768).
    #[arg(long, default_value_t = CTX)]
    ctx: usize,
    /// Run with the engine's default settings, whatever `hyperburn tune` has found.
    #[arg(long)]
    untuned: bool,
    /// Set one of the engine's settings, over what `hyperburn tune` has found (repeatable), e.g.
    /// `--set cpu_threads=4`.
    #[arg(long, value_name = "NAME=VALUE", value_parser = parse_setting)]
    set: Vec<(String, i32)>,
}

fn parse_setting(s: &str) -> Result<(String, i32), String> {
    s.split_once('=')
        .and_then(|(name, value)| Some((name.trim().to_string(), value.trim().parse().ok()?)))
        .ok_or_else(|| format!("invalid setting '{s}' (expected NAME=NUMBER)"))
}

/// The settings that differ from the engine's defaults, by name.
fn changed(tunables: &[Tunable], values: &[i32]) -> Map<String, Value> {
    tunables
        .iter()
        .zip(values)
        .filter(|(t, v)| t.default != **v)
        .map(|(t, v)| (t.name.clone(), json!(v)))
        .collect()
}

#[derive(Deserialize)]
struct Suite {
    n_gen: usize,
    tasks: Vec<Task>,
}

#[derive(Deserialize)]
struct Task {
    name: String,
    messages: Vec<Value>,
}

/// Decode tok/s as qwen-coder-kernel reports it: the tokens after the first, over the decode time.
fn decode_tps(out: &GenOutput) -> f64 {
    (out.tokens.len() - 1) as f64 * 1000.0 / out.decode_ms
}

fn geomean(xs: &[f64]) -> f64 {
    (xs.iter().map(|x| x.ln()).sum::<f64>() / xs.len() as f64).exp()
}

/// What speculation did in these runs: drafts, how many were right, the kinds of rounds, and where a round's time went.
/// `None` if there were no rounds.
fn speculation(runs: &[GenOutput]) -> Option<Value> {
    let sum = |f: fn(&SpecStats) -> f64| runs.iter().map(|r| f(&r.stats)).sum::<f64>();
    let rounds = sum(|s| s.rounds as f64);
    if rounds == 0.0 {
        return None;
    }
    let drafted = sum(|s| s.drafted as f64);
    let share = |n: f64, of: f64| round(if of > 0.0 { n / of } else { 0.0 }, 3);
    let lookup = sum(|s| s.lookup_rounds as f64);
    let plain = sum(|s| s.plain_rounds as f64);
    let [first, chain, verify] = [
        sum(|s| s.first_ms),
        sum(|s| s.chain_ms),
        sum(|s| s.verify_ms),
    ];
    let total: f64 = runs.iter().map(|r| r.decode_ms).sum();
    Some(json!({
        "mean_draft": share(drafted, rounds),
        "acceptance": share(sum(|s| s.accepted as f64), drafted),
        "lookup_acceptance": share(sum(|s| s.lookup_accepted as f64), sum(|s| s.lookup_drafted as f64)),
        "plain_rounds": share(plain, rounds),
        "mtp_rounds": share((rounds - plain - lookup).max(0.0), rounds),
        "lookup_rounds": share(lookup, rounds),
        "gate_rounds": share(sum(|s| s.gate_rounds as f64), rounds),
        "gate_rejects": share(sum(|s| s.gate_rejects as f64), rounds),
        "first_ms": share(first, rounds),
        "chain_ms": share(chain, rounds),
        "verify_ms": share(verify, rounds),
        "host_ms": share(total - first - chain - verify, rounds),
    }))
}

fn round(x: f64, places: i32) -> f64 {
    let k = 10f64.powi(places);
    (x * k).round() / k
}

#[derive(Deserialize)]
struct KvQualityData {
    haystack_blocks: Vec<String>,
}

/// Encodes deterministic technical prose from `bench/data/kv_quality.json` as a single user
/// message with uniquely numbered sections into `target` token ids for the `agent` and `long`
/// suites, preserving the chat template's opening and closing tokens without repeating them.
fn encode_haystack_tokens(gguf: &std::path::Path, target: usize) -> Result<Vec<i32>> {
    if target == 0 {
        bail!("haystack target length must be non-zero");
    }
    let data: KvQualityData =
        serde_json::from_str(KV_QUALITY_DATA).context("the embedded kv_quality haystack")?;
    if data.haystack_blocks.is_empty() {
        bail!("embedded kv_quality haystack has no blocks");
    }
    let build_text = |n_sections: usize| {
        let mut text = String::new();
        for s in 0..n_sections {
            let blk = &data.haystack_blocks[s % data.haystack_blocks.len()];
            text.push_str(&format!("=== Section {:04} ===\n{blk}\n\n", s + 1));
        }
        text
    };
    let probe_sections = data.haystack_blocks.len();
    let probe_msgs = [json!({"role": "user", "content": build_text(probe_sections)})];
    let empty_msgs = [json!({"role": "user", "content": ""})];
    let mut encoded = commands::encode(
        gguf,
        [
            ("empty", empty_msgs.as_slice()),
            ("probe", probe_msgs.as_slice()),
        ]
        .into_iter(),
    )?;
    let probe = encoded.pop().context("encoding haystack probe")?;
    let empty = encoded.pop().context("encoding empty user template")?;
    if probe.is_empty() {
        bail!("haystack prompt encoded to 0 tokens");
    }
    // Find the common suffix (assistant generation prompt) shared by the empty and populated
    // messages so truncation preserves a clean generation boundary at the end of the prompt.
    let suffix_len = empty
        .iter()
        .rev()
        .zip(probe.iter().rev())
        .take_while(|(a, b)| a == b)
        .count()
        .min(target.saturating_sub(1));
    let mut full = probe;
    if full.len() < target {
        let body_toks = full.len().saturating_sub(empty.len()).max(1);
        let need_body = target.saturating_sub(empty.len());
        let mut n_sections = (need_body * probe_sections).div_ceil(body_toks) + probe_sections;
        loop {
            let msgs = [json!({"role": "user", "content": build_text(n_sections)})];
            full = commands::encode(gguf, std::iter::once(("haystack", msgs.as_slice())))?
                .into_iter()
                .next()
                .context("encoding haystack prompt")?;
            if full.len() >= target {
                break;
            }
            n_sections = n_sections
                .saturating_mul(2)
                .max(n_sections + probe_sections);
        }
    }
    let body_keep = target - suffix_len;
    let mut out = Vec::with_capacity(target);
    out.extend_from_slice(&full[..body_keep]);
    out.extend_from_slice(&full[full.len() - suffix_len..]);
    Ok(out)
}

struct AgentReport {
    turns: Vec<Value>,
    first_6k_ms: f64,
    followup_150_ms: f64,
    followup_750_ms: f64,
    decode_tps_geomean: f64,
    speculation: Option<Value>,
}

/// Runs the 3-turn agent-session suite (`first_6k`, `followup_150`, `followup_750`) through
/// [`PrefixCache`] so follow-ups reuse the prior turn's snapshot and only prefill their new tail.
fn run_agent_suite<E: Engine>(
    engine: &mut E,
    first: &[i32],
    delta_150: &[i32],
    delta_750: &[i32],
    n_gen: usize,
    reps: u32,
) -> Result<AgentReport> {
    if reps == 0 {
        bail!("agent suite requires reps >= 1");
    }
    if first.len() < 4 || delta_150.len() < 2 || delta_750.is_empty() {
        bail!("agent suite prompts are too short");
    }
    let snap1 = first.len().saturating_sub(4).max(1);
    let mut turn2 = Vec::with_capacity(snap1 + delta_150.len());
    turn2.extend_from_slice(&first[..snap1]);
    turn2.extend_from_slice(delta_150);
    let snap2 = turn2
        .len()
        .saturating_sub(4)
        .max(snap1 + 1)
        .min(turn2.len() - 1);
    let mut turn3 = Vec::with_capacity(snap2 + delta_750.len());
    turn3.extend_from_slice(&turn2[..snap2]);
    turn3.extend_from_slice(delta_750);

    let turn_specs: [(&str, &[i32], Vec<usize>); 3] = [
        ("first_6k", first, vec![snap1]),
        ("followup_150", &turn2, vec![snap1, snap2]),
        ("followup_750", &turn3, vec![snap1, snap2]),
    ];
    let mut per_turn: [Vec<(GenOutput, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let n_slots = engine.info().n_snapshot_slots;
    for _ in 0..reps {
        let mut cache = PrefixCache::new(n_slots);
        for (idx, (name, prompt, snaps)) in turn_specs.iter().enumerate() {
            let req = GenRequest {
                prompt,
                max_new: n_gen,
                stop: &[],
                reuse: None,
                sampling: None,
            };
            let got = cache.generate(engine, &req, snaps, &mut |_| ControlFlow::Continue(()))?;
            if got.out.tokens.len() < 2 {
                bail!(
                    "agent turn `{name}` produced {} token(s); a speed needs at least 2",
                    got.out.tokens.len()
                );
            }
            if let Some((first_out, _)) = per_turn[idx].first()
                && first_out.tokens != got.out.tokens
            {
                bail!("agent turn `{name}`: two runs generated different tokens");
            }
            per_turn[idx].push((got.out, got.cached_tokens));
        }
    }

    let mut turns = Vec::with_capacity(3);
    let mut best_runs = Vec::with_capacity(3);
    let mut best_tps = Vec::with_capacity(3);
    let mut best_ms = [0.0f64; 3];
    for (idx, (name, prompt, _)) in turn_specs.iter().enumerate() {
        let runs = &per_turn[idx];
        let (best, cached) = runs
            .iter()
            .min_by(|a, b| a.0.prompt_ms.total_cmp(&b.0.prompt_ms))
            .expect("at least one rep");
        let new_toks = prompt.len().saturating_sub(*cached);
        let tps = decode_tps(best);
        let prefill_tps = new_toks as f64 * 1000.0 / best.prompt_ms.max(1e-6);
        let wall_s = (best.prompt_ms + best.decode_ms) / 1000.0;
        println!(
            "{:14} {:5} tok ({:5} cached, {:4} new) | prompt {:6.1} ms ({:7.1} tok/s) | decode {:6.1} tok/s | wall {:5.1} s",
            name,
            prompt.len(),
            cached,
            new_toks,
            best.prompt_ms,
            prefill_tps,
            tps,
            wall_s,
        );
        turns.push(json!({
            "name": name,
            "prompt_tokens": prompt.len(),
            "cached_tokens": cached,
            "new_prompt_tokens": new_toks,
            "prompt_ms": round(best.prompt_ms, 1),
            "prompt_ms_runs": runs.iter().map(|(r, _)| round(r.prompt_ms, 1)).collect::<Vec<_>>(),
            "prefill_tps": round(prefill_tps, 1),
            "decode_tps": round(tps, 2),
            "wall_s": round(wall_s, 2),
            "tokens": best.tokens,
            "speculation": speculation(std::slice::from_ref(best)),
        }));
        best_ms[idx] = best.prompt_ms;
        best_tps.push(tps);
        best_runs.push(best.clone());
    }
    Ok(AgentReport {
        turns,
        first_6k_ms: round(best_ms[0], 1),
        followup_150_ms: round(best_ms[1], 1),
        followup_750_ms: round(best_ms[2], 1),
        decode_tps_geomean: round(geomean(&best_tps), 2),
        speculation: speculation(&best_runs),
    })
}

struct LongReport {
    task: Value,
    decode_tps: f64,
    prefill_tps: f64,
    prompt_ms: f64,
    speculation: Option<Value>,
}

/// Runs the long-context decode benchmark on a single prompt near the configured context limit.
fn run_long_suite<E: Engine>(
    engine: &mut E,
    prompt: &[i32],
    n_gen: usize,
    reps: u32,
) -> Result<LongReport> {
    if reps == 0 {
        bail!("long suite requires reps >= 1");
    }
    if prompt.is_empty() {
        bail!("long suite prompt is empty");
    }
    let mut costs = Costs::default();
    let mut runs = Vec::with_capacity(reps as usize);
    for _ in 0..reps {
        let req = GenRequest {
            prompt,
            max_new: n_gen,
            stop: &[],
            reuse: None,
            sampling: None,
        };
        let out = generate_with(engine, &req, &mut costs, &mut |_| ControlFlow::Continue(()))?;
        if out.tokens.len() < 2 {
            bail!(
                "long task produced {} token(s); a speed needs at least 2",
                out.tokens.len()
            );
        }
        if let Some(first) = runs.first().map(|r: &GenOutput| &r.tokens)
            && *first != out.tokens
        {
            bail!("long task: two runs of the same prompt generated different tokens");
        }
        runs.push(out);
    }
    let best = runs
        .iter()
        .max_by(|a, b| decode_tps(a).total_cmp(&decode_tps(b)))
        .expect("at least one rep");
    let tps = decode_tps(best);
    let prefill_tps = prompt.len() as f64 * 1000.0 / best.prompt_ms.max(1e-6);
    let wall_s = (best.prompt_ms + best.decode_ms) / 1000.0;
    println!(
        "{:12} {:6} tok | decode {:6.1} tok/s | prompt {:7.1} tok/s ({:.1} s) | wall {:5.1} s",
        "long",
        prompt.len(),
        tps,
        prefill_tps,
        best.prompt_ms / 1000.0,
        wall_s
    );
    let spec = speculation(std::slice::from_ref(best));
    let task = json!({
        "name": "long",
        "prompt_tokens": prompt.len(),
        "prompt_ms": round(best.prompt_ms, 1),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(tps, 2),
        "decode_tps_runs": runs.iter().map(|r| round(decode_tps(r), 2)).collect::<Vec<_>>(),
        "wall_s": round(wall_s, 1),
        "tokens": best.tokens,
        "speculation": spec,
    });
    Ok(LongReport {
        task,
        decode_tps: round(tps, 2),
        prefill_tps: round(prefill_tps, 1),
        prompt_ms: round(best.prompt_ms, 1),
        speculation: spec,
    })
}

pub fn run(args: Args) -> Result<()> {
    let cfg = commands::load_config()?;
    let ram_safety = cfg.ram_safety_bytes();
    let catalog = commands::load_catalog()?;
    let source = CliModelSource::from_config(cfg, catalog);
    let spec = commands::resolve(&source, &args.model)?;

    let detected = OnceCell::new();
    let hw = || detected.get_or_init(hyperburn_hw::detect).clone();
    let tune_dir = paths::tune_dir();
    let set = settings(
        &spec.engine,
        &spec.name,
        &spec.gguf,
        &hw,
        (!args.untuned).then_some(tune_dir.as_path()),
        &args.set,
    )
    .map_err(anyhow::Error::msg)?;
    for n in &set.notes {
        eprintln!("{n}");
    }

    // A model with routed experts gets a placement (VRAM cache, RAM tier, file tier); the others
    // are created as before.
    let placed = place(
        &spec.engine,
        &spec.gguf,
        &hw,
        &PlaceRequest {
            ctx: args.ctx,
            tunables: &set.values,
            ram_budget: args.ram_budget,
            ram_safety: ram_margin(&args.set).unwrap_or(ram_safety),
            expert_uses: set.expert_uses.as_deref(),
            ..PlaceRequest::default()
        },
    )
    .map_err(|e| anyhow::anyhow!("cannot load `{}`: {e}", spec.name))?;
    let mut engine = match &placed {
        None => spec.engine.create(&spec.gguf, args.ctx, &set.values),
        Some(p) => {
            eprintln!("placement: {}", p.plan);
            for n in &p.plan.notes {
                eprintln!("note: {n}");
            }
            spec.engine.create_with(
                &spec.gguf,
                p.plan.ctx as usize,
                &p.tunables,
                Some(&p.placement),
                Some(p.io.clone()),
            )
        }
    }
    .with_context(|| format!("cannot load `{}`", spec.name))?;
    if let Ok(st) = engine.expert_stats() {
        eprintln!("{}", st.ram_tier());
    }
    let settings = changed(
        &spec.engine.tunables(),
        placed.as_ref().map_or(&set.values, |p| &p.tunables),
    );
    println!(
        "settings: {}; experts placed by {}",
        if settings.is_empty() {
            "the defaults".to_string()
        } else {
            Value::from(settings.clone()).to_string()
        },
        if set.expert_uses.is_some() {
            "measured use"
        } else {
            "number"
        }
    );

    let (mut doc, drafts) = match args.suite.as_str() {
        "coding" => {
            let suite: Suite =
                serde_json::from_str(CODING_PROMPTS).context("the embedded prompt suite")?;
            let prompts = commands::encode(
                &spec.gguf,
                suite
                    .tasks
                    .iter()
                    .map(|t| (t.name.as_str(), t.messages.as_slice())),
            )?;
            let mut costs = Costs::default();
            let mut go = |e: &mut _, prompt: &[i32], max_new: usize| -> Result<GenOutput> {
                let req = GenRequest {
                    prompt,
                    max_new,
                    stop: &[],
                    reuse: None,
                    sampling: None,
                };
                Ok(generate_with(e, &req, &mut costs, &mut |_| {
                    ControlFlow::Continue(())
                })?)
            };
            let mut rows = Vec::new();
            let mut best_tps = Vec::new();
            let mut best_runs = Vec::new();
            for (task, prompt) in suite.tasks.iter().zip(&prompts) {
                go(
                    &mut engine,
                    &prompt[..prompt.len().min(WARMUP_PROMPT)],
                    WARMUP_NEW,
                )?;
                let mut runs = Vec::new();
                for _ in 0..args.reps {
                    let out = go(&mut engine, prompt, suite.n_gen)?;
                    if out.tokens.len() < 2 {
                        bail!(
                            "task `{}` produced {} token(s); a speed needs at least 2",
                            task.name,
                            out.tokens.len()
                        );
                    }
                    if let Some(first) = runs.first().map(|r: &GenOutput| &r.tokens)
                        && *first != out.tokens
                    {
                        bail!(
                            "task `{}`: two runs of the same prompt generated different tokens",
                            task.name
                        );
                    }
                    runs.push(out);
                }
                let best = runs
                    .iter()
                    .max_by(|a, b| decode_tps(a).total_cmp(&decode_tps(b)))
                    .expect("at least one rep");
                let tps = decode_tps(best);
                let prefill_tps = prompt.len() as f64 * 1000.0 / best.prompt_ms;
                let wall_s = (best.prompt_ms + best.decode_ms) / 1000.0;
                println!(
                    "{:12} {:5} tok | decode {:6.1} tok/s | prompt {:7.1} tok/s | wall {:5.1} s",
                    task.name,
                    prompt.len(),
                    tps,
                    prefill_tps,
                    wall_s
                );
                rows.push(json!({
                    "name": task.name,
                    "prompt_tokens": prompt.len(),
                    "decode_tps": round(tps, 2),
                    "decode_tps_runs": runs.iter().map(|r| round(decode_tps(r), 2)).collect::<Vec<_>>(),
                    "prefill_tps": round(prefill_tps, 1),
                    "wall_s": round(wall_s, 1),
                    "tokens": best.tokens,
                    "speculation": speculation(std::slice::from_ref(best)),
                }));
                best_tps.push(tps);
                best_runs.push(best.clone());
            }
            let mean = geomean(&best_tps);
            println!("geometric mean decode: {mean:.1} tok/s");
            let drafts = speculation(&best_runs);
            let doc = json!({
                "model": spec.name,
                "engine": spec.engine.name(),
                "suite": args.suite,
                "ctx": engine.info().max_seq,
                "settings": settings,
                "placed_by_use": set.expert_uses.is_some(),
                "n_gen": suite.n_gen,
                "reps": args.reps,
                "tasks": rows,
                "decode_tps_geomean": round(mean, 2),
                "speculation": drafts,
            });
            (doc, drafts)
        }
        "agent" => {
            let max_seq = engine.info().max_seq;
            let need_min =
                AGENT_FIRST_TOKENS + AGENT_FOLLOWUP_150 + AGENT_FOLLOWUP_750 + AGENT_N_GEN;
            if max_seq < need_min {
                bail!("agent suite needs ctx >= {need_min}, engine loaded with {max_seq}");
            }
            let toks = encode_haystack_tokens(
                &spec.gguf,
                AGENT_FIRST_TOKENS + AGENT_FOLLOWUP_150 + AGENT_FOLLOWUP_750,
            )?;
            let first = &toks[..AGENT_FIRST_TOKENS];
            let d150 = &toks[AGENT_FIRST_TOKENS..AGENT_FIRST_TOKENS + AGENT_FOLLOWUP_150];
            let d750 = &toks[AGENT_FIRST_TOKENS + AGENT_FOLLOWUP_150..];
            // Warm up caches on a short prefix before measuring reps.
            let warm_req = GenRequest {
                prompt: &first[..WARMUP_PROMPT],
                max_new: WARMUP_NEW,
                stop: &[],
                reuse: None,
                sampling: None,
            };
            let mut warm_costs = Costs::default();
            generate_with(&mut engine, &warm_req, &mut warm_costs, &mut |_| {
                ControlFlow::Continue(())
            })?;
            let rep = run_agent_suite(&mut engine, first, d150, d750, AGENT_N_GEN, args.reps)?;
            println!(
                "agent summary: first_6k {:.1} ms | followup_150 {:.1} ms | followup_750 {:.1} ms | decode geomean {:.1} tok/s",
                rep.first_6k_ms, rep.followup_150_ms, rep.followup_750_ms, rep.decode_tps_geomean
            );
            let doc = json!({
                "model": spec.name,
                "engine": spec.engine.name(),
                "suite": args.suite,
                "ctx": max_seq,
                "settings": settings,
                "placed_by_use": set.expert_uses.is_some(),
                "n_gen": AGENT_N_GEN,
                "reps": args.reps,
                "turns": rep.turns,
                "first_6k_ms": rep.first_6k_ms,
                "followup_150_ms": rep.followup_150_ms,
                "followup_750_ms": rep.followup_750_ms,
                "decode_tps_geomean": rep.decode_tps_geomean,
                "speculation": rep.speculation,
            });
            (doc, rep.speculation)
        }
        "long" => {
            let max_seq = engine.info().max_seq;
            let target = if max_seq >= 262_144 {
                260_000
            } else if max_seq >= 32_768 {
                32_000
            } else {
                max_seq.saturating_sub(LONG_N_GEN + 64).max(64)
            };
            if target + LONG_N_GEN > max_seq {
                bail!(
                    "long suite needs ctx >= {}, engine loaded with {max_seq}",
                    target + LONG_N_GEN
                );
            }
            let prompt = encode_haystack_tokens(&spec.gguf, target)?;
            let rep = run_long_suite(&mut engine, &prompt, LONG_N_GEN, args.reps)?;
            let doc = json!({
                "model": spec.name,
                "engine": spec.engine.name(),
                "suite": args.suite,
                "ctx": max_seq,
                "settings": settings,
                "placed_by_use": set.expert_uses.is_some(),
                "n_gen": LONG_N_GEN,
                "reps": args.reps,
                "tasks": [rep.task],
                "prompt_ms": rep.prompt_ms,
                "prefill_tps": rep.prefill_tps,
                "decode_tps": rep.decode_tps,
                "speculation": rep.speculation,
            });
            (doc, rep.speculation)
        }
        other => bail!("unknown suite `{other}`"),
    };
    if let Some(s) = &drafts {
        let pct = |k: &str| 100.0 * s[k].as_f64().unwrap_or(0.0);
        println!(
            "drafts: {} a round, {:.0}% right; rounds: {:.0}% plain, {:.0}% MTP, {:.0}% lookup ({:.0}% gated, {:.0}% rejected); ms a round: first {}, chain {}, verify {}, host {}",
            s["mean_draft"],
            pct("acceptance"),
            pct("plain_rounds"),
            pct("mtp_rounds"),
            pct("lookup_rounds"),
            pct("gate_rounds"),
            pct("gate_rejects"),
            s["first_ms"],
            s["chain_ms"],
            s["verify_ms"],
            s["host_ms"],
        );
    }
    let stats = engine.expert_stats().ok();
    if let Some(st) = &stats {
        let total_hits: u64 = st.hits.iter().sum();
        let pct = |h: u64| {
            if total_hits > 0 {
                100.0 * h as f64 / total_hits as f64
            } else {
                0.0
            }
        };
        println!(
            "experts: VRAM {:.1}% ({}), RAM {:.1}% ({}, {:.2} GB in), FILE {:.1}% ({}, {:.2} GB in), stall {:.1} ms, CPU {} uses in {:.1} ms, {} promoted",
            pct(st.hits[0]),
            st.hits[0],
            pct(st.hits[1]),
            st.hits[1],
            st.bytes_in[1] as f64 / 1e9,
            pct(st.hits[2]),
            st.hits[2],
            st.bytes_in[2] as f64 / 1e9,
            st.stall_ms,
            st.cpu_uses,
            st.cpu_ms,
            st.promoted,
        );
        if st.predicted + st.direct_reads > 0 {
            println!("{}", st.file_reads());
        }
    }
    if let Some(path) = &args.output {
        if let Some(st) = &stats {
            doc["expert_stats"] = json!({
                "hits": st.hits,
                "bytes_in": st.bytes_in,
                "stall_ms": round(st.stall_ms, 2),
                "cpu_ms": round(st.cpu_ms, 2),
                "cpu_uses": st.cpu_uses,
                "promoted": st.promoted,
                "lookahead_runs": st.lookahead_runs,
                "predicted": st.predicted,
                "predicted_used": st.predicted_used,
                "direct_reads": st.direct_reads,
                "file_waits": st.file_waits,
                "file_wait_ms": round(st.file_wait_ms, 2),
                "ram_pinned_bytes": st.ram_pinned_bytes,
                "ram_pageable_bytes": st.ram_pageable_bytes,
                "layer_hits": st.layer_hits,
            });
        }
        let text = serde_json::to_string_pretty(&doc)? + "\n";
        std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyperburn_sys::engine::builtin_engines;
    use std::path::Path;

    fn toy_engine(max_seq: usize) -> hyperburn_sys::engine::NativeEngine {
        let desc = builtin_engines()
            .into_iter()
            .find(|e| e.name() == "toy")
            .expect("toy");
        desc.create(Path::new("unused.gguf"), max_seq, &[])
            .expect("create toy")
    }

    #[test]
    fn agent_suite_reports_prefix_reuse_on_toy_engine() {
        let mut eng = toy_engine(512);
        let first: Vec<i32> = (1..=64).map(|i| i % 29).collect();
        let d150: Vec<i32> = (0..15).map(|i| (i * 3 + 1) % 29).collect();
        let d750: Vec<i32> = (0..45).map(|i| (i * 5 + 2) % 29).collect();
        let rep = run_agent_suite(&mut eng, &first, &d150, &d750, 8, 2).expect("agent suite");
        assert_eq!(rep.turns.len(), 3);
        assert_eq!(rep.turns[0]["name"], "first_6k");
        assert_eq!(rep.turns[0]["cached_tokens"], 0);
        assert_eq!(rep.turns[0]["new_prompt_tokens"], 64);
        assert_eq!(rep.turns[1]["name"], "followup_150");
        assert_eq!(rep.turns[1]["cached_tokens"], 60);
        assert_eq!(rep.turns[1]["new_prompt_tokens"], 15);
        assert_eq!(rep.turns[2]["name"], "followup_750");
        assert_eq!(rep.turns[2]["cached_tokens"], 71);
        assert_eq!(rep.turns[2]["new_prompt_tokens"], 45);
        assert!(rep.decode_tps_geomean > 0.0);
        assert_eq!(rep.turns[0]["prompt_ms_runs"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn long_suite_reports_prefill_and_decode_on_toy_engine() {
        let mut eng = toy_engine(256);
        let prompt: Vec<i32> = (0..128).map(|i| (i * 7 + 3) % 29).collect();
        let rep = run_long_suite(&mut eng, &prompt, 8, 2).expect("long suite");
        assert_eq!(rep.task["prompt_tokens"], 128);
        assert_eq!(rep.task["decode_tps_runs"].as_array().unwrap().len(), 2);
        assert!(rep.decode_tps > 0.0);
    }
}
