//! The suites that drive one engine through [`PrefixCache`], as an agent session does.

use super::{decode_tps, geomean, round, speculation};
use anyhow::{Result, bail};
use hyperburn_runtime::{GenOutput, GenRequest, PrefixCache};
use hyperburn_sys::engine::Engine;
use serde_json::{Value, json};
use std::ops::ControlFlow;

pub(super) struct AgentReport {
    pub(super) turns: Vec<Value>,
    pub(super) first_6k_ms: f64,
    pub(super) followup_150_ms: f64,
    pub(super) followup_750_ms: f64,
    pub(super) decode_tps_geomean: f64,
    pub(super) speculation: Option<Value>,
}

/// Runs the 3-turn agent-session suite (`first_6k`, `followup_150`, `followup_750`) through
/// [`PrefixCache`] so follow-ups reuse the prior turn's snapshot and only prefill their new tail.
pub(super) fn run_agent_suite<E: Engine>(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::bench::tests::toy_engine;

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
}
