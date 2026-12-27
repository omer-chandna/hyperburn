//! The prefix cache and the server on the real `qwen4exp` / `cuda` engine.
//!
//! Ignored by default: they need an NVIDIA GPU (sm_80 or newer), a `cuda` build, and the Qwen4 35B-A3B
//! `UD-Q4_K_M` GGUF shard 1 named by `TORSION_QWEN4_GGUF`. Run them in a release build:
//! `cargo test -p torsion-server --features cuda --release --test qwen4exp_gpu -- --ignored`.
//!
//! Each holds `GPU` while it runs: one instance fits.
#![cfg(feature = "cuda")]

mod common;

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use common::{post_json, request};
use serde_json::{Value, json};
use torsion_runtime::{Finish, GenRequest, PrefixCache, generate};
use torsion_server::placement::{PlaceRequest, place};
use torsion_server::{AppState, ModelSource, ModelSpec, ServeError, ServerConfig, serve_until};
use torsion_sys::engine::{Engine, EngineDesc, NativeEngine};
use torsion_sys::plugin::CudaPlugin;

static GPU: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn gguf() -> PathBuf {
    std::env::var_os("TORSION_QWEN4_GGUF")
        .map(PathBuf::from)
        .expect("set TORSION_QWEN4_GGUF to shard 1 of the Qwen4 35B-A3B GGUF")
}

fn qwen4exp() -> EngineDesc {
    CudaPlugin::load()
        .expect("torsion_cuda plugin loads")
        .engines()
        .into_iter()
        .find(|d| d.name() == "qwen4exp")
        .expect("the CUDA plugin lists the qwen4exp engine")
}

/// The engine with the default settings, placed as the server places it.
fn create(ctx: usize) -> NativeEngine {
    let desc = qwen4exp();
    let want = PlaceRequest {
        ctx,
        ram_safety: torsion_plan::RAM_SAFETY_BYTES,
        ..PlaceRequest::default()
    };
    let p = place(&desc, &gguf(), &torsion_hw::detect, &want)
        .expect("a placement")
        .expect("the model has experts");
    desc.create_with(
        &gguf(),
        p.plan.ctx as usize,
        &p.tunables,
        Some(&p.placement),
        Some(p.io.clone()),
    )
    .expect("qwen4exp engine creates")
}

/// The tokens of all reference prompts, one after the other.
fn text() -> Vec<i32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/data/qwen4_35b_reference.json");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("the reference"))
        .expect("reference is JSON");
    v["tasks"]
        .as_array()
        .expect("tasks")
        .iter()
        .flat_map(|t| t["prompt_tokens"].as_array().expect("prompt tokens"))
        .map(|t| t.as_i64().expect("token id") as i32)
        .collect()
}

fn req(prompt: &[i32], max_new: usize) -> GenRequest<'_> {
    GenRequest {
        prompt,
        max_new,
        stop: &[],
        reuse: None,
    }
}

/// Agents' requests, one after the other through one cache, get the tokens that each would get from a fresh engine:
/// a session that grows by messages, by one token or not at all, two sessions by turns, one after an unrelated
/// request, and one after a request that was cancelled. Each uses the longest prefix that is still there.
#[tokio::test]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
async fn sessions_through_the_cache_equal_fresh_ones() {
    let _gpu = GPU.lock().await;
    let mut e = create(8192);
    let text = text();
    const NEW: usize = 12;
    let cat = |parts: &[&[i32]]| parts.concat();
    let system = &text[..400];
    let a1 = cat(&[system, &text[1000..1300]]);
    let a2 = cat(&[&a1, &text[1300..1450]]);
    let a3 = cat(&[&a2, &text[1450..1451]]);
    let b1 = cat(&[system, &text[2000..2090]]);
    let b2 = cat(&[&b1, &text[2090..2097]]);
    let other = &text[3000..3500];

    // Prompt, snapshot points, whether it is cancelled after 5 tokens, and the prefix it finds.
    type Request<'a> = (&'a str, &'a [i32], Vec<usize>, bool, usize);
    let requests: Vec<Request> = vec![
        ("a session", &a1, vec![400, 697], false, 0),
        ("the same prompt", &a1, vec![400, 697], false, 697),
        ("new messages", &a2, vec![400, 700, 847], false, 697),
        // With a point where the last prompt ended: one token is left to read, and then none beyond the snapshot.
        ("one more token", &a3, vec![400, 850], false, 847),
        ("that prompt again", &a3, vec![400, 850], false, 850),
        ("without its last token", &a2, vec![400, 847], false, 847),
        ("a second session", &b1, vec![400, 487], false, 400),
        ("cancelled", &b2, vec![400, 490, 494], true, 487),
        ("after that", &b2, vec![400, 490, 494], false, 494),
        ("the first session", &a3, vec![400, 850], false, 400),
        ("and the second", &b2, vec![400, 494], false, 400),
        ("an unrelated prompt", other, vec![100, 497], false, 0),
        ("the first after that", &a2, vec![400, 847], false, 0),
    ];
    let fresh: Vec<Vec<i32>> = requests
        .iter()
        .map(|(_, prompt, ..)| {
            generate(
                &mut e,
                &req(prompt, NEW),
                &mut |_| ControlFlow::Continue(()),
            )
            .expect("fresh")
            .tokens
        })
        .collect();

    let slots = e.info().n_snapshot_slots;
    assert!(slots >= 4, "{slots} slots");
    let mut cache = PrefixCache::new(slots);
    for ((what, prompt, points, cancelled, finds), want) in requests.into_iter().zip(&fresh) {
        let mut left = if cancelled { 5 } else { NEW + 1 };
        let got = cache
            .generate(&mut e, &req(prompt, NEW), &points, &mut |_| {
                left -= 1;
                if left == 0 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap_or_else(|err| panic!("{what}: {err}"));
        println!(
            "{what}: {} tokens, {} of them cached, first token after {:.0} ms",
            prompt.len(),
            got.cached_tokens,
            got.out.prompt_ms
        );
        assert_eq!(got.cached_tokens, finds, "{what}");
        if cancelled {
            assert_eq!(got.out.finish, Finish::Cancelled, "{what}");
            assert_eq!(got.out.tokens, want[..5], "{what}");
        } else {
            assert_eq!(got.out.tokens, *want, "{what}");
        }
    }
}

struct Qwen4;

impl ModelSource for Qwen4 {
    fn resolve(&self, name: &str) -> Result<ModelSpec, ServeError> {
        if name != "qwen4" {
            return Err(ServeError::UnknownModel(name.into()));
        }
        Ok(ModelSpec {
            name: name.into(),
            gguf: gguf(),
            engine: qwen4exp(),
        })
    }

    fn list(&self) -> Vec<String> {
        vec!["qwen4".into()]
    }
}

/// A client that leaves in the middle of an answer changes nothing for its next request, which finds the prefix the
/// two share.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs an NVIDIA GPU and TORSION_QWEN4_GGUF"]
async fn a_request_after_a_disconnect_equals_a_fresh_one() {
    let _gpu = GPU.lock().await;
    let cfg = ServerConfig {
        port: 0,
        ctx: 8192,
        ..ServerConfig::default()
    };
    let state = AppState::new(&cfg, Arc::new(Qwen4)).unwrap();
    let listener = torsion_server::bind(&cfg).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(tokio::sync::Notify::new());
    let stopped = stop.clone();
    let server = tokio::spawn(serve_until(
        listener,
        state,
        move || {
            let stopped = stopped.clone();
            async move { stopped.notified().await }
        },
        Duration::from_secs(60),
        || (),
    ));

    let ask = |question: &str, max_tokens: u32| {
        json!({"model": "qwen4", "max_tokens": max_tokens, "messages": [
            {"role": "system", "content": "You are a terse assistant for a Rust code base. ".repeat(12)},
            {"role": "user", "content": question}]})
    };
    let body = ask("Name three traits of the standard library.", 40);
    let (status, fresh) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{fresh}");
    let cached = |v: &Value| {
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };
    assert_eq!(cached(&fresh), 0);

    let mut long = ask("Explain ownership at length.", 2000);
    long["stream"] = json!(true);
    let mut left = request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&long.to_string()),
    )
    .await;
    for _ in 0..6 {
        left.next_event().await.expect("an event of the answer");
    }
    drop(left);

    let (status, again) = post_json(addr, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{again}");
    assert!(cached(&again) > 0, "{again}");
    assert_eq!(again["choices"], fresh["choices"]);

    // The engine is gone before the next test makes one.
    stop.notify_one();
    server.await.unwrap().unwrap();
}
