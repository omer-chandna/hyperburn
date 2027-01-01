//! The runtime over the CPU toy engine: no GPU needed.
//!
//! The toy's next token depends only on the last three tokens and the position mod 64
//! (`native/core/toy_engine.cpp`). So a prompt that holds a copy of its own continuation, and ends
//! in the same tokens at the same phase as where that copy was generated, makes prompt lookup find
//! drafts that are right ([`with_copy`]).

use std::ops::ControlFlow;
use std::path::Path;

use hyperburn_runtime::PrefixCache;
use hyperburn_runtime::lookup::lookup;
use hyperburn_runtime::{
    Finish, GenOutput, GenRequest, Reuse, RuntimeError, generate, greedy_reference,
};
use hyperburn_sys::engine::{
    Engine, EngineError, ModelInfo, NativeEngine, Prefill, RoundIn, RoundKind, RoundOut, Snap,
    Status, builtin_engines,
};

const VOCAB: i32 = 64;
const MAX_SEQ: usize = 4096;

fn toy() -> NativeEngine {
    builtin_engines()
        .into_iter()
        .find(|d| d.name() == "toy")
        .expect("toy engine is registered")
        .create(Path::new("toy.gguf"), MAX_SEQ, &[])
        .expect("toy engine creates")
}

// ---------------------------------------------------------------------------------------------
// An engine wrapper that records every call

#[derive(Debug, Clone, PartialEq)]
enum Call {
    Prefill {
        n: usize,
        start: usize,
        snaps: Vec<Snap>,
    },
    Forward {
        n: usize,
        pos: usize,
    },
    Round {
        kind: RoundKind,
        k: usize,
        k_mtp: usize,
        /// Drafts the engine used.
        used: usize,
        rejected: bool,
    },
    Commit(usize),
    Snapshot(usize),
    Restore(usize),
    DropSlot(usize),
}

type Round = fn(&mut NativeEngine, &RoundIn) -> Result<RoundOut, EngineError>;

struct Recorder {
    e: NativeEngine,
    info: ModelInfo,
    calls: Vec<Call>,
    /// How rounds are run, for an engine that differs from the toy there.
    round: Round,
    /// Snapshots between calls fail, and the sequence is lost with them.
    loses_snapshots: bool,
}

impl Recorder {
    fn new(e: NativeEngine) -> Self {
        let info = e.info().clone();
        Self {
            e,
            info,
            calls: Vec::new(),
            round: |e, r| e.round(r),
            loses_snapshots: false,
        }
    }

    /// The toy as an engine whose policy learns what columns cost.
    fn with_experts() -> Self {
        let mut e = Self::new(toy());
        e.info.routed_experts = true;
        e
    }

    /// The toy without a draft head, but with rounds for the caller's drafts, which take no time.
    fn without_head() -> Self {
        let mut e = Self::new(toy());
        e.info.has_mtp = false;
        e.round = |e, r| {
            assert_eq!(r.kind, RoundKind::Lookup);
            let out = e.round(r)?;
            Ok(RoundOut {
                first_ms: 0.0,
                verify_ms: 0.0,
                ..out
            })
        };
        e
    }

    fn rounds(&self) -> Vec<Call> {
        self.calls
            .iter()
            .filter(|c| matches!(c, Call::Round { .. }))
            .cloned()
            .collect()
    }

    fn count_kind(&self, kind: RoundKind) -> usize {
        self.rounds()
            .iter()
            .filter(|c| matches!(c, Call::Round { kind: k, .. } if *k == kind))
            .count()
    }

    fn rejected(&self) -> usize {
        self.rounds()
            .iter()
            .filter(|c| matches!(c, Call::Round { rejected: true, .. }))
            .count()
    }
}

impl Engine for Recorder {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn prefill(
        &mut self,
        tokens: &[i32],
        start: usize,
        snaps: &[Snap],
        want_logits: bool,
    ) -> Result<Prefill, EngineError> {
        self.calls.push(Call::Prefill {
            n: tokens.len(),
            start,
            snaps: snaps.to_vec(),
        });
        self.e.prefill(tokens, start, snaps, want_logits)
    }

    fn forward(&mut self, tokens: &[i32], pos: usize) -> Result<Vec<i32>, EngineError> {
        self.calls.push(Call::Forward {
            n: tokens.len(),
            pos,
        });
        self.e.forward(tokens, pos)
    }

    fn round(&mut self, r: &RoundIn) -> Result<RoundOut, EngineError> {
        let out = (self.round)(&mut self.e, r)?;
        self.calls.push(Call::Round {
            kind: r.kind,
            k: r.k,
            k_mtp: r.k_mtp,
            used: out.k,
            rejected: out.gate_rejected,
        });
        Ok(out)
    }

    fn commit(&mut self, n: usize) -> Result<(), EngineError> {
        self.calls.push(Call::Commit(n));
        self.e.commit(n)
    }

    fn snapshot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.calls.push(Call::Snapshot(slot));
        if self.loses_snapshots {
            self.e.prefill(&[0], 0, &[], false)?;
            return Err(EngineError {
                status: Status::Device,
                message: "the copy failed".into(),
            });
        }
        self.e.snapshot(slot)
    }

    fn restore(&mut self, slot: usize) -> Result<(), EngineError> {
        self.calls.push(Call::Restore(slot));
        self.e.restore(slot)
    }

    fn drop_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.calls.push(Call::DropSlot(slot));
        self.e.drop_slot(slot)
    }

    fn profile(&mut self) -> Result<Vec<(f32, i32)>, EngineError> {
        self.e.profile()
    }

    fn set_sampling(
        &mut self,
        sampling: Option<hyperburn_sys::engine::Sampling>,
    ) -> Result<(), EngineError> {
        self.e.set_sampling(sampling)
    }
}

// ---------------------------------------------------------------------------------------------
// Prompts

/// Deterministic pseudo-random tokens (xorshift32): no designed repeats.
fn noise(seed: u32, n: usize) -> Vec<i32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % VOCAB as u32) as i32
        })
        .collect()
}

/// `base`, then a copy of the toy's next `copy` tokens after `base` (with the tokens at `corrupt`
/// changed), filler, and `base`'s last six tokens again at `base`'s phase. The toy then continues
/// with those same tokens, and prompt lookup finds them in the copy.
fn with_copy(base: &[i32], copy: usize, corrupt: &[usize], seed: u32) -> Vec<i32> {
    let mut g = greedy_reference(&mut toy(), base, copy).expect("greedy");
    for &i in corrupt {
        g[i] = (g[i] + 1) % VOCAB;
    }
    let tail = &base[base.len() - 6..];
    let fill = (64 - (copy + tail.len()) % 64) % 64;
    let mut p = base.to_vec();
    p.extend_from_slice(&g);
    p.extend(noise(seed, fill));
    p.extend_from_slice(tail);
    assert_eq!(p.len() % 64, base.len() % 64);
    p
}

fn request(prompt: &[i32], max_new: usize) -> GenRequest<'_> {
    GenRequest {
        prompt,
        max_new,
        stop: &[],
        reuse: None,
        sampling: None,
    }
}

fn run<E: Engine>(e: &mut E, req: &GenRequest) -> GenOutput {
    generate(e, req, &mut |_| ControlFlow::Continue(())).expect("generate")
}

fn greedy(prompt: &[i32], n: usize) -> Vec<i32> {
    greedy_reference(&mut toy(), prompt, n).expect("greedy reference")
}

/// Every round fitted in what was left of `max_new`, and was committed before the next call.
fn check_rounds(calls: &[Call], max_new: usize) {
    let mut emitted = 0;
    let mut pending = None;
    for c in calls {
        match c {
            Call::Prefill { .. } => emitted = 1,
            Call::Round { used, .. } => {
                assert!(pending.is_none(), "round before the last one was committed");
                assert!(
                    emitted + used < max_new,
                    "a round of {used} drafts after {emitted} tokens overshoots {max_new}"
                );
                pending = Some(*used);
            }
            Call::Commit(n) => {
                let used = pending.take().expect("commit without a round");
                assert!(*n >= 1 && *n <= used + 1);
                emitted += n;
            }
            _ => assert!(pending.is_none(), "{c:?} before the round was committed"),
        }
    }
    assert!(pending.is_none(), "the last round was not committed");
}

// ---------------------------------------------------------------------------------------------
// Tests

/// Speculative output equals plain greedy, over prompts that exercise every round kind: no designed
/// repeats (mostly MTP), a clean copy (lookup), copies with changed tokens (after a miss a match is
/// gated, and some gates reject), and a prompt shorter than any lookup match.
#[test]
fn spec_equals_greedy_on_toy() {
    let prompts = [
        noise(1, 40),
        with_copy(&noise(2, 30), 320, &[], 7),
        with_copy(&noise(3, 30), 320, &[25, 60, 61, 120, 200, 250], 8),
        with_copy(
            &noise(100, 30),
            320,
            &(15..300).step_by(9).collect::<Vec<_>>(),
            300,
        ),
        vec![1, 2, 3],
    ];
    let mut kinds = [0usize; 3];
    let mut rejected = 0;
    for (i, p) in prompts.iter().enumerate() {
        let mut e = Recorder::new(toy());
        let mut streamed: Vec<Vec<i32>> = Vec::new();
        let out = generate(&mut e, &request(p, 300), &mut |t| {
            streamed.push(t.to_vec());
            ControlFlow::Continue(())
        })
        .expect("generate");
        assert_eq!(out.tokens, greedy(p, 300), "prompt {i}");
        assert_eq!(out.finish, Finish::Length, "prompt {i}");
        // The first call carries the prefill's token, then one call per round.
        assert_eq!(streamed[0].len(), 1, "prompt {i}");
        assert_eq!(streamed.len(), out.stats.rounds + 1, "prompt {i}");
        assert_eq!(streamed.concat(), out.tokens, "prompt {i}");
        assert_eq!(
            e.calls[0],
            Call::Prefill {
                n: p.len(),
                start: 0,
                snaps: Vec::new()
            },
            "reuse None prefills the whole prompt from 0"
        );
        check_rounds(&e.calls, 300);
        let s = out.stats;
        assert_eq!(s.rounds, e.rounds().len(), "prompt {i}");
        // Each round emits its accepted drafts plus the target's own token.
        assert_eq!(s.rounds + s.accepted, 299, "prompt {i}: {s:?}");
        assert_eq!(s.gate_rounds, e.count_kind(RoundKind::LookupGated));
        assert_eq!(s.gate_rejects, e.rejected());
        for (j, kind) in [RoundKind::Mtp, RoundKind::Lookup, RoundKind::LookupGated]
            .into_iter()
            .enumerate()
        {
            kinds[j] += e.count_kind(kind);
        }
        rejected += e.rejected();
    }
    assert!(
        kinds.iter().all(|&n| n > 0),
        "rounds by kind (MTP, LOOKUP, LOOKUP_GATED): {kinds:?}"
    );
    assert!(rejected > 0, "no gated round was rejected");
}

#[test]
fn lookup_matches_reference_cases() {
    // (history, n_min, n_max, expected (at, n), case)
    type Case = (
        &'static [i32],
        usize,
        usize,
        Option<(usize, usize)>,
        &'static str,
    );
    let cases: &[Case] = &[
        (&[], 2, 6, None, "empty history"),
        (&[7], 2, 6, None, "one token"),
        (&[1, 2], 2, 6, None, "shorter than n_min + 1"),
        (&[1, 2, 3, 4, 5], 2, 6, None, "no match"),
        (&[1, 2, 9, 1, 2], 2, 6, Some((2, 2)), "a 2-gram"),
        (
            &[1, 2, 3, 7, 2, 3, 8, 1, 2, 3],
            2,
            6,
            Some((3, 3)),
            "the longest suffix wins over a more recent shorter one",
        ),
        (
            &[1, 2, 3, 7, 2, 3, 8, 1, 2, 3],
            2,
            2,
            Some((6, 2)),
            "n_max caps the match length",
        ),
        (
            &[5, 6, 1, 5, 6, 2, 5, 6],
            2,
            6,
            Some((5, 2)),
            "the most recent occurrence wins",
        ),
        (
            &[4, 4, 4, 4],
            2,
            6,
            Some((3, 3)),
            "an occurrence may overlap the suffix",
        ),
        (
            &[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7],
            2,
            6,
            Some((7, 6)),
            "at most n_max tokens are matched",
        ),
        (&[3, 9, 3], 1, 6, Some((1, 1)), "n_min 1 matches one token"),
        (&[3, 9, 3], 2, 6, None, "but n_min 2 does not"),
    ];
    for (h, n_min, n_max, want, case) in cases {
        assert_eq!(lookup(h, *n_min, *n_max), *want, "{case}: {h:?}");
    }
}

/// A prompt holding a copy of the continuation decodes almost entirely from lookup drafts, all
/// accepted; the same tokens without the copy decode from MTP drafts.
#[test]
fn policy_prefers_lookup_on_repeats() {
    let base = noise(11, 30);
    let repeat = with_copy(&base, 200, &[], 12);
    let out = run(&mut toy(), &request(&repeat, 150));
    assert_eq!(out.tokens, greedy(&repeat, 150));
    let s = out.stats;
    assert_eq!(s.lookup_rounds, s.rounds, "{s:?}");
    assert_eq!(s.lookup_accepted, s.lookup_drafted, "{s:?}");
    assert_eq!(
        s.gate_rounds, 0,
        "a reliable long match skips the gate: {s:?}"
    );
    assert!(s.tokens_per_round > 8.0, "{s:?}");

    let plain = noise(13, repeat.len());
    let out = run(&mut toy(), &request(&plain, 150));
    assert_eq!(out.tokens, greedy(&plain, 150));
    let s = out.stats;
    assert!(s.lookup_rounds * 4 < s.rounds, "{s:?}");
}

#[test]
fn stops_on_stop_token() {
    let p = with_copy(&noise(31, 30), 320, &[], 32);
    let want = greedy(&p, 300);
    // A token first seen inside the first lookup round (tokens 1..=12), so that round accepts
    // tokens past it.
    let j = (3..=10)
        .find(|&j| !want[..j].contains(&want[j]))
        .expect("a fresh token early in the output");
    let stop = [want[j]];
    let mut e = Recorder::new(toy());
    let mut streamed = Vec::new();
    let req = GenRequest {
        prompt: &p,
        max_new: 300,
        stop: &stop,
        reuse: None,
        sampling: None,
    };
    let out = generate(&mut e, &req, &mut |t| {
        streamed.extend_from_slice(t);
        ControlFlow::Continue(())
    })
    .expect("generate");
    assert_eq!(out.finish, Finish::Stop);
    assert_eq!(out.tokens, want[..j], "output ends before the stop token");
    assert_eq!(streamed, out.tokens);
    check_rounds(&e.calls, 300);
    let fed: usize = e
        .calls
        .iter()
        .map(|c| if let Call::Commit(n) = c { *n } else { 0 })
        .sum();
    assert_eq!(fed, j, "the engine's sequence ends before the stop token");

    // A stop token straight after the prompt: nothing is output, no round runs.
    let stop = [want[0]];
    let req = GenRequest {
        prompt: &p,
        max_new: 300,
        stop: &stop,
        reuse: None,
        sampling: None,
    };
    let mut calls = 0;
    let out = generate(&mut e, &req, &mut |_| {
        calls += 1;
        ControlFlow::Continue(())
    })
    .expect("generate");
    assert_eq!(out.finish, Finish::Stop);
    assert!(out.tokens.is_empty());
    assert_eq!(out.stats.rounds, 0);
    assert_eq!(calls, 0, "nothing to report");

    // The engine is left sound: the next request equals a fresh run.
    let q = noise(33, 50);
    assert_eq!(run(&mut e, &request(&q, 80)).tokens, greedy(&q, 80));
}

#[test]
fn cancel_stops_after_current_round() {
    let p = noise(41, 60);
    let want = greedy(&p, 200);
    let mut e = Recorder::new(toy());
    let mut calls = 0;
    let mut streamed = Vec::new();
    let out = generate(&mut e, &request(&p, 200), &mut |t| {
        calls += 1;
        streamed.extend_from_slice(t);
        if calls == 3 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .expect("generate");
    assert_eq!(out.finish, Finish::Cancelled);
    assert_eq!(calls, 3);
    assert_eq!(out.tokens, streamed);
    assert_eq!(out.tokens, want[..out.tokens.len()]);
    assert_eq!(
        out.stats.rounds, 2,
        "the first call carries the prefill's token"
    );
    assert_eq!(e.rounds().len(), 2);
    assert!(
        matches!(e.calls.last(), Some(Call::Commit(_))),
        "the last round is committed and nothing runs after it: {:?}",
        e.calls
    );
    check_rounds(&e.calls, 200);

    // Cancelled at the prefill's token: no round runs.
    e.calls.clear();
    let out =
        generate(&mut e, &request(&p, 200), &mut |_| ControlFlow::Break(())).expect("generate");
    assert_eq!(out.finish, Finish::Cancelled);
    assert_eq!(out.tokens, want[..1]);
    assert_eq!(e.calls.len(), 1, "{:?}", e.calls);

    // The engine is left sound.
    let q = noise(42, 50);
    assert_eq!(run(&mut e, &request(&q, 80)).tokens, greedy(&q, 80));
}

#[test]
fn max_new_is_exact() {
    let prompts = [noise(51, 40), with_copy(&noise(52, 30), 120, &[], 53)];
    for p in &prompts {
        let want = greedy(p, 60);
        let mut e = Recorder::new(toy());
        for max_new in [1, 2, 3, 7, 12, 13, 24, 60] {
            e.calls.clear();
            let out = run(&mut e, &request(p, max_new));
            assert_eq!(out.tokens, want[..max_new], "max_new {max_new}");
            assert_eq!(out.finish, Finish::Length, "max_new {max_new}");
            check_rounds(&e.calls, max_new);
        }
        // The engine is left sound after every one of those.
        let q = noise(54, 30);
        assert_eq!(run(&mut e, &request(&q, 40)).tokens, greedy(&q, 40));
    }
}

/// Requests that cannot run are refused before the engine is touched.
#[test]
fn refuses_requests_that_cannot_run() {
    let p = noise(61, 20);
    let mut e = Recorder::new(toy());
    let err = generate(&mut e, &request(&p, 0), &mut |_| ControlFlow::Continue(()));
    assert!(matches!(err, Err(RuntimeError::Invalid(_))), "{err:?}");
    let err = generate(&mut e, &request(&[], 5), &mut |_| ControlFlow::Continue(()));
    assert!(matches!(err, Err(RuntimeError::Invalid(_))), "{err:?}");
    let err = generate(&mut e, &request(&p, MAX_SEQ - p.len() + 1), &mut |_| {
        ControlFlow::Continue(())
    });
    assert_eq!(
        err,
        Err(RuntimeError::ContextLength {
            prompt: p.len(),
            max_new: MAX_SEQ - p.len() + 1,
            max_seq: MAX_SEQ
        })
    );
    let err = generate(&mut e, &request(&p, usize::MAX), &mut |_| {
        ControlFlow::Continue(())
    });
    assert!(
        matches!(err, Err(RuntimeError::ContextLength { .. })),
        "{err:?}"
    );
    // A reuse start at or past the prompt's end, or one with no slot to restore (engine.h: a
    // prefill from start > 0 continues a slot just restored).
    for (restore, start) in [(None, p.len()), (Some(1), p.len()), (None, 5)] {
        let req = GenRequest {
            prompt: &p,
            max_new: 5,
            stop: &[],
            reuse: Some(Reuse {
                restore,
                start,
                snaps: Vec::new(),
                end: None,
            }),
            sampling: None,
        };
        let err = generate(&mut e, &req, &mut |_| ControlFlow::Continue(()));
        assert!(
            matches!(err, Err(RuntimeError::Invalid(_))),
            "restore {restore:?} start {start}: {err:?}"
        );
    }
    assert!(e.calls.is_empty(), "{:?}", e.calls);

    // The context check is exact: prompt plus max_new may fill it.
    let out = run(&mut e, &request(&p, MAX_SEQ - p.len()));
    assert_eq!(out.tokens.len(), MAX_SEQ - p.len());

    // An engine error comes back typed.
    let req = GenRequest {
        prompt: &p,
        max_new: 5,
        stop: &[],
        reuse: Some(Reuse {
            restore: Some(6),
            start: 10,
            snaps: Vec::new(),
            end: None,
        }),
        sampling: None,
    };
    let err = generate(&mut toy(), &req, &mut |_| ControlFlow::Continue(()));
    assert!(
        matches!(&err, Err(RuntimeError::Engine(e)) if e.status == Status::Invalid),
        "restoring an empty slot: {err:?}"
    );
}

/// Prompts for lookups that are right, partly right, and none.
fn mixed_prompts() -> [Vec<i32>; 3] {
    [
        noise(1, 40),
        with_copy(&noise(2, 30), 320, &[], 7),
        with_copy(&noise(3, 30), 320, &[25, 60, 61, 120, 200, 250], 8),
    ]
}

/// With the policy that learns costs, and with or without a draft head, the output is greedy's, up to the last position
/// of the context. The rounds before it are shorter, and it ends for its length.
#[test]
fn learned_policy_equals_greedy_up_to_the_contexts_end() {
    for (i, p) in mixed_prompts().iter().enumerate() {
        let room = MAX_SEQ - p.len();
        let want = greedy(p, room);
        for mut e in [Recorder::with_experts(), Recorder::without_head()] {
            for max_new in [1, 2, 17, 300, room] {
                e.calls.clear();
                let out = run(&mut e, &request(p, max_new));
                assert_eq!(out.tokens, want[..max_new], "prompt {i}, {max_new} tokens");
                assert_eq!(out.finish, Finish::Length);
                let s = out.stats;
                assert_eq!(s.rounds, e.rounds().len());
                let forwards = e.calls.iter();
                let forwards = forwards.filter(|c| matches!(c, Call::Forward { .. }));
                let steps = forwards.count();
                assert_eq!(steps + s.rounds + s.accepted, max_new - 1, "{s:?}");
                if e.info.has_mtp {
                    assert_eq!(steps, 0);
                    check_rounds(&e.calls, max_new);
                } else if i > 0 && max_new >= 300 {
                    assert!(s.lookup_accepted > 100, "{s:?}");
                }
            }
        }
    }
}

/// An engine without a draft head may refuse all rounds. It is asked once in a request, and goes on by steps.
#[test]
fn an_engine_that_refuses_rounds_steps_on() {
    for p in &mixed_prompts()[1..] {
        let mut e = Recorder::new(toy_greedy());
        let out = run(&mut e, &request(p, 200));
        assert_eq!(out.tokens, greedy(p, 200));
        assert_eq!(out.stats, Default::default());
    }
}

/// Of the draft head's drafts there may be fewer than planned, down to none. The caller's own are all used.
#[test]
fn rounds_with_fewer_drafts_go_on() {
    for (i, p) in mixed_prompts().iter().enumerate() {
        let mut e = Recorder::with_experts();
        e.round = |e, r| {
            // As if every draft from the second on could not be made, and now and then none.
            let most = if r.g % 5 == 0 { 0 } else { 1 };
            if r.kind == RoundKind::Mtp {
                let k_mtp = r.k_mtp.min(most);
                return e.round(&RoundIn { k_mtp, ..r.clone() });
            }
            e.round(r)
        };
        let out = run(&mut e, &request(p, 300));
        assert_eq!(out.tokens, greedy(p, 300), "prompt {i}");
        check_rounds(&e.calls, 300);
    }
    let mut e = Recorder::without_head();
    e.round = |e, r| {
        e.round(&RoundIn {
            k: 0,
            lookup: Vec::new(),
            ..r.clone()
        })
    };
    let p = &mixed_prompts()[1];
    let err = generate(&mut e, &request(p, 300), &mut |_| ControlFlow::Continue(()));
    assert!(matches!(err, Err(RuntimeError::Contract(_))), "{err:?}");
}

/// A draft head that is unsure of every draft makes one a round at most, and the round is a plain step.
#[test]
fn rounds_with_every_draft_unsure() {
    for (i, p) in mixed_prompts().iter().enumerate() {
        for mut e in [Recorder::new(toy()), Recorder::with_experts()] {
            e.round = |e, r| {
                e.round(&RoundIn {
                    keep_above: 0.95,
                    ..r.clone()
                })
            };
            let out = run(&mut e, &request(p, 300));
            assert_eq!(out.tokens, greedy(p, 300), "prompt {i}");
            check_rounds(&e.calls, 300);
            let s = out.stats;
            assert_eq!(s.drafted, s.lookup_drafted, "{s:?}");
            assert!(s.plain_rounds > 0, "{s:?}");
        }
    }
}

/// What a request has learned about the engine's times is there for the next one, also after the prefixes are forgotten.
#[test]
fn the_cache_keeps_what_rounds_cost() {
    let mut e = Recorder::with_experts();
    let mut cache = PrefixCache::new(e.info().n_snapshot_slots);
    let p = noise(1, 40);
    let mut first_round = |clear: bool| {
        e.calls.clear();
        if clear {
            cache.clear();
        }
        let mut go = |_: &[i32]| ControlFlow::Continue(());
        cache
            .generate(&mut e, &request(&p, 40), &[], &mut go)
            .unwrap();
        match e.rounds()[0] {
            Call::Round { k_mtp, .. } => k_mtp,
            _ => unreachable!(),
        }
    };
    assert_eq!(first_round(false), 0, "nothing is known yet");
    assert!(first_round(false) > 0);
    assert!(first_round(true) > 0);
}

fn toy_greedy() -> NativeEngine {
    builtin_engines()
        .into_iter()
        .find(|d| d.name() == "toy_greedy")
        .expect("toy_greedy engine is registered")
        .create(Path::new("toy.gguf"), MAX_SEQ, &[])
        .expect("toy_greedy engine creates")
}

/// A greedy-only engine (`has_mtp == false`) decodes plain greedy through `forward`, one column per
/// token, and the tokens equal the greedy reference.
#[test]
fn engine_without_mtp_generates_greedily() {
    let mut e = Recorder::new(toy_greedy());
    assert!(!e.info().has_mtp);
    assert_eq!(e.info().n_snapshot_slots, 0);
    let p = noise(71, 20);
    let out = run(&mut e, &request(&p, 12));
    assert_eq!(out.tokens, greedy(&p, 12));
    assert_eq!(out.finish, Finish::Length);
    assert_eq!(out.stats, Default::default());
    let mut want = vec![Call::Prefill {
        n: 20,
        start: 0,
        snaps: Vec::new(),
    }];
    want.extend((0..11).map(|i| Call::Forward { n: 1, pos: 20 + i }));
    assert_eq!(e.calls, want);
}

#[test]
fn greedy_engine_stops_streams_and_cancels_like_speculation() {
    let p = noise(72, 20);
    let full = greedy(&p, 12);
    // A stop token ends the run without being emitted.
    let stop = [full[5]];
    let first = full.iter().position(|t| *t == stop[0]).unwrap();
    let req = GenRequest {
        prompt: &p,
        max_new: 12,
        stop: &stop,
        reuse: None,
        sampling: None,
    };
    let mut streamed = Vec::new();
    let out = generate(&mut toy_greedy(), &req, &mut |t| {
        streamed.extend_from_slice(t);
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(out.finish, Finish::Stop);
    assert_eq!(out.tokens, full[..first]);
    assert_eq!(streamed, out.tokens);
    // Cancelling after the third token.
    let mut seen = 0;
    let out = generate(&mut toy_greedy(), &request(&p, 12), &mut |t| {
        seen += t.len();
        if seen >= 3 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .unwrap();
    assert_eq!(out.finish, Finish::Cancelled);
    assert_eq!(out.tokens, full[..3]);
    // One token: the prefill's.
    let out = run(&mut toy_greedy(), &request(&p, 1));
    assert_eq!(out.tokens, full[..1]);
    assert_eq!(out.finish, Finish::Length);
}

/// With no snapshot slots the prefix cache plans nothing: no restore, no snapshot, and repeated
/// prompts prefill from 0.
#[test]
fn greedy_engine_skips_the_prefix_cache() {
    let mut e = Recorder::new(toy_greedy());
    let mut cache = PrefixCache::new(e.info().n_snapshot_slots);
    let p = noise(73, 30);
    for _ in 0..2 {
        let got = cache
            .generate(&mut e, &request(&p, 6), &[10, 20], &mut |_| {
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(got.cached_tokens, 0);
        assert_eq!(got.out.tokens, greedy(&p, 6));
    }
    assert!(e.calls.iter().all(|c| matches!(
        c,
        Call::Prefill {
            start: 0,
            snaps,
            ..
        } if snaps.is_empty()
    ) || matches!(c, Call::Forward { .. })));
}

/// A snapshot taken by one request's prefill, restored by the next: the follow-up's tokens equal a
/// fresh run's, and its first engine call after the restore is the prefill from the snapshot.
#[test]
fn reuse_restore_equals_fresh() {
    let p1 = with_copy(&noise(81, 30), 100, &[], 82);
    let cut = 64;
    let mut e = Recorder::new(toy());
    let req = GenRequest {
        prompt: &p1,
        max_new: 40,
        stop: &[],
        reuse: Some(Reuse {
            restore: None,
            start: 0,
            snaps: vec![Snap { pos: cut, slot: 3 }],
            end: None,
        }),
        sampling: None,
    };
    let first = run(&mut e, &req);
    assert_eq!(first.tokens, greedy(&p1, 40));
    assert_eq!(
        e.calls[0],
        Call::Prefill {
            n: p1.len(),
            start: 0,
            snaps: vec![Snap { pos: cut, slot: 3 }]
        }
    );

    let mut p2 = p1[..cut].to_vec();
    p2.extend(noise(83, 70));
    e.calls.clear();
    let req = GenRequest {
        prompt: &p2,
        max_new: 120,
        stop: &[],
        reuse: Some(Reuse {
            restore: Some(3),
            start: cut,
            snaps: Vec::new(),
            end: None,
        }),
        sampling: None,
    };
    let second = run(&mut e, &req);
    assert_eq!(e.calls[0], Call::Restore(3));
    assert_eq!(
        e.calls[1],
        Call::Prefill {
            n: p2.len(),
            start: cut,
            snaps: Vec::new()
        }
    );
    check_rounds(&e.calls, 120);
    let fresh = run(&mut toy(), &request(&p2, 120));
    assert_eq!(second.tokens, fresh.tokens);
    assert_eq!(second.tokens, greedy(&p2, 120));
}

/// A snapshot after the reply holds the prompt and the reply as far as `kept` says, wherever a stop token lies in its
/// round, at the length limit, and after a cancel: a prompt that goes on from there equals a fresh run.
#[test]
fn the_end_of_a_reply_equals_a_fresh_run() {
    const SLOT: usize = 5;
    fn end<'a>(prompt: &'a [i32], max_new: usize, stop: &'a [i32]) -> GenRequest<'a> {
        GenRequest {
            stop,
            reuse: Some(Reuse {
                end: Some(SLOT),
                ..Reuse::default()
            }),
            ..request(prompt, max_new)
        }
    }
    let check = |e: &mut Recorder, p: &[i32], out: &GenOutput, what: &str| {
        let kept = out.kept.expect(what);
        e.snapshot(SLOT).expect(what);
        assert_eq!(
            kept,
            p.len() + out.tokens.len() - usize::from(out.finish != Finish::Stop),
            "{what}"
        );
        let mut next = [p, &out.tokens].concat();
        next.truncate(kept);
        next.extend(noise(7, 5));
        let req = GenRequest {
            reuse: Some(Reuse {
                restore: Some(SLOT),
                start: kept,
                ..Reuse::default()
            }),
            ..request(&next, 30)
        };
        assert_eq!(run(e, &req).tokens, greedy(&next, 30), "{what}");
    };

    // The places of the stop token in its round, by the round's number of drafts.
    let mut places = std::collections::BTreeSet::new();
    let engines: [fn() -> Recorder; 3] = [
        || Recorder::new(toy()),
        Recorder::with_experts,
        Recorder::without_head,
    ];
    for (i, seed) in (0..12).flat_map(|s| (0..3).map(move |i| (i, s))) {
        let mut e = engines[i]();
        let p = with_copy(&noise(200 + seed, 30), 320, &[40, 41, 75], 300 + seed);
        let want = greedy(&p, 120);
        for j in (1..want.len()).filter(|&j| !want[..j].contains(&want[j])) {
            e.calls.clear();
            let out = run(&mut e, &end(&p, 300, &[want[j]]));
            let what = format!("engine {i}, prompt {seed}, stop token at {j}");
            assert_eq!(out.finish, Finish::Stop, "{what}");
            assert_eq!(out.tokens, want[..j], "{what}");
            let mut last = e.calls.iter().rev();
            if let Some(Call::Commit(n)) = last.next()
                && let Some(Call::Round { used, .. }) = last.next()
            {
                places.insert((*used, n - 1));
            }
            assert!(!e.calls.contains(&Call::Snapshot(SLOT)), "{what}");
            check(&mut e, &p, &out, &what);
        }
        for max_new in [1, 2, 17] {
            let out = run(&mut e, &end(&p, max_new, &[]));
            assert_eq!(out.finish, Finish::Length);
            check(&mut e, &p, &out, &format!("engine {i}, {max_new} tokens"));
        }
        for calls in [1, 2, 4] {
            let mut left = calls;
            let out = generate(&mut e, &end(&p, 100, &[]), &mut |_| {
                left -= 1;
                if left == 0 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .expect("generate");
            assert_eq!(out.finish, Finish::Cancelled);
            check(&mut e, &p, &out, &format!("engine {i}, cancelled"));
        }
    }
    for at in 0..=11 {
        assert!(places.contains(&(11, at)), "stop token at {at}: {places:?}");
    }

    // Nothing was generated: there is nothing to keep.
    let p = noise(200, 30);
    let mut e = Recorder::new(toy());
    let out = run(&mut e, &end(&p, 300, &[greedy(&p, 1)[0]]));
    assert_eq!((out.tokens.len(), out.kept), (0, None));
    assert_eq!(e.calls.len(), 1, "{:?}", e.calls);
}

/// A reply does not fail because the state at its end could not be kept. An engine may lose its sequence with it, so
/// the next request starts from nothing. If that one is the first to take the snapshot, a device error fails it.
#[test]
fn a_failed_end_snapshot_keeps_the_reply() {
    let mut e = Recorder::new(toy());
    let mut cache = PrefixCache::new(4);
    let mut go = |_: &[i32]| ControlFlow::Continue(());
    let p = noise(111, 60);
    e.loses_snapshots = true;
    let got = cache
        .generate(&mut e, &request(&p, 20), &[10, 50], &mut go)
        .expect("the reply stands");
    assert_eq!(got.out.tokens, greedy(&p, 20));
    assert_eq!(got.out.finish, Finish::Length);
    let err = cache.finish(&mut e).expect_err("the copy fails");
    assert_eq!(err.status, Status::Device);
    assert!(cache.slot_lens().iter().all(Option::is_none));
    assert_eq!(cache.finish(&mut e), Ok(()), "nothing is pending any more");
    let failed = |c: &&Call| matches!(c, Call::Snapshot(_));
    assert_eq!(e.calls.iter().filter(failed).count(), 1);

    cache
        .generate(&mut e, &request(&p, 20), &[10, 50], &mut go)
        .expect("another reply");
    let got_2 = cache.generate(&mut e, &request(&p, 20), &[10, 50], &mut go);
    assert_eq!(got_2, Err(RuntimeError::Engine(err)));

    e.loses_snapshots = false;
    let next = [p, got.out.tokens, noise(112, 9)].concat();
    let got = cache
        .generate(&mut e, &request(&next, 20), &[10, 50], &mut go)
        .expect("the next request");
    assert_eq!(got.cached_tokens, 0);
    assert_eq!(got.out.tokens, greedy(&next, 20));
    assert_eq!(cache.finish(&mut e), Ok(()));
    assert!(cache.slot_lens().contains(&Some(next.len() + 19)));
}

/// A reply that no prompt will repeat: its state is not saved, and the slot meant for it holds what it held.
#[test]
fn a_skipped_end_leaves_its_slot() {
    let mut e = Recorder::new(toy());
    let mut cache = PrefixCache::new(1);
    let mut go = |_: &[i32]| ControlFlow::Continue(());
    let p = noise(141, 60);
    let first = cache
        .generate(&mut e, &request(&p, 20), &[], &mut go)
        .expect("a reply");
    cache.finish(&mut e).expect("its end");
    let next = [p, first.out.tokens, noise(142, 9)].concat();
    e.calls.clear();
    for _ in 0..2 {
        let got = cache
            .generate(&mut e, &request(&next, 20), &[], &mut go)
            .expect("the next request");
        assert_eq!(got.cached_tokens, 60 + 19);
        cache.skip_end();
        cache.finish(&mut e).expect("nothing to do");
        assert_eq!(cache.slot_lens(), [Some(60 + 19)]);
    }
    assert!(!e.calls.iter().any(|c| matches!(c, Call::Snapshot(_))));
}

/// A reply is returned before the state at its end is saved. The next request saves it first, and finds it.
#[test]
fn a_pending_snapshot_is_taken_before_the_next_request() {
    let mut e = Recorder::new(toy());
    let mut cache = PrefixCache::new(4);
    let mut go = |_: &[i32]| ControlFlow::Continue(());
    let p = noise(131, 60);
    let reply = cache
        .generate(&mut e, &request(&p, 20), &[10, 50], &mut go)
        .expect("a reply")
        .out;
    let saves = |c: &Call| matches!(c, Call::Snapshot(_));
    assert!(!e.calls.iter().any(saves), "{:?}", e.calls);

    e.calls.clear();
    let next = [p, reply.tokens, noise(132, 9)].concat();
    let got = cache
        .generate(&mut e, &request(&next, 20), &[10, 50], &mut go)
        .expect("the next request");
    let Call::Snapshot(slot) = e.calls[0] else {
        panic!("{:?}", e.calls);
    };
    assert_eq!(e.calls[1], Call::Restore(slot));
    assert_eq!(e.calls.iter().filter(|c| saves(c)).count(), 1);
    assert_eq!(got.cached_tokens, 60 + 19);
    assert_eq!(got.out.tokens, greedy(&next, 20));
}

/// Where decoding leaves another state than a prefill, the next prompt reads the reply again, to equal a fresh run.
#[test]
fn an_engine_that_decodes_otherwise_keeps_no_end() {
    for (exact, cached) in [(true, 60 + 19), (false, 50)] {
        let mut e = Recorder::new(toy());
        e.info.decodes_as_prefill = exact;
        let mut cache = PrefixCache::new(4);
        let mut go = |_: &[i32]| ControlFlow::Continue(());
        let p = noise(121, 60);
        let mut ask = |p: &[i32]| cache.generate(&mut e, &request(p, 20), &[10, 50], &mut go);
        let reply = ask(&p).expect("a reply").out;
        assert_eq!(reply.kept.is_some(), exact);
        let next = [p, reply.tokens, noise(122, 9)].concat();
        let got = ask(&next).expect("the next one");
        assert_eq!(got.cached_tokens, cached);
        assert_eq!(got.out.tokens, greedy(&next, 20));
    }
}

#[test]
fn greedy_reference_is_one_forward_column_at_a_time() {
    let p = noise(91, 20);
    let mut e = Recorder::new(toy());
    let got = greedy_reference(&mut e, &p, 5).expect("greedy");
    assert_eq!(got.len(), 5);
    assert_eq!(
        e.calls,
        vec![
            Call::Prefill {
                n: p.len(),
                start: 0,
                snaps: Vec::new()
            },
            Call::Forward { n: 1, pos: 20 },
            Call::Forward { n: 1, pos: 21 },
            Call::Forward { n: 1, pos: 22 },
            Call::Forward { n: 1, pos: 23 },
        ]
    );
    // Each token follows the toy's rule (native/core/toy_engine.cpp).
    let mut t = p.clone();
    for &x in &got {
        let q = t.len() as i32;
        let n = t.len();
        let want = (31 * t[n - 1] + 7 * t[n - 2] + t[n - 3] + q) % VOCAB;
        assert_eq!(x, want);
        t.push(x);
    }
    assert!(greedy_reference(&mut e, &p, 0).expect("n 0").is_empty());
}

#[test]
fn sampling_with_drafts_equals_plain_for_a_seed() {
    use hyperburn_runtime::PrefixCache;
    use hyperburn_sys::engine::Sampling;
    let p = with_copy(&noise(97, 30), 60, &[5, 25], 98);
    let n = 64;
    let s = Sampling {
        temperature: 1.1,
        top_p: 0.9,
        top_k: 12,
        seed: 0xdead_beef_cafe_1234,
    };

    // Plain 1-column forward reference under the same sampling seed.
    let mut plain = toy();
    plain.set_sampling(Some(s)).unwrap();
    let mut want = Vec::with_capacity(n);
    want.push(plain.prefill(&p, 0, &[], false).unwrap().first);
    let mut pos = p.len();
    while want.len() < n {
        let last = *want.last().unwrap();
        want.push(plain.forward(&[last], pos).unwrap()[0]);
        pos += 1;
    }

    // Speculative generate with MTP + lookup drafts must match token for token.
    let mut spec = Recorder::new(toy());
    let req = GenRequest {
        prompt: &p,
        max_new: n,
        stop: &[],
        reuse: None,
        sampling: Some(s),
    };
    let got = run(&mut spec, &req);
    assert_eq!(got.tokens, want);
    assert!(got.stats.drafted > 0, "expected drafts in sampled run");

    // Different seed produces different tokens, and sampling differs from greedy.
    let greedy_toks = greedy(&p, n);
    assert_ne!(got.tokens, greedy_toks);
    let other = run(
        &mut toy(),
        &GenRequest {
            sampling: Some(Sampling {
                seed: s.seed + 1,
                ..s
            }),
            ..req
        },
    );
    assert_ne!(other.tokens, got.tokens);

    // Invalid sampling through PrefixCache is refused before touching the cache.
    let mut cache = PrefixCache::new(4);
    let mut e = toy();
    cache
        .generate(&mut e, &request(&p, 8), &[16], &mut |_| {
            ControlFlow::Continue(())
        })
        .unwrap();
    cache.finish(&mut e).unwrap();
    let before = cache.slot_lens();
    let bad = GenRequest {
        sampling: Some(Sampling {
            temperature: -1.0,
            ..s
        }),
        ..request(&p, 8)
    };
    let err = cache
        .generate(&mut e, &bad, &[16], &mut |_| ControlFlow::Continue(()))
        .unwrap_err();
    assert!(matches!(err, RuntimeError::Invalid(_)), "{err:?}");
    assert_eq!(cache.slot_lens(), before);
}
