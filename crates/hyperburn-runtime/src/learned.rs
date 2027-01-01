//! The draft policy for engines whose verify passes get much slower with every column: those with routed experts, which
//! compute the experts missing in VRAM on the CPU, and those without a draft head of their own.
//!
//! There, a draft that turns out wrong costs a good part of a token, so not to draft is a plan like any other. What a
//! pass costs depends on the machine, the model file and what else runs, so nothing is assumed about it but this: until
//! more is known, a further column costs [`COLUMN_GUESS`] of a pass of one column, and a draft [`DRAFT_GUESS`] of it.
//! The first round of an engine is a plain step, which gives that pass's time, and each round after it teaches the time
//! of its width.
//!
//! - **Times** ([`Costs`]) belong to the engine and are kept from one request to the next: what a pass costs hardly
//!   depends on the text, and a request need not start by measuring. The newest samples count most. One slow pass
//!   or draft counts for at most half more than usual. What was not measured for long goes back to what the other
//!   widths suggest.
//! - **Acceptance** belongs to the text and starts anew with each request, from the same values as for `qwen35`.
//!   Every round also shows how many drafts of a lookup would have been right, if there was one, used or not. Without
//!   that, a lookup that began badly would never be used again in a text whose drafts of the draft head do well,
//!   although it may do better: copying takes no time.
//! - **Doubt** ([`Trust`]). The draft head says how sure it is of each draft. A column pays if its draft counts, which
//!   means that it and all before it are right, with a greater probability than the tokens per ms of the plan times the
//!   ms of a column. The engine drops the drafts below that ([`Plan::keep_above`]), so a plan's drafts are the most
//!   there may be. How often drafts counted for how sure the head was belongs to the engine, as the times do, but is
//!   not the same for greedy and for sampled drafts. A head that proves to know nothing is not stopped.
//! - **Trying again.** The plan is the one with the most expected tokens per ms by the evidence so far. Evidence gets
//!   old while its drafts are not made. If a plan were better with the old evidence set aside, it is tried, and what
//!   that may cost is paid from a budget of [`TRY_SHARE`] of the time spent.
//! - **The bound.** Evidence can be lucky, and then drafts are made that do not pay. So the time that drafts have saved
//!   or cost against plain steps is kept as well. When it is used up, plain steps follow until
//!   [`LOSS_SHARE`] of their time has made up for it. So no text is decoded slower than plainly by more than that share
//!   and a few passes.

use std::collections::VecDeque;

use hyperburn_sys::engine::{RoundKind, RoundOut};

use crate::lookup::lookup_long;
use crate::policy::{K_GATE_SKIP, K_LA_PRIOR, K_MAX_COLS, LA_BUCKETS, NGRAM_MIN, Plan, la_bucket};
use crate::trust::Trust;

/// What a further column is taken to cost before any was measured, as a share of a pass of one column.
const COLUMN_GUESS: f32 = 0.25;
/// Likewise for a draft of the draft head.
const DRAFT_GUESS: f32 = 0.1;
/// Samples kept of each time.
const SAMPLES: usize = 24;
/// What is left of a sample's weight after a round.
const SAMPLE_AGING: f32 = 0.99;
/// A sample counts for at most this much more than is usual for its width.
const SLOW: f32 = 1.5;
/// The weight of what the other widths suggest, in samples.
const LINE_WEIGHT: f32 = 0.5;
/// P(a draft is right | those before it were), before the text has shown any. As in [`crate::policy::Policy::new`].
pub(crate) const DRAFT_PRIOR: f32 = 0.8;
/// The weight of what is assumed about acceptance, in drafts.
const PRIOR_WEIGHT: f32 = 2.0;
/// Most drafts that evidence about acceptance counts for, so that it follows the text.
const EVIDENCE: f32 = 9.0;
/// What is left of the weight of such evidence after a round that adds none.
const EVIDENCE_AGING: f32 = 0.97;
/// The longest match a lookup looks for. The further it goes back, the surer the place is the one that is being copied,
/// and not another one that ends with the same few tokens.
const MATCH_MOST: usize = 32;
/// The share of the time that may be lost by trying again.
const TRY_SHARE: f32 = 0.0125;
/// The share of the time that drafts may cost altogether, against plain steps.
const LOSS_SHARE: f32 = 0.015;
/// Passes of one column that a request may lose at once: at its start, and after its drafts have saved time.
const LEAD_START: f32 = 3.0;
const LEAD_MOST: f32 = 12.0;
/// Rounds after which the pass of one column is measured again, if to know it better could matter: if drafts gain less
/// than [`PLAIN_MATTERS`], or after [`PLAIN_STALE`] rounds in any case so a changing machine is noticed.
const PLAIN_AGE: u64 = 32;
const PLAIN_STALE: u64 = 128;
const PLAIN_MATTERS: f32 = 1.25;
/// Smallest verify time kept by the estimator, in ms, so rates never divide by zero.
const MIN_MS: f32 = 1e-4;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Sample {
    round: u64,
    ms: f32,
    /// `ms`, or less if that was unusual when it was measured.
    cut: f32,
}

/// The newest samples of one time.
#[derive(Debug, Clone, Default, PartialEq)]
struct Times(VecDeque<Sample>);

impl Times {
    /// `usual`: what was expected, if anything was known.
    fn add(&mut self, round: u64, ms: f32, usual: Option<f32>) {
        if !ms.is_finite() {
            return;
        }
        let ms = ms.max(0.0);
        if self.0.len() == SAMPLES {
            self.0.pop_front();
        }
        let cut = usual.map_or(ms, |u| ms.min(SLOW * u));
        self.0.push_back(Sample { round, ms, cut });
    }

    /// The weight of the samples at `round` and their mean, `None` without any.
    fn mean(&self, round: u64) -> Option<(f32, f32)> {
        let mut ms: Vec<f32> = self.0.iter().map(|s| s.ms).collect();
        ms.sort_by(f32::total_cmp);
        let limit = SLOW * ms.get((ms.len().checked_sub(1)?) / 2)?;
        let (mut weight, mut sum) = (0.0, 0.0);
        for s in &self.0 {
            let w = SAMPLE_AGING.powi((round - s.round).min(10_000) as i32);
            weight += w;
            // One sample alone cannot tell whether it is unusual.
            sum += w * if ms.len() == 1 {
                s.cut
            } else {
                s.ms.min(limit)
            };
        }
        (weight > 0.0).then(|| (weight, sum / weight))
    }

    fn last(&self) -> Option<u64> {
        self.0.back().map(|s| s.round)
    }
}

/// What the rounds of an engine have cost, by the times it reported, and how far its draft head can be trusted. One
/// value belongs to one engine.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Costs {
    /// Rounds learned from.
    round: u64,
    /// The verify pass by columns; [0] is not used.
    verify: [Times; K_MAX_COLS + 1],
    /// The first draft and the pass that fills the draft head's cache, each further draft, and that pass alone.
    first: Times,
    step: Times,
    fill: Times,
    /// For greedy drafts and for sampled ones.
    trust: [Trust; 2],
}

/// The times that plans are made with, in ms.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Estimate {
    verify: [f32; K_MAX_COLS + 1],
    first: f32,
    step: f32,
    fill: f32,
    /// A further column of the verify pass.
    column: f32,
}

impl Costs {
    /// `None` until a pass has been measured.
    fn estimate(&self) -> Option<Estimate> {
        let measured: [Option<(f32, f32)>; K_MAX_COLS + 1] =
            std::array::from_fn(|t| self.verify[t].mean(self.round));
        // The line a + b (t - 1) next to the measured widths, by least squares. One more measurement says that a
        // column costs COLUMN_GUESS * a.
        let (mut aa, mut ab, mut bb) = (COLUMN_GUESS * COLUMN_GUESS, -COLUMN_GUESS, 1.0);
        let (mut ay, mut by) = (0.0, 0.0);
        for (t, m) in measured.iter().enumerate() {
            let Some((w, ms)) = *m else { continue };
            let x = t as f32 - 1.0;
            aa += w;
            ab += w * x;
            bb += w * x * x;
            ay += w * ms;
            by += w * x * ms;
        }
        measured.iter().flatten().next()?;
        let mut b = ((aa * by - ab * ay) / (aa * bb - ab * ab)).max(0.0);
        let mut a = (ay - ab * b) / aa;
        if a < MIN_MS {
            a = MIN_MS;
            b = ((by - ab * a) / bb).max(0.0);
        }
        let verify = std::array::from_fn(|t| {
            let line = a + b * (t as f32 - 1.0);
            let est = match measured[t] {
                // Once measured, the one-column anchor is never dragged down by extrapolation from wider widths.
                Some((_, ms)) if t == 1 => ms,
                Some((w, ms)) => (w * ms + LINE_WEIGHT * line) / (w + LINE_WEIGHT),
                None => line,
            };
            est.max(MIN_MS)
        });
        let of = |t: &Times| t.mean(self.round).map(|(_, ms)| ms.max(0.0));
        let first = of(&self.first).unwrap_or(DRAFT_GUESS * a);
        Some(Estimate {
            verify,
            first,
            step: of(&self.step).unwrap_or(first),
            fill: of(&self.fill).unwrap_or(0.0),
            column: b,
        })
    }

    /// Learns the times of a round. `drafted`: the draft head was asked for drafts.
    fn learn(&mut self, out: &RoundOut, drafted: bool, chained: usize) {
        let now = self.estimate();
        self.round += 1;
        let columns = (out.k + 1).min(K_MAX_COLS);
        self.verify[columns].add(self.round, out.verify_ms, now.map(|e| e.verify[columns]));
        let usual = |t: &Times| t.mean(self.round).map(|(_, ms)| ms);
        if drafted {
            let u = usual(&self.first);
            self.first.add(self.round, out.first_ms, u);
        } else {
            let u = usual(&self.fill);
            self.fill.add(self.round, out.first_ms, u);
        }
        if chained > 0 {
            let u = usual(&self.step);
            self.step.add(self.round, out.chain_ms / chained as f32, u);
        }
    }
}

/// How often a kind of draft was right.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Evidence {
    share: f32,
    /// The drafts it counts for, and the rounds since the last of them.
    drafts: f32,
    idle: i32,
}

impl Evidence {
    fn weight_now(&self) -> f32 {
        self.drafts * EVIDENCE_AGING.powi(self.idle)
    }

    fn add(&mut self, right: bool) {
        let before = self.weight_now().min(EVIDENCE);
        self.drafts = before + 1.0;
        self.share += (f32::from(u8::from(right)) - self.share) / self.drafts;
        self.idle = 0;
    }

    /// The probability by the evidence, together with what is assumed without any.
    fn given(&self, prior: f32) -> f32 {
        Self::mix(self.share, self.drafts, prior)
    }

    /// Likewise, with the evidence counting for less the older it is.
    fn aged(&self, prior: f32) -> f32 {
        Self::mix(self.share, self.weight_now(), prior)
    }

    fn mix(share: f32, drafts: f32, prior: f32) -> f32 {
        (share * drafts + PRIOR_WEIGHT * prior) / (drafts + PRIOR_WEIGHT)
    }
}

/// How to read [`Evidence`].
#[derive(Clone, Copy)]
enum Reading {
    /// As it is.
    Given,
    /// With what is old set aside.
    Aged,
    /// Only what it proves: without evidence, a draft is wrong.
    Proven,
}

/// The policy of one request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Learned {
    pub(crate) costs: Costs,
    /// The engine has a draft head, or it verifies the caller's drafts.
    drafts: bool,
    pub(crate) rounds: bool,
    /// Which of [`Costs::trust`] applies.
    sampled: bool,
    /// By the draft's place in the chain, from 1 on: that it was kept and right, if the one before it was.
    acc: [Evidence; K_MAX_COLS],
    /// Likewise, that it was kept, if the one before it was. So a column was made for it.
    kept: [Evidence; K_MAX_COLS],
    la: [Evidence; LA_BUCKETS],
    /// The lookup of the round planned last: its bucket and its drafts.
    found: Option<(usize, Vec<i32>)>,
    /// Milliseconds that trying again may still cost.
    budget: f32,
    /// Milliseconds that drafts have saved against plain steps, with what they may still cost. `None` before the first
    /// round.
    lead: Option<f32>,
}

/// A plan with what it is expected to give.
#[derive(Debug, Clone, PartialEq)]
struct Choice {
    plan: Plan,
    ms: f32,
    tokens: f32,
}

impl Choice {
    fn rate(&self) -> f32 {
        self.tokens / self.ms.max(MIN_MS)
    }
}

impl Learned {
    pub(crate) fn new(has_mtp: bool, mut costs: Costs, sampled: bool) -> Self {
        costs.trust.iter_mut().for_each(Trust::carry_over);
        Self {
            costs,
            drafts: has_mtp,
            rounds: true,
            sampled,
            acc: [Evidence::default(); K_MAX_COLS],
            kept: [Evidence::default(); K_MAX_COLS],
            la: [Evidence::default(); LA_BUCKETS],
            found: None,
            budget: 0.0,
            lead: None,
        }
    }

    /// Expected tokens from `k` drafts of the draft head. Without evidence, a draft is as good as the one before it.
    fn expect_mtp(&self, k: usize, how: Reading) -> f32 {
        let (mut tokens, mut run, mut p) = (1.0, 1.0, DRAFT_PRIOR);
        for e in &self.acc[1..=k] {
            p = match how {
                Reading::Given => e.given(p),
                Reading::Aged => e.aged(p),
                Reading::Proven => e.given(0.0),
            };
            run *= p;
            tokens += run;
        }
        tokens
    }

    /// The time of a round of up to `k` drafts of the draft head, of which some are not kept.
    fn mtp_ms(&self, e: &Estimate, k: usize) -> f32 {
        if k == 0 {
            return e.verify[1] + e.fill;
        }
        // reach: the probability that the drafts before this one were kept, so that it is made.
        let (mut ms, mut reach) = (e.first - e.step, 1.0);
        for i in 1..=k {
            let kept = reach * self.kept[i].given(1.0);
            ms += reach * e.step + (reach - kept) * e.verify[i];
            reach = kept;
        }
        ms + reach * e.verify[k + 1]
    }

    fn lookup_share(&self, bucket: usize, how: Reading) -> f32 {
        let prior = K_LA_PRIOR[bucket];
        match how {
            Reading::Given => self.la[bucket].given(prior),
            Reading::Aged => self.la[bucket].aged(prior),
            Reading::Proven => self.la[bucket].given(0.0),
        }
    }

    /// Expected tokens from `l` drafts, each right with probability `p` if those before it are.
    fn expect_lookup(p: f32, l: usize) -> f32 {
        let (mut tokens, mut run) = (1.0, 1.0);
        for _ in 0..l {
            run *= p;
            tokens += run;
        }
        tokens
    }

    /// The plan with the most expected tokens per ms, of up to `max_k` drafts. found: where a lookup's drafts begin,
    /// their bucket and how many there are.
    fn best(
        &self,
        e: &Estimate,
        found: Option<(usize, usize, usize)>,
        max_k: usize,
        how: Reading,
    ) -> Choice {
        let mtp = |k: usize| Choice {
            plan: Plan {
                kind: RoundKind::Mtp,
                k,
                k_mtp: 0,
                at: 0,
                bucket: 0,
                keep_above: 0.0,
            },
            ms: self.mtp_ms(e, k),
            tokens: self.expect_mtp(k, how),
        };
        let mut best = mtp(0);
        for k in 1..=if self.drafts { max_k } else { 0 } {
            let c = mtp(k);
            if c.rate() > best.rate() {
                best = c;
            }
        }
        let Some((at, bucket, n)) = found.filter(|_| self.rounds) else {
            return best;
        };
        // The gate asks the draft head, whose first draft the round then needs anyway if it is rejected. It makes no
        // sense where that head's drafts do not pay, nor for a kind of match that is nearly always right. The share is
        // that of all lookups, used or not. Those that pass a gate are right more often, so a gated plan is worth more
        // than it says here.
        let p = self.lookup_share(bucket, how);
        let k_mtp = best.plan.k;
        let gated = k_mtp > 0 && p < K_GATE_SKIP;
        // What a rejected gate leaves is the round there would be without the lookup. So the lookup is worth it if the
        // rounds it passes are better than that one.
        for l in 1..=n.min(max_k) {
            let c = Choice {
                plan: Plan {
                    kind: if gated {
                        RoundKind::LookupGated
                    } else {
                        RoundKind::Lookup
                    },
                    k: l,
                    k_mtp,
                    at,
                    bucket,
                    keep_above: 0.0,
                },
                ms: e.verify[l + 1] + if gated { e.first } else { e.fill },
                tokens: Self::expect_lookup(p, l),
            };
            if c.rate() > best.rate() {
                best = c;
            }
        }
        best
    }

    /// The plan with the doubt at which the draft head is to stop. That goes by the tokens per ms of its own best
    /// round, also where a lookup is expected to give more: the head makes its drafts if the lookup has just proved
    /// wrong.
    fn stopping(&self, plan: Plan, e: &Estimate, max_k: usize) -> Plan {
        if plan.k == 0 || plan.kind == RoundKind::Lookup {
            return plan;
        }
        let rate = self.best(e, None, max_k, Reading::Given).rate();
        let trust = &self.costs.trust[usize::from(self.sampled)];
        Plan {
            keep_above: trust.least(rate * e.column),
            ..plan
        }
    }

    /// Plans as [`crate::policy::Policy::plan`] does.
    pub(crate) fn plan(&mut self, h: &[i32], room: usize, max_k: usize) -> Plan {
        let max_k = max_k.min(room);
        let plain = Plan {
            kind: RoundKind::Mtp,
            k: 0,
            k_mtp: 0,
            at: 0,
            bucket: 0,
            keep_above: 0.0,
        };
        let found = lookup_long(h, NGRAM_MIN, MATCH_MOST)
            .map(|(at, n_match)| (at, la_bucket(n_match), h.len() - at));
        self.found = found.map(|(at, bucket, n)| (bucket, h[at..at + n.min(max_k)].to_vec()));
        let Some(e) = self.costs.estimate() else {
            return plain;
        };
        if self.lead.is_some_and(|l| l < 0.0) {
            return plain;
        }
        let best = self.best(&e, found, max_k, Reading::Given);
        // Saved up for a try or two, not for a row of them.
        let limit = 2.0 * e.verify[1];
        self.budget = (self.budget + TRY_SHARE * best.ms).min(limit);

        // One sample may have been anything, and all else is measured against it: two more follow soon.
        let one = &self.costs.verify[1];
        let since = self.costs.round - one.last().unwrap_or(0);
        if best.plan.k > 0 && one.0.len() < 3 && since >= 4 {
            return plain;
        }
        let plain_ms = e.verify[1] + e.fill;
        let stale_plain =
            since >= PLAIN_STALE || (since >= PLAIN_AGE && best.rate() * plain_ms < PLAIN_MATTERS);
        if best.plan.k > 0 && stale_plain {
            let loss = (plain_ms - 1.0 / best.rate()).max(0.0);
            if self.pay(loss, limit) {
                return plain;
            }
        }
        let other = self.best(&e, found, max_k, Reading::Aged);
        if other.plan != best.plan {
            let proven = match other.plan.kind {
                RoundKind::Mtp => self.expect_mtp(other.plan.k, Reading::Proven),
                _ => Self::expect_lookup(
                    self.lookup_share(other.plan.bucket, Reading::Proven),
                    other.plan.k,
                ),
            };
            let loss = (other.ms - proven / best.rate()).max(0.0);
            if self.pay(loss, limit) {
                return self.stopping(other.plan, &e, max_k);
            }
        }
        self.stopping(best.plan, &e, max_k)
    }

    /// Takes a loss from the budget if it is there. One that is more than can be saved up needs a full budget, and is
    /// paid off afterwards.
    fn pay(&mut self, loss: f32, limit: f32) -> bool {
        if self.budget < loss.min(limit) {
            return false;
        }
        self.budget -= loss;
        true
    }

    /// Learns as [`crate::policy::Policy::learn`] does.
    pub(crate) fn learn(&mut self, plan: &Plan, out: &RoundOut, n: usize) {
        let gate = plan.kind == RoundKind::LookupGated;
        let from_lookup = plan.kind != RoundKind::Mtp && !out.gate_rejected;
        let asked = match plan.kind {
            RoundKind::Mtp => plan.k,
            _ if out.gate_rejected => plan.k_mtp,
            _ => 0,
        };
        // One more was made if the head stopped.
        let chained = match asked {
            0 => 0,
            _ if plan.keep_above > 0.0 && out.k < asked => out.k,
            _ => out.k.saturating_sub(1),
        };
        let drafted = asked > 0 || gate;
        self.costs.learn(out, drafted, chained);

        // A pass or a draft that something else held up says nothing about drafts. Else what was measured counts, not
        // what was expected: a width is also chosen because it is taken for faster than it is.
        if let Some(e) = self.costs.estimate()
            && out.verify_ms.is_finite()
            && out.first_ms.is_finite()
            && out.chain_ms.is_finite()
        {
            let plain = e.verify[1] + e.fill;
            let cut = |ms: f32, usual: f32| ms.max(0.0).min(SLOW * usual);
            let first = if drafted { e.first } else { e.fill };
            let ms = cut(out.verify_ms, e.verify[(out.k + 1).min(K_MAX_COLS)])
                + cut(out.first_ms, first)
                + cut(out.chain_ms, chained.max(1) as f32 * e.step);
            let lead = self.lead.unwrap_or(LEAD_START * plain);
            let lead = lead + n as f32 * plain - (1.0 - LOSS_SHARE) * ms;
            self.lead = Some(lead.min(LEAD_MOST * plain));
        }

        let got = n - 1;
        let found = self.found.take();
        let of_drafts = self.acc.iter_mut().chain(&mut self.kept);
        for e in of_drafts.chain(&mut self.la) {
            e.idle = e.idle.saturating_add(1);
        }
        if from_lookup {
            for i in 0..(got + 1).min(out.k) {
                self.la[plan.bucket].add(i < got);
            }
            if gate {
                self.acc[1].add(got > 0);
            }
        } else {
            // A draft that was asked for and was not kept or could not be made is as good as a wrong one.
            for (i, e) in self.acc[1..=(got + 1).min(asked)].iter_mut().enumerate() {
                e.add(i < got);
            }
            for (i, e) in self.kept[1..=(out.k + 1).min(asked)].iter_mut().enumerate() {
                e.add(i < out.k);
            }
            // What a lookup would have given, also one that the gate rejected: it may be used without a gate next time.
            if let Some((bucket, drafts)) = found {
                for (draft, token) in drafts.iter().zip(&out.target[..n]) {
                    self.la[bucket].add(draft == token);
                    if draft != token {
                        break;
                    }
                }
            }
            if asked > 0 {
                self.costs.trust[usize::from(self.sampled)].add(&out.draft_p[1..], got);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use hyperburn_sys::engine::ModelInfo;

    use super::*;
    use crate::policy::Policy;

    /// A time by columns, or a probability by a draft's place.
    type By = fn(usize) -> f32;

    const FIRST_MS: f32 = 1.4;
    const STEP_MS: f32 = 1.2;
    const FILL_MS: f32 = 0.2;
    const MAX_K: usize = K_MAX_COLS - 1;

    /// What the draft head says about its drafts.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Says {
        /// Nothing, and it never stops. A draft is right as often as its place says.
        Nothing,
        /// How likely the draft is right, which differs from one to the next ([`Sim::likely`]).
        Truth,
        /// Numbers that have nothing to do with it.
        Noise,
        /// Far too much: a third of the doubt there is.
        TooMuch,
        /// What is true, to a policy that does not listen.
        Unheard,
        /// What would be true, but the drafts it is sure of are nearly always wrong.
        Lies,
    }

    /// An engine whose passes take what `pass_ms` says, on a text whose drafts are right as often as given.
    struct Sim {
        rng: u64,
        /// By columns.
        pass_ms: fn(usize) -> f32,
        /// Each pass takes up to this share more or less.
        noise: f32,
        /// The share of passes that take ten times as long.
        stalls: f32,
        /// P(an MTP draft is right | those before it are), by its place from 0 on.
        right: fn(usize) -> f32,
        says: Says,
        /// P(a lookup's draft is right | those before it are), or no lookup ever finds anything.
        lookup: Option<f32>,
        has_mtp: bool,
        h: Vec<i32>,
        /// Rounds by columns.
        widths: [usize; K_MAX_COLS + 1],
        lookups: usize,
        /// What the rounds take on average. Noise makes all kinds of rounds longer alike, but with few samples not
        /// evenly so.
        ms: f64,
        tokens: usize,
    }

    /// The simulated engine of the design: 22 ms and 8 ms for each column after the first.
    fn dear(t: usize) -> f32 {
        22.0 + 8.0 * (t as f32 - 1.0)
    }

    impl Sim {
        fn new(seed: u64, right: fn(usize) -> f32) -> Self {
            Self {
                rng: seed * 2 + 1,
                pass_ms: dear,
                noise: 0.0,
                stalls: 0.0,
                right,
                says: Says::Nothing,
                lookup: None,
                has_mtp: true,
                h: vec![0],
                widths: [0; K_MAX_COLS + 1],
                lookups: 0,
                ms: 0.0,
                tokens: 0,
            }
        }

        fn policy(&self) -> Policy {
            Policy::new_for(&self.info())
        }

        fn info(&self) -> ModelInfo {
            ModelInfo {
                vocab: 0,
                n_layers: 1,
                d_model: 1,
                max_seq: 1 << 20,
                has_mtp: self.has_mtp,
                max_cols: 16,
                n_snapshot_slots: 0,
                vram_bytes: 0,
                routed_experts: true,
                decodes_as_prefill: true,
            }
        }

        /// In [0, 1).
        fn random(&mut self) -> f32 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 40) as f32 / (1u64 << 24) as f32
        }

        /// P(the next draft is right | those before it are), where that differs from draft to draft: most are nearly
        /// certain, and the others are anything.
        fn likely(&mut self) -> f32 {
            if self.random() < 0.65 {
                0.96
            } else {
                0.8 * self.random()
            }
        }

        /// A chain of up to `k` drafts: the probabilities the head gives those it keeps, how many of them are right,
        /// and how many it made.
        fn chain(&mut self, k: usize, keep_above: f32) -> (Vec<f32>, usize, usize) {
            let (mut told, mut got, mut all) = (Vec::new(), 0, 1.0);
            for made in 1..=k {
                let likely = self.likely();
                let p = match self.says {
                    Says::Noise => self.random(),
                    Says::TooMuch => 1.0 - (1.0 - likely) / 3.0,
                    _ => likely,
                };
                let right = match self.says {
                    Says::Lies if likely > 0.9 => 0.05,
                    _ => likely,
                };
                let right = self.random() < right;
                all *= p;
                if all < keep_above && self.says != Says::Unheard {
                    return (told, got, made);
                }
                got += usize::from(right && got == told.len());
                told.push(p);
            }
            (told, got, k)
        }

        fn pass(&mut self, t: usize) -> f32 {
            let noise = 1.0 + self.noise * (2.0 * self.random() - 1.0);
            let stall = if self.random() < self.stalls {
                10.0
            } else {
                1.0
            };
            (self.pass_ms)(t) * noise * stall
        }

        /// Rounds until `n` more tokens are there. Returns ms per token.
        fn run(&mut self, p: &mut Policy, n: usize) -> f64 {
            let (ms, tokens) = (self.ms, self.tokens);
            while self.tokens < tokens + n {
                let plan = p.plan(&self.h, 1 << 20, MAX_K);
                let gated = plan.kind == RoundKind::LookupGated;
                let mut from_lookup = plan.kind != RoundKind::Mtp;
                let mut k = plan.k;
                let mut got = 0;
                // How many of a lookup's drafts are right. The draft head agrees with it where it is right, and
                // mostly not where it is wrong.
                let mut found = 0;
                while let Some(q) = self.lookup
                    && found < MAX_K
                    && self.random() < q
                {
                    found += 1;
                }
                let agrees = self.lookup.is_some() && (found > 0 || self.random() < 0.2);
                if from_lookup {
                    got = found.min(k);
                    if gated && !agrees {
                        from_lookup = false;
                        k = plan.k_mtp;
                    }
                }
                let mut draft_p = vec![0.0; k + 1];
                let mut made = if from_lookup { 0 } else { k };
                if !from_lookup && self.says != Says::Nothing {
                    let told;
                    (told, got, made) = self.chain(k, plan.keep_above);
                    k = told.len();
                    draft_p = [vec![0.0], told].concat();
                } else if !from_lookup {
                    while got < k && self.random() < (self.right)(got) {
                        got += 1;
                    }
                }
                assert!(k <= MAX_K && (self.has_mtp || from_lookup || k == 0));
                let head = gated || made > 0;
                // The next token of the text is what a lookup finds, or another one where it is wrong.
                let next = |i: usize| ((self.tokens + 1 + i) % 50) as i32;
                let target: Vec<i32> = (0..=k)
                    .map(|i| if i < found { next(i) } else { -1 })
                    .collect();
                let mut draft = vec![-2; k + 1];
                if k > 0 && agrees {
                    draft[1] = next(0);
                }
                let out = RoundOut {
                    k,
                    gate_rejected: gated && !from_lookup,
                    target,
                    draft,
                    draft_p,
                    first_ms: if head { FIRST_MS } else { FILL_MS },
                    chain_ms: STEP_MS * made.saturating_sub(1) as f32,
                    verify_ms: self.pass(k + 1),
                };
                p.learn(&plan, &out, got + 1);
                self.widths[k + 1] += 1;
                self.lookups += usize::from(from_lookup);
                self.ms += f64::from(out.first_ms + out.chain_ms + (self.pass_ms)(k + 1));
                for _ in 0..=got {
                    // A text that repeats itself, or one in which nothing comes twice.
                    self.tokens += 1;
                    let i = self.tokens as i32;
                    self.h.push(if self.lookup.is_some() { i % 50 } else { i });
                }
                if self.h.len() > 200 {
                    self.h.drain(..100);
                }
            }
            (self.ms - ms) / (self.tokens - tokens) as f64
        }

        /// The usual number of drafts of the rounds since the last call.
        fn usual_k(&mut self) -> usize {
            let w = std::mem::take(&mut self.widths);
            (0..=MAX_K).max_by_key(|&k| w[k + 1]).unwrap()
        }

        /// ms per token without any draft.
        fn plain(&self) -> f64 {
            f64::from((self.pass_ms)(1) + FILL_MS)
        }
    }

    const NOISES: [(f32, f32); 4] = [(0.0, 0.0), (0.15, 0.0), (0.3, 0.02), (0.6, 0.05)];

    /// Drafts that fail are dropped, and what trying them again costs stays under 3 % of plain decoding's time. That is
    /// so from the first request on, whatever the noise, and also if a lookup keeps finding wrong drafts.
    #[test]
    fn drafts_that_fail_cost_little() {
        for (noise, stalls) in NOISES {
            for right in [
                |_| 0.0,
                |_| 0.1,
                |_| 0.25,
                |i| if i == 0 { 0.3 } else { 0.8 },
            ] {
                for lookup in [None, Some(0.0), Some(0.2)] {
                    let (mut spent, mut plain, mut late) = (0.0, 0.0, 0.0);
                    // With the most noise, eight short requests may be 2 % off their mean.
                    let requests = if noise > 0.5 { 32 } else { 8 };
                    for seed in 1..=requests {
                        let mut s = Sim::new(seed, right);
                        (s.noise, s.stalls, s.lookup) = (noise, stalls, lookup);
                        plain = s.plain();
                        let mut p = s.policy();
                        spent += s.run(&mut p, 1024) / requests as f64;
                        if seed > 8 {
                            continue;
                        }
                        s.usual_k();
                        late += s.run(&mut p, 4096) / 8.0;
                        assert_eq!(s.usual_k(), 0, "{noise} {stalls} {lookup:?}");
                    }
                    let what = format!(
                        "noise {noise}, stalls {stalls}, right {} {}, lookup {lookup:?}: {:.3} {:.3}",
                        right(0),
                        right(1),
                        spent / plain,
                        late / plain
                    );
                    println!("{what}");
                    assert!(spent < 1.03 * plain && late < 1.03 * plain, "{what}");
                }
            }
        }
    }

    /// The time per token of the best fixed number of drafts, and that number.
    fn best_fixed(pass_ms: fn(usize) -> f32, right: fn(usize) -> f32) -> (f64, usize) {
        let of = |k: usize| {
            let (mut tokens, mut run) = (1.0, 1.0);
            for i in 0..k {
                run *= right(i);
                tokens += run;
            }
            let drafts = match k {
                0 => FILL_MS,
                _ => FIRST_MS + STEP_MS * (k - 1) as f32,
            };
            (f64::from((pass_ms(k + 1) + drafts) / tokens), k)
        };
        (0..=MAX_K)
            .map(of)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap()
    }

    /// Drafts that are right are used, and as many as pay. On every machine: with passes that take a tenth or five
    /// times as long, and with columns that cost nearly nothing or nearly as much as a pass.
    #[test]
    fn as_many_drafts_as_pay() {
        let machines: [(&str, By); 6] = [
            ("dear", dear),
            ("fast", |t| 0.1 * dear(t) + 3.0),
            ("slow", |t| 5.0 * dear(t)),
            ("flat", |t| 25.0 + 0.3 * t as f32),
            ("steep", |t| 4.0 + 18.0 * t as f32),
            ("step", |t| if t <= 4 { 20.0 } else { 45.0 + t as f32 }),
        ];
        let texts: [(&str, By); 3] = [
            ("all right", |_| 1.0),
            ("mostly right", |i| [0.9, 0.85][i.min(1)]),
            ("sinking", |i| [0.81, 0.78, 0.75, 0.7, 0.6][i.min(4)]),
        ];
        for (machine, pass_ms) in machines {
            for (text, right) in texts {
                let (best, k) = best_fixed(pass_ms, right);
                for (noise, stalls) in [(0.0, 0.0), (0.2, 0.0)] {
                    let (mut first, mut late, mut ks) = (0.0, 0.0, Vec::new());
                    for seed in 1..=8 {
                        let mut s = Sim::new(seed, right);
                        (s.pass_ms, s.noise, s.stalls) = (pass_ms, noise, stalls);
                        let mut p = s.policy();
                        first += s.run(&mut p, 256) / 8.0;
                        s.usual_k();
                        late += s.run(&mut p, 4096) / 8.0;
                        ks.push(s.usual_k());
                    }
                    let what = format!(
                        "{machine}, {text}, noise {noise}: {:.3} {:.3} of the best, {k} drafts; got {ks:?}",
                        first / best,
                        late / best
                    );
                    println!("{what}");
                    assert!(first < 1.15 * best && late < 1.08 * best, "{what}");
                }
            }
        }
    }

    /// ms per token of eight texts whose drafts differ in how likely they are, in the first 512 tokens (some 200
    /// rounds) and in 4096 after them.
    fn told(says: Says) -> (f64, f64) {
        let (mut first, mut late) = (0.0, 0.0);
        for seed in 1..=8 {
            let mut s = Sim::new(seed, |_| 0.0);
            (s.says, s.noise) = (says, 0.1);
            let mut p = s.policy();
            first += s.run(&mut p, 512) / 8.0;
            late += s.run(&mut p, 4096) / 8.0;
        }
        println!("{says:?}: {first:.3}, then {late:.3} ms a token");
        (first, late)
    }

    /// A head that tells which drafts are likely gains over the best fixed number of drafts, from the start.
    #[test]
    fn a_head_that_knows_its_doubts_is_faster() {
        // The mean of Sim::likely, and each draft's is drawn anew.
        let (best, k) = best_fixed(dear, |_| 0.65 * 0.96 + 0.35 * 0.4);
        let (first, late) = told(Says::Truth);
        println!("{k} drafts: {best:.3}");
        assert!(first < 0.96 * best && late < 0.93 * best);
    }

    /// One that says anything costs next to nothing against one that is not listened to.
    #[test]
    fn a_head_that_says_anything_costs_little() {
        let (_, unheard) = told(Says::Unheard);
        let (_, late) = told(Says::Noise);
        assert!(late < 1.01 * unheard);
    }

    /// One that is too sure throughout is as good as one that is right, once some 200 rounds have shown it.
    #[test]
    fn a_head_that_is_too_sure_is_corrected() {
        let (_, truth) = told(Says::Truth);
        let (_, late) = told(Says::TooMuch);
        assert!(late < 1.02 * truth);
    }

    /// A text in which the head was wrong when it was sure does not make the next one slow.
    #[test]
    fn a_bad_text_is_soon_forgotten() {
        let next = |before: Says| {
            let mut ms = 0.0;
            for seed in 1..=8 {
                let mut s = Sim::new(seed, |_| 0.0);
                (s.says, s.noise) = (before, 0.1);
                let mut p = s.policy();
                s.run(&mut p, 4096);
                s.says = Says::Truth;
                let mut p = Policy::with_costs(&s.info(), p.into_costs(), false);
                ms += s.run(&mut p, 512) / 8.0;
            }
            println!("after {before:?}: {ms:.3} ms a token");
            ms
        };
        assert!(next(Says::Lies) < 1.05 * next(Says::Truth));
    }

    /// The chain made after a gate rejects a lookup stops where that of a round without a lookup does. What the lookup
    /// promised has just proved wrong.
    #[test]
    fn a_rejected_lookup_does_not_stop_the_head_earlier() {
        let mut s = Sim::new(3, |_| 0.0);
        s.says = Says::Truth;
        let mut p = s.policy();
        s.run(&mut p, 2000);
        // A kind of lookup that promises much, but not enough to go without a gate.
        let mut l = Learned::new(true, p.into_costs(), false);
        (l.la[2].share, l.la[2].drafts) = (0.88, EVIDENCE);
        let with: Vec<i32> = (0..40).chain(0..20).collect();
        let without: Vec<i32> = (0..60).collect();
        let gated = l.clone().plan(&with, 100, MAX_K);
        let own = l.plan(&without, 100, MAX_K);
        assert_eq!(gated.kind, RoundKind::LookupGated, "{gated:?}");
        assert_eq!(own.kind, RoundKind::Mtp);
        assert!(own.keep_above > 0.0);
        assert_eq!(gated.keep_above, own.keep_above);
    }

    /// The first round is a plain step, whose time is all that the second one needs. A request on an engine that has
    /// run before starts with drafts.
    #[test]
    fn one_plain_step_is_enough_to_begin() {
        let mut s = Sim::new(1, |_| 0.9);
        let mut p = s.policy();
        assert_eq!(p.plan(&s.h, 100, MAX_K).k, 0);
        s.run(&mut p, 1);
        assert_eq!(s.usual_k(), 0);
        let second = p.plan(&s.h, 100, MAX_K);
        assert!(second.kind == RoundKind::Mtp && second.k > 0, "{second:?}");
        assert_eq!(
            p.plan(&s.h, 1, MAX_K).k,
            1,
            "no more than there is room for"
        );
        assert_eq!(p.plan(&s.h, 0, MAX_K).k, 0);
        assert!(p.plan(&s.h, 100, 2).k <= 2);

        s.run(&mut p, 1000);
        let costs = p.into_costs();
        let info = |routed_experts| ModelInfo {
            vocab: 0,
            n_layers: 1,
            d_model: 1,
            max_seq: 4096,
            has_mtp: true,
            max_cols: 16,
            n_snapshot_slots: 0,
            vram_bytes: 0,
            routed_experts,
            decodes_as_prefill: true,
        };
        let mut next = Policy::with_costs(&info(true), costs, false);
        assert!(next.plan(&s.h, 100, MAX_K).k > 0);
        // Without routed experts it is the policy of qwen35.
        assert_eq!(Policy::new_for(&info(false)), Policy::new());
        assert_eq!(Policy::new_for(&info(false)).into_costs(), Costs::default());
    }

    /// One pass that takes ten times as long changes no plan for long, whichever width it hits.
    #[test]
    fn one_slow_pass_changes_little() {
        for slow in 1..=4 {
            let mut s = Sim::new(3, |i| if i < 2 { 1.0 } else { 0.0 });
            let mut p = s.policy();
            s.run(&mut p, 600);
            assert_eq!(s.usual_k(), 2);
            let plan = Plan {
                k: slow - 1,
                ..p.plan(&[0], 100, MAX_K)
            };
            let got = (slow - 1).min(2);
            let out = RoundOut {
                k: slow - 1,
                gate_rejected: false,
                target: vec![0; slow],
                draft: vec![0; slow],
                draft_p: vec![0.0; slow],
                first_ms: FIRST_MS,
                chain_ms: 0.0,
                verify_ms: 10.0 * dear(slow),
            };
            p.learn(&plan, &out, got + 1);
            s.run(&mut p, 90);
            let twos = s.widths[3];
            assert!(
                twos >= 24,
                "after a slow pass of {slow} columns: {:?}",
                s.widths
            );
        }
    }

    /// Nor does a draft of the draft head that something held up, also at the start of a request, when little time has
    /// been saved yet.
    #[test]
    fn one_slow_draft_does_not_stop_drafts() {
        for (first_ms, chain_ms) in [(80.0, STEP_MS), (FIRST_MS, 80.0), (80.0, 80.0)] {
            let mut s = Sim::new(3, |i| if i < 2 { 1.0 } else { 0.0 });
            let mut p = s.policy();
            s.run(&mut p, 600);
            assert_eq!(s.usual_k(), 2);
            let mut p = Policy::with_costs(&s.info(), p.into_costs(), false);
            let plan = Plan {
                k: 2,
                ..p.plan(&[0], 100, MAX_K)
            };
            let out = RoundOut {
                k: 2,
                gate_rejected: false,
                target: vec![0; 3],
                draft: vec![0; 3],
                draft_p: vec![0.0; 3],
                first_ms,
                chain_ms,
                verify_ms: dear(3),
            };
            p.learn(&plan, &out, 1);
            s.run(&mut p, 40);
            assert_eq!(
                s.widths[1], 0,
                "plain steps after drafts of {first_ms} and {chain_ms} ms: {:?}",
                s.widths
            );
        }
    }

    /// A text whose drafts begin to be right is noticed, and so are passes that get cheaper or dearer.
    #[test]
    fn what_changes_is_noticed() {
        for seed in 1..=8 {
            let mut s = Sim::new(seed, |_| 0.0);
            s.noise = 0.1;
            let mut p = s.policy();
            s.run(&mut p, 2000);
            assert_eq!(s.usual_k(), 0);
            s.right = |_| 0.95;
            s.run(&mut p, 300);
            s.usual_k();
            s.run(&mut p, 300);
            assert!(s.usual_k() >= 3, "drafts are right now");

            // Another program needs the CPU: a column costs as much as a pass.
            s.right = |i| if i < 3 { 0.8 } else { 0.5 };
            s.run(&mut p, 500);
            assert!(s.usual_k() >= 1);
            s.pass_ms = |t| 22.0 * t as f32;
            s.run(&mut p, 600);
            s.usual_k();
            s.run(&mut p, 600);
            assert_eq!(s.usual_k(), 0, "drafts do not pay now");
            s.pass_ms = |t| 22.0 + t as f32;
            s.run(&mut p, 1500);
            s.usual_k();
            s.run(&mut p, 600);
            assert!(s.usual_k() >= 3, "drafts pay again");
        }
    }

    /// Lookups that are right are used with a draft head and without one, and those that are wrong are not.
    #[test]
    fn lookups_that_are_right_are_used() {
        for has_mtp in [false, true] {
            for (share, used) in [(0.97, true), (0.05, false)] {
                let mut s = Sim::new(5, |_| 0.5);
                (s.has_mtp, s.lookup) = (has_mtp, Some(share));
                let mut p = s.policy();
                s.run(&mut p, 500);
                s.lookups = 0;
                s.widths = [0; K_MAX_COLS + 1];
                let ms = s.run(&mut p, 1000);
                let rounds: usize = s.widths.iter().sum();
                assert_eq!(s.lookups * 2 > rounds, used, "{has_mtp} {share}");
                assert!(s.lookups * 20 < rounds || used, "{has_mtp} {share}");
                assert!(ms < s.plain() * if used { 0.7 } else { 1.03 });
            }
        }
    }

    /// The drafts of a lookup come from the place that matches the end of the history furthest, not from the latest of
    /// those that match a few tokens of it.
    #[test]
    fn a_copy_goes_on_where_it_matches_furthest() {
        let s = Sim::new(1, |_| 0.0);
        let mut p = s.policy();
        let plan = p.plan(&[0], 64, MAX_K);
        let plain = RoundOut {
            k: 0,
            gate_rejected: false,
            target: vec![0],
            draft: vec![0],
            draft_p: vec![0.0],
            first_ms: FILL_MS,
            chain_ms: 0.0,
            verify_ms: dear(1),
        };
        p.learn(&plan, &plain, 1);
        let long: Vec<i32> = (1..=12).collect();
        let copied = [&long[..], &[50; 12], &long[5..], &[60; 12], &long[..]].concat();
        let plan = p.plan(&copied, 64, MAX_K);
        assert_ne!(plan.kind, RoundKind::Mtp);
        assert_eq!(copied[plan.at], 50);
    }

    /// A lookup that began badly is used again once the text shows that it would be right, also while the head's drafts
    /// do well: every round shows it, whatever its drafts were.
    #[test]
    fn a_lookup_that_began_badly_is_used_again() {
        for seed in 1..=8 {
            let mut s = Sim::new(seed, |_| 0.95);
            s.lookup = Some(0.3);
            let mut p = s.policy();
            s.run(&mut p, 100);
            s.lookup = Some(0.99);
            s.run(&mut p, 200);
            (s.lookups, s.widths) = (0, [0; K_MAX_COLS + 1]);
            s.run(&mut p, 1000);
            let rounds: usize = s.widths.iter().sum();
            println!("seed {seed}: {} lookups in {rounds} rounds", s.lookups);
            assert!(s.lookups * 2 > rounds, "seed {seed}");
        }
    }

    /// A long run on a strongly convex cost curve (e.g. fused up to 4 columns, steeply dearer beyond) must never
    /// extrapolate a negative one-column intercept and disable speculation.
    #[test]
    fn convex_curve_over_long_run_keeps_drafting() {
        let convex: By = |t| {
            if t <= 4 {
                20.0 + 1.5 * (t as f32 - 1.0)
            } else {
                20.0 + 18.0 * (t as f32 - 1.0)
            }
        };
        let (best, _) = best_fixed(convex, |_| 0.85);
        for seed in 1..=4 {
            let mut s = Sim::new(seed, |_| 0.85);
            s.pass_ms = convex;
            let mut p = s.policy();
            s.run(&mut p, 4000);
            s.usual_k();
            let late = s.run(&mut p, 4000);
            assert!(
                s.usual_k() > 0,
                "seed {seed}: dropped to plain {:?}",
                s.widths
            );
            assert!(
                late < 1.08 * best,
                "seed {seed}: late {late:.3} vs best {best:.3}"
            );
            let est = p.into_costs().estimate().unwrap();
            assert!(
                est.verify[1] > 15.0 && est.verify[1] < 25.0,
                "{:?}",
                est.verify
            );
        }
    }

    /// Zero, negative, or non-finite timings from a synthetic engine or coarse clock never produce NaN or division by
    /// zero.
    #[test]
    fn zero_and_non_finite_timings_do_not_produce_nan() {
        let mut l = Learned::new(true, Costs::default(), false);
        let plain = l.plan(&[1, 2, 3], 64, MAX_K);
        let mk = |verify_ms: f32, first_ms: f32, chain_ms: f32, k: usize| RoundOut {
            k,
            gate_rejected: false,
            target: vec![0; k + 1],
            draft: vec![0; k + 1],
            draft_p: vec![0.0; k + 1],
            first_ms,
            chain_ms,
            verify_ms,
        };
        l.learn(&plain, &mk(0.0, 0.0, 0.0, 0), 1);
        l.learn(&plain, &mk(f32::NAN, f32::INFINITY, -1.0, 0), 1);
        let e = l.costs.estimate().unwrap();
        assert!(e.verify.iter().all(|v| v.is_finite() && *v >= MIN_MS));
        assert!(e.first.is_finite() && e.step.is_finite() && e.fill.is_finite());
        let next = l.plan(&[1, 2, 3], 64, MAX_K);
        assert!(next.k > 0, "zero-cost engine should still draft: {next:?}");
    }
}
