//! How far the draft head can be trusted when it says how sure it is of a draft, for [`crate::learned`].

use crate::learned::DRAFT_PRIOR;
use crate::policy::K_MAX_COLS;

/// Classes of drafts by how sure the head is of them.
const CLASSES: usize = 8;
/// The weight of the head's own word about a class, in drafts.
const WORD_WEIGHT: f32 = 8.0;
/// What is left of the weight of drafts seen after a round with drafts of the head. So what a class was once found to
/// be is forgotten if its drafts are not made any more.
const TRUST_AGING: f32 = 0.998;
/// Most drafts that what earlier requests have shown counts for in a new one, by class and by place. Enough to start
/// with what is known of the head, and little enough for a text that differs to be noticed.
const CARRIED: f32 = 32.0;

/// How often drafts of one kind counted: that they and all before them were right.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Seen {
    share: f32,
    /// The drafts it is the share of, the older the less they weigh.
    drafts: f32,
}

impl Seen {
    fn add(&mut self, counted: f32) {
        self.drafts += 1.0;
        self.share += (counted - self.share) / self.drafts;
    }

    /// The share together with what is assumed without drafts, and the weight of both.
    fn with(&self, word: f32) -> (f32, f32) {
        let weight = self.drafts + WORD_WEIGHT;
        let share = (self.share * self.drafts + word * WORD_WEIGHT) / weight;
        (share, weight)
    }
}

/// What the draft head's own probabilities are worth.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Trust {
    /// The drafts by how sure the head was that they count: the product of the probabilities it gave them and those
    /// before. The classes are equal parts of 0 to 1.
    classes: [Seen; CLASSES],
    /// The same drafts by their places in the chain, from 1 on.
    places: [Seen; K_MAX_COLS],
    /// By how much the classes tell better than the places which drafts count, in squares of what each was wrong by.
    /// Below 0, the head knows nothing that its drafts' places do not tell.
    gain: f32,
}

impl Trust {
    /// The middle of a class, which is what the head says of its drafts.
    fn middle(class: usize) -> f32 {
        (class as f32 + 0.5) / CLASSES as f32
    }

    /// For the start of a new request, whose text may be another one.
    pub(crate) fn carry_over(&mut self) {
        let sum = |t: &Self| t.classes.iter().map(|c| c.drafts).sum::<f32>();
        let before = sum(self);
        for seen in self.classes.iter_mut().chain(&mut self.places) {
            seen.drafts = seen.drafts.min(CARRIED);
        }
        // It is a sum over these drafts.
        if before > 0.0 {
            self.gain *= sum(self) / before;
        }
    }

    /// The drafts of a round: the probabilities the head gave them, how many of them were right.
    pub(crate) fn add(&mut self, given: &[f32], right: usize) {
        for seen in self.classes.iter_mut().chain(&mut self.places) {
            seen.drafts *= TRUST_AGING;
        }
        self.gain *= TRUST_AGING;
        let mut sure = 1.0;
        for (place, p) in (1..).zip(given) {
            sure *= p;
            let counted = f32::from(u8::from(place <= right));
            // What is no number is in class 0.
            let c = ((sure * CLASSES as f32) as usize).min(CLASSES - 1);
            let by_class = self.classes[c].with(Self::middle(c)).0;
            let by_place = self.places[place].with(DRAFT_PRIOR.powi(place as i32)).0;
            self.gain += (by_place - counted).powi(2) - (by_class - counted).powi(2);
            self.classes[c].add(counted);
            self.places[place].add(counted);
        }
    }

    /// How sure the head must be of a draft for it to count with probability `p`: on the line from (0, 0) through the
    /// middles of the classes to (1, 1). 0 if the head knows nothing.
    pub(crate) fn least(&self, p: f32) -> f32 {
        if self.gain < 0.0 {
            return 0.0;
        }
        // Classes that seem worse than those below them are made one with them: share, weight, number of classes.
        let mut runs: Vec<(f32, f32, usize)> = Vec::with_capacity(CLASSES);
        for (c, seen) in self.classes.iter().enumerate() {
            let (share, weight) = seen.with(Self::middle(c));
            let mut run = (share, weight, 1);
            while let Some(&(share, weight, n)) = runs.last()
                && share >= run.0
            {
                let both = weight + run.1;
                run = ((share * weight + run.0 * run.1) / both, both, n + run.2);
                runs.pop();
            }
            runs.push(run);
        }
        let shares = runs.iter().flat_map(|r| std::iter::repeat_n(r.0, r.2));
        let points = shares
            .enumerate()
            .map(|(c, share)| (Self::middle(c), share));
        let mut before = (0.0, 0.0);
        for at in points.chain([(1.0, 1.0)]) {
            if p <= at.1 {
                return before.0 + (at.0 - before.0) * (p - before.1) / (at.1 - before.1);
            }
            before = at;
        }
        // More than certain: no draft pays.
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Before any draft, the head is taken at its word. Afterwards its word is what was seen of it, a likelier draft
    /// never has to be less sure, and probabilities of 0 or 1 or that are no number leave a number.
    #[test]
    fn trust_begins_with_the_heads_word() {
        let mut t = Trust::default();
        for p in [0.0, 0.03, 0.3, 0.5, 0.9, 1.0, 1.5] {
            assert!((t.least(p) - p).abs() < 1e-6, "{p}: {}", t.least(p));
        }
        // Drafts of which the head is sure to 0.7 count in one case of four; those from 0.875 on always do.
        for i in 0..400 {
            t.add(&[0.7], usize::from(i % 4 == 0));
            t.add(&[0.99], 1);
        }
        assert!(t.least(0.2) < 0.7 && t.least(0.4) > 0.7 && t.least(0.9) < 1.0);
        for given in [f32::NAN, 0.0, 1.0, f32::INFINITY, -1.0] {
            t.add(&[given; { K_MAX_COLS - 1 }], 3);
        }
        let least: Vec<f32> = (0..=20).map(|i| t.least(i as f32 / 20.0)).collect();
        assert!(
            least.is_sorted() && least[0] >= 0.0 && least[20] <= 1.0,
            "{least:?}"
        );
    }
}
