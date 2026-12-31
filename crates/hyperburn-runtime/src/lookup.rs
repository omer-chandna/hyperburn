//! Prompt lookup: drafts copied from an earlier occurrence of the sequence's current suffix.
//!
//! Ported from `lookup` in qwen-coder-kernel's `qwen35_model.cu` (8461273).

/// The longest `n` in `[n_min, n_max]` such that the last `n` tokens of `h` occur earlier in `h`
/// (an occurrence may overlap the suffix). Returns `(at, n)`, where `at` is the index of the token
/// that followed the most recent such occurrence, or `None` when no suffix of those lengths repeats.
/// `n_min` below 1 counts as 1 (the source's caller clamps it so).
pub fn lookup(h: &[i32], n_min: usize, n_max: usize) -> Option<(usize, usize)> {
    let len = h.len();
    let n_min = n_min.max(1);
    let top = n_max.min(len.checked_sub(1)?);
    let last = h[len - 1];
    for n in (n_min..=top).rev() {
        let suffix = &h[len - n..];
        // Most recent first. Comparing the occurrence's last token first rejects most starts at
        // once; the result is the source's.
        for s in (0..len - n).rev() {
            if h[s + n - 1] == last && h[s..s + n] == *suffix {
                return Some((s + n, n));
            }
        }
    }
    None
}

/// Finds what [`lookup`] does, in one pass over the history whatever `n_max` is, for matches of many tokens. At worst,
/// in a long run of one token, it compares `n_max` tokens at every place.
pub fn lookup_long(h: &[i32], n_min: usize, n_max: usize) -> Option<(usize, usize)> {
    let last = h.len().checked_sub(1)?;
    // The longest match so far: the token after it, and its length.
    let (mut at, mut n) = (0, n_min.max(1) - 1);
    // Where the matches not yet looked at end: before this. The most recent comes first, so of matches of one length
    // the first one found stays.
    let mut end = last;
    while n < n_max && n < end {
        // A longer match ends likewise and also has the token that the last one lacked. Few places pass this, and to
        // look at both at once is one branch that is nearly always right.
        let (ends, lacked) = (h[last], h[last - n]);
        let mut places = h[n..end].iter().zip(&h[..end - n]);
        let Some(place) = places.rposition(|(a, b)| (a ^ ends) | (b ^ lacked) == 0) else {
            break;
        };
        end = place + n;
        let pairs = h[..=end].iter().rev().zip(h.iter().rev());
        let same = pairs.take(n_max).take_while(|(a, b)| a == b).count();
        if same > n {
            (at, n) = (end + 1, same);
        }
    }
    (at > 0).then_some((at, n))
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    /// The source's loop, written out as it is in C++, for comparing on many histories.
    fn lookup_source(h: &[i32], n_min: i32, n_max: i32) -> (i32, i32) {
        let l = h.len() as i32;
        let mut n = n_max.min(l - 1);
        while n >= n_min {
            let suf = &h[(l - n) as usize..];
            let mut s = l - n - 1;
            while s >= 0 {
                if h[s as usize..(s + n) as usize] == *suf {
                    return (s + n, n);
                }
                s -= 1;
            }
            n -= 1;
        }
        (-1, 0)
    }

    #[test]
    fn equals_the_source_loop_on_small_alphabets() {
        let mut x = 0x2545_f491u32;
        for case in 0..4000 {
            let len = case % 40;
            let vocab = 2 + (case % 5) as u32;
            let h: Vec<i32> = (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    (x % vocab) as i32
                })
                .collect();
            for (n_min, n_max) in [(2, 6), (1, 3), (3, 3), (2, 1)] {
                let want = match lookup_source(&h, n_min, n_max) {
                    (-1, _) => None,
                    (at, n) => Some((at as usize, n as usize)),
                };
                assert_eq!(
                    lookup(&h, n_min as usize, n_max as usize),
                    want,
                    "{h:?} [{n_min}, {n_max}]"
                );
            }
            for (n_min, n_max) in [(2, 6), (1, 3), (3, 3), (2, 1), (0, 32), (2, 32)] {
                assert_eq!(
                    lookup_long(&h, n_min, n_max),
                    lookup(&h, n_min, n_max),
                    "{h:?} [{n_min}, {n_max}]"
                );
            }
        }
    }

    /// A copy goes on from where all that was copied so far stands, not from the last place that ends likewise. Of
    /// places that match equally far, the last one counts.
    #[test]
    fn the_longest_match_wins_over_the_latest() {
        let long: Vec<i32> = (1..=12).collect();
        let h = [&long[..], &[50, 51], &long[5..], &[60, 61], &long[..]].concat();
        assert_eq!(lookup(&h, 2, 6), Some((21, 6)));
        assert_eq!(lookup_long(&h, 2, 32), Some((12, 12)));
        assert_eq!(h[12], 50);
        // Both match as far as it looks.
        assert_eq!(lookup_long(&h, 2, 7), Some((21, 7)));
        assert_eq!(lookup_long(&h, 13, 32), None);
    }

    /// Every round searches the whole context. The last token of these histories is as frequent as the most frequent
    /// ones in code.
    #[test]
    #[ignore = "measures a time: run it in an optimized build"]
    fn a_long_history_is_searched_quickly() {
        const LEN: usize = 260_000;
        let mut x = 0x2545_f491u32;
        let mut text: Vec<i32> = (0..LEN)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                if x % 100 < 5 { 7 } else { (x % 50_000) as i32 }
            })
            .collect();
        text[LEN - 1] = 7;
        let mut copied = text.clone();
        copied.copy_within(LEN - 40.., 100);
        let mut unknown = text.clone();
        unknown[LEN - 1] = 60_000;
        for (what, h, found) in [
            ("a match of any length", &text, None),
            ("a copy of the start", &copied, Some(Some((140, 32)))),
            ("no match", &unknown, Some(None)),
        ] {
            let mut least = Duration::MAX;
            for _ in 0..50 {
                let t = Instant::now();
                let got = std::hint::black_box(lookup_long(std::hint::black_box(h), 2, 32));
                least = least.min(t.elapsed());
                assert!(found.is_none_or(|f| f == got), "{what}: {got:?}");
            }
            println!("{what}: {least:?}");
            assert!(least < Duration::from_micros(200), "{what}: {least:?}");
        }
    }
}
