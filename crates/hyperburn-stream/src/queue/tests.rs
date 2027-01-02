use super::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Long enough for any read here; a test that needs it hangs, and fails.
const LONG: Duration = Duration::from_secs(20);

type Start = fn(&[PathBuf], usize) -> io::Result<ReadQueue>;

/// Every way this platform can read: its own, and the thread pool.
const STARTS: &[(&str, Start)] = &[("default", ReadQueue::new), ("pool", ReadQueue::with_pool)];

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i * 31 + i / 4096 * 7) % 251) as u8)
        .collect()
}

fn file(dir: &Path, name: &str, len: usize) -> (PathBuf, Vec<u8>) {
    let data = pattern(len);
    let path = dir.join(name);
    std::fs::write(&path, &data).unwrap();
    (path, data)
}

/// Pseudo-random numbers below `n` (splitmix64).
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// A destination with guard bytes on both sides, read through raw pointers only: the queue may be
/// writing to it.
struct Dst {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: owned heap memory.
unsafe impl Send for Dst {}

const GUARD: usize = 16;
const UNTOUCHED: u8 = 0xee;

impl Dst {
    fn new(len: usize) -> Self {
        let b = vec![UNTOUCHED; len + 2 * GUARD].into_boxed_slice();
        Self {
            ptr: Box::into_raw(b).cast(),
            len,
        }
    }

    fn request(&self, file: usize, offset: usize, tag: u64) -> Request {
        Request {
            file,
            offset: offset as u64,
            len: self.len,
            // SAFETY: inside the allocation.
            dst: unsafe { self.ptr.add(GUARD) },
            tag,
        }
    }

    /// The bytes with the guards, once the queue is done with them.
    fn all(&self) -> Vec<u8> {
        // SAFETY: the allocation has this length, and no request for it is under way.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len + 2 * GUARD) }.to_vec()
    }

    fn check(&self, want: &[u8], what: &str) {
        let all = self.all();
        assert!(all[GUARD..GUARD + self.len] == *want, "{what}: wrong bytes");
        assert!(
            all[..GUARD].iter().all(|b| *b == UNTOUCHED),
            "{what}: before"
        );
        assert!(
            all[GUARD + self.len..].iter().all(|b| *b == UNTOUCHED),
            "{what}: after"
        );
    }
}

impl Drop for Dst {
    fn drop(&mut self) {
        let all = std::ptr::slice_from_raw_parts_mut(self.ptr, self.len + 2 * GUARD);
        // SAFETY: from `Box::into_raw` in `new`.
        drop(unsafe { Box::from_raw(all) });
    }
}

fn submit(q: &ReadQueue, r: Request) {
    // SAFETY: every test keeps its `Dst`s until the queue is done with them.
    unsafe { q.submit(r) }.expect("submit");
}

/// Polls until `n` completions have come, each tag at most once.
fn collect(q: &ReadQueue, n: usize) -> HashMap<u64, io::Result<()>> {
    let mut got = HashMap::new();
    let mut batch = Vec::new();
    while got.len() < n {
        assert!(
            q.poll(&mut batch, 7, LONG) > 0,
            "{} of {n} completions, then none",
            got.len()
        );
        assert!(batch.len() <= 7);
        for c in batch.drain(..) {
            assert!(
                got.insert(c.tag, c.result).is_none(),
                "tag {} came twice",
                c.tag
            );
        }
    }
    assert_eq!(
        q.poll(&mut batch, 7, LONG),
        0,
        "more completions than requests"
    );
    got
}

#[test]
fn random_unaligned_reads_equal_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let (a, da) = file(dir.path(), "a.bin", (9 << 20) + 123);
    let (b, db) = file(dir.path(), "b.bin", 70_001);
    for (name, start) in STARTS {
        let q = start(&[a.clone(), b.clone()], 32).unwrap();
        let mut rng = Rng(8);
        let mut want = Vec::new();
        for tag in 0..1000 {
            let f = usize::from(tag % 5 == 0);
            let data = [&da, &db][f];
            // Now and then more than a piece.
            let most = if tag % 100 == 1 { 3 * PIECE } else { 9000 };
            let len = 1 + rng.below(most);
            let offset = rng.below(data.len() - len.min(data.len() - 1));
            let len = len.min(data.len() - offset);
            let dst = Dst::new(len);
            submit(&q, dst.request(f, offset, tag));
            want.push((dst, &data[offset..offset + len]));
        }
        let got = collect(&q, want.len());
        for (tag, (dst, want)) in want.iter().enumerate() {
            let r = &got[&(tag as u64)];
            assert!(r.is_ok(), "{name}: read {tag}: {r:?}");
            dst.check(want, &format!("{name}: read {tag}"));
        }
    }
}

#[test]
fn a_range_past_the_end_fails_alone() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 50_000);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        // One byte too many, wholly outside, and an end that overflows.
        let bad = [49_901, 50_000, 1 << 40, usize::MAX - 5];
        let dsts: Vec<_> = (0..40).map(|_| Dst::new(100)).collect();
        for (i, dst) in dsts.iter().enumerate() {
            let offset = if i % 2 == 0 {
                i * 1001
            } else {
                bad[i / 2 % bad.len()]
            };
            submit(&q, dst.request(0, offset, i as u64));
        }
        let got = collect(&q, dsts.len());
        for (i, dst) in dsts.iter().enumerate() {
            let r = &got[&(i as u64)];
            if i % 2 == 0 {
                assert!(r.is_ok(), "{name}: read {i}: {r:?}");
                dst.check(&data[i * 1001..i * 1001 + 100], name);
            } else {
                let e = r.as_ref().unwrap_err();
                assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{name}: {e}");
            }
        }
        // The last 100 bytes are inside.
        submit(&q, dsts[0].request(0, 49_900, 1));
        assert!(collect(&q, 1)[&1].is_ok(), "{name}");
        dsts[0].check(&data[49_900..], name);
    }
}

/// The file has become shorter than it was when the queue opened it.
#[test]
fn an_end_met_while_reading_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    for (name, start) in STARTS {
        let (path, data) = file(dir.path(), "f.bin", 3 * PIECE);
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let cut = PIECE + 5000;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(cut as u64)
            .unwrap();
        // Inside, across the new end within a piece, across it in the second piece, beyond it.
        let cases = [
            (cut - 300, 300, true),
            (cut - 300, 400, false),
            (0, 2 * PIECE, false),
            (2 * PIECE, 100, false),
        ];
        let dsts: Vec<_> = cases.iter().map(|c| Dst::new(c.1)).collect();
        for (i, (dst, c)) in dsts.iter().zip(cases).enumerate() {
            submit(&q, dst.request(0, c.0, i as u64));
        }
        let got = collect(&q, cases.len());
        for (i, (dst, (offset, len, ok))) in dsts.iter().zip(cases).enumerate() {
            match &got[&(i as u64)] {
                Ok(()) => {
                    assert!(ok, "{name}: case {i}");
                    dst.check(&data[offset..offset + len], name);
                }
                Err(e) => {
                    assert!(!ok, "{name}: case {i}: {e}");
                    assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{name}: {e}");
                }
            }
        }
    }
}

#[test]
fn what_cannot_be_read_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 5000);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let dst = Dst::new(10);
        // SAFETY: `dst` outlives the queue.
        let e = unsafe { q.submit(dst.request(1, 0, 3)) }.unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{name}");
        // Refused is not accepted: no completion comes, and nothing is waited for.
        assert_eq!(q.poll(&mut Vec::new(), 1, LONG), 0, "{name}");

        let e = start(std::slice::from_ref(&path), 0).err().unwrap();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{name}");
        let e = start(&[dir.path().join("none.bin")], 4).err().unwrap();
        assert_eq!(e.kind(), io::ErrorKind::NotFound, "{name}");
        assert!(e.to_string().contains("none.bin"), "{name}: {e}");
    }
}

#[test]
fn an_empty_range_completes() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 5000);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let r = Request {
            file: 0,
            offset: 5000,
            len: 0,
            dst: std::ptr::null_mut(),
            tag: 9,
        };
        submit(&q, r);
        assert!(collect(&q, 1)[&9].is_ok(), "{name}");
    }
}

#[test]
fn no_more_than_depth_run_and_the_rest_need_no_poll() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 4 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 3).unwrap();
        let dsts: Vec<_> = (0..200).map(|_| Dst::new(100_000)).collect();
        for (i, dst) in dsts.iter().enumerate() {
            submit(&q, dst.request(0, i * 1777, i as u64));
        }
        // Nobody polls, and they all finish.
        let t0 = Instant::now();
        loop {
            let st = q.shared.lock();
            assert!(st.running <= 3, "{name}: {} at once", st.running);
            if st.done.len() == dsts.len() {
                break;
            }
            drop(st);
            assert!(t0.elapsed() < LONG, "{name}: stopped");
            std::thread::yield_now();
        }
        let got = collect(&q, dsts.len());
        for (i, dst) in dsts.iter().enumerate() {
            assert!(got[&(i as u64)].is_ok(), "{name}");
            dst.check(&data[i * 1777..i * 1777 + 100_000], name);
        }
    }
}

/// Whether a queue of [`STARTS`] has threads that help with short requests.
fn has_helpers(name: &str) -> bool {
    cfg!(windows) && name == "default"
}

/// Submits requests while none may be started. Their line is complete when [`release`] opens it.
fn submit_held(q: &ReadQueue, requests: impl IntoIterator<Item = Request>) {
    q.shared.lock().start_at_most = Some(0);
    for r in requests {
        submit(q, r);
    }
}

/// Lets the requests held start. helpers_only: short ones are for the helpers alone.
fn release(q: &ReadQueue, helpers_only: bool) {
    let mut st = q.shared.lock();
    st.start_at_most = None;
    #[cfg(windows)]
    {
        st.helpers_only = helpers_only;
    }
    #[cfg(not(windows))]
    assert!(!helpers_only);
    q.backend.wake(&st, true).unwrap();
}

/// How many requests the helpers have taken.
fn helped(q: &ReadQueue) -> usize {
    let st = q.shared.lock();
    st.log.iter().filter(|s| s.0 == Step::Helped).count()
}

/// `n` short reads spread over `data`, and where each starts.
fn short_reads(n: usize, data: &[u8]) -> Vec<(Dst, usize)> {
    (0..n)
        .map(|i| (Dst::new(72), i * 777 % (data.len() - 72)))
        .collect()
}

fn requests(reads: &[(Dst, usize)]) -> impl Iterator<Item = Request> {
    let of = |(i, (dst, offset)): (usize, &(Dst, usize))| dst.request(0, *offset, i as u64);
    reads.iter().enumerate().map(of)
}

#[cfg(windows)]
#[test]
fn helpers_read_many_short_requests_and_leave_a_few_alone() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 4 << 20);
    for (n, helpers_only) in [(overlapped::BACKLOG, false), (5000, true)] {
        let q = ReadQueue::new(std::slice::from_ref(&path), 8).unwrap();
        let reads = short_reads(n, &data);
        submit_held(&q, requests(&reads));
        {
            // As the next `submit` would, and not as `release`, which wakes them all.
            let mut st = q.shared.lock();
            st.start_at_most = None;
            st.helpers_only = helpers_only;
            q.backend.wake(&st, false).unwrap();
        }
        let got = collect(&q, n);
        for (i, (dst, offset)) in reads.iter().enumerate() {
            assert!(got[&(i as u64)].is_ok(), "{n}: read {i}");
            dst.check(&data[*offset..offset + 72], "short");
        }
        assert_eq!(helped(&q), if helpers_only { n } else { 0 });
    }
}

/// The helpers go back to sleep while a long request is in front, and do not search the line for a short
/// one. Once the first thread has taken it, the many short ones behind it are theirs, without another
/// `submit` to wake them.
#[cfg(windows)]
#[test]
fn helpers_read_the_short_requests_behind_long_ones() {
    const LONGS: usize = 40;
    const SHORTS: usize = 1000;
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 4 << 20);
    let q = ReadQueue::new(&[path], 8).unwrap();
    let longs: Vec<_> = (0..LONGS).map(|_| Dst::new(PIECE)).collect();
    let shorts = short_reads(SHORTS, &data);
    submit_held(
        &q,
        longs
            .iter()
            .map(|dst| dst.request(0, 99, u64::MAX))
            .chain(requests(&shorts))
            .enumerate()
            .map(|(i, r)| Request { tag: i as u64, ..r }),
    );
    {
        let mut st = q.shared.lock();
        st.start_at_most = None;
        st.helpers_only = true;
        // What a helper would get now.
        if let Some(r) = st.take_short() {
            // Nothing may be under way when the buffers are freed.
            st.running -= 1;
            st.start_at_most = Some(0);
            drop(st);
            panic!("request {} has passed the long ones", r.tag);
        }
        // As the next `submit` would, and not as `release`: only the first thread can wake the helpers.
        q.backend.wake(&st, false).unwrap();
    }
    let got = collect(&q, LONGS + SHORTS);
    assert!(got.values().all(|r| r.is_ok()));
    for dst in &longs {
        dst.check(&data[99..][..PIECE], "long");
    }
    for (dst, offset) in &shorts {
        dst.check(&data[*offset..offset + 72], "short");
    }
    assert_eq!(helped(&q), SHORTS);
}

/// Experts are long requests and n-gram rows short ones. Everything is taken in the order it came in, so
/// no row passes an expert, and the helpers add nothing to the experts in flight.
#[test]
fn long_requests_keep_their_order_and_their_share_among_short_ones() {
    const DEPTH: usize = 4;
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 4 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), DEPTH).unwrap();
        // 20 long ones after every 1000 short ones, and short ones last.
        let is_long = |i: usize| i % 1020 >= 1000;
        let reads: Vec<_> = (0..4000)
            .map(|i| (Dst::new(if is_long(i) { 300_000 } else { 72 }), i * 777))
            .collect();
        submit_held(&q, requests(&reads));
        // The helpers get the first ones for certain. What follows is for whoever comes first.
        release(&q, has_helpers(name));
        let t0 = Instant::now();
        while has_helpers(name) && helped(&q) == 0 {
            assert!(t0.elapsed() < LONG, "{name}: no help");
            std::thread::yield_now();
        }
        release(&q, false);
        let got = collect(&q, reads.len());
        for (i, (dst, offset)) in reads.iter().enumerate() {
            assert!(got[&(i as u64)].is_ok(), "{name}: read {i}");
            dst.check(&data[*offset..offset + dst.len], name);
        }
        let st = q.shared.lock();
        let (mut next, mut longs) = (0, 0);
        for &(step, tag) in &st.log {
            let long = usize::from(is_long(tag as usize));
            if step == Step::Ended {
                longs -= long;
                continue;
            }
            assert_eq!(tag, next, "{name}: taken out of turn");
            next += 1;
            assert!(
                long == 0 || step == Step::Taken,
                "{name}: {tag} by a helper"
            );
            longs += long;
            assert!(longs <= DEPTH, "{name}: {longs} long ones at once");
        }
        assert_eq!(next, reads.len() as u64, "{name}");
    }
}

/// The same whichever thread reads it: the file has become shorter since the queue opened it.
#[test]
fn a_short_read_that_fails_among_many_fails_alone() {
    let dir = tempfile::tempdir().unwrap();
    for (name, start) in STARTS {
        let (path, data) = file(dir.path(), "f.bin", 4 << 20);
        let q = start(std::slice::from_ref(&path), 8).unwrap();
        let cut = 2 << 20;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(cut as u64)
            .unwrap();
        let reads = short_reads(5000, &data);
        submit_held(&q, requests(&reads));
        release(&q, has_helpers(name));
        let got = collect(&q, reads.len());
        for (i, (dst, offset)) in reads.iter().enumerate() {
            match &got[&(i as u64)] {
                Ok(()) => {
                    assert!(offset + 72 <= cut, "{name}: read {i}");
                    dst.check(&data[*offset..offset + 72], name);
                }
                Err(e) => {
                    assert!(offset + 72 > cut, "{name}: read {i}: {e}");
                    assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{name}: {e}");
                }
            }
        }
        if has_helpers(name) {
            assert_eq!(helped(&q), reads.len());
        }
    }
}

/// Thousands of short requests: each ends once, and nothing is written to its buffer afterwards. Once
/// with every read in flight a helper's, once with all threads at work.
#[test]
fn many_short_requests_end_with_cancel_and_drop() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 4 << 20);
    for (name, start) in STARTS {
        for helpers_only in [false, true] {
            if helpers_only && !has_helpers(name) {
                continue;
            }
            for (polled, cancels) in [(1, true), (1000, true), (1, false), (1000, false)] {
                let q = start(std::slice::from_ref(&path), 8).unwrap();
                let reads = short_reads(5000, &data);
                submit_held(&q, requests(&reads));
                release(&q, helpers_only);
                let mut out = Vec::new();
                while out.len() < polled {
                    assert!(q.poll(&mut out, polled, LONG) > 0, "{name}");
                }
                if helpers_only {
                    assert!(helped(&q) >= polled, "no help");
                }
                let dsts = || reads.iter().map(|(dst, _)| dst);
                if !cancels {
                    drop(q);
                    assert_quiet(dsts(), name);
                    continue;
                }
                q.cancel();
                assert_quiet(dsts(), name);
                q.poll(&mut out, usize::MAX, Duration::ZERO);
                let mut tags: Vec<_> = out.iter().map(|c| c.tag).collect();
                tags.sort_unstable();
                assert!(tags.iter().copied().eq(0..5000), "{name}: not once each");
                for c in out.iter().filter(|c| c.result.is_ok()) {
                    let (dst, offset) = &reads[c.tag as usize];
                    dst.check(&data[*offset..offset + 72], name);
                }
                // The queue goes on.
                let more = short_reads(1000, &data);
                submit_held(&q, requests(&more));
                release(&q, helpers_only);
                assert!(collect(&q, 1000).values().all(|r| r.is_ok()), "{name}");
                for (dst, offset) in &more {
                    dst.check(&data[*offset..offset + 72], name);
                }
            }
        }
    }
}

/// Each thread has its own handles, and its own way back to buffered reads.
#[cfg(windows)]
#[test]
fn a_helper_reads_buffered_what_it_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 4 << 20);
    let q = ReadQueue::new(&[path], 8).unwrap();
    q.shared.lock().refuse_direct = 5;
    let reads = short_reads(1000, &data);
    submit_held(&q, requests(&reads));
    release(&q, true);
    let got = collect(&q, reads.len());
    for (i, (dst, offset)) in reads.iter().enumerate() {
        let r = &got[&(i as u64)];
        assert!(r.is_ok(), "read {i}: {r:?}");
        dst.check(&data[*offset..offset + 72], "refused");
    }
    assert_eq!(helped(&q), reads.len());
    assert!(q.shared.lock().refuse_direct < 5, "not injected");
}

#[test]
fn poll_waits_only_for_what_can_come() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 5000);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let mut out = Vec::new();
        let t0 = Instant::now();
        assert_eq!(q.poll(&mut out, 10, LONG), 0, "{name}");
        assert!(t0.elapsed() < LONG / 2, "{name}: waited for nothing");
        // Completions stay until they are taken, `max` at a time.
        let dst = Dst::new(1);
        for tag in 0..5 {
            submit(&q, dst.request(0, 1 << 20, tag));
        }
        assert_eq!(q.poll(&mut out, 3, LONG), 3, "{name}");
        assert_eq!(q.poll(&mut out, 0, LONG), 0, "{name}");
        assert_eq!(q.poll(&mut out, 3, Duration::ZERO), 2, "{name}");
        assert_eq!(q.poll(&mut out, 3, Duration::ZERO), 0, "{name}");
        assert_eq!(out.len(), 5, "{name}");
    }
}

/// One request at a time, each submitted while the reader is on its way back to sleep after the last:
/// if a wake-up is lost, nothing ever comes. In practice this does not catch such a bug, because the
/// moment in which a wake-up could get lost is too short to hit. It shows only that the sequence works.
#[test]
fn no_wake_up_is_lost() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 1 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 2).unwrap();
        let dst = Dst::new(72);
        let mut rng = Rng(5);
        let mut out = Vec::new();
        for i in 0..10_000usize {
            submit(&q, dst.request(0, i * 100, i as u64));
            // Without sleeping: the reader would be asleep first.
            let t0 = Instant::now();
            while q.poll(&mut out, 1, Duration::ZERO) == 0 {
                assert!(t0.elapsed() < LONG, "{name}: read {i} never came");
                std::hint::spin_loop();
            }
            let c = out.pop().unwrap();
            assert!(c.tag == i as u64 && c.result.is_ok(), "{name}: {c:?}");
            dst.check(&data[i * 100..i * 100 + 72], name);
            for _ in 0..rng.below(100) {
                std::hint::spin_loop();
            }
        }
    }
}

#[test]
fn threads_share_a_queue() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 1 << 20);
    const EACH: usize = 500;
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 8).unwrap();
        std::thread::scope(|s| {
            for t in 0..4usize {
                let (q, data) = (&q, &data);
                s.spawn(move || {
                    let mut rng = Rng(t as u64);
                    let reads: Vec<_> = (0..EACH)
                        .map(|_| (Dst::new(500), rng.below(1_000_000)))
                        .collect();
                    for (i, (dst, offset)) in reads.iter().enumerate() {
                        submit(q, dst.request(0, *offset, (t * EACH + i) as u64));
                    }
                    // A thread may take another's completions: a buffer is checked, and freed,
                    // once none are left.
                    let mut out = Vec::new();
                    while q.poll(&mut out, 16, LONG) > 0 {}
                    assert!(out.iter().all(|c| c.result.is_ok()), "{name}");
                    for (dst, offset) in &reads {
                        dst.check(&data[*offset..offset + 500], name);
                    }
                });
            }
        });
    }
}

/// Copies of the buffers now and a little later: whether anything still writes to them.
fn assert_quiet<'a>(dsts: impl IntoIterator<Item = &'a Dst>, what: &str) {
    let dsts: Vec<_> = dsts.into_iter().collect();
    let before: Vec<_> = dsts.iter().map(|d| d.all()).collect();
    std::thread::sleep(Duration::from_millis(30));
    for (dst, before) in dsts.iter().zip(before) {
        assert!(dst.all() == before, "{what}: written to afterwards");
    }
}

#[test]
fn drop_waits_for_the_reads_in_flight() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 8 << 20);
    for (name, start) in STARTS {
        for polled in [0, 1, 20] {
            let q = start(std::slice::from_ref(&path), 8).unwrap();
            let dsts: Vec<_> = (0..60).map(|_| Dst::new(2 * PIECE + 77)).collect();
            for (i, dst) in dsts.iter().enumerate() {
                submit(&q, dst.request(0, i * 4567, i as u64));
            }
            if polled > 0 {
                assert!(q.poll(&mut Vec::new(), polled, LONG) > 0);
            }
            drop(q);
            assert_quiet(&dsts, name);
        }
    }
}

/// The backend is given `STARTED` of the requests and no more, so the rest are still waiting when `cancel`
/// comes, however fast the drive is. Those given to it may end either way.
#[test]
fn cancel_ends_every_request_once() {
    const STARTED: usize = 20;
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 8 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 8).unwrap();
        q.shared.lock().start_at_most = Some(STARTED);
        let dsts: Vec<_> = (0..100).map(|_| Dst::new(PIECE + 4321)).collect();
        for (i, dst) in dsts.iter().enumerate() {
            submit(&q, dst.request(0, i * 4567, i as u64));
        }
        let mut out = Vec::new();
        assert_eq!(q.poll(&mut out, 1, LONG), 1, "{name}");
        q.cancel();
        assert_quiet(&dsts, name);
        // All of them have ended: none is waited for.
        q.poll(&mut out, usize::MAX, Duration::ZERO);
        assert_eq!(q.poll(&mut Vec::new(), 1, LONG), 0, "{name}");
        let mut seen = vec![false; dsts.len()];
        for c in out {
            let i = c.tag as usize;
            assert!(!std::mem::replace(&mut seen[i], true), "{name}: {i} twice");
            match c.result {
                Ok(()) => {
                    assert!(i < STARTED, "{name}: {i} was never started");
                    dsts[i].check(&data[i * 4567..][..PIECE + 4321], name);
                }
                Err(e) => assert_eq!(e.kind(), io::ErrorKind::Interrupted, "{name}: {e}"),
            }
        }
        assert!(seen.iter().all(|s| *s), "{name}: one never ended");

        // The queue goes on.
        q.shared.lock().start_at_most = None;
        submit(&q, dsts[0].request(0, 99, 7));
        assert!(collect(&q, 1)[&7].is_ok(), "{name}");
        dsts[0].check(&data[99..][..PIECE + 4321], name);
    }
}

/// Cancels at every stage of a few reads, over and over, while another thread submits its own.
#[test]
fn cancel_races_with_completion_and_submit() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = file(dir.path(), "f.bin", 1 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 4).unwrap();
        let stop = AtomicBool::new(false);
        let out = std::thread::scope(|s| {
            let other = s.spawn(|| {
                let dsts: Vec<_> = (0..3000).map(|_| Dst::new(300)).collect();
                for (i, dst) in dsts.iter().enumerate() {
                    submit(&q, dst.request(0, i * 17, 1_000_000 + i as u64));
                }
                stop.store(true, Ordering::SeqCst);
                dsts
            });
            let mut rng = Rng(3);
            let mut out = Vec::new();
            let mut tag = 0;
            while tag < 6 * 400 || !stop.load(Ordering::SeqCst) {
                let dsts: Vec<_> = (0..6).map(|_| Dst::new(20_000)).collect();
                for dst in &dsts {
                    submit(&q, dst.request(0, rng.below(1 << 19), tag));
                    tag += 1;
                }
                for _ in 0..rng.below(3000) {
                    std::hint::spin_loop();
                }
                q.cancel();
                // `dsts` is freed here: a late write would hit freed memory.
            }
            let theirs = other.join().unwrap();
            while q.poll(&mut out, 1000, LONG) > 0 {}
            drop(theirs);
            assert_eq!(out.len() as u64, tag + 3000, "{name}");
            out
        });
        let mut tags: Vec<_> = out.iter().map(|c| c.tag).collect();
        tags.sort_unstable();
        tags.dedup();
        assert_eq!(tags.len(), out.len(), "{name}: a request ended twice");
        for c in out {
            if let Err(e) = c.result {
                assert_eq!(e.kind(), io::ErrorKind::Interrupted, "{name}: {e}");
            }
        }
    }
}

/// A file system may refuse direct I/O only when it is asked to read.
#[test]
fn a_refused_direct_read_is_read_buffered() {
    let dir = tempfile::tempdir().unwrap();
    let (path, data) = file(dir.path(), "f.bin", 1 << 20);
    for (name, start) in STARTS {
        let q = start(std::slice::from_ref(&path), 8).unwrap();
        q.shared.lock().refuse_direct = 5;
        let dsts: Vec<_> = (0..50).map(|_| Dst::new(9000)).collect();
        for (i, dst) in dsts.iter().enumerate() {
            submit(&q, dst.request(0, i * 4567, i as u64));
        }
        let got = collect(&q, dsts.len());
        for (i, dst) in dsts.iter().enumerate() {
            let r = &got[&(i as u64)];
            assert!(r.is_ok(), "{name}: read {i}: {r:?}");
            dst.check(&data[i * 4567..][..9000], name);
        }
        // At least the first refusal was met; after it the buffered handle takes over.
        assert!(q.shared.lock().refuse_direct < 5, "{name}: not injected");
    }
}
