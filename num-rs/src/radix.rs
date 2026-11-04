//! Sorting `f64` by their bits: the numbers become `u64` keys that order like the numbers (NaN last), and the keys are sorted by
//! radix sort on their top 33 bits (three passes of eleven bits). The rest of the key matters only between keys that agree on
//! those, which are few in ordinary data, so a short sort of each run of equal prefixes finishes the job. A run that is long
//! (data that differ only in their low bits) is sorted by the comparison sort, so the worst case is the comparison sort's.
//! Data with a handful of distinct values are counted instead.
//!
//! Large arrays are shared among threads: the keys are dealt into ranges cut at sampled quantiles, each thread deals its share
//! of the input into one list per range, and each thread then gathers one range from all the lists and sorts it into its own
//! part of the output. No two threads write to the same place, so no `unsafe`. The lists and the scratch arrays of a sort are
//! kept in a small pool, because fresh memory is expensive: the first touch of every page of a new array costs about as much
//! as sorting the values in it.

use std::sync::Mutex;

const BITS: u32 = 11;
const MASK: u64 = (1 << BITS) - 1;
/// The shifts of the three digits, least significant first: bits 31 to 63 of the key.
const SHIFTS: [u32; 3] = [31, 42, 53];
/// Below this many elements the comparison sort is as fast.
const MIN_LEN: usize = 2048;
/// From this many keys on, the sort is shared among threads.
const PARALLEL_LEN: usize = 200_000;
/// Values per thread, at least.
const PER_THREAD: usize = 12_000;
/// The most threads one sort uses.
const MAX_THREADS: usize = 16;
/// The pool keeps at most this many bytes of scratch arrays.
const POOL_LIMIT: usize = 256 << 20;

/// The `u64` that orders like `x`; every NaN becomes the largest key.
fn key(x: f64) -> u64 {
    let b = x.to_bits();
    let ordered = b ^ ((((b as i64) >> 63) as u64) | (1 << 63));
    // no branch, so that the conversion of a whole array vectorises
    let nan_mask = u64::from(x.is_nan()).wrapping_neg();
    ordered | nan_mask
}

/// The number whose key is `k`.
fn unkey(k: u64) -> f64 {
    if k == u64::MAX {
        f64::NAN
    } else {
        f64::from_bits(k ^ if k >> 63 == 1 { 1 << 63 } else { u64::MAX })
    }
}

static POOL: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());

/// A scratch array with room for `capacity` keys (its length is whatever it was left at).
fn take(capacity: usize) -> Vec<u64> {
    let mut pool = POOL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // the smallest that is big enough, or else the biggest there is (which is then grown)
    let best = (0..pool.len())
        .filter(|&i| pool[i].capacity() >= capacity)
        .min_by_key(|&i| pool[i].capacity())
        .or_else(|| (0..pool.len()).max_by_key(|&i| pool[i].capacity()));
    let mut v = best.map_or_else(Vec::new, |i| pool.swap_remove(i));
    drop(pool);
    if v.capacity() < capacity {
        v.clear();
        v.reserve_exact(capacity);
    }
    v
}

/// Gives a scratch array back (dropped if the pool is full).
fn give(v: Vec<u64>) {
    let mut pool = POOL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let held: usize = pool.iter().map(|v| v.capacity() * 8).sum();
    if held + v.capacity() * 8 <= POOL_LIMIT {
        pool.push(v);
    }
}

/// `v` with at least `n` keys in it (new ones are zero: the contents are meant to be overwritten).
fn sized(v: &mut Vec<u64>, n: usize) -> &mut [u64] {
    if v.len() < n {
        v.resize(n, 0);
    }
    &mut v[..n]
}

/// Whether a sample of the keys shows many different values (so that the radix sort wins), and the distinct sampled keys.
fn sample_distinct(sources: &[&[u64]]) -> Vec<u64> {
    let per_source = (256 / sources.len().max(1)).max(8);
    let mut sample = Vec::with_capacity(256 + per_source);
    for s in sources {
        let step = (s.len() / per_source).max(1);
        sample.extend(s.iter().step_by(step).take(per_source).copied());
    }
    sample.sort_unstable();
    sample.dedup();
    sample
}

/// Counts the keys, if they take only the values of `table` (sorted, distinct): writes `out` and returns `true`; returns
/// `false`, having written nothing, as soon as a key is not in the table.
fn counting_sort(sources: &[&[u64]], table: &[u64], out: &mut [f64]) -> bool {
    // an open-addressing table of 1024 slots; the slot holds the index of the key in `table`, one more than it
    const SLOTS: usize = 1 << 10;
    let slot_of = |k: u64| (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 10)) as usize;
    let mut slots = [0_u16; SLOTS];
    for (i, &k) in table.iter().enumerate() {
        let mut h = slot_of(k);
        while slots[h] != 0 {
            h = (h + 1) % SLOTS;
        }
        slots[h] = (i + 1) as u16;
    }
    let mut counts = vec![0_usize; table.len()];
    for s in sources {
        for &k in *s {
            let mut h = slot_of(k);
            loop {
                let t = slots[h];
                if t == 0 {
                    return false;
                }
                if table[usize::from(t) - 1] == k {
                    counts[usize::from(t) - 1] += 1;
                    break;
                }
                h = (h + 1) % SLOTS;
            }
        }
    }
    let mut at = 0;
    for (&k, &c) in table.iter().zip(&counts) {
        out[at..at + c].fill(unkey(k));
        at += c;
    }
    true
}

/// Sorts the keys of `sources` (together) into `out` as numbers. `a` and `b` are scratch arrays.
fn sort_range(sources: &[&[u64]], out: &mut [f64], a: &mut Vec<u64>, b: &mut Vec<u64>) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let table = if n >= 256 {
        sample_distinct(sources)
    } else {
        Vec::new()
    };
    // a handful of different values: counted (and given up on at the first key the sample did not show)
    if (1..=100).contains(&table.len()) && n >= 4096 && counting_sort(sources, &table, out) {
        return;
    }
    if n < MIN_LEN || n >= u32::MAX as usize || (n >= 256 && table.len() <= 64) {
        let all = sized(a, n);
        let mut at = 0;
        for s in sources {
            all[at..at + s.len()].copy_from_slice(s);
            at += s.len();
        }
        all.sort_unstable();
        for (o, &k) in out.iter_mut().zip(all.iter()) {
            *o = unkey(k);
        }
        return;
    }
    // the radix passes: a histogram of each digit, then one scatter per digit whose keys are not all alike
    let mut counts = vec![[0_u32; 1 << BITS]; 3];
    for s in sources {
        for &k in *s {
            for (c, &sh) in counts.iter_mut().zip(&SHIFTS) {
                c[((k >> sh) & MASK) as usize] += 1;
            }
        }
    }
    let (mut from, mut into) = (sized(a, n), sized(b, n));
    let mut in_sources = true;
    for (c, &sh) in counts.iter().zip(&SHIFTS) {
        if c.contains(&(n as u32)) {
            continue;
        }
        let mut pos = [0_usize; 1 << BITS];
        let mut sum = 0;
        for (p, &count) in pos.iter_mut().zip(c.iter()) {
            *p = sum;
            sum += count as usize;
        }
        if in_sources {
            for s in sources {
                for &k in *s {
                    let d = ((k >> sh) & MASK) as usize;
                    into[pos[d]] = k;
                    pos[d] += 1;
                }
            }
            in_sources = false;
        } else {
            for &k in from.iter() {
                let d = ((k >> sh) & MASK) as usize;
                into[pos[d]] = k;
                pos[d] += 1;
            }
        }
        std::mem::swap(&mut from, &mut into);
    }
    if in_sources {
        // every key agrees on the top 33 bits
        let mut at = 0;
        for s in sources {
            from[at..at + s.len()].copy_from_slice(s);
            at += s.len();
        }
    }
    // `from` is sorted by the top 33 bits; the runs that agree on them are sorted by the whole key
    let mut i = 0;
    while i < n {
        let top = from[i] >> SHIFTS[0];
        let mut j = i + 1;
        while j < n && from[j] >> SHIFTS[0] == top {
            j += 1;
        }
        if j - i > 1 {
            // (a long run, data that differ only in their low bits, is what the comparison sort is for)
            from[i..j].sort_unstable();
        }
        for (o, &k) in out[i..j].iter_mut().zip(&from[i..j]) {
            *o = unkey(k);
        }
        i = j;
    }
}

/// Sorts `values` on several threads, ascending, NaNs last (see the head of this file).
fn sort_values_parallel(values: &mut [f64], threads: usize) {
    let n = values.len();
    let step = (n / 2048).max(1);
    let mut sample: Vec<u64> = values.iter().step_by(step).map(|&x| key(x)).collect();
    sample.sort_unstable();
    sample.dedup();
    let ranges = threads.min(sample.len());
    if ranges < 2 {
        let keys: Vec<u64> = values.iter().map(|&x| key(x)).collect();
        let (mut a, mut b) = (take(n), take(n));
        sort_range(&[&keys], values, &mut a, &mut b);
        give(a);
        give(b);
        return;
    }
    // range r holds the keys k with splitters[r - 1] < k <= splitters[r] (the first and last are open)
    let mut splitters: Vec<u64> = (1..ranges)
        .map(|r| sample[r * sample.len() / ranges - 1])
        .collect();
    splitters.dedup();
    let ranges = splitters.len() + 1;
    // phase 1: each thread deals its slice of the input into one list per range. The range of a key is the number of splitters
    // below it, found by comparing with all of them (no branch, so the loop vectorises); the comparison is on keys with the sign
    // bit flipped, which orders them as signed numbers, as the vector compare needs.
    let flipped: Vec<i64> = splitters.iter().map(|&s| (s ^ (1 << 63)) as i64).collect();
    let share = n.div_ceil(threads);
    let lists: Vec<Vec<Vec<u64>>> = std::thread::scope(|scope| {
        let flipped = &flipped;
        let handles: Vec<_> = values
            .chunks(share)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut lists: Vec<Vec<u64>> = (0..ranges)
                        .map(|_| {
                            let mut l = take(chunk.len() / ranges * 5 / 4 + 64);
                            l.clear();
                            l
                        })
                        .collect();
                    for block in chunk.chunks(256) {
                        let mut keys = [0_u64; 256];
                        let mut ids = [0_u8; 256];
                        for (k, &x) in keys.iter_mut().zip(block) {
                            *k = key(x);
                        }
                        for &sp in flipped {
                            for (id, &k) in ids.iter_mut().zip(keys.iter()) {
                                *id += u8::from(((k ^ (1 << 63)) as i64) > sp);
                            }
                        }
                        for (&id, &k) in ids.iter().zip(&keys[..block.len()]) {
                            lists[usize::from(id)].push(k);
                        }
                    }
                    lists
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    // phase 2: each thread gathers one range, sorts it and writes it into its own part of the output
    let sizes: Vec<usize> = (0..ranges)
        .map(|r| lists.iter().map(|l| l[r].len()).sum())
        .collect();
    let mut rest = &mut values[..];
    let mut parts: Vec<&mut [f64]> = Vec::with_capacity(ranges);
    for &size in &sizes {
        let (head, tail) = rest.split_at_mut(size);
        parts.push(head);
        rest = tail;
    }
    std::thread::scope(|scope| {
        let lists = &lists;
        for (r, part) in parts.into_iter().enumerate() {
            scope.spawn(move || {
                let sources: Vec<&[u64]> = lists.iter().map(|l| l[r].as_slice()).collect();
                let (mut a, mut b) = (take(part.len()), take(part.len()));
                sort_range(&sources, part, &mut a, &mut b);
                give(a);
                give(b);
            });
        }
    });
    for list in lists.into_iter().flatten() {
        give(list);
    }
}

/// Sorts `values` ascending, NaNs last.
pub(crate) fn sort_f64(values: &mut [f64]) {
    // a thread needs a good few thousand values to repay its start
    let threads = crate::parallel::cores()
        .min(MAX_THREADS)
        .min(values.len() / PER_THREAD);
    if values.len() >= PARALLEL_LEN && threads > 1 {
        sort_values_parallel(values, threads);
        return;
    }
    let keys: Vec<u64> = values.iter().map(|&x| key(x)).collect();
    let (mut a, mut b) = (take(values.len()), take(values.len()));
    sort_range(&[&keys], values, &mut a, &mut b);
    give(a);
    give(b);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(mut v: Vec<f64>) {
        let mut want = v.clone();
        want.sort_by(|a, b| match (a.is_nan(), b.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => a.partial_cmp(b).unwrap(),
        });
        sort_f64(&mut v);
        assert_eq!(v.len(), want.len());
        for (g, w) in v.iter().zip(&want) {
            assert!(g == w || (g.is_nan() && w.is_nan()), "{g} {w}");
        }
    }

    #[test]
    fn sorts_every_kind_of_input() {
        let mut seed = 99_u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };
        for n in [0, 1, 2, 100, 4095, 4096, 5000, 100_000, 250_000] {
            check(
                (0..n)
                    .map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
                    .collect(),
            ); // many values
            check((0..n).map(|i| f64::from((i % 13) as u8) - 6.0).collect()); // few values
            check(
                (0..n)
                    .map(|_| (next() % 2000) as f64 * 1e-3 - 1.0)
                    .collect(),
            ); // some repeats
            check((0..n).map(|_| f64::from_bits(next())).collect()); // every bit pattern, NaNs and infinities included
        }
        check(vec![
            f64::NAN,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            f64::NAN,
            5e-324,
            -5e-324,
            1.0,
        ]);
        let ascending: Vec<f64> = (0..10_000).map(f64::from).collect();
        check(ascending.clone());
        check(ascending.into_iter().rev().collect());
    }

    #[test]
    fn ties_in_the_top_bits_are_ordered_by_the_rest() {
        // keys that agree on all of the top 33 bits and differ only below them: one long run, which the comparison sort orders
        let v: Vec<f64> = (0..50_000_u64)
            .map(|i| f64::from_bits(1.0_f64.to_bits() + (i * 7919) % 100_000))
            .collect();
        check(v);
        // runs of two to forty: the same top bits, a few of the low ones
        let mut seed = 7_u64;
        let w: Vec<f64> = (0..300_000)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                f64::from_bits(1.5_f64.to_bits() + ((seed >> 33) % 4000) * (1 << 31) + (seed >> 58))
            })
            .collect();
        check(w);
    }

    #[test]
    fn few_distinct_values_are_counted_and_a_stranger_is_found() {
        let few: Vec<f64> = (0..400_000)
            .map(|i| f64::from((i * 31 % 65) as u8) * 0.37 - 2.1)
            .collect();
        check(few.clone());
        // one value the sample does not show, near the end: the counting gives up and the radix sort finishes
        let mut odd = few;
        let at = odd.len() - 3;
        odd[at] = 123.456;
        check(odd);
        check(vec![1.5; 300_000]);
        check(
            [f64::NAN, 2.0, -1.0]
                .iter()
                .copied()
                .cycle()
                .take(300_000)
                .collect(),
        );
    }

    #[test]
    fn the_pool_survives_sorts_of_different_sizes() {
        for n in [300_000_u64, 5_000, 1_000_000, 70_000, 250_000, 1_000_000] {
            check(
                (0..n)
                    .map(|i| ((i * 7919) % 100_003) as f64 * 1e-3)
                    .collect(),
            );
        }
    }
}
