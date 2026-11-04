//! Sorting `f64` by their bits: the numbers become `u64` keys that order like the numbers (NaN last), and the keys are sorted
//! by least-significant-digit radix sort, six passes of eleven bits, skipping a pass in which every key has the same digit.
//! About twice as fast as a comparison sort on data with many different values; data with few different values (a lot of
//! equal keys) is sorted faster by the comparison sort, which the sampling below picks.

const BITS: usize = 11;
const PASSES: usize = 6;
const MASK: u64 = (1 << BITS) - 1;
/// Below this many elements the comparison sort is as fast.
const MIN_LEN: usize = 4096;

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

/// Whether a sample of the keys shows many different values (so that the radix sort wins).
fn many_distinct(keys: &[u64]) -> bool {
    let step = keys.len() / 256;
    let mut sample: Vec<u64> = keys
        .iter()
        .step_by(step.max(1))
        .take(256)
        .copied()
        .collect();
    sample.sort_unstable();
    sample.dedup();
    sample.len() > 64
}

/// Sorts the keys on one thread.
fn sort_keys(keys: &mut Vec<u64>) {
    let n = keys.len();
    if n < MIN_LEN || !many_distinct(keys) {
        keys.sort_unstable();
        return;
    }
    let mut other = vec![0u64; n];
    let mut counts = vec![[0usize; 1 << BITS]; PASSES];
    for &k in keys.iter() {
        for (p, c) in counts.iter_mut().enumerate() {
            c[((k >> (p * BITS)) & MASK) as usize] += 1;
        }
    }
    for (p, count) in counts.iter().enumerate() {
        if count.contains(&n) {
            continue;
        }
        let mut pos = [0usize; 1 << BITS];
        let mut sum = 0;
        for (slot, &c) in pos.iter_mut().zip(count.iter()) {
            *slot = sum;
            sum += c;
        }
        for &k in keys.iter() {
            let d = ((k >> (p * BITS)) & MASK) as usize;
            other[pos[d]] = k;
            pos[d] += 1;
        }
        std::mem::swap(keys, &mut other);
    }
}

/// From this many keys on, the sort is shared among threads.
const PARALLEL_LEN: usize = 200_000;
/// Values per thread, at least.
const PER_THREAD: usize = 12_000;
/// The most threads one sort uses.
const MAX_THREADS: usize = 8;

/// Sorts `values` on several threads, ascending, NaNs last. The values are dealt into ranges (cut at sampled quantiles of their
/// keys); each thread deals its share of the input into one list of keys per range, and then each thread gathers one range from
/// all the lists, sorts it and writes it, as numbers, into its own part of `values`. No two threads write to the same place, so
/// it needs no `unsafe`, and the conversions between numbers and keys happen inside the threads, not around them.
fn sort_values_parallel(values: &mut [f64], threads: usize) {
    let n = values.len();
    let step = (n / 2048).max(1);
    let mut sample: Vec<u64> = values.iter().step_by(step).map(|&x| key(x)).collect();
    sample.sort_unstable();
    sample.dedup();
    let ranges = threads.min(sample.len());
    if ranges < 2 {
        let mut keys: Vec<u64> = values.iter().map(|&x| key(x)).collect();
        keys.sort_unstable();
        for (v, &k) in values.iter_mut().zip(&keys) {
            *v = unkey(k);
        }
        return;
    }
    // range r holds the keys k with splitters[r - 1] < k <= splitters[r] (the first and last are open)
    let mut splitters: Vec<u64> = (1..ranges)
        .map(|r| sample[r * sample.len() / ranges - 1])
        .collect();
    splitters.dedup();
    let ranges = splitters.len() + 1;
    let share = n.div_ceil(threads);
    // phase 1: each thread splits its slice of the input into one list per range
    let lists: Vec<Vec<Vec<u64>>> = std::thread::scope(|scope| {
        let splitters = &splitters;
        let handles: Vec<_> = values
            .chunks(share)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut lists: Vec<Vec<u64>> = vec![
                        Vec::with_capacity(
                            chunk.len() / ranges + chunk.len() / (4 * ranges) + 16
                        );
                        ranges
                    ];
                    for &x in chunk {
                        let k = key(x);
                        lists[splitters.partition_point(|&s| s < k)].push(k);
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
                let mut own: Vec<u64> = Vec::with_capacity(part.len());
                for l in lists {
                    own.extend_from_slice(&l[r]);
                }
                sort_keys(&mut own);
                for (v, &k) in part.iter_mut().zip(&own) {
                    *v = unkey(k);
                }
            });
        }
    });
}

/// Sorts `values` ascending, NaNs last.
pub(crate) fn sort_f64(values: &mut [f64]) {
    // a thread needs a good few thousand values to repay its start
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_THREADS)
        .min(values.len() / PER_THREAD);
    if values.len() >= PARALLEL_LEN && threads > 1 {
        sort_values_parallel(values, threads);
        return;
    }
    let mut keys: Vec<u64> = values.iter().map(|&x| key(x)).collect();
    sort_keys(&mut keys);
    for (v, &k) in values.iter_mut().zip(&keys) {
        *v = unkey(k);
    }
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
}
