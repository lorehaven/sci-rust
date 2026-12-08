//! Sorting, argsorting and `unique` of one-dimensional arrays of the numeric types by their keys: every value becomes a `u64`
//! that orders like it (see [`Keyed`]), the smallest key is taken off, and the keys are sorted by a least-significant-digit
//! radix sort in as few passes of up to eleven bits as the spread of the keys needs (a stable sort, so equal values stay in the
//! order of their positions, which is what `argsort` and the first occurrences of `unique` need). Integers that lie within a
//! few thousand of each other are counted instead. Keys that differ above their top 33 bits after the smallest is taken off are
//! sorted on those 33 bits, and each run that agrees on them is then finished by a comparison sort.
//!
//! Everything is entered through [`sorted`], [`argsort`] and [`unique`], which look at the element type and return `None` for
//! one they do not handle or for an array too short to repay the passes, so that the caller's own code takes over.

use crate::ndarray::NdArray;
use crate::sorting::Unique;
use std::any::{Any, TypeId};

/// Below this many elements the callers' comparison sorts are as fast.
const MIN_LEN: usize = 1024;
/// Bits of one radix digit, at most.
const DIGIT: u32 = 11;
/// The key bits the passes cover; the rest are left to the sort of the runs.
const TOP_BITS: u32 = 33;
/// Integers within this spread (and within four times the length) are counted.
const COUNT_RANGE: u64 = 1 << 18;

/// A numeric type whose values map to `u64` keys that order like the values.
pub(crate) trait Keyed: Copy + Send + Sync + 'static {
    /// Whether the values are integers (so that equal keys are equal values to the bit).
    const INT: bool;
    /// The key: the order of the keys is the order of the values, NaNs last; `-0.0` comes before `0.0`.
    fn key(self) -> u64;
    /// The key in which `-0.0` and `0.0` are the same (they compare equal).
    fn ckey(self) -> u64 {
        self.key()
    }
    /// The value of a key.
    fn from_key(k: u64) -> Self;
    /// Whether the value is NaN.
    fn nan(self) -> bool {
        false
    }
}

macro_rules! keyed_signed {
    ($($t:ty),*) => {$(impl Keyed for $t {
        const INT: bool = true;
        fn key(self) -> u64 { (self as i64 as u64) ^ (1 << 63) }
        fn from_key(k: u64) -> Self { (k ^ (1 << 63)) as i64 as $t }
    })*};
}
macro_rules! keyed_unsigned {
    ($($t:ty),*) => {$(impl Keyed for $t {
        const INT: bool = true;
        fn key(self) -> u64 { self as u64 }
        fn from_key(k: u64) -> Self { k as $t }
    })*};
}
keyed_signed!(i8, i16, i32, i64, isize);
keyed_unsigned!(u8, u16, u32, u64, usize);

impl Keyed for f64 {
    const INT: bool = false;
    fn key(self) -> u64 {
        let b = self.to_bits();
        let ordered = b ^ ((((b as i64) >> 63) as u64) | (1 << 63));
        ordered | u64::from(self.is_nan()).wrapping_neg()
    }
    fn ckey(self) -> u64 {
        // (a conditional move, so the loop that makes the keys vectorises)
        if self == 0.0 { 1 << 63 } else { self.key() }
    }
    fn from_key(k: u64) -> Self {
        if k == u64::MAX {
            f64::NAN
        } else {
            f64::from_bits(k ^ if k >> 63 == 1 { 1 << 63 } else { u64::MAX })
        }
    }
    fn nan(self) -> bool {
        self.is_nan()
    }
}

impl Keyed for f32 {
    const INT: bool = false;
    fn key(self) -> u64 {
        let b = self.to_bits();
        let ordered = b ^ ((((b as i32) >> 31) as u32) | (1 << 31));
        u64::from(ordered | u32::from(self.is_nan()).wrapping_neg())
    }
    fn ckey(self) -> u64 {
        if self == 0.0 { 1 << 31 } else { self.key() }
    }
    fn from_key(k: u64) -> Self {
        let k = k as u32;
        if k == u32::MAX {
            f32::NAN
        } else {
            f32::from_bits(k ^ if k >> 31 == 1 { 1 << 31 } else { u32::MAX })
        }
    }
    fn nan(self) -> bool {
        self.is_nan()
    }
}

/// The smallest and the largest key of `src`, in one pass that allocates nothing.
fn key_range<K: Keyed>(src: &[K], key: impl Fn(K) -> u64) -> (u64, u64) {
    src.iter().fold((u64::MAX, 0), |(lo, hi), &v| {
        let k = key(v);
        (lo.min(k), hi.max(k))
    })
}

/// The keys of `src` less `lo`.
fn reduced_keys<K: Keyed>(src: &[K], key: impl Fn(K) -> u64, lo: u64) -> Vec<u64> {
    src.iter().map(|&v| key(v) - lo).collect()
}

/// Whether keys below `2^bits` are few enough to be counted.
fn counted(bits: u32, n: usize) -> bool {
    bits <= 18 && (1_u64 << bits) <= COUNT_RANGE.min(4 * n as u64)
}

/// What the comparison sorts of the callers (which take advantage of runs of ordered values and of a few distinct values) have
/// to offer for an array, judged from samples.
enum Adaptive {
    /// A handful of different values: these are the distinct keys of the sample, ascending.
    Few(Vec<u64>),
    /// A few long ascending or descending runs.
    Runs,
    /// Neither: the radix sort wins.
    No,
}

/// Looks at `src` (see [`Adaptive`]): 128 keys from pseudo-random places, and the steps between neighbours (all of them for an
/// array that is not long, else those of 256 pseudo-random stretches of 64).
fn adaptive<K: Keyed>(src: &[K], key: impl Fn(K) -> u64) -> Adaptive {
    #[cfg(test)]
    if tests::NEVER_ADAPTIVE.with(std::cell::Cell::get) {
        return Adaptive::No;
    }
    let n = src.len();
    // (a fixed stride could see only one value of data that repeats with a period that divides it)
    let mut state = 0x2545_F491_4F6C_DD1D_u64 ^ n as u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };
    let mut sample: Vec<u64> = (0..128).map(|_| key(src[next() % n])).collect();
    sample.sort_unstable();
    sample.dedup();
    let few = sample.len() <= 24;
    if few && n < 1 << 16 {
        return Adaptive::Few(sample);
    }
    let (mut up, mut down, mut steps) = (0_usize, 0_usize, 0_usize);
    let mut count = |part: &[K]| {
        for w in part.windows(2) {
            let (a, b) = (key(w[0]), key(w[1]));
            up += usize::from(b > a);
            down += usize::from(b < a);
        }
        steps += part.len() - 1;
    };
    if n < 1 << 16 {
        count(src);
    } else {
        for _ in 0..256 {
            let at = next() % (n - 64);
            count(&src[at..at + 64]);
        }
    }
    if up.min(down) * 16 < steps {
        Adaptive::Runs
    } else if few {
        Adaptive::Few(sample)
    } else {
        Adaptive::No
    }
}

/// Whether the comparison sorts of the callers are the better choice for `src`: it has a handful of different values (judged
/// from a sample), or is in a few long ascending or descending runs.
fn adaptive_wins<K: Keyed>(src: &[K], key: impl Fn(K) -> u64) -> bool {
    !matches!(adaptive(src, key), Adaptive::No)
}

/// Sorts `keys` (each below `2^bits`) ascending, and `idx` (the positions, if `with_idx`) with them, stably.
fn lsd(keys: &mut Vec<u64>, idx: &mut Vec<u32>, with_idx: bool, bits: u32) {
    let n = keys.len();
    let skip = bits.saturating_sub(TOP_BITS);
    let used = bits - skip;
    if used == 0 {
        return;
    }
    let passes = used.div_ceil(DIGIT);
    let width = used.div_ceil(passes);
    let mask = (1_u64 << width) - 1;
    let mut counts = vec![[0_u32; 1 << DIGIT]; passes as usize];
    for &k in keys.iter() {
        for (p, c) in counts.iter_mut().enumerate() {
            c[((k >> (skip + p as u32 * width)) & mask) as usize] += 1;
        }
    }
    let mut other_keys = vec![0_u64; n];
    let mut other_idx = vec![0_u32; if with_idx { n } else { 0 }];
    for (p, c) in counts.iter().enumerate() {
        if c.iter().any(|&x| x as usize == n) {
            continue; // every key has the same digit
        }
        let shift = skip + p as u32 * width;
        let mut pos = [0_usize; 1 << DIGIT];
        let mut sum = 0;
        for (slot, &count) in pos.iter_mut().zip(c.iter()) {
            *slot = sum;
            sum += count as usize;
        }
        if with_idx {
            for (&k, &i) in keys.iter().zip(idx.iter()) {
                let d = ((k >> shift) & mask) as usize;
                other_keys[pos[d]] = k;
                other_idx[pos[d]] = i;
                pos[d] += 1;
            }
        } else {
            for &k in keys.iter() {
                let d = ((k >> shift) & mask) as usize;
                other_keys[pos[d]] = k;
                pos[d] += 1;
            }
        }
        std::mem::swap(keys, &mut other_keys);
        std::mem::swap(idx, &mut other_idx);
    }
    if skip > 0 {
        // the runs that agree on the covered bits are sorted by the whole key (and the position, for a stable result)
        let mut i = 0;
        while i < n {
            let top = keys[i] >> skip;
            let mut j = i + 1;
            while j < n && keys[j] >> skip == top {
                j += 1;
            }
            if j - i > 1 {
                if with_idx {
                    let mut run: Vec<(u64, u32)> = keys[i..j]
                        .iter()
                        .copied()
                        .zip(idx[i..j].iter().copied())
                        .collect();
                    run.sort_unstable();
                    for (at, (k, x)) in (i..j).zip(run) {
                        keys[at] = k;
                        idx[at] = x;
                    }
                } else {
                    keys[i..j].sort_unstable();
                }
            }
            i = j;
        }
    }
}

/// From this many elements on, an argsort is shared among threads.
const PAR_LEN: usize = if cfg!(test) { 4096 } else { 100_000 };
/// Elements per thread, at least, in a shared argsort.
const PAR_PER_THREAD: usize = if cfg!(test) { 512 } else { 12_000 };

/// The positions (and, if asked, keys) of the elements of one chunk of the input that fall in one bucket, in input order.
#[derive(Default)]
struct Bucket {
    keys: Vec<u64>,
    idx: Vec<u32>,
}

/// Runs `f(start, end)` on `threads` equal chunks of `0..n` (the first on the calling thread), returns the results in order.
fn on_chunks<R: Send>(n: usize, threads: usize, f: impl Fn(usize, usize) -> R + Sync) -> Vec<R> {
    let share = n.div_ceil(threads.max(1)).max(1);
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (1..threads)
            .map(|t| {
                let (s, e) = ((t * share).min(n), ((t + 1) * share).min(n));
                scope.spawn(move || f(s, e))
            })
            .collect();
        let mut out = vec![f(0, share.min(n))];
        for h in handles {
            match h.join() {
                Ok(r) => out.push(r),
                Err(e) => std::panic::resume_unwind(e),
            }
        }
        out
    })
}

/// Deals the elements of `src` (by position) into `buckets` lists per chunk, one chunk per thread: `assign(keys, ids)` says
/// which bucket each key of a block of up to 256 belongs to, and returns `false` if some key fits no bucket (then the result
/// is `None`). The lists of one chunk hold their elements in the order of the input; `keep_keys` stores the keys as well.
fn deal<K: Keyed>(
    src: &[K],
    threads: usize,
    buckets: usize,
    keep_keys: bool,
    assign: impl Fn(&[u64], &mut [u8]) -> bool + Sync,
) -> Option<Vec<Vec<Bucket>>> {
    let parts = on_chunks(src.len(), threads, |s, e| {
        let room = (e - s) / buckets.max(1) * 5 / 4 + 64;
        let mut lists: Vec<Bucket> = (0..buckets)
            .map(|_| Bucket {
                keys: if keep_keys {
                    Vec::with_capacity(room)
                } else {
                    Vec::new()
                },
                idx: Vec::with_capacity(room),
            })
            .collect();
        let mut at = s;
        for block in src[s..e].chunks(256) {
            let mut keys = [0_u64; 256];
            let mut ids = [0_u8; 256];
            for (k, &x) in keys.iter_mut().zip(block) {
                *k = K::ckey(x);
            }
            let m = block.len();
            if !assign(&keys[..m], &mut ids[..m]) {
                return None;
            }
            if keep_keys {
                for (j, (&id, &k)) in ids[..m].iter().zip(&keys[..m]).enumerate() {
                    let l = &mut lists[usize::from(id)];
                    l.keys.push(k);
                    l.idx.push((at + j) as u32);
                }
            } else {
                for (j, &id) in ids[..m].iter().enumerate() {
                    lists[usize::from(id)].idx.push((at + j) as u32);
                }
            }
            at += m;
        }
        Some(lists)
    });
    parts.into_iter().collect()
}

/// Gives each group of buckets (`groups` are runs of bucket numbers) its own part of the output (as long as the group's
/// elements) and a thread that fills it with `finish(buckets of the group, part)`.
fn finish_groups(
    n: usize,
    sizes: &[usize],
    groups: &[std::ops::Range<usize>],
    finish: impl Fn(std::ops::Range<usize>, &mut [usize]) + Sync,
) -> Vec<usize> {
    let mut out = vec![0_usize; n];
    let mut rest = &mut out[..];
    let mut parts = Vec::with_capacity(groups.len());
    for g in groups {
        let (head, tail) = rest.split_at_mut(sizes[g.clone()].iter().sum());
        parts.push((g.clone(), head));
        rest = tail;
    }
    let finish = &finish;
    std::thread::scope(|scope| {
        let mut parts = parts.into_iter();
        let first = parts.next();
        let handles: Vec<_> = parts
            .filter(|(_, p)| !p.is_empty())
            .map(|(g, p)| scope.spawn(move || finish(g, p)))
            .collect();
        if let Some((g, p)) = first {
            finish(g, p);
        }
        for h in handles {
            if let Err(e) = h.join() {
                std::panic::resume_unwind(e);
            }
        }
    });
    out
}

/// How many elements each bucket holds over all chunks.
fn sizes_of(lists: &[Vec<Bucket>], buckets: usize) -> Vec<usize> {
    (0..buckets)
        .map(|b| lists.iter().map(|l| l[b].idx.len()).sum())
        .collect()
}

/// An argsort of an array with a handful of distinct values (`table`, the sorted distinct keys of a sample), shared among
/// threads: the positions are dealt into one list per value, and the lists are written out in the order of the values. `None`
/// if a value is not in the table.
fn argsort_few<K: Keyed>(src: &[K], table: &[u64], threads: usize) -> Option<Vec<usize>> {
    let n = src.len();
    let perfect = crate::radix::Perfect::new(table)?;
    let lists = deal(src, threads, table.len(), false, |keys, ids| {
        perfect.ranks(keys, ids)
    })?;
    let sizes = sizes_of(&lists, table.len());
    // groups of whole values, each about a thread's share
    let share = n.div_ceil(threads.max(1));
    let mut groups = Vec::new();
    let (mut from, mut held) = (0, 0);
    for (b, &s) in sizes.iter().enumerate() {
        held += s;
        if held >= share {
            groups.push(from..b + 1);
            (from, held) = (b + 1, 0);
        }
    }
    if from < sizes.len() {
        groups.push(from..sizes.len());
    }
    let lists = &lists;
    Some(finish_groups(n, &sizes, &groups, |g, part| {
        let mut at = 0;
        for b in g {
            for chunk in lists {
                for (o, &i) in part[at..].iter_mut().zip(&chunk[b].idx) {
                    *o = i as usize;
                }
                at += chunk[b].idx.len();
            }
        }
    }))
}

/// An argsort shared among threads: the keys are dealt into ranges (cut at keys of a sample), each range goes to a thread,
/// which sorts it by its own radix passes. Equal keys stay in the order of their positions.
fn argsort_split<K: Keyed>(src: &[K], threads: usize) -> Option<Vec<usize>> {
    let n = src.len();
    let mut state = 0x2545_F491_4F6C_DD1D_u64 ^ n as u64;
    let mut sample: Vec<u64> = (0..4096)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            K::ckey(src[(state >> 33) as usize % n])
        })
        .collect();
    sample.sort_unstable();
    sample.dedup();
    let ranges = threads.min(sample.len() / 8);
    if ranges < 2 {
        return None;
    }
    // range r holds the keys k with splitters[r - 1] < k <= splitters[r]
    let mut splitters: Vec<u64> = (1..ranges)
        .map(|r| sample[r * sample.len() / ranges - 1])
        .collect();
    splitters.dedup();
    let ranges = splitters.len() + 1;
    // (the range of a key is the number of splitters below it, found by comparing with all of them, which vectorises; on keys
    // with the sign bit flipped, which order as signed numbers, as the vector compare needs)
    let flipped: Vec<i64> = splitters.iter().map(|&s| (s ^ (1 << 63)) as i64).collect();
    let lists = deal(src, threads, ranges, true, |keys, ids| {
        for &sp in &flipped {
            for (id, &k) in ids.iter_mut().zip(keys) {
                *id += u8::from(((k ^ (1 << 63)) as i64) > sp);
            }
        }
        true
    })?;
    let sizes = sizes_of(&lists, ranges);
    let groups: Vec<_> = (0..ranges).map(|b| b..b + 1).collect();
    let lists = &lists;
    Some(finish_groups(n, &sizes, &groups, |g, part| {
        let b = g.start;
        let mut keys: Vec<u64> = Vec::with_capacity(part.len());
        let mut idx: Vec<u32> = Vec::with_capacity(part.len());
        for chunk in lists {
            keys.extend_from_slice(&chunk[b].keys);
            idx.extend_from_slice(&chunk[b].idx);
        }
        let lo = keys.iter().copied().min().unwrap_or(0);
        let hi = keys.iter().copied().max().unwrap_or(0);
        for k in &mut keys {
            *k -= lo;
        }
        let bits = 64 - (hi - lo).leading_zeros();
        lsd(&mut keys, &mut idx, true, bits);
        for (o, &i) in part.iter_mut().zip(&idx) {
            *o = i as usize;
        }
    }))
}

/// The values of `src` ascending (NaNs last), or `None` if it is short.
pub(crate) fn sort_vec<K: Keyed>(src: &[K]) -> Option<Vec<K>> {
    let n = src.len();
    if n < MIN_LEN || n >= u32::MAX as usize {
        return None;
    }
    let (lo, hi) = key_range(src, K::key);
    let bits = 64 - (hi - lo).leading_zeros();
    if bits == 0 {
        return Some(src.to_vec());
    }
    if !counted(bits, n) && adaptive_wins(src, K::key) {
        return None;
    }
    let mut keys = reduced_keys(src, K::key, lo);
    if K::INT && counted(bits, n) {
        // counted: one histogram and the values written out in runs
        let mut hist = vec![0_u32; 1 << bits];
        for &k in &keys {
            hist[k as usize] += 1;
        }
        let mut out = Vec::with_capacity(n);
        for (b, &c) in hist.iter().enumerate() {
            out.extend(std::iter::repeat_n(K::from_key(b as u64 + lo), c as usize));
        }
        return Some(out);
    }
    lsd(&mut keys, &mut Vec::new(), false, bits);
    Some(keys.iter().map(|&k| K::from_key(k + lo)).collect())
}

/// The positions that sort `src`, stably (NaNs last, `-0.0` and `0.0` equal), or `None` if it is short.
pub(crate) fn argsort_vec<K: Keyed>(src: &[K]) -> Option<Vec<usize>> {
    let n = src.len();
    if n < MIN_LEN || n >= u32::MAX as usize {
        return None;
    }
    // the spread of integer keys decides at once whether they are counted
    let range = K::INT.then(|| {
        let threads = if n >= 500_000 { 4 } else { 1 };
        on_chunks(n, threads, |s, e| key_range(&src[s..e], K::ckey))
            .into_iter()
            .fold((u64::MAX, 0), |(l, h), (a, b)| (l.min(a), h.max(b)))
    });
    if n >= PAR_LEN {
        let threads = crate::parallel::cores().min(n / PAR_PER_THREAD);
        let counted_ints = range.is_some_and(|(lo, hi)| counted(64 - (hi - lo).leading_zeros(), n));
        match if counted_ints {
            Adaptive::No
        } else {
            adaptive(src, K::ckey)
        } {
            Adaptive::Few(table) => return argsort_few(src, &table, threads.max(1)),
            Adaptive::Runs => return None,
            Adaptive::No => {
                if !counted_ints
                    && threads >= 2
                    && let Some(done) = argsort_split(src, threads)
                {
                    return Some(done);
                }
            }
        }
    }
    let (lo, hi) = range.unwrap_or_else(|| key_range(src, K::ckey));
    let bits = 64 - (hi - lo).leading_zeros();
    if bits == 0 {
        return Some((0..n).collect());
    }
    if !counted(bits, n) && adaptive_wins(src, K::ckey) {
        return None;
    }
    let mut keys = reduced_keys(src, K::ckey, lo);
    if counted(bits, n) {
        let mut pos = vec![0_usize; 1 << bits];
        for &k in &keys {
            pos[k as usize] += 1;
        }
        let mut sum = 0;
        for p in &mut pos {
            let c = *p;
            *p = sum;
            sum += c;
        }
        let mut out = vec![0_usize; n];
        for (i, &k) in keys.iter().enumerate() {
            let slot = &mut pos[k as usize];
            out[*slot] = i;
            *slot += 1;
        }
        return Some(out);
    }
    let mut idx: Vec<u32> = (0..n as u32).collect();
    lsd(&mut keys, &mut idx, true, bits);
    Some(idx.into_iter().map(|i| i as usize).collect())
}

/// What [`unique`] of the keys finds, in the pieces of [`Unique`] (the ones not asked for are empty).
pub(crate) fn unique_vec<K: Keyed>(
    src: &[K],
    want_index: bool,
    want_inverse: bool,
) -> Option<Unique<K>> {
    let n = src.len();
    if n < MIN_LEN || n >= u32::MAX as usize || src.iter().any(|v| v.nan()) {
        return None;
    }
    let (lo, hi) = key_range(src, K::ckey);
    let bits = 64 - (hi - lo).leading_zeros();
    if !(K::INT && counted(bits, n)) && adaptive_wins(src, K::ckey) {
        return None;
    }
    let mut keys = reduced_keys(src, K::ckey, lo);
    let (mut values, mut index, mut counts) = (Vec::new(), Vec::new(), Vec::new());
    let mut inverse = Vec::new();
    if K::INT && counted(bits, n) {
        // counted: the distinct values are those with a count, and a table gives the group of each
        let mut hist = vec![0_u32; 1 << bits];
        for &k in &keys {
            hist[k as usize] += 1;
        }
        let mut group = vec![
            0_u32;
            if want_index || want_inverse {
                1 << bits
            } else {
                0
            }
        ];
        for (b, &c) in hist.iter().enumerate() {
            if c > 0 {
                if !group.is_empty() {
                    group[b] = values.len() as u32;
                }
                values.push(K::from_key(b as u64 + lo));
                counts.push(c as usize);
            }
        }
        if want_inverse {
            inverse = keys.iter().map(|&k| group[k as usize] as usize).collect();
        }
        if want_index {
            // from the end, so that the last write is the first position
            let mut first = vec![0_usize; values.len()];
            for (i, &k) in keys.iter().enumerate().rev() {
                first[group[k as usize] as usize] = i;
            }
            index = first;
        }
    } else {
        let mut idx: Vec<u32> = (0..n as u32).collect();
        lsd(&mut keys, &mut idx, true, bits);
        if want_inverse {
            inverse = vec![0; n];
        }
        let mut start = 0;
        for i in 0..n {
            if i > 0 && keys[i] != keys[i - 1] {
                counts.push(i - start);
                start = i;
            }
            if i == start {
                values.push(src[idx[i] as usize]);
                if want_index {
                    index.push(idx[i] as usize);
                }
            }
            if want_inverse {
                inverse[idx[i] as usize] = values.len() - 1;
            }
        }
        counts.push(n - start);
    }
    let shape = [n];
    Some(Unique {
        values: NdArray::from_values(values),
        index: NdArray::from_values(index),
        inverse: if want_inverse {
            NdArray::from_vec(inverse, &shape).ok()?
        } else {
            NdArray::from_values(Vec::new())
        },
        counts: NdArray::from_values(counts),
    })
}

/// Tries `$body` (with `$data` the elements as a slice of the type) for each of the numeric types, and returns from the
/// enclosing function with its value if `$x` is an array of one of them.
macro_rules! each_type {
    ($x:expr, $data:ident, $body:expr) => {{
        each_type!(@one $x, $data, $body; i8 i16 i32 i64 isize u8 u16 u32 u64 usize f32 f64);
    }};
    (@one $x:expr, $data:ident, $body:expr; $($t:ty)*) => {$(
        if TypeId::of::<T>() == TypeId::of::<$t>() {
            if let Some(a) = ($x as &dyn Any).downcast_ref::<NdArray<$t>>() {
                let held = a.c_data();
                let $data: &[$t] = &held;
                return $body;
            }
        }
    )*};
}

/// `x` sorted ascending (a one-dimensional array of a numeric type).
pub(crate) fn sorted<T: 'static>(x: &NdArray<T>) -> Option<NdArray<T>> {
    each_type!(x, data, {
        let v = sort_vec(data)?;
        let boxed: Box<dyn Any> = Box::new(v);
        let v = *boxed.downcast::<Vec<T>>().ok()?;
        NdArray::from_vec(v, x.shape()).ok()
    });
    None
}

/// The positions that sort `x`, stably.
pub(crate) fn argsort<T: 'static>(x: &NdArray<T>) -> Option<Vec<usize>> {
    each_type!(x, data, argsort_vec(data));
    None
}

/// [`unique_vec`] of `x`.
pub(crate) fn unique<T: 'static>(
    x: &NdArray<T>,
    want_index: bool,
    want_inverse: bool,
) -> Option<Unique<T>> {
    each_type!(x, data, {
        let u = unique_vec(data, want_index, want_inverse)?;
        let boxed: Box<dyn Any> = Box::new(u);
        boxed.downcast::<Unique<T>>().ok().map(|b| *b)
    });
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Set by the tests that want the radix passes on data the comparison sorts would be left (the test's own thread only).
        pub(super) static NEVER_ADAPTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// A deterministic stream of values.
    fn stream(n: usize, seed: u64) -> impl Iterator<Item = u64> {
        let mut s = seed;
        (0..n).map(move |_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            s >> 11
        })
    }

    fn reference_order<K: Keyed>(v: &[K]) -> Vec<usize> {
        let mut o: Vec<usize> = (0..v.len()).collect();
        o.sort_by_key(|&i| v[i].ckey()); // stable
        o
    }

    fn check_all<K: Keyed + std::fmt::Debug + PartialEq>(v: &[K]) {
        // both ways: as the callers have it, and with the radix passes always taken
        NEVER_ADAPTIVE.with(|f| f.set(false));
        check_one(v);
        NEVER_ADAPTIVE.with(|f| f.set(true));
        check_one(v);
    }

    fn check_one<K: Keyed + std::fmt::Debug + PartialEq>(v: &[K]) {
        let order = reference_order(v);
        let mut by_key: Vec<u64> = v.iter().map(|&x| x.key()).collect();
        by_key.sort_unstable();
        match sort_vec(v) {
            Some(s) => assert_eq!(
                s.iter().map(|&x| x.key()).collect::<Vec<_>>(),
                by_key,
                "sort of {} values",
                v.len()
            ),
            None => assert!(v.len() < MIN_LEN || !NEVER_ADAPTIVE.with(std::cell::Cell::get)),
        }
        if let Some(a) = argsort_vec(v) {
            assert_eq!(a, order, "argsort of {} values", v.len());
        }
        if let Some(u) = unique_vec(v, true, true) {
            let (vals, idx, inv, cnt) = (
                u.values.to_vec(),
                u.index.to_vec(),
                u.inverse.to_vec(),
                u.counts.to_vec(),
            );
            let mut groups: Vec<Vec<usize>> = Vec::new();
            for &i in &order {
                if groups.last().is_some_and(|g| v[g[0]].ckey() == v[i].ckey()) {
                    groups.last_mut().unwrap().push(i);
                } else {
                    groups.push(vec![i]);
                }
            }
            assert_eq!(vals.len(), groups.len());
            for (g, group) in groups.iter().enumerate() {
                assert!(vals[g] == v[group[0]] || (vals[g].ckey() == v[group[0]].ckey()));
                assert_eq!(idx[g], group[0]);
                assert_eq!(cnt[g], group.len());
                assert!(group.iter().all(|&i| inv[i] == g));
            }
            let only_values = unique_vec(v, false, false).unwrap_or_else(|| u.clone());
            assert_eq!(only_values.values.to_vec().len(), groups.len());
            assert_eq!(only_values.counts.to_vec(), cnt);
        }
    }

    /// The distinct ckeys of `v`, ascending.
    fn table_of<K: Keyed>(v: &[K]) -> Vec<u64> {
        let mut t: Vec<u64> = v.iter().map(|&x| x.ckey()).collect();
        t.sort_unstable();
        t.dedup();
        t
    }

    fn check_shared<K: Keyed + std::fmt::Debug>(v: &[K]) {
        let order = reference_order(v);
        for threads in [1, 2, 3, 7, 16] {
            let table = table_of(v);
            // (a table of more than the 24 the callers pass may find no hashing)
            if let Some(got) = argsort_few(v, &table, threads) {
                assert_eq!(got, order, "few: {} values, {threads} threads", v.len());
            } else {
                assert!(table.len() > 24, "few: {} values", v.len());
            }
            if threads >= 2
                && !v.is_empty()
                && let Some(got) = argsort_split(v, threads)
            {
                assert_eq!(got, order, "split: {} values, {threads} threads", v.len());
            }
        }
    }

    #[test]
    fn the_shared_argsorts_of_every_length_up_to_a_block_and_beyond() {
        for n in (0..=257).chain([511, 512, 513, 1000, 5000, 20_011]) {
            let few: Vec<f64> = stream(n, 5)
                .map(|x| [0.0, -0.0, 1.5, f64::NAN, f64::INFINITY, -2.0, 5e-324][x as usize % 7])
                .collect();
            check_shared(&few);
            let f: Vec<f32> = few.iter().map(|&x| x as f32).collect();
            check_shared(&f);
            let ints: Vec<i64> = stream(n, 6).map(|x| (x % 40) as i64 - 20).collect();
            check_shared(&ints);
            let wide: Vec<f64> = stream(n, 7)
                .map(|x| {
                    let v = f64::from_bits(x << 11 | 0x3000_0000_0000_0000);
                    if x % 97 == 0 { f64::NAN } else { v }
                })
                .collect();
            check_shared(&wide);
            // one value in most places, the rest spread (a lopsided split)
            let skew: Vec<f64> = stream(n, 8)
                .map(|x| if x % 10 < 7 { 3.0 } else { (x % 1000) as f64 })
                .collect();
            check_shared(&skew);
            let u: Vec<u64> = stream(n, 9).collect();
            check_shared(&u);
            check_shared(&vec![2.5_f64; n]);
        }
    }

    #[test]
    fn a_value_missing_from_the_table_is_reported() {
        let v: Vec<f64> = (0..3000).map(|i| f64::from(i % 5)).collect();
        assert!(argsort_few(&v, &table_of(&v[..2]), 3).is_none());
    }

    #[test]
    fn the_adaptive_check_reads_long_arrays_by_samples() {
        let n = 200_000;
        let sorted: Vec<f64> = (0..n).map(|i| i as f64).collect();
        assert!(matches!(adaptive(&sorted, f64::key), Adaptive::Runs));
        let random: Vec<f64> = stream(n, 1).map(|x| x as f64).collect();
        assert!(matches!(adaptive(&random, f64::key), Adaptive::No));
        let few: Vec<f64> = stream(n, 1).map(|x| (x % 13) as f64).collect();
        assert!(matches!(adaptive(&few, f64::key), Adaptive::Few(_)));
        let few_sorted: Vec<f64> = (0..n).map(|i| (i / 20_000) as f64).collect();
        assert!(matches!(adaptive(&few_sorted, f64::key), Adaptive::Runs));
    }

    #[test]
    fn integers_of_every_spread_and_length() {
        for n in [0, 1, 2, 1023, 1024, 1025, 5000, 70_000] {
            for (shift, bias) in [
                (0_u32, 0_i64),
                (3, -4),
                (10, 0),
                (20, -500_000),
                (40, 7),
                (63, 0),
            ] {
                let v: Vec<i64> = stream(n, 7 + u64::from(shift))
                    .map(|x| ((x >> (52 - shift.min(52))) as i64).wrapping_add(bias))
                    .collect();
                check_all(&v);
                let w: Vec<u64> = v.iter().map(|&x| x as u64).collect();
                check_all(&w);
                let s: Vec<i32> = v.iter().map(|&x| x as i32).collect();
                check_all(&s);
                let b: Vec<u8> = v.iter().map(|&x| x as u8).collect();
                check_all(&b);
                let h: Vec<i16> = v.iter().map(|&x| x as i16).collect();
                check_all(&h);
            }
        }
    }

    #[test]
    fn extreme_integers_and_constants() {
        let mut v: Vec<i64> = stream(3000, 1).map(|x| x as i64).collect();
        v[5] = i64::MIN;
        v[700] = i64::MAX;
        check_all(&v);
        check_all(&vec![5_i64; 4000]);
        check_all(&(0..4000).map(|i| i % 3).collect::<Vec<i64>>());
        check_all(&(0..4000).rev().collect::<Vec<i64>>());
        check_all(&(0..4000).collect::<Vec<u64>>());
    }

    #[test]
    fn floats_with_zeros_infinities_and_nan() {
        for n in [1024, 1025, 6000] {
            let mut v: Vec<f64> = stream(n, 3)
                .map(|x| {
                    // a mantissa of random bits, some scale, some sign
                    let m = f64::from_bits(0x3FF0_0000_0000_0000 | (x & 0xF_FFFF_FFFF_FFFF));
                    m * [1e3, -1e-3, 7.5, -1e12][(x >> 52) as usize % 4]
                })
                .collect();
            v[3] = f64::NEG_INFINITY;
            v[9] = f64::INFINITY;
            v[10] = 0.0;
            v[11] = -0.0;
            v[12] = 0.0;
            v[13] = f64::MIN_POSITIVE / 4.0; // a subnormal
            v[14] = -f64::MIN_POSITIVE / 4.0;
            check_all(&v);
            let f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            check_all(&f);
            // NaNs: last in the sort and the argsort
            let mut w = v.clone();
            w[100] = f64::NAN;
            w[200] = -f64::NAN;
            let sorted = sort_vec(&w).unwrap();
            assert!(sorted[n - 1].is_nan() && sorted[n - 2].is_nan() && !sorted[n - 3].is_nan());
            let order = argsort_vec(&w).unwrap();
            assert_eq!(&order[n - 2..], &[100, 200]);
            assert!(unique_vec(&w, true, true).is_none());
        }
    }

    #[test]
    fn few_distinct_floats_and_small_integers() {
        let v: Vec<f64> = (0..5000).map(|i| f64::from(i % 7) - 3.0).collect();
        check_all(&v);
        let f: Vec<f32> = (0..5000).map(|i| (i % 5) as f32 * 0.25).collect();
        check_all(&f);
        let mut z: Vec<f64> = (0..3000)
            .map(|i| if i % 2 == 0 { 0.0 } else { -0.0 })
            .collect();
        z[1] = 4.0;
        check_all(&z);
        // the first of the equal zeros stays what is returned
        let u = unique_vec(&z, true, false).unwrap();
        assert_eq!(u.values.to_vec().len(), 2);
        assert!(u.values.to_vec()[0] == 0.0 && u.values.to_vec()[0].is_sign_positive());
    }

    #[test]
    fn the_entry_points_look_at_the_type() {
        let a = NdArray::from_values((0..3000).map(|i| (i * 7919) % 1013).collect::<Vec<i64>>());
        assert!(sorted(&a).is_some() && argsort(&a).is_some() && unique(&a, true, true).is_some());
        let s = NdArray::from_values(vec!["b".to_string(); 4000]);
        assert!(sorted(&s).is_none() && argsort(&s).is_none() && unique(&s, true, true).is_none());
        let short = NdArray::from_values(vec![3.0_f64, 1.0]);
        assert!(sorted(&short).is_none());
    }
}
