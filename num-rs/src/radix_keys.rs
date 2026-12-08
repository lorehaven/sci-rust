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
pub(crate) trait Keyed: Copy + 'static {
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

/// Whether the comparison sorts of the callers (which take advantage of runs of ordered values and of a few distinct values) are
/// the better choice for `src`: it has a handful of different values (judged from a sample), or is in a few long ascending or
/// descending runs.
fn adaptive_wins<K: Keyed>(src: &[K], key: impl Fn(K) -> u64) -> bool {
    #[cfg(test)]
    if tests::NEVER_ADAPTIVE.with(std::cell::Cell::get) {
        return false;
    }
    let n = src.len();
    // 128 keys from pseudo-random places (a fixed stride could see only one value of data that repeats with a period that
    // divides it)
    let mut state = 0x2545_F491_4F6C_DD1D_u64 ^ n as u64;
    let mut sample: Vec<u64> = (0..128)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            key(src[(state >> 33) as usize % n])
        })
        .collect();
    sample.sort_unstable();
    sample.dedup();
    if sample.len() <= 24 {
        return true;
    }
    let (mut up, mut down) = (0_usize, 0_usize);
    for w in src.windows(2) {
        let (a, b) = (key(w[0]), key(w[1]));
        up += usize::from(b > a);
        down += usize::from(b < a);
    }
    up.min(down) * 16 < n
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
    let (lo, hi) = key_range(src, K::ckey);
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
