//! Property-style tests without dependencies: a small deterministic generator makes hundreds of random inputs for each
//! identity (a sorted output is an ordered permutation, `argsort` agrees with `sort`, round trips return the input ...).
//! The seeds are fixed, so a failure repeats; the message names the case number.
#![allow(clippy::all)]

use std::collections::BTreeMap;

use num_core::Complex;
use num_rs::fft::{Norm, fft, ifft};
use num_rs::prelude::*;

/// xorshift64*: deterministic, good enough to pick sizes and values.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Below `n` (`n > 0`).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// In `lo..=hi`.
    pub fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % (hi - lo + 1) as u64) as i64
    }

    /// In `[-1, 1)`.
    pub fn float(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }

    pub fn ints(&mut self, n: usize, lo: i64, hi: i64) -> Vec<i64> {
        (0..n).map(|_| self.int(lo, hi)).collect()
    }

    pub fn floats(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.float() * 10.0).collect()
    }

    /// A shape of `1..=max_nd` axes of `1..=max_len` each.
    pub fn shape(&mut self, max_nd: usize, max_len: usize) -> Vec<usize> {
        let nd = 1 + self.below(max_nd);
        (0..nd).map(|_| 1 + self.below(max_len)).collect()
    }
}

fn v<T: Clone>(a: &NdArray<T>) -> Vec<T> {
    a.to_vec()
}

fn ivec(items: Vec<i64>) -> NdArray<i64> {
    NdArray::from_values(items)
}

const CASES: usize = 400;

#[test]
fn sort_gives_an_ordered_permutation() {
    let mut rng = Rng::new(1);
    for case in 0..CASES {
        let n = rng.below(70);
        let range = 1 + rng.below(40) as i64; // few distinct values: many duplicates
        let data = rng.ints(n, -range, range);
        let a = ivec(data.clone());
        let sorted = v(&a.sorted(0).unwrap());
        assert!(
            sorted.windows(2).all(|w| w[0] <= w[1]),
            "ordered, case {case}"
        );
        let mut want = data.clone();
        want.sort_unstable();
        assert_eq!(sorted, want, "permutation, case {case}");
        assert_eq!(v(&a), data, "the input is untouched, case {case}");
    }
}

#[test]
fn sort_of_floats_is_ordered_with_nan_last() {
    let mut rng = Rng::new(2);
    for case in 0..CASES {
        let n = rng.below(60);
        let mut data = rng.floats(n);
        for x in &mut data {
            match rng.below(12) {
                0 => *x = f64::NAN,
                1 => *x = f64::INFINITY,
                2 => *x = f64::NEG_INFINITY,
                3 => *x = 0.0,
                _ => {}
            }
        }
        let sorted = v(&NdArray::from_values(data.clone()).sorted(0).unwrap());
        let nans = data.iter().filter(|x| x.is_nan()).count();
        let (head, tail) = sorted.split_at(n - nans);
        assert!(tail.iter().all(|x| x.is_nan()), "NaNs last, case {case}");
        assert!(
            head.windows(2).all(|w| w[0] <= w[1]),
            "ordered, case {case}"
        );
        let mut want: Vec<f64> = data.iter().copied().filter(|x| !x.is_nan()).collect();
        want.sort_by(f64::total_cmp);
        let mut got = head.to_vec();
        got.sort_by(f64::total_cmp);
        assert_eq!(got, want, "permutation, case {case}");
    }
}

#[test]
fn sort_along_an_axis_sorts_every_lane() {
    let mut rng = Rng::new(3);
    for case in 0..CASES / 2 {
        let shape = rng.shape(3, 6);
        let size: usize = shape.iter().product();
        let a = NdArray::from_vec(rng.ints(size, -9, 9), &shape).unwrap();
        let axis = rng.below(shape.len());
        let sorted = a.sorted(axis as isize).unwrap();
        assert_eq!(sorted.shape(), a.shape());
        let lane = |x: &NdArray<i64>| -> Vec<Vec<i64>> {
            let moved = x.moveaxis(&[axis as isize], &[-1]).unwrap().to_vec();
            moved.chunks(shape[axis]).map(<[i64]>::to_vec).collect()
        };
        for (mut i, o) in lane(&a).into_iter().zip(lane(&sorted)) {
            i.sort_unstable();
            assert_eq!(i, o, "case {case}");
        }
    }
}

#[test]
fn argsort_is_consistent_with_sort() {
    let mut rng = Rng::new(4);
    for case in 0..CASES {
        let n = rng.below(70);
        let data = rng.ints(n, -15, 15);
        let a = ivec(data.clone());
        let order = v(&a.argsort(0).unwrap());
        let mut seen = vec![false; n];
        for &i in &order {
            assert!(!seen[i], "a permutation of the indices, case {case}");
            seen[i] = true;
        }
        let by_order: Vec<i64> = order.iter().map(|&i| data[i]).collect();
        assert_eq!(by_order, v(&a.sorted(0).unwrap()), "case {case}");
    }
}

#[test]
fn unique_values_inverse_counts_and_index_agree() {
    let mut rng = Rng::new(5);
    for case in 0..CASES {
        let n = rng.below(80);
        let data = rng.ints(n, -12, 12);
        let u = unique(&ivec(data.clone()));
        let values = v(&u.values);
        assert!(
            values.windows(2).all(|w| w[0] < w[1]),
            "strictly increasing, case {case}"
        );
        let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
        for &x in &data {
            *counts.entry(x).or_default() += 1;
        }
        assert_eq!(
            values,
            counts.keys().copied().collect::<Vec<_>>(),
            "case {case}"
        );
        assert_eq!(
            v(&u.counts),
            counts.values().copied().collect::<Vec<_>>(),
            "case {case}"
        );
        assert_eq!(v(&u.counts).iter().sum::<usize>(), n);
        let inverse = v(&u.inverse);
        for (i, &k) in inverse.iter().enumerate() {
            assert_eq!(
                values[k], data[i],
                "inverse rebuilds the input, case {case}"
            );
        }
        for (k, &i) in v(&u.index).iter().enumerate() {
            assert_eq!(data[i], values[k], "index points at a copy, case {case}");
            assert_eq!(
                data.iter().position(|&x| x == values[k]),
                Some(i),
                "the first one, case {case}"
            );
        }
    }
}

#[test]
fn searchsorted_places_values_between_smaller_and_larger() {
    let mut rng = Rng::new(6);
    for case in 0..CASES {
        let n = rng.below(50);
        let mut data = rng.ints(n, -10, 10);
        data.sort_unstable();
        let np = 1 + rng.below(20);
        let probes = rng.ints(np, -12, 12);
        let a = ivec(data.clone());
        let p = ivec(probes.clone());
        let left = v(&a.searchsorted(&p, false).unwrap());
        let right = v(&a.searchsorted(&p, true).unwrap());
        for (k, &x) in probes.iter().enumerate() {
            let (l, r) = (left[k], right[k]);
            assert!(
                data[..l].iter().all(|&y| y < x) && data[l..].iter().all(|&y| y >= x),
                "left, case {case}"
            );
            assert!(
                data[..r].iter().all(|&y| y <= x) && data[r..].iter().all(|&y| y > x),
                "right, case {case}"
            );
            assert_eq!(
                r - l,
                data.iter().filter(|&&y| y == x).count(),
                "case {case}"
            );
        }
    }
}

#[test]
fn cumsum_ends_at_the_sum_and_differences_give_the_input() {
    let mut rng = Rng::new(7);
    for case in 0..CASES {
        let n = 1 + rng.below(60);
        let data = rng.ints(n, -1000, 1000);
        let a = ivec(data.clone());
        let cs = v(&a.cumsum(Some(0)).unwrap());
        assert_eq!(cs[n - 1], data.iter().sum::<i64>(), "case {case}");
        assert_eq!(cs[n - 1], v(&a.sum(None).unwrap())[0], "case {case}");
        let back: Vec<i64> = (0..n)
            .map(|i| cs[i] - if i == 0 { 0 } else { cs[i - 1] })
            .collect();
        assert_eq!(back, data, "case {case}");
    }
}

#[test]
fn cumsum_along_each_axis_matches_running_totals() {
    let mut rng = Rng::new(8);
    for case in 0..CASES / 2 {
        let shape = rng.shape(3, 5);
        let size: usize = shape.iter().product();
        let a = NdArray::from_vec(rng.ints(size, -50, 50), &shape).unwrap();
        for axis in 0..shape.len() {
            let cs = a.cumsum(Some(axis as isize)).unwrap();
            let total = a.sum(Some(axis as isize)).unwrap();
            // the last element of every lane is the lane's sum
            let last = cs
                .slice(
                    &(0..shape.len())
                        .map(|d| if d == axis { Idx::at(-1) } else { Idx::all() })
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            assert_eq!(v(&last), v(&total), "case {case} axis {axis}");
        }
    }
}

#[test]
fn sums_of_parts_are_the_sum() {
    let mut rng = Rng::new(9);
    for case in 0..CASES {
        let n = 1 + rng.below(100);
        let data = rng.ints(n, -10_000, 10_000);
        let a = ivec(data.clone());
        let k = rng.below(n + 1) as isize;
        let head = a.slice(&[Idx::range(0, k)]).unwrap();
        let tail = a.slice(&[Idx::range(k, n as isize)]).unwrap();
        let (h, t) = (
            v(&head.sum(None).unwrap())[0],
            v(&tail.sum(None).unwrap())[0],
        );
        assert_eq!(h + t, data.iter().sum::<i64>(), "case {case}");
        // by axes
        let shape = rng.shape(3, 5);
        let size: usize = shape.iter().product();
        let m = NdArray::from_vec(rng.ints(size, -99, 99), &shape).unwrap();
        let all = v(&m.sum(None).unwrap())[0];
        for axis in 0..shape.len() {
            let part = m.sum(Some(axis as isize)).unwrap();
            assert_eq!(
                v(&part.sum(None).unwrap())[0],
                all,
                "case {case} axis {axis}"
            );
        }
        // min <= every element <= max, argmax points at the max
        let (lo, hi) = (v(&m.min(None).unwrap())[0], v(&m.max(None).unwrap())[0]);
        let flat = m.to_vec();
        assert_eq!(lo, *flat.iter().min().unwrap());
        assert_eq!(hi, *flat.iter().max().unwrap());
        assert_eq!(flat[v(&m.argmax(None).unwrap())[0]], hi);
        assert_eq!(flat[v(&m.argmin(None).unwrap())[0]], lo);
    }
}

#[test]
fn reshape_and_transpose_round_trip() {
    let mut rng = Rng::new(10);
    for case in 0..CASES {
        let shape = rng.shape(4, 4);
        let size: usize = shape.iter().product();
        let a = NdArray::from_vec(rng.ints(size, -100, 100), &shape).unwrap();
        let flat = a.reshape(&[-1]).unwrap();
        assert_eq!(flat.shape(), [size]);
        let back = flat
            .reshape(&shape.iter().map(|&n| n as isize).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(back.shape(), a.shape());
        assert_eq!(v(&back), v(&a), "reshape, case {case}");
        // a random permutation of the axes and its inverse
        let mut perm: Vec<usize> = (0..shape.len()).collect();
        for i in (1..perm.len()).rev() {
            perm.swap(i, rng.below(i + 1));
        }
        let mut inverse = vec![0; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inverse[p] = i;
        }
        let axes: Vec<isize> = perm.iter().map(|&p| p as isize).collect();
        let inv: Vec<isize> = inverse.iter().map(|&p| p as isize).collect();
        let t = a.transpose(Some(&axes)).unwrap();
        let expect_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
        assert_eq!(t.shape(), expect_shape.as_slice());
        let round = t.transpose(Some(&inv)).unwrap();
        assert_eq!(round.shape(), a.shape());
        assert_eq!(v(&round), v(&a), "transpose, case {case}");
        assert_eq!(v(&a.t().t()), v(&a), "t().t(), case {case}");
        // the elements of a transpose are the same multiset, and a copy of it reads the same
        assert_eq!(v(&t.copy()), v(&t));
    }
}

#[test]
fn broadcasting_addition_commutes_and_subtraction_undoes_it() {
    let mut rng = Rng::new(11);
    for case in 0..CASES {
        let shape = rng.shape(3, 5);
        let size: usize = shape.iter().product();
        let a = NdArray::from_vec(rng.ints(size, -1_000_000, 1_000_000), &shape).unwrap();
        // b: each axis of a's shape or 1, and possibly fewer leading axes
        let drop = rng.below(shape.len());
        let bshape: Vec<usize> = shape[drop..]
            .iter()
            .map(|&n| if rng.below(2) == 0 { n } else { 1 })
            .collect();
        let bsize: usize = bshape.iter().product();
        let b = NdArray::from_vec(rng.ints(bsize, -1_000_000, 1_000_000), &bshape).unwrap();
        let ab = add(&a, &b).unwrap();
        let ba = add(&b, &a).unwrap();
        assert_eq!(ab.shape(), a.shape());
        assert_eq!(v(&ab), v(&ba), "commutes, case {case}");
        let undone = subtract(&ab, &b).unwrap();
        assert_eq!(v(&undone), v(&a), "(a+b)-b, case {case}");
        // against an explicit loop for the same broadcast
        let bb = b.broadcast_to(a.shape()).unwrap();
        let want: Vec<i64> = a
            .to_vec()
            .iter()
            .zip(bb.to_vec())
            .map(|(x, y)| x + y)
            .collect();
        assert_eq!(v(&ab), want, "case {case}");
    }
}

#[test]
fn fft_then_ifft_returns_the_input() {
    let mut rng = Rng::new(12);
    for case in 0..CASES / 2 {
        let n = 1 + rng.below(130); // primes, powers of two and composites
        let data: Vec<Complex<f64>> = (0..n)
            .map(|_| Complex::new(rng.float() * 5.0, rng.float() * 5.0))
            .collect();
        let x = NdArray::from_values(data.clone());
        for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
            let spectrum = fft(&x, None, -1, norm).unwrap();
            let back = ifft(&spectrum, None, -1, norm).unwrap().to_vec();
            for (g, w) in back.iter().zip(&data) {
                assert!(
                    (g.re - w.re).abs() < 1e-10 && (g.im - w.im).abs() < 1e-10,
                    "case {case} n {n}: {g:?} vs {w:?}"
                );
            }
        }
        // Parseval: the energy is kept (up to the factor n of the unnormalised transform)
        let spectrum = fft(&x, None, -1, Norm::Backward).unwrap().to_vec();
        let e_time: f64 = data.iter().map(|c| c.re * c.re + c.im * c.im).sum();
        let e_freq: f64 = spectrum.iter().map(|c| c.re * c.re + c.im * c.im).sum();
        assert!(
            (e_freq - e_time * n as f64).abs() <= 1e-9 * (1.0 + e_freq.abs()),
            "case {case}"
        );
    }
}

#[test]
fn matmul_is_associative_exactly_on_small_integers() {
    let mut rng = Rng::new(13);
    for case in 0..CASES {
        let (m, k, l, n) = (
            1 + rng.below(5),
            1 + rng.below(5),
            1 + rng.below(5),
            1 + rng.below(5),
        );
        let a = NdArray::from_vec(rng.ints(m * k, -20, 20), &[m, k]).unwrap();
        let b = NdArray::from_vec(rng.ints(k * l, -20, 20), &[k, l]).unwrap();
        let c = NdArray::from_vec(rng.ints(l * n, -20, 20), &[l, n]).unwrap();
        let left = matmul(&matmul(&a, &b).unwrap(), &c).unwrap();
        let right = matmul(&a, &matmul(&b, &c).unwrap()).unwrap();
        assert_eq!(left.shape(), [m, n]);
        assert_eq!(v(&left), v(&right), "case {case}");
        // (AB)^T = B^T A^T
        let ab_t = matmul(&a, &b).unwrap().t();
        let bt_at = matmul(&b.t(), &a.t()).unwrap();
        assert_eq!(v(&ab_t), v(&bt_at), "transpose rule, case {case}");
    }
}

#[test]
fn matmul_of_floats_is_associative_within_tolerance() {
    let mut rng = Rng::new(14);
    for case in 0..CASES / 2 {
        let (m, k, l, n) = (
            1 + rng.below(9),
            1 + rng.below(9),
            1 + rng.below(9),
            1 + rng.below(9),
        );
        let a = NdArray::from_vec(rng.floats(m * k), &[m, k]).unwrap();
        let b = NdArray::from_vec(rng.floats(k * l), &[k, l]).unwrap();
        let c = NdArray::from_vec(rng.floats(l * n), &[l, n]).unwrap();
        let left = v(&matmul(&matmul(&a, &b).unwrap(), &c).unwrap());
        let right = v(&matmul(&a, &matmul(&b, &c).unwrap()).unwrap());
        for (x, y) in left.iter().zip(&right) {
            assert!(
                (x - y).abs() <= 1e-9 * (1.0 + x.abs()),
                "case {case}: {x} vs {y}"
            );
        }
    }
}
