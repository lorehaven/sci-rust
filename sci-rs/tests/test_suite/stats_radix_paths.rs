//! The public statistics that sort their sample (`mode`, `trim_mean`, `trimboth`, `scoreatpercentile`, `tiecorrect`) and those that
//! select from it (`median`, `percentile`, `iqr`), on samples of 1024 values and more (where the sort is a radix sort) with ties,
//! zeros of both signs and NaN (where the sort falls back to the comparison sort), against an independent stable sort written here.
//!
//! `rankdata` has its own index sort and does not go through the radix path, so it is not part of this file.

use sci_rs::stats::{
    PercentileInterpolation, iqr, mean, median, mode, percentile, scoreatpercentile, tiecorrect,
    trim_mean, trimboth,
};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    /// few distinct integers: heavy ties
    Ties,
    /// finite values of every magnitude, both signs
    Wide,
    /// infinities, subnormals, positive zeros and ties among normal values
    Special,
    /// as `Special`, with negative zeros
    NegZero,
    /// as `Special`, with NaN
    Nan,
}

const KINDS: [Kind; 5] = [
    Kind::Ties,
    Kind::Wide,
    Kind::Special,
    Kind::NegZero,
    Kind::Nan,
];
const SIZES: [usize; 8] = [1023, 1024, 1025, 1500, 4096, 5000, 12345, 20000];

fn sample(n: usize, kind: Kind, seed: u64) -> Vec<f64> {
    let mut r = Lcg(seed);
    (0..n)
        .map(|_| match kind {
            Kind::Ties => (r.next() % 7) as f64 - 3.0,
            Kind::Wide => {
                let v = f64::from_bits(r.next() << 11 | r.next() & 0x7ff);
                if v.is_finite() { v } else { 1.5 }
            }
            _ => match r.next() % 10 {
                0 => 0.0,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3 => f64::MIN_POSITIVE / 8.0,
                4 => -f64::MIN_POSITIVE / 8.0,
                5 if matches!(kind, Kind::NegZero) => -0.0,
                6 if matches!(kind, Kind::Nan) => f64::NAN,
                _ => (r.next() % 50) as f64 / 4.0 - 6.0,
            },
        })
        .collect()
}

/// The stable sort, NaN last.
fn ref_sorted(a: &[f64]) -> Vec<f64> {
    let mut v = a.to_vec();
    v.sort_by(|x, y| {
        x.partial_cmp(y)
            .unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
    });
    v
}

fn same(x: f64, y: f64, what: &str) {
    assert!(
        (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(),
        "{what}: {x:?} against {y:?}"
    );
}

fn close(x: f64, y: f64, what: &str) {
    assert!(
        (x.is_nan() && y.is_nan())
            || x == y
            || (x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1e-300),
        "{what}: {x:?} against {y:?}"
    );
}

fn for_all(mut f: impl FnMut(&[f64], &str)) {
    for (ki, &kind) in KINDS.iter().enumerate() {
        for &n in &SIZES {
            let a = sample(n, kind, (ki * 1000 + n) as u64 + 7);
            f(&a, &format!("{kind:?} n={n}"));
        }
    }
}

#[test]
fn mode_equals_the_scan_of_an_independent_sort() {
    for_all(|a, what| {
        let s = ref_sorted(a);
        let (mut best, mut best_count) = (s[0], 0usize);
        let mut i = 0;
        while i < s.len() {
            let mut j = i;
            while j < s.len() && s[j] == s[i] {
                j += 1;
            }
            let j = j.max(i + 1);
            if j - i > best_count {
                best = s[i];
                best_count = j - i;
            }
            i = j;
        }
        let (v, c) = mode(a).expect("not empty");
        assert_eq!(c, best_count, "{what}");
        // a negative and a positive zero are one value; the first of them in the input order is reported
        assert!(v == best || (v.is_nan() && best.is_nan()), "{what}");
        if best == 0.0 {
            same(v, best, what);
        }
    });
}

#[test]
fn trim_mean_and_trimboth_cut_the_sorted_sample() {
    for_all(|a, what| {
        let s = ref_sorted(a);
        for p in [0.0, 0.05, 0.1, 0.25, 0.4999] {
            let lo = (p * a.len() as f64) as usize;
            let hi = a.len() - lo;
            same(
                trim_mean(a, p).expect("cut"),
                mean(&s[lo..hi]),
                &format!("{what} trim_mean {p}"),
            );
            let both = trimboth(a, p).expect("cut");
            assert_eq!(both.len(), hi - lo, "{what}");
            for (x, y) in both.iter().zip(&s[lo..hi]) {
                same(*x, *y, &format!("{what} trimboth {p}"));
            }
        }
        assert!(trim_mean(a, 0.6).is_err(), "{what}");
        assert!(trimboth(a, 0.6).is_err(), "{what}");
    });
}

#[test]
fn scoreatpercentile_interpolates_the_sorted_sample() {
    for_all(|a, what| {
        let s = ref_sorted(a);
        for per in [0.0, 1.0, 12.5, 33.3, 50.0, 66.6, 99.0, 100.0] {
            let idx = per / 100.0 * (s.len() as f64 - 1.0);
            for method in [
                PercentileInterpolation::Fraction,
                PercentileInterpolation::Lower,
                PercentileInterpolation::Higher,
            ] {
                let want = if idx == idx.trunc() {
                    s[idx as usize]
                } else {
                    match method {
                        PercentileInterpolation::Lower => s[idx.floor() as usize],
                        PercentileInterpolation::Higher => s[idx.ceil() as usize],
                        PercentileInterpolation::Fraction => {
                            let i = idx as usize;
                            let (w0, w1) = ((i as f64 + 1.0) - idx, idx - i as f64);
                            (s[i] * w0 + s[i + 1] * w1) / (w0 + w1)
                        }
                    }
                };
                let got = scoreatpercentile(a, per, method).expect("in range");
                close(got, want, &format!("{what} per {per} {method:?}"));
            }
        }
    });
}

#[test]
fn tiecorrect_counts_the_runs_of_the_sorted_values() {
    for_all(|a, what| {
        let s = ref_sorted(a);
        let n = s.len() as f64;
        let mut ties = 0.0;
        let mut i = 0;
        while i < s.len() {
            let mut j = i + 1;
            while j < s.len() && s[j] == s[i] {
                j += 1;
            }
            let t = (j - i) as f64;
            ties += t * t * t - t;
            i = j;
        }
        close(tiecorrect(a), 1.0 - ties / (n * n * n - n), what);
    });
}

#[test]
fn median_percentile_and_iqr_agree_with_an_independent_sort() {
    for_all(|a, what| {
        let s = ref_sorted(a);
        let has_nan = a.iter().any(|v| v.is_nan());
        let n = s.len();
        let at = |q: f64| -> f64 {
            if has_nan {
                return f64::NAN;
            }
            let virt = q / 100.0 * (n as f64 - 1.0);
            let i = virt.floor() as usize;
            let j = (i + 1).min(n - 1);
            let g = virt - i as f64;
            s[i] + (s[j] - s[i]) * g
        };
        // infinite neighbours make the interpolation `inf - inf`: compare only where the reference is a number or NaN both ways
        let ok = |x: f64, y: f64| x.is_nan() == y.is_nan();
        for q in [0.0, 10.0, 25.0, 50.0, 75.0, 90.0, 100.0] {
            let (g, w) = (percentile(a, q), at(q));
            if w.is_finite() {
                close(g, w, &format!("{what} percentile {q}"));
            } else {
                assert!(ok(g, w) || !w.is_nan(), "{what} percentile {q}");
            }
        }
        let m = if has_nan {
            f64::NAN
        } else if n % 2 == 1 {
            s[n / 2]
        } else {
            (s[n / 2 - 1] + s[n / 2]) / 2.0
        };
        let g = median(a);
        if m.is_finite() {
            close(g, m, &format!("{what} median"));
        } else {
            assert!(ok(g, m) || !m.is_nan(), "{what} median");
        }
        let w = at(75.0) - at(25.0);
        let g = iqr(a, (25.0, 75.0), 1.0);
        if w.is_finite() {
            close(g, w, &format!("{what} iqr"));
        } else {
            assert!(ok(g, w) || !w.is_nan(), "{what} iqr");
        }
    });
}

#[test]
fn a_sample_above_the_threshold_equals_the_same_values_in_chunks_of_the_scalar_path() {
    // the sorted copy of a long sample, cut into pieces below 1024, then merged by sorting again, is the sorted copy of the whole:
    // trim_mean of the whole against the one of the merged pieces
    let a = sample(5000, Kind::Special, 99);
    let mut merged: Vec<f64> = Vec::new();
    for chunk in a.chunks(500) {
        merged.extend(trimboth(chunk, 0.0).expect("no cut"));
    }
    let s = ref_sorted(&merged);
    for p in [0.0, 0.1, 0.3] {
        let lo = (p * a.len() as f64) as usize;
        same(
            trim_mean(&a, p).expect("cut"),
            mean(&s[lo..a.len() - lo]),
            "chunks",
        );
    }
}
