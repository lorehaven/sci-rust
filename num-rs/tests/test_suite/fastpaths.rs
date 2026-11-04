//! The fast paths (slices, blocks of 16, broadcasting by rows, gathers, the packed real FFT) against plain loops, on sizes
//! the golden cases do not reach: more than one block, a tail, NaNs in every place.

use num_rs::fft::{self, Norm};
use num_rs::linalg;
use num_rs::prelude::*;

fn data(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 7919 + 13) % 101) as f64 - 50.0 + (i % 7) as f64 / 8.0)
        .collect()
}

fn vec1(v: Vec<f64>) -> NdArray<f64> {
    NdArray::from_values(v)
}

#[test]
fn min_max_argmax_across_blocks_and_tails() {
    for n in [1, 2, 15, 16, 31, 32, 33, 47, 48, 100, 1000, 1001] {
        let v = data(n);
        let a = vec1(v.clone());
        let (lo, hi) = v
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &x| {
                (l.min(x), h.max(x))
            });
        assert_eq!(a.min(None).unwrap().to_vec(), [lo], "min {n}");
        assert_eq!(a.max(None).unwrap().to_vec(), [hi], "max {n}");
        assert_eq!(
            a.argmax(None).unwrap().to_vec(),
            [v.iter().position(|&x| x == hi).unwrap()],
            "argmax {n}"
        );
        assert_eq!(
            a.argmin(None).unwrap().to_vec(),
            [v.iter().position(|&x| x == lo).unwrap()],
            "argmin {n}"
        );
    }
}

#[test]
fn nan_wins_wherever_it_sits() {
    for n in [20, 32, 40, 100] {
        for at in [0, 1, 15, 16, n - 1] {
            let mut v = data(n);
            v[at] = f64::NAN;
            let a = vec1(v);
            assert!(a.min(None).unwrap().to_vec()[0].is_nan(), "min {n} {at}");
            assert!(a.max(None).unwrap().to_vec()[0].is_nan(), "max {n} {at}");
            assert_eq!(a.argmax(None).unwrap().to_vec(), [at], "argmax {n} {at}");
            assert_eq!(a.argmin(None).unwrap().to_vec(), [at], "argmin {n} {at}");
        }
    }
}

#[test]
fn nanmax_and_nanmin_skip_nan() {
    let mut v = data(1000);
    v[3] = f64::NAN;
    v[999] = f64::NAN;
    let clean: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    let (lo, hi) = clean
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &x| {
            (l.min(x), h.max(x))
        });
    let a = vec1(v);
    assert_eq!(nanmax(&a, None).unwrap().to_vec(), [hi]);
    assert_eq!(nanmin(&a, None).unwrap().to_vec(), [lo]);
    assert!(nanmax(&vec1(vec![f64::NAN; 40]), None).unwrap().to_vec()[0].is_nan());
    assert_eq!(
        nanmax(&vec1(vec![f64::NEG_INFINITY; 40]), None)
            .unwrap()
            .to_vec(),
        [f64::NEG_INFINITY]
    );
}

#[test]
fn any_and_all_across_blocks() {
    for n in [1, 63, 64, 65, 200] {
        for at in [0, n / 2, n - 1] {
            let mut v = vec![false; n];
            v[at] = true;
            let a = NdArray::from_values(v.clone());
            assert!(a.any(None).unwrap().to_vec()[0], "any {n} {at}");
            assert!(n == 1 || !a.all(None).unwrap().to_vec()[0], "all {n} {at}");
            let b = a.map(|x| !x);
            assert!(!b.all(None).unwrap().to_vec()[0] || n == 1, "all {n} {at}");
            assert!(b.any(None).unwrap().to_vec()[0] || n == 1, "any {n} {at}");
        }
        assert!(
            !NdArray::from_values(vec![false; n])
                .any(None)
                .unwrap()
                .to_vec()[0]
        );
        assert!(
            NdArray::from_values(vec![true; n])
                .all(None)
                .unwrap()
                .to_vec()[0]
        );
    }
}

#[test]
fn axis_reductions_match_plain_loops() {
    let (r, c) = (37, 29);
    let v = data(r * c);
    let a = NdArray::from_vec(v.clone(), &[r, c]).unwrap();
    let vref = &v;
    let col = |j: usize| (0..r).map(move |i| vref[i * c + j]);
    let row = |i: usize| (0..c).map(|j| vref[i * c + j]).collect::<Vec<_>>();
    let max0: Vec<f64> = (0..c)
        .map(|j| col(j).fold(f64::NEG_INFINITY, f64::max))
        .collect();
    let min0: Vec<f64> = (0..c)
        .map(|j| col(j).fold(f64::INFINITY, f64::min))
        .collect();
    assert_eq!(a.max(Some(0)).unwrap().to_vec(), max0);
    assert_eq!(a.min(Some(0)).unwrap().to_vec(), min0);
    let max1: Vec<f64> = (0..r)
        .map(|i| row(i).into_iter().fold(f64::NEG_INFINITY, f64::max))
        .collect();
    assert_eq!(a.max(Some(1)).unwrap().to_vec(), max1);
    let arg1: Vec<usize> = (0..r)
        .map(|i| row(i).iter().position(|&x| x == max1[i]).unwrap())
        .collect();
    assert_eq!(a.argmax(Some(1)).unwrap().to_vec(), arg1);
    // sums: the last axis pairwise (short rows add in order), an outer axis row after row
    let sum1: Vec<f64> = (0..r).map(|i| row(i).iter().sum()).collect();
    for (got, want) in a.sum(Some(1)).unwrap().to_vec().iter().zip(&sum1) {
        assert!((got - want).abs() < 1e-9);
    }
    let sum0: Vec<f64> = (0..c).map(|j| col(j).fold(0.0, |s, x| s + x)).collect();
    assert_eq!(a.sum(Some(0)).unwrap().to_vec(), sum0);
    let mean0 = a.mean(Some(0)).unwrap().to_vec();
    for (g, s) in mean0.iter().zip(&sum0) {
        assert!((g - s / r as f64).abs() < 1e-12);
    }
    let var0 = a.var(Some(0)).unwrap().to_vec();
    for (j, g) in var0.iter().enumerate() {
        let m = sum0[j] / r as f64;
        let want = col(j).map(|x| (x - m) * (x - m)).sum::<f64>() / r as f64;
        assert!((g - want).abs() < 1e-9 * want.abs().max(1.0));
    }
    let b = NdArray::from_vec(data(4 * 5 * 6), &[4, 5, 6]).unwrap();
    assert_eq!(b.max(Some(1)).unwrap().shape(), [4, 6]);
    assert_eq!(b.prod(Some(1)).unwrap().shape(), [4, 6]);
}

#[test]
fn broadcasting_by_rows_matches_indexing() {
    let a = NdArray::from_vec(data(5 * 4), &[5, 1, 4]).unwrap();
    let b = NdArray::from_vec(data(3 * 4), &[3, 4]).unwrap();
    let s = &a + &b;
    assert_eq!(s.shape(), [5, 3, 4]);
    for i in 0..5 {
        for j in 0..3 {
            for k in 0..4 {
                let want = a.get(&[i, 0, k]).unwrap() + b.get(&[j, k]).unwrap();
                assert_eq!(s.get(&[i, j, k]).unwrap(), want);
            }
        }
    }
    // a scalar on either side, a column against a row, a reversed (negative stride) view
    let col = NdArray::from_vec(data(4), &[4, 1]).unwrap();
    let row = NdArray::from_vec(data(6), &[1, 6]).unwrap();
    let o = &col * &row;
    assert_eq!(
        o.get(&[2, 3]).unwrap(),
        col.get(&[2, 0]).unwrap() * row.get(&[0, 3]).unwrap()
    );
    let flipped = flip(&vec1(data(10)), None).unwrap();
    let t = &flipped + &vec1(data(10));
    let (f, d) = (data(10), data(10));
    for i in 0..10 {
        assert_eq!(t.get(&[i]).unwrap(), f[9 - i as usize] + d[i as usize]);
    }
}

#[test]
fn gathers_match_plain_indexing() {
    let v = data(1000);
    let a = vec1(v.clone());
    let picks: Vec<isize> = (0..300).map(|i| ((i * 37) % 1000) as isize).collect();
    assert_eq!(
        a.take(&picks, None).unwrap().to_vec(),
        picks.iter().map(|&i| v[i as usize]).collect::<Vec<_>>()
    );
    let rep = repeat(&a, 3, None).unwrap().to_vec();
    assert_eq!(rep.len(), 3000);
    assert_eq!(&rep[..6], &[v[0], v[0], v[0], v[1], v[1], v[1]]);
    for shift in [0, 1, 7, -3, 999, 1500] {
        let r = roll(&a, shift, None).unwrap().to_vec();
        for i in 0..1000 {
            assert_eq!(
                r[(i + shift.rem_euclid(1000) as usize) % 1000],
                v[i],
                "roll {shift}"
            );
        }
    }
    let t = tile(&NdArray::from_vec(data(6), &[2, 3]).unwrap(), &[2, 3]);
    assert_eq!(t.shape(), [4, 9]);
    assert_eq!(t.get(&[3, 8]).unwrap(), t.get(&[1, 2]).unwrap());
    let m = NdArray::from_vec(data(12), &[3, 4]).unwrap();
    assert_eq!(
        roll(&m, 1, Some(0)).unwrap().get(&[0, 2]).unwrap(),
        m.get(&[2, 2]).unwrap()
    );
    let joined = concatenate(&[&m, &m], 0).unwrap();
    assert_eq!(joined.shape(), [6, 4]);
    assert_eq!(joined.get(&[4, 1]).unwrap(), m.get(&[1, 1]).unwrap());
    let rows = concatenate(&[&m, &m], 1).unwrap();
    assert_eq!(rows.get(&[1, 5]).unwrap(), m.get(&[1, 1]).unwrap());
}

#[test]
fn packed_real_fft_matches_the_complex_one() {
    for n in [2, 4, 6, 8, 10, 12, 100, 128, 1000, 1024, 7, 9] {
        let a = vec1(data(n));
        let want = fft::fft(&a, None, -1, Norm::Backward).unwrap().to_vec();
        let got = fft::rfft(&a, None, -1, Norm::Backward).unwrap().to_vec();
        assert_eq!(got.len(), n / 2 + 1);
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g.re - w.re).abs() < 1e-8 * n as f64 && (g.im - w.im).abs() < 1e-8 * n as f64,
                "n={n}"
            );
        }
        let back = fft::irfft(
            &fft::rfft(&a, None, -1, Norm::Backward).unwrap(),
            Some(n),
            -1,
            Norm::Backward,
        )
        .unwrap();
        for (g, w) in back.to_vec().iter().zip(data(n)) {
            assert!((g - w).abs() < 1e-9, "n={n}");
        }
    }
}

#[test]
fn mixed_radix_fft_inverts() {
    for n in [6, 12, 15, 30, 60, 1000, 3 * 5 * 7] {
        let a = vec1(data(n));
        let f = fft::fft(&a, None, -1, Norm::Backward).unwrap();
        let back = fft::ifft(&f, None, -1, Norm::Backward).unwrap();
        for (g, w) in back.to_vec().iter().zip(data(n)) {
            assert!((g.re - w).abs() < 1e-9 && g.im.abs() < 1e-9, "n={n}");
        }
    }
}

#[test]
fn sort_norm_astype_on_long_inputs() {
    let v = data(5000);
    let mut want = v.clone();
    want.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(vec1(v.clone()).sorted(0).unwrap().to_vec(), want);
    let sq: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let got = linalg::norm(&vec1(v.clone()), None, None, false)
        .unwrap()
        .to_vec()[0];
    assert!((got - sq).abs() < 1e-9 * sq);
    let f = vec1(v.clone()).astype::<f32>().unwrap().to_vec();
    assert!(f.iter().zip(&v).all(|(a, b)| *a == *b as f32));
    assert!(
        vec1(vec![1e300]).astype::<f32>().is_err()
            || vec1(vec![1e300]).astype::<f32>().unwrap().to_vec()[0].is_infinite()
    );
}

#[test]
fn power_with_a_scalar_exponent() {
    let v = vec1(vec![4.0, 9.0, 0.25, -2.0, 0.0]);
    let sc = |e: f64| NdArray::from_vec(vec![e], &[]).unwrap();
    assert_eq!(
        power(&v, &sc(2.0)).unwrap().to_vec(),
        [16.0, 81.0, 0.0625, 4.0, 0.0]
    );
    assert_eq!(power(&v, &sc(1.0)).unwrap().to_vec(), v.to_vec());
    assert_eq!(
        power(&v, &sc(-1.0)).unwrap().to_vec()[..3],
        [0.25, 1.0 / 9.0, 4.0]
    );
    let root = power(&v, &sc(0.5)).unwrap().to_vec();
    assert_eq!(root[..3], [2.0, 3.0, 0.5]);
    assert!(root[3].is_nan());
    let general = power(&v, &sc(2.5)).unwrap().to_vec();
    assert!((general[0] - 32.0).abs() < 1e-12);
}

#[test]
fn sin_cos_of_arrays_agree_with_the_library() {
    let x = vec1((0..4000).map(|i| f64::from(i - 2000) * 0.0137).collect());
    for (got, want) in [
        (exp(&x), x.map(|v| v.exp())),
        (sin(&x), x.map(|v| v.sin())),
        (cos(&x), x.map(|v| v.cos())),
    ] {
        for (g, w) in got.to_vec().iter().zip(want.to_vec()) {
            assert!(
                (g - w).abs() <= 4.0 * f64::EPSILON * w.abs().max(1e-300),
                "{g} {w}"
            );
        }
    }
    let f = NdArray::from_values(vec![0.5_f32, 1.0, 2.0]);
    assert!((sin(&f).to_vec()[2] - 2.0_f32.sin()).abs() < 1e-6);
}

#[test]
fn searchsorted_matches_a_plain_binary_search_for_any_order_of_keys() {
    let sorted: Vec<f64> = (0..500).map(|i| f64::from(i / 3)).collect();
    let a = vec1(sorted.clone());
    let keys: Vec<f64> = (0..400)
        .map(|i| f64::from((i * 37) % 180) - 5.0 + if i % 5 == 0 { 0.5 } else { 0.0 })
        .collect();
    for right in [false, true] {
        for ks in [keys.clone(), {
            let mut s = keys.clone();
            s.sort_by(|x, y| x.partial_cmp(y).unwrap());
            s
        }] {
            let got = a.searchsorted(&vec1(ks.clone()), right).unwrap().to_vec();
            let want: Vec<usize> = ks
                .iter()
                .map(|k| sorted.partition_point(|x| if right { x <= k } else { x < k }))
                .collect();
            assert_eq!(got, want, "right={right}");
        }
    }
}

#[test]
fn astype_between_floats_and_integers() {
    let v = data(1000);
    let a = vec1(v.clone());
    assert_eq!(
        a.astype::<f32>().unwrap().to_vec(),
        v.iter().map(|&x| x as f32).collect::<Vec<_>>()
    );
    let back = a.astype::<f32>().unwrap().astype::<f64>().unwrap().to_vec();
    assert_eq!(
        back,
        v.iter().map(|&x| f64::from(x as f32)).collect::<Vec<_>>()
    );
    let ints = NdArray::from_values((0..100_i64).collect());
    assert_eq!(
        ints.astype::<f64>().unwrap().to_vec(),
        (0..100).map(f64::from).collect::<Vec<_>>()
    );
    assert_eq!(
        a.astype::<i64>().unwrap().to_vec(),
        v.iter().map(|&x| x as i64).collect::<Vec<_>>()
    );
    assert!(vec1(vec![f64::NAN]).astype::<i64>().is_err());
}

#[test]
fn cov_is_symmetric_and_matches_a_plain_computation() {
    let (r, c) = (7, 300);
    let m = NdArray::from_vec(data(r * c), &[r, c]).unwrap();
    let got = cov(&m, None, true, false, None, None, None).unwrap();
    let rows: Vec<Vec<f64>> = (0..r)
        .map(|i| {
            let row: Vec<f64> = (0..c)
                .map(|j| m.get(&[i as isize, j as isize]).unwrap())
                .collect();
            let mean = row.iter().sum::<f64>() / c as f64;
            row.iter().map(|x| x - mean).collect()
        })
        .collect();
    for i in 0..r {
        for j in 0..r {
            let want: f64 = (0..c).map(|k| rows[i][k] * rows[j][k]).sum::<f64>() / (c - 1) as f64;
            let g = got.get(&[i as isize, j as isize]).unwrap();
            assert!((g - want).abs() < 1e-9 * want.abs().max(1.0));
            assert_eq!(g, got.get(&[j as isize, i as isize]).unwrap());
        }
    }
}

#[test]
fn var_and_std_of_everything() {
    for n in [1, 2, 7, 129, 1000, 10_001] {
        let v = data(n);
        let a = vec1(v.clone());
        let mean = v.iter().sum::<f64>() / n as f64;
        let want = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
        let got = a.var(None).unwrap().to_vec()[0];
        assert!((got - want).abs() <= 1e-12 * want.max(1.0), "var {n}");
        assert!(
            (a.std(None).unwrap().to_vec()[0] - want.sqrt()).abs() <= 1e-12 * want.sqrt().max(1.0)
        );
    }
}

#[test]
fn power_of_arrays_agrees_with_powf_and_falls_back_off_the_ordinary_pairs() {
    let n = 5000;
    let x = vec1((0..n).map(|i| 0.01 + f64::from(i) * 0.037).collect());
    let y = vec1((0..n).map(|i| (f64::from(i) * 0.013).sin() * 9.0).collect());
    let got = power(&x, &y).unwrap().to_vec();
    for ((g, a), b) in got.iter().zip(x.to_vec()).zip(y.to_vec()) {
        let want = a.powf(b);
        assert!(
            (g - want).abs() <= 8.0 * f64::EPSILON * want.abs(),
            "{a}^{b}: {g} {want}"
        );
    }
    // negative, zero, infinite and NaN bases, huge results: the library's answers
    let odd = vec1(vec![-2.0, 0.0, f64::INFINITY, f64::NAN, 1e300, 2.0, 5.0]);
    let e = vec1(vec![3.0, 2.0, 2.0, 2.0, 2.0, 2000.0, -1.5]);
    let r = power(&odd, &e).unwrap().to_vec();
    assert_eq!(r[0], -8.0);
    assert_eq!(r[1], 0.0);
    assert_eq!(r[2], f64::INFINITY);
    assert!(r[3].is_nan());
    assert_eq!(r[4], f64::INFINITY);
    assert_eq!(r[5], f64::INFINITY);
    assert!((r[6] - 5.0_f64.powf(-1.5)).abs() < 1e-15);
}

#[test]
fn long_sorts_put_nan_last_and_keep_every_value() {
    let mut seed = 17_u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        seed
    };
    let mut v: Vec<f64> = (0..300_000)
        .map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64 * 200.0 - 100.0)
        .collect();
    v[10] = f64::NAN;
    v[200_000] = f64::NEG_INFINITY;
    v[7] = f64::INFINITY;
    let sorted = vec1(v.clone()).sorted(0).unwrap().to_vec();
    let mut want = v;
    want.sort_by(|a, b| {
        a.partial_cmp(b)
            .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
    });
    assert_eq!(sorted.len(), want.len());
    for (g, w) in sorted.iter().zip(&want) {
        assert!(g == w || (g.is_nan() && w.is_nan()));
    }
    assert!(sorted[sorted.len() - 1].is_nan());
}

#[test]
fn fft_of_every_smooth_length_matches_the_definition() {
    use num_core::Complex;
    for n in [
        4,
        6,
        8,
        9,
        10,
        12,
        14,
        15,
        16,
        18,
        20,
        22,
        24,
        25,
        26,
        27,
        28,
        30,
        36,
        45,
        49,
        60,
        64,
        66,
        75,
        77,
        100,
        121,
        125,
        128,
        130,
        143,
        169,
        200,
        243,
        256,
        360,
        512,
        1000,
        1001,
        1024,
        2 * 3 * 5 * 7 * 11,
    ] {
        let input: Vec<Complex<f64>> = (0..n)
            .map(|i| {
                Complex::new(
                    ((i * 7919 + 13) % 101) as f64 - 50.0,
                    ((i * 31 + 5) % 17) as f64 - 8.0,
                )
            })
            .collect();
        let got = fft::fft(
            &NdArray::from_values(input.clone()),
            None,
            -1,
            Norm::Backward,
        )
        .unwrap()
        .to_vec();
        let scale = input.iter().map(|z| z.re.abs() + z.im.abs()).sum::<f64>();
        for k in (0..n).step_by((n / 17).max(1)) {
            let (mut re, mut im) = (0.0, 0.0);
            for (j, z) in input.iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
                let (s, c) = angle.sin_cos();
                re += z.re * c - z.im * s;
                im += z.re * s + z.im * c;
            }
            assert!(
                (got[k].re - re).abs() < 1e-11 * scale && (got[k].im - im).abs() < 1e-11 * scale,
                "n={n} k={k}"
            );
        }
    }
}

#[test]
fn fft2_and_ifft2_are_the_transforms_along_each_axis() {
    for (r, c) in [(12, 20), (7, 9), (16, 16), (5, 64), (30, 1)] {
        let a = NdArray::from_vec(data(r * c), &[r, c]).unwrap();
        let both = fft::fft2(&a, None, None, Norm::Backward).unwrap();
        let rows = fft::fft(&a, None, 1, Norm::Backward).unwrap();
        let by_hand = fft::fft(&rows, None, 0, Norm::Backward).unwrap();
        for (g, w) in both.to_vec().iter().zip(by_hand.to_vec()) {
            assert!(
                (g.re - w.re).abs() < 1e-9 && (g.im - w.im).abs() < 1e-9,
                "{r}x{c}"
            );
        }
        let back = fft::ifft2(&both, None, None, Norm::Backward).unwrap();
        for (g, w) in back.to_vec().iter().zip(data(r * c)) {
            assert!(
                (g.re - w).abs() < 1e-9 && g.im.abs() < 1e-9,
                "{r}x{c} inverse"
            );
        }
        let ortho = fft::fft2(&a, None, None, Norm::Ortho).unwrap();
        let scale = ((r * c) as f64).sqrt();
        for (g, w) in ortho.to_vec().iter().zip(both.to_vec()) {
            assert!((g.re * scale - w.re).abs() < 1e-8 && (g.im * scale - w.im).abs() < 1e-8);
        }
    }
}

#[test]
fn exp_of_arrays_agrees_with_the_library_everywhere() {
    // more than one block of 256, a tail, the edges of the fast range, the overflow and underflow, NaN and the infinities
    let mut v: Vec<f64> = (0..777).map(|i| (i as f64 - 388.0) * 1.9).collect();
    v.extend([
        0.0,
        -0.0,
        699.9,
        700.0,
        709.7,
        710.0,
        -700.0,
        -745.0,
        -746.0,
        1e-300,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ]);
    let got = exp(&vec1(v.clone())).to_vec();
    for (g, x) in got.iter().zip(&v) {
        let want = x.exp();
        assert!(
            (g.is_nan() && want.is_nan())
                || g == &want
                || ((g - want) / want).abs() <= 4.0 * f64::EPSILON,
            "exp({x}) = {g}, library {want}"
        );
    }
    // integers and single precision go through the same kernel
    let ints = exp(&NdArray::from_values(vec![0_i32, 1, 2])).to_vec();
    for (g, x) in ints.iter().zip([0.0_f64, 1.0, 2.0]) {
        assert!(((g - x.exp()) / x.exp()).abs() <= 4.0 * f64::EPSILON);
    }
    let f = exp(&NdArray::from_values(vec![0.5_f32; 300])).to_vec();
    assert!(
        f.iter()
            .all(|&x| (x - 0.5_f32.exp()).abs() <= f32::EPSILON * 2.0)
    );
}

#[test]
fn power_of_arrays_streams_in_blocks_and_falls_back() {
    let n = 1000;
    let x: Vec<f64> = (0..n).map(|i| 0.5 + (i % 97) as f64 * 0.1).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i % 13) as f64 - 6.0) * 0.75).collect();
    let got = power(&vec1(x.clone()), &vec1(y.clone())).unwrap().to_vec();
    for ((g, a), b) in got.iter().zip(&x).zip(&y) {
        let want = a.powf(*b);
        assert!(
            ((g - want) / want).abs() <= 8.0 * f64::EPSILON,
            "{a}^{b}: {g} {want}"
        );
    }
    // one pair outside the fast path (a negative base, a zero, a NaN) sends the whole call to the library's pow
    for bad in [-2.0, 0.0, f64::NAN] {
        let mut xs = x.clone();
        xs[700] = bad;
        let got = power(&vec1(xs.clone()), &vec1(y.clone())).unwrap().to_vec();
        for ((g, a), b) in got.iter().zip(&xs).zip(&y) {
            let want = a.powf(*b);
            assert!(
                g == &want
                    || (g.is_nan() && want.is_nan())
                    || ((g - want) / want).abs() <= 8.0 * f64::EPSILON
            );
        }
    }
}

#[test]
fn take_one_dimensional_and_flattened_fast_path() {
    let v: Vec<f64> = (0..50).map(f64::from).collect();
    let a = vec1(v);
    assert_eq!(
        a.take(&[0, -1, 49, -50, 7], None).unwrap().to_vec(),
        [0.0, 49.0, 49.0, 0.0, 7.0]
    );
    assert!(a.take(&[50], None).is_err());
    assert!(a.take(&[-51], None).is_err());
    assert!(a.take(&[3, 4, 100], Some(0)).is_err());
    assert_eq!(a.take(&[], None).unwrap().shape(), [0]);
    // a matrix is taken from flattened
    let m = a.reshape(&[5, 10]).unwrap();
    assert_eq!(m.take(&[11, -1], None).unwrap().to_vec(), [11.0, 49.0]);
}

#[test]
fn transposed_copies_match_plain_indexing() {
    // sizes that are not multiples of the tile of 32, a tall and a wide matrix, reversed axes, and a type that is not Copy
    for (rows, cols) in [
        (65, 70),
        (100, 41),
        (41, 100),
        (1, 5000),
        (5000, 1),
        (64, 64),
    ] {
        let v: Vec<f64> = (0..rows * cols).map(|i| i as f64).collect();
        let m = NdArray::from_vec(v.clone(), &[rows, cols]).unwrap();
        let t = m.t().to_vec();
        for i in 0..cols {
            for j in 0..rows {
                assert_eq!(t[i * rows + j], v[j * cols + i], "{rows}x{cols} at {i},{j}");
            }
        }
        let flipped = m.slice(&[Idx::all().by(-1), Idx::all().by(-2)]).unwrap();
        let ft = flipped.t().to_vec();
        let fs = flipped.shape().to_vec();
        for i in 0..fs[1] {
            for j in 0..fs[0] {
                assert_eq!(
                    ft[i * fs[0] + j],
                    flipped.get(&[j as isize, i as isize]).unwrap()
                );
            }
        }
    }
    let words: Vec<String> = (0..6000).map(|i| format!("w{i}")).collect();
    let s = NdArray::from_vec(words.clone(), &[60, 100]).unwrap();
    let st = s.t().to_vec();
    assert_eq!(st[3 * 60 + 7], words[7 * 100 + 3]);
    // a reshape of a transposed matrix copies in the same way
    let m = NdArray::from_vec((0..4000).map(f64::from).collect(), &[40, 100]).unwrap();
    let r = m.t().reshape(&[50, 80]).unwrap().to_vec();
    assert_eq!(r, m.t().to_vec());
}

fn masked(d: Vec<f64>, m: Vec<bool>) -> num_rs::ma::MaskedArray<f64> {
    let n = d.len();
    num_rs::ma::MaskedArray::new(
        NdArray::from_vec(d, &[n]).unwrap(),
        Some(NdArray::from_vec(m, &[n]).unwrap()),
    )
    .unwrap()
}

#[test]
fn masked_division_and_square_root_in_one_pass_agree_with_the_rules() {
    use num_rs::ma;
    let n = 1000;
    let a: Vec<f64> = (0..n).map(|i| i as f64 - 300.0).collect();
    let b: Vec<f64> = (0..n).map(|i| ((i % 5) as f64 - 2.0) * 0.5).collect();
    let ma_a = masked(a.clone(), (0..n).map(|i| i % 11 == 0).collect());
    let ma_b = masked(b.clone(), (0..n).map(|i| i % 13 == 0).collect());
    let q = ma::divide(&ma_a, &ma_b).unwrap();
    let (qd, qm) = (q.data().to_vec(), q.mask().unwrap().to_vec());
    for i in 0..n {
        let zero = b[i] == 0.0;
        let masked_in = i % 11 == 0 || i % 13 == 0;
        assert_eq!(qm[i], zero || masked_in, "mask {i}");
        // masked places keep the first operand's data; the others hold the quotient
        let want = if qm[i] { a[i] } else { a[i] / b[i] };
        assert_eq!(qd[i], want, "data {i}");
    }
    let r = ma::sqrt(&ma_a).unwrap();
    let (rd, rm) = (r.data().to_vec(), r.mask().unwrap().to_vec());
    for i in 0..n {
        let want_mask = a[i] < 0.0 || i % 11 == 0;
        assert_eq!(rm[i], want_mask, "sqrt mask {i}");
        assert_eq!(
            rd[i],
            if want_mask { a[i] } else { a[i].sqrt() },
            "sqrt {i}"
        );
    }
    // a function with no domain keeps "no mask" when the argument had none
    let plain = num_rs::ma::MaskedArray::new(vec1(vec![1.0, 2.0]), None).unwrap();
    assert!(ma::exp(&plain).unwrap().mask().is_none());
    // shapes that need broadcasting take the general path
    let row = masked(vec![2.0, 0.0, 4.0], vec![false; 3]);
    let col =
        num_rs::ma::MaskedArray::new(NdArray::from_vec(vec![8.0, 16.0], &[2, 1]).unwrap(), None)
            .unwrap();
    let wide = ma::divide(&col, &row).unwrap();
    assert_eq!(
        wide.mask().unwrap().to_vec(),
        [false, true, false, false, true, false]
    );
}

#[test]
fn isnan_mean_astype_and_maximum_on_awkward_inputs() {
    // isnan on a block boundary and on a transposed view
    let mut v = data(1031);
    v[0] = f64::NAN;
    v[511] = f64::NAN;
    v[512] = f64::NAN;
    v[1030] = f64::NAN;
    let flags = isnan(&vec1(v.clone())).to_vec();
    assert!(flags.iter().zip(&v).all(|(&f, x)| f == x.is_nan()));
    let m = NdArray::from_vec(v.clone()[..1024].to_vec(), &[32, 32]).unwrap();
    let t = isnan(&m.t()).to_vec();
    let want: Vec<bool> = (0..32)
        .flat_map(|i| (0..32).map(move |j| (i, j)))
        .map(|(i, j)| v[j * 32 + i].is_nan())
        .collect();
    assert_eq!(t, want);
    // the mean of floats, of integers and of a long array agree with a plain sum
    for n in [1, 7, 128, 129, 1000, 100_000] {
        let d = data(n);
        let got = vec1(d.clone()).mean(None).unwrap().to_vec()[0];
        let sum = vec1(d.clone()).sum(None).unwrap().to_vec()[0];
        assert_eq!(got, sum / n as f64, "mean {n}");
    }
    let ints = NdArray::from_values((1..=200_i64).collect::<Vec<_>>());
    assert_eq!(ints.mean(None).unwrap().to_vec(), [100.5]);
    // astype of a contiguous, a transposed and a sliced array
    let f = NdArray::from_vec(data(12), &[3, 4]).unwrap();
    assert_eq!(
        f.t().astype::<f32>().unwrap().to_vec(),
        f.t().to_vec().iter().map(|&x| x as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        f.astype::<f32>().unwrap().to_vec(),
        f.to_vec().iter().map(|&x| x as f32).collect::<Vec<_>>()
    );
    // maximum and minimum: a NaN in either place wins, as in NumPy
    let a = vec1(vec![1.0, f64::NAN, 3.0, f64::NAN, -0.0]);
    let b = vec1(vec![2.0, 5.0, f64::NAN, f64::NAN, 0.0]);
    let hi = maximum(&a, &b).unwrap().to_vec();
    let lo = minimum(&a, &b).unwrap().to_vec();
    assert_eq!(&hi[..1], [2.0]);
    assert!(hi[1].is_nan() && hi[2].is_nan() && hi[3].is_nan());
    assert_eq!(lo[0], 1.0);
    assert!(lo[1].is_nan() && lo[2].is_nan() && lo[3].is_nan());
    assert_eq!(hi[4], 0.0);
}

#[test]
fn fft_of_lengths_with_radix_two_three_and_five_stages_matches_the_definition() {
    use num_core::Complex;
    for n in [64, 72, 75, 96, 100, 125, 128, 135, 192, 243, 250, 1000] {
        let x: Vec<f64> = (0..n).map(|i| ((i * 37 + 11) % 29) as f64 - 14.0).collect();
        let got = fft::fft(&vec1(x.clone()), None, -1, Norm::Backward)
            .unwrap()
            .to_vec();
        for k in (0..n).step_by(7) {
            let (mut re, mut im) = (0.0, 0.0);
            for (j, &v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
                re += v * a.cos();
                im += v * a.sin();
            }
            let g: Complex<f64> = got[k];
            assert!(
                (g.re - re).abs() < 1e-9 * n as f64 && (g.im - im).abs() < 1e-9 * n as f64,
                "n {n} k {k}: {g:?} against {re} {im}"
            );
        }
    }
}

#[test]
fn histogram_of_equal_bins_agrees_with_the_search_over_the_edges() {
    // values exactly on the edges, at both ends, and spread in between
    for bins in [1_usize, 3, 10, 37, 100] {
        let edges = histogram_bin_edges(&vec1(vec![-3.0, 7.5]), &Bins::Count(bins), None).unwrap();
        let mut v = edges.to_vec();
        v.extend((0..5000).map(|i| -3.0 + 10.5 * ((i * 7919) % 5003) as f64 / 5002.0));
        let a = vec1(v);
        let (fast, _) = histogram(&a, &Bins::Count(bins), Some((-3.0, 7.5))).unwrap();
        let (slow, _) = histogram(&a, &Bins::Edges(edges), None).unwrap();
        assert_eq!(fast.to_vec(), slow.to_vec(), "{bins} bins");
    }
}
