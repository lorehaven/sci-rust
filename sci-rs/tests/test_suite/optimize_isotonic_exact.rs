//! `isotonic_regression` (SciPy's in-place PAVA) against the pairwise block merging it replaced, and its defining properties.

use sci_rs::optimize::isotonic_regression;

fn pairwise(y: &[f64], w: &[f64]) -> Vec<f64> {
    let mut blocks: Vec<(f64, f64, usize)> = Vec::new();
    for i in 0..y.len() {
        blocks.push((y[i], w[i], 1));
        while blocks.len() > 1 {
            let k = blocks.len();
            if blocks[k - 2].0 > blocks[k - 1].0 {
                let (v2, w2, l2) = blocks[k - 1];
                let (v1, w1, l1) = blocks[k - 2];
                blocks.truncate(k - 2);
                let wt = w1 + w2;
                blocks.push(((w1 * v1 + w2 * v2) / wt, wt, l1 + l2));
            } else {
                break;
            }
        }
    }
    blocks
        .into_iter()
        .flat_map(|(v, _, l)| std::iter::repeat_n(v, l))
        .collect()
}

#[test]
fn isotonic_regression_agrees_with_pairwise_merging_and_is_optimal() {
    let mut state = 61u64;
    let mut next = move |m: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m
    };
    for &n in &[1usize, 2, 3, 8, 50, 400, 3000] {
        for levels in [3u64, 10, 1000] {
            let y: Vec<f64> = (0..n).map(|_| next(levels) as f64 / 3.0 - 1.0).collect();
            let w: Vec<f64> = (0..n).map(|_| 1.0 + next(5) as f64).collect();
            let got = isotonic_regression(&y, Some(&w), true).expect("isotonic");
            let want = pairwise(&y, &w);
            assert_eq!(got.len(), n);
            for (a, b) in got.iter().zip(&want) {
                assert!(
                    (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                    "n={n} levels={levels}: {a} vs {b}"
                );
            }
            assert!(
                got.windows(2).all(|p| p[0] <= p[1]),
                "non-decreasing, n={n}"
            );
            // every constant run is the weighted mean of its data
            let mut i = 0;
            while i < n {
                let mut j = i;
                while j + 1 < n && got[j + 1] == got[i] {
                    j += 1;
                }
                let (sw, swy): (f64, f64) =
                    (i..=j).fold((0.0, 0.0), |(a, b), k| (a + w[k], b + w[k] * y[k]));
                assert!(
                    (swy / sw - got[i]).abs() <= 1e-9 * (1.0 + got[i].abs()),
                    "run {i}..={j} of n={n}"
                );
                i = j + 1;
            }
            // decreasing: the same as increasing on the reversed data
            let down = isotonic_regression(&y, Some(&w), false).expect("isotonic");
            let (yr, wr): (Vec<f64>, Vec<f64>) = (
                y.iter().rev().copied().collect(),
                w.iter().rev().copied().collect(),
            );
            let mut up_rev = isotonic_regression(&yr, Some(&wr), true).expect("isotonic");
            up_rev.reverse();
            assert_eq!(down, up_rev);
            assert!(
                down.windows(2).all(|p| p[0] >= p[1]),
                "non-increasing, n={n}"
            );
        }
    }
    assert_eq!(
        isotonic_regression(&[], None, true).expect("empty"),
        Vec::<f64>::new()
    );
}
