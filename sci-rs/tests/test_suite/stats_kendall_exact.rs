//! `kendalltau`'s O(n log n) pair counts against the pairs counted one by one, with and without ties.

use sci_rs::stats;

fn naive_tau(x: &[f64], y: &[f64]) -> f64 {
    let (mut conc, mut disc, mut tx, mut ty) = (0.0, 0.0, 0.0, 0.0);
    let n = x.len();
    for i in 0..n {
        for j in i + 1..n {
            let (dx, dy) = (x[i] - x[j], y[i] - y[j]);
            if dx == 0.0 {
                tx += 1.0;
            }
            if dy == 0.0 {
                ty += 1.0;
            }
            if dx != 0.0 && dy != 0.0 {
                if (dx > 0.0) == (dy > 0.0) {
                    conc += 1.0;
                } else {
                    disc += 1.0;
                }
            }
        }
    }
    let total = (n * (n - 1) / 2) as f64;
    (conc - disc) / ((total - tx) * (total - ty)).sqrt()
}

#[test]
fn tau_equals_the_pair_count_with_and_without_ties() {
    let mut state = 12345u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as f64
    };
    for &(n, levels) in &[
        (5usize, 3.0),
        (40, 6.0),
        (200, 1e9),
        (300, 7.0),
        (257, 40.0),
        (1000, 1e9),
    ] {
        let x: Vec<f64> = (0..n)
            .map(|_| (next() % levels).floor() * 0.5 - 1.0)
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    x[i] + (next() % 3.0)
                } else {
                    (next() % levels).floor()
                }
            })
            .collect();
        let want = naive_tau(&x, &y);
        let got = stats::kendalltau(&x, &y).expect("tau").statistic;
        assert!(
            (got.is_nan() && want.is_nan()) || (got - want).abs() < 1e-12,
            "n={n} levels={levels}: {got} vs {want}"
        );
    }
    // signed zeros are one value
    let (x, y) = ([0.0, -0.0, 1.0, 2.0, -0.0], [3.0, 1.0, 2.0, 5.0, 0.0]);
    let got = stats::kendalltau(&x, &y).expect("tau").statistic;
    assert!((got - naive_tau(&x, &y)).abs() < 1e-12);
}
