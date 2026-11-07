//! `Interp1d` with the linear kind (the interval of the previous query tried first, then the next, then a search) against the
//! interval found by looking at every knot, to the bit.

// loops over positions that index several arrays are the plainest way to write a check against the definition
#![allow(clippy::needless_range_loop)]

use sci_rs::interpolate::{Fill, Interp1d, Kind};

fn reference(x: &[f64], y: &[f64], v: f64) -> f64 {
    let n = x.len();
    // the interval with x[i] < v <= x[i + 1], the first one for anything at or below x[0], the last for anything above the end
    let mut lo = 0;
    for i in 0..n - 1 {
        if x[i] < v {
            lo = i;
        }
    }
    let slope = (y[lo + 1] - y[lo]) / (x[lo + 1] - x[lo]);
    slope * (v - x[lo]) + y[lo]
}

#[test]
fn linear_evaluation_equals_the_interval_found_by_a_scan() {
    let mut state = 321u64;
    let mut next = move |m: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m
    };
    for &n in &[2usize, 3, 10, 200] {
        let mut x: Vec<f64> = Vec::new();
        let mut at = -3.0;
        for _ in 0..n {
            at += 0.25 + next(8) as f64 * 0.125;
            x.push(at);
        }
        let y: Vec<f64> = (0..n)
            .map(|i| ((i * 37 + 11) % 19) as f64 / 3.0 - 2.0)
            .collect();
        let f = Interp1d::new(&x, &y, Kind::Linear, Fill::Extrapolate, Some(false), true)
            .expect("interp1d");
        let (first, last) = (x[0], x[n - 1]);
        // knots, midpoints, points beyond both ends, and a run of sorted points
        let mut q: Vec<f64> = x.clone();
        q.extend(x.windows(2).map(|w| 0.5 * (w[0] + w[1])));
        q.extend([first - 2.0, first - 1e-9, last + 1e-9, last + 3.0]);
        q.extend((0..400).map(|i| first - 1.0 + (last - first + 2.0) * i as f64 / 399.0));
        let sorted = {
            let mut s = q.clone();
            s.sort_by(f64::total_cmp);
            s
        };
        let mut shuffled = q.clone();
        for i in (1..shuffled.len()).rev() {
            let j = next(i as u64 + 1) as usize;
            shuffled.swap(i, j);
        }
        for queries in [&q, &sorted, &shuffled] {
            let got = f.eval(queries).expect("eval");
            for (v, g) in queries.iter().zip(&got) {
                assert_eq!(g.to_bits(), reference(&x, &y, *v).to_bits(), "n={n} at {v}");
            }
        }
    }
}
