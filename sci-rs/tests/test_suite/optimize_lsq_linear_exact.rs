//! `lsq_linear` without active bounds is the exact least-squares solution (SciPy returns that of `lstsq` at once); with bounds that cut
//! it off the answer stays in the box.

// loops over positions that index several arrays are the plainest way to write a check against the definition
#![allow(clippy::needless_range_loop)]

use sci_rs::optimize::lsq_linear;

fn problem(m: usize, n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut state = 5u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) % 2001) as f64 / 500.0 - 2.0
    };
    let a: Vec<Vec<f64>> = (0..m).map(|_| (0..n).map(|_| next()).collect()).collect();
    let b: Vec<f64> = (0..m).map(|_| next()).collect();
    (a, b)
}

#[test]
fn unbounded_solution_satisfies_the_normal_equations() {
    for &(m, n) in &[(5usize, 5usize), (30, 8), (200, 100), (12, 1)] {
        let (a, b) = problem(m, n);
        let r = lsq_linear(&a, &b, None).expect("lsq_linear");
        assert_eq!(r.fun.len(), m);
        // A^T (A x - b) = 0
        let scale = a.iter().flatten().fold(0.0_f64, |s, v| s.max(v.abs()))
            * r.fun.iter().fold(1.0_f64, |s, v| s.max(v.abs()));
        for j in 0..n {
            let g: f64 = (0..m).map(|i| a[i][j] * r.fun[i]).sum();
            assert!(
                g.abs() < 1e-9 * scale * m as f64,
                "m={m} n={n} column {j}: gradient {g}"
            );
        }
        let cost: f64 = 0.5 * r.fun.iter().map(|v| v * v).sum::<f64>();
        assert!((cost - r.cost).abs() <= 1e-12 * cost.max(1.0));
        // a box around the solution changes nothing
        let (lb, ub): (Vec<f64>, Vec<f64>) = r.x.iter().map(|v| (v - 1.0, v + 1.0)).unzip();
        let boxed = lsq_linear(&a, &b, Some((lb, ub))).expect("boxed");
        assert_eq!(boxed.x, r.x);
    }
}

#[test]
fn a_cutting_box_keeps_the_answer_inside() {
    let (a, b) = problem(40, 6);
    let free = lsq_linear(&a, &b, None).expect("free");
    let (lb, ub): (Vec<f64>, Vec<f64>) = free.x.iter().map(|v| (v - 1.0, v + 0.01)).unzip();
    let cut = lsq_linear(&a, &b, Some((lb.clone(), ub.clone()))).expect("cut");
    for (i, v) in cut.x.iter().enumerate() {
        assert!(*v >= lb[i] - 1e-9 && *v <= ub[i] + 1e-9, "x[{i}] = {v}");
    }
    assert!(cut.cost >= free.cost - 1e-12);
}
