//! `differential_evolution` finds the known global minima of standard test functions (the path is not SciPy's, so this is a
//! check of the result, not a golden-file case).

use sci_rs::optimize::{Bounds, DeOptions, differential_evolution};

fn bounds(lo: f64, hi: f64, n: usize) -> Bounds {
    Bounds {
        lb: vec![lo; n],
        ub: vec![hi; n],
    }
}

#[test]
fn rosenbrock() {
    let r = differential_evolution(
        |x| (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2),
        &bounds(-5.0, 5.0, 2),
        &DeOptions {
            seed: 3,
            tol: 1e-8,
            ..DeOptions::default()
        },
    )
    .expect("de");
    assert!(r.success);
    assert!(
        (r.x[0] - 1.0).abs() < 1e-3 && (r.x[1] - 1.0).abs() < 1e-3,
        "{:?}",
        r.x
    );
}

#[test]
fn rastrigin() {
    let r = differential_evolution(
        |x| {
            10.0 * x.len() as f64
                + x.iter()
                    .map(|v| v * v - 10.0 * (2.0 * std::f64::consts::PI * v).cos())
                    .sum::<f64>()
        },
        &bounds(-5.12, 5.12, 3),
        &DeOptions {
            seed: 11,
            tol: 1e-6,
            popsize: 30,
            ..DeOptions::default()
        },
    )
    .expect("de");
    assert!(r.fun < 1e-6, "{} at {:?}", r.fun, r.x);
}

#[test]
fn seeded_runs_repeat() {
    let f = |x: &[f64]| x.iter().map(|v| (v - 1.5).powi(2)).sum::<f64>();
    let o = DeOptions {
        seed: 5,
        ..DeOptions::default()
    };
    let a = differential_evolution(f, &bounds(-10.0, 10.0, 2), &o).expect("de");
    let b = differential_evolution(f, &bounds(-10.0, 10.0, 2), &o).expect("de");
    assert_eq!(a.x, b.x);
    assert_eq!(a.nfev, b.nfev);
}

#[test]
fn bad_bounds_are_a_value_error() {
    let r = differential_evolution(|x| x[0], &bounds(1.0, 1.0, 1), &DeOptions::default());
    assert!(r.is_err());
}
