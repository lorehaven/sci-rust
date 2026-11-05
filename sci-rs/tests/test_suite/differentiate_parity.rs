//! `sci_rs::differentiate` against `scipy.differentiate`.

use python_array::prelude::PyRepr;
use sci_rs::differentiate::{DerivativeOptions, DerivativeResult, derivative, hessian, jacobian};

use super::golden::{Case, check_by};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn digest(r: DerivativeResult) -> String {
    format!("[{}, {}, {}, {}]", r.df.py_repr(), r.status, r.nit, r.nfev)
}

type Func = fn(f64) -> f64;

fn all_cases() -> Vec<Case> {
    let d = DerivativeOptions::default;
    let runs: Vec<(&str, Func, f64, DerivativeOptions)> = vec![
        ("sin", f64::sin, 1.0, d()),
        ("exp", f64::exp, 0.5, d()),
        ("cube0", |x| x.powi(3), 0.0, d()),
        (
            "log_r",
            f64::ln,
            1.0,
            DerivativeOptions {
                step_direction: 1,
                initial_step: 0.1,
                ..d()
            },
        ),
        (
            "sqrt_l",
            f64::sqrt,
            0.5,
            DerivativeOptions {
                step_direction: -1,
                initial_step: 0.25,
                ..d()
            },
        ),
        ("ord4", f64::sin, 0.3, DerivativeOptions { order: 4, ..d() }),
        (
            "ord10",
            f64::exp,
            -1.0,
            DerivativeOptions { order: 10, ..d() },
        ),
        (
            "maxit",
            f64::sin,
            2.0,
            DerivativeOptions { maxiter: 2, ..d() },
        ),
        (
            "tight",
            f64::cos,
            0.7,
            DerivativeOptions {
                atol: 0.0,
                rtol: 1e-12,
                ..d()
            },
        ),
        ("ratio", |x| x.cos() / (1.0 + x * x), 2.0, d()),
        (
            "fac3",
            f64::tanh,
            0.4,
            DerivativeOptions {
                step_factor: 3.0,
                initial_step: 0.3,
                ..d()
            },
        ),
        (
            "poly",
            |x| x.powi(4) - 3.0 * x * x + x,
            1.5,
            DerivativeOptions { order: 6, ..d() },
        ),
    ];
    let mut cases: Vec<Case> = runs
        .into_iter()
        .map(|(name, f, x, o)| {
            case(format!("di.derivative_{name}"), move || {
                digest(derivative(f, x, &o).expect("derivative"))
            })
        })
        .collect();
    cases.push(case("di.hessian", || {
        let o = DerivativeOptions::default();
        let fmt = |m: Vec<Vec<f64>>| {
            format!(
                "[{}]",
                m.iter()
                    .map(|r| format!(
                        "[{}]",
                        r.iter().map(PyRepr::py_repr).collect::<Vec<_>>().join(", ")
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let h1 = hessian(
            |x| x[0] * x[0] * x[1] + (x[0] * x[1]).sin() + x[1].exp(),
            &[0.5, 1.2],
            &o,
        )
        .unwrap();
        let h2 = hessian(
            |x| x.iter().map(|v| v.powi(3)).sum::<f64>() + x[0] * x[1] * x[2],
            &[0.7, -0.4, 1.3],
            &o,
        )
        .unwrap();
        let h3 = hessian(|x| x[0].cos() * (-x[0] * x[0]).exp(), &[0.3], &o).unwrap();
        format!("[{}, {}, {}]", fmt(h1), fmt(h2), fmt(h3))
    }));
    cases.push(case("di.jacobian", || {
        let j = jacobian(
            |x| vec![x[0] * x[1], x[0].sin() + x[1] * x[1], (x[0] * x[1]).exp()],
            &[0.5, 1.2],
            &DerivativeOptions::default(),
        )
        .expect("jacobian");
        format!(
            "[{}]",
            j.iter()
                .map(|r| format!(
                    "[{}]",
                    r.iter().map(PyRepr::py_repr).collect::<Vec<_>>().join(", ")
                ))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("di."), &all_cases());
}
