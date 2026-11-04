//! `sci_rs::linalg`'s algebraic Riccati equation solvers against `scipy.linalg`.

use num_rs::ndarray::NdArray;
use sci_rs::linalg as sl;

use super::golden::{Case, check_by};
use super::linalg_basic_parity::la;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn lar(r: sci_rs::Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| la(&a))
}

fn m(rows: &[&[f64]]) -> NdArray<f64> {
    NdArray::from_vec(
        rows.iter().flat_map(|r| r.to_vec()).collect(),
        &[rows.len(), rows[0].len()],
    )
    .unwrap()
}

fn mat(name: &str) -> NdArray<f64> {
    match name {
        "ca" => m(&[&[4.0, 3.0], &[-4.5, -3.5]]),
        "cb" => m(&[&[1.0], &[-1.0]]),
        "cq" => m(&[&[9.0, 6.0], &[6.0, 4.0]]),
        "cr" => m(&[&[1.0]]),
        "da" => m(&[&[0.0, 1.0], &[0.0, -1.0]]),
        "db" => m(&[&[1.0, 0.0], &[2.0, 1.0]]),
        "dq" => m(&[&[-4.0, -4.0], &[-4.0, 7.0]]).map(|&v| v * (1.0 / 11.0)),
        "dr" => m(&[&[9.0, 3.0], &[3.0, 1.0]]),
        "ga" => m(&[&[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0], &[-1.0, -2.0, -3.0]]),
        "gb" => m(&[&[0.0], &[0.0], &[1.0]]),
        "gq" => m(&[&[10.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 0.1]]),
        "gr" => m(&[&[2.0]]),
        "ge" => m(&[&[2.0, 0.0], &[0.0, 1.0]]),
        "cs" => m(&[&[0.1], &[0.2]]),
        "ds" => m(&[&[0.1, 0.0], &[0.0, 0.2]]),
        other => panic!("no matrix {other}"),
    }
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for (suffix, balanced, e, s) in [
        ("", true, false, false),
        ("_balancedFalse", false, false, false),
        ("_ege", true, true, false),
        ("_scs", true, false, true),
        ("_ege_scs", true, true, true),
    ] {
        cases.push(case(
            format!("la.solve_continuous_are_small{suffix}"),
            move || {
                let (ee, ss) = (mat("ge"), mat("cs"));
                lar(sl::solve_continuous_are(
                    &mat("ca"),
                    &mat("cb"),
                    &mat("cq"),
                    &mat("cr"),
                    e.then_some(&ee),
                    s.then_some(&ss),
                    balanced,
                ))
            },
        ));
    }
    for (suffix, balanced, e, s) in [
        ("", true, false, false),
        ("_balancedFalse", false, false, false),
        ("_ege", true, true, false),
        ("_sds", true, false, true),
        ("_ege_sds", true, true, true),
    ] {
        cases.push(case(
            format!("la.solve_discrete_are_small{suffix}"),
            move || {
                let (ee, ss) = (mat("ge"), mat("ds"));
                lar(sl::solve_discrete_are(
                    &mat("da"),
                    &mat("db"),
                    &mat("dq"),
                    &mat("dr"),
                    e.then_some(&ee),
                    s.then_some(&ss),
                    balanced,
                ))
            },
        ));
    }
    cases.push(case("la.solve_continuous_are_3", || {
        lar(sl::solve_continuous_are(
            &mat("ga"),
            &mat("gb"),
            &mat("gq"),
            &mat("gr"),
            None,
            None,
            true,
        ))
    }));
    cases.push(case("la.solve_continuous_are_3_unbalanced", || {
        lar(sl::solve_continuous_are(
            &mat("ga"),
            &mat("gb"),
            &mat("gq"),
            &mat("gr"),
            None,
            None,
            false,
        ))
    }));
    cases.push(case("la.solve_continuous_are_singular_r", || {
        lar(sl::solve_continuous_are(
            &mat("ca"),
            &mat("cb"),
            &mat("cq"),
            &m(&[&[0.0]]),
            None,
            None,
            true,
        ))
    }));
    cases.push(case("la.solve_continuous_are_nonsym_q", || {
        lar(sl::solve_continuous_are(
            &mat("ca"),
            &mat("cb"),
            &m(&[&[1.0, 2.0], &[0.0, 1.0]]),
            &mat("cr"),
            None,
            None,
            true,
        ))
    }));
    cases.push(case("la.solve_continuous_are_shape", || {
        lar(sl::solve_continuous_are(
            &mat("ca"),
            &mat("gb"),
            &mat("cq"),
            &mat("cr"),
            None,
            None,
            true,
        ))
    }));
    cases.push(case("la.solve_discrete_are_3", || {
        lar(sl::solve_discrete_are(
            &mat("ga").map(|&v| v * 0.5),
            &mat("gb"),
            &mat("gq"),
            &mat("gr"),
            None,
            None,
            true,
        ))
    }));
    cases.push(case("la.solve_discrete_are_shape", || {
        lar(sl::solve_discrete_are(
            &mat("da"),
            &mat("gb"),
            &mat("dq"),
            &mat("dr"),
            None,
            None,
            true,
        ))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    name.starts_with("la.solve_continuous_are") || name.starts_with("la.solve_discrete_are")
}
