//! `sci_rs::linalg::qz` and `ordqz` against `scipy.linalg`.

use sci_rs::linalg::{self as sl, Qz, QzSort};

use super::golden::{Case, check_by};
use super::linalg_basic_parity::{la, lsg};
use super::linalg_solvers_parity::more as more0;
use num_rs::ndarray::NdArray;

fn more(name: &str) -> NdArray<f64> {
    if name == "Q4" {
        return NdArray::from_vec(
            vec![
                4.0, 1.0, 0.0, 0.0, 1.0, 3.0, 1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 5.0,
            ],
            &[4, 4],
        )
        .unwrap();
    }
    more0(name)
}

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn fail(e: &sci_rs::NumError) -> String {
    e.kind().name().to_string()
}

fn floats(v: &[f64]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|&x| python_array::prelude::PyRepr::py_repr(&lsg(x)))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn qz_repr(r: &Qz) -> String {
    format!("({}, {}, {}, {})", la(&r.aa), la(&r.bb), la(&r.q), la(&r.z))
}

fn ordqz_repr(r: &Qz) -> String {
    let re: Vec<f64> = r.alpha.iter().map(|z| z.re).collect();
    let im: Vec<f64> = r.alpha.iter().map(|z| z.im).collect();
    format!(
        "({}, {}, ({}, {}), {}, {}, {})",
        la(&r.aa),
        la(&r.bb),
        floats(&re),
        floats(&im),
        floats(&r.beta),
        la(&r.q),
        la(&r.z)
    )
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for (a, b) in [
        ("A", "S"),
        ("M3", "SP"),
        ("ROT", "A"),
        ("B4", "Q4"),
        ("DG", "SM"),
        ("N1", "N1"),
        ("LY", "M3"),
    ] {
        cases.push(case(format!("la.qz_{a}_{b}"), move || {
            sl::qz(&more(a), &more(b)).map_or_else(|e| fail(&e), |r| qz_repr(&r))
        }));
        for (label, sort) in [
            ("lhp", QzSort::LeftHalfPlane),
            ("rhp", QzSort::RightHalfPlane),
            ("iuc", QzSort::InsideUnitCircle),
            ("ouc", QzSort::OutsideUnitCircle),
        ] {
            cases.push(case(format!("la.ordqz_{label}_{a}_{b}"), move || {
                sl::ordqz(&more(a), &more(b), sort).map_or_else(|e| fail(&e), |r| ordqz_repr(&r))
            }));
        }
    }
    cases.push(case("la.qz_shape", || {
        sl::qz(&more("A"), &more("M3")).map_or_else(|e| fail(&e), |_| String::new())
    }));
    cases.push(case("la.ordqz_bad_sort", || {
        QzSort::parse("x").map_or_else(|e| fail(&e), |_| String::new())
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    ["qz", "ordqz"].iter().any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.starts_with('_'))
    })
}
