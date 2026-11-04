//! `sci_rs::linalg`'s Toeplitz and circulant solvers and `subspace_angles` against `scipy.linalg`.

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

fn v(x: &[f64]) -> NdArray<f64> {
    NdArray::from_values(x.to_vec())
}

fn m(rows: &[&[f64]]) -> NdArray<f64> {
    NdArray::from_vec(
        rows.iter().flat_map(|r| r.to_vec()).collect(),
        &[rows.len(), rows[0].len()],
    )
    .unwrap()
}

fn sub(name: &str) -> NdArray<f64> {
    match name {
        "A2" => m(&[&[1.0, 0.0], &[0.0, 1.0], &[0.0, 0.0], &[0.0, 0.0]]),
        "B2" => m(&[&[1.0, 0.0], &[0.0, 0.5], &[0.0, 0.5], &[0.0, 0.0]]),
        "B1" => m(&[&[1.0], &[1.0], &[0.0], &[0.0]]),
        "C1" => m(&[&[0.0], &[0.0], &[1.0], &[0.0]]),
        other => panic!("no matrix {other}"),
    }
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let c = || v(&[4.0, 1.0, 0.5, 0.2]);
    let rr = || v(&[4.0, 2.0, 0.3, 0.1]);
    let bv = || v(&[1.0, 2.0, 3.0, 4.0]);
    let bm = || m(&[&[1.0, 0.0], &[2.0, 1.0], &[3.0, 4.0], &[4.0, 2.0]]);
    cases.push(case("la.solve_toeplitz_c", move || {
        lar(sl::solve_toeplitz(&c(), None, &bv()))
    }));
    cases.push(case("la.solve_toeplitz_cr", move || {
        lar(sl::solve_toeplitz(&c(), Some(&rr()), &bv()))
    }));
    cases.push(case("la.solve_toeplitz_mat", move || {
        lar(sl::solve_toeplitz(&c(), Some(&rr()), &bm()))
    }));
    cases.push(case("la.solve_toeplitz_n1", || {
        lar(sl::solve_toeplitz(&v(&[2.0]), None, &v(&[4.0])))
    }));
    cases.push(case("la.solve_toeplitz_singular", || {
        lar(sl::solve_toeplitz(&v(&[0.0, 1.0]), None, &v(&[1.0, 1.0])))
    }));
    cases.push(case("la.solve_toeplitz_shape", move || {
        lar(sl::solve_toeplitz(&c(), None, &v(&[1.0, 2.0])))
    }));
    cases.push(case("la.solve_circulant", move || {
        lar(sl::solve_circulant(&c(), &bv(), true, None))
    }));
    cases.push(case("la.solve_circulant_singular", || {
        lar(sl::solve_circulant(
            &v(&[1.0, 1.0, 1.0]),
            &v(&[1.0, 2.0, 3.0]),
            true,
            None,
        ))
    }));
    cases.push(case("la.solve_circulant_ignore", || {
        lar(sl::solve_circulant(
            &v(&[1.0, 1.0, 1.0]),
            &v(&[1.0, 2.0, 3.0]),
            false,
            None,
        ))
    }));
    cases.push(case("la.solve_circulant_shape", move || {
        lar(sl::solve_circulant(&c(), &v(&[1.0, 2.0]), true, None))
    }));
    for (a, b) in [
        ("A2", "B2"),
        ("A2", "B1"),
        ("B1", "A2"),
        ("A2", "C1"),
        ("B2", "B2"),
        ("B1", "C1"),
    ] {
        cases.push(case(format!("la.subspace_angles_{a}_{b}"), move || {
            lar(sl::subspace_angles(&sub(a), &sub(b)))
        }));
    }
    cases.push(case("la.subspace_angles_rows", || {
        lar(sl::subspace_angles(
            &sub("A2"),
            &m(&[&[1.0], &[1.0], &[1.0]]),
        ))
    }));
    cases.push(case("la.subspace_angles_1d", || {
        lar(sl::subspace_angles(
            &v(&[1.0, 1.0, 1.0]),
            &m(&[&[1.0], &[1.0], &[1.0]]),
        ))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    ["solve_toeplitz", "solve_circulant", "subspace_angles"]
        .iter()
        .any(|f| {
            name.strip_prefix("la.")
                .and_then(|r| r.strip_prefix(f))
                .is_some_and(|rest| rest.starts_with('_'))
        })
}
