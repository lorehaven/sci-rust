//! `sci_rs::linalg`'s banded and tridiagonal routines against `scipy.linalg`.

use num_rs::ndarray::NdArray;
use sci_rs::linalg::{self as sl, Select};

use super::golden::{Case, check_by};
use super::linalg_basic_parity::la;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn fail(e: &sci_rs::NumError) -> String {
    e.kind().name().to_string()
}

fn tup(items: &[String]) -> String {
    format!("({})", items.join(", "))
}

fn lar(r: sci_rs::Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| fail(&e), |a| la(&a))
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

fn band(name: &str) -> NdArray<f64> {
    match name {
        "T3" => m(&[
            &[0.0, 1.0, 1.0, 1.0],
            &[4.0, 4.0, 4.0, 4.0],
            &[1.0, 1.0, 1.0, 0.0],
        ]),
        "B21" => m(&[
            &[0.0, 1.0, 2.0, 1.0, 3.0],
            &[5.0, 6.0, 7.0, 8.0, 9.0],
            &[1.0, 2.0, 1.0, 2.0, 0.0],
            &[1.0, 1.0, 1.0, 0.0, 0.0],
        ]),
        "B12" => m(&[
            &[0.0, 0.0, 1.0, 2.0, 1.0],
            &[0.0, 2.0, 1.0, 1.0, 3.0],
            &[7.0, 8.0, 9.0, 6.0, 5.0],
            &[1.0, 2.0, 3.0, 1.0, 0.0],
        ]),
        "B00" => m(&[&[2.0, 3.0, 4.0]]),
        "SU" => m(&[&[0.0, 0.5, 0.2, 0.1], &[4.0, 5.0, 6.0, 7.0]]),
        "SL" => m(&[&[4.0, 5.0, 6.0, 7.0], &[0.5, 0.2, 0.1, 0.0]]),
        "PU" => m(&[
            &[0.0, 0.0, 0.4, 0.3, 0.2],
            &[0.0, 0.5, 0.3, 0.2, 0.1],
            &[5.0, 6.0, 7.0, 8.0, 9.0],
        ]),
        "PL" => m(&[
            &[5.0, 6.0, 7.0, 8.0, 9.0],
            &[0.5, 0.3, 0.2, 0.1, 0.0],
            &[0.4, 0.3, 0.2, 0.0, 0.0],
        ]),
        "PN" => m(&[&[0.0, 3.0, 3.0], &[1.0, 1.0, 1.0]]),
        "EU" => m(&[&[0.0, 1.0, 0.5, 0.2], &[2.0, 3.0, 4.0, 5.0]]),
        "EL" => m(&[&[2.0, 3.0, 4.0, 5.0], &[1.0, 0.5, 0.2, 0.0]]),
        "E3U" => m(&[
            &[0.0, 0.0, 0.3, 0.2, 0.1],
            &[0.0, 1.0, 0.5, 0.2, 0.4],
            &[2.0, 3.0, 4.0, 5.0, 6.0],
        ]),
        other => panic!("no matrix {other}"),
    }
}

fn rhs(name: &str) -> NdArray<f64> {
    match name {
        "bt" => v(&[1.0, 2.0, 3.0, 4.0]),
        "b5" => v(&[1.0, 2.0, 3.0, 4.0, 5.0]),
        "b3" => v(&[1.0, 2.0, 3.0]),
        "bt2" => m(&[&[1.0, 0.0], &[2.0, 1.0], &[3.0, 4.0], &[4.0, 2.0]]),
        "ones5x2" => m(&[
            &[1.0, 1.0],
            &[2.0, 2.0],
            &[3.0, 3.0],
            &[4.0, 4.0],
            &[5.0, 5.0],
        ]),
        other => panic!("no rhs {other}"),
    }
}

fn pair(r: sci_rs::Result<(NdArray<f64>, Option<NdArray<f64>>)>) -> String {
    r.map_or_else(
        |e| fail(&e),
        |(w, vec)| match vec {
            Some(vec) => tup(&[la(&w), la(&vec)]),
            None => la(&w),
        },
    )
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for (nm, lu, ab, b) in [
        ("tri", (1, 1), "T3", "bt"),
        ("tri_mat", (1, 1), "T3", "bt2"),
        ("b21", (2, 1), "B21", "b5"),
        ("b12", (1, 2), "B12", "b5"),
        ("diag", (0, 0), "B00", "b3"),
    ] {
        cases.push(case(format!("la.solve_banded_{nm}"), move || {
            lar(sl::solve_banded(lu, &band(ab), &rhs(b)))
        }));
    }
    cases.push(case("la.solve_banded_1x1", || {
        lar(sl::solve_banded(
            (1, 1),
            &m(&[&[0.0], &[2.0], &[0.0]]),
            &v(&[4.0]),
        ))
    }));
    cases.push(case("la.solve_banded_singular", || {
        lar(sl::solve_banded(
            (1, 1),
            &m(&[&[0.0, 0.0], &[0.0, 0.0], &[0.0, 0.0]]),
            &v(&[1.0, 2.0]),
        ))
    }));
    cases.push(case("la.solve_banded_shape", || {
        lar(sl::solve_banded((1, 1), &band("T3"), &rhs("b3")))
    }));
    cases.push(case("la.solve_banded_bad_lu", || {
        lar(sl::solve_banded((1, 2), &band("T3"), &rhs("bt")))
    }));
    for (nm, ab, lower, b) in [
        ("tri_u", "SU", false, "bt"),
        ("tri_l", "SL", true, "bt"),
        ("pent_u", "PU", false, "b5"),
        ("pent_l", "PL", true, "b5"),
        ("pent_mat", "PU", false, "ones5x2"),
    ] {
        cases.push(case(format!("la.solveh_banded_{nm}"), move || {
            lar(sl::solveh_banded(&band(ab), &rhs(b), lower))
        }));
    }
    cases.push(case("la.solveh_banded_notpd", || {
        lar(sl::solveh_banded(&band("PN"), &rhs("b3"), false))
    }));
    cases.push(case("la.solveh_banded_shape", || {
        lar(sl::solveh_banded(&band("PU"), &rhs("bt"), false))
    }));
    for (lo, ab, lower) in [("False", "PU", false), ("True", "PL", true)] {
        cases.push(case(format!("la.cholesky_banded_{lo}"), move || {
            lar(sl::cholesky_banded(&band(ab), lower))
        }));
        cases.push(case(format!("la.cho_solve_banded_{lo}"), move || {
            let c = sl::cholesky_banded(&band(ab), lower).unwrap();
            lar(sl::cho_solve_banded(&(c, lower), &rhs("b5")))
        }));
    }
    cases.push(case("la.cholesky_banded_notpd", || {
        lar(sl::cholesky_banded(&band("PN"), false))
    }));
    for (lo, ab, lower) in [
        ("False", "EU", false),
        ("True", "EL", true),
        ("False", "E3U", false),
    ] {
        cases.push(case(format!("la.eig_banded_{lo}_{ab}"), move || {
            pair(sl::eig_banded(&band(ab), lower, true))
        }));
        cases.push(case(format!("la.eigvals_banded_{lo}_{ab}"), move || {
            lar(sl::eigvals_banded(&band(ab), lower))
        }));
    }
    let (dd, ee) = (|| v(&[2.0, 3.0, 4.0, 5.0]), || v(&[1.0, 0.5, 0.2]));
    cases.push(case("la.eigh_tridiagonal", move || {
        pair(sl::eigh_tridiagonal(&dd(), &ee(), true, Select::All, 0.0))
    }));
    cases.push(case("la.eigvalsh_tridiagonal", move || {
        lar(sl::eigvalsh_tridiagonal(&dd(), &ee(), Select::All, 0.0))
    }));
    cases.push(case("la.eigh_tridiagonal_index", move || {
        pair(sl::eigh_tridiagonal(
            &dd(),
            &ee(),
            true,
            Select::Index(1, 2),
            0.0,
        ))
    }));
    cases.push(case("la.eigh_tridiagonal_value", move || {
        pair(sl::eigh_tridiagonal(
            &dd(),
            &ee(),
            true,
            Select::Value(1.5, 4.5),
            0.0,
        ))
    }));
    cases.push(case("la.eigvalsh_tridiagonal_index", move || {
        lar(sl::eigvalsh_tridiagonal(
            &dd(),
            &ee(),
            Select::Index(0, 1),
            0.0,
        ))
    }));
    cases.push(case("la.eigvalsh_tridiagonal_value", move || {
        lar(sl::eigvalsh_tridiagonal(
            &dd(),
            &ee(),
            Select::Value(1.5, 4.5),
            0.0,
        ))
    }));
    cases.push(case("la.eigh_tridiagonal_n1", || {
        pair(sl::eigh_tridiagonal(
            &v(&[3.0]),
            &v(&[]),
            true,
            Select::All,
            0.0,
        ))
    }));
    cases.push(case("la.eigh_tridiagonal_length", move || {
        pair(sl::eigh_tridiagonal(
            &dd(),
            &v(&[1.0, 2.0]),
            true,
            Select::All,
            0.0,
        ))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    [
        "solve_banded",
        "solveh_banded",
        "cholesky_banded",
        "cho_solve_banded",
        "eig_banded",
        "eigvals_banded",
        "eigh_tridiagonal",
        "eigvalsh_tridiagonal",
    ]
    .iter()
    .any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
    })
}
