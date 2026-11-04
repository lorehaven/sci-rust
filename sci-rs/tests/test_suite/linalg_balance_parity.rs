//! `sci_rs::linalg`'s balancing, `ldl` and `matmul_toeplitz` against `scipy.linalg`.

use num_rs::ndarray::NdArray;
use sci_rs::linalg as sl;

use super::golden::{Case, check_by};
use super::linalg_basic_parity::{la, named};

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

fn idx(p: &[usize]) -> String {
    format!(
        "[{}]",
        p.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn fl(p: &[f64]) -> String {
    format!(
        "[{}]",
        p.iter()
            .map(|&v| python_array::prelude::PyRepr::py_repr(&super::linalg_basic_parity::lsg(v)))
            .collect::<Vec<_>>()
            .join(", ")
    )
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

fn mat(name: &str) -> NdArray<f64> {
    match name {
        "BA" => m(&[&[1.0, 2.0, 0.0], &[9.0, 84.0, 0.0], &[0.0, 0.0, 1.0]]),
        "BB" => m(&[&[1.0, 500.0, 0.0], &[0.002, 1.0, 100.0], &[0.0, 0.01, 1.0]]),
        "BP" => m(&[
            &[1.0, 0.0, 0.0, 0.0],
            &[2.0, 3.0, 0.0, 0.0],
            &[4.0, 5.0, 6.0, 7.0],
            &[8.0, 9.0, 0.0, 1.0],
        ]),
        "BC" => m(&[&[1.0, 1e4], &[1e-4, 1.0]]),
        "I1" => m(&[
            &[2.0, 1.0, 0.0, 1.0],
            &[1.0, 0.0, 3.0, 2.0],
            &[0.0, 3.0, 1.0, 1.0],
            &[1.0, 2.0, 1.0, 0.0],
        ]),
        "I2" => m(&[&[0.0, 1.0, 2.0], &[1.0, 0.0, 3.0], &[2.0, 3.0, 0.0]]),
        "I3" => m(&[
            &[1.0, 2.0, 3.0, 4.0],
            &[2.0, -5.0, 6.0, 7.0],
            &[3.0, 6.0, 9.0, -1.0],
            &[4.0, 7.0, -1.0, 2.0],
        ]),
        "ID" => m(&[&[1.0, 0.0, 0.0], &[0.0, -2.0, 0.0], &[0.0, 0.0, 3.0]]),
        "M3" => {
            let a = named("M3");
            a.zip_with(&a.t().copy(), |&x, &y| x + y).unwrap()
        }
        other => named(other),
    }
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for mname in ["BA", "BB", "BP", "BC", "I1"] {
        for (p, pl) in [(true, "True"), (false, "False")] {
            for (s, sl_) in [(true, "True"), (false, "False")] {
                cases.push(case(
                    format!("la.matrix_balance_{mname}_{pl}_{sl_}"),
                    move || {
                        sl::matrix_balance(&mat(mname), p, s)
                            .map_or_else(|e| fail(&e), |(b, t)| tup(&[la(&b), la(&t)]))
                    },
                ));
                cases.push(case(
                    format!("la.matrix_balance_sep_{mname}_{pl}_{sl_}"),
                    move || {
                        sl::matrix_balance_separate(&mat(mname), p, s).map_or_else(
                            |e| fail(&e),
                            |r| tup(&[la(&r.b), tup(&[fl(&r.scaling), idx(&r.perm)])]),
                        )
                    },
                ));
            }
        }
    }
    cases.push(case("la.matrix_balance_notsquare", || {
        sl::matrix_balance(&m(&[&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0]]), true, true)
            .map_or_else(|e| fail(&e), |_| String::new())
    }));
    for mname in ["I1", "I2", "I3", "ID", "S", "SP", "N1", "M3"] {
        for (lower, lo) in [(true, "True"), (false, "False")] {
            cases.push(case(format!("la.ldl_{mname}_{lo}"), move || {
                sl::ldl(&mat(mname), lower)
                    .map_or_else(|e| fail(&e), |r| tup(&[la(&r.lu), la(&r.d), idx(&r.perm)]))
            }));
        }
    }
    cases.push(case("la.ldl_notsquare", || {
        sl::ldl(&m(&[&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0]]), true)
            .map_or_else(|e| fail(&e), |_| String::new())
    }));
    let (tc, tr) = (|| v(&[1.0, 2.0, 3.0, 4.0]), || v(&[1.0, 5.0, 6.0]));
    cases.push(case("la.matmul_toeplitz_c", move || {
        lar(sl::matmul_toeplitz(&tc(), None, &v(&[1.0, 2.0, 3.0, 4.0])))
    }));
    cases.push(case("la.matmul_toeplitz_cr", move || {
        lar(sl::matmul_toeplitz(
            &tc(),
            Some(&tr()),
            &v(&[1.0, 2.0, 3.0]),
        ))
    }));
    cases.push(case("la.matmul_toeplitz_mat", move || {
        lar(sl::matmul_toeplitz(
            &tc(),
            Some(&tr()),
            &m(&[&[1.0, 0.0], &[2.0, 1.0], &[3.0, 4.0]]),
        ))
    }));
    cases.push(case("la.matmul_toeplitz_shape", move || {
        lar(sl::matmul_toeplitz(&tc(), Some(&tr()), &v(&[1.0, 2.0])))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    ["matrix_balance", "ldl", "matmul_toeplitz"]
        .iter()
        .any(|f| {
            name.strip_prefix("la.")
                .and_then(|r| r.strip_prefix(f))
                .is_some_and(|rest| rest.starts_with('_'))
        })
}
