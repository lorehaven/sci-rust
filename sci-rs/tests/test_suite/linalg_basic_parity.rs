//! `sci_rs::linalg`'s LU, Cholesky and solvers against `scipy.linalg`, to ten significant digits.

use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;
use sci_rs::Result;
use sci_rs::linalg::{self as sl, AssumeA, LuFactor};

use super::golden::{Case, check_by, rep};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

/// A float to ten significant digits, tiny ones to zero (the `la.` cases on the Python side).
pub fn lsg(v: f64) -> f64 {
    if v.abs() < 1e-12 {
        0.0
    } else {
        format!("{v:.9e}").parse().unwrap_or(f64::NAN)
    }
}

pub fn la(a: &NdArray<f64>) -> String {
    rep(&a.map(|&v| lsg(v)))
}

fn fail(e: &sci_rs::NumError) -> String {
    e.kind().name().to_string()
}

fn lar(r: Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| fail(&e), |a| la(&a))
}

fn tup(items: &[String]) -> String {
    format!("({})", items.join(", "))
}

fn m(rows: &[&[f64]]) -> NdArray<f64> {
    let (r, c) = (rows.len(), rows[0].len());
    NdArray::from_vec(rows.iter().flat_map(|x| x.to_vec()).collect(), &[r, c]).unwrap()
}

fn v(x: &[f64]) -> NdArray<f64> {
    NdArray::from_values(x.to_vec())
}

pub fn named(name: &str) -> NdArray<f64> {
    match name {
        "A" => m(&[&[4.0, 1.0], &[2.0, 3.0]]),
        "S" => m(&[&[4.0, 1.0], &[1.0, 3.0]]),
        "M3" => m(&[&[2.0, 0.0, 1.0], &[1.0, 3.0, 2.0], &[0.0, 1.0, 4.0]]),
        "T" => m(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 7.0]]),
        "W" => m(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 7.0]]),
        "K" => m(&[&[1.0, 2.0], &[2.0, 4.0]]),
        "B4" => m(&[
            &[1.0, 2.0, 3.0, 4.0],
            &[8.0, 7.0, 6.0, 5.0],
            &[2.0, 9.0, 1.0, 3.0],
            &[5.0, 1.0, 8.0, 2.0],
        ]),
        "SP" => m(&[&[4.0, 1.0, 0.5], &[1.0, 3.0, 0.2], &[0.5, 0.2, 2.0]]),
        "SI" => m(&[&[1.0, 2.0], &[2.0, 1.0]]),
        "N1" => m(&[&[5.0]]),
        "U3" => m(&[&[2.0, 1.0, 3.0], &[0.0, 4.0, 5.0], &[0.0, 0.0, 6.0]]),
        "L3" => m(&[&[2.0, 0.0, 0.0], &[1.0, 4.0, 0.0], &[3.0, 5.0, 6.0]]),
        "b2" => v(&[1.0, 2.0]),
        "b3" => v(&[1.0, 2.0, 3.0]),
        "b4" => v(&[1.0, 0.0, 2.0, 1.0]),
        "B23" => m(&[&[1.0, 0.0], &[2.0, 1.0], &[3.0, 4.0]]),
        other => panic!("no matrix {other}"),
    }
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

fn factor_repr(f: &LuFactor) -> String {
    tup(&[la(&f.lu), idx(&f.piv)])
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for mname in ["A", "M3", "T", "W", "K", "B4", "N1"] {
        cases.push(case(format!("la.lu_{mname}"), move || {
            sl::lu(&named(mname))
                .map_or_else(|e| fail(&e), |r| tup(&[la(&r.p), la(&r.l), la(&r.u)]))
        }));
        cases.push(case(format!("la.lu_permuted_{mname}"), move || {
            sl::lu_permuted(&named(mname))
                .map_or_else(|e| fail(&e), |(pl, u)| tup(&[la(&pl), la(&u)]))
        }));
        cases.push(case(format!("la.lu_indices_{mname}"), move || {
            sl::lu_indices(&named(mname))
                .map_or_else(|e| fail(&e), |(p, l, u)| tup(&[idx(&p), la(&l), la(&u)]))
        }));
        cases.push(case(format!("la.lu_factor_{mname}"), move || {
            sl::lu_factor(&named(mname)).map_or_else(|e| fail(&e), |f| factor_repr(&f))
        }));
    }
    for (mname, bname) in [("A", "b2"), ("M3", "b3"), ("B4", "b4"), ("M3", "B23")] {
        for t in 0..3_u8 {
            cases.push(case(
                format!("la.lu_solve_{mname}_{bname}_t{t}"),
                move || {
                    let f = sl::lu_factor(&named(mname)).unwrap();
                    lar(sl::lu_solve(&f, &named(bname), t))
                },
            ));
        }
    }
    cases.push(case("la.lu_solve_shape", || {
        let f = sl::lu_factor(&named("A")).unwrap();
        lar(sl::lu_solve(&f, &named("b3"), 0))
    }));
    cases.push(case("la.lu_nan", || {
        sl::lu(&m(&[&[1.0, f64::NAN], &[0.0, 1.0]])).map_or_else(|e| fail(&e), |_| String::new())
    }));
    cases.push(case("la.lu_1d", || {
        sl::lu(&v(&[1.0, 2.0])).map_or_else(|e| fail(&e), |_| String::new())
    }));
    for mname in ["A", "M3", "K", "B4", "N1", "T", "SI"] {
        cases.push(case(format!("la.det_{mname}"), move || {
            sl::det(&named(mname)).map_or_else(|e| fail(&e), |d| lsg(d).py_repr())
        }));
        cases.push(case(format!("la.inv_{mname}"), move || {
            lar(sl::inv(&named(mname)))
        }));
    }
    for (mname, bname) in [
        ("A", "b2"),
        ("M3", "b3"),
        ("B4", "b4"),
        ("M3", "B23"),
        ("K", "b2"),
        ("A", "b3"),
    ] {
        for (suffix, kind, transposed) in [
            ("", AssumeA::General, false),
            ("_assume_asym", AssumeA::Symmetric, false),
            ("_assume_apos", AssumeA::PositiveDefinite, false),
            ("_transposedTrue", AssumeA::General, true),
            ("_assume_ageneral", AssumeA::General, false),
        ] {
            cases.push(case(
                format!("la.solve_{mname}_{bname}{suffix}"),
                move || {
                    lar(sl::solve(
                        &named(mname),
                        &named(bname),
                        kind,
                        transposed,
                        false,
                    ))
                },
            ));
        }
    }
    cases.push(case("la.solve_sym_SP", || {
        lar(sl::solve(
            &named("SP"),
            &named("b3"),
            AssumeA::Symmetric,
            false,
            false,
        ))
    }));
    cases.push(case("la.solve_pos_SP", || {
        lar(sl::solve(
            &named("SP"),
            &named("b3"),
            AssumeA::PositiveDefinite,
            false,
            false,
        ))
    }));
    cases.push(case("la.solve_pos_notpd", || {
        lar(sl::solve(
            &named("SI"),
            &named("b2"),
            AssumeA::PositiveDefinite,
            false,
            false,
        ))
    }));
    cases.push(case("la.solve_sym_SI", || {
        lar(sl::solve(
            &named("SI"),
            &named("b2"),
            AssumeA::Symmetric,
            false,
            false,
        ))
    }));
    for mname in ["U3", "L3"] {
        for bname in ["b3", "B23"] {
            for (suffix, trans, unit) in [
                ("", 0_u8, false),
                ("_trans1", 1, false),
                ("_unit_diagonalTrue", 0, true),
                ("_trans1_unit_diagonalTrue", 1, true),
            ] {
                for lower in [false, true] {
                    let lo = if lower { "True" } else { "False" };
                    cases.push(case(
                        format!("la.solve_triangular_{mname}_{bname}_{lo}{suffix}"),
                        move || {
                            lar(sl::solve_triangular(
                                &named(mname),
                                &named(bname),
                                trans,
                                lower,
                                unit,
                            ))
                        },
                    ));
                }
            }
        }
    }
    cases.push(case("la.solve_triangular_singular", || {
        lar(sl::solve_triangular(
            &m(&[&[1.0, 2.0], &[0.0, 0.0]]),
            &named("b2"),
            0,
            false,
            false,
        ))
    }));
    for mname in ["S", "SP", "SI", "A", "N1"] {
        for lower in [false, true] {
            let lo = if lower { "True" } else { "False" };
            cases.push(case(format!("la.cholesky_{mname}_{lo}"), move || {
                lar(sl::cholesky(&named(mname), lower))
            }));
            cases.push(case(format!("la.cho_factor_{mname}_{lo}"), move || {
                sl::cho_factor(&named(mname), lower).map_or_else(
                    |e| fail(&e),
                    |(c, low)| tup(&[la(&c), if low { "True".into() } else { "False".into() }]),
                )
            }));
        }
    }
    for lower in [false, true] {
        let lo = if lower { "True" } else { "False" };
        cases.push(case(format!("la.cho_solve_SP_{lo}"), move || {
            let f = sl::cho_factor(&named("SP"), lower).unwrap();
            lar(sl::cho_solve(&f, &named("b3")))
        }));
        cases.push(case(format!("la.cho_solve_S_mat_{lo}"), move || {
            let f = sl::cho_factor(&named("S"), lower).unwrap();
            lar(sl::cho_solve(&f, &m(&[&[1.0, 2.0], &[3.0, 4.0]])))
        }));
    }
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_basic, &all_cases());
}

/// The cases of this file (the other `la.` files check their own).
fn is_basic(name: &str) -> bool {
    if [
        "la.solve_sylvester",
        "la.solve_continuous",
        "la.solve_discrete",
        "la.solve_continuous_are",
        "la.solve_discrete_are",
        "la.solve_toeplitz",
        "la.solve_banded",
        "la.solveh_banded",
        "la.cho_solve_banded",
        "la.cholesky_banded",
        "la.solve_circulant",
    ]
    .iter()
    .any(|p| name.starts_with(p))
    {
        return false;
    }
    ["lu", "det", "inv", "solve", "cholesky", "cho"]
        .iter()
        .any(|f| {
            name.strip_prefix("la.")
                .and_then(|r| r.strip_prefix(f))
                .is_some_and(|rest| rest.starts_with('_'))
        })
}
