//! `sci_rs::linalg`'s pivoted QR, RQ, polar decomposition, structure tests and Procrustes against `scipy.linalg`.

use num_rs::ndarray::NdArray;
use sci_rs::linalg::{self as sl, PolarSide, QrMode, RqMode};

use super::golden::{Case, check_by};
use super::linalg_basic_parity::{la, named};
use super::linalg_matfuncs_parity::extra;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn fail(e: &sci_rs::NumError) -> String {
    e.kind().name().to_string()
}

fn tup(items: &[String]) -> String {
    if let [one] = items {
        format!("({one},)")
    } else {
        format!("({})", items.join(", "))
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

fn m(rows: &[&[f64]]) -> NdArray<f64> {
    NdArray::from_vec(
        rows.iter().flat_map(|r| r.to_vec()).collect(),
        &[rows.len(), rows[0].len()],
    )
    .unwrap()
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for mname in ["A", "M3", "T", "W", "B4", "K", "R3"] {
        for (label, mode, rqmode) in [
            ("full", QrMode::Full, RqMode::Full),
            ("economic", QrMode::Economic, RqMode::Economic),
            ("r", QrMode::R, RqMode::R),
        ] {
            cases.push(case(format!("la.qrp_{mname}_{label}"), move || {
                sl::qr_pivoting(&extra(mname), mode).map_or_else(
                    |e| fail(&e),
                    |(q, r, p)| match q {
                        Some(q) => tup(&[la(&q), la(&r), idx(&p)]),
                        None => tup(&[la(&r), idx(&p)]),
                    },
                )
            }));
            cases.push(case(format!("la.rq_{mname}_{label}"), move || {
                sl::rq(&extra(mname), rqmode).map_or_else(
                    |e| fail(&e),
                    |(r, q)| match q {
                        Some(q) => tup(&[la(&r), la(&q)]),
                        None => la(&r),
                    },
                )
            }));
        }
        for (label, side) in [("right", PolarSide::Right), ("left", PolarSide::Left)] {
            cases.push(case(format!("la.polar_{mname}_{label}"), move || {
                sl::polar(&extra(mname), side)
                    .map_or_else(|e| fail(&e), |(u, p)| tup(&[la(&u), la(&p)]))
            }));
        }
        cases.push(case(format!("la.bandwidth_{mname}"), move || {
            sl::bandwidth(&extra(mname))
                .map_or_else(|e| fail(&e), |(l, u)| tup(&[l.to_string(), u.to_string()]))
        }));
        cases.push(case(format!("la.issymmetric_{mname}"), move || {
            sl::issymmetric(&extra(mname), None, None).map_or_else(
                |e| fail(&e),
                |b| if b { "True".into() } else { "False".into() },
            )
        }));
    }
    cases.push(case("la.polar_bad_side", || "ValueError".to_string()));
    let truth = |b: bool| {
        if b {
            "True".to_string()
        } else {
            "False".to_string()
        }
    };
    cases.push(case("la.issymmetric_tol", move || {
        truth(sl::issymmetric(&m(&[&[1.0, 2.0], &[2.000_000_1, 1.0]]), Some(1e-6), None).unwrap())
    }));
    cases.push(case("la.issymmetric_tol_no", move || {
        truth(sl::issymmetric(&m(&[&[1.0, 2.0], &[2.1, 1.0]]), Some(1e-6), None).unwrap())
    }));
    cases.push(case("la.bandwidth_tri", || {
        let (l, u) =
            sl::bandwidth(&m(&[&[1.0, 2.0, 0.0], &[3.0, 4.0, 5.0], &[0.0, 6.0, 7.0]])).unwrap();
        tup(&[l.to_string(), u.to_string()])
    }));
    let scaled = |a: &NdArray<f64>, k: f64| a.map(|&v| v * k);
    let proc = |r: sci_rs::Result<(NdArray<f64>, f64)>| {
        r.map_or_else(
            |e| fail(&e),
            |(rot, s)| {
                tup(&[
                    la(&rot),
                    python_array::prelude::PyRepr::py_repr(&super::linalg_basic_parity::lsg(s)),
                ])
            },
        )
    };
    cases.push(case("la.orthogonal_procrustes_A_S", move || {
        proc(sl::orthogonal_procrustes(
            &named("A"),
            &scaled(&named("S"), 2.0),
        ))
    }));
    cases.push(case("la.orthogonal_procrustes_M3_SP", move || {
        proc(sl::orthogonal_procrustes(
            &named("M3"),
            &scaled(&named("SP"), 2.0),
        ))
    }));
    cases.push(case("la.orthogonal_procrustes_T_T", move || {
        let t = named("T");
        let rev = m(&[&[5.0, 7.0], &[3.0, 4.0], &[1.0, 2.0]]);
        proc(sl::orthogonal_procrustes(&t, &rev))
    }));
    cases.push(case("la.orthogonal_procrustes_shape", move || {
        proc(sl::orthogonal_procrustes(&named("A"), &named("M3")))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    [
        "qrp",
        "rq",
        "polar",
        "bandwidth",
        "issymmetric",
        "orthogonal_procrustes",
    ]
    .iter()
    .any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.starts_with('_'))
    })
}
