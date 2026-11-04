//! `sci_rs::linalg`'s matrix functions, Schur and Hessenberg forms against `scipy.linalg`, to ten significant digits.

use num_core::Complex;
use num_rs::ndarray::NdArray;
use sci_rs::Result;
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

fn lar(r: Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| fail(&e), |a| la(&a))
}

fn lac(a: &NdArray<Complex<f64>>) -> String {
    tup(&[la(&a.map(|z| z.re)), la(&a.map(|z| z.im))])
}

fn m(rows: &[&[f64]]) -> NdArray<f64> {
    NdArray::from_vec(
        rows.iter().flat_map(|r| r.to_vec()).collect(),
        &[rows.len(), rows[0].len()],
    )
    .unwrap()
}

pub fn extra(name: &str) -> NdArray<f64> {
    match name {
        "R3" => m(&[&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0], &[1.0, 0.0, 1.0]]),
        "ROT" => m(&[&[0.0, -1.0], &[1.0, 0.0]]),
        "DEF" => m(&[&[2.0, 1.0, 0.0], &[0.0, 2.0, 1.0], &[0.0, 0.0, 2.0]]),
        "HALF" => m(&[&[0.1, 0.2], &[0.0, 0.1]]),
        "BIGM" => m(&[&[10.0, 20.0], &[30.0, 40.0]]),
        "NIL" => m(&[&[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0], &[0.0, 0.0, 0.0]]),
        "DG" => m(&[&[1.0, 0.0, 0.0], &[0.0, -2.0, 0.0], &[0.0, 0.0, 0.5]]),
        "SM" => m(&[&[0.3, 0.1, 0.0], &[0.1, 0.2, 0.1], &[0.0, 0.1, 0.4]]),
        other => named(other),
    }
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for mname in [
        "A", "M3", "ROT", "B4", "DEF", "K", "N1", "HALF", "BIGM", "NIL", "DG", "SM", "S", "SP",
    ] {
        cases.push(case(format!("la.expm_{mname}"), move || {
            lar(sl::expm(&extra(mname)))
        }));
    }
    type MatFn = fn(&NdArray<f64>) -> Result<NdArray<f64>>;
    let functions: [(&str, MatFn); 6] = [
        ("cosm", sl::cosm),
        ("sinm", sl::sinm),
        ("tanm", sl::tanm),
        ("coshm", sl::coshm),
        ("sinhm", sl::sinhm),
        ("tanhm", sl::tanhm),
    ];
    for (label, f) in functions {
        for mname in ["A", "SM", "HALF", "DG", "ROT", "N1"] {
            cases.push(case(format!("la.{label}_{mname}"), move || {
                lar(f(&extra(mname)))
            }));
        }
    }
    cases.push(case("la.expm_notsquare", || lar(sl::expm(&extra("T")))));
    for mname in ["A", "M3", "ROT", "B4", "DEF", "S", "N1", "SP"] {
        cases.push(case(format!("la.schur_{mname}"), move || {
            sl::schur(&extra(mname)).map_or_else(|e| fail(&e), |(t, z)| tup(&[la(&t), la(&z)]))
        }));
        cases.push(case(format!("la.rsf2csf_{mname}"), move || {
            let (t, z) = sl::schur(&extra(mname)).unwrap();
            sl::rsf2csf(&t, &z).map_or_else(|e| fail(&e), |(t, z)| tup(&[lac(&t), lac(&z)]))
        }));
        cases.push(case(format!("la.hessenberg_{mname}"), move || {
            sl::hessenberg(&extra(mname), true)
                .map_or_else(|e| fail(&e), |(h, q)| tup(&[la(&h), la(&q.unwrap())]))
        }));
        cases.push(case(format!("la.hessenberg_noq_{mname}"), move || {
            sl::hessenberg(&extra(mname), false).map_or_else(|e| fail(&e), |(h, _)| la(&h))
        }));
    }
    cases.push(case("la.khatri_rao", || {
        lar(sl::khatri_rao(
            &m(&[&[1.0, 2.0], &[3.0, 4.0]]),
            &m(&[&[5.0, 6.0], &[7.0, 8.0], &[9.0, 1.0]]),
        ))
    }));
    cases.push(case("la.khatri_rao_cols", || {
        lar(sl::khatri_rao(
            &m(&[&[1.0, 1.0], &[1.0, 1.0]]),
            &m(&[&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0]]),
        ))
    }));
    cases.push(case("la.khatri_rao_1d", || {
        lar(sl::khatri_rao(
            &NdArray::from_values(vec![1.0, 1.0]),
            &m(&[&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0]]),
        ))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    if name.starts_with("la.expm_frechet") || name.starts_with("la.expm_cond") {
        return false;
    }
    [
        "expm",
        "cosm",
        "sinm",
        "tanm",
        "coshm",
        "sinhm",
        "tanhm",
        "schur",
        "rsf2csf",
        "hessenberg",
        "khatri_rao",
    ]
    .iter()
    .any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
    })
}
