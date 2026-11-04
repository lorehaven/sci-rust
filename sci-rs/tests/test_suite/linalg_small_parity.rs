//! `sci_rs::linalg`'s `pinvh`, `ishermitian` and `cdf2rdf` against `scipy.linalg`.

use num_rs::ndarray::NdArray;
use sci_rs::linalg as sl;

use super::golden::{Case, check_by};
use super::linalg_basic_parity::la;
use super::linalg_matfuncs_parity::extra;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn fail(e: &sci_rs::NumError) -> String {
    e.kind().name().to_string()
}

fn tup(items: &[String]) -> String {
    format!("({})", items.join(", "))
}

fn truth(b: bool) -> String {
    if b {
        "True".to_string()
    } else {
        "False".to_string()
    }
}

fn mat(name: &str) -> NdArray<f64> {
    match name {
        "ID" => {
            NdArray::from_vec(vec![1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 3.0], &[3, 3]).unwrap()
        }
        other => extra(other),
    }
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for mname in ["S", "SP", "K", "A", "N1", "ID", "R3"] {
        for (lower, lo) in [(true, "True"), (false, "False")] {
            cases.push(case(format!("la.pinvh_{mname}_{lo}"), move || {
                let a = mat(mname);
                let s2 = if mname == "A" || mname == "R3" {
                    a.zip_with(&a.t().copy(), |&x, &y| (x + y) / 2.0).unwrap()
                } else {
                    a
                };
                sl::pinvh(&s2, None, None, lower)
                    .map_or_else(|e| fail(&e), |(b, rank)| tup(&[la(&b), rank.to_string()]))
            }));
        }
        cases.push(case(format!("la.ishermitian_{mname}"), move || {
            sl::ishermitian(&mat(mname), None, None).map_or_else(|e| fail(&e), truth)
        }));
    }
    cases.push(case("la.pinvh_tol", || {
        sl::pinvh(&mat("K"), Some(1e-3), Some(0.5), true)
            .map_or_else(|e| fail(&e), |(b, rank)| tup(&[la(&b), rank.to_string()]))
    }));
    cases.push(case("la.pinvh_negtol", || {
        sl::pinvh(&mat("S"), Some(-1.0), None, true).map_or_else(|e| fail(&e), |_| String::new())
    }));
    for mname in ["A", "M3", "ROT", "B4", "DG"] {
        cases.push(case(format!("la.cdf2rdf_{mname}"), move || {
            let e = num_rs::linalg::eig(&mat(mname)).unwrap();
            sl::cdf2rdf(&e.values, &e.vectors)
                .map_or_else(|x| fail(&x), |(wr, vr)| tup(&[la(&wr), la(&vr)]))
        }));
    }
    cases.push(case("la.cdf2rdf_odd", || {
        use num_core::Complex;
        let w = NdArray::from_values(vec![
            Complex::new(0.0, 1.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        ]);
        let v = NdArray::from_vec(
            (0..9)
                .map(|i| {
                    if i % 4 == 0 {
                        Complex::new(1.0, 0.0)
                    } else {
                        Complex::new(0.0, 0.0)
                    }
                })
                .collect(),
            &[3, 3],
        )
        .unwrap();
        sl::cdf2rdf(&w, &v).map_or_else(|x| fail(&x), |_| String::new())
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    ["pinvh", "ishermitian", "cdf2rdf"].iter().any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.starts_with('_'))
    })
}
