//! `sci_rs::linalg`'s decompositions against `scipy.linalg`, to ten significant digits.

use num_core::Complex;
use num_rs::linalg::NormOrd;
use num_rs::ndarray::NdArray;
use sci_rs::Result;
use sci_rs::linalg::{self as sl, QrMode};

use super::golden::{Case, check_by};
use super::linalg_basic_parity::{la, lsg, named};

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

fn lar(r: Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| fail(&e), |a| la(&a))
}

fn lac(a: &NdArray<Complex<f64>>) -> String {
    tup(&[la(&a.map(|z| z.re)), la(&a.map(|z| z.im))])
}

fn extra(name: &str) -> NdArray<f64> {
    let m = |rows: &[&[f64]]| {
        NdArray::from_vec(
            rows.iter().flat_map(|r| r.to_vec()).collect(),
            &[rows.len(), rows[0].len()],
        )
        .unwrap()
    };
    match name {
        "R3" => m(&[&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0], &[1.0, 0.0, 1.0]]),
        "ROT" => m(&[&[0.0, -1.0], &[1.0, 0.0]]),
        "DEF" => m(&[&[2.0, 1.0, 0.0], &[0.0, 2.0, 1.0], &[0.0, 0.0, 2.0]]),
        other => named(other),
    }
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for m in ["A", "M3", "T", "W", "B4", "K"] {
        cases.push(case(format!("la.svd_{m}"), move || {
            sl::svd(&extra(m), true, true).map_or_else(
                |e| fail(&e),
                |r| tup(&[la(&r.u.unwrap()), la(&r.s), la(&r.vh.unwrap())]),
            )
        }));
        cases.push(case(format!("la.svd_econ_{m}"), move || {
            sl::svd(&extra(m), false, true).map_or_else(
                |e| fail(&e),
                |r| tup(&[la(&r.u.unwrap()), la(&r.s), la(&r.vh.unwrap())]),
            )
        }));
        cases.push(case(format!("la.svd_novec_{m}"), move || {
            sl::svd(&extra(m), true, false).map_or_else(|e| fail(&e), |r| la(&r.s))
        }));
    }
    for m in ["A", "M3", "T", "W", "B4", "K", "R3", "DEF"] {
        cases.push(case(format!("la.svdvals_{m}"), move || {
            lar(sl::svdvals(&extra(m)))
        }));
        cases.push(case(format!("la.orth_{m}"), move || {
            lar(sl::orth(&extra(m), None))
        }));
        cases.push(case(format!("la.null_space_{m}"), move || {
            lar(sl::null_space(&extra(m), None))
        }));
        cases.push(case(format!("la.pinv_{m}"), move || {
            sl::pinv(&extra(m), None, None)
                .map_or_else(|e| fail(&e), |(p, rank)| tup(&[la(&p), rank.to_string()]))
        }));
    }
    cases.push(case("la.pinv_atol", || {
        sl::pinv(&extra("K"), Some(1e-3), Some(0.5))
            .map_or_else(|e| fail(&e), |(p, rank)| tup(&[la(&p), rank.to_string()]))
    }));
    cases.push(case("la.orth_rcond", || {
        lar(sl::orth(&extra("B4"), Some(0.3)))
    }));
    cases.push(case("la.null_space_rcond", || {
        lar(sl::null_space(&extra("B4"), Some(0.3)))
    }));
    for (m, p, q) in [(3_usize, 3_usize, 3_usize), (2, 4, 4), (4, 2, 4), (3, 3, 2)] {
        cases.push(case(format!("la.diagsvd_{m}x{p}_{q}"), move || {
            let s = NdArray::from_values([3.0, 2.0, 1.0][..m.min(p)].to_vec());
            lar(sl::diagsvd(&s, m, p))
        }));
    }
    for (a, b) in [
        ("T", "b3"),
        ("W", "b2"),
        ("A", "b2"),
        ("M3", "B23"),
        ("K", "b2"),
        ("T", "B23"),
        ("B4", "b4"),
    ] {
        cases.push(case(format!("la.lstsq_{a}_{b}"), move || {
            lstsq_repr(sl::lstsq(&extra(a), &extra(b), None), &extra(b))
        }));
    }
    cases.push(case("la.lstsq_cond", || {
        lstsq_repr(
            sl::lstsq(&extra("K"), &extra("b2"), Some(1e-3)),
            &extra("b2"),
        )
    }));
    cases.push(case("la.lstsq_shape", || {
        lstsq_repr(sl::lstsq(&extra("T"), &extra("b2"), None), &extra("b2"))
    }));
    for m in ["A", "M3", "ROT", "B4", "DEF", "K", "N1"] {
        cases.push(case(format!("la.eig_{m}"), move || {
            sl::eig(&extra(m))
                .map_or_else(|e| fail(&e), |r| tup(&[lac(&r.values), lac(&r.vectors)]))
        }));
        cases.push(case(format!("la.eigvals_{m}"), move || {
            sl::eigvals(&extra(m)).map_or_else(|e| fail(&e), |w| lac(&w))
        }));
    }
    cases.push(case("la.eig_notsquare", || {
        sl::eig(&extra("T")).map_or_else(|e| fail(&e), |_| String::new())
    }));
    for m in ["S", "SP", "SI", "A", "B4", "N1"] {
        for lower in [true, false] {
            let lo = if lower { "True" } else { "False" };
            cases.push(case(format!("la.eigh_{m}_{lo}"), move || {
                sl::eigh(&extra(m), lower)
                    .map_or_else(|e| fail(&e), |(w, v)| tup(&[la(&w), la(&v)]))
            }));
            cases.push(case(format!("la.eigvalsh_{m}_{lo}"), move || {
                lar(sl::eigvalsh(&extra(m), lower))
            }));
        }
    }
    for m in ["A", "M3", "T", "W", "B4", "K"] {
        for (label, mode) in [
            ("full", QrMode::Full),
            ("economic", QrMode::Economic),
            ("r", QrMode::R),
        ] {
            cases.push(case(format!("la.qr_{m}_{label}"), move || {
                sl::qr(&extra(m), mode).map_or_else(
                    |e| fail(&e),
                    |(q, r)| match q {
                        Some(q) => tup(&[la(&q), la(&r)]),
                        None => tup(&[la(&r)]),
                    },
                )
            }));
        }
    }
    let orders: [(&str, Option<NormOrd>); 9] = [
        ("None", None),
        ("'fro'", Some(NormOrd::Fro)),
        ("'nuc'", Some(NormOrd::Nuc)),
        ("1", Some(NormOrd::P(1.0))),
        ("-1", Some(NormOrd::P(-1.0))),
        ("2", Some(NormOrd::P(2.0))),
        ("-2", Some(NormOrd::P(-2.0))),
        ("np.inf", Some(NormOrd::Inf)),
        ("-np.inf", Some(NormOrd::NegInf)),
    ];
    for (label, ord) in orders {
        for m in ["A", "T", "B4"] {
            cases.push(case(format!("la.norm_{m}_{label}"), move || {
                lar(sl::norm(&extra(m), ord))
            }));
        }
    }
    cases.push(case("la.norm_vec", || lar(sl::norm(&extra("b3"), None))));
    cases.push(case("la.norm_vec_1", || {
        lar(sl::norm(&extra("b3"), Some(NormOrd::P(1.0))))
    }));
    cases.push(case("la.norm_vec_inf", || {
        lar(sl::norm(&extra("b3"), Some(NormOrd::Inf)))
    }));
    cases
}

/// `(x, residues, rank, s)`; the residues are a float for a vector `b` and an array for a matrix, `[]` if there are none.
fn lstsq_repr(r: Result<sl::Lstsq>, b: &NdArray<f64>) -> String {
    r.map_or_else(
        |e| fail(&e),
        |l| {
            let res = l.residuals.to_vec();
            let res = if res.is_empty() {
                "[]".to_string()
            } else if b.ndim() == 1 {
                python_array::prelude::PyRepr::py_repr(&lsg(res[0]))
            } else {
                la(&l.residuals)
            };
            tup(&[
                la(&l.solution),
                res,
                l.rank.to_string(),
                la(&l.singular_values),
            ])
        },
    )
}

#[test]
fn matches_scipy() {
    check_by(is_decomp, &all_cases());
}

/// The cases of this file (the other `la.` files check their own).
fn is_decomp(name: &str) -> bool {
    if name.contains("banded") || name.contains("tridiagonal") {
        return false;
    }
    [
        "svd",
        "svdvals",
        "orth",
        "null_space",
        "pinv",
        "diagsvd",
        "lstsq",
        "eig",
        "eigvals",
        "eigh",
        "eigvalsh",
        "qr",
        "norm",
    ]
    .iter()
    .any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.starts_with('_'))
    })
}
