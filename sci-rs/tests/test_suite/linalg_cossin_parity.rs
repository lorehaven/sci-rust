//! `sci_rs::linalg::cossin` against `scipy.linalg.cossin`.

use num_rs::ndarray::NdArray;
use sci_rs::linalg as sl;

use super::golden::{Case, check_by};
use super::linalg_basic_parity::{la, lsg};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

/// The Householder reflector of `v`.
fn householder(v: &[f64]) -> NdArray<f64> {
    let n = v.len();
    let vv: f64 = v.iter().map(|x| x * x).sum();
    let data: Vec<f64> = (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            f64::from(u8::from(i == j)) - 2.0 * v[i] * v[j] / vv
        })
        .collect();
    NdArray::from_vec(data, &[n, n]).expect("reflector")
}

fn x6() -> NdArray<f64> {
    let a = householder(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).to_vec();
    let b = householder(&[2.0, -1.0, 0.0, 3.0, 1.0, -2.0]).to_vec();
    let mut out = vec![0.0; 36];
    for i in 0..6 {
        for j in 0..6 {
            out[i * 6 + j] = (0..6).map(|k| a[i * 6 + k] * b[k * 6 + j]).sum();
        }
    }
    NdArray::from_vec(out, &[6, 6]).expect("x")
}

fn qa() -> NdArray<f64> {
    NdArray::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 2.0, 1.0, 9.0, 0.5, 3.0, 1.0],
        &[4, 3],
    )
    .expect("a")
}

fn mat(v: &[f64], r: usize, c: usize) -> NdArray<f64> {
    NdArray::from_vec(v.to_vec(), &[r, c]).expect("m")
}

/// `[Q R, Q^T Q, shape Q, shape R, largest entry below the diagonal of R]`, as the Python side prints it.
fn invariants(f: sci_rs::Result<(NdArray<f64>, NdArray<f64>)>) -> String {
    let (q, r) = f.expect("qr update");
    let (m, k) = (q.shape()[0], q.shape()[1]);
    let (rk, n) = (r.shape()[0], r.shape()[1]);
    let (qd, rd) = (q.to_vec(), r.to_vec());
    let mut prod = vec![0.0; m * n];
    for i in 0..m {
        for l in 0..k {
            for j in 0..n {
                prod[i * n + j] += qd[i * k + l] * rd[l * n + j];
            }
        }
    }
    let mut gram = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            gram[i * k + j] = (0..m).map(|l| qd[l * k + i] * qd[l * k + j]).sum();
        }
    }
    let below = (0..rk)
        .flat_map(|i| (0..i.min(n)).map(move |j| (i, j)))
        .map(|(i, j)| rd[i * n + j].abs())
        .fold(0.0, f64::max);
    format!(
        "[{}, {}, [{m}, {k}], [{rk}, {n}], {}]",
        la(&mat(&prod, m, n)),
        la(&mat(&gram, k, k)),
        python_array::prelude::PyRepr::py_repr(&lsg(below))
    )
}

fn qr_cases(cases: &mut Vec<Case>) {
    use sl::{QrAxis, QrMode, QrSide};
    cases.push(case("la.qrx_multiply_right", || {
        let c = mat(&[1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 0.0, 2.0], 2, 4);
        let (cq, r, _) = sl::qr_multiply(&qa(), &c, QrSide::Right, false).expect("qm");
        format!("[[{}, {}]]", la(&cq), la(&r))
    }));
    cases.push(case("la.qrx_multiply_left", || {
        let c = mat(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2);
        let (cq, r, _) = sl::qr_multiply(&qa(), &c, QrSide::Left, false).expect("qm");
        format!("[[{}, {}]]", la(&cq), la(&r))
    }));
    cases.push(case("la.qrx_multiply_pivot", || {
        let c = mat(&[1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 0.0, 2.0], 2, 4);
        let (cq, r, p) = sl::qr_multiply(&qa(), &c, QrSide::Right, true).expect("qm");
        format!("[{}, {}, {:?}]", la(&cq), la(&r), p.expect("p"))
    }));
    cases.push(case("la.qrx_multiply_bad", || {
        let c = mat(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2);
        sl::qr_multiply(&qa(), &c, QrSide::Right, false)
            .map_or_else(|e| e.kind().name().to_string(), |_| "ok".into())
    }));
    for (name, mode) in [("full", QrMode::Full), ("economic", QrMode::Economic)] {
        cases.push(case(format!("la.qrx_update_{name}"), move || {
            let (q, r) = sl::qr(&qa(), mode).expect("qr");
            let q = q.expect("q");
            format!(
                "[{}, {}]",
                invariants(sl::qr_update(&q, &r, &[1.0; 4], &[1.0, 0.0, 2.0])),
                invariants(sl::qr_update(
                    &q,
                    &r,
                    &[0.5, -1.0, 2.0, 0.1],
                    &[-1.0, 2.0, 0.5]
                ))
            )
        }));
        cases.push(case(format!("la.qrx_insert_{name}"), move || {
            let (q, r) = sl::qr(&qa(), mode).expect("qr");
            let q = q.expect("q");
            let row = mat(&[1.0, 2.0, 3.0], 1, 3);
            let col = mat(&[1.0, 2.0, 3.0, 4.0], 4, 1);
            let two = mat(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 4, 2);
            let mut parts: Vec<String> = Vec::new();
            for k in [0, 1, 4] {
                parts.push(invariants(sl::qr_insert(&q, &r, &row, k, QrAxis::Row)));
            }
            for k in [0, 2, 3] {
                parts.push(invariants(sl::qr_insert(&q, &r, &col, k, QrAxis::Col)));
            }
            parts.push(invariants(sl::qr_insert(&q, &r, &two, 1, QrAxis::Col)));
            format!("[{}]", parts.join(", "))
        }));
        cases.push(case(format!("la.qrx_delete_{name}"), move || {
            let (q, r) = sl::qr(&qa(), mode).expect("qr");
            let q = q.expect("q");
            let mut parts: Vec<String> = Vec::new();
            for k in [0, 1, 3] {
                parts.push(invariants(sl::qr_delete(&q, &r, k, 1, QrAxis::Row)));
            }
            for k in [0, 1, 2] {
                parts.push(invariants(sl::qr_delete(&q, &r, k, 1, QrAxis::Col)));
            }
            parts.push(invariants(sl::qr_delete(&q, &r, 0, 2, QrAxis::Row)));
            parts.push(invariants(sl::qr_delete(&q, &r, 1, 2, QrAxis::Col)));
            format!("[{}]", parts.join(", "))
        }));
    }
}

fn id_matrix() -> NdArray<f64> {
    let mut d = Vec::new();
    for i in 0..8 {
        for j in 0..6 {
            let low: f64 = (0..3)
                .map(|l| {
                    (0.7 * f64::from(i + 1) * f64::from(l + 1)).cos()
                        * (0.3 * f64::from(j + 1) * f64::from(l + 2)).sin()
                })
                .sum();
            d.push(low + 1e-5 * (f64::from(i) * f64::from(j) + 1.3).sin());
        }
    }
    NdArray::from_vec(d, &[8, 6]).expect("a")
}

fn ints(v: &[usize]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn id_cases(cases: &mut Vec<Case>) {
    use li::EpsOrRank;
    use sl::interpolative as li;
    cases.push(case("la.interp_decomp", || {
        let mut parts: Vec<String> = Vec::new();
        for e in [1e-1, 1e-3, 1e-9] {
            let (k, idx, proj) = li::interp_decomp(&id_matrix(), EpsOrRank::Eps(e)).expect("id");
            parts.push(format!("[{k}, {}, {}]", ints(&idx), la(&proj)));
        }
        for k in [2, 3, 4, 6] {
            let (_, idx, proj) = li::interp_decomp(&id_matrix(), EpsOrRank::Rank(k)).expect("id");
            parts.push(format!("[{}, {}]", ints(&idx), la(&proj)));
        }
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("la.interp_reconstruct", || {
        let a = id_matrix();
        let (_, idx, proj) = li::interp_decomp(&a, EpsOrRank::Rank(3)).expect("id");
        let b = li::reconstruct_skel_matrix(&a, 3, &idx).expect("skel");
        format!(
            "[{}, {}, {}]",
            la(&b),
            la(&li::reconstruct_interp_matrix(&idx, &proj).expect("p")),
            la(&li::reconstruct_matrix_from_id(&b, &idx, &proj).expect("b p"))
        )
    }));
    cases.push(case("la.interp_svd", || {
        let check = |t: li::SvdTriple| {
            let (u, s, v) = t;
            let (m, k) = (u.shape()[0], u.shape()[1]);
            let n = v.shape()[0];
            let (ud, vd) = (u.to_vec(), v.to_vec());
            let mut prod = vec![0.0; m * n];
            for i in 0..m {
                for l in 0..k {
                    for j in 0..n {
                        prod[i * n + j] += ud[i * k + l] * s[l] * vd[j * k + l];
                    }
                }
            }
            let mut gram = vec![0.0; k * k];
            for i in 0..k {
                for j in 0..k {
                    gram[i * k + j] = (0..m).map(|l| ud[l * k + i] * ud[l * k + j]).sum();
                }
            }
            let sv = format!(
                "[{}]",
                s.iter()
                    .map(|v| python_array::prelude::PyRepr::py_repr(&lsg(*v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            format!(
                "[{sv}, {}, {}]",
                la(&mat(&prod, m, n)),
                la(&mat(&gram, k, k))
            )
        };
        let a = id_matrix();
        let (_, idx, proj) = li::interp_decomp(&a, EpsOrRank::Rank(3)).expect("id");
        let b = li::reconstruct_skel_matrix(&a, 3, &idx).expect("skel");
        format!(
            "[{}, {}, {}, {}]",
            check(li::id_to_svd(&b, &idx, &proj).expect("svd")),
            check(li::svd(&a, EpsOrRank::Rank(3)).expect("svd")),
            check(li::svd(&a, EpsOrRank::Eps(1e-3)).expect("svd")),
            check(li::svd(&a, EpsOrRank::Rank(5)).expect("svd"))
        )
    }));
    cases.push(case("la.interp_norm", || {
        let a = id_matrix();
        let b = mat(
            &a.to_vec()
                .iter()
                .map(|v| 0.9 * v + 0.01)
                .collect::<Vec<_>>(),
            8,
            6,
        );
        let left = mat(
            &a.to_vec()
                .chunks(6)
                .flat_map(|r| r[..2].to_vec())
                .collect::<Vec<_>>(),
            8,
            2,
        );
        let r = |v: f64| python_array::prelude::PyRepr::py_repr(&lsg(v));
        format!(
            "[{}, {}, {}]",
            r(li::estimate_spectral_norm(&a).expect("n")),
            r(li::estimate_spectral_norm_diff(&a, &b).expect("n")),
            r(li::estimate_spectral_norm(&left).expect("n"))
        )
    }));
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for (p, q) in [(3, 3), (2, 4), (4, 2), (1, 5), (5, 3), (3, 2)] {
        for swap in [false, true] {
            let tag = if swap { "sw" } else { "def" };
            cases.push(case(format!("la.cossin_{p}_{q}_{tag}"), move || {
                let (u, cs, vdh) = sl::cossin(&x6(), p, q, swap).expect("cossin");
                format!("({}, {}, {})", la(&u), la(&cs), la(&vdh))
            }));
        }
    }
    qr_cases(&mut cases);
    id_cases(&mut cases);
    cases.push(case("la.cwt", || {
        let a: Vec<f64> = (0..36).map(|i| f64::from(i) * 0.37 - 2.0).collect();
        let a = mat(&a, 12, 3);
        let parts: Vec<String> = [(4, 0), (5, 42), (3, 12345)]
            .iter()
            .map(|&(k, seed)| la(&sl::clarkson_woodruff_transform(&a, k, seed).expect("cwt")))
            .collect();
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("la.cossin_bad", || {
        sl::cossin(&x6(), 6, 2, false).map_or_else(|e| e.kind().name().to_string(), |_| "ok".into())
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(
        |n| {
            n.starts_with("la.cossin")
                || n.starts_with("la.qrx_multiply")
                || n.starts_with("la.qrx_update")
                || n.starts_with("la.qrx_insert")
                || n.starts_with("la.qrx_delete")
                || n == "la.cwt"
                || n.starts_with("la.interp")
        },
        &all_cases(),
    );
}
