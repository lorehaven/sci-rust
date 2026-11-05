//! `sci_rs::linalg::cossin` against `scipy.linalg.cossin`.

use num_rs::ndarray::NdArray;
use sci_rs::linalg as sl;

use super::golden::{Case, check_by};
use super::linalg_basic_parity::la;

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
    cases.push(case("la.cossin_bad", || {
        sl::cossin(&x6(), 6, 2, false).map_or_else(|e| e.kind().name().to_string(), |_| "ok".into())
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("la.cossin"), &all_cases());
}
