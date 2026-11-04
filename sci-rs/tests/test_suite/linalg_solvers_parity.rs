//! `sci_rs::linalg`'s Schur-based matrix functions and matrix equations against `scipy.linalg`.

use num_core::Complex;
use num_rs::ndarray::NdArray;
use sci_rs::linalg::{self as sl, LyapunovMethod, MatrixValue};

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
    format!("({})", items.join(", "))
}

fn lar(r: sci_rs::Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| fail(&e), |a| la(&a))
}

fn m(rows: &[&[f64]]) -> NdArray<f64> {
    NdArray::from_vec(
        rows.iter().flat_map(|r| r.to_vec()).collect(),
        &[rows.len(), rows[0].len()],
    )
    .unwrap()
}

pub fn more(name: &str) -> NdArray<f64> {
    match name {
        "NEGD" => m(&[&[-1.0, 0.0], &[0.0, -4.0]]),
        "NEG1" => m(&[&[-9.0]]),
        "LY" => m(&[&[-3.0, -2.0, 0.0], &[-1.0, -1.0, 3.0], &[3.0, -5.0, -1.0]]),
        "LYB" => m(&[&[1.0]]),
        "LYQ" => m(&[&[1.0], &[2.0], &[3.0]]),
        "AS" => m(&[&[-1.0, 2.0], &[0.0, -3.0]]),
        "QS" => m(&[&[1.0, 0.5], &[0.5, 2.0]]),
        "AD" => m(&[&[0.2, 0.5], &[-0.3, 0.4]]),
        "AD3" => m(&[&[0.1, 0.2, 0.0], &[0.3, 0.1, 0.1], &[0.0, 0.2, 0.3]]),
        "I2" => m(&[&[1.0, 0.0], &[0.0, 1.0]]),
        "I3" => m(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0]]),
        other => extra(other),
    }
}

fn value(v: MatrixValue) -> String {
    match v {
        MatrixValue::Real(r) => la(&r),
        MatrixValue::Complex(c) => tup(&[la(&c.map(|z| z.re)), la(&c.map(|z| z.im))]),
    }
}

fn csin(z: Complex<f64>) -> Complex<f64> {
    let (iz, miz) = (Complex::new(-z.im, z.re), Complex::new(z.im, -z.re));
    (iz.exp() - miz.exp()) / Complex::new(0.0, 2.0)
}

fn ccos(z: Complex<f64>) -> Complex<f64> {
    let (iz, miz) = (Complex::new(-z.im, z.re), Complex::new(z.im, -z.re));
    (iz.exp() + miz.exp()) * 0.5
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for mname in [
        "A", "S", "ROT", "M3", "K", "DEF", "DG", "NEGD", "B4", "SM", "N1", "NEG1", "R3",
    ] {
        cases.push(case(format!("la.sqrtm_{mname}"), move || {
            sl::sqrtm(&more(mname)).map_or_else(|e| fail(&e), value)
        }));
    }
    type F = fn(Complex<f64>) -> Complex<f64>;
    let funcs: [(&str, F); 5] = [
        ("np.exp", |z| z.exp()),
        ("np.sin", csin),
        ("np.cos", ccos),
        ("lambda_x_xpp2", |z| z * z),
        ("np.sqrt", |z| z.sqrt()),
    ];
    for (label, f) in funcs {
        for mname in ["A", "SM", "ROT", "M3", "DEF", "S"] {
            cases.push(case(format!("la.funm_{label}_{mname}"), move || {
                sl::funm(&more(mname), f).map_or_else(|e| fail(&e), |(v, _)| value(v))
            }));
        }
    }
    for mname in ["A", "S", "M3", "DG", "SM", "ROT", "B4"] {
        cases.push(case(format!("la.signm_{mname}"), move || {
            lar(sl::signm(&more(mname)))
        }));
    }
    cases.push(case("la.solve_sylvester", || {
        lar(sl::solve_sylvester(&more("LY"), &more("LYB"), &more("LYQ")))
    }));
    cases.push(case("la.solve_sylvester_2", || {
        lar(sl::solve_sylvester(&more("AS"), &named("A"), &more("QS")))
    }));
    cases.push(case("la.solve_sylvester_shape", || {
        lar(sl::solve_sylvester(&more("AS"), &named("A"), &more("LYQ")))
    }));
    for (a, q) in [
        ("AS", "QS"),
        ("LY", "I3"),
        ("A", "S"),
        ("M3", "SP"),
        ("ROT", "S"),
    ] {
        cases.push(case(
            format!("la.solve_continuous_lyapunov_{a}"),
            move || lar(sl::solve_continuous_lyapunov(&more(a), &more(q))),
        ));
    }
    cases.push(case("la.solve_continuous_lyapunov_shape", || {
        lar(sl::solve_continuous_lyapunov(&more("A"), &more("M3")))
    }));
    for (a, q, qlabel) in [
        ("AD", "S", "S"),
        ("AD3", "SP", "SP"),
        ("AD", "I2", "npeye2"),
    ] {
        for (label, method) in [
            ("None", LyapunovMethod::Auto),
            ("direct", LyapunovMethod::Direct),
            ("bilinear", LyapunovMethod::Bilinear),
        ] {
            cases.push(case(
                format!("la.solve_discrete_lyapunov_{a}_{qlabel}_{label}"),
                move || lar(sl::solve_discrete_lyapunov(&more(a), &more(q), method)),
            ));
        }
    }
    cases.push(case("la.solve_discrete_lyapunov_bad_method", || {
        LyapunovMethod::parse("x").map_or_else(|e| fail(&e), |_| String::new())
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    if name.starts_with("la.solve_continuous_are") || name.starts_with("la.solve_discrete_are") {
        return false;
    }
    [
        "sqrtm",
        "funm",
        "signm",
        "solve_sylvester",
        "solve_continuous_lyapunov",
        "solve_discrete_lyapunov",
    ]
    .iter()
    .any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.starts_with('_') || rest.is_empty())
    })
}
