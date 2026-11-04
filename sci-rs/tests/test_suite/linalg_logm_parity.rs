//! `sci_rs::linalg::logm` and `fractional_matrix_power` against `scipy.linalg`.

use sci_rs::linalg::{self as sl, MatrixValue};

use super::golden::{Case, check_by};
use super::linalg_basic_parity::la;
use super::linalg_solvers_parity::more;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn value(r: sci_rs::Result<MatrixValue>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |v| match v {
            MatrixValue::Real(r) => la(&r),
            MatrixValue::Complex(c) => {
                format!("({}, {})", la(&c.map(|z| z.re)), la(&c.map(|z| z.im)))
            }
        },
    )
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for mname in [
        "A", "S", "M3", "ROT", "DEF", "B4", "NEGD", "N1", "SM", "HALF", "BIGM", "DG", "SP", "NEG1",
    ] {
        cases.push(case(format!("la.logm_{mname}"), move || {
            value(sl::logm(&more(mname)))
        }));
    }
    cases.push(case("la.logm_upper", || {
        let t = num_rs::ndarray::NdArray::from_vec(
            vec![2.0, 1.0, 0.5, 0.0, 3.0, 1.0, 0.0, 0.0, 4.0],
            &[3, 3],
        )
        .unwrap();
        value(sl::logm(&t))
    }));
    cases.push(case("la.logm_singular", || value(sl::logm(&more("K")))));
    cases.push(case("la.logm_notsquare", || value(sl::logm(&more("T")))));
    for (label, p) in [
        ("0.5", 0.5),
        ("-0.5", -0.5),
        ("1.5", 1.5),
        ("0.25", 0.25),
        ("2", 2.0),
        ("-1", -1.0),
        ("0.3333333333333333", 1.0 / 3.0),
        ("-2.5", -2.5),
    ] {
        for mname in ["A", "S", "M3", "ROT", "DEF", "SM", "NEGD", "B4"] {
            cases.push(case(
                format!("la.fractional_matrix_power_{label}_{mname}"),
                move || value(sl::fractional_matrix_power(&more(mname), p)),
            ));
        }
    }
    cases.push(case("la.fractional_matrix_power_singular", || {
        value(sl::fractional_matrix_power(&more("K"), 0.5))
    }));
    cases.push(case("la.fractional_matrix_power_singular_neg", || {
        value(sl::fractional_matrix_power(&more("K"), -0.5))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    ["logm", "fractional_matrix_power"].iter().any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.starts_with('_'))
    })
}
