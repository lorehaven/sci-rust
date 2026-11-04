//! `sci_rs::linalg::expm_frechet`, `expm_frechet_kronform` and `expm_cond` against `scipy.linalg`.

use sci_rs::linalg as sl;

use super::golden::{Case, check_by};
use super::linalg_basic_parity::{la, lsg};
use super::linalg_solvers_parity::more;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn fail(e: &sci_rs::NumError) -> String {
    e.kind().name().to_string()
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for (a, e) in [
        ("A", "S"),
        ("M3", "SP"),
        ("ROT", "A"),
        ("BIGM", "A"),
        ("DG", "SM"),
        ("N1", "N1"),
    ] {
        cases.push(case(format!("la.expm_frechet_{a}_{e}"), move || {
            sl::expm_frechet(&more(a), &more(e))
                .map_or_else(|x| fail(&x), |(x, f)| format!("({}, {})", la(&x), la(&f)))
        }));
    }
    cases.push(case("la.expm_frechet_shape", || {
        sl::expm_frechet(&more("A"), &more("M3")).map_or_else(|x| fail(&x), |_| String::new())
    }));
    for mname in ["A", "S", "M3", "ROT", "HALF", "SM", "N1", "DG"] {
        cases.push(case(
            format!("la.expm_frechet_kronform_{mname}"),
            move || sl::expm_frechet_kronform(&more(mname)).map_or_else(|x| fail(&x), |k| la(&k)),
        ));
        cases.push(case(format!("la.expm_cond_{mname}"), move || {
            sl::expm_cond(&more(mname)).map_or_else(
                |x| fail(&x),
                |k| python_array::prelude::PyRepr::py_repr(&lsg(k)),
            )
        }));
    }
    cases
}

#[test]
fn matches_scipy() {
    check_by(is_mine, &all_cases());
}

fn is_mine(name: &str) -> bool {
    ["expm_frechet", "expm_cond"].iter().any(|f| {
        name.strip_prefix("la.")
            .and_then(|r| r.strip_prefix(f))
            .is_some_and(|rest| rest.starts_with('_'))
    })
}
