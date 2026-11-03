//! `polyprint` against NumPy: the cases of `tests/golden/cases/polyprint.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::polynomial::{Kind, Series, set_default_printstyle};
use num_rs::prelude::*;
use python_array::prelude::PyRepr;

pub type Case = (&'static str, Box<dyn Fn() -> String>);

/// `tolist()` of an array, as Python prints it.
fn rep<T: PyRepr + Clone>(a: &NdArray<T>) -> String {
    fn level<T: PyRepr>(shape: &[usize], data: &[T], at: &mut usize) -> String {
        match shape {
            [] => {
                *at += 1;
                data[*at - 1].py_repr()
            }
            [n, rest @ ..] => {
                let items: Vec<String> = (0..*n).map(|_| level(rest, data, at)).collect();
                format!("[{}]", items.join(", "))
            }
        }
    }
    level(a.shape(), &a.to_vec(), &mut 0)
}

fn arr<T: PyRepr + Clone>(r: Result<NdArray<T>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
}

fn name<T>(r: Result<T>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |_| "no error".into())
}

fn f(items: &[f64]) -> NdArray<f64> {
    NdArray::from_values(items.to_vec())
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "polyprint_Polynomial_unicode",
            Box::new(|| {
                set_default_printstyle("unicode").unwrap();
                Series::new(
                    Kind::Polynomial,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Polynomial_ascii",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(
                    Kind::Polynomial,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Polynomial_domain",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::with(
                    Kind::Polynomial,
                    &[1.0, 2.0, 3.0],
                    [0.0, 2.0],
                    Kind::Polynomial.window(),
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Polynomial_repr",
            Box::new(|| {
                Series::with(
                    Kind::Polynomial,
                    &[1.0, 2.0, 3.5],
                    [0.0, 2.0],
                    Kind::Polynomial.window(),
                )
                .unwrap()
                .repr()
                .py_repr()
            }),
        ),
        (
            "polyprint_Chebyshev_unicode",
            Box::new(|| {
                set_default_printstyle("unicode").unwrap();
                Series::new(
                    Kind::Chebyshev,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Chebyshev_ascii",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(
                    Kind::Chebyshev,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Chebyshev_domain",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::with(
                    Kind::Chebyshev,
                    &[1.0, 2.0, 3.0],
                    [0.0, 2.0],
                    Kind::Chebyshev.window(),
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Chebyshev_repr",
            Box::new(|| {
                Series::with(
                    Kind::Chebyshev,
                    &[1.0, 2.0, 3.5],
                    [0.0, 2.0],
                    Kind::Chebyshev.window(),
                )
                .unwrap()
                .repr()
                .py_repr()
            }),
        ),
        (
            "polyprint_Legendre_unicode",
            Box::new(|| {
                set_default_printstyle("unicode").unwrap();
                Series::new(
                    Kind::Legendre,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Legendre_ascii",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(
                    Kind::Legendre,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Legendre_domain",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::with(
                    Kind::Legendre,
                    &[1.0, 2.0, 3.0],
                    [0.0, 2.0],
                    Kind::Legendre.window(),
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Legendre_repr",
            Box::new(|| {
                Series::with(
                    Kind::Legendre,
                    &[1.0, 2.0, 3.5],
                    [0.0, 2.0],
                    Kind::Legendre.window(),
                )
                .unwrap()
                .repr()
                .py_repr()
            }),
        ),
        (
            "polyprint_Laguerre_unicode",
            Box::new(|| {
                set_default_printstyle("unicode").unwrap();
                Series::new(
                    Kind::Laguerre,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Laguerre_ascii",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(
                    Kind::Laguerre,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Laguerre_domain",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::with(
                    Kind::Laguerre,
                    &[1.0, 2.0, 3.0],
                    [0.0, 2.0],
                    Kind::Laguerre.window(),
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Laguerre_repr",
            Box::new(|| {
                Series::with(
                    Kind::Laguerre,
                    &[1.0, 2.0, 3.5],
                    [0.0, 2.0],
                    Kind::Laguerre.window(),
                )
                .unwrap()
                .repr()
                .py_repr()
            }),
        ),
        (
            "polyprint_Hermite_unicode",
            Box::new(|| {
                set_default_printstyle("unicode").unwrap();
                Series::new(
                    Kind::Hermite,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Hermite_ascii",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(
                    Kind::Hermite,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Hermite_domain",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::with(
                    Kind::Hermite,
                    &[1.0, 2.0, 3.0],
                    [0.0, 2.0],
                    Kind::Hermite.window(),
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_Hermite_repr",
            Box::new(|| {
                Series::with(
                    Kind::Hermite,
                    &[1.0, 2.0, 3.5],
                    [0.0, 2.0],
                    Kind::Hermite.window(),
                )
                .unwrap()
                .repr()
                .py_repr()
            }),
        ),
        (
            "polyprint_HermiteE_unicode",
            Box::new(|| {
                set_default_printstyle("unicode").unwrap();
                Series::new(
                    Kind::HermiteE,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_HermiteE_ascii",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(
                    Kind::HermiteE,
                    &[1.0, -2.5, 0.0, 3.25, 1e-5, 12345678.9, 1e9],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_HermiteE_domain",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::with(
                    Kind::HermiteE,
                    &[1.0, 2.0, 3.0],
                    [0.0, 2.0],
                    Kind::HermiteE.window(),
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_HermiteE_repr",
            Box::new(|| {
                Series::with(
                    Kind::HermiteE,
                    &[1.0, 2.0, 3.5],
                    [0.0, 2.0],
                    Kind::HermiteE.window(),
                )
                .unwrap()
                .repr()
                .py_repr()
            }),
        ),
        (
            "polyprint_symbol",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(Kind::Polynomial, &[1.0, 2.0, 3.0])
                    .unwrap()
                    .with_symbol("t")
                    .to_string()
                    .py_repr()
            }),
        ),
        (
            "polyprint_long_wraps",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(
                    Kind::Polynomial,
                    &(1..20).map(f64::from).collect::<Vec<_>>(),
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_scale_only",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::with(Kind::Polynomial, &[1.0, 2.0], [0.0, 4.0], [0.0, 1.0])
                    .unwrap()
                    .to_string()
                    .py_repr()
            }),
        ),
        (
            "polyprint_nan_inf",
            Box::new(|| {
                set_default_printstyle("ascii").unwrap();
                Series::new(
                    Kind::Polynomial,
                    &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
                )
                .unwrap()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "polyprint_bad_style",
            Box::new(|| name(set_default_printstyle("latex"))),
        ),
    ]
}
