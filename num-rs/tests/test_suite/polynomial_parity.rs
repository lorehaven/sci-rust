//! `numpy.polynomial` against NumPy: the cases of `generate.py` named `approx_ps_*`.
#![allow(unused_variables, dead_code)]

use num_core::Complex;
use num_rs::polynomial::{FitStatus, Kind, Series};
use num_rs::prelude::*;
use python_array::prelude::PyRepr;

pub type Case = (&'static str, Box<dyn Fn() -> String>);

const X: [f64; 11] = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
const Y: [f64; 11] = [0.1, 0.9, -0.4, 0.3, 1.2, -0.7, 0.5, 0.0, 0.8, -0.2, 0.6];
const W: [f64; 11] = [1.0, 2.0, 1.0, 0.5, 1.0, 3.0, 1.0, 1.0, 0.25, 1.0, 2.0];

fn f(items: &[f64]) -> NdArray<f64> {
    NdArray::from_values(items.to_vec())
}

fn sg12(v: f64) -> f64 {
    format!("{v:.11e}").parse().unwrap_or(f64::NAN)
}

fn list(items: &[f64]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|v| v.py_repr())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn v12(v: &[f64]) -> String {
    list(&v.iter().map(|&x| sg12(x)).collect::<Vec<_>>())
}

fn rv(r: Result<Vec<f64>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |v| v12(&v))
}

fn rv2(r: Result<(Vec<f64>, Vec<f64>)>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |(a, b)| format!("({}, {})", v12(&a), v12(&b)),
    )
}

fn arr(r: Result<NdArray<f64>>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |a| {
            let rows = if a.ndim() == 2 { a.shape()[0] } else { 1 };
            let data = a.to_vec();
            if a.ndim() == 2 {
                let cols = a.shape()[1];
                format!(
                    "[{}]",
                    (0..rows)
                        .map(|i| v12(&data[i * cols..(i + 1) * cols]))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else {
                v12(&data)
            }
        },
    )
}

fn rc(r: Result<RealOrComplex>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |r| match r {
            RealOrComplex::Real(a) => v12(&a.to_vec()),
            RealOrComplex::Complex(a) => {
                let z: Vec<Complex<f64>> = a.to_vec();
                format!(
                    "({}, {})",
                    v12(&z.iter().map(|c| c.re).collect::<Vec<_>>()),
                    v12(&z.iter().map(|c| c.im).collect::<Vec<_>>())
                )
            }
        },
    )
}

fn full(r: Result<(Vec<f64>, FitStatus)>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |(c, s)| {
            format!(
                "({}, [{}, {}, {}, {}])",
                v12(&c),
                v12(&s.residuals),
                s.rank,
                v12(&s.singular_values),
                sg12(s.rcond).py_repr()
            )
        },
    )
}

fn pair(r: Result<(NdArray<f64>, NdArray<f64>)>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |(a, b)| format!("({}, {})", v12(&a.to_vec()), v12(&b.to_vec())),
    )
}

fn rs(r: Result<Series>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |s| v12(s.coef()))
}

fn rs2(r: Result<(Series, Series)>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |(a, b)| format!("({}, {})", v12(a.coef()), v12(b.coef())),
    )
}

fn rfit(r: Result<(Series, FitStatus)>) -> String {
    let ten = |v: f64| {
        if v.abs() < 1e-12 {
            0.0
        } else {
            format!("{v:.9e}").parse().unwrap_or(f64::NAN)
        }
    };
    let l10 = |v: &[f64]| list(&v.iter().map(|&x| ten(x)).collect::<Vec<_>>());
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |(s, _)| format!("({}, {})", l10(s.coef()), l10(&s.domain())),
    )
}

fn rlin(r: Result<(NdArray<f64>, NdArray<f64>)>) -> String {
    pair(r)
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "approx_ps_polynomial_line",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                v12(&m::polyline(1.5, 2.0))
            }),
        ),
        (
            "approx_ps_polynomial_line_zero",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                v12(&m::polyline(1.5, 0.0))
            }),
        ),
        (
            "approx_ps_polynomial_add",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyadd(&[1.0, 2.0, 3.0], &[4.0, 5.0]))
            }),
        ),
        (
            "approx_ps_polynomial_sub",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polysub(&[1.0, 2.0, 3.0], &[4.0, 5.0, 3.0]))
            }),
        ),
        (
            "approx_ps_polynomial_mulx",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polymulx(&[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_polynomial_mulx_zero",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polymulx(&[0.0]))
            }),
        ),
        (
            "approx_ps_polynomial_mul",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polymul(&[1.0, 2.0, 3.0], &[0.5, -1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_polynomial_mul_long",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polymul(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    &[1.0, -1.0, 0.5, 2.0, 3.0, 0.25],
                ))
            }),
        ),
        (
            "approx_ps_polynomial_div",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv2(m::polydiv(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 2.0, 0.5]))
            }),
        ),
        (
            "approx_ps_polynomial_div_scalar",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv2(m::polydiv(&[1.0, 2.0, 3.0], &[2.0]))
            }),
        ),
        (
            "approx_ps_polynomial_div_smaller",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv2(m::polydiv(&[1.0, 2.0], &[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_polynomial_div_zero",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv2(m::polydiv(&[1.0, 2.0], &[0.0]))
            }),
        ),
        (
            "approx_ps_polynomial_pow",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polypow(&[1.0, 2.0, 3.0], 3, None))
            }),
        ),
        (
            "approx_ps_polynomial_pow_zero",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polypow(&[1.0, 2.0, 3.0], 0, None))
            }),
        ),
        (
            "approx_ps_polynomial_val",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(
                    m::polyval(&f(&[-0.5, 0.0, 0.7, 2.0]), &[1.0, -2.0, 0.5, 3.0, -1.5])
                        .map(|a| a.to_vec()),
                )
            }),
        ),
        (
            "approx_ps_polynomial_val_const",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyval(&f(&[0.3, 1.0]), &[2.0]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_polynomial_val_linear",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyval(&f(&[0.3, 1.0]), &[2.0, -1.5]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_polynomial_vander",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                arr(m::polyvander(&f(&[-0.5, 0.3, 1.2]), 4).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_polynomial_der",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                v12(&m::polyder(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, 1.0))
            }),
        ),
        (
            "approx_ps_polynomial_der_twice_scaled",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                v12(&m::polyder(&[1.0, -2.0, 0.5, 3.0, -1.5], 2, 2.0))
            }),
        ),
        (
            "approx_ps_polynomial_der_past_degree",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                v12(&m::polyder(&[1.0, 2.0], 3, 1.0))
            }),
        ),
        (
            "approx_ps_polynomial_int",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyint(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, &[], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_polynomial_int_constants",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyint(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    2,
                    &[0.5, -1.0],
                    0.3,
                    2.0,
                ))
            }),
        ),
        (
            "approx_ps_polynomial_int_zero",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyint(&[0.0], 1, &[2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_polynomial_int_too_many",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyint(&[1.0], 1, &[1.0, 2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_polynomial_fromroots",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyfromroots(&[-1.0, 0.5, 2.0]))
            }),
        ),
        (
            "approx_ps_polynomial_fromroots_empty",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyfromroots(&[]))
            }),
        ),
        (
            "approx_ps_polynomial_companion",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                arr(m::polycompanion(&[1.0, 2.0, 3.0, 4.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_polynomial_companion_linear",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                arr(m::polycompanion(&[1.0, 2.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_polynomial_companion_short",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                arr(m::polycompanion(&[1.0]))
            }),
        ),
        (
            "approx_ps_polynomial_roots_real",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rc(m::polyroots(&m::polyfromroots(&[-1.0, 0.5, 2.0]).unwrap()))
            }),
        ),
        (
            "approx_ps_polynomial_roots_complex",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rc(m::polyroots(&[1.0, 0.0, 1.0]))
            }),
        ),
        (
            "approx_ps_polynomial_roots_linear",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rc(m::polyroots(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_polynomial_roots_constant",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rc(m::polyroots(&[1.0]))
            }),
        ),
        (
            "approx_ps_polynomial_fit",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyfit(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_polynomial_fit_weights",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyfit(&X, &Y, 4, None, Some(&W)))
            }),
        ),
        (
            "approx_ps_polynomial_fit_degrees",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyfit_degrees(&X, &Y, &[0, 2, 3], None, None))
            }),
        ),
        (
            "approx_ps_polynomial_fit_full",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                full(m::polyfit_full(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_polynomial_fit_short_y",
            Box::new(|| {
                use num_rs::polynomial::polynomial as m;
                rv(m::polyfit(&X, &Y[..5], 3, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_series_call",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                v12(&s(&[1.0, 2.0, 3.0]).call(&f(&[0.0, 0.5, 1.5])).to_vec())
            }),
        ),
        (
            "approx_ps_Polynomial_series_add",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).add(&s(&[4.0, 5.0])))
            }),
        ),
        (
            "approx_ps_Polynomial_series_sub",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).sub(&s(&[4.0, 5.0, 3.0])))
            }),
        ),
        (
            "approx_ps_Polynomial_series_mul",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).mul(&s(&[0.5, -1.0])))
            }),
        ),
        (
            "approx_ps_Polynomial_series_divmod",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs2(s(&[1.0, 2.0, 3.0, 4.0]).divmod(&s(&[1.0, 2.0])))
            }),
        ),
        (
            "approx_ps_Polynomial_series_pow",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0]).pow(3))
            }),
        ),
        (
            "approx_ps_Polynomial_series_deriv",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                v12(s(&[1.0, 2.0, 3.0, 4.0]).deriv(2).coef())
            }),
        ),
        (
            "approx_ps_Polynomial_series_integ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).integ(1, &[0.5], Some(0.3)))
            }),
        ),
        (
            "approx_ps_Polynomial_series_roots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rc(
                    Series::fromroots(KIND, &[0.5, 1.0, 1.75], Some([0.0, 2.0]), None)
                        .unwrap()
                        .roots(),
                )
            }),
        ),
        (
            "approx_ps_Polynomial_series_trim",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3e-9, 0.0]).trim(1e-6))
            }),
        ),
        (
            "approx_ps_Polynomial_series_truncate",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).truncate(2))
            }),
        ),
        (
            "approx_ps_Polynomial_series_cutdeg",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).cutdeg(1))
            }),
        ),
        (
            "approx_ps_Polynomial_series_identity",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(Series::identity(KIND, Some([0.0, 2.0]), None))
            }),
        ),
        (
            "approx_ps_Polynomial_series_basis",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(Series::basis(KIND, 3, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_series_fromroots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some(KIND.domain()),
                    None,
                ))
            }),
        ),
        (
            "approx_ps_Polynomial_series_fromroots_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some([0.0, 2.0]),
                    None,
                ))
            }),
        ),
        (
            "la_ps_Polynomial_series_fit",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rfit(Series::fit(KIND, &X, &Y, 3, None, None, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_series_linspace",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rlin(s(&[1.0, 2.0, 3.0]).linspace(5, None))
            }),
        ),
        (
            "approx_ps_Polynomial_series_degree",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                s(&[1.0, 2.0, 3.0]).degree().to_string()
            }),
        ),
        (
            "approx_ps_Polynomial_series_mapparms",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                {
                    let (a, b) = s(&[1.0]).mapparms();
                    format!("({}, {})", sg12(a).py_repr(), sg12(b).py_repr())
                }
            }),
        ),
        (
            "approx_ps_Polynomial_series_add_domains_differ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0]).add(&Series::with(KIND, &[1.0], [0.0, 3.0], KIND.domain()).unwrap()))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Polynomial",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Polynomial, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Polynomial_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Polynomial, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Chebyshev",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Chebyshev, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Chebyshev_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Chebyshev, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Legendre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Legendre, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Legendre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Legendre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Laguerre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Laguerre, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Laguerre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Laguerre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Hermite",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Hermite, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_Hermite_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Hermite, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_HermiteE",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::HermiteE, None, None))
            }),
        ),
        (
            "approx_ps_Polynomial_convert_HermiteE_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Polynomial, c, [0.0, 2.0], Kind::Polynomial.window())
                        .unwrap()
                };
                const KIND: Kind = Kind::Polynomial;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::HermiteE, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_chebyshev_line",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                v12(&m::chebline(1.5, 2.0))
            }),
        ),
        (
            "approx_ps_chebyshev_line_zero",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                v12(&m::chebline(1.5, 0.0))
            }),
        ),
        (
            "approx_ps_chebyshev_add",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebadd(&[1.0, 2.0, 3.0], &[4.0, 5.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_sub",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebsub(&[1.0, 2.0, 3.0], &[4.0, 5.0, 3.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_mulx",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebmulx(&[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_mulx_zero",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebmulx(&[0.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_mul",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebmul(&[1.0, 2.0, 3.0], &[0.5, -1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_mul_long",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebmul(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    &[1.0, -1.0, 0.5, 2.0, 3.0, 0.25],
                ))
            }),
        ),
        (
            "approx_ps_chebyshev_div",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv2(m::chebdiv(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 2.0, 0.5]))
            }),
        ),
        (
            "approx_ps_chebyshev_div_scalar",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv2(m::chebdiv(&[1.0, 2.0, 3.0], &[2.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_div_smaller",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv2(m::chebdiv(&[1.0, 2.0], &[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_div_zero",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv2(m::chebdiv(&[1.0, 2.0], &[0.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_pow",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebpow(&[1.0, 2.0, 3.0], 3, Some(16)))
            }),
        ),
        (
            "approx_ps_chebyshev_pow_zero",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebpow(&[1.0, 2.0, 3.0], 0, Some(16)))
            }),
        ),
        (
            "approx_ps_chebyshev_val",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(
                    m::chebval(&f(&[-0.5, 0.0, 0.7, 2.0]), &[1.0, -2.0, 0.5, 3.0, -1.5])
                        .map(|a| a.to_vec()),
                )
            }),
        ),
        (
            "approx_ps_chebyshev_val_const",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebval(&f(&[0.3, 1.0]), &[2.0]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_chebyshev_val_linear",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebval(&f(&[0.3, 1.0]), &[2.0, -1.5]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_chebyshev_vander",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                arr(m::chebvander(&f(&[-0.5, 0.3, 1.2]), 4).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_chebyshev_der",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                v12(&m::chebder(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, 1.0))
            }),
        ),
        (
            "approx_ps_chebyshev_der_twice_scaled",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                v12(&m::chebder(&[1.0, -2.0, 0.5, 3.0, -1.5], 2, 2.0))
            }),
        ),
        (
            "approx_ps_chebyshev_der_past_degree",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                v12(&m::chebder(&[1.0, 2.0], 3, 1.0))
            }),
        ),
        (
            "approx_ps_chebyshev_int",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebint(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, &[], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_chebyshev_int_constants",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebint(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    2,
                    &[0.5, -1.0],
                    0.3,
                    2.0,
                ))
            }),
        ),
        (
            "approx_ps_chebyshev_int_zero",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebint(&[0.0], 1, &[2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_chebyshev_int_too_many",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebint(&[1.0], 1, &[1.0, 2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_chebyshev_fromroots",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebfromroots(&[-1.0, 0.5, 2.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_fromroots_empty",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebfromroots(&[]))
            }),
        ),
        (
            "approx_ps_chebyshev_companion",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                arr(m::chebcompanion(&[1.0, 2.0, 3.0, 4.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_chebyshev_companion_linear",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                arr(m::chebcompanion(&[1.0, 2.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_chebyshev_companion_short",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                arr(m::chebcompanion(&[1.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_roots_real",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rc(m::chebroots(&m::chebfromroots(&[-1.0, 0.5, 2.0]).unwrap()))
            }),
        ),
        (
            "approx_ps_chebyshev_roots_complex",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rc(m::chebroots(&[1.0, 0.0, 1.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_roots_linear",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rc(m::chebroots(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_roots_constant",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rc(m::chebroots(&[1.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_fit",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebfit(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_chebyshev_fit_weights",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebfit(&X, &Y, 4, None, Some(&W)))
            }),
        ),
        (
            "approx_ps_chebyshev_fit_degrees",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebfit_degrees(&X, &Y, &[0, 2, 3], None, None))
            }),
        ),
        (
            "approx_ps_chebyshev_fit_full",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                full(m::chebfit_full(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_chebyshev_fit_short_y",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebfit(&X, &Y[..5], 3, None, None))
            }),
        ),
        (
            "approx_ps_chebyshev_weight",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                v12(&m::chebweight(&f(&[-0.5, 0.0, 0.7])).to_vec())
            }),
        ),
        (
            "approx_ps_chebyshev_cheb2poly",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::cheb2poly(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_cheb2poly_short",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::cheb2poly(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_poly2cheb",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::poly2cheb(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_chebyshev_gauss",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                pair(m::chebgauss(5))
            }),
        ),
        (
            "approx_ps_chebyshev_pts1",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebpts1(5).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_chebyshev_pts2",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebpts2(5).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_chebyshev_interpolate",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebinterpolate(|x| x.powi(3) + 2.0 * x, 4))
            }),
        ),
        (
            "approx_ps_chebyshev_pts1_bad",
            Box::new(|| {
                use num_rs::polynomial::chebyshev as m;
                rv(m::chebpts1(0).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_call",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                v12(&s(&[1.0, 2.0, 3.0]).call(&f(&[0.0, 0.5, 1.5])).to_vec())
            }),
        ),
        (
            "approx_ps_Chebyshev_series_add",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).add(&s(&[4.0, 5.0])))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_sub",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).sub(&s(&[4.0, 5.0, 3.0])))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_mul",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).mul(&s(&[0.5, -1.0])))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_divmod",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs2(s(&[1.0, 2.0, 3.0, 4.0]).divmod(&s(&[1.0, 2.0])))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_pow",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0]).pow(3))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_deriv",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                v12(s(&[1.0, 2.0, 3.0, 4.0]).deriv(2).coef())
            }),
        ),
        (
            "approx_ps_Chebyshev_series_integ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).integ(1, &[0.5], Some(0.3)))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_roots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rc(
                    Series::fromroots(KIND, &[0.5, 1.0, 1.75], Some([0.0, 2.0]), None)
                        .unwrap()
                        .roots(),
                )
            }),
        ),
        (
            "approx_ps_Chebyshev_series_trim",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3e-9, 0.0]).trim(1e-6))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_truncate",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).truncate(2))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_cutdeg",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).cutdeg(1))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_identity",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(Series::identity(KIND, Some([0.0, 2.0]), None))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_basis",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(Series::basis(KIND, 3, None, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_fromroots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some(KIND.domain()),
                    None,
                ))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_fromroots_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some([0.0, 2.0]),
                    None,
                ))
            }),
        ),
        (
            "la_ps_Chebyshev_series_fit",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rfit(Series::fit(KIND, &X, &Y, 3, None, None, None, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_linspace",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rlin(s(&[1.0, 2.0, 3.0]).linspace(5, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_series_degree",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                s(&[1.0, 2.0, 3.0]).degree().to_string()
            }),
        ),
        (
            "approx_ps_Chebyshev_series_mapparms",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                {
                    let (a, b) = s(&[1.0]).mapparms();
                    format!("({}, {})", sg12(a).py_repr(), sg12(b).py_repr())
                }
            }),
        ),
        (
            "approx_ps_Chebyshev_series_add_domains_differ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0]).add(&Series::with(KIND, &[1.0], [0.0, 3.0], KIND.domain()).unwrap()))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Polynomial",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Polynomial, None, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Polynomial_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Polynomial, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Chebyshev",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Chebyshev, None, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Chebyshev_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Chebyshev, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Legendre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Legendre, None, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Legendre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Legendre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Laguerre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Laguerre, None, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Laguerre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Laguerre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Hermite",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Hermite, None, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_Hermite_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Hermite, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_HermiteE",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::HermiteE, None, None))
            }),
        ),
        (
            "approx_ps_Chebyshev_convert_HermiteE_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Chebyshev, c, [0.0, 2.0], Kind::Chebyshev.window()).unwrap()
                };
                const KIND: Kind = Kind::Chebyshev;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::HermiteE, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_legendre_line",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                v12(&m::legline(1.5, 2.0))
            }),
        ),
        (
            "approx_ps_legendre_line_zero",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                v12(&m::legline(1.5, 0.0))
            }),
        ),
        (
            "approx_ps_legendre_add",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legadd(&[1.0, 2.0, 3.0], &[4.0, 5.0]))
            }),
        ),
        (
            "approx_ps_legendre_sub",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legsub(&[1.0, 2.0, 3.0], &[4.0, 5.0, 3.0]))
            }),
        ),
        (
            "approx_ps_legendre_mulx",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legmulx(&[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_legendre_mulx_zero",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legmulx(&[0.0]))
            }),
        ),
        (
            "approx_ps_legendre_mul",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legmul(&[1.0, 2.0, 3.0], &[0.5, -1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_legendre_mul_long",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legmul(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    &[1.0, -1.0, 0.5, 2.0, 3.0, 0.25],
                ))
            }),
        ),
        (
            "approx_ps_legendre_div",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv2(m::legdiv(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 2.0, 0.5]))
            }),
        ),
        (
            "approx_ps_legendre_div_scalar",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv2(m::legdiv(&[1.0, 2.0, 3.0], &[2.0]))
            }),
        ),
        (
            "approx_ps_legendre_div_smaller",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv2(m::legdiv(&[1.0, 2.0], &[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_legendre_div_zero",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv2(m::legdiv(&[1.0, 2.0], &[0.0]))
            }),
        ),
        (
            "approx_ps_legendre_pow",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legpow(&[1.0, 2.0, 3.0], 3, Some(16)))
            }),
        ),
        (
            "approx_ps_legendre_pow_zero",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legpow(&[1.0, 2.0, 3.0], 0, Some(16)))
            }),
        ),
        (
            "approx_ps_legendre_val",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(
                    m::legval(&f(&[-0.5, 0.0, 0.7, 2.0]), &[1.0, -2.0, 0.5, 3.0, -1.5])
                        .map(|a| a.to_vec()),
                )
            }),
        ),
        (
            "approx_ps_legendre_val_const",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legval(&f(&[0.3, 1.0]), &[2.0]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_legendre_val_linear",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legval(&f(&[0.3, 1.0]), &[2.0, -1.5]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_legendre_vander",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                arr(m::legvander(&f(&[-0.5, 0.3, 1.2]), 4).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_legendre_der",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                v12(&m::legder(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, 1.0))
            }),
        ),
        (
            "approx_ps_legendre_der_twice_scaled",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                v12(&m::legder(&[1.0, -2.0, 0.5, 3.0, -1.5], 2, 2.0))
            }),
        ),
        (
            "approx_ps_legendre_der_past_degree",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                v12(&m::legder(&[1.0, 2.0], 3, 1.0))
            }),
        ),
        (
            "approx_ps_legendre_int",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legint(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, &[], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_legendre_int_constants",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legint(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    2,
                    &[0.5, -1.0],
                    0.3,
                    2.0,
                ))
            }),
        ),
        (
            "approx_ps_legendre_int_zero",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legint(&[0.0], 1, &[2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_legendre_int_too_many",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legint(&[1.0], 1, &[1.0, 2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_legendre_fromroots",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legfromroots(&[-1.0, 0.5, 2.0]))
            }),
        ),
        (
            "approx_ps_legendre_fromroots_empty",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legfromroots(&[]))
            }),
        ),
        (
            "approx_ps_legendre_companion",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                arr(m::legcompanion(&[1.0, 2.0, 3.0, 4.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_legendre_companion_linear",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                arr(m::legcompanion(&[1.0, 2.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_legendre_companion_short",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                arr(m::legcompanion(&[1.0]))
            }),
        ),
        (
            "approx_ps_legendre_roots_real",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rc(m::legroots(&m::legfromroots(&[-1.0, 0.5, 2.0]).unwrap()))
            }),
        ),
        (
            "approx_ps_legendre_roots_complex",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rc(m::legroots(&[1.0, 0.0, 1.0]))
            }),
        ),
        (
            "approx_ps_legendre_roots_linear",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rc(m::legroots(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_legendre_roots_constant",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rc(m::legroots(&[1.0]))
            }),
        ),
        (
            "approx_ps_legendre_fit",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legfit(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_legendre_fit_weights",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legfit(&X, &Y, 4, None, Some(&W)))
            }),
        ),
        (
            "approx_ps_legendre_fit_degrees",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legfit_degrees(&X, &Y, &[0, 2, 3], None, None))
            }),
        ),
        (
            "approx_ps_legendre_fit_full",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                full(m::legfit_full(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_legendre_fit_short_y",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::legfit(&X, &Y[..5], 3, None, None))
            }),
        ),
        (
            "approx_ps_legendre_weight",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                v12(&m::legweight(&f(&[-0.5, 0.0, 0.7])).to_vec())
            }),
        ),
        (
            "approx_ps_legendre_leg2poly",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::leg2poly(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_legendre_leg2poly_short",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::leg2poly(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_legendre_poly2leg",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                rv(m::poly2leg(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_legendre_gauss",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                pair(m::leggauss(5))
            }),
        ),
        (
            "approx_ps_legendre_gauss_one",
            Box::new(|| {
                use num_rs::polynomial::legendre as m;
                pair(m::leggauss(1))
            }),
        ),
        (
            "approx_ps_Legendre_series_call",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                v12(&s(&[1.0, 2.0, 3.0]).call(&f(&[0.0, 0.5, 1.5])).to_vec())
            }),
        ),
        (
            "approx_ps_Legendre_series_add",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).add(&s(&[4.0, 5.0])))
            }),
        ),
        (
            "approx_ps_Legendre_series_sub",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).sub(&s(&[4.0, 5.0, 3.0])))
            }),
        ),
        (
            "approx_ps_Legendre_series_mul",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).mul(&s(&[0.5, -1.0])))
            }),
        ),
        (
            "approx_ps_Legendre_series_divmod",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs2(s(&[1.0, 2.0, 3.0, 4.0]).divmod(&s(&[1.0, 2.0])))
            }),
        ),
        (
            "approx_ps_Legendre_series_pow",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0]).pow(3))
            }),
        ),
        (
            "approx_ps_Legendre_series_deriv",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                v12(s(&[1.0, 2.0, 3.0, 4.0]).deriv(2).coef())
            }),
        ),
        (
            "approx_ps_Legendre_series_integ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).integ(1, &[0.5], Some(0.3)))
            }),
        ),
        (
            "approx_ps_Legendre_series_roots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rc(
                    Series::fromroots(KIND, &[0.5, 1.0, 1.75], Some([0.0, 2.0]), None)
                        .unwrap()
                        .roots(),
                )
            }),
        ),
        (
            "approx_ps_Legendre_series_trim",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3e-9, 0.0]).trim(1e-6))
            }),
        ),
        (
            "approx_ps_Legendre_series_truncate",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).truncate(2))
            }),
        ),
        (
            "approx_ps_Legendre_series_cutdeg",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).cutdeg(1))
            }),
        ),
        (
            "approx_ps_Legendre_series_identity",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(Series::identity(KIND, Some([0.0, 2.0]), None))
            }),
        ),
        (
            "approx_ps_Legendre_series_basis",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(Series::basis(KIND, 3, None, None))
            }),
        ),
        (
            "approx_ps_Legendre_series_fromroots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some(KIND.domain()),
                    None,
                ))
            }),
        ),
        (
            "approx_ps_Legendre_series_fromroots_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some([0.0, 2.0]),
                    None,
                ))
            }),
        ),
        (
            "la_ps_Legendre_series_fit",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rfit(Series::fit(KIND, &X, &Y, 3, None, None, None, None))
            }),
        ),
        (
            "approx_ps_Legendre_series_linspace",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rlin(s(&[1.0, 2.0, 3.0]).linspace(5, None))
            }),
        ),
        (
            "approx_ps_Legendre_series_degree",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                s(&[1.0, 2.0, 3.0]).degree().to_string()
            }),
        ),
        (
            "approx_ps_Legendre_series_mapparms",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                {
                    let (a, b) = s(&[1.0]).mapparms();
                    format!("({}, {})", sg12(a).py_repr(), sg12(b).py_repr())
                }
            }),
        ),
        (
            "approx_ps_Legendre_series_add_domains_differ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0]).add(&Series::with(KIND, &[1.0], [0.0, 3.0], KIND.domain()).unwrap()))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Polynomial",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Polynomial, None, None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Polynomial_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Polynomial, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Chebyshev",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Chebyshev, None, None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Chebyshev_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Chebyshev, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Legendre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Legendre, None, None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Legendre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Legendre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Laguerre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Laguerre, None, None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Laguerre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Laguerre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Hermite",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Hermite, None, None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_Hermite_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Hermite, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_HermiteE",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::HermiteE, None, None))
            }),
        ),
        (
            "approx_ps_Legendre_convert_HermiteE_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Legendre, c, [0.0, 2.0], Kind::Legendre.window()).unwrap()
                };
                const KIND: Kind = Kind::Legendre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::HermiteE, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_laguerre_line",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                v12(&m::lagline(1.5, 2.0))
            }),
        ),
        (
            "approx_ps_laguerre_line_zero",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                v12(&m::lagline(1.5, 0.0))
            }),
        ),
        (
            "approx_ps_laguerre_add",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagadd(&[1.0, 2.0, 3.0], &[4.0, 5.0]))
            }),
        ),
        (
            "approx_ps_laguerre_sub",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagsub(&[1.0, 2.0, 3.0], &[4.0, 5.0, 3.0]))
            }),
        ),
        (
            "approx_ps_laguerre_mulx",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagmulx(&[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_laguerre_mulx_zero",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagmulx(&[0.0]))
            }),
        ),
        (
            "approx_ps_laguerre_mul",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagmul(&[1.0, 2.0, 3.0], &[0.5, -1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_laguerre_mul_long",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagmul(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    &[1.0, -1.0, 0.5, 2.0, 3.0, 0.25],
                ))
            }),
        ),
        (
            "approx_ps_laguerre_div",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv2(m::lagdiv(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 2.0, 0.5]))
            }),
        ),
        (
            "approx_ps_laguerre_div_scalar",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv2(m::lagdiv(&[1.0, 2.0, 3.0], &[2.0]))
            }),
        ),
        (
            "approx_ps_laguerre_div_smaller",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv2(m::lagdiv(&[1.0, 2.0], &[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_laguerre_div_zero",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv2(m::lagdiv(&[1.0, 2.0], &[0.0]))
            }),
        ),
        (
            "approx_ps_laguerre_pow",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagpow(&[1.0, 2.0, 3.0], 3, Some(16)))
            }),
        ),
        (
            "approx_ps_laguerre_pow_zero",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagpow(&[1.0, 2.0, 3.0], 0, Some(16)))
            }),
        ),
        (
            "approx_ps_laguerre_val",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(
                    m::lagval(&f(&[-0.5, 0.0, 0.7, 2.0]), &[1.0, -2.0, 0.5, 3.0, -1.5])
                        .map(|a| a.to_vec()),
                )
            }),
        ),
        (
            "approx_ps_laguerre_val_const",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagval(&f(&[0.3, 1.0]), &[2.0]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_laguerre_val_linear",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagval(&f(&[0.3, 1.0]), &[2.0, -1.5]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_laguerre_vander",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                arr(m::lagvander(&f(&[-0.5, 0.3, 1.2]), 4).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_laguerre_der",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                v12(&m::lagder(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, 1.0))
            }),
        ),
        (
            "approx_ps_laguerre_der_twice_scaled",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                v12(&m::lagder(&[1.0, -2.0, 0.5, 3.0, -1.5], 2, 2.0))
            }),
        ),
        (
            "approx_ps_laguerre_der_past_degree",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                v12(&m::lagder(&[1.0, 2.0], 3, 1.0))
            }),
        ),
        (
            "approx_ps_laguerre_int",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagint(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, &[], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_laguerre_int_constants",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagint(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    2,
                    &[0.5, -1.0],
                    0.3,
                    2.0,
                ))
            }),
        ),
        (
            "approx_ps_laguerre_int_zero",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagint(&[0.0], 1, &[2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_laguerre_int_too_many",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagint(&[1.0], 1, &[1.0, 2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_laguerre_fromroots",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagfromroots(&[-1.0, 0.5, 2.0]))
            }),
        ),
        (
            "approx_ps_laguerre_fromroots_empty",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagfromroots(&[]))
            }),
        ),
        (
            "approx_ps_laguerre_companion",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                arr(m::lagcompanion(&[1.0, 2.0, 3.0, 4.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_laguerre_companion_linear",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                arr(m::lagcompanion(&[1.0, 2.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_laguerre_companion_short",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                arr(m::lagcompanion(&[1.0]))
            }),
        ),
        (
            "approx_ps_laguerre_roots_real",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rc(m::lagroots(&m::lagfromroots(&[-1.0, 0.5, 2.0]).unwrap()))
            }),
        ),
        (
            "approx_ps_laguerre_roots_complex",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rc(m::lagroots(&[1.0, 0.0, 1.0]))
            }),
        ),
        (
            "approx_ps_laguerre_roots_linear",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rc(m::lagroots(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_laguerre_roots_constant",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rc(m::lagroots(&[1.0]))
            }),
        ),
        (
            "approx_ps_laguerre_fit",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagfit(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_laguerre_fit_weights",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagfit(&X, &Y, 4, None, Some(&W)))
            }),
        ),
        (
            "approx_ps_laguerre_fit_degrees",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagfit_degrees(&X, &Y, &[0, 2, 3], None, None))
            }),
        ),
        (
            "approx_ps_laguerre_fit_full",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                full(m::lagfit_full(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_laguerre_fit_short_y",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lagfit(&X, &Y[..5], 3, None, None))
            }),
        ),
        (
            "approx_ps_laguerre_weight",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                v12(&m::lagweight(&f(&[-0.5, 0.0, 0.7])).to_vec())
            }),
        ),
        (
            "approx_ps_laguerre_lag2poly",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lag2poly(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_laguerre_lag2poly_short",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::lag2poly(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_laguerre_poly2lag",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                rv(m::poly2lag(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_laguerre_gauss",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                pair(m::laggauss(5))
            }),
        ),
        (
            "approx_ps_laguerre_gauss_one",
            Box::new(|| {
                use num_rs::polynomial::laguerre as m;
                pair(m::laggauss(1))
            }),
        ),
        (
            "approx_ps_Laguerre_series_call",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                v12(&s(&[1.0, 2.0, 3.0]).call(&f(&[0.0, 0.5, 1.5])).to_vec())
            }),
        ),
        (
            "approx_ps_Laguerre_series_add",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).add(&s(&[4.0, 5.0])))
            }),
        ),
        (
            "approx_ps_Laguerre_series_sub",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).sub(&s(&[4.0, 5.0, 3.0])))
            }),
        ),
        (
            "approx_ps_Laguerre_series_mul",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).mul(&s(&[0.5, -1.0])))
            }),
        ),
        (
            "approx_ps_Laguerre_series_divmod",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs2(s(&[1.0, 2.0, 3.0, 4.0]).divmod(&s(&[1.0, 2.0])))
            }),
        ),
        (
            "approx_ps_Laguerre_series_pow",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0]).pow(3))
            }),
        ),
        (
            "approx_ps_Laguerre_series_deriv",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                v12(s(&[1.0, 2.0, 3.0, 4.0]).deriv(2).coef())
            }),
        ),
        (
            "approx_ps_Laguerre_series_integ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).integ(1, &[0.5], Some(0.3)))
            }),
        ),
        (
            "approx_ps_Laguerre_series_roots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rc(
                    Series::fromroots(KIND, &[0.5, 1.0, 1.75], Some([0.0, 2.0]), None)
                        .unwrap()
                        .roots(),
                )
            }),
        ),
        (
            "approx_ps_Laguerre_series_trim",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3e-9, 0.0]).trim(1e-6))
            }),
        ),
        (
            "approx_ps_Laguerre_series_truncate",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).truncate(2))
            }),
        ),
        (
            "approx_ps_Laguerre_series_cutdeg",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).cutdeg(1))
            }),
        ),
        (
            "approx_ps_Laguerre_series_identity",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(Series::identity(KIND, Some([0.0, 2.0]), None))
            }),
        ),
        (
            "approx_ps_Laguerre_series_basis",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(Series::basis(KIND, 3, None, None))
            }),
        ),
        (
            "approx_ps_Laguerre_series_fromroots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some(KIND.domain()),
                    None,
                ))
            }),
        ),
        (
            "approx_ps_Laguerre_series_fromroots_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some([0.0, 2.0]),
                    None,
                ))
            }),
        ),
        (
            "la_ps_Laguerre_series_fit",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rfit(Series::fit(KIND, &X, &Y, 3, None, None, None, None))
            }),
        ),
        (
            "approx_ps_Laguerre_series_linspace",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rlin(s(&[1.0, 2.0, 3.0]).linspace(5, None))
            }),
        ),
        (
            "approx_ps_Laguerre_series_degree",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                s(&[1.0, 2.0, 3.0]).degree().to_string()
            }),
        ),
        (
            "approx_ps_Laguerre_series_mapparms",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                {
                    let (a, b) = s(&[1.0]).mapparms();
                    format!("({}, {})", sg12(a).py_repr(), sg12(b).py_repr())
                }
            }),
        ),
        (
            "approx_ps_Laguerre_series_add_domains_differ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0]).add(&Series::with(KIND, &[1.0], [0.0, 3.0], KIND.domain()).unwrap()))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Polynomial",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Polynomial, None, None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Polynomial_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Polynomial, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Chebyshev",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Chebyshev, None, None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Chebyshev_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Chebyshev, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Legendre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Legendre, None, None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Legendre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Legendre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Laguerre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Laguerre, None, None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Laguerre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Laguerre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Hermite",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Hermite, None, None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_Hermite_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Hermite, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_HermiteE",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::HermiteE, None, None))
            }),
        ),
        (
            "approx_ps_Laguerre_convert_HermiteE_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Laguerre, c, [0.0, 2.0], Kind::Laguerre.window()).unwrap()
                };
                const KIND: Kind = Kind::Laguerre;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::HermiteE, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_hermite_line",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                v12(&m::hermline(1.5, 2.0))
            }),
        ),
        (
            "approx_ps_hermite_line_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                v12(&m::hermline(1.5, 0.0))
            }),
        ),
        (
            "approx_ps_hermite_add",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermadd(&[1.0, 2.0, 3.0], &[4.0, 5.0]))
            }),
        ),
        (
            "approx_ps_hermite_sub",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermsub(&[1.0, 2.0, 3.0], &[4.0, 5.0, 3.0]))
            }),
        ),
        (
            "approx_ps_hermite_mulx",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermmulx(&[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_hermite_mulx_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermmulx(&[0.0]))
            }),
        ),
        (
            "approx_ps_hermite_mul",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermmul(&[1.0, 2.0, 3.0], &[0.5, -1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_hermite_mul_long",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermmul(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    &[1.0, -1.0, 0.5, 2.0, 3.0, 0.25],
                ))
            }),
        ),
        (
            "approx_ps_hermite_div",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv2(m::hermdiv(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 2.0, 0.5]))
            }),
        ),
        (
            "approx_ps_hermite_div_scalar",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv2(m::hermdiv(&[1.0, 2.0, 3.0], &[2.0]))
            }),
        ),
        (
            "approx_ps_hermite_div_smaller",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv2(m::hermdiv(&[1.0, 2.0], &[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_hermite_div_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv2(m::hermdiv(&[1.0, 2.0], &[0.0]))
            }),
        ),
        (
            "approx_ps_hermite_pow",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermpow(&[1.0, 2.0, 3.0], 3, Some(16)))
            }),
        ),
        (
            "approx_ps_hermite_pow_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermpow(&[1.0, 2.0, 3.0], 0, Some(16)))
            }),
        ),
        (
            "approx_ps_hermite_val",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(
                    m::hermval(&f(&[-0.5, 0.0, 0.7, 2.0]), &[1.0, -2.0, 0.5, 3.0, -1.5])
                        .map(|a| a.to_vec()),
                )
            }),
        ),
        (
            "approx_ps_hermite_val_const",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermval(&f(&[0.3, 1.0]), &[2.0]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_hermite_val_linear",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermval(&f(&[0.3, 1.0]), &[2.0, -1.5]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_hermite_vander",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                arr(m::hermvander(&f(&[-0.5, 0.3, 1.2]), 4).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_hermite_der",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                v12(&m::hermder(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_der_twice_scaled",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                v12(&m::hermder(&[1.0, -2.0, 0.5, 3.0, -1.5], 2, 2.0))
            }),
        ),
        (
            "approx_ps_hermite_der_past_degree",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                v12(&m::hermder(&[1.0, 2.0], 3, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_int",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermint(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, &[], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_int_constants",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermint(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    2,
                    &[0.5, -1.0],
                    0.3,
                    2.0,
                ))
            }),
        ),
        (
            "approx_ps_hermite_int_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermint(&[0.0], 1, &[2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_int_too_many",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermint(&[1.0], 1, &[1.0, 2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_fromroots",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermfromroots(&[-1.0, 0.5, 2.0]))
            }),
        ),
        (
            "approx_ps_hermite_fromroots_empty",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermfromroots(&[]))
            }),
        ),
        (
            "approx_ps_hermite_companion",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                arr(m::hermcompanion(&[1.0, 2.0, 3.0, 4.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_hermite_companion_linear",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                arr(m::hermcompanion(&[1.0, 2.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_hermite_companion_short",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                arr(m::hermcompanion(&[1.0]))
            }),
        ),
        (
            "approx_ps_hermite_roots_real",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rc(m::hermroots(&m::hermfromroots(&[-1.0, 0.5, 2.0]).unwrap()))
            }),
        ),
        (
            "approx_ps_hermite_roots_complex",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rc(m::hermroots(&[1.0, 0.0, 1.0]))
            }),
        ),
        (
            "approx_ps_hermite_roots_linear",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rc(m::hermroots(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_hermite_roots_constant",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rc(m::hermroots(&[1.0]))
            }),
        ),
        (
            "approx_ps_hermite_fit",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermfit(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_hermite_fit_weights",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermfit(&X, &Y, 4, None, Some(&W)))
            }),
        ),
        (
            "approx_ps_hermite_fit_degrees",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermfit_degrees(&X, &Y, &[0, 2, 3], None, None))
            }),
        ),
        (
            "approx_ps_hermite_fit_full",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                full(m::hermfit_full(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_hermite_fit_short_y",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::hermfit(&X, &Y[..5], 3, None, None))
            }),
        ),
        (
            "approx_ps_hermite_weight",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                v12(&m::hermweight(&f(&[-0.5, 0.0, 0.7])).to_vec())
            }),
        ),
        (
            "approx_ps_hermite_herm2poly",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::herm2poly(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_hermite_herm2poly_short",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::herm2poly(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_hermite_poly2herm",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                rv(m::poly2herm(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_hermite_gauss",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                pair(m::hermgauss(5))
            }),
        ),
        (
            "approx_ps_hermite_gauss_one",
            Box::new(|| {
                use num_rs::polynomial::hermite as m;
                pair(m::hermgauss(1))
            }),
        ),
        (
            "approx_ps_Hermite_series_call",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                v12(&s(&[1.0, 2.0, 3.0]).call(&f(&[0.0, 0.5, 1.5])).to_vec())
            }),
        ),
        (
            "approx_ps_Hermite_series_add",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).add(&s(&[4.0, 5.0])))
            }),
        ),
        (
            "approx_ps_Hermite_series_sub",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).sub(&s(&[4.0, 5.0, 3.0])))
            }),
        ),
        (
            "approx_ps_Hermite_series_mul",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).mul(&s(&[0.5, -1.0])))
            }),
        ),
        (
            "approx_ps_Hermite_series_divmod",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs2(s(&[1.0, 2.0, 3.0, 4.0]).divmod(&s(&[1.0, 2.0])))
            }),
        ),
        (
            "approx_ps_Hermite_series_pow",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0]).pow(3))
            }),
        ),
        (
            "approx_ps_Hermite_series_deriv",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                v12(s(&[1.0, 2.0, 3.0, 4.0]).deriv(2).coef())
            }),
        ),
        (
            "approx_ps_Hermite_series_integ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).integ(1, &[0.5], Some(0.3)))
            }),
        ),
        (
            "approx_ps_Hermite_series_roots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rc(
                    Series::fromroots(KIND, &[0.5, 1.0, 1.75], Some([0.0, 2.0]), None)
                        .unwrap()
                        .roots(),
                )
            }),
        ),
        (
            "approx_ps_Hermite_series_trim",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3e-9, 0.0]).trim(1e-6))
            }),
        ),
        (
            "approx_ps_Hermite_series_truncate",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).truncate(2))
            }),
        ),
        (
            "approx_ps_Hermite_series_cutdeg",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).cutdeg(1))
            }),
        ),
        (
            "approx_ps_Hermite_series_identity",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(Series::identity(KIND, Some([0.0, 2.0]), None))
            }),
        ),
        (
            "approx_ps_Hermite_series_basis",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(Series::basis(KIND, 3, None, None))
            }),
        ),
        (
            "approx_ps_Hermite_series_fromroots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some(KIND.domain()),
                    None,
                ))
            }),
        ),
        (
            "approx_ps_Hermite_series_fromroots_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some([0.0, 2.0]),
                    None,
                ))
            }),
        ),
        (
            "la_ps_Hermite_series_fit",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rfit(Series::fit(KIND, &X, &Y, 3, None, None, None, None))
            }),
        ),
        (
            "approx_ps_Hermite_series_linspace",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rlin(s(&[1.0, 2.0, 3.0]).linspace(5, None))
            }),
        ),
        (
            "approx_ps_Hermite_series_degree",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                s(&[1.0, 2.0, 3.0]).degree().to_string()
            }),
        ),
        (
            "approx_ps_Hermite_series_mapparms",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                {
                    let (a, b) = s(&[1.0]).mapparms();
                    format!("({}, {})", sg12(a).py_repr(), sg12(b).py_repr())
                }
            }),
        ),
        (
            "approx_ps_Hermite_series_add_domains_differ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0]).add(&Series::with(KIND, &[1.0], [0.0, 3.0], KIND.domain()).unwrap()))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Polynomial",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Polynomial, None, None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Polynomial_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Polynomial, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Chebyshev",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Chebyshev, None, None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Chebyshev_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Chebyshev, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Legendre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Legendre, None, None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Legendre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Legendre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Laguerre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Laguerre, None, None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Laguerre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Laguerre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Hermite",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Hermite, None, None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_Hermite_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Hermite, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_HermiteE",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::HermiteE, None, None))
            }),
        ),
        (
            "approx_ps_Hermite_convert_HermiteE_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::Hermite, c, [0.0, 2.0], Kind::Hermite.window()).unwrap()
                };
                const KIND: Kind = Kind::Hermite;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::HermiteE, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_hermite_e_line",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                v12(&m::hermeline(1.5, 2.0))
            }),
        ),
        (
            "approx_ps_hermite_e_line_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                v12(&m::hermeline(1.5, 0.0))
            }),
        ),
        (
            "approx_ps_hermite_e_add",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermeadd(&[1.0, 2.0, 3.0], &[4.0, 5.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_sub",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermesub(&[1.0, 2.0, 3.0], &[4.0, 5.0, 3.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_mulx",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermemulx(&[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_mulx_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermemulx(&[0.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_mul",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermemul(&[1.0, 2.0, 3.0], &[0.5, -1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_mul_long",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermemul(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    &[1.0, -1.0, 0.5, 2.0, 3.0, 0.25],
                ))
            }),
        ),
        (
            "approx_ps_hermite_e_div",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv2(m::hermediv(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 2.0, 0.5]))
            }),
        ),
        (
            "approx_ps_hermite_e_div_scalar",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv2(m::hermediv(&[1.0, 2.0, 3.0], &[2.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_div_smaller",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv2(m::hermediv(&[1.0, 2.0], &[1.0, 2.0, 3.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_div_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv2(m::hermediv(&[1.0, 2.0], &[0.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_pow",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermepow(&[1.0, 2.0, 3.0], 3, Some(16)))
            }),
        ),
        (
            "approx_ps_hermite_e_pow_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermepow(&[1.0, 2.0, 3.0], 0, Some(16)))
            }),
        ),
        (
            "approx_ps_hermite_e_val",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(
                    m::hermeval(&f(&[-0.5, 0.0, 0.7, 2.0]), &[1.0, -2.0, 0.5, 3.0, -1.5])
                        .map(|a| a.to_vec()),
                )
            }),
        ),
        (
            "approx_ps_hermite_e_val_const",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermeval(&f(&[0.3, 1.0]), &[2.0]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_hermite_e_val_linear",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermeval(&f(&[0.3, 1.0]), &[2.0, -1.5]).map(|a| a.to_vec()))
            }),
        ),
        (
            "approx_ps_hermite_e_vander",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                arr(m::hermevander(&f(&[-0.5, 0.3, 1.2]), 4).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_hermite_e_der",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                v12(&m::hermeder(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_e_der_twice_scaled",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                v12(&m::hermeder(&[1.0, -2.0, 0.5, 3.0, -1.5], 2, 2.0))
            }),
        ),
        (
            "approx_ps_hermite_e_der_past_degree",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                v12(&m::hermeder(&[1.0, 2.0], 3, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_e_int",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermeint(&[1.0, -2.0, 0.5, 3.0, -1.5], 1, &[], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_e_int_constants",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermeint(
                    &[1.0, -2.0, 0.5, 3.0, -1.5],
                    2,
                    &[0.5, -1.0],
                    0.3,
                    2.0,
                ))
            }),
        ),
        (
            "approx_ps_hermite_e_int_zero",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermeint(&[0.0], 1, &[2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_e_int_too_many",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermeint(&[1.0], 1, &[1.0, 2.0], 0.0, 1.0))
            }),
        ),
        (
            "approx_ps_hermite_e_fromroots",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermefromroots(&[-1.0, 0.5, 2.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_fromroots_empty",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermefromroots(&[]))
            }),
        ),
        (
            "approx_ps_hermite_e_companion",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                arr(m::hermecompanion(&[1.0, 2.0, 3.0, 4.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_hermite_e_companion_linear",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                arr(m::hermecompanion(&[1.0, 2.0]).map(|a| a.map(|&v| sg12(v))))
            }),
        ),
        (
            "approx_ps_hermite_e_companion_short",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                arr(m::hermecompanion(&[1.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_roots_real",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rc(m::hermeroots(
                    &m::hermefromroots(&[-1.0, 0.5, 2.0]).unwrap(),
                ))
            }),
        ),
        (
            "approx_ps_hermite_e_roots_complex",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rc(m::hermeroots(&[1.0, 0.0, 1.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_roots_linear",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rc(m::hermeroots(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_roots_constant",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rc(m::hermeroots(&[1.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_fit",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermefit(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_hermite_e_fit_weights",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermefit(&X, &Y, 4, None, Some(&W)))
            }),
        ),
        (
            "approx_ps_hermite_e_fit_degrees",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermefit_degrees(&X, &Y, &[0, 2, 3], None, None))
            }),
        ),
        (
            "approx_ps_hermite_e_fit_full",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                full(m::hermefit_full(&X, &Y, 3, None, None))
            }),
        ),
        (
            "approx_ps_hermite_e_fit_short_y",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::hermefit(&X, &Y[..5], 3, None, None))
            }),
        ),
        (
            "approx_ps_hermite_e_weight",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                v12(&m::hermeweight(&f(&[-0.5, 0.0, 0.7])).to_vec())
            }),
        ),
        (
            "approx_ps_hermite_e_herme2poly",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::herme2poly(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_herme2poly_short",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::herme2poly(&[1.0, 2.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_poly2herme",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                rv(m::poly2herme(&[1.0, 2.0, 3.0, 4.0]))
            }),
        ),
        (
            "approx_ps_hermite_e_gauss",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                pair(m::hermegauss(5))
            }),
        ),
        (
            "approx_ps_hermite_e_gauss_one",
            Box::new(|| {
                use num_rs::polynomial::hermite_e as m;
                pair(m::hermegauss(1))
            }),
        ),
        (
            "approx_ps_HermiteE_series_call",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                v12(&s(&[1.0, 2.0, 3.0]).call(&f(&[0.0, 0.5, 1.5])).to_vec())
            }),
        ),
        (
            "approx_ps_HermiteE_series_add",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).add(&s(&[4.0, 5.0])))
            }),
        ),
        (
            "approx_ps_HermiteE_series_sub",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).sub(&s(&[4.0, 5.0, 3.0])))
            }),
        ),
        (
            "approx_ps_HermiteE_series_mul",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).mul(&s(&[0.5, -1.0])))
            }),
        ),
        (
            "approx_ps_HermiteE_series_divmod",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs2(s(&[1.0, 2.0, 3.0, 4.0]).divmod(&s(&[1.0, 2.0])))
            }),
        ),
        (
            "approx_ps_HermiteE_series_pow",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0]).pow(3))
            }),
        ),
        (
            "approx_ps_HermiteE_series_deriv",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                v12(s(&[1.0, 2.0, 3.0, 4.0]).deriv(2).coef())
            }),
        ),
        (
            "approx_ps_HermiteE_series_integ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).integ(1, &[0.5], Some(0.3)))
            }),
        ),
        (
            "approx_ps_HermiteE_series_roots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rc(
                    Series::fromroots(KIND, &[0.5, 1.0, 1.75], Some([0.0, 2.0]), None)
                        .unwrap()
                        .roots(),
                )
            }),
        ),
        (
            "approx_ps_HermiteE_series_trim",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3e-9, 0.0]).trim(1e-6))
            }),
        ),
        (
            "approx_ps_HermiteE_series_truncate",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).truncate(2))
            }),
        ),
        (
            "approx_ps_HermiteE_series_cutdeg",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0, 4.0]).cutdeg(1))
            }),
        ),
        (
            "approx_ps_HermiteE_series_identity",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(Series::identity(KIND, Some([0.0, 2.0]), None))
            }),
        ),
        (
            "approx_ps_HermiteE_series_basis",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(Series::basis(KIND, 3, None, None))
            }),
        ),
        (
            "approx_ps_HermiteE_series_fromroots",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some(KIND.domain()),
                    None,
                ))
            }),
        ),
        (
            "approx_ps_HermiteE_series_fromroots_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(Series::fromroots(
                    KIND,
                    &[0.5, 1.0, 1.75],
                    Some([0.0, 2.0]),
                    None,
                ))
            }),
        ),
        (
            "la_ps_HermiteE_series_fit",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rfit(Series::fit(KIND, &X, &Y, 3, None, None, None, None))
            }),
        ),
        (
            "approx_ps_HermiteE_series_linspace",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rlin(s(&[1.0, 2.0, 3.0]).linspace(5, None))
            }),
        ),
        (
            "approx_ps_HermiteE_series_degree",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                s(&[1.0, 2.0, 3.0]).degree().to_string()
            }),
        ),
        (
            "approx_ps_HermiteE_series_mapparms",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                {
                    let (a, b) = s(&[1.0]).mapparms();
                    format!("({}, {})", sg12(a).py_repr(), sg12(b).py_repr())
                }
            }),
        ),
        (
            "approx_ps_HermiteE_series_add_domains_differ",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0]).add(&Series::with(KIND, &[1.0], [0.0, 3.0], KIND.domain()).unwrap()))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Polynomial",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Polynomial, None, None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Polynomial_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Polynomial, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Chebyshev",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Chebyshev, None, None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Chebyshev_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Chebyshev, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Legendre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Legendre, None, None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Legendre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Legendre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Laguerre",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Laguerre, None, None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Laguerre_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Laguerre, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Hermite",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::Hermite, None, None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_Hermite_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::Hermite, Some([-2.0, 3.0]), None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_HermiteE",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0]).convert(Kind::HermiteE, None, None))
            }),
        ),
        (
            "approx_ps_HermiteE_convert_HermiteE_domain",
            Box::new(|| {
                let s = |c: &[f64]| {
                    Series::with(Kind::HermiteE, c, [0.0, 2.0], Kind::HermiteE.window()).unwrap()
                };
                const KIND: Kind = Kind::HermiteE;
                rs(s(&[1.0, 2.0, 3.0, -1.0]).convert(Kind::HermiteE, Some([-2.0, 3.0]), None))
            }),
        ),
    ]
}
