//! `ma` against NumPy: the cases of `tests/golden/cases/ma.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::ConvolveMode;
use num_rs::ma;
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

fn pairs(v: Vec<(usize, usize)>) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|(a, b)| format!("({a}, {b})"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn mk(d: &[f64], m: &[bool], shape: &[usize]) -> ma::MaskedArray<f64> {
    ma::MaskedArray::new(
        NdArray::from_vec(d.to_vec(), shape).unwrap(),
        Some(NdArray::from_vec(m.to_vec(), shape).unwrap()),
    )
    .unwrap()
}

fn mki(d: &[i64], m: &[bool], shape: &[usize]) -> ma::MaskedArray<i64> {
    ma::MaskedArray::new(
        NdArray::from_vec(d.to_vec(), shape).unwrap(),
        Some(NdArray::from_vec(m.to_vec(), shape).unwrap()),
    )
    .unwrap()
}

fn mkb(d: &[bool], m: &[bool], shape: &[usize]) -> ma::MaskedArray<bool> {
    ma::MaskedArray::new(
        NdArray::from_vec(d.to_vec(), shape).unwrap(),
        Some(NdArray::from_vec(m.to_vec(), shape).unwrap()),
    )
    .unwrap()
}

fn mresb(r: Result<ma::MaskedArray<bool>>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |x| {
            format!(
                "[{}, {}, {}]",
                rep(x.data()),
                rep(&x.getmaskarray()),
                x.mask().is_none().py_repr()
            )
        },
    )
}

fn mresi(r: Result<ma::MaskedArray<i64>>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |x| {
            format!(
                "[{}, {}, {}]",
                rep(x.data()),
                rep(&x.getmaskarray()),
                x.mask().is_none().py_repr()
            )
        },
    )
}

fn mn(d: &[f64], shape: &[usize]) -> ma::MaskedArray<f64> {
    ma::MaskedArray::new(NdArray::from_vec(d.to_vec(), shape).unwrap(), None).unwrap()
}

/// `[data, mask, mask is nomask]`, as the Python side prints it.
fn mr(x: &ma::MaskedArray<f64>) -> String {
    format!(
        "[{}, {}, {}]",
        rep(&x.data().copy().map(|&v| sig12(v))),
        rep(&x.getmaskarray()),
        x.mask().is_none().py_repr()
    )
}

/// A float to 12 significant digits, as the Python side rounds it.
fn sig12(v: f64) -> f64 {
    format!("{v:.11e}").parse().unwrap_or(v)
}

fn mres(r: Result<ma::MaskedArray<f64>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |x| mr(&x))
}

/// As `mres`, with the fill value appended.
fn mresf(r: Result<ma::MaskedArray<f64>>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |x| {
            let mut s = mr(&x);
            s.pop();
            format!("{s}, {}]", sig12(x.fill_value()).py_repr())
        },
    )
}

fn default_fill() -> f64 {
    ma::default_fill_value::<f64>()
}

fn mk_list(x: &ma::MaskedArray<f64>) -> String {
    x.tolist()
        .iter()
        .map(PyRepr::py_repr)
        .collect::<Vec<_>>()
        .join(", ")
}

fn hard_case() -> String {
    let mut x = mk(
        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
        &[false, true, false, false, false, true],
        &[6],
    );
    x.harden_mask();
    x.set_flat(0, Some(99.0)).unwrap();
    x.set_flat(1, Some(7.0)).unwrap();
    mr(&x)
}

fn soft_case() -> String {
    let mut x = mk(
        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
        &[false, true, false, false, false, true],
        &[6],
    );
    x.set_flat(0, Some(99.0)).unwrap();
    x.set_flat(1, Some(7.0)).unwrap();
    mr(&x)
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "approx_ma_add_masked",
            Box::new(|| {
                mres(ma::add(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_add_nomask",
            Box::new(|| {
                mres(ma::add(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_add_one_masked",
            Box::new(|| {
                mres(ma::add(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_subtract_masked",
            Box::new(|| {
                mres(ma::subtract(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_subtract_nomask",
            Box::new(|| {
                mres(ma::subtract(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_subtract_one_masked",
            Box::new(|| {
                mres(ma::subtract(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_multiply_masked",
            Box::new(|| {
                mres(ma::multiply(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_multiply_nomask",
            Box::new(|| {
                mres(ma::multiply(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_multiply_one_masked",
            Box::new(|| {
                mres(ma::multiply(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_divide_masked",
            Box::new(|| {
                mres(ma::divide(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_divide_nomask",
            Box::new(|| {
                mres(ma::divide(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_divide_one_masked",
            Box::new(|| {
                mres(ma::divide(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_floor_divide_masked",
            Box::new(|| {
                mres(ma::floor_divide(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_floor_divide_nomask",
            Box::new(|| {
                mres(ma::floor_divide(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_floor_divide_one_masked",
            Box::new(|| {
                mres(ma::floor_divide(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_remainder_masked",
            Box::new(|| {
                mres(ma::remainder(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_remainder_nomask",
            Box::new(|| {
                mres(ma::remainder(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_remainder_one_masked",
            Box::new(|| {
                mres(ma::remainder(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_sqrt_masked",
            Box::new(|| {
                mres(ma::sqrt(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_sqrt_nomask",
            Box::new(|| mres(ma::sqrt(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_log_masked",
            Box::new(|| {
                mres(ma::log(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_log_nomask",
            Box::new(|| mres(ma::log(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_log2_masked",
            Box::new(|| {
                mres(ma::log2(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_log2_nomask",
            Box::new(|| mres(ma::log2(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_log10_masked",
            Box::new(|| {
                mres(ma::log10(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_log10_nomask",
            Box::new(|| mres(ma::log10(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_exp_masked",
            Box::new(|| {
                mres(ma::exp(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_exp_nomask",
            Box::new(|| mres(ma::exp(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_sin_masked",
            Box::new(|| {
                mres(ma::sin(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_sin_nomask",
            Box::new(|| mres(ma::sin(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_cos_masked",
            Box::new(|| {
                mres(ma::cos(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_cos_nomask",
            Box::new(|| mres(ma::cos(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_tan_masked",
            Box::new(|| {
                mres(ma::tan(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_tan_nomask",
            Box::new(|| mres(ma::tan(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_arcsin_masked",
            Box::new(|| {
                mres(ma::arcsin(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_arcsin_nomask",
            Box::new(|| mres(ma::arcsin(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_arccos_masked",
            Box::new(|| {
                mres(ma::arccos(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_arccos_nomask",
            Box::new(|| mres(ma::arccos(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_arctan_masked",
            Box::new(|| {
                mres(ma::arctan(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_arctan_nomask",
            Box::new(|| mres(ma::arctan(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_sinh_masked",
            Box::new(|| {
                mres(ma::sinh(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_sinh_nomask",
            Box::new(|| mres(ma::sinh(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_cosh_masked",
            Box::new(|| {
                mres(ma::cosh(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_cosh_nomask",
            Box::new(|| mres(ma::cosh(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_tanh_masked",
            Box::new(|| {
                mres(ma::tanh(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_tanh_nomask",
            Box::new(|| mres(ma::tanh(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_arcsinh_masked",
            Box::new(|| {
                mres(ma::arcsinh(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_arcsinh_nomask",
            Box::new(|| mres(ma::arcsinh(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_arccosh_masked",
            Box::new(|| {
                mres(ma::arccosh(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_arccosh_nomask",
            Box::new(|| mres(ma::arccosh(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_arctanh_masked",
            Box::new(|| {
                mres(ma::arctanh(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_arctanh_nomask",
            Box::new(|| mres(ma::arctanh(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_absolute_masked",
            Box::new(|| {
                mres(ma::absolute(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_absolute_nomask",
            Box::new(|| mres(ma::absolute(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_negative_masked",
            Box::new(|| {
                mres(ma::negative(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_negative_nomask",
            Box::new(|| mres(ma::negative(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_floor_masked",
            Box::new(|| {
                mres(ma::floor(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_floor_nomask",
            Box::new(|| mres(ma::floor(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_ceil_masked",
            Box::new(|| {
                mres(ma::ceil(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_ceil_nomask",
            Box::new(|| mres(ma::ceil(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_fabs_masked",
            Box::new(|| {
                mres(ma::fabs(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_fabs_nomask",
            Box::new(|| mres(ma::fabs(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_conjugate_masked",
            Box::new(|| {
                mres(ma::conjugate(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_conjugate_nomask",
            Box::new(|| mres(ma::conjugate(&mn(&[0.5, -1.0, 2.0, 0.0, 1.0, -0.25], &[6])))),
        ),
        (
            "approx_ma_sum_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .sum(None),
                )
            }),
        ),
        (
            "approx_ma_sum_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .sum(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_sum_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .sum(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_prod_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .prod(None),
                )
            }),
        ),
        (
            "approx_ma_prod_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .prod(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_prod_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .prod(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_mean_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .mean(None),
                )
            }),
        ),
        (
            "approx_ma_mean_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .mean(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_mean_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .mean(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_var_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .var(None, 0),
                )
            }),
        ),
        (
            "approx_ma_var_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .var(Some(0), 0),
                )
            }),
        ),
        (
            "approx_ma_var_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .var(Some(1), 0),
                )
            }),
        ),
        (
            "approx_ma_std_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .std(None, 0),
                )
            }),
        ),
        (
            "approx_ma_std_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .std(Some(0), 0),
                )
            }),
        ),
        (
            "approx_ma_std_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .std(Some(1), 0),
                )
            }),
        ),
        (
            "approx_ma_min_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .min(None),
                )
            }),
        ),
        (
            "approx_ma_min_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .min(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_min_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .min(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_max_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .max(None),
                )
            }),
        ),
        (
            "approx_ma_max_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .max(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_max_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .max(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_ptp_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .ptp(None),
                )
            }),
        ),
        (
            "approx_ma_ptp_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .ptp(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_ptp_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .ptp(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_median_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .median(None),
                )
            }),
        ),
        (
            "approx_ma_median_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .median(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_median_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .median(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_count_axis_None",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .count(None)
                .unwrap())
            }),
        ),
        (
            "approx_ma_argmax_axis_None",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .argmax(None)
                .unwrap())
            }),
        ),
        (
            "approx_ma_argmin_axis_None",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .argmin(None)
                .unwrap())
            }),
        ),
        (
            "approx_ma_cumsum_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .cumsum(None),
                )
            }),
        ),
        (
            "approx_ma_cumprod_axis_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .cumprod(None),
                )
            }),
        ),
        (
            "approx_ma_count_axis_0",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .count(Some(0))
                .unwrap())
            }),
        ),
        (
            "approx_ma_argmax_axis_0",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .argmax(Some(0))
                .unwrap())
            }),
        ),
        (
            "approx_ma_argmin_axis_0",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .argmin(Some(0))
                .unwrap())
            }),
        ),
        (
            "approx_ma_cumsum_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .cumsum(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_cumprod_axis_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .cumprod(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_count_axis_1",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .count(Some(1))
                .unwrap())
            }),
        ),
        (
            "approx_ma_argmax_axis_1",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .argmax(Some(1))
                .unwrap())
            }),
        ),
        (
            "approx_ma_argmin_axis_1",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .argmin(Some(1))
                .unwrap())
            }),
        ),
        (
            "approx_ma_cumsum_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .cumsum(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_cumprod_axis_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .cumprod(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_sum_allmasked_row",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, false, false, false],
                        &[2, 3],
                    )
                    .sum(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_sum_allmasked_none",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, true, true, true],
                        &[6],
                    )
                    .sum(None),
                )
            }),
        ),
        (
            "approx_ma_mean_allmasked_row",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, false, false, false],
                        &[2, 3],
                    )
                    .mean(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_mean_allmasked_none",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, true, true, true],
                        &[6],
                    )
                    .mean(None),
                )
            }),
        ),
        (
            "approx_ma_max_allmasked_row",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, false, false, false],
                        &[2, 3],
                    )
                    .max(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_max_allmasked_none",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, true, true, true],
                        &[6],
                    )
                    .max(None),
                )
            }),
        ),
        (
            "approx_ma_median_allmasked_row",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, false, false, false],
                        &[2, 3],
                    )
                    .median(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_median_allmasked_none",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, true, true, true],
                        &[6],
                    )
                    .median(None),
                )
            }),
        ),
        (
            "approx_ma_var_allmasked_row",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, false, false, false],
                        &[2, 3],
                    )
                    .var(Some(1), 0),
                )
            }),
        ),
        (
            "approx_ma_var_allmasked_none",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[true, true, true, true, true, true],
                        &[6],
                    )
                    .var(None, 0),
                )
            }),
        ),
        (
            "approx_ma_greater",
            Box::new(|| {
                mresf(ma::masked_greater(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    2.0,
                ))
            }),
        ),
        (
            "approx_ma_greater_equal",
            Box::new(|| {
                mresf(ma::masked_greater_equal(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    2.0,
                ))
            }),
        ),
        (
            "approx_ma_less",
            Box::new(|| {
                mresf(ma::masked_less(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    2.0,
                ))
            }),
        ),
        (
            "approx_ma_less_equal",
            Box::new(|| {
                mresf(ma::masked_less_equal(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    2.0,
                ))
            }),
        ),
        (
            "approx_ma_not_equal",
            Box::new(|| {
                mresf(ma::masked_not_equal(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    2.0,
                ))
            }),
        ),
        (
            "approx_ma_equal",
            Box::new(|| {
                mresf(ma::masked_equal(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    2.0,
                ))
            }),
        ),
        (
            "approx_ma_inside",
            Box::new(|| {
                mres(ma::masked_inside(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    1.5,
                    3.0,
                ))
            }),
        ),
        (
            "approx_ma_inside_swapped",
            Box::new(|| {
                mres(ma::masked_inside(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    3.0,
                    1.5,
                ))
            }),
        ),
        (
            "approx_ma_outside",
            Box::new(|| {
                mres(ma::masked_outside(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                    1.5,
                    3.0,
                ))
            }),
        ),
        (
            "approx_ma_invalid",
            Box::new(|| {
                mres(ma::masked_invalid(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]).data().copy(),
                ))
            }),
        ),
        (
            "approx_ma_values",
            Box::new(|| {
                mresf(ma::masked_values(
                    &mn(&[1.0, 1.1, 2.0, 1.1000001, 3.0, 1.1], &[6])
                        .data()
                        .copy(),
                    1.1,
                    1e-5,
                    1e-8,
                ))
            }),
        ),
        (
            "approx_ma_fix_invalid",
            Box::new(|| {
                mres(Ok(ma::fix_invalid(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]),
                    None,
                )))
            }),
        ),
        (
            "approx_ma_fix_invalid_fill",
            Box::new(|| {
                mres(Ok(ma::fix_invalid(
                    &mn(&[1.0, 2.0, 3.0, 2.0, 5.0, f64::NAN], &[6]),
                    Some(-1.0),
                )))
            }),
        ),
        (
            "approx_ma_filled_default",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .filled(None))
            }),
        ),
        (
            "approx_ma_filled_value",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .filled(Some(-5.0)))
            }),
        ),
        (
            "approx_ma_compressed",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .compressed())
            }),
        ),
        (
            "approx_ma_tolist",
            Box::new(|| {
                format!(
                    "[{}]",
                    mk_list(&mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6]
                    ))
                )
            }),
        ),
        (
            "approx_ma_fill_value_default",
            Box::new(|| default_fill().py_repr()),
        ),
        (
            "approx_ma_min_fill",
            Box::new(|| ma::minimum_fill_value::<f64>().py_repr()),
        ),
        (
            "approx_ma_max_fill",
            Box::new(|| ma::maximum_fill_value::<f64>().py_repr()),
        ),
        (
            "approx_ma_is_masked_true",
            Box::new(|| {
                mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .is_masked()
                .py_repr()
            }),
        ),
        (
            "approx_ma_is_masked_false",
            Box::new(|| {
                mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, false, false, false, false, false],
                    &[6],
                )
                .is_masked()
                .py_repr()
            }),
        ),
        (
            "approx_ma_count_masked_axis0",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .count_masked(Some(0))
                .unwrap())
            }),
        ),
        (
            "approx_ma_count_masked_all",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .count_masked(None)
                .unwrap())
            }),
        ),
        (
            "approx_ma_reshape",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .reshape(&[3, 2]),
                )
            }),
        ),
        (
            "approx_ma_transpose",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .t()))
            }),
        ),
        (
            "approx_ma_ravel",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .ravel()))
            }),
        ),
        (
            "approx_ma_take",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .take(&[0, 2, 5], None),
                )
            }),
        ),
        (
            "approx_ma_repeat",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .repeat(2, None),
                )
            }),
        ),
        (
            "approx_ma_sort_end",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .sort(0, true),
                )
            }),
        ),
        (
            "approx_ma_sort_start",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .sort(0, false),
                )
            }),
        ),
        (
            "approx_ma_argsort",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .argsort(0, true)
                .unwrap())
            }),
        ),
        (
            "approx_ma_concatenate",
            Box::new(|| {
                mres(ma::concatenate(
                    &[
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[6],
                        ),
                        &mk(
                            &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                            &[false, false, true, false, false, false],
                            &[6],
                        ),
                    ],
                    0,
                ))
            }),
        ),
        (
            "approx_ma_concatenate_nomask",
            Box::new(|| {
                mres(ma::concatenate(
                    &[
                        &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                        &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                    ],
                    0,
                ))
            }),
        ),
        (
            "approx_ma_average_weights",
            Box::new(|| {
                mres(ma::average(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    None,
                    Some(&f(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0])),
                ))
            }),
        ),
        (
            "approx_ma_average_plain",
            Box::new(|| {
                mres(ma::average(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    None,
                    None,
                ))
            }),
        ),
        (
            "approx_ma_clump_masked",
            Box::new(|| {
                pairs(ma::clump_masked(&mk(
                    &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[
                        false, false, true, true, false, true, false, false, false, true,
                    ],
                    &[10],
                )))
            }),
        ),
        (
            "approx_ma_clump_unmasked",
            Box::new(|| {
                pairs(ma::clump_unmasked(&mk(
                    &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[
                        false, false, true, true, false, true, false, false, false, true,
                    ],
                    &[10],
                )))
            }),
        ),
        (
            "approx_ma_flatnotmasked_edges",
            Box::new(|| {
                ma::flatnotmasked_edges(&mk(
                    &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[
                        true, true, false, false, false, false, false, false, true, true,
                    ],
                    &[10],
                ))
                .map_or(String::from("None"), |(a, b)| format!("[{a}, {b}]"))
            }),
        ),
        (
            "approx_ma_flatnotmasked_contiguous",
            Box::new(|| {
                pairs(ma::flatnotmasked_contiguous(&mk(
                    &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[
                        false, false, true, true, false, true, false, false, false, true,
                    ],
                    &[10],
                )))
            }),
        ),
        (
            "approx_ma_compress_rows",
            Box::new(|| {
                rep(&ma::compress_rows(&mk(
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[false, false, false, false, true, false, false, false, false],
                    &[3, 3],
                ))
                .unwrap())
            }),
        ),
        (
            "approx_ma_compress_cols",
            Box::new(|| {
                rep(&ma::compress_cols(&mk(
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[false, false, false, false, true, false, false, false, false],
                    &[3, 3],
                ))
                .unwrap())
            }),
        ),
        (
            "approx_ma_compress_rowcols",
            Box::new(|| {
                rep(&ma::compress_rowcols(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    None,
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_mask_rows",
            Box::new(|| {
                mres(ma::mask_rows(&mk(
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[false, false, false, false, true, false, false, false, false],
                    &[3, 3],
                )))
            }),
        ),
        (
            "approx_ma_mask_cols",
            Box::new(|| {
                mres(ma::mask_cols(&mk(
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[false, false, false, false, true, false, false, false, false],
                    &[3, 3],
                )))
            }),
        ),
        (
            "approx_ma_mask_rowcols",
            Box::new(|| {
                mres(ma::mask_rowcols(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    None,
                ))
            }),
        ),
        (
            "approx_ma_ediff1d",
            Box::new(|| {
                mres(ma::ediff1d(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_hstack",
            Box::new(|| {
                mres(ma::hstack(&[
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ]))
            }),
        ),
        (
            "approx_ma_vstack",
            Box::new(|| {
                mres(ma::vstack(&[
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ]))
            }),
        ),
        (
            "approx_ma_mask_or",
            Box::new(|| {
                rep(&ma::mask_or(
                    Some(&NdArray::from_values(vec![
                        false, true, false, false, false, true,
                    ])),
                    Some(&NdArray::from_values(vec![
                        false, false, true, false, false, false,
                    ])),
                    true,
                )
                .unwrap()
                .unwrap())
            }),
        ),
        (
            "approx_ma_make_mask_none",
            Box::new(|| {
                ma::make_mask(&NdArray::from_values(vec![false, false]), true)
                    .is_none()
                    .py_repr()
            }),
        ),
        (
            "approx_ma_getmaskarray_nomask",
            Box::new(|| {
                rep(&ma::getmaskarray(&mn(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_masked_all",
            Box::new(|| format!("[{}]", rep(&ma::masked_all::<f64>(&[2]).getmaskarray()))),
        ),
        ("approx_ma_harden", Box::new(|| hard_case())),
        ("approx_ma_soft_assign", Box::new(|| soft_case())),
        (
            "approx_ma_equal_masked",
            Box::new(|| {
                mresb(ma::equal(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_equal_nomask",
            Box::new(|| {
                mresb(ma::equal(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_not_equal_masked",
            Box::new(|| {
                mresb(ma::not_equal(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_not_equal_nomask",
            Box::new(|| {
                mresb(ma::not_equal(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_less_masked",
            Box::new(|| {
                mresb(ma::less(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_less_nomask",
            Box::new(|| {
                mresb(ma::less(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_less_equal_masked",
            Box::new(|| {
                mresb(ma::less_equal(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_less_equal_nomask",
            Box::new(|| {
                mresb(ma::less_equal(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_greater_masked",
            Box::new(|| {
                mresb(ma::greater(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_greater_nomask",
            Box::new(|| {
                mresb(ma::greater(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_greater_equal_masked",
            Box::new(|| {
                mresb(ma::greater_equal(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_greater_equal_nomask",
            Box::new(|| {
                mresb(ma::greater_equal(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_logical_and_masked",
            Box::new(|| {
                mresb(ma::logical_and(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_logical_and_nomask",
            Box::new(|| {
                mresb(ma::logical_and(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_logical_or_masked",
            Box::new(|| {
                mresb(ma::logical_or(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_logical_or_nomask",
            Box::new(|| {
                mresb(ma::logical_or(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_logical_xor_masked",
            Box::new(|| {
                mresb(ma::logical_xor(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_logical_xor_nomask",
            Box::new(|| {
                mresb(ma::logical_xor(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_logical_not_masked",
            Box::new(|| {
                mresb(ma::logical_not(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_logical_not_nomask",
            Box::new(|| {
                mresb(ma::logical_not(&mn(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_bitwise_and_masked",
            Box::new(|| {
                mresi(ma::bitwise_and(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_bitwise_or_masked",
            Box::new(|| {
                mresi(ma::bitwise_or(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_bitwise_xor_masked",
            Box::new(|| {
                mresi(ma::bitwise_xor(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_left_shift_masked",
            Box::new(|| {
                mresi(ma::left_shift(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_right_shift_masked",
            Box::new(|| {
                mresi(ma::right_shift(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_mod_masked",
            Box::new(|| {
                mres(ma::mod_(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_fmod_masked",
            Box::new(|| {
                mres(ma::fmod(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_fmod_nomask",
            Box::new(|| {
                mres(ma::fmod(
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                    &mn(&[2.0, 0.0, 3.0, -1.0, 5.0, 4.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_abs_masked",
            Box::new(|| {
                mres(ma::abs(&mk(
                    &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                    &[false, false, true, false, false, false],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_fn_amax",
            Box::new(|| {
                mres(ma::amax(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    None,
                ))
            }),
        ),
        (
            "approx_ma_fn_amin",
            Box::new(|| {
                mres(ma::amin(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    None,
                ))
            }),
        ),
        (
            "approx_ma_fn_product",
            Box::new(|| {
                mres(ma::product(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(1),
                ))
            }),
        ),
        (
            "approx_ma_fn_anomalies",
            Box::new(|| {
                mres(ma::anomalies(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(0),
                ))
            }),
        ),
        (
            "approx_ma_fn_alltrue",
            Box::new(|| {
                rep(&ma::alltrue(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    None,
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_fn_sometrue",
            Box::new(|| {
                rep(
                    &ma::sometrue(&mk(&[0.0, 1.0, 0.0], &[false, true, false], &[3]), None)
                        .unwrap(),
                )
            }),
        ),
        (
            "approx_ma_fn_all_axis",
            Box::new(|| {
                rep(&ma::all(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(1),
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_fn_any_axis",
            Box::new(|| {
                rep(&ma::any(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(0),
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_round",
            Box::new(|| {
                mres(Ok(ma::round(
                    &mk(
                        &[0.5, 1.5, 2.5, -0.5, 1.25, 2.675],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    1,
                )))
            }),
        ),
        (
            "approx_ma_round_even",
            Box::new(|| {
                mres(Ok(ma::round(
                    &mk(
                        &[0.5, 1.5, 2.5, -0.5, 3.5, 2.0],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    0,
                )))
            }),
        ),
        (
            "approx_ma_around",
            Box::new(|| {
                mres(Ok(ma::around(
                    &mk(
                        &[0.14, 1.26, 2.35, -0.55, 1.25, 2.0],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    1,
                )))
            }),
        ),
        (
            "approx_ma_clip",
            Box::new(|| {
                mres(Ok(ma::clip(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    0.0,
                    5.0,
                )))
            }),
        ),
        (
            "approx_ma_resize",
            Box::new(|| {
                mres(ma::resize(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &[2, 4],
                ))
            }),
        ),
        (
            "approx_ma_diagonal",
            Box::new(|| {
                mres(ma::diagonal(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    0,
                ))
            }),
        ),
        (
            "approx_ma_diagonal_off",
            Box::new(|| {
                mres(ma::diagonal(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    1,
                ))
            }),
        ),
        (
            "approx_ma_trace",
            Box::new(|| {
                ma::trace(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    0,
                )
                .unwrap()
                .py_repr()
            }),
        ),
        (
            "approx_ma_nonzero",
            Box::new(|| {
                format!(
                    "[{}]",
                    ma::nonzero(&mk(
                        &[0.0, 1.0, 2.0, 0.0, 3.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6]
                    ))
                    .unwrap()
                    .iter()
                    .map(|a| rep(a))
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "approx_ma_compress",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .compress(&[true, false, true, true, false, true], None),
                )
            }),
        ),
        (
            "approx_ma_expand_dims",
            Box::new(|| {
                mres(ma::expand_dims(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    0,
                ))
            }),
        ),
        (
            "approx_ma_atleast_2d",
            Box::new(|| {
                mres(Ok(ma::atleast_2d(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))))
            }),
        ),
        (
            "approx_ma_atleast_3d",
            Box::new(|| {
                mres(Ok(ma::atleast_3d(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))))
            }),
        ),
        (
            "approx_ma_atleast_1d",
            Box::new(|| {
                mres(Ok(ma::atleast_1d(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))))
            }),
        ),
        (
            "approx_ma_append_none",
            Box::new(|| {
                mres(ma::append(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[2, 3],
                    ),
                    None,
                ))
            }),
        ),
        (
            "approx_ma_append_axis",
            Box::new(|| {
                mres(ma::append(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[2, 3],
                    ),
                    Some(1),
                ))
            }),
        ),
        (
            "approx_ma_stack0",
            Box::new(|| {
                mres(ma::stack(
                    &[
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[6],
                        ),
                        &mk(
                            &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                            &[false, false, true, false, false, false],
                            &[6],
                        ),
                    ],
                    0,
                ))
            }),
        ),
        (
            "approx_ma_stack1",
            Box::new(|| {
                mres(ma::stack(
                    &[
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[6],
                        ),
                        &mk(
                            &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                            &[false, false, true, false, false, false],
                            &[6],
                        ),
                    ],
                    1,
                ))
            }),
        ),
        (
            "approx_ma_row_stack",
            Box::new(|| {
                mres(ma::row_stack(&[
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ]))
            }),
        ),
        (
            "approx_ma_column_stack",
            Box::new(|| {
                mres(ma::column_stack(&[
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ]))
            }),
        ),
        (
            "approx_ma_dstack",
            Box::new(|| {
                mres(ma::dstack(&[
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ]))
            }),
        ),
        (
            "approx_ma_hsplit",
            Box::new(|| {
                format!(
                    "[{}]",
                    ma::hsplit(
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[6]
                        ),
                        2
                    )
                    .unwrap()
                    .iter()
                    .map(|p| format!(
                        "[{}, {}]",
                        rep(&p.data().copy().map(|&v| sig12(v))),
                        rep(&p.getmaskarray())
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "approx_ma_diag_1d",
            Box::new(|| {
                mres(ma::diag(
                    &mk(&[1.0, 2.0, 3.0], &[false, true, false], &[3]),
                    0,
                ))
            }),
        ),
        (
            "approx_ma_diag_2d",
            Box::new(|| {
                mres(ma::diag(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    1,
                ))
            }),
        ),
        (
            "approx_ma_diagflat",
            Box::new(|| mres(ma::diagflat(&mk(&[1.0, 2.0], &[false, true], &[2]), 0))),
        ),
        (
            "approx_ma_identity",
            Box::new(|| mres(Ok(ma::identity::<f64>(3)))),
        ),
        (
            "approx_ma_arange",
            Box::new(|| mres(ma::arange(0.0, 5.0, 1.5))),
        ),
        (
            "approx_ma_zeros_like",
            Box::new(|| {
                mres(Ok(ma::zeros_like(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))))
            }),
        ),
        (
            "approx_ma_ones_like",
            Box::new(|| {
                mres(Ok(ma::ones_like(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))))
            }),
        ),
        (
            "approx_ma_fromfunction",
            Box::new(|| {
                mres(Ok(ma::fromfunction::<f64>(&[2, 3], |ix| {
                    (ix[0] * 3 + ix[1]) as f64
                })))
            }),
        ),
        (
            "approx_ma_where_masked_cond",
            Box::new(|| {
                mres(ma::where_(
                    &mkb(
                        &[true, false, true, true, false, false],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_unique",
            Box::new(|| {
                mres(ma::unique(&mk(
                    &[3.0, 1.0, 2.0, 3.0, 5.0, 1.0],
                    &[false, false, true, false, false, true],
                    &[6],
                )))
            }),
        ),
        (
            "approx_ma_unique_nomask",
            Box::new(|| mres(ma::unique(&mn(&[3.0, 1.0, 2.0, 3.0, 5.0, 1.0], &[6])))),
        ),
        (
            "approx_ma_union1d",
            Box::new(|| {
                mres(ma::union1d(
                    &mk(
                        &[3.0, 1.0, 2.0, 3.0, 5.0, 1.0],
                        &[false, false, true, false, false, true],
                        &[6],
                    ),
                    &mk(&[2.0, 5.0, 7.0, 5.0], &[false, false, false, true], &[4]),
                ))
            }),
        ),
        (
            "approx_ma_union1d_nomask",
            Box::new(|| {
                mres(ma::union1d(
                    &mn(&[3.0, 1.0, 2.0, 3.0, 5.0, 1.0], &[6]),
                    &mn(&[2.0, 5.0, 7.0, 5.0], &[4]),
                ))
            }),
        ),
        (
            "approx_ma_intersect1d",
            Box::new(|| {
                mres(ma::intersect1d(
                    &mk(
                        &[3.0, 1.0, 2.0, 3.0, 5.0, 1.0],
                        &[false, false, true, false, false, true],
                        &[6],
                    ),
                    &mk(&[2.0, 5.0, 7.0, 5.0], &[false, false, false, true], &[4]),
                ))
            }),
        ),
        (
            "approx_ma_intersect1d_nomask",
            Box::new(|| {
                mres(ma::intersect1d(
                    &mn(&[3.0, 1.0, 2.0, 3.0, 5.0, 1.0], &[6]),
                    &mn(&[2.0, 5.0, 7.0, 5.0], &[4]),
                ))
            }),
        ),
        (
            "approx_ma_setxor1d",
            Box::new(|| {
                mres(ma::setxor1d(
                    &mk(
                        &[3.0, 1.0, 2.0, 3.0, 5.0, 1.0],
                        &[false, false, true, false, false, true],
                        &[6],
                    ),
                    &mk(&[2.0, 5.0, 7.0, 5.0], &[false, false, false, true], &[4]),
                ))
            }),
        ),
        (
            "approx_ma_setxor1d_nomask",
            Box::new(|| {
                mres(ma::setxor1d(
                    &mn(&[3.0, 1.0, 2.0, 3.0, 5.0, 1.0], &[6]),
                    &mn(&[2.0, 5.0, 7.0, 5.0], &[4]),
                ))
            }),
        ),
        (
            "approx_ma_setdiff1d",
            Box::new(|| {
                mres(ma::setdiff1d(
                    &mk(
                        &[3.0, 1.0, 2.0, 3.0, 5.0, 1.0],
                        &[false, false, true, false, false, true],
                        &[6],
                    ),
                    &mk(&[2.0, 5.0, 7.0, 5.0], &[false, false, false, true], &[4]),
                ))
            }),
        ),
        (
            "approx_ma_setdiff1d_nomask",
            Box::new(|| {
                mres(ma::setdiff1d(
                    &mn(&[3.0, 1.0, 2.0, 3.0, 5.0, 1.0], &[6]),
                    &mn(&[2.0, 5.0, 7.0, 5.0], &[4]),
                ))
            }),
        ),
        (
            "approx_ma_in1d",
            Box::new(|| {
                mresb(ma::in1d(
                    &mk(
                        &[3.0, 1.0, 2.0, 3.0, 5.0, 1.0],
                        &[false, false, true, false, false, true],
                        &[6],
                    ),
                    &mk(&[2.0, 5.0, 7.0, 5.0], &[false, false, false, true], &[4]),
                    false,
                ))
            }),
        ),
        (
            "approx_ma_in1d_invert",
            Box::new(|| {
                mresb(ma::in1d(
                    &mk(
                        &[3.0, 1.0, 2.0, 3.0, 5.0, 1.0],
                        &[false, false, true, false, false, true],
                        &[6],
                    ),
                    &mk(&[2.0, 5.0, 7.0, 5.0], &[false, false, false, true], &[4]),
                    true,
                ))
            }),
        ),
        (
            "approx_ma_isin",
            Box::new(|| {
                mresb(ma::isin(
                    &mk(
                        &[3.0, 1.0, 2.0, 3.0, 5.0, 1.0],
                        &[false, false, true, false, false, true],
                        &[2, 3],
                    ),
                    &mk(&[2.0, 5.0, 7.0, 5.0], &[false, false, false, true], &[4]),
                    false,
                ))
            }),
        ),
        (
            "approx_ma_allequal_true",
            Box::new(|| {
                ma::allequal(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    true,
                )
                .unwrap()
                .py_repr()
            }),
        ),
        (
            "approx_ma_allequal_masked",
            Box::new(|| {
                ma::allequal(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    true,
                )
                .unwrap()
                .py_repr()
            }),
        ),
        (
            "approx_ma_allequal_nofill",
            Box::new(|| {
                ma::allequal(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    false,
                )
                .unwrap()
                .py_repr()
            }),
        ),
        (
            "approx_ma_allclose_true",
            Box::new(|| {
                ma::allclose(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[1.0, 9.9, -2.25, 9.0000001, 0.0, 3.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    true,
                    1e-5,
                    1e-8,
                )
                .unwrap()
                .py_repr()
            }),
        ),
        (
            "approx_ma_allclose_false",
            Box::new(|| {
                ma::allclose(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    true,
                    1e-5,
                    1e-8,
                )
                .unwrap()
                .py_repr()
            }),
        ),
        (
            "approx_ma_inner",
            Box::new(|| {
                format!(
                    "[{}]",
                    sig12(
                        ma::inner(
                            &mk(
                                &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                                &[false, true, false, false, false, true],
                                &[6]
                            ),
                            &mk(
                                &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                                &[false, false, true, false, false, false],
                                &[6]
                            )
                        )
                        .unwrap()
                        .data()
                        .to_vec()[0]
                    )
                    .py_repr()
                )
            }),
        ),
        (
            "approx_ma_outer",
            Box::new(|| {
                mres(ma::outer(
                    &mk(&[1.0, 4.0, -2.25], &[false, true, false], &[3]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                ))
            }),
        ),
        (
            "approx_ma_outer_nomask",
            Box::new(|| {
                mres(ma::outer(
                    &mn(&[1.0, 4.0, -2.25], &[3]),
                    &mn(&[2.0, 0.0, 3.0], &[3]),
                ))
            }),
        ),
        (
            "approx_ma_convolve_full",
            Box::new(|| {
                mres(ma::convolve(
                    &mk(&[1.0, 4.0, -2.25, 9.0], &[false, true, false, false], &[4]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                    ConvolveMode::Full,
                    true,
                ))
            }),
        ),
        (
            "approx_ma_correlate_full",
            Box::new(|| {
                mres(ma::correlate(
                    &mk(&[1.0, 4.0, -2.25, 9.0], &[false, true, false, false], &[4]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                    ConvolveMode::Full,
                    true,
                ))
            }),
        ),
        (
            "approx_ma_convolve_same",
            Box::new(|| {
                mres(ma::convolve(
                    &mk(&[1.0, 4.0, -2.25, 9.0], &[false, true, false, false], &[4]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                    ConvolveMode::Same,
                    true,
                ))
            }),
        ),
        (
            "approx_ma_correlate_same",
            Box::new(|| {
                mres(ma::correlate(
                    &mk(&[1.0, 4.0, -2.25, 9.0], &[false, true, false, false], &[4]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                    ConvolveMode::Same,
                    true,
                ))
            }),
        ),
        (
            "approx_ma_convolve_valid",
            Box::new(|| {
                mres(ma::convolve(
                    &mk(&[1.0, 4.0, -2.25, 9.0], &[false, true, false, false], &[4]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                    ConvolveMode::Valid,
                    true,
                ))
            }),
        ),
        (
            "approx_ma_correlate_valid",
            Box::new(|| {
                mres(ma::correlate(
                    &mk(&[1.0, 4.0, -2.25, 9.0], &[false, true, false, false], &[4]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                    ConvolveMode::Valid,
                    true,
                ))
            }),
        ),
        (
            "approx_ma_convolve_nopropagate",
            Box::new(|| {
                mres(ma::convolve(
                    &mk(&[1.0, 4.0, -2.25, 9.0], &[false, true, false, false], &[4]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                    ConvolveMode::Full,
                    false,
                ))
            }),
        ),
        (
            "approx_ma_vander",
            Box::new(|| {
                rep(
                    &ma::vander(&mk(&[1.0, 2.0, 3.0], &[false, true, false], &[3]), Some(3))
                        .unwrap(),
                )
            }),
        ),
        (
            "approx_ma_diff",
            Box::new(|| {
                mres(ma::diff(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    1,
                    -1,
                ))
            }),
        ),
        (
            "approx_ma_diff2",
            Box::new(|| {
                mres(ma::diff(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    2,
                    -1,
                ))
            }),
        ),
        (
            "approx_ma_cov",
            Box::new(|| {
                mres(ma::cov(
                    &mk(
                        &[1.0, 2.0, 4.0, 7.0, 3.0, 5.0, 6.0, 1.0, 2.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    true,
                    false,
                    None,
                ))
            }),
        ),
        (
            "approx_ma_cov_nomask",
            Box::new(|| {
                mres(ma::cov(
                    &mn(&[1.0, 2.0, 4.0, 7.0, 3.0, 5.0, 6.0, 1.0, 2.0], &[3, 3]),
                    true,
                    false,
                    None,
                ))
            }),
        ),
        (
            "approx_ma_cov_cols",
            Box::new(|| {
                mres(ma::cov(
                    &mk(
                        &[1.0, 2.0, 4.0, 7.0, 3.0, 5.0, 6.0, 1.0, 2.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    false,
                    false,
                    None,
                ))
            }),
        ),
        (
            "approx_ma_cov_bias",
            Box::new(|| {
                mres(ma::cov(
                    &mk(
                        &[1.0, 2.0, 4.0, 7.0, 3.0, 5.0, 6.0, 1.0, 2.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    true,
                    true,
                    None,
                ))
            }),
        ),
        (
            "approx_ma_corrcoef",
            Box::new(|| {
                mres(ma::corrcoef(
                    &mk(
                        &[1.0, 2.0, 4.0, 7.0, 3.0, 5.0, 6.0, 1.0, 2.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    true,
                ))
            }),
        ),
        (
            "approx_ma_polyfit",
            Box::new(|| {
                format!(
                    "[{}]",
                    ma::polyfit(
                        &mk(
                            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                            &[false, false, true, false, false, false],
                            &[6]
                        ),
                        &mk(
                            &[1.0, 3.1, 5.0, 7.2, 8.9, 11.1],
                            &[false, false, false, false, true, false],
                            &[6]
                        ),
                        1
                    )
                    .unwrap()
                    .coefficients
                    .to_vec()
                    .iter()
                    .map(|v| sig12(*v).py_repr())
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "approx_ma_apply_along_axis",
            Box::new(|| {
                mres(ma::apply_along_axis(
                    |v| v.sum(None).unwrap(),
                    1,
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_apply_over_axes",
            Box::new(|| {
                mres(ma::apply_over_axes(
                    |a, ax| a.sum(Some(ax)),
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    &[1],
                ))
            }),
        ),
        (
            "approx_ma_compress_nd",
            Box::new(|| {
                rep(&ma::compress_nd(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    None,
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_compress_nd_axis0",
            Box::new(|| {
                rep(&ma::compress_nd(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    ),
                    Some(&[0]),
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_notmasked_edges",
            Box::new(|| {
                let (f, l) = ma::notmasked_edges(
                    &mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[true, false, false, false, false, true, false, true, true],
                        &[3, 3],
                    ),
                    1,
                )
                .unwrap();
                format!(
                    "[[{}], [{}]]",
                    f.iter().map(|a| rep(a)).collect::<Vec<_>>().join(", "),
                    l.iter().map(|a| rep(a)).collect::<Vec<_>>().join(", ")
                )
            }),
        ),
        (
            "approx_ma_notmasked_contiguous",
            Box::new(|| {
                format!(
                    "[{}]",
                    ma::notmasked_contiguous(
                        &mk(
                            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                            &[true, false, false, false, false, true, false, true, true],
                            &[3, 3]
                        ),
                        1
                    )
                    .unwrap()
                    .into_iter()
                    .map(pairs)
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "approx_ma_ndenumerate",
            Box::new(|| {
                format!(
                    "[{}]",
                    ma::ndenumerate(
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[2, 3]
                        ),
                        true
                    )
                    .into_iter()
                    .map(|(i, v)| format!("[{:?}, {}]", i, v.unwrap().py_repr()))
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "approx_ma_mr_",
            Box::new(|| {
                mres(ma::mr_(&[
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ]))
            }),
        ),
        (
            "approx_ma_choose",
            Box::new(|| {
                mres(ma::choose(
                    &mki(
                        &[0, 1, 0, 1, 1, 0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                    &[
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[6],
                        ),
                        &mk(
                            &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                            &[false, false, true, false, false, false],
                            &[6],
                        ),
                    ],
                ))
            }),
        ),
        (
            "approx_ma_put",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                ma::put(&mut x, &[0, 1], &[5.0, 6.0]).unwrap();
                mr(&x)
            }),
        ),
        (
            "approx_ma_putmask",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                ma::putmask(
                    &mut x,
                    &[true, false, false, true, false, false],
                    &[5.0, 6.0, 7.0, 8.0, 9.0, 1.0],
                )
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "approx_ma_searchsorted",
            Box::new(|| {
                rep(&mn(&[1.0, 2.0, 4.0, 8.0], &[4])
                    .searchsorted(&f(&[0.5, 2.0, 5.0, 9.0]), false)
                    .unwrap())
            }),
        ),
        (
            "approx_ma_pow",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 2.0, -8.0, 0.0, 4.0, 9.0],
                        &[false, false, false, false, true, false],
                        &[6],
                    )
                    .pow(&mk(
                        &[2.0, 0.5, 0.3333333333333333, -1.0, 2.0, 0.5],
                        &[false, false, false, false, false, false],
                        &[6],
                    )),
                )
            }),
        ),
        (
            "approx_ma_op_add",
            Box::new(|| {
                mres(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ) + &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "approx_ma_op_sub",
            Box::new(|| {
                mres(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ) - &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "approx_ma_op_mul",
            Box::new(|| {
                mres(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ) * &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "approx_ma_op_div",
            Box::new(|| {
                mres(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ) / &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "approx_ma_op_neg",
            Box::new(|| {
                mres(-&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))
            }),
        ),
        (
            "approx_ma_op_scalar",
            Box::new(|| {
                mres(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ) * 2.5,
                )
            }),
        ),
        (
            "approx_ma_item",
            Box::new(|| mn(&[3.5], &[1]).item().unwrap().py_repr()),
        ),
        (
            "approx_ma_item_masked",
            Box::new(|| mk(&[3.5], &[true], &[1]).item().unwrap().py_repr()),
        ),
        (
            "approx_ma_fill_unmasked",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.fill(2.0);
                mr(&x)
            }),
        ),
        (
            "approx_ma_flat",
            Box::new(|| {
                format!(
                    "[{}]",
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3]
                    )
                    .flat()
                    .iter()
                    .map(PyRepr::py_repr)
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "approx_ma_real_imag",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .imag()))
            }),
        ),
        (
            "approx_ma_nbytes",
            Box::new(|| {
                mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .nbytes()
                .to_string()
            }),
        ),
        (
            "approx_ma_astype_f32",
            Box::new(|| {
                format!(
                    "[{}]",
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6]
                    )
                    .astype::<f32>()
                    .unwrap()
                    .tolist()
                    .iter()
                    .map(|v| v.map_or("None".to_string(), |x| f64::from(x).py_repr()))
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "ma_repr_1d",
            Box::new(|| {
                mk(&[1.0, 2.5, 3.0], &[false, true, false], &[3])
                    .repr()
                    .py_repr()
            }),
        ),
        (
            "ma_repr_1d_nomask",
            Box::new(|| mn(&[1.0, 2.5, 3.0], &[3]).repr().py_repr()),
        ),
        (
            "ma_repr_1d_all_masked",
            Box::new(|| {
                mk(&[1.0, 2.5, 3.0], &[true, true, true], &[3])
                    .repr()
                    .py_repr()
            }),
        ),
        (
            "ma_repr_2d",
            Box::new(|| {
                mk(
                    &[1.0, 2.5, 3.0, 4.0, 5.0, 6.0],
                    &[false, true, false, false, false, false],
                    &[2, 3],
                )
                .repr()
                .py_repr()
            }),
        ),
        (
            "ma_repr_2d_nomask",
            Box::new(|| {
                mn(&[1.0, 2.5, 3.0, 4.0, 5.0, 6.0], &[2, 3])
                    .repr()
                    .py_repr()
            }),
        ),
        (
            "ma_str_1d",
            Box::new(|| {
                mk(&[1.0, 2.5, 3.0], &[false, true, false], &[3])
                    .str()
                    .py_repr()
            }),
        ),
        (
            "ma_str_1d_nomask",
            Box::new(|| mn(&[1.0, 2.5, 3.0], &[3]).str().py_repr()),
        ),
        (
            "ma_str_2d",
            Box::new(|| {
                mk(
                    &[1.0, 2.5, 3.0, 4.0, 5.0, 6.0],
                    &[false, true, false, false, false, false],
                    &[2, 3],
                )
                .str()
                .py_repr()
            }),
        ),
        (
            "ma_len",
            Box::new(|| {
                mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .len()
                .to_string()
            }),
        ),
        (
            "ma_abs_method",
            Box::new(|| {
                mres(
                    mk(
                        &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                        &[false, false, true, false, false, false],
                        &[6],
                    )
                    .abs(),
                )
            }),
        ),
        (
            "ma_bool_one",
            Box::new(|| mn(&[2.0], &[1]).to_bool().unwrap().py_repr()),
        ),
        (
            "ma_float_one",
            Box::new(|| mn(&[2.5], &[1]).to_float().unwrap().py_repr()),
        ),
        (
            "ma_int_one",
            Box::new(|| mn(&[2.9], &[1]).to_int().unwrap().to_string()),
        ),
        (
            "ma_contains",
            Box::new(|| {
                format!(
                    "[{}, {}, {}]",
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6]
                    )
                    .contains(2.0)
                    .py_repr(),
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6]
                    )
                    .contains(4.0)
                    .py_repr(),
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6]
                    )
                    .contains(1.0)
                    .py_repr()
                )
            }),
        ),
        (
            "ma_iadd",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.iadd(&mk(
                    &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                    &[false, false, true, false, false, false],
                    &[6],
                ))
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "ma_isub",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.isub(&mk(
                    &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                    &[false, false, true, false, false, false],
                    &[6],
                ))
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "ma_imul",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.imul(&mk(
                    &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                    &[false, false, true, false, false, false],
                    &[6],
                ))
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "ma_itruediv",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.itruediv(&mk(
                    &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                    &[false, false, true, false, false, false],
                    &[6],
                ))
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "ma_ifloordiv",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.ifloordiv(&mk(
                    &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                    &[false, false, true, false, false, false],
                    &[6],
                ))
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "ma_rsub_scalar",
            Box::new(|| {
                mres(
                    10.0 - &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "ma_rdiv_scalar",
            Box::new(|| {
                mres(
                    10.0 / &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "ma_radd_scalar",
            Box::new(|| {
                mres(
                    10.0 + &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "ma_rmul_scalar",
            Box::new(|| {
                mres(
                    2.0 * &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "ma_floordiv_op",
            Box::new(|| {
                mres(ma::floor_divide(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "ma_divmod",
            Box::new(|| {
                let (q, m) = ma::divmod(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
                .unwrap();
                format!(
                    "[{}, {}, {}, {}]",
                    rep(&q.data().copy().map(|&v| sig12(v))),
                    rep(&q.getmaskarray()),
                    rep(&m.data().copy().map(|&v| sig12(v))),
                    rep(&m.getmaskarray())
                )
            }),
        ),
        (
            "ma_bit_and_op",
            Box::new(|| {
                mresi(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ) & &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "ma_bit_or_op",
            Box::new(|| {
                mresi(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ) | &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "ma_bit_xor_op",
            Box::new(|| {
                mresi(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ) ^ &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "ma_tobytes",
            Box::new(|| {
                mk(&[1.0, 4.0, -2.25], &[false, true, false], &[3])
                    .tobytes()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    .py_repr()
            }),
        ),
        (
            "ma_dtype",
            Box::new(|| {
                mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .dtype()
                .name()
                .to_string()
                .py_repr()
            }),
        ),
        (
            "ma_conjugate",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .conjugate()))
            }),
        ),
        (
            "ma_get_fill_value",
            Box::new(|| {
                mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .get_fill_value()
                .py_repr()
            }),
        ),
        (
            "ma_strides",
            Box::new(|| {
                format!(
                    "{:?}",
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3]
                    )
                    .strides()
                )
            }),
        ),
        (
            "approx_ma_angle",
            Box::new(|| {
                mres(Ok(ma::angle(
                    &mk(
                        &[0.5, -1.0, 2.0, 0.0, 1.0, -0.25],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                    false,
                )))
            }),
        ),
        (
            "approx_ma_m_max_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .max(None),
                )
            }),
        ),
        (
            "approx_ma_m_min_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .min(None),
                )
            }),
        ),
        (
            "approx_ma_m_mean_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .mean(None),
                )
            }),
        ),
        (
            "approx_ma_m_prod_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .prod(None),
                )
            }),
        ),
        (
            "approx_ma_m_ptp_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .ptp(None),
                )
            }),
        ),
        (
            "approx_ma_m_std_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .std(None, 0),
                )
            }),
        ),
        (
            "approx_ma_m_var_None",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .var(None, 0),
                )
            }),
        ),
        (
            "approx_ma_m_max_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .max(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_m_min_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .min(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_m_mean_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .mean(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_m_prod_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .prod(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_m_ptp_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .ptp(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_m_std_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .std(Some(0), 0),
                )
            }),
        ),
        (
            "approx_ma_m_var_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .var(Some(0), 0),
                )
            }),
        ),
        (
            "approx_ma_m_anom_0",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .anom(Some(0)),
                )
            }),
        ),
        (
            "approx_ma_m_max_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .max(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_m_min_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .min(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_m_mean_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .mean(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_m_prod_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .prod(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_m_ptp_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .ptp(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_m_std_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .std(Some(1), 0),
                )
            }),
        ),
        (
            "approx_ma_m_var_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .var(Some(1), 0),
                )
            }),
        ),
        (
            "approx_ma_m_anom_1",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .anom(Some(1)),
                )
            }),
        ),
        (
            "approx_ma_m_all",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .all(Some(1))
                .unwrap())
            }),
        ),
        (
            "approx_ma_m_any",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .any(Some(0))
                .unwrap())
            }),
        ),
        (
            "approx_ma_m_argsort",
            Box::new(|| {
                rep(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .argsort(1, true)
                .unwrap())
            }),
        ),
        (
            "approx_ma_m_clip",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .clip(0.0, 5.0)))
            }),
        ),
        (
            "approx_ma_m_compress",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .compress(&[true, false, true, true, false, true], None),
                )
            }),
        ),
        (
            "approx_ma_m_conj",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .conj()))
            }),
        ),
        (
            "approx_ma_m_copy",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .copy()))
            }),
        ),
        (
            "approx_ma_m_diagonal",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                        &[false, false, false, false, true, false, false, false, false],
                        &[3, 3],
                    )
                    .diagonal(0),
                )
            }),
        ),
        (
            "approx_ma_m_fill",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.fill(1.0);
                mr(&x)
            }),
        ),
        (
            "approx_ma_m_flatten",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .flatten()))
            }),
        ),
        (
            "approx_ma_m_harden",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.harden_mask();
                format!("[{}]", x.hardmask().py_repr())
            }),
        ),
        (
            "approx_ma_m_soften",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.harden_mask();
                x.soften_mask();
                format!("[{}]", x.hardmask().py_repr())
            }),
        ),
        (
            "approx_ma_m_iscontiguous",
            Box::new(|| {
                mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )
                .iscontiguous()
                .py_repr()
            }),
        ),
        (
            "approx_ma_m_nonzero",
            Box::new(|| {
                format!(
                    "[{}]",
                    mk(
                        &[0.0, 1.0, 2.0, 0.0, 3.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6]
                    )
                    .nonzero()
                    .unwrap()
                    .iter()
                    .map(|a| rep(a))
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "approx_ma_m_put",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.put(&[0, 1], &[5.0, 6.0]).unwrap();
                mr(&x)
            }),
        ),
        (
            "approx_ma_m_round",
            Box::new(|| {
                mres(Ok(mk(
                    &[0.14, 1.26, 2.35, -0.55, 1.25, 2.0],
                    &[false, true, false, false, false, false],
                    &[6],
                )
                .round(1)))
            }),
        ),
        (
            "approx_ma_m_set_fill_value",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.set_fill_value(-1.0);
                format!("[{}]", x.fill_value().py_repr())
            }),
        ),
        (
            "approx_ma_m_shrink_mask",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, false, false, false, false, false],
                    &[6],
                );
                x.shrink_mask();
                format!("[{}]", x.mask().is_none().py_repr())
            }),
        ),
        (
            "approx_ma_m_unshare_mask",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.unshare_mask();
                mr(&x)
            }),
        ),
        (
            "approx_ma_m_sort",
            Box::new(|| {
                let x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .sort(0, true)
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "approx_ma_m_squeeze",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .reshape(&[1, 2, 3])
                    .and_then(|a| a.squeeze(None)),
                )
            }),
        ),
        (
            "approx_ma_m_swapaxes",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .swapaxes(0, 1),
                )
            }),
        ),
        (
            "approx_ma_m_transpose",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .transpose(None),
                )
            }),
        ),
        (
            "approx_ma_m_trace",
            Box::new(|| {
                mk(
                    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    &[false, false, false, false, true, false, false, false, false],
                    &[3, 3],
                )
                .trace(0)
                .unwrap()
                .py_repr()
            }),
        ),
        (
            "approx_ma_m_view",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .view()))
            }),
        ),
        (
            "approx_ma_m_choose",
            Box::new(|| {
                mres(ma::MaskedArray::<f64>::choose(
                    &mki(
                        &[0, 1, 0, 1, 1, 0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                    &[
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[6],
                        ),
                        &mk(
                            &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                            &[false, false, true, false, false, false],
                            &[6],
                        ),
                    ],
                ))
            }),
        ),
        (
            "approx_ma_m_byteswap",
            Box::new(|| {
                mk(&[1.0, 4.0, -2.25], &[false, true, false], &[3])
                    .byteswap()
                    .unwrap()
                    .tobytes()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
                    .py_repr()
            }),
        ),
        (
            "approx_ma_m_tofile",
            Box::new(|| {
                name(
                    mk(&[1.0, 4.0, -2.25], &[false, true, false], &[3])
                        .tofile(std::env::temp_dir().join("num_rs_matofile.bin"), ""),
                )
            }),
        ),
        (
            "approx_ma_m_setmask",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.set_mask(Some(NdArray::from_values(vec![
                    true, false, false, false, false, false,
                ])))
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "approx_ma_m_copy_dunder",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .copy()))
            }),
        ),
        (
            "approx_ma_m_deepcopy_dunder",
            Box::new(|| {
                mres(Ok(mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                )
                .copy()))
            }),
        ),
        (
            "approx_ma_m_rdivmod",
            Box::new(|| {
                let s = ma::MaskedArray::new(NdArray::from_vec(vec![10.0], &[]).unwrap(), None)
                    .unwrap();
                let (q, _) = ma::divmod(
                    &s,
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
                .unwrap();
                format!(
                    "[{}, {}]",
                    rep(&q.data().copy().map(|&v| sig12(v))),
                    rep(&q.getmaskarray())
                )
            }),
        ),
        (
            "approx_ma_m_rmod_scalar",
            Box::new(|| {
                mres(
                    10.0 % &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "approx_ma_m_lshift_op",
            Box::new(|| {
                mresi(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ) << &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "approx_ma_m_rshift_op",
            Box::new(|| {
                mresi(
                    &mki(
                        &[12, 10, 7, 3, -8, 5],
                        &[false, true, false, false, false, false],
                        &[6],
                    ) >> &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "approx_ma_m_ilshift",
            Box::new(|| {
                let mut x = mki(
                    &[12, 10, 7, 3, -8, 5],
                    &[false, true, false, false, false, false],
                    &[6],
                );
                x.ilshift(&mki(
                    &[5, 3, 1, 2, 1, 2],
                    &[false, false, false, true, false, false],
                    &[6],
                ))
                .unwrap();
                format!(
                    "[{}, {}, {}]",
                    rep(x.data()),
                    rep(&x.getmaskarray()),
                    x.mask().is_none().py_repr()
                )
            }),
        ),
        (
            "approx_ma_m_irshift",
            Box::new(|| {
                let mut x = mki(
                    &[12, 10, 7, 3, -8, 5],
                    &[false, true, false, false, false, false],
                    &[6],
                );
                x.irshift(&mki(
                    &[5, 3, 1, 2, 1, 2],
                    &[false, false, false, true, false, false],
                    &[6],
                ))
                .unwrap();
                format!(
                    "[{}, {}, {}]",
                    rep(x.data()),
                    rep(&x.getmaskarray()),
                    x.mask().is_none().py_repr()
                )
            }),
        ),
        (
            "approx_ma_m_imod",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.imod(&mk(
                    &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                    &[false, false, true, false, false, false],
                    &[6],
                ))
                .unwrap();
                mr(&x)
            }),
        ),
        (
            "approx_ma_m_rlshift",
            Box::new(|| {
                mresi({
                    let s =
                        ma::MaskedArray::new(NdArray::from_vec(vec![3_i64], &[]).unwrap(), None)
                            .unwrap();
                    &s << &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    )
                })
            }),
        ),
        (
            "approx_ma_m_rrshift",
            Box::new(|| {
                mresi({
                    let s =
                        ma::MaskedArray::new(NdArray::from_vec(vec![100_i64], &[]).unwrap(), None)
                            .unwrap();
                    &s >> &mki(
                        &[5, 3, 1, 2, 1, 2],
                        &[false, false, false, true, false, false],
                        &[6],
                    )
                })
            }),
        ),
        (
            "approx_ma_m_eq_op",
            Box::new(|| {
                mresb(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .cmp_eq(&mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    )),
                )
            }),
        ),
        (
            "approx_ma_m_ne_op",
            Box::new(|| {
                mresb(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .cmp_ne(&mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    )),
                )
            }),
        ),
        (
            "approx_ma_m_lt_op",
            Box::new(|| {
                mresb(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .cmp_lt(&mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    )),
                )
            }),
        ),
        (
            "approx_ma_m_le_op",
            Box::new(|| {
                mresb(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .cmp_le(&mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    )),
                )
            }),
        ),
        (
            "approx_ma_m_gt_op",
            Box::new(|| {
                mresb(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .cmp_gt(&mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    )),
                )
            }),
        ),
        (
            "approx_ma_m_ge_op",
            Box::new(|| {
                mresb(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    )
                    .cmp_ge(&mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    )),
                )
            }),
        ),
        (
            "approx_ma_m_mod_op",
            Box::new(|| {
                mres(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ) % &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                )
            }),
        ),
        (
            "approx_ma_f_anom",
            Box::new(|| {
                mres(ma::anom(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(1),
                ))
            }),
        ),
        (
            "approx_ma_f_argmax",
            Box::new(|| {
                rep(&ma::argmax(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(1),
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_f_argmin",
            Box::new(|| {
                rep(&ma::argmin(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(1),
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_f_asanyarray",
            Box::new(|| {
                mres(Ok(ma::asanyarray(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))))
            }),
        ),
        (
            "approx_ma_f_asarray",
            Box::new(|| {
                mres(Ok(ma::asarray(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))))
            }),
        ),
        (
            "approx_ma_f_common_fill_value",
            Box::new(|| {
                format!(
                    "[{}]",
                    ma::common_fill_value(
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[6]
                        ),
                        &mk(
                            &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                            &[false, false, true, false, false, false],
                            &[6]
                        )
                    )
                    .unwrap()
                    .py_repr()
                )
            }),
        ),
        (
            "approx_ma_f_compressed",
            Box::new(|| {
                rep(&ma::compressed(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                )))
            }),
        ),
        (
            "approx_ma_f_copy",
            Box::new(|| {
                mres(Ok(ma::copy(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))))
            }),
        ),
        (
            "approx_ma_f_count",
            Box::new(|| {
                rep(&ma::count(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(1),
                )
                .unwrap())
            }),
        ),
        (
            "approx_ma_f_cumprod",
            Box::new(|| {
                mres(ma::cumprod(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(1),
                ))
            }),
        ),
        (
            "approx_ma_f_cumsum",
            Box::new(|| {
                mres(ma::cumsum(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(0),
                ))
            }),
        ),
        (
            "approx_ma_f_dot",
            Box::new(|| {
                format!(
                    "[{}]",
                    rep(&ma::dot(
                        &mk(
                            &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                            &[false, true, false, false, false, true],
                            &[2, 3]
                        ),
                        &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3])
                    )
                    .unwrap()
                    .data()
                    .copy()
                    .map(|&v| sig12(v)))
                )
            }),
        ),
        (
            "approx_ma_f_empty",
            Box::new(|| format!("{:?}", ma::empty::<f64>(&[2, 3]).shape())),
        ),
        (
            "approx_ma_f_empty_like",
            Box::new(|| {
                format!(
                    "{:?}",
                    ma::empty_like(&mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3]
                    ))
                    .shape()
                )
            }),
        ),
        (
            "approx_ma_f_filled",
            Box::new(|| {
                rep(&ma::filled(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    Some(-1.0),
                ))
            }),
        ),
        (
            "approx_ma_f_frombuffer",
            Box::new(|| {
                rep(&ma::frombuffer(&f(&[1.5, 2.5]).tobytes(), None, 0)
                    .unwrap()
                    .data()
                    .copy())
            }),
        ),
        (
            "approx_ma_f_harden_mask",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                ma::harden_mask(&mut x);
                format!("[{}]", x.hardmask().py_repr())
            }),
        ),
        (
            "approx_ma_f_soften_mask",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                x.harden_mask();
                ma::soften_mask(&mut x);
                format!("[{}]", x.hardmask().py_repr())
            }),
        ),
        (
            "approx_ma_f_isMA",
            Box::new(|| {
                ma::is_ma(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))
                .py_repr()
            }),
        ),
        (
            "approx_ma_f_isMaskedArray",
            Box::new(|| {
                ma::is_masked_array(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))
                .py_repr()
            }),
        ),
        (
            "approx_ma_f_isarray",
            Box::new(|| {
                ma::isarray(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                ))
                .py_repr()
            }),
        ),
        (
            "approx_ma_f_is_mask",
            Box::new(|| ma::is_mask(&NdArray::from_values(vec![true, false])).py_repr()),
        ),
        (
            "approx_ma_f_make_mask_none",
            Box::new(|| rep(&ma::make_mask_none(&[2, 3]))),
        ),
        (
            "approx_ma_f_masked_all_like",
            Box::new(|| {
                rep(&ma::masked_all_like(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                ))
                .getmaskarray())
            }),
        ),
        (
            "approx_ma_f_masked_object",
            Box::new(|| mres(ma::masked_object(&f(&[1.0, 2.0, 3.0]), 2.0))),
        ),
        (
            "approx_ma_f_masked_where",
            Box::new(|| {
                mres(ma::masked_where(
                    &NdArray::from_values(vec![true, false, false, true, false, false]),
                    &mn(&[1.0, 4.0, -2.25, 9.0, 0.0, 16.0], &[6]),
                ))
            }),
        ),
        (
            "approx_ma_f_ndim",
            Box::new(|| {
                ma::ndim(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                ))
                .to_string()
            }),
        ),
        (
            "approx_ma_f_power",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 2.0, -8.0, 0.0, 4.0, 9.0],
                        &[false, false, false, false, true, false],
                        &[6],
                    )
                    .pow(&mk(
                        &[2.0, 0.5, 0.3333333333333333, -1.0, 2.0, 0.5],
                        &[false, false, false, false, false, false],
                        &[6],
                    )),
                )
            }),
        ),
        (
            "approx_ma_f_ravel",
            Box::new(|| {
                mres(Ok(ma::ravel(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                ))))
            }),
        ),
        (
            "approx_ma_f_repeat",
            Box::new(|| {
                mres(ma::repeat(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    2,
                    None,
                ))
            }),
        ),
        (
            "approx_ma_f_reshape",
            Box::new(|| {
                mres(ma::reshape(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    &[3, 2],
                ))
            }),
        ),
        (
            "approx_ma_f_round_",
            Box::new(|| {
                mres(Ok(ma::round(
                    &mk(
                        &[0.5, 1.5, 2.5, -0.5, 3.5, 2.0],
                        &[false, true, false, false, false, false],
                        &[6],
                    ),
                    0,
                )))
            }),
        ),
        (
            "approx_ma_f_set_fill_value",
            Box::new(|| {
                let mut x = mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[6],
                );
                ma::set_fill_value(&mut x, -7.0);
                format!("[{}]", x.fill_value().py_repr())
            }),
        ),
        (
            "approx_ma_f_shape",
            Box::new(|| {
                format!(
                    "{:?}",
                    ma::shape(&mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3]
                    ))
                )
            }),
        ),
        (
            "approx_ma_f_size",
            Box::new(|| {
                ma::size(&mk(
                    &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                    &[false, true, false, false, false, true],
                    &[2, 3],
                ))
                .to_string()
            }),
        ),
        (
            "approx_ma_f_squeeze",
            Box::new(|| {
                mres(
                    mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    )
                    .reshape(&[1, 2, 3])
                    .and_then(|a| ma::squeeze(&a, None)),
                )
            }),
        ),
        (
            "approx_ma_f_swapaxes",
            Box::new(|| {
                mres(ma::swapaxes(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    0,
                    1,
                ))
            }),
        ),
        (
            "approx_ma_f_take",
            Box::new(|| {
                mres(ma::take(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &[0, 2, 5],
                    None,
                ))
            }),
        ),
        (
            "approx_ma_f_transpose",
            Box::new(|| {
                mres(ma::transpose(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[2, 3],
                    ),
                    None,
                ))
            }),
        ),
        (
            "approx_ma_f_zeros",
            Box::new(|| mres(Ok(ma::zeros::<f64>(&[2, 3])))),
        ),
        (
            "approx_ma_f_ones",
            Box::new(|| mres(Ok(ma::ones::<f64>(&[2, 3])))),
        ),
        (
            "approx_ma_f_innerproduct",
            Box::new(|| {
                format!(
                    "[{}]",
                    sig12(
                        ma::innerproduct(
                            &mk(
                                &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                                &[false, true, false, false, false, true],
                                &[6]
                            ),
                            &mk(
                                &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                                &[false, false, true, false, false, false],
                                &[6]
                            )
                        )
                        .unwrap()
                        .data()
                        .to_vec()[0]
                    )
                    .py_repr()
                )
            }),
        ),
        (
            "approx_ma_f_outerproduct",
            Box::new(|| {
                mres(ma::outerproduct(
                    &mk(&[1.0, 4.0, -2.25], &[false, true, false], &[3]),
                    &mk(&[2.0, 0.0, 3.0], &[false, false, true], &[3]),
                ))
            }),
        ),
        (
            "approx_ma_f_arctan2",
            Box::new(|| {
                mres(ma::arctan2(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_f_hypot",
            Box::new(|| {
                mres(ma::hypot(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_f_true_divide",
            Box::new(|| {
                mres(ma::true_divide(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_f_maximum",
            Box::new(|| {
                mres(ma::maximum(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
        (
            "approx_ma_f_minimum",
            Box::new(|| {
                mres(ma::minimum(
                    &mk(
                        &[1.0, 4.0, -2.25, 9.0, 0.0, 16.0],
                        &[false, true, false, false, false, true],
                        &[6],
                    ),
                    &mk(
                        &[2.0, 0.0, 3.0, -1.0, 5.0, 4.0],
                        &[false, false, true, false, false, false],
                        &[6],
                    ),
                ))
            }),
        ),
    ]
}
