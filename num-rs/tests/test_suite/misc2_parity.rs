//! `misc2` against NumPy: the cases of `tests/golden/cases/misc2.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::prelude::*;
use num_rs::{ErrMode, RealOrComplex};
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

/// Floats to 12 significant digits, as the Python side rounds them.
fn sgr(a: NdArray<f64>) -> String {
    rep(&a.map(|&v| format!("{v:.11e}").parse::<f64>().unwrap_or(v)))
}

fn f23() -> NdArray<f64> {
    NdArray::from_vec(vec![1.5, 2.0, 3.0, 4.0, 5.5, 6.0], &[2, 3]).unwrap()
}

pub fn cases() -> Vec<Case> {
    vec![
        ("api_asarray", Box::new(|| rep(&asarray(&f23())))),
        ("api_asanyarray", Box::new(|| rep(&asanyarray(&f23())))),
        (
            "api_ascontiguousarray",
            Box::new(|| rep(&ascontiguousarray(&f23().t()))),
        ),
        ("api_copy", Box::new(|| rep(&copy(&f23())))),
        ("api_ravel", Box::new(|| rep(&ravel(&f23())))),
        ("api_reshape", Box::new(|| arr(reshape(&f23(), &[3, 2])))),
        ("api_shape", Box::new(|| format!("{:?}", shape(&f23())))),
        ("api_size", Box::new(|| size(&f23()).to_string())),
        ("api_ndim", Box::new(|| ndim(&f23()).to_string())),
        (
            "api_squeeze",
            Box::new(|| {
                format!(
                    "({},)",
                    squeeze(&zeros::<f64>(&[1, 3, 1]), None).unwrap().shape()[0]
                )
            }),
        ),
        ("api_swapaxes", Box::new(|| arr(swapaxes(&f23(), 0, 1)))),
        ("api_transpose", Box::new(|| arr(transpose(&f23(), None)))),
        ("api_ones_like", Box::new(|| rep(&ones_like(&f23())))),
        (
            "api_empty_like",
            Box::new(|| format!("{:?}", empty_like(&f23()).shape())),
        ),
        (
            "api_empty",
            Box::new(|| format!("{:?}", empty::<f64>(&[2, 3]).shape())),
        ),
        ("api_astype", Box::new(|| arr(astype::<f64, i32>(&f23())))),
        (
            "api_real",
            Box::new(|| {
                rep(&real(&NdArray::from_values(vec![
                    Complex::new(1.0, 2.0),
                    Complex::new(3.0, -4.0),
                ])))
            }),
        ),
        (
            "api_imag",
            Box::new(|| {
                rep(&imag(&NdArray::from_values(vec![
                    Complex::new(1.0, 2.0),
                    Complex::new(3.0, -4.0),
                ])))
            }),
        ),
        (
            "api_real_if_close",
            Box::new(|| {
                match real_if_close(
                    &NdArray::from_values(vec![Complex::new(1.0, 1e-14), Complex::new(2.0, 0.0)]),
                    100.0,
                ) {
                    RealOrComplex::Real(a) => rep(&a),
                    RealOrComplex::Complex(_) => "complex".to_string(),
                }
            }),
        ),
        (
            "api_angle",
            Box::new(|| {
                rep(&angle(
                    &NdArray::from_values(vec![
                        Complex::new(1.0, 1.0),
                        Complex::new(-1.0, 0.0),
                        Complex::new(0.0, -2.0),
                    ]),
                    false,
                ))
            }),
        ),
        (
            "api_sort_complex",
            Box::new(|| {
                let s = sort_complex(&NdArray::from_values(vec![
                    Complex::new(3.0, 1.0),
                    Complex::new(1.0, 2.0),
                    Complex::new(1.0, 1.0),
                    Complex::new(2.0, 0.0),
                ]))
                .unwrap();
                format!("({}, {})", rep(&s.map(|z| z.re)), rep(&s.map(|z| z.im)))
            }),
        ),
        (
            "api_may_share_memory",
            Box::new(|| {
                let a = arange(0.0, 6.0, 1.0).unwrap();
                let tail = a.slice(&[Idx::range(1, 6)]).unwrap();
                format!(
                    "[{}, {}]",
                    may_share_memory(&a, &tail).py_repr(),
                    may_share_memory(&a, &a.copy()).py_repr()
                )
            }),
        ),
        (
            "api_unique_values",
            Box::new(|| rep(&unique_values(&f(&[3.0, 1.0, 2.0, 3.0, 1.0])))),
        ),
        (
            "approx_api_acos",
            Box::new(|| sgr(arccos(&f(&[0.25, -0.5, 0.75])))),
        ),
        (
            "approx_api_asinh",
            Box::new(|| sgr(arcsinh(&f(&[0.25, -0.5, 0.75])))),
        ),
        (
            "approx_api_atan",
            Box::new(|| sgr(arctan(&f(&[0.25, -0.5, 0.75])))),
        ),
        (
            "approx_api_atanh",
            Box::new(|| sgr(arctanh(&f(&[0.25, -0.5, 0.75])))),
        ),
        (
            "api_bitwise_not",
            Box::new(|| rep(&invert(&NdArray::from_values(vec![0_i64, 1, -3, 255])))),
        ),
        (
            "api_conj",
            Box::new(|| {
                let c = conj(&NdArray::from_values(vec![
                    Complex::new(1.0, 2.0),
                    Complex::new(3.0, -4.0),
                ]));
                format!("({}, {})", rep(&c.map(|z| z.re)), rep(&c.map(|z| z.im)))
            }),
        ),
        (
            "api_conjugate",
            Box::new(|| {
                let c = conjugate(&NdArray::from_values(vec![
                    Complex::new(1.0, 2.0),
                    Complex::new(3.0, -4.0),
                ]));
                format!("({}, {})", rep(&c.map(|z| z.re)), rep(&c.map(|z| z.im)))
            }),
        ),
        (
            "api_array2string",
            Box::new(|| array2string(&f23(), None, ", ", "", "").py_repr()),
        ),
        ("api_array_repr", Box::new(|| array_repr(&f23()).py_repr())),
        (
            "api_array_repr_int",
            Box::new(|| array_repr(&NdArray::from_values(vec![0_i64, 1, 2, 3, 4])).py_repr()),
        ),
        ("api_array_str", Box::new(|| array_str(&f23()).py_repr())),
        (
            "api_get_printoptions",
            Box::new(|| {
                let o = get_printoptions();
                format!(
                    "[{}, {}, {}, {}, {}, {}, {}, '-', 'maxprec']",
                    o.precision,
                    o.threshold,
                    o.edgeitems,
                    o.linewidth,
                    o.suppress.py_repr(),
                    o.nanstr.py_repr(),
                    o.infstr.py_repr()
                )
            }),
        ),
        (
            "api_set_printoptions",
            Box::new(|| {
                let old = get_printoptions();
                let mut o = old.clone();
                o.precision = 3;
                set_printoptions(o);
                let t = array_repr(&f(&[1.23456789, 2.0]));
                set_printoptions(old);
                t.py_repr()
            }),
        ),
        (
            "api_geterr",
            Box::new(|| {
                let e = geterr();
                format!(
                    "[{}]",
                    [e.divide, e.over, e.under, e.invalid]
                        .iter()
                        .map(|m| match m {
                            ErrMode::Ignore => "ignore",
                            ErrMode::Warn => "warn",
                            ErrMode::Raise => "raise",
                            ErrMode::Call => "call",
                            ErrMode::Print => "print",
                            ErrMode::Log => "log",
                        }
                        .py_repr())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "api_seterr",
            Box::new(|| {
                let old = seterr(
                    Some(ErrMode::Ignore),
                    None,
                    None,
                    Some(ErrMode::Raise),
                    None,
                );
                let e = geterr();
                let t = format!(
                    "[{}]",
                    [e.divide, e.under]
                        .iter()
                        .map(|m| match m {
                            ErrMode::Ignore => "ignore",
                            ErrMode::Raise => "raise",
                            _ => "other",
                        }
                        .py_repr())
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                seterr(Some(old.divide), None, None, None, None);
                seterr(
                    None,
                    None,
                    Some(old.over),
                    Some(old.under),
                    Some(old.invalid),
                );
                t
            }),
        ),
        ("api_geterrcall", Box::new(|| (!geterrcall()).py_repr())),
        (
            "api_seterrcall",
            Box::new(|| {
                let old = seterrcall(Some(Box::new(|_, _| {})));
                let t = (!geterrcall()).py_repr();
                seterrcall(old);
                t
            }),
        ),
        ("api_getbufsize", Box::new(|| getbufsize().to_string())),
        (
            "api_setbufsize",
            Box::new(|| {
                let old = setbufsize(16384);
                let t = format!("[{}, {}]", old, getbufsize());
                setbufsize(old);
                t
            }),
        ),
        (
            "api_fromfile",
            Box::new(|| {
                let p = std::env::temp_dir()
                    .join(format!("num_rs_fromfile_{}.bin", std::process::id()));
                f(&[1.5, 2.5, -3.0]).tofile(&p, "").unwrap();
                let a = fromfile::<f64>(&p, None, "", 0).unwrap();
                let _ = std::fs::remove_file(&p);
                rep(&a)
            }),
        ),
    ]
}
