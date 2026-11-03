//! `lib` against NumPy: the cases of `tests/golden/cases/lib.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::lib::{array_utils, format, scimath, stride_tricks};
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

fn stride_hex(b: &[u8]) -> String {
    format!(
        "'{}'",
        b.iter().map(|x| format!("{x:02x}")).collect::<String>()
    )
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "lib_normalize_axis_index",
            Box::new(|| {
                let r: Vec<usize> = [-1, 0, -3]
                    .iter()
                    .map(|&a| array_utils::normalize_axis_index(a, 3, None).unwrap())
                    .collect();
                format!("{r:?}")
            }),
        ),
        (
            "lib_normalize_axis_index_error",
            Box::new(|| name(array_utils::normalize_axis_index(3, 3, None))),
        ),
        (
            "lib_normalize_axis_index_error_text",
            Box::new(|| {
                array_utils::normalize_axis_index(5, 2, Some("sum"))
                    .map_or_else(|e| e.message().to_string(), |_| String::new())
                    .py_repr()
            }),
        ),
        (
            "lib_normalize_axis_tuple",
            Box::new(|| {
                format!(
                    "{:?}",
                    array_utils::normalize_axis_tuple(&[0, -1], 3, None, false).unwrap()
                )
            }),
        ),
        (
            "lib_normalize_axis_tuple_repeated",
            Box::new(|| name(array_utils::normalize_axis_tuple(&[0, -3], 3, None, false))),
        ),
        (
            "lib_normalize_axis_tuple_repeated_ok",
            Box::new(|| {
                format!(
                    "{:?}",
                    array_utils::normalize_axis_tuple(&[0, -3], 3, None, true).unwrap()
                )
            }),
        ),
        (
            "lib_sliding_window_1d",
            Box::new(|| {
                rep(
                    &stride_tricks::sliding_window_view(&arange(0_i64, 6, 1).unwrap(), &[3], None)
                        .unwrap(),
                )
            }),
        ),
        (
            "lib_sliding_window_2d",
            Box::new(|| {
                rep(&stride_tricks::sliding_window_view(
                    &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(),
                    &[2, 2],
                    None,
                )
                .unwrap())
            }),
        ),
        (
            "lib_sliding_window_axis",
            Box::new(|| {
                rep(&stride_tricks::sliding_window_view(
                    &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(),
                    &[2],
                    Some(&[1]),
                )
                .unwrap())
            }),
        ),
        (
            "lib_sliding_window_shape",
            Box::new(|| {
                format!(
                    "{:?}",
                    stride_tricks::sliding_window_view(&zeros::<f64>(&[5, 6, 7]), &[2, 3, 4], None)
                        .unwrap()
                        .shape()
                )
            }),
        ),
        (
            "lib_sliding_window_too_big",
            Box::new(|| {
                name(stride_tricks::sliding_window_view(
                    &arange(0_i64, 3, 1).unwrap(),
                    &[5],
                    None,
                ))
            }),
        ),
        (
            "lib_sliding_window_mismatch",
            Box::new(|| {
                name(stride_tricks::sliding_window_view(
                    &arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap(),
                    &[2],
                    None,
                ))
            }),
        ),
        (
            "lib_sliding_window_shares",
            Box::new(|| {
                let a = arange(0_i64, 6, 1).unwrap();
                let v = stride_tricks::sliding_window_view(&a, &[3], None).unwrap();
                shares_memory(&a, &v).py_repr()
            }),
        ),
        (
            "lib_as_strided",
            Box::new(|| {
                rep(&stride_tricks::as_strided(
                    &arange(0_i64, 6, 1).unwrap(),
                    Some(&[2, 3]),
                    Some(&[24, 8]),
                )
                .unwrap())
            }),
        ),
        (
            "lib_as_strided_overlap",
            Box::new(|| {
                rep(&stride_tricks::as_strided(
                    &arange(0_i64, 5, 1).unwrap(),
                    Some(&[3, 3]),
                    Some(&[8, 8]),
                )
                .unwrap())
            }),
        ),
        (
            "lib_as_strided_default",
            Box::new(|| {
                rep(&stride_tricks::as_strided(&arange(0_i64, 4, 1).unwrap(), None, None).unwrap())
            }),
        ),
        (
            "lib_format_magic",
            Box::new(|| stride_hex(&format::magic(1, 0))),
        ),
        (
            "lib_format_read_magic",
            Box::new(|| {
                let bytes = format::write_array(&arange(0_i64, 3, 1).unwrap());
                let (a, b) = format::read_magic(&bytes).unwrap();
                format!("[{a}, {b}]")
            }),
        ),
        (
            "lib_format_roundtrip",
            Box::new(|| {
                rep(&format::read_array::<f64>(&format::write_array(
                    &arange(0.0, 4.0, 1.0).unwrap().reshape(&[2, 2]).unwrap(),
                ))
                .unwrap())
            }),
        ),
        (
            "lib_format_bad_magic",
            Box::new(|| name(format::read_magic(b"hello world"))),
        ),
        (
            "lib_scimath_sqrt",
            Box::new(|| {
                let z = scimath::sqrt(&f(&[-4.0]));
                match z {
                    RealOrComplex::Complex(c) => {
                        let v = c.to_vec()[0];
                        format!("[{}, {}]", v.re.py_repr(), v.im.py_repr())
                    }
                    RealOrComplex::Real(_) => String::from("real"),
                }
            }),
        ),
    ]
}
