//! `exceptions` against NumPy: the cases of `tests/golden/cases/exceptions.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::dtype::DType;
use num_rs::error::NumError;
use num_rs::exceptions::*;
use num_rs::prelude::*;
use num_rs::{__version__, iterable, version};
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
            "exceptions_axis_error",
            Box::new(|| AxisError::new(2, 1).to_string().py_repr()),
        ),
        (
            "exceptions_axis_error_negative",
            Box::new(|| AxisError::new(-3, 2).to_string().py_repr()),
        ),
        (
            "exceptions_axis_error_prefix",
            Box::new(|| AxisError::with_prefix(2, 1, "sum").to_string().py_repr()),
        ),
        (
            "exceptions_axis_error_fields",
            Box::new(|| {
                let e = AxisError::new(5, 3);
                format!("[{}, {}]", e.axis, e.ndim)
            }),
        ),
        (
            "exceptions_axis_error_from",
            Box::new(|| NumError::from(AxisError::new(1, 1)).kind().name().py_repr()),
        ),
        (
            "exceptions_dtype_promotion",
            Box::new(|| {
                DTypePromotionError::new("cannot promote")
                    .to_string()
                    .py_repr()
            }),
        ),
        (
            "exceptions_too_hard",
            Box::new(|| TooHardError::new("too hard").to_string().py_repr()),
        ),
        (
            "exceptions_complex_warning",
            Box::new(|| ComplexWarning::new("lost").to_string().py_repr()),
        ),
        (
            "exceptions_visible_deprecation",
            Box::new(|| VisibleDeprecationWarning::new("old").to_string().py_repr()),
        ),
        (
            "exceptions_module_deprecation",
            Box::new(|| ModuleDeprecationWarning::new("going").to_string().py_repr()),
        ),
        (
            "exceptions_rank_warning",
            Box::new(|| RankWarning::new("poor").to_string().py_repr()),
        ),
        (
            "exceptions_kinds",
            Box::new(|| {
                format!(
                    "{:?}",
                    [
                        NumError::from(DTypePromotionError::new("m"))
                            .kind()
                            .name()
                            .replace("TypeError", "TypeError"),
                        NumError::from(TooHardError::new("m"))
                            .kind()
                            .name()
                            .to_string()
                    ]
                )
                .replace('"', "'")
            }),
        ),
        (
            "version_strings",
            Box::new(|| {
                format!(
                    "['{}', '{}', '{}', {}, '{}']",
                    version::version,
                    version::short_version,
                    version::full_version,
                    version::release.py_repr(),
                    __version__
                )
            }),
        ),
        (
            "dtype_order",
            Box::new(|| {
                let names = [
                    "bool",
                    "int8",
                    "int16",
                    "uint8",
                    "uint16",
                    "int64",
                    "float16",
                    "float32",
                    "float64",
                    "complex64",
                    "complex128",
                ];
                let d: Vec<DType> = names.iter().map(|n| DType::from_name(n).unwrap()).collect();
                let rows: Vec<String> = d
                    .iter()
                    .map(|x| {
                        format!(
                            "[{}]",
                            d.iter()
                                .map(|y| (u8::from(x < y)
                                    + 2 * u8::from(x <= y)
                                    + 4 * u8::from(x > y)
                                    + 8 * u8::from(x >= y))
                                .to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })
                    .collect();
                format!("[{}]", rows.join(", "))
            }),
        ),
        (
            "iterable_cases",
            Box::new(|| {
                format!(
                    "[{}]",
                    [
                        iterable(&vec![1, 2]),
                        iterable(&arange(0_i64, 3, 1).unwrap()),
                        iterable(&5_i64),
                        iterable(&"ab"),
                        iterable(&(1, 2)),
                        iterable(&(0..3)),
                        iterable(&2.5_f64)
                    ]
                    .map(|b| b.py_repr())
                    .join(", ")
                )
            }),
        ),
    ]
}
