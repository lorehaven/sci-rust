//! `dtypes` against NumPy: the cases of `tests/golden/cases/dtypes.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::dtype::DType;
use num_rs::dtypes::*;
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
            "dtypes_Bool",
            Box::new(|| {
                let d = BoolDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Int8",
            Box::new(|| {
                let d = Int8DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Byte",
            Box::new(|| {
                let d = ByteDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_UInt8",
            Box::new(|| {
                let d = UInt8DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_UByte",
            Box::new(|| {
                let d = UByteDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Int16",
            Box::new(|| {
                let d = Int16DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Short",
            Box::new(|| {
                let d = ShortDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_UInt16",
            Box::new(|| {
                let d = UInt16DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_UShort",
            Box::new(|| {
                let d = UShortDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Int32",
            Box::new(|| {
                let d = Int32DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Int",
            Box::new(|| {
                let d = IntDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_UInt32",
            Box::new(|| {
                let d = UInt32DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_UInt",
            Box::new(|| {
                let d = UIntDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Int64",
            Box::new(|| {
                let d = Int64DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Long",
            Box::new(|| {
                let d = LongDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_LongLong",
            Box::new(|| {
                let d = LongLongDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_UInt64",
            Box::new(|| {
                let d = UInt64DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_ULong",
            Box::new(|| {
                let d = ULongDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_ULongLong",
            Box::new(|| {
                let d = ULongLongDType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Float16",
            Box::new(|| {
                let d = Float16DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Float32",
            Box::new(|| {
                let d = Float32DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Float64",
            Box::new(|| {
                let d = Float64DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Complex64",
            Box::new(|| {
                let d = Complex64DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_Complex128",
            Box::new(|| {
                let d = Complex128DType::dtype();
                format!(
                    "['{}', '{}', {}, '{}']",
                    d.name(),
                    d.kind(),
                    d.itemsize(),
                    d.str()
                )
            }),
        ),
        (
            "dtypes_flexible",
            Box::new(|| {
                format!(
                    "['{}', '{}', '{}', '{}', '{}', '{}', '{}']",
                    StrDType::KIND,
                    StrDType::KIND,
                    BytesDType::KIND,
                    VoidDType::KIND,
                    DateTime64DType::KIND,
                    TimeDelta64DType::KIND,
                    StringDType::KIND
                )
            }),
        ),
    ]
}
