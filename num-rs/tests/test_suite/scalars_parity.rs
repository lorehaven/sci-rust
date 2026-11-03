//! `scalars` against NumPy: the cases of `tests/golden/cases/scalars.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::prelude::*;
use num_rs::{Generic, float16};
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
            "scalar_float16_bits",
            Box::new(|| {
                format!(
                    "{:?}",
                    [
                        0.1,
                        65504.0,
                        65519.0,
                        65520.0,
                        65536.0,
                        1e-8,
                        6e-8,
                        5.96046448e-8,
                        2.98023224e-8,
                        2.9802322387695312e-08,
                        3e-8,
                        -0.0,
                        0.0,
                        1.0 / 3.0,
                        1.00048828125,
                        1.0004883,
                        2049.0,
                        2050.0,
                        2051.0,
                        0.333251953125,
                        -7.1e-5,
                        6.1e-5,
                        6.103515625e-05,
                        1e4,
                        12345.678
                    ]
                    .iter()
                    .map(|&v| float16::from_f64(v).to_bits())
                    .collect::<Vec<_>>()
                )
            }),
        ),
        (
            "scalar_float16_from_f32_bits",
            Box::new(|| {
                format!(
                    "{:?}",
                    [
                        0.1,
                        65504.0,
                        65519.0,
                        65520.0,
                        65536.0,
                        1e-8,
                        6e-8,
                        5.96046448e-8,
                        2.98023224e-8,
                        2.9802322387695312e-08,
                        3e-8,
                        -0.0,
                        0.0,
                        1.0 / 3.0,
                        1.00048828125,
                        1.0004883,
                        2049.0,
                        2050.0,
                        2051.0,
                        0.333251953125,
                        -7.1e-5,
                        6.1e-5,
                        6.103515625e-05,
                        1e4,
                        12345.678
                    ]
                    .iter()
                    .map(|&v| float16::from_f32(v as f32).to_bits())
                    .collect::<Vec<_>>()
                )
            }),
        ),
        (
            "scalar_float16_special_bits",
            Box::new(|| {
                format!(
                    "{:?}",
                    [f64::INFINITY, f64::NEG_INFINITY, f64::NAN]
                        .iter()
                        .map(|&v| float16::from_f64(v).to_bits()
                            & if v.is_nan() { 0xFE00 } else { 0xFFFF })
                        .collect::<Vec<_>>()
                )
            }),
        ),
        (
            "scalar_float16_to_f64",
            Box::new(|| {
                let v: Vec<f64> = (0..65536_u32)
                    .step_by(997)
                    .map(|b| float16::from_bits(b as u16).to_f64())
                    .collect();
                rep(&NdArray::from_values(v))
            }),
        ),
        (
            "scalar_float16_str",
            Box::new(|| {
                format!(
                    "{:?}",
                    [
                        0.1,
                        1.0 / 3.0,
                        65504.0,
                        1e-5,
                        2049.0,
                        -2.5,
                        100.0,
                        0.0001,
                        999.875,
                        9.99e-5,
                        6.103515625e-05,
                        0.0,
                        -0.0,
                        f64::INFINITY,
                        1000.0
                    ]
                    .iter()
                    .map(|&v| float16::from_f64(v).to_string())
                    .collect::<Vec<_>>()
                )
                .replace('"', "'")
            }),
        ),
        (
            "scalar_float16_add",
            Box::new(|| {
                (float16::from_f64(0.1) + float16::from_f64(0.2))
                    .to_bits()
                    .to_string()
            }),
        ),
        (
            "scalar_float16_mul_div",
            Box::new(|| {
                let (a, b) = (float16::from_f64(3.3), float16::from_f64(7.1));
                format!("[{}, {}]", (a * b).to_bits(), (a / b).to_bits())
            }),
        ),
        (
            "scalar_float16_neg",
            Box::new(|| (-float16::from_f64(1.5)).to_bits().to_string()),
        ),
        (
            "scalar_float16_cmp",
            Box::new(|| {
                let (a, b) = (float16::from_f64(1.5), float16::from_f64(2.5));
                format!(
                    "[{}, {}, {}]",
                    (a < b).py_repr(),
                    (a == a).py_repr(),
                    (a > b).py_repr()
                )
            }),
        ),
        (
            "scalar_float16_dtype",
            Box::new(|| {
                let x = float16::from_f64(1.0);
                format!(
                    "['{}', {}, '{}']",
                    x.dtype().name(),
                    x.itemsize(),
                    x.dtype().str()
                )
            }),
        ),
        (
            "scalar_attr_float64",
            Box::new(|| {
                let x = 2.5_f64;
                format!(
                    "['{}', {}, {}, {:?}, {}, {:?}, {}, {}, {}, {}]",
                    x.dtype().name(),
                    x.itemsize(),
                    x.ndim(),
                    x.shape(),
                    x.size(),
                    x.strides(),
                    x.real().py_repr(),
                    x.imag().py_repr(),
                    x.T().py_repr(),
                    x.base().is_none().py_repr()
                )
            }),
        ),
        (
            "scalar_attr_int32",
            Box::new(|| {
                let x = 7_i32;
                format!(
                    "['{}', {}, {}, {}, '{}']",
                    x.dtype().name(),
                    x.itemsize(),
                    x.real(),
                    x.imag(),
                    x.data()
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect::<String>()
                )
            }),
        ),
        (
            "scalar_attr_complex",
            Box::new(|| {
                let x = Complex {
                    re: 1.5_f64,
                    im: -2.0,
                };
                format!(
                    "['{}', {}, {}, {}, '{}']",
                    x.dtype().name(),
                    x.itemsize(),
                    x.real().py_repr(),
                    x.imag().py_repr(),
                    x.dtype().str()
                )
            }),
        ),
        (
            "scalar_byteswap_int32",
            Box::new(|| 1_i32.byteswap().to_string()),
        ),
        (
            "scalar_byteswap_f64",
            Box::new(|| 1.0_f64.byteswap().to_bits().to_string()),
        ),
        (
            "scalar_byteswap_complex64",
            Box::new(|| {
                let z = Complex {
                    re: 1.0_f32,
                    im: 2.0,
                }
                .byteswap();
                format!("[{}, {}]", z.re.to_bits(), z.im.to_bits())
            }),
        ),
        (
            "scalar_flat_squeeze",
            Box::new(|| {
                let x = 3.5_f64;
                format!(
                    "[{}, {}, True]",
                    x.flat().to_vec()[0].py_repr(),
                    x.squeeze().py_repr()
                )
            }),
        ),
        (
            "scalar_flags",
            Box::new(|| {
                let f = 1.0_f64.flags();
                format!(
                    "[{}, {}, {}, {}]",
                    f.c_contiguous.py_repr(),
                    f.f_contiguous.py_repr(),
                    f.owndata.py_repr(),
                    f.writeable.py_repr()
                )
            }),
        ),
    ]
}
