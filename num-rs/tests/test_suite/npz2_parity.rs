//! `npz2` against NumPy: the cases of `tests/golden/cases/npz2.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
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

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn gold(name: &str) -> String {
    let tsv = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/golden/ndarray_cases.tsv"
    ))
    .unwrap();
    let line = tsv
        .lines()
        .find(|l| l.starts_with(&format!("{name}\t")))
        .unwrap_or_default();
    line.split_once('\t')
        .map_or(String::new(), |(_, v)| v.trim_matches('\'').to_string())
}

fn str_list(items: Vec<String>) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| s.py_repr())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "npz2_load_compressed",
            Box::new(|| {
                let z = NpzFile::from_bytes(&unhex(&gold("npz2_compressed_bytes"))).unwrap();
                let w = z.get::<i64>("w").unwrap().to_vec();
                format!(
                    "[{}, {}, {}, {}]",
                    str_list(z.files()),
                    z.get::<f64>("arr_0").unwrap().sum(None).unwrap().to_vec()[0].py_repr(),
                    z.get::<f64>("k").unwrap().shape()[0],
                    rep(&NdArray::from_values(w[90..120].to_vec()))
                )
            }),
        ),
        (
            "npz2_compressed_bytes",
            Box::new(|| gold("npz2_compressed_bytes").py_repr()),
        ),
    ]
}
