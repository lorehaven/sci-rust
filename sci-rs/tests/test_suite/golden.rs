//! The golden file, `tests/golden/scipy_cases.tsv`: case name, tab, what SciPy gave (as Python prints it, or the exception's
//! name).

use std::collections::BTreeMap;

use num_rs::ndarray::NdArray;
use python_array::prelude::PyRepr;

/// A case of a module, by name, with the Rust code that runs it.
pub type Case = (String, Box<dyn Fn() -> String>);

/// The cases of the file, by name.
pub fn golden() -> BTreeMap<String, String> {
    include_str!("../golden/scipy_cases.tsv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .filter_map(|l| l.split_once('\t'))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// `tolist()` of an array, as Python prints it (a zero-dimensional array is its element).
pub fn rep<T: PyRepr + Clone>(a: &NdArray<T>) -> String {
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

/// A result or the name of the exception.
pub fn arr<T: PyRepr + Clone>(r: sci_rs::Result<NdArray<T>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
}

/// A float as Python prints it, or the exception's name.
pub fn float(r: sci_rs::Result<f64>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |v| v.py_repr())
}

/// A string as Python prints it, or the exception's name.
pub fn string(r: sci_rs::Result<&str>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |v| v.py_repr())
}

/// A list of strings as Python prints it.
pub fn strings(v: &[&str]) -> String {
    format!(
        "[{}]",
        v.iter().map(|s| s.py_repr()).collect::<Vec<_>>().join(", ")
    )
}

/// Runs the cases against the golden file: every case of the file whose name starts with `prefix` must be run, and agree.
pub fn check(prefix: &str, cases: &[Case]) {
    check_by(|name| name.starts_with(prefix), cases);
}

/// As [`check`], for the cases of the golden file that `mine` says belong to these.
pub fn check_by(mine: impl Fn(&str) -> bool, cases: &[Case]) {
    let golden = golden();
    let ours: Vec<&str> = cases.iter().map(|(n, _)| n.as_str()).collect();
    let missing_here: Vec<_> = golden
        .keys()
        .filter(|k| mine(k) && !ours.contains(&k.as_str()))
        .collect();
    let missing_there: Vec<_> = ours.iter().filter(|n| !golden.contains_key(**n)).collect();
    assert!(
        missing_here.is_empty(),
        "in the golden file, not in Rust: {missing_here:?}"
    );
    assert!(
        missing_there.is_empty(),
        "in Rust, not in the golden file: {missing_there:?}"
    );
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(name, run)| {
            let got = run();
            let want = golden.get(name)?;
            (&got != want).then(|| format!("{name}: SciPy gives {want}, sci-rs gives {got}"))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} of {} cases differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}
