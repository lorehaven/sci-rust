//! `regex` against NumPy: the cases of `tests/golden/cases/regex.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::prelude::*;
use num_rs::regex::Regex;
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
            "re_find_0",
            Box::new(|| {
                let re = Regex::new("\\d+").unwrap();
                format!(
                    "[{}]",
                    re.find_all("a1 b22 c333 d")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_1",
            Box::new(|| {
                let re = Regex::new("(\\d+)").unwrap();
                format!(
                    "[{}]",
                    re.find_all("a1 b22 c333 d")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_2",
            Box::new(|| {
                let re = Regex::new("(\\w+)@(\\w+)\\.com").unwrap();
                format!(
                    "[{}]",
                    re.find_all("joe@ex.com, ann@site.com; bad@x.org")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_3",
            Box::new(|| {
                let re = Regex::new("a*").unwrap();
                format!(
                    "[{}]",
                    re.find_all("baaac")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_4",
            Box::new(|| {
                let re = Regex::new("a+?").unwrap();
                format!(
                    "[{}]",
                    re.find_all("aaa")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_5",
            Box::new(|| {
                let re = Regex::new("a{2,3}").unwrap();
                format!(
                    "[{}]",
                    re.find_all("a aa aaa aaaa aaaaa")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_6",
            Box::new(|| {
                let re = Regex::new("(a|ab)(c|bcd)(d*)").unwrap();
                format!(
                    "[{}]",
                    re.find_all("abcd")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_7",
            Box::new(|| {
                let re = Regex::new("^\\s*(\\w+)\\s*=\\s*(\\d+)\\s*$").unwrap();
                format!(
                    "[{}]",
                    re.find_all("  x =  42  ")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_8",
            Box::new(|| {
                let re = Regex::new("[^aeiou\\s]+").unwrap();
                format!(
                    "[{}]",
                    re.find_all("hello world")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_9",
            Box::new(|| {
                let re = Regex::new("[a-c]{2}").unwrap();
                format!(
                    "[{}]",
                    re.find_all("abcabc")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_10",
            Box::new(|| {
                let re = Regex::new("(?:ab)+(c)?").unwrap();
                format!(
                    "[{}]",
                    re.find_all("ababc abab")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_11",
            Box::new(|| {
                let re = Regex::new("\\bcat\\b").unwrap();
                format!(
                    "[{}]",
                    re.find_all("cat concat cat.")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_12",
            Box::new(|| {
                let re = Regex::new("x(y)?z").unwrap();
                format!(
                    "[{}]",
                    re.find_all("xz xyz")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_13",
            Box::new(|| {
                let re = Regex::new("(\\d+)-(\\d+)?").unwrap();
                format!(
                    "[{}]",
                    re.find_all("1-2 3- 4-5")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "re_find_14",
            Box::new(|| {
                let re = Regex::new("[\\d.]+").unwrap();
                format!(
                    "[{}]",
                    re.find_all("pi=3.14, e=2.718")
                        .iter()
                        .map(|m| format!(
                            "[{}]",
                            std::iter::once(Some(m.whole.clone()))
                                .chain(m.groups.iter().cloned())
                                .map(|g| g.map_or_else(|| "None".to_string(), |s| s.py_repr()))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        ("re_bad_(", Box::new(|| name(Regex::new("(")))),
        ("re_bad_a)", Box::new(|| name(Regex::new("a)")))),
        ("re_bad_*a", Box::new(|| name(Regex::new("*a")))),
        ("re_bad_[a", Box::new(|| name(Regex::new("[a")))),
        ("re_bad_a**", Box::new(|| name(Regex::new("a**")))),
        (
            "fromregex_ints",
            Box::new(|| rep(&fromregex_str::<i64>("a=1 b=22 c=333", r"=(\d+)").unwrap())),
        ),
        (
            "fromregex_floats",
            Box::new(|| {
                rep(&fromregex_str::<f64>("x 1.5 y -2.25e3 z", r"(-?\d+\.\d+(?:e\d+)?)").unwrap())
            }),
        ),
        (
            "fromregex_no_match",
            Box::new(|| rep(&fromregex_str::<i64>("nothing here", r"(\d+)").unwrap())),
        ),
        (
            "fromregex_columns",
            Box::new(|| rep(&fromregex_columns::<i64>("1,2;3,4;5,6", r"(\d+),(\d+)").unwrap())),
        ),
        (
            "fromregex_bad_number",
            Box::new(|| arr(fromregex_str::<i64>("1.5", r"(\d+\.\d+)"))),
        ),
    ]
}
