//! `sci_rs::io` against `scipy.io`.

use python_array::prelude::PyRepr;
use sci_rs::io;

use super::golden::{Case, check_by};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn list(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(PyRepr::py_repr)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn matrix(m: &[Vec<f64>]) -> String {
    format!(
        "[{}]",
        m.iter().map(|r| list(r)).collect::<Vec<_>>().join(", ")
    )
}

/// The header and every number after the comment line, as the Python side prints them.
fn digest(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let nums: Vec<f64> = lines[2..]
        .iter()
        .flat_map(|l| {
            l.split_whitespace()
                .map(|t| t.parse::<f64>().expect("number"))
        })
        .collect();
    format!("[{}, {}]", lines[0].py_repr(), list(&nums))
}

fn write(a: &[Vec<f64>], sparse: bool, field: &str, symmetry: &str) -> String {
    digest(&io::mmwrite(a, sparse, field, symmetry, "").expect("mmwrite"))
}

fn rows(v: &[&[f64]]) -> Vec<Vec<f64>> {
    v.iter().map(|r| r.to_vec()).collect()
}

fn wav_samples(k: &str) -> (u16, io::wavfile::WavData) {
    use io::wavfile::WavData::{F32, F64, I16, I32, U8};
    match k {
        "i16" => (2, I16(vec![0, 1, -2, 300, 32767, -32768])),
        "u8" => (1, U8(vec![0, 128, 255, 7, 9])),
        "i32" => (1, I32(vec![1, -2, i32::MAX, -5])),
        "f32" => (1, F32(vec![0.5, -1.0, 0.25])),
        _ => (2, F64(vec![0.5, 0.125, -1.0, 2.5])),
    }
}

fn wav_cases(cases: &mut Vec<Case>) {
    use io::wavfile::{WavData, read, write};
    for k in ["i16", "u8", "i32", "f32", "f64"] {
        cases.push(case(format!("io.wav_write_{k}"), move || {
            let (ch, d) = wav_samples(k);
            let bytes = write(8000, ch, &d).expect("write");
            format!(
                "[{}]",
                bytes
                    .iter()
                    .map(u8::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }));
        cases.push(case(format!("io.wav_read_{k}"), move || {
            let (ch, d) = wav_samples(k);
            let (rate, c, back) = read(&write(22050, ch, &d).expect("write")).expect("read");
            let frames = match &back {
                WavData::U8(v) => v.len(),
                WavData::I16(v) => v.len(),
                WavData::I32(v) => v.len(),
                WavData::F32(v) => v.len(),
                WavData::F64(v) => v.len(),
            } / usize::from(c);
            let shape = if c == 1 {
                format!("[{frames}]")
            } else {
                format!("[{frames}, {c}]")
            };
            let (name, vals) = match &back {
                WavData::U8(v) => ("uint8", v.iter().map(|x| f64::from(*x)).collect::<Vec<_>>()),
                WavData::I16(v) => ("int16", v.iter().map(|x| f64::from(*x)).collect()),
                WavData::I32(v) => ("int32", v.iter().map(|x| f64::from(*x)).collect()),
                WavData::F32(v) => ("float32", v.iter().map(|x| f64::from(*x)).collect()),
                WavData::F64(v) => ("float64", v.clone()),
            };
            let ints = name.starts_with("uint") || name.starts_with("int");
            let body: Vec<String> = vals
                .iter()
                .map(|v| {
                    if ints {
                        format!("{}", *v as i64)
                    } else {
                        v.py_repr()
                    }
                })
                .collect();
            format!("[{rate}, {shape}, '{name}', [{}]]", body.join(", "))
        }));
    }
}

fn all_cases() -> Vec<Case> {
    let a = rows(&[&[0.0, 1.5, 0.0], &[2.25, 0.0, -3.0], &[0.0, 0.0, 1e-7]]);
    let s = rows(&[&[2.0, 1.0, 0.0], &[1.0, 3.0, 4.0], &[0.0, 4.0, 5.0]]);
    let k = rows(&[&[0.0, -1.0, 2.0], &[1.0, 0.0, 3.0], &[-2.0, -3.0, 0.0]]);
    let r = rows(&[&[1.0, 2.0], &[3.5, 4.0], &[5.0, 6.0]]);
    let (a2, s2, k2, r2, s3, k3) = (a.clone(), s.clone(), k.clone(), r, s, k);
    let mut cases = vec![
        case("io.mmwrite_coo", move || {
            format!(
                "[{}, {}, {}, {}]",
                write(&a2, true, "real", "auto"),
                write(&s2, true, "real", "symmetric"),
                write(&k2, true, "real", "skew-symmetric"),
                write(&rows(&[&[1.0, 0.0], &[0.0, 3.0]]), true, "integer", "auto"),
            )
        }),
        case("io.mmwrite_array", move || {
            format!(
                "[{}, {}, {}]",
                write(&r2, false, "real", "auto"),
                write(&s3, false, "real", "symmetric"),
                write(&k3, false, "real", "skew-symmetric"),
            )
        }),
    ];
    let texts = [
        (
            "coo",
            "%%MatrixMarket matrix coordinate real general\n% c\n3 4 3\n1 1 1.5\n3 4 -2\n2 2 1e3\n",
        ),
        (
            "sym",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 4\n1 1 4\n2 1 1\n3 2 -1.5\n3 3 2\n",
        ),
        (
            "skew",
            "%%MatrixMarket matrix coordinate real skew-symmetric\n3 3 2\n2 1 5\n3 1 -2\n",
        ),
        (
            "arr",
            "%%MatrixMarket matrix array real general\n2 3\n1\n2\n3\n4\n5\n6\n",
        ),
        (
            "arrsym",
            "%%MatrixMarket matrix array real symmetric\n3 3\n1\n2\n3\n4\n5\n6\n",
        ),
        (
            "int",
            "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 2 7\n2 1 -3\n",
        ),
        (
            "dup",
            "%%MatrixMarket matrix coordinate real general\n2 2 3\n1 1 1\n1 1 2\n2 2 4\n",
        ),
    ];
    for (name, text) in texts {
        cases.push(case(format!("io.mmread_{name}"), move || {
            matrix(&io::mmread(text).expect("mmread").dense)
        }));
    }
    cases.push(case("io.mmread_bad", || {
        io::mmread("hello\n1 1\n")
            .map_or_else(|e| e.kind().name().to_string(), |m| matrix(&m.dense))
    }));
    wav_cases(&mut cases);
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("io."), &all_cases());
}
