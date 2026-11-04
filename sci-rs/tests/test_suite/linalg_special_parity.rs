//! `sci_rs::linalg`'s special matrices against `scipy.linalg`.

use num_core::Complex;
use num_rs::ndarray::NdArray;
use sci_rs::linalg::{self as sl, ConvolutionMode, DftScale, PascalKind};

use super::golden::{Case, arr, check, rep};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn v(x: &[f64]) -> NdArray<f64> {
    NdArray::from_values(x.to_vec())
}

fn vi(x: &[i64]) -> NdArray<i64> {
    NdArray::from_values(x.to_vec())
}

fn m(x: &[f64], r: usize, c: usize) -> NdArray<f64> {
    NdArray::from_vec(x.to_vec(), &[r, c]).unwrap()
}

/// A complex matrix as Python's `(real.tolist(), imag.tolist())`.
fn c2(r: sci_rs::Result<NdArray<Complex<f64>>>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |a| format!("({}, {})", rep(&a.map(|z| z.re)), rep(&a.map(|z| z.im))),
    )
}

fn kind(k: &str) -> PascalKind {
    PascalKind::parse(k).unwrap()
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let (c, r) = (|| v(&[1.0, 2.0, 3.0]), || v(&[9.0, 4.0, 5.0, 6.0]));
    let (ci, ri) = (|| vi(&[1, 2, 3]), || vi(&[7, 4, 5, 6]));
    cases.push(case("linalg.toeplitz_c_r", move || {
        arr(sl::toeplitz(&c(), Some(&r())))
    }));
    cases.push(case("linalg.toeplitz_c", move || {
        arr(sl::toeplitz(&c(), None))
    }));
    cases.push(case("linalg.circulant", move || arr(sl::circulant(&c()))));
    cases.push(case("linalg.hankel_c", move || arr(sl::hankel(&c(), None))));
    cases.push(case("linalg.hankel_c_r", move || {
        arr(sl::hankel(&c(), Some(&r())))
    }));
    cases.push(case("linalg.toeplitz_int", move || {
        arr(sl::toeplitz(&ci(), Some(&ri())))
    }));
    cases.push(case("linalg.circulant_int", move || {
        arr(sl::circulant(&ci()))
    }));
    cases.push(case("linalg.hankel_int", move || {
        arr(sl::hankel(&ci(), Some(&ri())))
    }));
    cases.push(case("linalg.toeplitz_scalar", || {
        arr(sl::toeplitz(
            &NdArray::from_vec(vec![5.0], &[]).unwrap(),
            None,
        ))
    }));
    cases.push(case("linalg.circulant_one", || {
        arr(sl::circulant(&v(&[4.0])))
    }));
    for n in [0_usize, 1, 2, 3, 4, 8, 16] {
        cases.push(case(format!("linalg.hadamard_{n}"), move || {
            arr(sl::hadamard(n))
        }));
    }
    cases.push(case("linalg.leslie", || {
        arr(sl::leslie(&v(&[0.1, 2.0, 1.0, 0.1]), &v(&[0.2, 0.8, 0.7])))
    }));
    cases.push(case("linalg.leslie_bad_lengths", || {
        arr(sl::leslie(&v(&[0.1, 2.0]), &v(&[0.2, 0.8, 0.7])))
    }));
    cases.push(case("linalg.leslie_empty_s", || {
        arr(sl::leslie(&v(&[0.1]), &v(&[])))
    }));
    let bd = || {
        (
            m(&[1.0, 2.0, 3.0, 4.0], 2, 2),
            m(&[5.0], 1, 1),
            v(&[6.0, 7.0, 8.0]),
        )
    };
    cases.push(case("linalg.block_diag", move || {
        let (a, b, vv) = bd();
        arr(sl::block_diag(&[&a, &b, &vv]))
    }));
    cases.push(case("linalg.block_diag_scalar", || {
        let s = NdArray::from_vec(vec![1.0], &[]).unwrap();
        arr(sl::block_diag(&[&s, &m(&[2.0, 3.0], 1, 2)]))
    }));
    cases.push(case("linalg.block_diag_one", move || {
        let (a, _, _) = bd();
        arr(sl::block_diag(&[&a]))
    }));
    cases.push(case("linalg.block_diag_none", || {
        arr(sl::block_diag::<f64>(&[]))
    }));
    cases.push(case("linalg.block_diag_rect", || {
        arr(sl::block_diag(&[&m(&[1.0; 6], 2, 3), &m(&[1.0; 2], 1, 2)]))
    }));
    cases.push(case("linalg.companion", || {
        arr(sl::companion(&v(&[1.0, -10.0, 31.0, -30.0])))
    }));
    cases.push(case("linalg.companion_scaled", || {
        arr(sl::companion(&v(&[2.0, 1.0, 4.0])))
    }));
    cases.push(case("linalg.companion_short", || {
        arr(sl::companion(&v(&[1.0])))
    }));
    cases.push(case("linalg.companion_zero_lead", || {
        arr(sl::companion(&v(&[0.0, 1.0, 2.0])))
    }));
    for n in [1_usize, 2, 3, 5] {
        cases.push(case(format!("linalg.helmert_{n}"), move || {
            arr(sl::helmert(n, false))
        }));
        cases.push(case(format!("linalg.helmert_full_{n}"), move || {
            arr(sl::helmert(n, true))
        }));
    }
    for n in [0_usize, 1, 2, 4, 6] {
        cases.push(case(format!("linalg.hilbert_{n}"), move || {
            arr(sl::hilbert(n))
        }));
    }
    for n in [1_usize, 2, 3, 5, 8, 14] {
        cases.push(case(format!("linalg.invhilbert_{n}"), move || {
            arr(sl::invhilbert(n))
        }));
        cases.push(case(format!("linalg.invhilbert_exact_{n}"), move || {
            arr(sl::invhilbert_exact(n))
        }));
    }
    for k in ["symmetric", "lower", "upper"] {
        for n in [1_usize, 2, 4, 7] {
            cases.push(case(format!("linalg.pascal_{k}_{n}"), move || {
                arr(sl::pascal_exact(n, kind(k)))
            }));
            cases.push(case(format!("linalg.pascal_float_{k}_{n}"), move || {
                arr(sl::pascal(n, kind(k)))
            }));
            cases.push(case(format!("linalg.invpascal_{k}_{n}"), move || {
                arr(sl::invpascal_exact(n, kind(k)))
            }));
            cases.push(case(format!("linalg.invpascal_float_{k}_{n}"), move || {
                arr(sl::invpascal(n, kind(k)))
            }));
        }
    }
    cases.push(case("linalg.pascal_bad_kind", || {
        PascalKind::parse("x").map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    cases.push(case("linalg.invpascal_bad_kind", || {
        PascalKind::parse("x").map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    for n in [1_usize, 2, 3, 4, 5, 8] {
        for (label, scale) in [
            ("None", DftScale::None),
            ("sqrtn", DftScale::SqrtN),
            ("n", DftScale::N),
        ] {
            cases.push(case(format!("linalg.dft_{n}_{label}"), move || {
                c2(sl::dft(n, scale))
            }));
        }
    }
    cases.push(case("linalg.dft_bad_scale", || {
        DftScale::parse("x").map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    cases.push(case("linalg.fiedler", || {
        arr(sl::fiedler(&v(&[1.0, 4.0, 12.0, 45.0, 77.0])))
    }));
    cases.push(case("linalg.fiedler_one", || arr(sl::fiedler(&v(&[2.0])))));
    for k in 0..8_usize {
        cases.push(case(format!("linalg.fiedler_companion_{k}"), move || {
            let a: Vec<f64> = (0..k)
                .map(|i| (i + 1) as f64 * if i % 2 == 0 { 1.0 } else { -1.5 })
                .collect();
            arr(sl::fiedler_companion(&v(&a)))
        }));
    }
    cases.push(case("linalg.fiedler_companion_zero_lead", || {
        arr(sl::fiedler_companion(&v(&[0.0, 1.0, 2.0, 3.0])))
    }));
    for (label, mode) in [
        ("full", ConvolutionMode::Full),
        ("valid", ConvolutionMode::Valid),
        ("same", ConvolutionMode::Same),
    ] {
        for (a, n) in [
            (vec![1.0, 2.0, 3.0], 4_usize),
            (vec![1.0, 2.0, 3.0, 4.0, 5.0], 2),
            (vec![1.0, 2.0, 3.0], 3),
            (vec![7.0], 3),
            (vec![1.0, 2.0], 1),
        ] {
            cases.push(case(
                format!("linalg.convolution_matrix_{label}_{}_{n}", a.len()),
                move || arr(sl::convolution_matrix(&v(&a), n, mode)),
            ));
        }
    }
    cases.push(case("linalg.convolution_matrix_bad_mode", || {
        ConvolutionMode::parse("x").map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    cases.push(case("linalg.convolution_matrix_bad_n", || {
        arr(sl::convolution_matrix(&v(&[1.0]), 0, ConvolutionMode::Full))
    }));
    cases.push(case("linalg.convolution_matrix_empty", || {
        arr(sl::convolution_matrix(&v(&[]), 2, ConvolutionMode::Full))
    }));
    cases
}

#[test]
fn matches_scipy() {
    check("linalg.", &all_cases());
}
