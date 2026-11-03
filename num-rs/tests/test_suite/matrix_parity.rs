//! `matrix` against NumPy: the cases of `tests/golden/cases/matrix.py`.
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

fn lst_c(m: &Matrix<Complex<f64>>) -> String {
    format!(
        "[{}]",
        m.tolist()
            .iter()
            .map(|row| format!(
                "[{}]",
                row.iter()
                    .map(|z| z.scalar_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "matrix_from_vector",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&NdArray::from_values(vec![1_i64, 2, 3]))
                        .unwrap()
                        .shape()
                )
                .replace('[', "(")
                .replace(']', ")")
            }),
        ),
        (
            "matrix_from_scalar",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&NdArray::from_values(vec![5_i64]).reshape(&[]).unwrap())
                        .unwrap()
                        .shape()
                )
                .replace('[', "(")
                .replace(']', ")")
            }),
        ),
        (
            "matrix_too_big",
            Box::new(|| name(Matrix::new(&zeros::<f64>(&[2, 2, 2])))),
        ),
        (
            "matrix_tolist",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_A",
            Box::new(|| {
                rep(
                    &Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .A(),
                )
            }),
        ),
        (
            "matrix_A1",
            Box::new(|| {
                rep(
                    &Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .A1(),
                )
            }),
        ),
        (
            "matrix_T",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .T()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_I",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .I()
                        .unwrap()
                        .tolist()
                )
            }),
        ),
        (
            "la_matrix_I_nonsquare",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                        .unwrap()
                        .I()
                        .unwrap()
                        .tolist()
                        .iter()
                        .map(|r| r
                            .iter()
                            .map(|&v| if v.abs() < 1e-12 {
                                0.0
                            } else {
                                format!("{v:.9e}").parse::<f64>().unwrap()
                            })
                            .collect::<Vec<_>>())
                        .collect::<Vec<_>>()
                )
            }),
        ),
        (
            "matrix_H",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .H()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_H_complex",
            Box::new(|| {
                lst_c(
                    &Matrix::new(
                        &array2(vec![
                            vec![Complex { re: 1.0, im: 2.0 }, Complex { re: 3.0, im: -1.0 }],
                            vec![Complex { re: 0.0, im: 0.0 }, Complex { re: 0.0, im: 2.0 }],
                        ])
                        .unwrap(),
                    )
                    .unwrap()
                    .H(),
                )
            }),
        ),
        (
            "matrix_mul",
            Box::new(|| {
                format!(
                    "{:?}",
                    (&Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap()).unwrap()
                        * &Matrix::new(&array2(vec![vec![2.0, 0.5], vec![-1.0, 3.0]]).unwrap())
                            .unwrap())
                        .tolist()
                )
            }),
        ),
        (
            "matrix_mul_rect",
            Box::new(|| {
                format!(
                    "{:?}",
                    (&Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap()).unwrap()
                        * &Matrix::new(
                            &array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap()
                        )
                        .unwrap())
                        .tolist()
                )
            }),
        ),
        (
            "matrix_mul_mismatch",
            Box::new(|| {
                std::panic::catch_unwind(|| {
                    let w = Matrix::new(
                        &array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap(),
                    )
                    .unwrap();
                    let _ = &w * &w;
                })
                .map_or("ValueError".to_string(), |()| "no error".to_string())
            }),
        ),
        (
            "matrix_add",
            Box::new(|| {
                format!(
                    "{:?}",
                    (&Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap()).unwrap()
                        + &Matrix::new(&array2(vec![vec![2.0, 0.5], vec![-1.0, 3.0]]).unwrap())
                            .unwrap())
                        .tolist()
                )
            }),
        ),
        (
            "matrix_sub",
            Box::new(|| {
                format!(
                    "{:?}",
                    (&Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap()).unwrap()
                        - &Matrix::new(&array2(vec![vec![2.0, 0.5], vec![-1.0, 3.0]]).unwrap())
                            .unwrap())
                        .tolist()
                )
            }),
        ),
        (
            "matrix_pow",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .pow(3)
                        .unwrap()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_pow_negative",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .pow(-1)
                        .unwrap()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_pow_zero",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                        .unwrap()
                        .pow(0)
                        .unwrap()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_ravel",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                        .unwrap()
                        .ravel()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_flatten",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                        .unwrap()
                        .flatten()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_row",
            Box::new(|| {
                format!(
                    "{:?}",
                    Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                        .unwrap()
                        .row(1)
                        .unwrap()
                        .tolist()
                )
            }),
        ),
        (
            "matrix_item",
            Box::new(|| {
                Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .get(1, 2)
                    .unwrap()
                    .py_repr()
            }),
        ),
        (
            "matrix_sum_none",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .sum(None)
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_sum_0",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .sum(Some(0))
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_sum_1",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .sum(Some(1))
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_max_1",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .max(Some(1))
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_min_0",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .min(Some(0))
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_max_none",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .max(None)
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_argmax_1",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .argmax(Some(1))
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_argmin_none",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .argmin(None)
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_mean_0",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .mean(Some(0))
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_mean_none",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .mean(None)
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_std_1",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .std(Some(1))
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_var_none",
            Box::new(|| {
                match Matrix::new(&array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap())
                    .unwrap()
                    .var(None)
                    .unwrap()
                {
                    Reduced::Scalar(v) => v.py_repr(),
                    Reduced::Matrix(m) => format!("{:?}", m.tolist()),
                }
            }),
        ),
        (
            "matrix_str",
            Box::new(|| {
                Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                    .unwrap()
                    .to_string()
                    .py_repr()
            }),
        ),
        (
            "matrix_repr",
            Box::new(|| {
                Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                    .unwrap()
                    .repr()
                    .py_repr()
            }),
        ),
        (
            "matrix_repr_int",
            Box::new(|| {
                Matrix::new(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap())
                    .unwrap()
                    .repr()
                    .py_repr()
            }),
        ),
        (
            "matrix_repr_int32",
            Box::new(|| {
                Matrix::new(&array2(vec![vec![1_i32, 2], vec![3, 4]]).unwrap())
                    .unwrap()
                    .repr()
                    .py_repr()
            }),
        ),
        (
            "asmatrix_view",
            Box::new(|| {
                let a = arange(0.0, 4.0, 1.0).unwrap().reshape(&[2, 2]).unwrap();
                let m = asmatrix(&a).unwrap();
                a.set(&[0, 0], 9.0).unwrap();
                format!("{:?}", m.tolist())
            }),
        ),
        (
            "matrix_copies",
            Box::new(|| {
                let a = arange(0.0, 4.0, 1.0).unwrap().reshape(&[2, 2]).unwrap();
                let m = Matrix::new(&a).unwrap();
                a.set(&[0, 0], 9.0).unwrap();
                format!("{:?}", m.tolist())
            }),
        ),
        (
            "bmat_blocks",
            Box::new(|| {
                format!(
                    "{:?}",
                    bmat(&[
                        &[
                            &Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                                .unwrap(),
                            &Matrix::new(&array2(vec![vec![2.0, 0.5], vec![-1.0, 3.0]]).unwrap())
                                .unwrap()
                        ],
                        &[
                            &Matrix::new(&array2(vec![vec![2.0, 0.5], vec![-1.0, 3.0]]).unwrap())
                                .unwrap(),
                            &Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                                .unwrap()
                        ]
                    ])
                    .unwrap()
                    .tolist()
                )
            }),
        ),
        (
            "bmat_mismatch",
            Box::new(|| {
                name(bmat(&[
                    &[
                        &Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                            .unwrap(),
                        &Matrix::new(
                            &array2(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap(),
                        )
                        .unwrap(),
                    ],
                    &[
                        &Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                            .unwrap(),
                        &Matrix::new(&array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap())
                            .unwrap(),
                    ],
                ]))
            }),
        ),
    ]
}
