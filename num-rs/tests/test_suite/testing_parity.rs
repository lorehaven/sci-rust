//! `testing` against NumPy: the cases of `tests/golden/cases/testing.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::prelude::*;
use num_rs::testing::*;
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

fn t(r: Result<()>) -> String {
    r.map_or_else(|e| e.message().to_string(), |()| "ok".to_string())
        .py_repr()
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "test_equal_ok",
            Box::new(|| {
                t(assert_array_equal(
                    &f(&[1.0, 2.0, 3.0]),
                    &f(&[1.0, 2.0, 3.0]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_int_mismatch",
            Box::new(|| {
                t(assert_array_equal(
                    &NdArray::from_values(vec![1_i64, 2_i64, 3_i64]),
                    &NdArray::from_values(vec![1_i64, 3_i64, 3_i64]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_float_mismatch",
            Box::new(|| {
                t(assert_array_equal(
                    &f(&[1.0, 2.5, 3.0]),
                    &f(&[1.0, 2.0, 3.5]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_shape_mismatch",
            Box::new(|| {
                t(assert_array_equal(
                    &arange(0.0, 3.0, 1.0).unwrap(),
                    &arange(0.0, 2.0, 1.0).unwrap(),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_scalar_vs_array",
            Box::new(|| {
                t(assert_array_equal(
                    &f(&[2.0, 2.0]),
                    &f(&[2.0]).reshape(&[]).unwrap(),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_nan_ok",
            Box::new(|| {
                t(assert_array_equal(
                    &f(&[1.0, f64::NAN]),
                    &f(&[1.0, f64::NAN]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_nan_mismatch",
            Box::new(|| {
                t(assert_array_equal(
                    &f(&[1.0, f64::NAN]),
                    &f(&[f64::NAN, 1.0]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_inf_ok",
            Box::new(|| {
                t(assert_array_equal(
                    &f(&[f64::INFINITY, -f64::INFINITY]),
                    &f(&[f64::INFINITY, -f64::INFINITY]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_inf_sign",
            Box::new(|| {
                t(assert_array_equal(
                    &f(&[f64::INFINITY, 1.0]),
                    &f(&[-f64::INFINITY, 1.0]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_err_msg",
            Box::new(|| {
                t(assert_array_equal(
                    &NdArray::from_values(vec![1_i64, 2_i64]),
                    &NdArray::from_values(vec![1_i64, 3_i64]),
                    "my message",
                    true,
                ))
            }),
        ),
        (
            "test_equal_not_verbose",
            Box::new(|| {
                t(assert_array_equal(
                    &NdArray::from_values(vec![1_i64, 2_i64]),
                    &NdArray::from_values(vec![1_i64, 3_i64]),
                    "",
                    false,
                ))
            }),
        ),
        (
            "test_equal_many_mismatches",
            Box::new(|| {
                t(assert_array_equal(
                    &arange(0_i64, 12, 1).unwrap(),
                    &flip(&arange(0_i64, 12, 1).unwrap(), None).unwrap(),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_2d_positions",
            Box::new(|| {
                t(assert_array_equal(
                    &arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap(),
                    &array2(vec![vec![0_i64, 1, 9], vec![3, 8, 5]]).unwrap(),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_unsigned",
            Box::new(|| {
                t(assert_array_equal(
                    &NdArray::from_values(vec![1_u8, 2]),
                    &NdArray::from_values(vec![1_u8, 5]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_zero_expected",
            Box::new(|| {
                t(assert_array_equal(
                    &f(&[1.0, 2.0]),
                    &f(&[0.0, 2.0]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_long_repr",
            Box::new(|| {
                t(assert_array_equal(
                    &arange(0.0, 40.0, 1.0).unwrap(),
                    &arange(1.0, 41.0, 1.0).unwrap(),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_equal_scalar_fn_ok",
            Box::new(|| t(assert_equal_scalar(3.5_f64, 3.5, "", true))),
        ),
        (
            "test_equal_scalar_fn_nan",
            Box::new(|| t(assert_equal_scalar(f64::NAN, f64::NAN, "", true))),
        ),
        (
            "test_equal_scalar_fn_signed_zero",
            Box::new(|| t(assert_equal_scalar(0.0_f64, -0.0, "", true))),
        ),
        (
            "test_equal_scalar_fn_mismatch",
            Box::new(|| t(assert_equal_scalar(3_i64, 4, "", true))),
        ),
        (
            "test_equal_scalar_fn_message",
            Box::new(|| t(assert_equal_scalar(1.5_f64, 2.5, "oops", true))),
        ),
        (
            "test_almost_equal_ok",
            Box::new(|| {
                t(assert_array_almost_equal(
                    &f(&[1.0, 2.0]),
                    &f(&[1.0000001, 2.0]),
                    6,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_almost_equal_fail",
            Box::new(|| {
                t(assert_array_almost_equal(
                    &f(&[1.0, 2.0]),
                    &f(&[1.001, 2.0]),
                    3,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_almost_equal_scalar_ok",
            Box::new(|| t(assert_almost_equal(1.0, 1.00000001, 7, "", true))),
        ),
        (
            "test_almost_equal_scalar_fail",
            Box::new(|| t(assert_almost_equal(1.0, 1.1, 2, "", true))),
        ),
        (
            "test_almost_equal_scalar_nan",
            Box::new(|| t(assert_almost_equal(f64::NAN, f64::NAN, 7, "", true))),
        ),
        (
            "test_almost_equal_scalar_inf",
            Box::new(|| {
                t(assert_almost_equal(
                    f64::INFINITY,
                    -f64::INFINITY,
                    7,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_approx_equal_ok",
            Box::new(|| t(assert_approx_equal(123456.0, 123456.01, 6, "", true))),
        ),
        (
            "test_approx_equal_fail",
            Box::new(|| t(assert_approx_equal(123456.0, 123556.0, 6, "", true))),
        ),
        (
            "test_allclose_ok",
            Box::new(|| {
                t(assert_allclose(
                    &f(&[1.0, 2.0]),
                    &f(&[1.0000001, 2.0]),
                    1e-6,
                    0.0,
                    true,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_allclose_fail",
            Box::new(|| {
                t(assert_allclose(
                    &f(&[1.0, 2.0]),
                    &f(&[1.1, 2.0]),
                    1e-7,
                    0.0,
                    true,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_allclose_atol",
            Box::new(|| {
                t(assert_allclose(
                    &f(&[0.0, 1.0]),
                    &f(&[1e-9, 1.0]),
                    1e-7,
                    1e-8,
                    true,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_allclose_nan_not_equal",
            Box::new(|| {
                t(assert_allclose(
                    &f(&[f64::NAN]),
                    &f(&[f64::NAN]),
                    1e-7,
                    0.0,
                    false,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_allclose_inf",
            Box::new(|| {
                t(assert_allclose(
                    &f(&[f64::INFINITY, 1.0]),
                    &f(&[f64::INFINITY, 1.5]),
                    1e-7,
                    0.0,
                    true,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_allclose_zero_desired",
            Box::new(|| {
                t(assert_allclose(
                    &f(&[1e-12]),
                    &f(&[0.0]),
                    1e-7,
                    0.0,
                    true,
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_less_ok",
            Box::new(|| {
                t(assert_array_less(
                    &f(&[1.0, 2.0]),
                    &f(&[2.0, 3.0]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_less_fail",
            Box::new(|| {
                t(assert_array_less(
                    &f(&[1.0, 3.0]),
                    &f(&[2.0, 3.0]),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_less_scalar_bound",
            Box::new(|| {
                t(assert_array_less(
                    &f(&[1.0, 5.0]),
                    &f(&[4.0]).reshape(&[]).unwrap(),
                    "",
                    true,
                ))
            }),
        ),
        (
            "test_max_ulp_ok",
            Box::new(|| {
                assert_array_max_ulp(&f(&[1.0]), &f(&[1.0 + 2.2e-16]), 1.0).unwrap();
                "ok".py_repr()
            }),
        ),
        (
            "test_max_ulp_fail",
            Box::new(|| t(assert_array_max_ulp(&f(&[1.0]), &f(&[1.0000001]), 1.0).map(|_| ()))),
        ),
        (
            "test_nulp_ok",
            Box::new(|| {
                t(assert_array_almost_equal_nulp(
                    &f(&[1.0]),
                    &f(&[1.0 + 2.2e-16]),
                    2.0,
                ))
            }),
        ),
        (
            "test_nulp_fail",
            Box::new(|| {
                t(assert_array_almost_equal_nulp(
                    &f(&[1.0]),
                    &f(&[1.001]),
                    2.0,
                ))
            }),
        ),
        (
            "test_string_equal_ok",
            Box::new(|| t(assert_string_equal("abc", "abc"))),
        ),
        (
            "test_string_equal_fail_head",
            Box::new(|| {
                assert_string_equal("abc", "abd")
                    .map_or_else(
                        |e| e.message().chars().take(24).collect::<String>(),
                        |()| "ok".to_string(),
                    )
                    .py_repr()
            }),
        ),
        ("test_assert_true", Box::new(|| t(assert_(true, "m")))),
        (
            "test_assert_false",
            Box::new(|| t(assert_(false, "my msg"))),
        ),
        (
            "test_build_err_msg",
            Box::new(|| {
                build_err_msg(
                    &[
                        &NdArray::from_values(vec![1_i64, 2]),
                        &NdArray::from_values(vec![1_i64, 3]),
                    ],
                    "extra",
                    "Hdr",
                    true,
                    ["ACTUAL", "DESIRED"],
                    8,
                )
                .py_repr()
            }),
        ),
        (
            "test_build_err_msg_long_text",
            Box::new(|| {
                build_err_msg(
                    &[&f(&[1.5])],
                    &"e".repeat(80),
                    "H",
                    true,
                    ["ACTUAL", "DESIRED"],
                    8,
                )
                .py_repr()
            }),
        ),
        (
            "test_print_assert_equal_ok",
            Box::new(|| t(print_assert_equal("t", &1, &1))),
        ),
        (
            "test_print_assert_equal_fail",
            Box::new(|| t(print_assert_equal("t", &1, &2))),
        ),
    ]
}
