//! `nanfuncs` against NumPy: the cases of `tests/golden/cases/nanfuncs.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::QuantileMethod;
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
            "nan_nansum_vector",
            Box::new(|| {
                rep(&nansum(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nansum_2d_axis_None",
            Box::new(|| {
                arr(nansum(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                ))
            }),
        ),
        (
            "nan_nansum_2d_axis_0",
            Box::new(|| {
                arr(nansum(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nansum_2d_axis_1",
            Box::new(|| {
                arr(nansum(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nansum_all_nan_axis1",
            Box::new(|| {
                arr(nansum(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanprod_vector",
            Box::new(|| {
                rep(&nanprod(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nanprod_2d_axis_None",
            Box::new(|| {
                arr(nanprod(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                ))
            }),
        ),
        (
            "nan_nanprod_2d_axis_0",
            Box::new(|| {
                arr(nanprod(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nanprod_2d_axis_1",
            Box::new(|| {
                arr(nanprod(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanprod_all_nan_axis1",
            Box::new(|| {
                arr(nanprod(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanmean_vector",
            Box::new(|| {
                rep(&nanmean(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nanmean_2d_axis_None",
            Box::new(|| {
                arr(nanmean(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                ))
            }),
        ),
        (
            "nan_nanmean_2d_axis_0",
            Box::new(|| {
                arr(nanmean(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nanmean_2d_axis_1",
            Box::new(|| {
                arr(nanmean(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanmean_all_nan_axis1",
            Box::new(|| {
                arr(nanmean(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanmax_vector",
            Box::new(|| {
                rep(&nanmax(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nanmax_2d_axis_None",
            Box::new(|| {
                arr(nanmax(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                ))
            }),
        ),
        (
            "nan_nanmax_2d_axis_0",
            Box::new(|| {
                arr(nanmax(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nanmax_2d_axis_1",
            Box::new(|| {
                arr(nanmax(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanmax_all_nan_axis1",
            Box::new(|| {
                arr(nanmax(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanmin_vector",
            Box::new(|| {
                rep(&nanmin(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nanmin_2d_axis_None",
            Box::new(|| {
                arr(nanmin(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                ))
            }),
        ),
        (
            "nan_nanmin_2d_axis_0",
            Box::new(|| {
                arr(nanmin(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nanmin_2d_axis_1",
            Box::new(|| {
                arr(nanmin(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanmin_all_nan_axis1",
            Box::new(|| {
                arr(nanmin(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanmedian_vector",
            Box::new(|| {
                rep(&nanmedian(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nanmedian_2d_axis_None",
            Box::new(|| {
                arr(nanmedian(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                ))
            }),
        ),
        (
            "nan_nanmedian_2d_axis_0",
            Box::new(|| {
                arr(nanmedian(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nanmedian_2d_axis_1",
            Box::new(|| {
                arr(nanmedian(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanmedian_all_nan_axis1",
            Box::new(|| {
                arr(nanmedian(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nancumsum_vector",
            Box::new(|| {
                rep(&nancumsum(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nancumsum_2d_axis_None",
            Box::new(|| {
                arr(nancumsum(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                ))
            }),
        ),
        (
            "nan_nancumsum_2d_axis_0",
            Box::new(|| {
                arr(nancumsum(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nancumsum_2d_axis_1",
            Box::new(|| {
                arr(nancumsum(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nancumsum_all_nan_axis1",
            Box::new(|| {
                arr(nancumsum(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nancumprod_vector",
            Box::new(|| {
                rep(&nancumprod(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nancumprod_2d_axis_None",
            Box::new(|| {
                arr(nancumprod(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                ))
            }),
        ),
        (
            "nan_nancumprod_2d_axis_0",
            Box::new(|| {
                arr(nancumprod(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nancumprod_2d_axis_1",
            Box::new(|| {
                arr(nancumprod(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nancumprod_all_nan_axis1",
            Box::new(|| {
                arr(nancumprod(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanvar_vector",
            Box::new(|| {
                rep(&nanvar(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None, 0).unwrap())
            }),
        ),
        (
            "nan_nanvar_ddof",
            Box::new(|| {
                rep(&nanvar(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None, 1).unwrap())
            }),
        ),
        (
            "nan_nanvar_2d_axis_None",
            Box::new(|| {
                arr(nanvar(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                    0,
                ))
            }),
        ),
        (
            "nan_nanvar_2d_axis_0",
            Box::new(|| {
                arr(nanvar(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                    0,
                ))
            }),
        ),
        (
            "nan_nanvar_2d_axis_1",
            Box::new(|| {
                arr(nanvar(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                    0,
                ))
            }),
        ),
        (
            "nan_nanvar_all_nan_axis1",
            Box::new(|| {
                arr(nanvar(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                    0,
                ))
            }),
        ),
        (
            "nan_nanstd_vector",
            Box::new(|| {
                rep(&nanstd(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None, 0).unwrap())
            }),
        ),
        (
            "nan_nanstd_ddof",
            Box::new(|| {
                rep(&nanstd(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None, 1).unwrap())
            }),
        ),
        (
            "nan_nanstd_2d_axis_None",
            Box::new(|| {
                arr(nanstd(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    None,
                    0,
                ))
            }),
        ),
        (
            "nan_nanstd_2d_axis_0",
            Box::new(|| {
                arr(nanstd(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                    0,
                ))
            }),
        ),
        (
            "nan_nanstd_2d_axis_1",
            Box::new(|| {
                arr(nanstd(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                    0,
                ))
            }),
        ),
        (
            "nan_nanstd_all_nan_axis1",
            Box::new(|| {
                arr(nanstd(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                    0,
                ))
            }),
        ),
        (
            "nan_nanargmax_vector",
            Box::new(|| {
                rep(&nanargmax(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nanargmax_2d_axis_0",
            Box::new(|| {
                arr(nanargmax(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nanargmax_2d_axis_1",
            Box::new(|| {
                arr(nanargmax(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanargmax_all_nan",
            Box::new(|| {
                arr(nanargmax(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanargmin_vector",
            Box::new(|| {
                rep(&nanargmin(&f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]), None).unwrap())
            }),
        ),
        (
            "nan_nanargmin_2d_axis_0",
            Box::new(|| {
                arr(nanargmin(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(0),
                ))
            }),
        ),
        (
            "nan_nanargmin_2d_axis_1",
            Box::new(|| {
                arr(nanargmin(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanargmin_all_nan",
            Box::new(|| {
                arr(nanargmin(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    Some(1),
                ))
            }),
        ),
        (
            "nan_nanquantile_linear",
            Box::new(|| {
                rep(&nanquantile(
                    &f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]),
                    &f(&[0.5]),
                    None,
                    QuantileMethod::Linear,
                )
                .unwrap()
                .reshape(&[])
                .unwrap())
            }),
        ),
        (
            "nan_nanpercentile_linear_axis1",
            Box::new(|| {
                rep(&nanpercentile(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    &f(&[50.0]),
                    Some(1),
                    QuantileMethod::Linear,
                )
                .unwrap()
                .reshape(&[2])
                .unwrap())
            }),
        ),
        (
            "nan_nanquantile_lower",
            Box::new(|| {
                rep(&nanquantile(
                    &f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]),
                    &f(&[0.25]),
                    None,
                    QuantileMethod::Lower,
                )
                .unwrap()
                .reshape(&[])
                .unwrap())
            }),
        ),
        (
            "nan_nanpercentile_lower_axis1",
            Box::new(|| {
                rep(&nanpercentile(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    &f(&[25.0]),
                    Some(1),
                    QuantileMethod::Lower,
                )
                .unwrap()
                .reshape(&[2])
                .unwrap())
            }),
        ),
        (
            "nan_nanquantile_nearest",
            Box::new(|| {
                rep(&nanquantile(
                    &f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]),
                    &f(&[0.9]),
                    None,
                    QuantileMethod::Nearest,
                )
                .unwrap()
                .reshape(&[])
                .unwrap())
            }),
        ),
        (
            "nan_nanpercentile_nearest_axis1",
            Box::new(|| {
                rep(&nanpercentile(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    &f(&[90.0]),
                    Some(1),
                    QuantileMethod::Nearest,
                )
                .unwrap()
                .reshape(&[2])
                .unwrap())
            }),
        ),
        (
            "nan_nanquantile_midpoint",
            Box::new(|| {
                rep(&nanquantile(
                    &f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]),
                    &f(&[0.1]),
                    None,
                    QuantileMethod::Midpoint,
                )
                .unwrap()
                .reshape(&[])
                .unwrap())
            }),
        ),
        (
            "nan_nanpercentile_midpoint_axis1",
            Box::new(|| {
                rep(&nanpercentile(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    &f(&[10.0]),
                    Some(1),
                    QuantileMethod::Midpoint,
                )
                .unwrap()
                .reshape(&[2])
                .unwrap())
            }),
        ),
        (
            "nan_nanquantile_hazen",
            Box::new(|| {
                rep(&nanquantile(
                    &f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]),
                    &f(&[0.75]),
                    None,
                    QuantileMethod::Hazen,
                )
                .unwrap()
                .reshape(&[])
                .unwrap())
            }),
        ),
        (
            "nan_nanpercentile_hazen_axis1",
            Box::new(|| {
                rep(&nanpercentile(
                    &array2(vec![vec![1.5, f64::NAN, -3.0], vec![4.0, 5.25, 2.0]]).unwrap(),
                    &f(&[75.0]),
                    Some(1),
                    QuantileMethod::Hazen,
                )
                .unwrap()
                .reshape(&[2])
                .unwrap())
            }),
        ),
        (
            "nan_nanquantile_all_nan_row",
            Box::new(|| {
                rep(&nanquantile(
                    &array2(vec![
                        vec![1.0, f64::NAN, 3.0],
                        vec![4.0, 5.0, f64::NAN],
                        vec![f64::NAN, f64::NAN, f64::NAN],
                    ])
                    .unwrap(),
                    &f(&[0.25, 0.75]),
                    Some(1),
                    QuantileMethod::Linear,
                )
                .unwrap())
            }),
        ),
        (
            "nan_nanquantile_bad_q",
            Box::new(|| {
                arr(nanquantile(
                    &f(&[1.0, f64::NAN, 3.5, -2.0, f64::NAN, 7.0]),
                    &f(&[1.5]),
                    None,
                    QuantileMethod::Linear,
                ))
            }),
        ),
        (
            "nan_nansum_f32",
            Box::new(|| {
                rep(
                    &nansum(&NdArray::from_values(vec![1.5_f32, f32::NAN, 2.25]), None)
                        .unwrap()
                        .map(|&v| f64::from(v)),
                )
            }),
        ),
        (
            "nan_nanmean_empty",
            Box::new(|| rep(&nanmean(&NdArray::<f64>::from_values(vec![]), None).unwrap())),
        ),
        (
            "nan_nanmedian_even",
            Box::new(|| {
                rep(&nanmedian(&f(&[4.0, f64::NAN, 1.0, 3.0, 2.0, f64::NAN]), None).unwrap())
            }),
        ),
    ]
}
