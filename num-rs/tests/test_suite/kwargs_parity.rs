//! The keyword arguments of the reductions (`keepdims`, `where`, `initial`) against NumPy: the cases of
//! `tests/golden/cases/kwargs.py`.
#![allow(clippy::all)]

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

fn f(items: &[f64]) -> NdArray<f64> {
    NdArray::from_values(items.to_vec())
}

fn mat(items: &[f64]) -> NdArray<f64> {
    f(items).reshape(&[2, 3]).unwrap()
}

/// `np.arange(6).reshape(2,3)`.
fn ia() -> NdArray<i64> {
    arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()
}

/// `np.arange(24).reshape(2,3,4)`.
fn ib() -> NdArray<i64> {
    arange(0_i64, 24, 1).unwrap().reshape(&[2, 3, 4]).unwrap()
}

fn fa() -> NdArray<f64> {
    mat(&[1.5, -2.0, 4.0, 0.5, 3.0, -1.0])
}

fn na() -> NdArray<f64> {
    mat(&[1.0, f64::NAN, 3.0, f64::NAN, f64::NAN, 6.0])
}

fn mask() -> NdArray<bool> {
    NdArray::from_values(vec![true, false, true, true, true, false])
        .reshape(&[2, 3])
        .unwrap()
}

fn row_mask() -> NdArray<bool> {
    NdArray::from_values(vec![true, false, true])
}

fn none() -> NdArray<bool> {
    NdArray::from_values(vec![false; 6])
        .reshape(&[2, 3])
        .unwrap()
}

fn q2() -> NdArray<f64> {
    f(&[0.25, 0.75])
}

fn average_of(r: Result<Average>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a.average))
}

macro_rules! cases {
    ($($name:literal => $body:expr),* $(,)?) => {
        vec![$(($name, Box::new(|| $body) as Box<dyn Fn() -> String>)),*]
    };
}

pub fn cases() -> Vec<Case> {
    cases! {
        "kw_sum_keepdims_none" => arr(ia().sum_with(&Reduce::new().keepdims(true))),
        "kw_sum_keepdims_axis0" => arr(ia().sum_with(&Reduce::new().axis(0).keepdims(true))),
        "kw_sum_keepdims_axis1" => arr(ia().sum_with(&Reduce::new().axis(1).keepdims(true))),
        "kw_sum_keepdims_negative_axis" => arr(ib().sum_with(&Reduce::new().axis(-1).keepdims(true))),
        "kw_sum_keepdims_3d_middle" => arr(ib().sum_with(&Reduce::new().axis(1).keepdims(true))),
        "kw_sum_keepdims_false" => arr(ia().sum_with(&Reduce::new().axis(1).keepdims(false))),
        "kw_sum_keepdims_bad_axis" => arr(ia().sum_with(&Reduce::new().axis(2).keepdims(true))),
        "kw_sum_initial" => arr(ia().sum_with(&Reduce::new().initial(10))),
        "kw_sum_initial_axis" => arr(fa().sum_with(&Reduce::new().axis(1).initial(0.25))),
        "kw_sum_where" => arr(fa().sum_with(&Reduce::new().where_(&mask()))),
        "kw_sum_where_axis0" => arr(fa().sum_with(&Reduce::new().axis(0).where_(&mask()))),
        "kw_sum_where_axis1_keepdims_initial" => arr(fa().sum_with(
            &Reduce::new().axis(1).where_(&mask()).keepdims(true).initial(100.0))),
        "kw_sum_where_broadcast_row" => arr(fa().sum_with(&Reduce::new().axis(1).where_(&row_mask()))),
        "kw_sum_where_empty_lane" => arr(fa().sum_with(&Reduce::new().axis(1).where_(&none()))),
        "kw_sum_where_int" => arr(ia().sum_with(&Reduce::new().axis(0).where_(&mask()))),
        "kw_sum_where_bad_shape" => arr(fa().sum_with(
            &Reduce::new().where_(&NdArray::from_values(vec![true; 4])))),
        "kw_prod_keepdims_axis1" => arr((&ia() + 1_i64).prod_with(&Reduce::new().axis(1).keepdims(true))),
        "kw_prod_keepdims_none" => arr((&ia() + 1_i64).prod_with(&Reduce::new().keepdims(true))),
        "kw_prod_initial" => arr((&ia() + 1_i64).prod_with(&Reduce::new().axis(0).initial(3))),
        "kw_prod_where" => arr(fa().prod_with(&Reduce::new().axis(1).where_(&mask()))),
        "kw_prod_where_initial_keepdims" => arr(fa().prod_with(
            &Reduce::new().axis(0).where_(&mask()).initial(2.0).keepdims(true))),
        "kw_min_keepdims_axis0" => arr(fa().min_with(&Reduce::new().axis(0).keepdims(true))),
        "kw_min_keepdims_none" => arr(fa().min_with(&Reduce::new().keepdims(true))),
        "kw_max_keepdims_axis1" => arr(fa().max_with(&Reduce::new().axis(1).keepdims(true))),
        "kw_max_keepdims_3d" => arr(ib().max_with(&Reduce::new().axis(2).keepdims(true))),
        "kw_max_initial_larger" => arr(fa().max_with(&Reduce::new().axis(1).initial(10.0))),
        "kw_max_initial_smaller" => arr(fa().max_with(&Reduce::new().initial(-10.0))),
        "kw_min_initial" => arr(fa().min_with(&Reduce::new().axis(0).initial(0.0))),
        "kw_min_where_initial" => arr(fa().min_with(&Reduce::new().axis(1).where_(&mask()).initial(99.0))),
        "kw_max_where_initial_keepdims" => arr(fa().max_with(
            &Reduce::new().axis(0).where_(&mask()).initial(-99.0).keepdims(true))),
        "kw_max_where_empty_lane_initial" => arr(fa().max_with(
            &Reduce::new().axis(1).where_(&none()).initial(-7.0))),
        "kw_max_where_without_initial" => arr(fa().max_with(&Reduce::new().where_(&mask()))),
        "kw_min_where_without_initial" => arr(fa().min_with(&Reduce::new().axis(1).where_(&mask()))),
        "kw_max_nan" => arr(na().max_with(&Reduce::new().axis(1).initial(0.0))),
        "kw_min_empty_initial" => arr(zeros::<f64>(&[2, 0]).min_with(&Reduce::new().axis(1).initial(5.0))),
        "kw_min_empty_no_initial" => arr(zeros::<f64>(&[2, 0]).min_with(&Reduce::new().axis(1).keepdims(true))),
        "kw_any_keepdims_axis1" => arr(ia().map(|&v| v > 3).any_with(&Reduce::new().axis(1).keepdims(true))),
        "kw_any_keepdims_none" => arr(ia().map(|&v| v > 3).any_with(&Reduce::new().keepdims(true))),
        "kw_all_keepdims_axis0" => arr(ia().map(|&v| v > 0).all_with(&Reduce::new().axis(0).keepdims(true))),
        "kw_any_where" => arr(ia().map(|&v| v > 3).any_with(&Reduce::new().axis(1).where_(&mask()))),
        "kw_all_where" => arr(ia().map(|&v| v > 3).all_with(&Reduce::new().axis(1).where_(&mask()))),
        "kw_all_where_empty_lane" => arr(ia().map(|&v| v > 3).all_with(&Reduce::new().axis(1).where_(&none()))),
        "kw_any_where_empty_lane_keepdims" => arr(ia().map(|&v| v > 3).any_with(
            &Reduce::new().axis(0).where_(&none()).keepdims(true))),
        "kw_mean_keepdims_axis1" => arr(mean_with(&fa(), &Reduce::new().axis(1).keepdims(true))),
        "kw_mean_keepdims_none" => arr(mean_with(&fa(), &Reduce::new().keepdims(true))),
        "kw_mean_where" => arr(mean_with(&fa(), &Reduce::new().where_(&mask()))),
        "kw_mean_where_axis0_keepdims" => arr(mean_with(&fa(), &Reduce::new().axis(0).where_(&mask()).keepdims(true))),
        "kw_mean_where_empty_lane" => arr(mean_with(&fa(), &Reduce::new().axis(1).where_(&none()))),
        "kw_mean_int_where" => arr(mean_with(&ia(), &Reduce::new().axis(1).where_(&mask()))),
        "kw_var_keepdims_axis0" => arr(var_with(&fa(), &Reduce::new().axis(0).keepdims(true), 0)),
        "kw_var_keepdims_ddof" => arr(var_with(&fa(), &Reduce::new().axis(1).keepdims(true), 1)),
        "kw_var_where" => arr(var_with(&fa(), &Reduce::new().where_(&mask()), 0)),
        "kw_var_where_axis1_ddof" => arr(var_with(&fa(), &Reduce::new().axis(1).where_(&mask()), 1)),
        "kw_std_keepdims" => arr(std_with(&fa(), &Reduce::new().axis(1).keepdims(true), 0)),
        "kw_std_where_axis0" => arr(std_with(&fa(), &Reduce::new().axis(0).where_(&mask()).keepdims(true), 0)),
        "kw_argmin_keepdims_axis1" => arr(fa().argmin_keepdims(Some(1), true)),
        "kw_argmax_keepdims_axis0" => arr(fa().argmax_keepdims(Some(0), true)),
        "kw_argmax_keepdims_none" => arr(fa().argmax_keepdims(None, true)),
        "kw_count_nonzero_keepdims_axis1" => arr(count_nonzero_keepdims(&ia(), Some(1), true)),
        "kw_count_nonzero_keepdims_none" => arr(count_nonzero_keepdims(&ia(), None, true)),
        "kw_ptp_keepdims_axis1" => arr(ptp_keepdims(&fa(), Some(1), true)),
        "kw_ptp_keepdims_none" => arr(ptp_keepdims(&ia(), None, true)),
        "kw_median_keepdims_axis1" => arr(median_keepdims(&fa(), Some(1), true)),
        "kw_median_keepdims_none" => arr(median_keepdims(&fa(), None, true)),
        "kw_quantile_keepdims_axis1" => arr(quantile_keepdims(&fa(), &q2(), Some(1), QuantileMethod::Linear, true)),
        "kw_quantile_keepdims_none" => arr(quantile_keepdims(&fa(), &f(&[0.5]), None, QuantileMethod::Linear, true)),
        "kw_percentile_keepdims_axis0" => arr(percentile_keepdims(&fa(), &f(&[10.0, 90.0]), Some(0), QuantileMethod::Linear, true)),
        "kw_average_keepdims_axis1" => average_of(average_keepdims(&fa(), Some(1), None, true)),
        "kw_average_weights_keepdims" => average_of(average_keepdims(&fa(), Some(1), Some(&f(&[1.0, 2.0, 3.0])), true)),
        "kw_nansum_keepdims" => arr(nansum_with(&na(), &Reduce::new().axis(1).keepdims(true))),
        "kw_nansum_initial" => arr(nansum_with(&na(), &Reduce::new().axis(0).initial(1.0))),
        "kw_nansum_where" => arr(nansum_with(&na(), &Reduce::new().axis(1).where_(&mask()))),
        "kw_nansum_where_empty_initial_keepdims" => arr(nansum_with(
            &na(), &Reduce::new().axis(1).where_(&none()).initial(2.0).keepdims(true))),
        "kw_nanprod_keepdims_initial" => arr(nanprod_with(&na(), &Reduce::new().axis(1).initial(2.0).keepdims(true))),
        "kw_nanprod_where" => arr(nanprod_with(&na(), &Reduce::new().where_(&mask()))),
        "kw_nanmean_keepdims" => arr(nanmean_with(&na(), &Reduce::new().axis(0).keepdims(true))),
        "kw_nanmean_where" => arr(nanmean_with(&na(), &Reduce::new().axis(1).where_(&mask()))),
        "kw_nanvar_keepdims_ddof" => arr(nanvar_with(&na(), &Reduce::new().axis(1).keepdims(true), 1)),
        "kw_nanvar_where" => arr(nanvar_with(&na(), &Reduce::new().axis(1).where_(&mask()), 0)),
        "kw_nanstd_keepdims" => arr(nanstd_with(&na(), &Reduce::new().axis(1).keepdims(true), 0)),
        "kw_nanmax_keepdims" => arr(nanmax_with(&na(), &Reduce::new().axis(1).keepdims(true))),
        "kw_nanmin_keepdims_none" => arr(nanmin_with(&na(), &Reduce::new().keepdims(true))),
        "kw_nanmax_initial" => arr(nanmax_with(&na(), &Reduce::new().axis(1).initial(4.0))),
        "kw_nanmin_where_initial" => arr(nanmin_with(&na(), &Reduce::new().axis(0).where_(&mask()).initial(50.0))),
        "kw_nanmax_where_without_initial" => arr(nanmax_with(&na(), &Reduce::new().where_(&mask()))),
        "kw_nanargmax_keepdims" => arr(nanargmax_keepdims(&na(), Some(1), true)),
        "kw_nanargmin_keepdims_none" => arr(nanargmin_keepdims(&na(), None, true)),
        "kw_nanmedian_keepdims" => arr(nanmedian_keepdims(&na(), Some(1), true)),
        "kw_nanquantile_keepdims" => arr(nanquantile_keepdims(&na(), &q2(), Some(1), QuantileMethod::Linear, true)),
        "kw_nanpercentile_keepdims_none" => arr(nanpercentile_keepdims(&na(), &f(&[50.0]), None, QuantileMethod::Linear, true)),
    }
}

/// The behaviour that has no NumPy twin: `*_into`, `initial` where NumPy has none, and the `Reduce` builder.
#[test]
fn into_variants_write_through_views() {
    let a = ia();
    let out = zeros::<i64>(&[3]);
    a.sum_into(Some(0), &out).unwrap();
    assert_eq!(out.to_vec(), vec![3, 5, 7]);
    a.prod_into(Some(0), &out).unwrap();
    assert_eq!(out.to_vec(), vec![0, 4, 10]);
    a.max_into(Some(0), &out).unwrap();
    assert_eq!(out.to_vec(), vec![3, 4, 5]);
    a.min_into(Some(0), &out).unwrap();
    assert_eq!(out.to_vec(), vec![0, 1, 2]);
    // a view of a bigger array
    let big = zeros::<i64>(&[2, 6]);
    let view = big.slice(&[Idx::at(1), Idx::range(0, 3)]).unwrap();
    a.sum_into(Some(0), &view).unwrap();
    assert_eq!(big.to_vec(), vec![0, 0, 0, 0, 0, 0, 3, 5, 7, 0, 0, 0]);
    // the shape has to be the shape of the result
    assert_eq!(
        a.sum_into(Some(1), &out).unwrap_err().kind().name(),
        "ValueError"
    );
    let mean_out = zeros::<f64>(&[2]);
    mean_into(&ia(), Some(1), &mean_out).unwrap();
    assert_eq!(mean_out.to_vec(), vec![1.0, 4.0]);
}

#[test]
fn initial_is_refused_where_numpy_has_none() {
    let any = ia().any_with(&Reduce::new().initial(1));
    assert_eq!(any.unwrap_err().kind().name(), "TypeError");
    let mean = mean_with(&fa(), &Reduce::new().initial(1.0));
    assert_eq!(mean.unwrap_err().kind().name(), "TypeError");
    let nanmean = nanmean_with(&na(), &Reduce::new().initial(1.0));
    assert_eq!(nanmean.unwrap_err().kind().name(), "TypeError");
}

#[test]
fn float_sums_with_where_match_a_plain_sum_of_the_selected() {
    let data = NdArray::from_fn(&[4, 25], |ix| ((ix[0] * 25 + ix[1]) % 7) as f64 * 0.5 - 1.0);
    let keep = data.map(|&v| v > -0.75);
    let got = data.sum_with(&Reduce::new().axis(1).where_(&keep)).unwrap();
    for (row, g) in got.to_vec().iter().enumerate() {
        let want: f64 = (0..25)
            .map(|j| data.get(&[row as isize, j as isize]).unwrap())
            .filter(|&v| v > -0.75)
            .sum();
        assert_eq!(*g, want);
    }
}
