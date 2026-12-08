//! The keyword arguments of NumPy's reductions: `keepdims`, `where=`, `initial=` and `out=`.
//!
//! Rust has no keyword arguments, so the plain functions (`a.sum(axis)`, `median(&a, axis)`, ...) keep their short form and
//! the extra arguments live next to them in two forms:
//!
//! - the reductions that take `where=` and `initial=` in NumPy (`sum`, `prod`, `min`, `max`, `any`, `all`, `mean`, `var`,
//!   `std` and the `nan` versions of them) get a `*_with` variant that takes a [`Reduce`], a small builder holding the axis,
//!   `keepdims`, `initial` and `where_`: `a.sum_with(&Reduce::new().axis(1).keepdims(true))`;
//! - the reductions that only gain `keepdims` (`argmin`, `argmax`, `ptp`, `median`, `quantile`, `percentile`, `average`,
//!   `count_nonzero`, `nanargmin`, `nanargmax`, `nanmedian`, `nanquantile`, `nanpercentile`) get a `*_keepdims` variant with
//!   one more `keepdims: bool` after `axis`, the way [`crate::linalg::norm`] takes it.
//!
//! `dtype=` has no counterpart: the element type is a Rust type, so convert with `astype` or `map` first. `out=` is
//! offered as `sum_into`, `prod_into`, `min_into`, `max_into` and `mean_into`, which write the result into an existing
//! array (a view of a bigger one included); the result is computed first and then copied, so they save no allocation.
//! `cumsum`, `cumprod` and the other non-reducing functions have no `keepdims` in NumPy either.
//!
//! Sums with `where=` add the selected elements one after the other, not pairwise, so for floats they can differ from
//! NumPy in the last bit when a lane holds more than eight selected elements.

use std::ops::{Add, Mul};

use num_core::{One, Zero};

use crate::error::{ErrorKind, NumError, Result};
use crate::logic::Truthy;
use crate::nanfuncs::{self, NanFloat};
use crate::ndarray::{NdArray, normalize_axis_public};
use crate::statistics::{self, Average, QuantileMethod};

/// The axis, `keepdims`, `initial` and `where` of one reduction (what NumPy takes as keyword arguments).
///
/// ```
/// use num_rs::prelude::*;
/// let a = array2(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
/// let keep = a.sum_with(&Reduce::new().axis(1).keepdims(true)).unwrap();
/// assert_eq!(keep.shape(), &[2, 1]);
/// let masked = a.sum_with(&Reduce::new().where_(&a.map(|&v| v > 1.5))).unwrap();
/// assert_eq!(masked.item().unwrap(), 9.0);
/// ```
#[derive(Clone, Debug)]
pub struct Reduce<'a, T> {
    pub(crate) axis: Option<isize>,
    pub(crate) keepdims: bool,
    pub(crate) initial: Option<T>,
    pub(crate) where_: Option<&'a NdArray<bool>>,
}

impl<T> Default for Reduce<'_, T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, T> Reduce<'a, T> {
    /// A reduction over the whole array, without `keepdims`, `initial` or `where`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            axis: None,
            keepdims: false,
            initial: None,
            where_: None,
        }
    }

    /// `axis=`: reduce along this axis (the whole array without it).
    #[must_use]
    pub fn axis(mut self, axis: isize) -> Self {
        self.axis = Some(axis);
        self
    }

    /// `axis=` as an `Option`, `None` for the whole array.
    #[must_use]
    pub fn axis_opt(mut self, axis: Option<isize>) -> Self {
        self.axis = axis;
        self
    }

    /// `keepdims=`: leave the reduced axis in the result with length one.
    #[must_use]
    pub fn keepdims(mut self, keepdims: bool) -> Self {
        self.keepdims = keepdims;
        self
    }

    /// `initial=`: the value the reduction starts from (`sum`, `prod`, `min`, `max` and their `nan` versions).
    #[must_use]
    pub fn initial(mut self, initial: T) -> Self {
        self.initial = Some(initial);
        self
    }

    /// `where=`: only the elements where the mask is true take part; the mask broadcasts to the array.
    #[must_use]
    pub fn where_(mut self, mask: &'a NdArray<bool>) -> Self {
        self.where_ = Some(mask);
        self
    }
}

/// The shape a reduction leaves: the axis removed, or kept with length one.
pub(crate) fn kept_shape(
    in_shape: &[usize],
    axis: Option<isize>,
    keepdims: bool,
) -> Result<Vec<usize>> {
    match axis {
        None => Ok(if keepdims {
            vec![1; in_shape.len()]
        } else {
            Vec::new()
        }),
        Some(a) => {
            let ax = normalize_axis_public(a, in_shape.len())?;
            let mut shape = in_shape.to_vec();
            if keepdims {
                shape[ax] = 1;
            } else {
                shape.remove(ax);
            }
            Ok(shape)
        }
    }
}

/// `result` (whose shape is `prefix` followed by the reduced shape) with the reduced axis kept, if `keepdims`.
pub(crate) fn with_keepdims<R: Clone>(
    result: NdArray<R>,
    in_shape: &[usize],
    axis: Option<isize>,
    keepdims: bool,
    prefix: &[usize],
) -> Result<NdArray<R>> {
    if !keepdims {
        return Ok(result);
    }
    let mut shape = prefix.to_vec();
    shape.extend(kept_shape(in_shape, axis, true)?);
    NdArray::from_vec(result.to_vec(), &shape)
}

/// The lanes of `a` along `axis`, keeping only the elements the mask selects.
pub(crate) fn masked_lanes<T: Clone>(
    a: &NdArray<T>,
    axis: Option<isize>,
    mask: Option<&NdArray<bool>>,
) -> Result<(Vec<usize>, Vec<Vec<T>>)> {
    let (shape, rows) = a.lanes(axis)?;
    let Some(mask) = mask else {
        return Ok((shape, rows));
    };
    let mask = mask.broadcast_to(a.shape()).map_err(|_| {
        NumError::value("where mask could not be broadcast to the shape of the array")
    })?;
    let (_, mask_rows) = mask.lanes(axis)?;
    let rows = rows
        .into_iter()
        .zip(mask_rows)
        .map(|(row, keep)| {
            row.into_iter()
                .zip(keep)
                .filter_map(|(x, k)| k.then_some(x))
                .collect()
        })
        .collect();
    Ok((shape, rows))
}

pub(crate) fn reject_initial<T>(o: &Reduce<'_, T>, name: &str) -> Result<()> {
    if o.initial.is_some() {
        return Err(NumError::new(
            ErrorKind::Type,
            format!("{name}() got an unexpected keyword argument 'initial'"),
        ));
    }
    Ok(())
}

/// `out[...] = result`, for an `out` of exactly the shape of the result.
fn write_out<T: Clone>(result: &NdArray<T>, out: &NdArray<T>) -> Result<()> {
    if result.shape() != out.shape() {
        return Err(NumError::value(format!(
            "output parameter has shape {:?}, the result has shape {:?}",
            out.shape(),
            result.shape()
        )));
    }
    out.assign(result)
}

/// The better of two values for `min` (`max`), a NaN winning.
fn pick<T: PartialOrd + Clone>(acc: T, x: T, max: bool) -> T {
    if acc.partial_cmp(&acc).is_none() {
        return acc;
    }
    if x.partial_cmp(&x).is_none() {
        return x;
    }
    if if max { x > acc } else { x < acc } {
        x
    } else {
        acc
    }
}

impl<T: Clone> NdArray<T> {
    /// `a.sum(axis, keepdims=, initial=, where=)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range; `ValueError` if `where_` does not broadcast.
    pub fn sum_with(&self, o: &Reduce<'_, T>) -> Result<NdArray<T>>
    where
        T: Zero + Add<Output = T>,
    {
        let r = if o.where_.is_none() {
            let s = self.sum(o.axis)?;
            match &o.initial {
                Some(i) => s.map(|x| i.clone() + x.clone()),
                None => s,
            }
        } else {
            let (shape, rows) = masked_lanes(self, o.axis, o.where_)?;
            let start = o.initial.clone().unwrap_or_else(T::zero);
            let data = rows
                .into_iter()
                .map(|r| r.into_iter().fold(start.clone(), |a, b| a + b))
                .collect();
            NdArray::from_vec(data, &shape)?
        };
        with_keepdims(r, self.shape(), o.axis, o.keepdims, &[])
    }

    /// `a.prod(axis, keepdims=, initial=, where=)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range; `ValueError` if `where_` does not broadcast.
    pub fn prod_with(&self, o: &Reduce<'_, T>) -> Result<NdArray<T>>
    where
        T: One + Mul<Output = T>,
    {
        let r = if o.where_.is_none() {
            let s = self.prod(o.axis)?;
            match &o.initial {
                Some(i) => s.map(|x| i.clone() * x.clone()),
                None => s,
            }
        } else {
            let (shape, rows) = masked_lanes(self, o.axis, o.where_)?;
            let start = o.initial.clone().unwrap_or_else(T::one);
            let data = rows
                .into_iter()
                .map(|r| r.into_iter().fold(start.clone(), |a, b| a * b))
                .collect();
            NdArray::from_vec(data, &shape)?
        };
        with_keepdims(r, self.shape(), o.axis, o.keepdims, &[])
    }

    fn extremum_with(&self, o: &Reduce<'_, T>, max: bool) -> Result<NdArray<T>>
    where
        T: PartialOrd + 'static,
    {
        let r = if o.where_.is_none() && o.initial.is_none() {
            if max {
                self.max(o.axis)?
            } else {
                self.min(o.axis)?
            }
        } else {
            if o.where_.is_some() && o.initial.is_none() {
                return Err(NumError::value(format!(
                    "reduction operation '{}' does not have an identity, so to use a where mask one has to specify 'initial'",
                    if max { "maximum" } else { "minimum" }
                )));
            }
            let (shape, rows) = masked_lanes(self, o.axis, o.where_)?;
            let data = rows
                .into_iter()
                .map(|row| {
                    let mut items = row.into_iter();
                    let first = match &o.initial {
                        Some(i) => i.clone(),
                        None => items.next().ok_or_else(|| {
                            NumError::value(format!(
                                "zero-size array to reduction operation {} which has no identity",
                                if max { "maximum" } else { "minimum" }
                            ))
                        })?,
                    };
                    Ok(items.fold(first, |a, b| pick(a, b, max)))
                })
                .collect::<Result<Vec<T>>>()?;
            NdArray::from_vec(data, &shape)?
        };
        with_keepdims(r, self.shape(), o.axis, o.keepdims, &[])
    }

    /// `a.min(axis, keepdims=, initial=, where=)`; as in NumPy `where_` needs `initial` (`ValueError` otherwise), and so does an
    /// empty lane.
    ///
    /// # Errors
    /// `AxisError`; `ValueError` for an empty lane without `initial`, or a `where_` that does not broadcast.
    pub fn min_with(&self, o: &Reduce<'_, T>) -> Result<NdArray<T>>
    where
        T: PartialOrd + 'static,
    {
        self.extremum_with(o, false)
    }

    /// `a.max(axis, keepdims=, initial=, where=)`; as in NumPy `where_` needs `initial` (`ValueError` otherwise), and so does an
    /// empty lane.
    ///
    /// # Errors
    /// `AxisError`; `ValueError` for an empty lane without `initial`, or a `where_` that does not broadcast.
    pub fn max_with(&self, o: &Reduce<'_, T>) -> Result<NdArray<T>>
    where
        T: PartialOrd + 'static,
    {
        self.extremum_with(o, true)
    }

    /// `a.any(axis, keepdims=, where=)`: `initial` is not an argument of `any` (`TypeError`).
    ///
    /// # Errors
    /// `AxisError`; `TypeError` if `initial` is set; `ValueError` if `where_` does not broadcast.
    pub fn any_with(&self, o: &Reduce<'_, T>) -> Result<NdArray<bool>>
    where
        T: Truthy,
    {
        reject_initial(o, "any")?;
        let r = if o.where_.is_none() {
            self.any(o.axis)?
        } else {
            let (shape, rows) = masked_lanes(self, o.axis, o.where_)?;
            let data = rows.iter().map(|r| r.iter().any(Truthy::truthy)).collect();
            NdArray::from_vec(data, &shape)?
        };
        with_keepdims(r, self.shape(), o.axis, o.keepdims, &[])
    }

    /// `a.all(axis, keepdims=, where=)`: `initial` is not an argument of `all` (`TypeError`).
    ///
    /// # Errors
    /// `AxisError`; `TypeError` if `initial` is set; `ValueError` if `where_` does not broadcast.
    pub fn all_with(&self, o: &Reduce<'_, T>) -> Result<NdArray<bool>>
    where
        T: Truthy,
    {
        reject_initial(o, "all")?;
        let r = if o.where_.is_none() {
            self.all(o.axis)?
        } else {
            let (shape, rows) = masked_lanes(self, o.axis, o.where_)?;
            let data = rows.iter().map(|r| r.iter().all(Truthy::truthy)).collect();
            NdArray::from_vec(data, &shape)?
        };
        with_keepdims(r, self.shape(), o.axis, o.keepdims, &[])
    }

    /// `a.argmin(axis, keepdims=)`.
    ///
    /// # Errors
    /// As [`NdArray::argmin`].
    pub fn argmin_keepdims(&self, axis: Option<isize>, keepdims: bool) -> Result<NdArray<usize>>
    where
        T: PartialOrd + 'static,
    {
        with_keepdims(self.argmin(axis)?, self.shape(), axis, keepdims, &[])
    }

    /// `a.argmax(axis, keepdims=)`.
    ///
    /// # Errors
    /// As [`NdArray::argmax`].
    pub fn argmax_keepdims(&self, axis: Option<isize>, keepdims: bool) -> Result<NdArray<usize>>
    where
        T: PartialOrd + 'static,
    {
        with_keepdims(self.argmax(axis)?, self.shape(), axis, keepdims, &[])
    }

    /// `a.sum(axis, out=out)`: the sum written into `out`, which has the shape of the result.
    ///
    /// # Errors
    /// As [`NdArray::sum`]; `ValueError` if `out` has the wrong shape.
    pub fn sum_into(&self, axis: Option<isize>, out: &NdArray<T>) -> Result<()>
    where
        T: Zero + Add<Output = T>,
    {
        write_out(&self.sum(axis)?, out)
    }

    /// `a.prod(axis, out=out)`.
    ///
    /// # Errors
    /// As [`NdArray::prod`]; `ValueError` if `out` has the wrong shape.
    pub fn prod_into(&self, axis: Option<isize>, out: &NdArray<T>) -> Result<()>
    where
        T: One + Mul<Output = T>,
    {
        write_out(&self.prod(axis)?, out)
    }

    /// `a.min(axis, out=out)`.
    ///
    /// # Errors
    /// As [`NdArray::min`]; `ValueError` if `out` has the wrong shape.
    pub fn min_into(&self, axis: Option<isize>, out: &NdArray<T>) -> Result<()>
    where
        T: PartialOrd + 'static,
    {
        write_out(&self.min(axis)?, out)
    }

    /// `a.max(axis, out=out)`.
    ///
    /// # Errors
    /// As [`NdArray::max`]; `ValueError` if `out` has the wrong shape.
    pub fn max_into(&self, axis: Option<isize>, out: &NdArray<T>) -> Result<()>
    where
        T: PartialOrd + 'static,
    {
        write_out(&self.max(axis)?, out)
    }
}

/// `numpy.mean(a, axis, out=out)`: the mean written into `out`.
///
/// # Errors
/// As [`statistics::mean`]; `ValueError` if `out` has the wrong shape.
pub fn mean_into<T: crate::dtype::Promote>(
    a: &NdArray<T>,
    axis: Option<isize>,
    out: &NdArray<T::Float>,
) -> Result<()> {
    write_out(&statistics::mean(a, axis)?, out)
}

/// `numpy.count_nonzero(a, axis, keepdims=)`.
///
/// # Errors
/// As [`crate::count_nonzero`].
pub fn count_nonzero_keepdims<T: Clone + Zero>(
    a: &NdArray<T>,
    axis: Option<isize>,
    keepdims: bool,
) -> Result<NdArray<usize>> {
    with_keepdims(
        crate::count_nonzero(a, axis)?,
        a.shape(),
        axis,
        keepdims,
        &[],
    )
}

/// `numpy.ptp(a, axis, keepdims=)`.
///
/// # Errors
/// As [`statistics::ptp`].
pub fn ptp_keepdims<T: crate::promotion::Arith + PartialOrd + 'static>(
    a: &NdArray<T>,
    axis: Option<isize>,
    keepdims: bool,
) -> Result<NdArray<T>> {
    with_keepdims(statistics::ptp(a, axis)?, a.shape(), axis, keepdims, &[])
}

/// `numpy.median(a, axis, keepdims=)`.
///
/// # Errors
/// As [`statistics::median`].
pub fn median_keepdims<T: crate::dtype::Promote>(
    a: &NdArray<T>,
    axis: Option<isize>,
    keepdims: bool,
) -> Result<NdArray<T::Float>> {
    with_keepdims(statistics::median(a, axis)?, a.shape(), axis, keepdims, &[])
}

/// `numpy.quantile(a, q, axis, method, keepdims=)`: the result has the shape of `q` followed by the shape left of `a`.
///
/// # Errors
/// As [`statistics::quantile`].
pub fn quantile_keepdims<T: crate::dtype::Promote<Float = f64>>(
    a: &NdArray<T>,
    q: &NdArray<f64>,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<NdArray<f64>> {
    with_keepdims(
        statistics::quantile(a, q, axis, method)?,
        a.shape(),
        axis,
        keepdims,
        q.shape(),
    )
}

/// `numpy.percentile(a, q, axis, method, keepdims=)`.
///
/// # Errors
/// As [`statistics::percentile`].
pub fn percentile_keepdims<T: crate::dtype::Promote<Float = f64>>(
    a: &NdArray<T>,
    q: &NdArray<f64>,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<NdArray<f64>> {
    with_keepdims(
        statistics::percentile(a, q, axis, method)?,
        a.shape(),
        axis,
        keepdims,
        q.shape(),
    )
}

/// `numpy.average(a, axis, weights, returned, keepdims=)`: both the average and the sum of the weights keep the axis.
///
/// # Errors
/// As [`statistics::average`].
pub fn average_keepdims<T: crate::dtype::Promote<Float = f64>>(
    a: &NdArray<T>,
    axis: Option<isize>,
    weights: Option<&NdArray<f64>>,
    keepdims: bool,
) -> Result<Average> {
    let r = statistics::average(a, axis, weights)?;
    Ok(Average {
        average: with_keepdims(r.average, a.shape(), axis, keepdims, &[])?,
        sum_of_weights: with_keepdims(r.sum_of_weights, a.shape(), axis, keepdims, &[])?,
    })
}

// ---- the nan functions ----------------------------------------------------------------------------------------------

/// `a` with the elements the mask leaves out replaced by NaN, which the `nan` functions then skip.
fn nan_where<F: NanFloat>(a: &NdArray<F>, mask: Option<&NdArray<bool>>) -> Result<NdArray<F>> {
    let Some(mask) = mask else {
        return Ok(a.view());
    };
    let mask = mask.broadcast_to(a.shape()).map_err(|_| {
        NumError::value("where mask could not be broadcast to the shape of the array")
    })?;
    a.zip_with(&mask, |&x, &keep| if keep { x } else { F::nan() })
}

/// `numpy.nansum(a, axis, keepdims=, initial=, where=)`.
///
/// # Errors
/// As [`nanfuncs::nansum`]; `ValueError` if `where_` does not broadcast.
pub fn nansum_with<F: NanFloat>(a: &NdArray<F>, o: &Reduce<'_, F>) -> Result<NdArray<F>> {
    let mut r = nanfuncs::nansum(&nan_where(a, o.where_)?, o.axis)?;
    if let Some(i) = o.initial {
        r = r.map(|&x| i + x);
    }
    with_keepdims(r, a.shape(), o.axis, o.keepdims, &[])
}

/// `numpy.nanprod(a, axis, keepdims=, initial=, where=)`.
///
/// # Errors
/// As [`nanfuncs::nanprod`]; `ValueError` if `where_` does not broadcast.
pub fn nanprod_with<F: NanFloat>(a: &NdArray<F>, o: &Reduce<'_, F>) -> Result<NdArray<F>> {
    let mut r = nanfuncs::nanprod(&nan_where(a, o.where_)?, o.axis)?;
    if let Some(i) = o.initial {
        r = r.map(|&x| i * x);
    }
    with_keepdims(r, a.shape(), o.axis, o.keepdims, &[])
}

fn nan_extremum_with<F: NanFloat + 'static>(
    a: &NdArray<F>,
    o: &Reduce<'_, F>,
    max: bool,
) -> Result<NdArray<F>> {
    if o.where_.is_some() && o.initial.is_none() {
        return Err(NumError::value(format!(
            "reduction operation '{}' does not have an identity, so to use a where mask one has to specify 'initial'",
            if max { "fmax" } else { "fmin" }
        )));
    }
    let filled = nan_where(a, o.where_)?;
    let mut r = if max {
        nanfuncs::nanmax(&filled, o.axis)?
    } else {
        nanfuncs::nanmin(&filled, o.axis)?
    };
    if let Some(i) = o.initial {
        r = r.map(|&x| if x.is_nan() { i } else { pick(i, x, max) });
    }
    with_keepdims(r, a.shape(), o.axis, o.keepdims, &[])
}

/// `numpy.nanmax(a, axis, keepdims=, initial=, where=)`.
///
/// # Errors
/// As [`nanfuncs::nanmax`]; `ValueError` if `where_` does not broadcast.
pub fn nanmax_with<F: NanFloat + 'static>(a: &NdArray<F>, o: &Reduce<'_, F>) -> Result<NdArray<F>> {
    nan_extremum_with(a, o, true)
}

/// `numpy.nanmin(a, axis, keepdims=, initial=, where=)`.
///
/// # Errors
/// As [`nanfuncs::nanmin`]; `ValueError` if `where_` does not broadcast.
pub fn nanmin_with<F: NanFloat + 'static>(a: &NdArray<F>, o: &Reduce<'_, F>) -> Result<NdArray<F>> {
    nan_extremum_with(a, o, false)
}

/// `numpy.nanmean(a, axis, keepdims=, where=)`.
///
/// # Errors
/// As [`nanfuncs::nanmean`]; `TypeError` if `initial` is set.
pub fn nanmean_with<F: NanFloat>(a: &NdArray<F>, o: &Reduce<'_, F>) -> Result<NdArray<F>> {
    reject_initial(o, "nanmean")?;
    let r = nanfuncs::nanmean(&nan_where(a, o.where_)?, o.axis)?;
    with_keepdims(r, a.shape(), o.axis, o.keepdims, &[])
}

/// `numpy.nanvar(a, axis, ddof, keepdims=, where=)`.
///
/// # Errors
/// As [`nanfuncs::nanvar`]; `TypeError` if `initial` is set.
pub fn nanvar_with<F: NanFloat>(
    a: &NdArray<F>,
    o: &Reduce<'_, F>,
    ddof: usize,
) -> Result<NdArray<F>> {
    reject_initial(o, "nanvar")?;
    let r = nanfuncs::nanvar(&nan_where(a, o.where_)?, o.axis, ddof)?;
    with_keepdims(r, a.shape(), o.axis, o.keepdims, &[])
}

/// `numpy.nanstd(a, axis, ddof, keepdims=, where=)`.
///
/// # Errors
/// As [`nanfuncs::nanstd`]; `TypeError` if `initial` is set.
pub fn nanstd_with<F: NanFloat>(
    a: &NdArray<F>,
    o: &Reduce<'_, F>,
    ddof: usize,
) -> Result<NdArray<F>> {
    reject_initial(o, "nanstd")?;
    let r = nanfuncs::nanstd(&nan_where(a, o.where_)?, o.axis, ddof)?;
    with_keepdims(r, a.shape(), o.axis, o.keepdims, &[])
}

/// `numpy.nanargmax(a, axis, keepdims=)`.
///
/// # Errors
/// As [`nanfuncs::nanargmax`].
pub fn nanargmax_keepdims<F: NanFloat>(
    a: &NdArray<F>,
    axis: Option<isize>,
    keepdims: bool,
) -> Result<NdArray<usize>> {
    with_keepdims(
        nanfuncs::nanargmax(a, axis)?,
        a.shape(),
        axis,
        keepdims,
        &[],
    )
}

/// `numpy.nanargmin(a, axis, keepdims=)`.
///
/// # Errors
/// As [`nanfuncs::nanargmin`].
pub fn nanargmin_keepdims<F: NanFloat>(
    a: &NdArray<F>,
    axis: Option<isize>,
    keepdims: bool,
) -> Result<NdArray<usize>> {
    with_keepdims(
        nanfuncs::nanargmin(a, axis)?,
        a.shape(),
        axis,
        keepdims,
        &[],
    )
}

/// `numpy.nanmedian(a, axis, keepdims=)`.
///
/// # Errors
/// As [`nanfuncs::nanmedian`].
pub fn nanmedian_keepdims<F: NanFloat>(
    a: &NdArray<F>,
    axis: Option<isize>,
    keepdims: bool,
) -> Result<NdArray<F>> {
    with_keepdims(
        nanfuncs::nanmedian(a, axis)?,
        a.shape(),
        axis,
        keepdims,
        &[],
    )
}

/// `numpy.nanquantile(a, q, axis, method, keepdims=)`.
///
/// # Errors
/// As [`nanfuncs::nanquantile`].
pub fn nanquantile_keepdims(
    a: &NdArray<f64>,
    q: &NdArray<f64>,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<NdArray<f64>> {
    with_keepdims(
        nanfuncs::nanquantile(a, q, axis, method)?,
        a.shape(),
        axis,
        keepdims,
        q.shape(),
    )
}

/// `numpy.nanpercentile(a, q, axis, method, keepdims=)`.
///
/// # Errors
/// As [`nanfuncs::nanpercentile`].
pub fn nanpercentile_keepdims(
    a: &NdArray<f64>,
    q: &NdArray<f64>,
    axis: Option<isize>,
    method: QuantileMethod,
    keepdims: bool,
) -> Result<NdArray<f64>> {
    with_keepdims(
        nanfuncs::nanpercentile(a, q, axis, method)?,
        a.shape(),
        axis,
        keepdims,
        q.shape(),
    )
}
