//! The NaN-ignoring reductions: `nansum`, `nanprod`, `nanmean`, `nanvar`, `nanstd`, `nanmax`, `nanmin`, `nanargmax`,
//! `nanargmin`, `nanmedian`, `nanpercentile`, `nanquantile`, `nancumsum`, `nancumprod`.
//!
//! They follow `numpy/lib/_nanfunctions_impl.py`: NaNs are replaced by the identity of the operation and the ordinary
//! reduction runs, so sums are added in NumPy's order (pairwise), bit for bit. An all-NaN slice gives NaN (NumPy warns).

use num_core::Float;

use crate::dtype::Promote;
use crate::error::{NumError, Result};
use crate::ndarray::{NdArray, normalize_axis_public};
use crate::statistics::{QuantileMethod, quantile_of, sort_floats};

/// A float type the NaN functions take: `f32` and `f64`.
pub trait NanFloat: Float + Promote<Float = Self> {}

impl NanFloat for f32 {}
impl NanFloat for f64 {}

fn replaced<F: NanFloat>(a: &NdArray<F>, val: F) -> (NdArray<F>, NdArray<bool>) {
    (
        a.map(|&v| if v.is_nan() { val } else { v }),
        a.map(|&v| v.is_nan()),
    )
}

/// `numpy.nansum(a, axis)`: the sum, NaNs counted as zero.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nansum<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<F>> {
    replaced(a, F::zero()).0.sum(axis)
}

/// `numpy.nanprod(a, axis)`: the product, NaNs counted as one.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nanprod<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<F>> {
    replaced(a, F::one()).0.prod(axis)
}

/// `numpy.nancumsum(a, axis)`: the running sum, NaNs counted as zero.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nancumsum<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<F>> {
    replaced(a, F::zero()).0.cumsum(axis)
}

/// `numpy.nancumprod(a, axis)`: the running product, NaNs counted as one.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nancumprod<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<F>> {
    replaced(a, F::one()).0.cumprod(axis)
}

fn count_of(mask: &NdArray<bool>, axis: Option<isize>) -> Result<NdArray<usize>> {
    mask.map(|&m| usize::from(!m)).sum(axis)
}

fn as_float<F: NanFloat>(n: usize) -> F {
    <F as num_core::NumCast>::from(n).unwrap_or_else(F::nan)
}

/// `numpy.nanmean(a, axis)`: the mean of the non-NaN elements; NaN for a slice with none.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nanmean<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<F>> {
    let (arr, mask) = replaced(a, F::zero());
    let cnt = count_of(&mask, axis)?;
    let tot = arr.sum(axis)?;
    tot.zip_with(&cnt, |&t, &c| t / as_float::<F>(c))
}

/// `numpy.nanvar(a, axis, ddof)`: the variance of the non-NaN elements; NaN where `count - ddof <= 0`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nanvar<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>, ddof: usize) -> Result<NdArray<F>> {
    if let Some(done) = nanvar_rows(a, axis, ddof) {
        return done;
    }
    let (arr, mask) = replaced(a, F::zero());
    let cnt = count_of(&mask, axis)?;
    let avg = arr
        .sum(axis)?
        .zip_with(&cnt, |&t, &c| t / as_float::<F>(c))?;
    // the average back along the reduced axis, so that it broadcasts against the array
    let avg_b = match axis {
        None => avg.reshape(&vec![1; arr.ndim()])?,
        Some(ax) => {
            avg.expand_dims(isize::try_from(normalize_axis_public(ax, arr.ndim())?).unwrap_or(0))?
        }
    };
    let centred = arr.zip_with(&avg_b, |&x, &m| x - m)?;
    let masked = centred.zip_with(&mask, |&x, &bad| if bad { F::zero() } else { x })?;
    let sqr = masked.map(|&x| x * x);
    let var = sqr.sum(axis)?;
    var.zip_with(&cnt, |&v, &c| {
        if c <= ddof {
            F::nan()
        } else {
            v / as_float::<F>(c - ddof)
        }
    })
}

/// [`nanvar`] along an outer axis of a C-contiguous array, by two sweeps of its rows: each column's sums grow in the
/// order of the rows, which is the order the general path adds in. `None` for other arrays and axes.
fn nanvar_rows<F: NanFloat>(
    a: &NdArray<F>,
    axis: Option<isize>,
    ddof: usize,
) -> Option<Result<NdArray<F>>> {
    let ax = normalize_axis_public(axis?, a.ndim()).ok()?;
    if !a.is_c_contiguous() || a.size() == 0 || ax + 1 >= a.ndim() || ax == a.fastest_axis() {
        return None;
    }
    let len = a.shape()[ax];
    let outer: usize = a.shape()[..ax].iter().product();
    let inner: usize = a.shape()[ax + 1..].iter().product();
    let data = a.with_contiguous(|v| {
        let mut out = vec![F::zero(); outer * inner];
        let (mut mean, mut count) = (vec![F::zero(); inner], vec![0_usize; inner]);
        for (o, out) in out.chunks_mut(inner).enumerate() {
            let block = &v[o * len * inner..(o + 1) * len * inner];
            mean.fill(F::zero());
            count.fill(0);
            for row in block.chunks(inner) {
                for ((total, n), &x) in mean.iter_mut().zip(&mut count).zip(row) {
                    let number = !x.is_nan();
                    *total = *total + if number { x } else { F::zero() };
                    *n += usize::from(number);
                }
            }
            for (total, &n) in mean.iter_mut().zip(&count) {
                *total = *total / as_float::<F>(n);
            }
            for row in block.chunks(inner) {
                for ((total, &x), &m) in out.iter_mut().zip(row).zip(&mean) {
                    let d = if x.is_nan() { F::zero() } else { x - m };
                    *total = *total + d * d;
                }
            }
            for (total, &n) in out.iter_mut().zip(&count) {
                *total = if n <= ddof {
                    F::nan()
                } else {
                    *total / as_float::<F>(n - ddof)
                };
            }
        }
        out
    })?;
    let mut shape = a.shape().to_vec();
    shape.remove(ax);
    Some(NdArray::from_vec(data, &shape))
}

/// `numpy.nanstd(a, axis, ddof)`: the standard deviation of the non-NaN elements.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nanstd<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>, ddof: usize) -> Result<NdArray<F>> {
    Ok(nanvar(a, axis, ddof)?.map(|&v| v.sqrt()))
}

fn lanewise<F: NanFloat>(
    a: &NdArray<F>,
    axis: Option<isize>,
    f: impl Fn(&[F]) -> F,
) -> Result<NdArray<F>> {
    let (shape, rows) = a.lanes(axis)?;
    NdArray::from_vec(rows.iter().map(|r| f(r)).collect(), &shape)
}

fn without_nan<F: NanFloat>(lane: &[F]) -> Vec<F> {
    lane.iter().copied().filter(|v| !v.is_nan()).collect()
}

/// `numpy.nanmax(a, axis)`: the largest non-NaN element; NaN for a slice with none.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nanmax<F: NanFloat + 'static>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<F>> {
    extreme_skipping_nan(a, axis, F::neg_infinity(), true)
}

/// `numpy.nanmin(a, axis)`: the smallest non-NaN element; NaN for a slice with none.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nanmin<F: NanFloat + 'static>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<F>> {
    extreme_skipping_nan(a, axis, F::infinity(), false)
}

/// As NumPy does: the NaNs become the value that never wins, the ordinary reduction runs, and a slice with nothing but NaNs
/// gives NaN.
fn extreme_skipping_nan<F: NanFloat + 'static>(
    a: &NdArray<F>,
    axis: Option<isize>,
    never_wins: F,
    largest: bool,
) -> Result<NdArray<F>> {
    if axis.is_none()
        && let Some(done) = a.with_contiguous(|v| {
            // one pass, eight running extremes; the NaNs never win, and a slice of nothing else gives NaN
            let mut acc = [never_wins; 8];
            let (blocks, tail) = v.as_chunks::<8>();
            for block in blocks {
                for (slot, &x) in acc.iter_mut().zip(block) {
                    let wins = if largest { x > *slot } else { x < *slot };
                    *slot = if wins { x } else { *slot };
                }
            }
            let mut best = never_wins;
            for &x in acc.iter().chain(tail) {
                let wins = if largest { x > best } else { x < best };
                best = if wins { x } else { best };
            }
            let any_number = v.iter().any(|x| !x.is_nan());
            if any_number { best } else { F::nan() }
        })
    {
        return NdArray::from_vec(vec![done], &[]);
    }
    let filled = a.map(|&v| if v.is_nan() { never_wins } else { v });
    let extreme = if largest {
        filled.max(axis)?
    } else {
        filled.min(axis)?
    };
    // only a result that is the value that never wins can stand for a slice with nothing but NaNs
    if extreme
        .with_contiguous(|v| v.iter().all(|&e| e != never_wins))
        .unwrap_or(false)
    {
        return Ok(extreme);
    }
    let present = a.map(|&v| usize::from(!v.is_nan())).sum(axis)?;
    extreme.zip_with(&present, |&e, &n| if n == 0 { F::nan() } else { e })
}

fn arg_extreme<F: NanFloat>(
    a: &NdArray<F>,
    axis: Option<isize>,
    largest: bool,
) -> Result<NdArray<usize>> {
    let (shape, rows) = a.lanes(axis)?;
    let mut out = Vec::with_capacity(rows.len());
    for r in &rows {
        if !r.is_empty() && r.iter().all(|v| v.is_nan()) {
            return Err(NumError::value("All-NaN slice encountered"));
        }
        let key = |i: usize| {
            if r[i].is_nan() {
                if largest {
                    F::neg_infinity()
                } else {
                    F::infinity()
                }
            } else {
                r[i]
            }
        };
        let best = (0..r.len())
            .reduce(|x, y| {
                if (largest && key(y) > key(x)) || (!largest && key(y) < key(x)) {
                    y
                } else {
                    x
                }
            })
            .ok_or_else(|| NumError::value("attempt to get argmax of an empty sequence"))?;
        out.push(best);
    }
    NdArray::from_vec(out, &shape)
}

/// `numpy.nanargmax(a, axis)`: the index of the largest non-NaN element.
///
/// # Errors
/// `ValueError` for an all-NaN slice (or an empty one), `AxisError`.
pub fn nanargmax<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<usize>> {
    arg_extreme(a, axis, true)
}

/// `numpy.nanargmin(a, axis)`: the index of the smallest non-NaN element.
///
/// # Errors
/// `ValueError` for an all-NaN slice (or an empty one), `AxisError`.
pub fn nanargmin<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<usize>> {
    arg_extreme(a, axis, false)
}

/// `numpy.nanmedian(a, axis)`: the median of the non-NaN elements; NaN for a slice with none.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn nanmedian<F: NanFloat>(a: &NdArray<F>, axis: Option<isize>) -> Result<NdArray<F>> {
    if a.size() == 0 {
        return nanmean(a, axis);
    }
    lanewise(a, axis, |lane| {
        let s = sort_floats(&without_nan(lane));
        let n = s.len();
        if n == 0 {
            F::nan()
        } else if n % 2 == 1 {
            s[n / 2]
        } else {
            (s[n / 2 - 1] + s[n / 2]) / as_float::<F>(2)
        }
    })
}

/// `numpy.nanquantile(a, q, axis, method)`: quantiles of the non-NaN elements; NaN for a slice with none.
///
/// # Errors
/// `ValueError` for a `q` outside 0..=1; `AxisError`.
pub fn nanquantile(
    a: &NdArray<f64>,
    q: &NdArray<f64>,
    axis: Option<isize>,
    method: QuantileMethod,
) -> Result<NdArray<f64>> {
    if q.to_vec().iter().any(|&v| !(0.0..=1.0).contains(&v)) {
        return Err(NumError::value("Quantiles must be in the range [0, 1]"));
    }
    if a.size() == 0 {
        return nanmean(a, axis);
    }
    let (shape, rows) = a.lanes(axis)?;
    let sorted: Vec<Vec<f64>> = rows.iter().map(|r| sort_floats(&without_nan(r))).collect();
    let data: Vec<f64> = q
        .to_vec()
        .iter()
        .flat_map(|&qv| {
            sorted.iter().map(move |s| {
                if s.is_empty() {
                    f64::NAN
                } else {
                    quantile_of(s, qv, method)
                }
            })
        })
        .collect();
    let mut out_shape = q.shape().to_vec();
    out_shape.extend(shape);
    NdArray::from_vec(data, &out_shape)
}

/// `numpy.nanpercentile(a, q, axis, method)`: like [`nanquantile`] with `q` in 0..=100.
///
/// # Errors
/// `ValueError` for a `q` outside 0..=100; `AxisError`.
pub fn nanpercentile(
    a: &NdArray<f64>,
    q: &NdArray<f64>,
    axis: Option<isize>,
    method: QuantileMethod,
) -> Result<NdArray<f64>> {
    if q.to_vec().iter().any(|&v| !(0.0..=100.0).contains(&v)) {
        return Err(NumError::value("Percentiles must be in the range [0, 100]"));
    }
    nanquantile(a, &q.map(|&v| v / 100.0), axis, method)
}

#[cfg(test)]
mod row_sweep_tests {
    use super::*;

    #[test]
    fn nanvar_by_rows_is_nanvar_by_lanes() {
        let a = NdArray::from_vec(
            (0..300 * 9)
                .map(|i| {
                    if i % 11 == 0 || i % 9 == 4 {
                        f64::NAN
                    } else {
                        ((i * 7919 + 13) % 1009) as f64 * [1e-9, 1.0, 1e7][i % 3]
                    }
                })
                .collect(),
            &[300, 9],
        )
        .unwrap();
        let data = a.to_vec();
        for ddof in [0, 1, 500] {
            let got = nanvar(&a, Some(0), ddof).unwrap().to_vec();
            for (col, got) in got.into_iter().enumerate() {
                // the sums in the order of the rows, as the general path adds along an outer axis
                let numbers = || {
                    data.iter()
                        .skip(col)
                        .step_by(9)
                        .copied()
                        .filter(|x| !x.is_nan())
                };
                let n = numbers().count();
                let mean = numbers().fold(0.0, |s, x| s + x) / n as f64;
                let squares = numbers().fold(0.0, |s, x| s + (x - mean) * (x - mean));
                if n <= ddof {
                    assert!(got.is_nan(), "{ddof} {col}");
                } else {
                    let want = squares / (n - ddof) as f64;
                    assert_eq!(got.to_bits(), want.to_bits(), "{ddof} {col}");
                }
            }
        }
    }
}
