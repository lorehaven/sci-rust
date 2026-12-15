//! Statistics: `mean`, `median`, `std`, `var`, `percentile`, `quantile`, `average`, `cov`, `corrcoef`, `histogram` and friends.
//!
//! Computations are in floating point: integers become `f64` (see [`Promote`]); `quantile`, `percentile` and the histograms
//! work on `f64` (and the integers that become `f64`).

use std::cmp::Ordering;

use crate::dtype::Promote;
use crate::error::{ErrorKind, NumError, Result};
use crate::math::ConvolveMode;
use crate::ndarray::NdArray;
use crate::promotion::Arith;
use num_core::{Float, Zero};

/// Each lane of `a` along `axis` (the flattened array for `None`) as floats, and the shape left after the reduction.
/// The shape left after a reduction and the lanes it runs over.
type Lanes<F> = (Vec<usize>, Vec<Vec<F>>);

fn float_lanes<T: Promote>(a: &NdArray<T>, axis: Option<isize>) -> Result<Lanes<T::Float>> {
    let (shape, rows) = a.promote_all().lanes(axis)?;
    Ok((shape, rows))
}

impl<T: Promote> NdArray<T> {
    fn promote_all(&self) -> NdArray<T::Float> {
        self.map(|&v| v.promote())
    }
}

fn from_f64<F: Float>(v: f64) -> F {
    <F as num_core::NumCast>::from(v).unwrap_or_else(F::nan)
}

fn count_as<F: Float>(n: usize) -> F {
    <F as num_core::NumCast>::from(n).unwrap_or_else(F::nan)
}

fn lane_sum<F: Float>(lane: &[F], pairwise: bool) -> F {
    if pairwise {
        crate::ndarray::pairwise_sum_public(lane)
    } else {
        lane.iter().fold(F::zero(), |a, &b| a + b)
    }
}

fn lane_mean<F: Float>(lane: &[F], pairwise: bool) -> F {
    lane_sum(lane, pairwise) / count_as(lane.len())
}

/// [`crate::ndarray::pairwise_sum_public`] of `f` of each element, with the same splits and order of additions and so the
/// same bits, with no array of the mapped values made: eight running sums for blocks of up to 128 elements, halves above.
fn pairwise_mapped<T: Copy, F: Float>(a: &[T], f: &impl Fn(T) -> F) -> F {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(F::zero(), |sum, &x| sum + f(x));
    }
    if n <= 128 {
        let (blocks, tail) = a.as_chunks::<8>();
        let mut r: [F; 8] = std::array::from_fn(|j| f(blocks[0][j]));
        for block in &blocks[1..] {
            for (slot, &x) in r.iter_mut().zip(block) {
                *slot = *slot + f(x);
            }
        }
        let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
        let sum = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        return tail.iter().fold(sum, |sum, &x| sum + f(x));
    }
    let mut half = n / 2;
    half -= half % 8;
    pairwise_mapped(&a[..half], f) + pairwise_mapped(&a[half..], f)
}

/// The mean, or with `ddof` the variance, over everything or one axis of a C-contiguous array, straight from its elements;
/// `None` for the arrays and axes this does not cover. A lane along the last axis is added pairwise, and along an outer axis
/// whole rows are added one after the other, which is the order NumPy adds in.
fn moment<T: Promote>(
    a: &NdArray<T>,
    axis: Option<isize>,
    ddof: Option<usize>,
) -> Option<Result<NdArray<T::Float>>> {
    if !a.is_c_contiguous() || a.size() == 0 {
        return None;
    }
    let value = |lane: &[T]| {
        let m = pairwise_mapped(lane, &|v: T| v.promote()) / count_as::<T::Float>(lane.len());
        match ddof {
            None => m,
            Some(ddof) => {
                let squares = pairwise_mapped(lane, &|v: T| {
                    let d = v.promote() - m;
                    d * d
                });
                squares / count_as(lane.len().saturating_sub(ddof))
            }
        }
    };
    let Some(axis) = axis else {
        let done = a.with_contiguous(value)?;
        return Some(NdArray::from_vec(vec![done], &[]));
    };
    let nd = a.ndim();
    let ax = crate::ndarray::normalize_axis_public(axis, nd).ok()?;
    let len = a.shape()[ax];
    let mut left = a.shape().to_vec();
    left.remove(ax);
    let pairwise = len <= 1 || ax == a.fastest_axis();
    if pairwise && ax + 1 == nd {
        let data = a.with_contiguous(|v| v.chunks(len).map(value).collect::<Vec<_>>())?;
        return Some(NdArray::from_vec(data, &left));
    }
    if pairwise || ax + 1 == nd {
        return None;
    }
    let outer: usize = a.shape()[..ax].iter().product();
    let inner: usize = a.shape()[ax + 1..].iter().product();
    let data = a.with_contiguous(|v| {
        let mut out = vec![T::Float::zero(); outer * inner];
        for (o, out) in out.chunks_mut(inner).enumerate() {
            let block = &v[o * len * inner..(o + 1) * len * inner];
            for row in block.chunks(inner) {
                for (total, &x) in out.iter_mut().zip(row) {
                    *total = *total + x.promote();
                }
            }
            let count = count_as::<T::Float>(len);
            for total in out.iter_mut() {
                *total = *total / count;
            }
            if let Some(ddof) = ddof {
                let mean = out.to_vec();
                out.fill(T::Float::zero());
                for row in block.chunks(inner) {
                    for ((total, &x), &m) in out.iter_mut().zip(row).zip(&mean) {
                        let d = x.promote() - m;
                        *total = *total + d * d;
                    }
                }
                let count = count_as::<T::Float>(len.saturating_sub(ddof));
                for total in out.iter_mut() {
                    *total = *total / count;
                }
            }
        }
        out
    })?;
    Some(NdArray::from_vec(data, &left))
}

/// `numpy.mean(a, axis)`: the mean, in the float type of [`Promote`].
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn mean<T: Promote>(a: &NdArray<T>, axis: Option<isize>) -> Result<NdArray<T::Float>> {
    if let Some(done) = moment(a, axis, None) {
        return done;
    }
    if axis.is_none() {
        let floats = a.promote_all();
        let lane = floats.c_data();
        return NdArray::from_vec(vec![lane_mean(&lane, true)], &[]);
    }
    let (shape, rows, pairwise) = a.promote_all().sum_lanes(axis)?;
    NdArray::from_vec(
        rows.iter().map(|r| lane_mean(r, pairwise)).collect(),
        &shape,
    )
}

/// `numpy.var(a, axis, ddof)`: the variance, dividing by `n - ddof`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn var<T: Promote>(
    a: &NdArray<T>,
    axis: Option<isize>,
    ddof: usize,
) -> Result<NdArray<T::Float>> {
    if let Some(done) = moment(a, axis, Some(ddof)) {
        return done;
    }
    if axis.is_none() {
        // one lane, added pairwise: the deviations squared are added without making an array of them
        let floats = a.promote_all();
        let lane = floats.c_data();
        let m = lane_mean(&lane, true);
        let total =
            crate::ndarray::pairwise_by_public(lane.len(), &|i| (lane[i] - m) * (lane[i] - m));
        return NdArray::from_vec(vec![total / count_as(lane.len().saturating_sub(ddof))], &[]);
    }
    let (shape, rows, pairwise) = a.promote_all().sum_lanes(axis)?;
    let data = rows
        .iter()
        .map(|r| {
            let m = lane_mean(r, pairwise);
            let squares: Vec<T::Float> = r.iter().map(|&v| (v - m) * (v - m)).collect();
            lane_sum(&squares, pairwise) / count_as(r.len().saturating_sub(ddof))
        })
        .collect();
    NdArray::from_vec(data, &shape)
}

/// `numpy.std(a, axis, ddof)`: the standard deviation.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn std<T: Promote>(
    a: &NdArray<T>,
    axis: Option<isize>,
    ddof: usize,
) -> Result<NdArray<T::Float>> {
    Ok(var(a, axis, ddof)?.map(|&v| v.sqrt()))
}

/// `numpy.mean(a, axis, keepdims=, where=)`; `initial` is not an argument of `mean` (`TypeError`). With `where_` the selected
/// elements are added one after the other and divided by how many there are (NaN for none).
///
/// # Errors
/// `AxisError`; `TypeError` if `initial` is set; `ValueError` if `where_` does not broadcast.
pub fn mean_with<T: Promote>(
    a: &NdArray<T>,
    o: &crate::Reduce<'_, T>,
) -> Result<NdArray<T::Float>> {
    crate::kwargs::reject_initial(o, "mean")?;
    let r = if o.where_.is_none() {
        mean(a, o.axis)?
    } else {
        let (shape, rows) = crate::kwargs::masked_lanes(&a.promote_all(), o.axis, o.where_)?;
        NdArray::from_vec(rows.iter().map(|r| lane_mean(r, false)).collect(), &shape)?
    };
    crate::kwargs::with_keepdims(r, a.shape(), o.axis, o.keepdims, &[])
}

/// `numpy.var(a, axis, ddof, keepdims=, where=)`.
///
/// # Errors
/// `AxisError`; `TypeError` if `initial` is set; `ValueError` if `where_` does not broadcast.
pub fn var_with<T: Promote>(
    a: &NdArray<T>,
    o: &crate::Reduce<'_, T>,
    ddof: usize,
) -> Result<NdArray<T::Float>> {
    crate::kwargs::reject_initial(o, "var")?;
    let r = if o.where_.is_none() {
        var(a, o.axis, ddof)?
    } else {
        let (shape, rows) = crate::kwargs::masked_lanes(&a.promote_all(), o.axis, o.where_)?;
        let data = rows
            .iter()
            .map(|r| {
                let m = lane_mean(r, false);
                let squares: Vec<T::Float> = r.iter().map(|&v| (v - m) * (v - m)).collect();
                lane_sum(&squares, false) / count_as(r.len().saturating_sub(ddof))
            })
            .collect();
        NdArray::from_vec(data, &shape)?
    };
    crate::kwargs::with_keepdims(r, a.shape(), o.axis, o.keepdims, &[])
}

/// `numpy.std(a, axis, ddof, keepdims=, where=)`.
///
/// # Errors
/// As [`var_with`].
pub fn std_with<T: Promote>(
    a: &NdArray<T>,
    o: &crate::Reduce<'_, T>,
    ddof: usize,
) -> Result<NdArray<T::Float>> {
    Ok(var_with(a, o, ddof)?.map(|&v| v.sqrt()))
}

/// `numpy.ptp(a, axis)`: the range, maximum minus minimum.
///
/// # Errors
/// `ValueError` for an empty lane; `AxisError`.
pub fn ptp<T: Arith + PartialOrd + 'static>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    a.max(axis)?.zip_with(&a.min(axis)?, |&hi, &lo| hi.sub_(lo))
}

fn unordered<F: Float>(v: F) -> bool {
    v.partial_cmp(&v).is_none()
}

pub(crate) fn sort_floats<F: Float>(lane: &[F]) -> Vec<F> {
    // a long lane: through `f64` (exact for `f32`) and the radix sort, which puts NaN last as this does
    if lane.len() >= 4096 {
        let mut wide: Vec<f64> = lane
            .iter()
            .map(|x| num_core::ToPrimitive::to_f64(x).unwrap_or(f64::NAN))
            .collect();
        crate::radix::sort_f64(&mut wide);
        return wide
            .into_iter()
            .map(|x| <F as num_core::NumCast>::from(x).unwrap_or_else(F::nan))
            .collect();
    }
    let mut v = lane.to_vec();
    v.sort_by(|a, b| match (unordered(*a), unordered(*b)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a.partial_cmp(b).unwrap_or(Ordering::Equal),
    });
    v
}

/// `numpy.median(a, axis)`: the middle value (the mean of the two middle ones for an even count); NaN if any is NaN.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn median<T: Promote>(a: &NdArray<T>, axis: Option<isize>) -> Result<NdArray<T::Float>> {
    // everything of a long array: one conversion into the array that is sorted, with the NaN test in the same pass
    if axis.is_none() && a.size() >= 4096 {
        let mut wide: Vec<f64> = a
            .c_data()
            .iter()
            .map(|&v| num_core::ToPrimitive::to_f64(&v.promote()).unwrap_or(f64::NAN))
            .collect();
        // (a second pass, but a plain one: a loop that only collects and folds is vectorised)
        let nan = wide.iter().fold(false, |any, x| any | x.is_nan());
        let n = wide.len();
        let middle = if nan {
            T::Float::nan()
        } else {
            crate::radix::sort_f64(&mut wide);
            let at = |i: usize| from_f64::<T::Float>(wide[i]);
            if n % 2 == 1 {
                at(n / 2)
            } else {
                (at(n / 2 - 1) + at(n / 2)) / from_f64(2.0)
            }
        };
        return NdArray::from_vec(vec![middle], &[]);
    }
    // the lanes one after the other as `f64` (exact for `f32`), each halved around its middle
    let widen = |v: &[T]| -> Vec<f64> {
        v.iter()
            .map(|&v| num_core::ToPrimitive::to_f64(&v.promote()).unwrap_or(f64::NAN))
            .collect()
    };
    let (shape, len, mut data) = match axis {
        None => (Vec::new(), a.size(), widen(&a.c_data())),
        Some(ax) => {
            let ax = crate::ndarray::normalize_axis_public(ax, a.ndim())?;
            let len = a.shape()[ax];
            let mut shape = a.shape().to_vec();
            shape.remove(ax);
            let from = isize::try_from(ax).unwrap_or(0);
            let moved = a.moveaxis(&[from], &[-1])?;
            (shape, len, widen(&moved.c_data()))
        }
    };
    // the two middle values of each lane (NaN for an empty lane or one that holds a NaN)
    let mut middle = vec![(f64::NAN, f64::NAN); shape.iter().product()];
    crate::parallel::map_lanes(&mut data, len, &mut middle, 1, |lane, out| {
        if let Some(out) = out.first_mut() {
            *out = middle_two(lane);
        }
    });
    let data = middle
        .into_iter()
        .map(|(lower, upper)| {
            if len % 2 == 1 {
                from_f64(upper)
            } else {
                (from_f64::<T::Float>(lower) + from_f64(upper)) / from_f64(2.0)
            }
        })
        .collect();
    NdArray::from_vec(data, &shape)
}

/// The values at positions `n / 2 - 1` (`n / 2` again for one value) and `n / 2` of the sorted lane, found without sorting
/// it; NaNs if the lane holds one.
fn middle_two(lane: &mut [f64]) -> (f64, f64) {
    let nan = (f64::NAN, f64::NAN);
    if lane.is_empty() || lane.iter().fold(false, |any, x| any | x.is_nan()) {
        return nan;
    }
    let by_value = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(Ordering::Equal);
    // the order of equal values, which tells zeros of either sign apart, is that of a stable sort: a zero in the middle
    // is taken from one, of the lane as it was
    let zero = lane.contains(&0.0);
    let original = if zero { lane.to_vec() } else { Vec::new() };
    let n = lane.len();
    let (below, &mut upper, _) = lane.select_nth_unstable_by(n / 2, by_value);
    let lower = below.iter().copied().reduce(f64::max).unwrap_or(upper);
    if zero && (upper == 0.0 || lower == 0.0) {
        let mut sorted = original;
        sorted.sort_by(by_value);
        return (sorted[(n / 2).saturating_sub(1)], sorted[n / 2]);
    }
    (lower, upper)
}

/// How `quantile` and `percentile` place a quantile between the sorted values (`method=` in NumPy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantileMethod {
    /// Hyndman and Fan 1: the inverse of the empirical distribution function.
    InvertedCdf,
    /// Hyndman and Fan 2: like `InvertedCdf`, averaging at discontinuities.
    AveragedInvertedCdf,
    /// Hyndman and Fan 3: the nearest observation.
    ClosestObservation,
    /// Hyndman and Fan 4: linear interpolation of the empirical distribution function.
    InterpolatedInvertedCdf,
    /// Hyndman and Fan 5.
    Hazen,
    /// Hyndman and Fan 6.
    Weibull,
    /// Hyndman and Fan 7, the default.
    Linear,
    /// Hyndman and Fan 8.
    MedianUnbiased,
    /// Hyndman and Fan 9.
    NormalUnbiased,
    /// The lower of the two neighbours.
    Lower,
    /// The higher of the two neighbours.
    Higher,
    /// The mean of the two neighbours.
    Midpoint,
    /// The nearest neighbour (halves to even).
    Nearest,
}

fn virtual_index(n: f64, q: f64, alpha: f64, beta: f64) -> f64 {
    n * q + (alpha + q * (1.0 - alpha - beta)) - 1.0
}

pub(crate) fn quantile_of(sorted: &[f64], q: f64, method: QuantileMethod) -> f64 {
    let count = sorted.len();
    if count == 0 || sorted[count - 1].is_nan() {
        return f64::NAN;
    }
    let n = count as f64;
    let last = count - 1;
    let pick = |x: f64| -> f64 { sorted[(x.max(0.0) as usize).min(last)] };
    use QuantileMethod as M;
    let (vi, gamma) = match method {
        M::InvertedCdf => {
            let x = n * q - 1.0;
            let prev = x.floor();
            return pick(if x - prev == 0.0 { prev } else { prev + 1.0 });
        }
        M::ClosestObservation => {
            let x = n * q - 1.0 - 0.5;
            let prev = x.floor();
            return pick(if x - prev == 0.0 && prev.rem_euclid(2.0) == 1.0 {
                prev
            } else {
                prev + 1.0
            });
        }
        M::Lower => return pick(((n - 1.0) * q).floor()),
        M::Higher => return pick(((n - 1.0) * q).ceil()),
        M::Nearest => return pick(((n - 1.0) * q).round_ties_even()),
        M::AveragedInvertedCdf => {
            let x = n * q - 1.0;
            (x, if x - x.floor() == 0.0 { 0.5 } else { 1.0 })
        }
        M::InterpolatedInvertedCdf => {
            let x = virtual_index(n, q, 0.0, 1.0);
            (x, x - x.floor())
        }
        M::Hazen => {
            let x = virtual_index(n, q, 0.5, 0.5);
            (x, x - x.floor())
        }
        M::Weibull => {
            let x = virtual_index(n, q, 0.0, 0.0);
            (x, x - x.floor())
        }
        M::Linear => {
            let x = (n - 1.0) * q;
            (x, x - x.floor())
        }
        M::MedianUnbiased => {
            let x = virtual_index(n, q, 1.0 / 3.0, 1.0 / 3.0);
            (x, x - x.floor())
        }
        M::NormalUnbiased => {
            let x = virtual_index(n, q, 3.0 / 8.0, 3.0 / 8.0);
            (x, x - x.floor())
        }
        M::Midpoint => {
            let x = 0.5 * (((n - 1.0) * q).floor() + ((n - 1.0) * q).ceil());
            (x, if x % 1.0 == 0.0 { 0.0 } else { 0.5 })
        }
    };
    let (prev, next) = if vi.is_nan() || vi >= n - 1.0 {
        (last, last)
    } else if vi < 0.0 {
        (0, 0)
    } else {
        (vi.floor() as usize, vi.floor() as usize + 1)
    };
    let (a, b) = (sorted[prev], sorted[next]);
    let diff = b - a;
    let mut r = a + diff * gamma;
    if gamma >= 0.5 {
        r = b - diff * (1.0 - gamma);
    }
    r
}

/// `numpy.quantile(a, q, axis, method)`: `q` (each in 0..=1) of the values along `axis`; the result has the shape of `q`
/// followed by the shape left of `a`.
///
/// # Errors
/// `ValueError` for a `q` outside 0..=1; `AxisError`.
pub fn quantile<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    q: &NdArray<f64>,
    axis: Option<isize>,
    method: QuantileMethod,
) -> Result<NdArray<f64>> {
    if q.to_vec().iter().any(|&v| !(0.0..=1.0).contains(&v)) {
        return Err(NumError::value("Quantiles must be in the range [0, 1]"));
    }
    let (shape, rows) = float_lanes(a, axis)?;
    let sorted: Vec<Vec<f64>> = rows.iter().map(|r| sort_floats(r)).collect();
    let data = q
        .to_vec()
        .iter()
        .flat_map(|&qv| sorted.iter().map(move |s| quantile_of(s, qv, method)))
        .collect::<Vec<_>>();
    let mut out_shape = q.shape().to_vec();
    out_shape.extend(shape);
    NdArray::from_vec(data, &out_shape)
}

/// `numpy.percentile(a, q, axis, method)`: like [`quantile`] with `q` in 0..=100.
///
/// # Errors
/// `ValueError` for a `q` outside 0..=100; `AxisError`.
pub fn percentile<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    q: &NdArray<f64>,
    axis: Option<isize>,
    method: QuantileMethod,
) -> Result<NdArray<f64>> {
    if q.to_vec().iter().any(|&v| !(0.0..=100.0).contains(&v)) {
        return Err(NumError::value("Percentiles must be in the range [0, 100]"));
    }
    quantile(a, &q.map(|&v| v / 100.0), axis, method)
}

/// What [`average`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Average {
    /// The weighted average.
    pub average: NdArray<f64>,
    /// The sum of the weights used for each (`returned=True` in NumPy).
    pub sum_of_weights: NdArray<f64>,
}

/// `numpy.average(a, axis, weights, returned)`.
///
/// `weights` has the shape of `a`, or is a vector as long as `a` is along `axis`.
///
/// # Errors
/// `ZeroDivisionError` if the weights sum to zero; `ValueError` if the weights do not fit; `AxisError`.
pub fn average<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    axis: Option<isize>,
    weights: Option<&NdArray<f64>>,
) -> Result<Average> {
    let Some(w) = weights else {
        let m = mean(a, axis)?;
        let n = match axis {
            None => a.size(),
            Some(ax) => a.shape()[crate::ndarray::normalize_axis_public(ax, a.ndim())?],
        };
        let count = crate::full(m.shape(), n as f64);
        return Ok(Average {
            average: m,
            sum_of_weights: count,
        });
    };
    let values = a.promote_all();
    let w = if w.shape() == values.shape() {
        w.view()
    } else {
        let ax = axis.ok_or_else(|| {
            NumError::new(
                ErrorKind::Type,
                "Axis must be specified when shapes of a and weights differ.",
            )
        })?;
        if w.ndim() != 1 {
            return Err(NumError::value(
                "1D weights expected when shapes of a and weights differ.",
            ));
        }
        let ax = crate::ndarray::normalize_axis_public(ax, values.ndim())?;
        if w.shape()[0] != values.shape()[ax] {
            return Err(NumError::value(
                "Length of weights not compatible with specified axis.",
            ));
        }
        let mut shape = vec![1_isize; values.ndim()];
        shape[ax] = isize::try_from(w.size()).unwrap_or(0);
        w.reshape(&shape)?.broadcast_to(values.shape())?
    };
    let scale = w.sum(axis)?;
    if scale.to_vec().contains(&0.0) {
        return Err(NumError::new(
            ErrorKind::ZeroDivision,
            "Weights sum to zero, can't be normalized",
        ));
    }
    let weighted = values.zip_with(&w, |&x, &y| x * y)?.sum(axis)?;
    Ok(Average {
        average: weighted.zip_with(&scale, |&x, &s| x / s)?,
        sum_of_weights: scale,
    })
}

/// `numpy.bincount(x, minlength)`: how often each non-negative integer occurs.
///
/// # Errors
/// `ValueError` for a negative value or an array that is not one-dimensional.
pub fn bincount(x: &NdArray<i64>, minlength: usize) -> Result<NdArray<usize>> {
    if x.ndim() != 1 {
        return Err(NumError::value("object too deep for desired array"));
    }
    let values = x.c_data();
    let mut counts = vec![0_usize; bins_needed(&values, minlength)?];
    for &v in &*values {
        counts[v as usize] += 1;
    }
    Ok(NdArray::from_values(counts))
}

/// How many bins `bincount` of `values` has: one more than the largest value, `minlength` at least.
fn bins_needed(values: &[i64], minlength: usize) -> Result<usize> {
    // the smallest and the largest in one pass (a plain loop, which is vectorised)
    let (low, high) = values
        .iter()
        .fold((0, -1), |(low, high), &v| (v.min(low), v.max(high)));
    if low < 0 {
        return Err(NumError::value(
            "'list' argument must have no negative elements",
        ));
    }
    Ok(usize::try_from(high + 1).unwrap_or(0).max(minlength))
}

/// `numpy.bincount(x, weights, minlength)`: the sum of the weights of each non-negative integer.
///
/// # Errors
/// `ValueError` for a negative value, mismatched lengths or an array that is not one-dimensional.
pub fn bincount_weighted(
    x: &NdArray<i64>,
    weights: &NdArray<f64>,
    minlength: usize,
) -> Result<NdArray<f64>> {
    if x.shape() != weights.shape() {
        return Err(NumError::value(
            "The weights and list don't have the same length.",
        ));
    }
    if x.ndim() != 1 {
        return Err(NumError::value("object too deep for desired array"));
    }
    let values = x.c_data();
    let mut sums = vec![0.0; bins_needed(&values, minlength)?];
    for (&v, &w) in values.iter().zip(&*weights.c_data()) {
        sums[v as usize] += w;
    }
    Ok(NdArray::from_values(sums))
}

/// `numpy.digitize(x, bins, right)`: the index of the bin each value falls in (`bins` increasing or decreasing).
///
/// # Errors
/// `ValueError` if `bins` is not monotonic.
pub fn digitize<T: Promote<Float = f64>>(
    x: &NdArray<T>,
    bins: &NdArray<T>,
    right: bool,
) -> Result<NdArray<usize>> {
    let edges: Vec<f64> = bins.to_vec().into_iter().map(Promote::promote).collect();
    let increasing = edges.windows(2).all(|w| w[0] <= w[1]);
    let decreasing = edges.windows(2).all(|w| w[0] >= w[1]);
    if !increasing && !decreasing {
        return Err(NumError::value(
            "bins must be monotonically increasing or decreasing",
        ));
    }
    let ascending: Vec<f64> = if increasing {
        edges
    } else {
        edges.into_iter().rev().collect()
    };
    let n = ascending.len();
    // where the value would be if the edges were evenly spaced; 0 (no guess) for a short list
    let first = ascending.first().copied().unwrap_or(0.0);
    let scale = if n >= 8 {
        (n - 1) as f64 / (ascending[n - 1] - first)
    } else {
        0.0
    };
    Ok(x.map(|&v| {
        let v = v.promote();
        let below = |e: f64| if right { e < v } else { e <= v };
        let at = count_below(&ascending, ((v - first) * scale) as usize, &below);
        if increasing { at } else { n - at }
    }))
}

/// `edges.partition_point(below)`, starting from a guess: a few steps from it in either direction, else the binary search.
#[inline]
fn count_below(edges: &[f64], guess: usize, below: &impl Fn(f64) -> bool) -> usize {
    let n = edges.len();
    let mut at = guess.saturating_add(1).min(n);
    for _ in 0..4 {
        if at > 0 && !below(edges[at - 1]) {
            at -= 1;
        } else if at < n && below(edges[at]) {
            at += 1;
        } else {
            return at;
        }
    }
    edges.partition_point(|&e| below(e))
}

/// The bins of a histogram: how many equal ones, or where their edges are.
#[derive(Clone, Debug)]
pub enum Bins {
    /// This many equal-width bins over the range.
    Count(usize),
    /// These edges (increasing).
    Edges(NdArray<f64>),
}

fn edges_for(data: &[f64], bins: &Bins, range: Option<(f64, f64)>) -> Result<Vec<f64>> {
    match bins {
        Bins::Edges(e) => {
            let v = e.to_vec();
            if v.windows(2).any(|w| w[1] < w[0]) {
                return Err(NumError::value(
                    "`bins` must increase monotonically, when an array",
                ));
            }
            Ok(v)
        }
        Bins::Count(n) => {
            if *n == 0 {
                return Err(NumError::value("`bins` must be positive, when an integer"));
            }
            let (mut first, mut last) = match range {
                Some((lo, hi)) => {
                    if lo > hi {
                        return Err(NumError::value(
                            "max must be larger than min in range parameter.",
                        ));
                    }
                    (lo, hi)
                }
                None if data.is_empty() => (0.0, 1.0),
                None => {
                    let nan = data.iter().any(|v| v.is_nan());
                    if nan {
                        (f64::NAN, f64::NAN)
                    } else {
                        (
                            data.iter().copied().fold(f64::INFINITY, f64::min),
                            data.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        )
                    }
                }
            };
            if !first.is_finite() || !last.is_finite() {
                return Err(NumError::value(format!(
                    "autodetected range of [{first}, {last}] is not finite"
                )));
            }
            if first == last {
                first -= 0.5;
                last += 0.5;
            }
            Ok(crate::linspace(first, last, n + 1, true).to_vec())
        }
    }
}

/// `numpy.histogram_bin_edges(a, bins, range)`.
///
/// # Errors
/// `ValueError` for a bad number of bins, edges that do not increase, a bad range or data that is not finite.
pub fn histogram_bin_edges<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    bins: &Bins,
    range: Option<(f64, f64)>,
) -> Result<NdArray<f64>> {
    let data: Vec<f64> = a.to_vec().into_iter().map(Promote::promote).collect();
    Ok(NdArray::from_values(edges_for(&data, bins, range)?))
}

fn bin_of(edges: &[f64], x: f64) -> Option<usize> {
    if x.is_nan() {
        return None;
    }
    let mut idx = edges.partition_point(|&e| e <= x);
    if x == edges[edges.len() - 1] {
        idx -= 1;
    }
    (1..edges.len()).contains(&idx).then(|| idx - 1)
}

/// `f(bin, extra)` for every value that falls in a bin. For `equal` bins the bin is computed, then settled against the edges
/// themselves, so that the answer is that of the search.
fn for_each_bin<E>(
    edges: &[f64],
    equal: bool,
    values: impl Iterator<Item = (f64, E)>,
    mut f: impl FnMut(usize, E),
) {
    let nb = edges.len() - 1;
    if equal && nb > 0 && edges[nb] > edges[0] {
        let (first, last) = (edges[0], edges[nb]);
        let scale = nb as f64 / (last - first);
        for (x, extra) in values {
            if !(x >= first && x <= last) {
                continue;
            }
            let mut i = (((x - first) * scale) as usize).min(nb - 1);
            while i > 0 && x < edges[i] {
                i -= 1;
            }
            while i + 1 < nb && x >= edges[i + 1] {
                i += 1;
            }
            f(i, extra);
        }
    } else {
        for (x, extra) in values {
            if let Some(i) = bin_of(edges, x) {
                f(i, extra);
            }
        }
    }
}

/// `numpy.histogram(a, bins, range)`: how many values fall in each bin, and the edges. The last bin includes its right edge.
///
/// # Errors
/// See [`histogram_bin_edges`].
pub fn histogram<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    bins: &Bins,
    range: Option<(f64, f64)>,
) -> Result<(NdArray<usize>, NdArray<f64>)> {
    let data: Vec<f64> = a.to_vec().into_iter().map(Promote::promote).collect();
    let data: Vec<f64> = match range {
        Some((lo, hi)) => data.into_iter().filter(|&x| x >= lo && x <= hi).collect(),
        None => data,
    };
    let edges = edges_for(&data, bins, range)?;
    let nb = edges.len() - 1;
    let mut counts = vec![0_usize; nb];
    let equal = matches!(bins, Bins::Count(_));
    for_each_bin(&edges, equal, data.into_iter().map(|x| (x, ())), |i, ()| {
        counts[i] += 1;
    });
    Ok((NdArray::from_values(counts), NdArray::from_values(edges)))
}

/// `numpy.histogram(a, bins, range, density, weights)` with weights or density: the (weighted) sums per bin, and the edges.
///
/// # Errors
/// See [`histogram_bin_edges`]; `ValueError` if `weights` has another shape than `a`.
pub fn histogram_weighted<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    bins: &Bins,
    range: Option<(f64, f64)>,
    density: bool,
    weights: Option<&NdArray<f64>>,
) -> Result<(NdArray<f64>, NdArray<f64>)> {
    if weights.is_some_and(|w| w.shape() != a.shape()) {
        return Err(NumError::value("weights should have the same shape as a."));
    }
    let data: Vec<f64> = a.to_vec().into_iter().map(Promote::promote).collect();
    let wts: Vec<f64> = weights.map_or_else(|| vec![1.0; data.len()], NdArray::to_vec);
    let kept: Vec<(f64, f64)> = data
        .into_iter()
        .zip(wts)
        .filter(|&(x, _)| range.is_none_or(|(lo, hi)| x >= lo && x <= hi))
        .collect();
    let edges = edges_for(&kept.iter().map(|p| p.0).collect::<Vec<_>>(), bins, range)?;
    let mut sums = vec![0.0; edges.len() - 1];
    let equal = matches!(bins, Bins::Count(_));
    for_each_bin(&edges, equal, kept.into_iter(), |i, w| sums[i] += w);
    if density {
        let total: f64 = sums.iter().sum();
        for (s, w) in sums.iter_mut().zip(edges.windows(2)) {
            *s = *s / (w[1] - w[0]) / total;
        }
    }
    Ok((NdArray::from_values(sums), NdArray::from_values(edges)))
}

/// `numpy.histogramdd(sample, bins, range, density, weights)`: a multi-dimensional histogram of `N` points of `D`
/// coordinates (`sample` is `N` by `D`); the counts and the edges along each dimension.
///
/// # Errors
/// `ValueError` if `bins` or `range` does not give one entry per dimension, or the sample is not two-dimensional.
pub fn histogramdd(
    sample: &NdArray<f64>,
    bins: &[Bins],
    range: Option<&[(f64, f64)]>,
    density: bool,
    weights: Option<&NdArray<f64>>,
) -> Result<(NdArray<f64>, Vec<NdArray<f64>>)> {
    if sample.ndim() != 2 {
        return Err(NumError::value(
            "The dimension of bins must be equal to the dimension of the sample x.",
        ));
    }
    let (n, d) = (sample.shape()[0], sample.shape()[1]);
    if bins.len() != d || range.is_some_and(|r| r.len() != d) {
        return Err(NumError::value(
            "The dimension of bins must be equal to the dimension of the sample x.",
        ));
    }
    let points = sample.to_vec();
    let column = |j: usize| -> Vec<f64> { (0..n).map(|i| points[i * d + j]).collect() };
    let edges = (0..d)
        .map(|j| edges_for(&column(j), &bins[j], range.map(|r| r[j])))
        .collect::<Result<Vec<_>>>()?;
    let shape: Vec<usize> = edges.iter().map(|e| e.len() - 1).collect();
    let wts: Vec<f64> = weights.map_or_else(|| vec![1.0; n], NdArray::to_vec);
    let mut hist = vec![0.0; shape.iter().product()];
    'points: for i in 0..n {
        let mut flat = 0;
        for j in 0..d {
            let Some(b) = bin_of(&edges[j], points[i * d + j]) else {
                continue 'points;
            };
            flat = flat * shape[j] + b;
        }
        hist[flat] += wts[i];
    }
    if density {
        let total: f64 = hist.iter().sum();
        let mut stride = 1;
        let mut strides = vec![0; d];
        for j in (0..d).rev() {
            strides[j] = stride;
            stride *= shape[j];
        }
        for (k, h) in hist.iter_mut().enumerate() {
            for j in 0..d {
                let b = k / strides[j] % shape[j];
                *h /= edges[j][b + 1] - edges[j][b];
            }
            *h /= total;
        }
    }
    Ok((
        NdArray::from_vec(hist, &shape)?,
        edges.into_iter().map(NdArray::from_values).collect(),
    ))
}

/// `numpy.histogram2d(x, y, bins, range, density, weights)`: the counts (`x` bins by `y` bins) and the two edge arrays.
///
/// # Errors
/// `ValueError` if `x` and `y` differ in length; see [`histogramdd`].
pub fn histogram2d(
    x: &NdArray<f64>,
    y: &NdArray<f64>,
    bins: (Bins, Bins),
    range: Option<[(f64, f64); 2]>,
    density: bool,
    weights: Option<&NdArray<f64>>,
) -> Result<(NdArray<f64>, NdArray<f64>, NdArray<f64>)> {
    if x.shape() != y.shape() || x.ndim() != 1 {
        return Err(NumError::value(
            "x and y must be one-dimensional arrays of the same length",
        ));
    }
    let sample = crate::stack(&[x, y], 1)?;
    let (h, mut edges) = histogramdd(
        &sample,
        &[bins.0, bins.1],
        range.as_ref().map(<[_; 2]>::as_slice),
        density,
        weights,
    )?;
    let ey = edges.pop().ok_or_else(|| NumError::value("no edges"))?;
    let ex = edges.pop().ok_or_else(|| NumError::value("no edges"))?;
    Ok((h, ex, ey))
}

/// The dot product of two rows with eight running sums, so that the loop vectorises.
fn dot8(a: &[f64], b: &[f64]) -> f64 {
    let (ab, at) = a.as_chunks::<8>();
    let (bb, bt) = b.as_chunks::<8>();
    let mut acc = [0.0_f64; 8];
    for (x, y) in ab.iter().zip(bb) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            *s += p * q;
        }
    }
    let head = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    at.iter().zip(bt).fold(head, |s, (p, q)| s + p * q)
}

/// `numpy.cov(m, y, rowvar, bias, ddof, fweights, aweights)`: the covariance matrix of variables in the rows of `m`
/// (the columns if `rowvar` is false), plus those of `y`.
///
/// # Errors
/// `ValueError` for more than two dimensions or weights of the wrong length.
pub fn cov(
    m: &NdArray<f64>,
    y: Option<&NdArray<f64>>,
    rowvar: bool,
    bias: bool,
    ddof: Option<usize>,
    fweights: Option<&NdArray<f64>>,
    aweights: Option<&NdArray<f64>>,
) -> Result<NdArray<f64>> {
    if m.ndim() > 2 {
        return Err(NumError::value("m has more than 2 dimensions"));
    }
    let prepare = |a: &NdArray<f64>| -> Result<NdArray<f64>> {
        let mut x = if a.ndim() < 2 {
            a.reshape(&[1, -1])?
        } else {
            a.view()
        };
        if !rowvar && x.shape()[0] != 1 {
            x = x.t();
        }
        Ok(x)
    };
    let mut x = prepare(m)?;
    if let Some(y) = y {
        x = crate::concatenate(&[&x, &prepare(y)?], 0)?;
    }
    let ddof = ddof.unwrap_or(usize::from(!bias));
    let obs = x.shape()[1];
    let w: Option<Vec<f64>> = match (fweights, aweights) {
        (None, None) => None,
        (f, a) => {
            let mut w = vec![1.0; obs];
            for (extra, name) in [(f, "fweights"), (a, "aweights")] {
                if let Some(e) = extra {
                    if e.size() != obs {
                        return Err(NumError::value(format!(
                            "incompatible numbers of samples and {name}"
                        )));
                    }
                    for (wi, ei) in w.iter_mut().zip(e.to_vec()) {
                        *wi *= ei;
                    }
                }
            }
            Some(w)
        }
    };
    let rows = x.lanes(Some(1))?.1;
    let (avg, w_sum): (Vec<f64>, f64) = match &w {
        None => (
            rows.iter().map(|r| lane_mean(r, true)).collect(),
            obs as f64,
        ),
        Some(w) => {
            let total: f64 = w.iter().sum();
            (
                rows.iter()
                    .map(|r| r.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / total)
                    .collect(),
                total,
            )
        }
    };
    let fact = match (&w, ddof, aweights) {
        (None, ..) => obs as f64 - ddof as f64,
        (Some(_), 0, _) => w_sum,
        (Some(_), _, None) => w_sum - ddof as f64,
        (Some(w), _, Some(a)) => {
            let wa: f64 = w.iter().zip(a.to_vec()).map(|(p, q)| p * q).sum();
            w_sum - ddof as f64 * wa / w_sum
        }
    }
    .max(0.0);
    let centred: Vec<Vec<f64>> = rows
        .iter()
        .zip(&avg)
        .map(|(r, m)| r.iter().map(|v| v - m).collect())
        .collect();
    let v = centred.len();
    let scale = 1.0 / fact;
    let data: Vec<f64> = if let Some(w) = &w {
        (0..v)
            .flat_map(|i| {
                let centred = &centred;
                (0..v).map(move |j| {
                    let total: f64 = (0..obs)
                        .map(|k| centred[i][k] * (centred[j][k] * w[k]))
                        .sum();
                    total * scale
                })
            })
            .collect()
    } else {
        // the matrix is symmetric: each product of two rows once, with eight running sums
        let mut data = vec![0.0; v * v];
        for i in 0..v {
            for j in i..v {
                let total = dot8(&centred[i], &centred[j]) * scale;
                data[i * v + j] = total;
                data[j * v + i] = total;
            }
        }
        data
    };
    let c = NdArray::from_vec(data, &[v, v])?;
    if v == 1 { c.reshape(&[]) } else { Ok(c) }
}

/// `numpy.corrcoef(x, y, rowvar)`: Pearson correlation coefficients.
///
/// # Errors
/// See [`cov`].
pub fn corrcoef(x: &NdArray<f64>, y: Option<&NdArray<f64>>, rowvar: bool) -> Result<NdArray<f64>> {
    let c = cov(x, y, rowvar, false, None, None, None)?;
    if c.ndim() == 0 {
        return Ok(c.map(|&v| {
            if v.is_finite() && v != 0.0 {
                1.0
            } else {
                f64::NAN
            }
        }));
    }
    let v = c.shape()[0];
    let d: Vec<f64> = (0..v)
        .map(|i| {
            c.get(&[isize::try_from(i).unwrap_or(0); 2])
                .unwrap_or(f64::NAN)
                .sqrt()
        })
        .collect();
    Ok(NdArray::from_fn(&[v, v], |ix| {
        let raw = c
            .get(&[
                isize::try_from(ix[0]).unwrap_or(0),
                isize::try_from(ix[1]).unwrap_or(0),
            ])
            .unwrap_or(f64::NAN);
        (raw / d[ix[0]] / d[ix[1]]).clamp(-1.0, 1.0)
    }))
}

/// `numpy.correlate(a, v, mode)`: cross-correlation of two vectors.
///
/// # Errors
/// `ValueError` for an empty input or one that is not one-dimensional.
pub fn correlate(a: &NdArray<f64>, v: &NdArray<f64>, mode: ConvolveMode) -> Result<NdArray<f64>> {
    if a.ndim() != 1 || v.ndim() != 1 {
        return Err(NumError::value("object too deep for desired array"));
    }
    if a.is_empty() || v.is_empty() {
        return Err(NumError::value("cannot correlate empty arrays"));
    }
    let (swap, long, short) = if v.size() > a.size() {
        (true, v.to_vec(), a.to_vec())
    } else {
        (false, a.to_vec(), v.to_vec())
    };
    let (n1, n2) = (long.len(), short.len());
    let (n_left, length) = match mode {
        ConvolveMode::Valid => (0, n1 - n2 + 1),
        ConvolveMode::Same => (n2 / 2, n1),
        ConvolveMode::Full => (n2 - 1, n1 + n2 - 1),
    };
    // a correlation is the convolution with the shorter vector reversed, and the convolution kernel adds the products in the
    // same order (that of the positions in the longer vector), so the bits are those of the plain sum
    let reversed: Vec<f64> = short.iter().rev().copied().collect();
    let mut full = vec![0.0; n1 + n2 - 1];
    crate::math::convolve_into(&long, &reversed, &mut full);
    let first = n2 - 1 - n_left;
    let mut out = full[first..first + length].to_vec();
    if swap {
        out.reverse();
    }
    Ok(NdArray::from_values(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of very different sizes, so that another order of adding gives other bits.
    fn values(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| ((i * 7919 + 13) % 1009) as f64 * [1e-9, 1.0, 1e7][i % 3] - 300.0)
            .collect()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn pairwise_mapped_is_the_pairwise_sum() {
        for n in [0, 1, 7, 8, 9, 127, 128, 129, 1000, 4099] {
            let v = values(n);
            let want = crate::ndarray::pairwise_sum_public(&v);
            assert_eq!(pairwise_mapped(&v, &|x| x).to_bits(), want.to_bits(), "{n}");
        }
    }

    #[test]
    fn mean_and_var_add_in_numpy_order() {
        for shape in [[1, 7], [7, 1], [9, 300], [300, 9], [200, 200]] {
            let data = values(shape[0] * shape[1]);
            let a = NdArray::from_vec(data.clone(), &shape).unwrap();
            for axis in [0_usize, 1] {
                let (len, lanes) = (shape[axis], shape[1 - axis]);
                let pairwise = len <= 1 || axis == a.fastest_axis();
                let lane = |l: usize| -> Vec<f64> {
                    (0..len)
                        .map(|i| {
                            let (r, c) = if axis == 0 { (i, l) } else { (l, i) };
                            data[r * shape[1] + c]
                        })
                        .collect()
                };
                let means: Vec<f64> = (0..lanes).map(|l| lane_mean(&lane(l), pairwise)).collect();
                let vars: Vec<f64> = (0..lanes)
                    .map(|l| {
                        let squares: Vec<f64> = lane(l)
                            .iter()
                            .map(|&v| (v - means[l]) * (v - means[l]))
                            .collect();
                        lane_sum(&squares, pairwise) / (len as f64 - 1.0).max(0.0)
                    })
                    .collect();
                let axis = Some(axis as isize);
                assert_eq!(bits(&mean(&a, axis).unwrap().to_vec()), bits(&means));
                if len > 1 {
                    assert_eq!(bits(&var(&a, axis, 1).unwrap().to_vec()), bits(&vars));
                }
            }
        }
    }

    #[test]
    fn median_is_the_middle_of_the_sorted_lane() {
        for len in [1, 2, 3, 8, 101, 1000] {
            for kind in 0..3 {
                let data: Vec<f64> = (0..len * 70)
                    .map(|i| {
                        let v = ((i * 7919 + 13) % 17) as f64 - 8.0;
                        match kind {
                            1 if v == 0.0 && i % 2 == 0 => -0.0,
                            2 if i % 997 == 5 => f64::NAN,
                            _ => v,
                        }
                    })
                    .collect();
                let a = NdArray::from_vec(data.clone(), &[70, len]).unwrap();
                let want: Vec<f64> = data
                    .chunks(len)
                    .map(|lane| {
                        let s = sort_floats(lane);
                        if s.iter().any(|v| v.is_nan()) {
                            f64::NAN
                        } else if len % 2 == 1 {
                            s[len / 2]
                        } else {
                            (s[len / 2 - 1] + s[len / 2]) / 2.0
                        }
                    })
                    .collect();
                let got = median(&a, Some(1)).unwrap().to_vec();
                assert_eq!(bits(&got), bits(&want), "{len} {kind}");
            }
        }
    }

    #[test]
    fn digitize_and_correlate_match_the_plain_definitions() {
        let x = NdArray::from_values(
            (0..500)
                .map(|i| (i as f64 * 0.37).sin() * 12.0)
                .chain([f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, 10.0])
                .collect::<Vec<f64>>(),
        );
        let even: Vec<f64> = (0..41).map(|i| f64::from(i) * 0.5 - 10.0).collect();
        let uneven: Vec<f64> = (0..41).map(|i| f64::from(i * i * i) * 2e-4 - 3.0).collect();
        let equal = vec![2.0; 12];
        for edges in [even, uneven, equal, vec![1.0]] {
            for right in [false, true] {
                for reverse in [false, true] {
                    let mut bins = edges.clone();
                    if reverse {
                        bins.reverse();
                    }
                    let want: Vec<usize> = x
                        .to_vec()
                        .iter()
                        .map(|&v| {
                            let below = |e: f64| if right { e < v } else { e <= v };
                            let at = edges.partition_point(|&e| below(e));
                            let increasing = bins.windows(2).all(|w| w[0] <= w[1]);
                            if increasing { at } else { edges.len() - at }
                        })
                        .collect();
                    let got = digitize(&x, &NdArray::from_values(bins), right).unwrap();
                    assert_eq!(got.to_vec(), want);
                }
            }
        }
        for (n1, n2) in [(1, 1), (9, 4), (3000, 101), (2000, 6), (50, 120)] {
            let (a, v) = (values(n1), values(n2));
            let (long, short, swap) = if n2 > n1 {
                (&v, &a, true)
            } else {
                (&a, &v, false)
            };
            let (m, k) = (long.len(), short.len());
            for mode in [ConvolveMode::Valid, ConvolveMode::Same, ConvolveMode::Full] {
                let (left, length) = match mode {
                    ConvolveMode::Valid => (0, m - k + 1),
                    ConvolveMode::Same => (k / 2, m),
                    ConvolveMode::Full => (k - 1, m + k - 1),
                };
                let mut want: Vec<f64> = (0..length)
                    .map(|i| {
                        (0..k)
                            .filter(|j| i + j >= left && i + j - left < m)
                            .fold(0.0, |acc, j| acc + long[i + j - left] * short[j])
                    })
                    .collect();
                if swap {
                    want.reverse();
                }
                let got = correlate(
                    &NdArray::from_values(a.clone()),
                    &NdArray::from_values(v.clone()),
                    mode,
                )
                .unwrap();
                assert_eq!(bits(&got.to_vec()), bits(&want), "{n1} {n2} {mode:?}");
            }
        }
    }
}
