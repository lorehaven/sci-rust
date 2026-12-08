//! The rest of `numpy.ma`: comparisons and logic, function forms of the methods, set operations, statistics and the
//! operators.

use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

use crate::error::{NumError, Result};
use crate::manipulation;
use crate::math::ConvolveMode;
use crate::ndarray::{NdArray, normalize_axis_public};
use crate::printing::{PrintElem, array2string};

use super::{MaFloat, MaskedArray, concatenate, funcs, maximum_fill_value, minimum_fill_value};

/// `numpy.ma.nomask`: the mask of an array with nothing masked.
pub const NOMASK: Option<NdArray<bool>> = None;

/// `numpy.ma.masked_print_option`: how a masked entry prints.
pub const MASKED_PRINT_OPTION: &str = "--";

/// `numpy.ma.masked`: the text of the masked constant.
pub const MASKED: &str = "--";

/// `numpy.ma.masked_singleton`.
pub const MASKED_SINGLETON: &str = MASKED;

/// `numpy.ma.masked_object(x, value)`: masked where equal to `value` (floats stand for objects here).
///
/// # Errors
/// Never in practice.
pub fn masked_object<F: MaFloat>(x: &NdArray<F>, value: F) -> Result<MaskedArray<F>> {
    funcs::masked_equal(x, value)
}

/// `numpy.ma.isMaskedArray(x)`: always true of a [`MaskedArray`].
pub fn is_masked_array<F: MaFloat>(_x: &MaskedArray<F>) -> bool {
    true
}

/// `numpy.ma.isMA(x)`.
pub fn is_ma<F: MaFloat>(x: &MaskedArray<F>) -> bool {
    is_masked_array(x)
}

/// `numpy.ma.isarray(x)`.
pub fn isarray<F: MaFloat>(x: &MaskedArray<F>) -> bool {
    is_masked_array(x)
}

/// `numpy.ma.ids(a)`: the addresses of the data and of the mask; here whether the two buffers differ.
pub fn ids<F: MaFloat>(a: &MaskedArray<F>) -> (usize, usize) {
    (
        std::ptr::from_ref(a.data()) as usize,
        a.mask().map_or(0, |m| std::ptr::from_ref(m) as usize),
    )
}

/// A comparison or logic function: the result is masked where either operand is, and there it holds the first operand's
/// truth value (NumPy copies the data in, whatever it is).
fn cmp<F: MaFloat>(
    a: &MaskedArray<F>,
    b: &MaskedArray<F>,
    f: impl Fn(F, F) -> bool,
) -> Result<MaskedArray<bool>> {
    let result = a.data().zip_with(b.data(), |&x, &y| f(x, y))?;
    let mask = funcs::mask_or(a.mask(), b.mask(), false)?;
    let data = match &mask {
        None => result,
        Some(m) => {
            let da = a.data().broadcast_to(result.shape())?;
            let masked = m.broadcast_to(result.shape())?;
            result
                .zip_with(&da, |&r, &d| (r, d != F::zero()))?
                .zip_with(&masked, |&(r, d), &m| if m { d } else { r })?
        }
    };
    MaskedArray::new(data, mask)
}

macro_rules! comparison {
    ($($(#[$doc:meta])* $name:ident => $f:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// `ValueError` if the shapes do not broadcast.
        pub fn $name<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<bool>> {
            cmp(a, b, $f)
        }
    )*};
}

comparison! {
    /// `numpy.ma.equal(a, b)`.
    equal => |x: F, y: F| x == y;
    /// `numpy.ma.not_equal(a, b)`.
    not_equal => |x: F, y: F| x != y;
    /// `numpy.ma.less(a, b)`.
    less => |x: F, y: F| x < y;
    /// `numpy.ma.less_equal(a, b)`.
    less_equal => |x: F, y: F| x <= y;
    /// `numpy.ma.greater(a, b)`.
    greater => |x: F, y: F| x > y;
    /// `numpy.ma.greater_equal(a, b)`.
    greater_equal => |x: F, y: F| x >= y;
    /// `numpy.ma.logical_and(a, b)`.
    logical_and => |x: F, y: F| x != F::zero() && y != F::zero();
    /// `numpy.ma.logical_or(a, b)`.
    logical_or => |x: F, y: F| x != F::zero() || y != F::zero();
    /// `numpy.ma.logical_xor(a, b)`.
    logical_xor => |x: F, y: F| (x != F::zero()) != (y != F::zero());
}

/// `numpy.ma.logical_not(a)`.
///
/// # Errors
/// Never in practice.
pub fn logical_not<F: MaFloat>(a: &MaskedArray<F>) -> Result<MaskedArray<bool>> {
    let result = a.data().map(|&x| x == F::zero());
    // NumPy cannot copy a float over a bool result, so the data of masked entries is the result too
    MaskedArray::new(result, a.mask().map(NdArray::copy))
}

macro_rules! bitwise {
    ($($(#[$doc:meta])* $name:ident => $f:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// `ValueError` if the shapes do not broadcast.
        pub fn $name(a: &MaskedArray<i64>, b: &MaskedArray<i64>) -> Result<MaskedArray<i64>> {
            let result = a.data().zip_with(b.data(), |&x, &y| $f(x, y))?;
            let mask = funcs::mask_or(a.mask(), b.mask(), false)?;
            let data = match &mask {
                None => result,
                Some(m) => {
                    let da = a.data().broadcast_to(result.shape())?;
                    let masked = m.broadcast_to(result.shape())?;
                    result
                        .zip_with(&da, |&r, &d| (r, d))?
                        .zip_with(&masked, |&(r, d), &m| if m { d } else { r })?
                }
            };
            MaskedArray::new(data, mask)
        }
    )*};
}

bitwise! {
    /// `numpy.ma.bitwise_and(a, b)`.
    bitwise_and => |x: i64, y: i64| x & y;
    /// `numpy.ma.bitwise_or(a, b)`.
    bitwise_or => |x: i64, y: i64| x | y;
    /// `numpy.ma.bitwise_xor(a, b)`.
    bitwise_xor => |x: i64, y: i64| x ^ y;
}

/// A shift: `filled(a, 0)` shifted by the data of `n`, masked where either is.
fn shift(
    a: &MaskedArray<i64>,
    n: &MaskedArray<i64>,
    f: impl Fn(i64, i64) -> i64,
) -> Result<MaskedArray<i64>> {
    let data = a.filled(Some(0)).zip_with(n.data(), |&x, &y| f(x, y))?;
    MaskedArray::new(data, funcs::mask_or(a.mask(), n.mask(), false)?)
}

/// `numpy.ma.left_shift(a, n)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn left_shift(a: &MaskedArray<i64>, n: &MaskedArray<i64>) -> Result<MaskedArray<i64>> {
    shift(a, n, |x, y| {
        u32::try_from(y)
            .ok()
            .and_then(|s| x.checked_shl(s))
            .unwrap_or(0)
    })
}

/// `numpy.ma.right_shift(a, n)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn right_shift(a: &MaskedArray<i64>, n: &MaskedArray<i64>) -> Result<MaskedArray<i64>> {
    shift(a, n, |x, y| {
        u32::try_from(y)
            .ok()
            .and_then(|s| x.checked_shr(s))
            .unwrap_or(if x < 0 { -1 } else { 0 })
    })
}

/// `numpy.ma.fmod(a, b)`: the remainder with the sign of the dividend; masked where `b` is zero.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn fmod<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let tiny = F::min_positive_value();
    let result = a.data().zip_with(b.data(), |&x, &y| x % y)?;
    let domain = a
        .data()
        .zip_with(b.data(), |&x, &y| x.abs() * tiny >= y.abs())?;
    let mut m = domain.zip_with(&result.map(|v| !v.is_finite()), |&p, &q| p || q)?;
    for src in [a.mask(), b.mask()].into_iter().flatten() {
        m = m.zip_with(src, |&p, &q| p || q)?;
    }
    let da = a.data().broadcast_to(result.shape())?;
    let data = result
        .zip_with(&m, |&r, &masked| if masked { F::zero() } else { r })?
        .zip_with(
            &da.zip_with(&m, |&d, &masked| if masked { d } else { F::zero() })?,
            |&r, &d| r + d,
        )?;
    Ok(a.rebuilt_pub(data, Some(m)))
}

/// `numpy.ma.mod(a, b)`: same as `remainder`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn mod_<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    funcs::remainder(a, b)
}

/// `numpy.ma.maximum(a, b)`: `a` where it is greater, else `b`; masked where the comparison or the chosen one is.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn maximum<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    where_(&greater(a, b)?, a, b)
}

/// `numpy.ma.minimum(a, b)`: `a` where it is less, else `b`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn minimum<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    where_(&less(a, b)?, a, b)
}

/// `numpy.ma.abs(a)`: the absolute value.
///
/// # Errors
/// Never in practice.
pub fn abs<F: MaFloat>(a: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    funcs::absolute(a)
}

// ----- function forms of the methods -------------------------------------------------------------------------------

macro_rules! reduction_fn {
    ($($(#[$doc:meta])* $name:ident($($arg:ident: $ty:ty),*) => $method:ident;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// `AxisError` if the axis is out of range.
        pub fn $name<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize> $(, $arg: $ty)*) -> Result<MaskedArray<F>> {
            a.$method(axis $(, $arg)*)
        }
    )*};
}

reduction_fn! {
    /// `numpy.ma.sum(a, axis)`.
    sum() => sum;
    /// `numpy.ma.prod(a, axis)`.
    prod() => prod;
    /// `numpy.ma.product(a, axis)`.
    product() => prod;
    /// `numpy.ma.mean(a, axis)`.
    mean() => mean;
    /// `numpy.ma.var(a, axis, ddof)`.
    var(ddof: usize) => var;
    /// `numpy.ma.std(a, axis, ddof)`.
    std(ddof: usize) => std;
    /// `numpy.ma.min(a, axis)`.
    min() => min;
    /// `numpy.ma.max(a, axis)`.
    max() => max;
    /// `numpy.ma.amin(a, axis)`.
    amin() => min;
    /// `numpy.ma.amax(a, axis)`.
    amax() => max;
    /// `numpy.ma.ptp(a, axis)`.
    ptp() => ptp;
    /// `numpy.ma.median(a, axis)`.
    median() => median;
    /// `numpy.ma.anom(a, axis)`.
    anom() => anom;
    /// `numpy.ma.anomalies(a, axis)`.
    anomalies() => anom;
    /// `numpy.ma.cumsum(a, axis)`.
    cumsum() => cumsum;
    /// `numpy.ma.cumprod(a, axis)`.
    cumprod() => cumprod;
}

/// `numpy.ma.minmax(a, axis)`: `(min, max)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn minmax<F: MaFloat>(
    a: &MaskedArray<F>,
    axis: Option<isize>,
) -> Result<(MaskedArray<F>, MaskedArray<F>)> {
    Ok((a.min(axis)?, a.max(axis)?))
}

/// `numpy.ma.count(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn count<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<NdArray<usize>> {
    a.count(axis)
}

/// `numpy.ma.argmax(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn argmax<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<NdArray<usize>> {
    a.argmax(axis)
}

/// `numpy.ma.argmin(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn argmin<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<NdArray<usize>> {
    a.argmin(axis)
}

/// `numpy.ma.argsort(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn argsort<F: MaFloat>(
    a: &MaskedArray<F>,
    axis: isize,
    endwith: bool,
) -> Result<NdArray<usize>> {
    a.argsort(axis, endwith)
}

/// `numpy.ma.sort(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn sort<F: MaFloat>(a: &MaskedArray<F>, axis: isize, endwith: bool) -> Result<MaskedArray<F>> {
    a.sort(axis, endwith)
}

/// `numpy.ma.all(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn all<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<NdArray<bool>> {
    a.all(axis)
}

/// `numpy.ma.alltrue(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn alltrue<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<NdArray<bool>> {
    a.all(axis)
}

/// `numpy.ma.any(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn any<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<NdArray<bool>> {
    a.any(axis)
}

/// `numpy.ma.sometrue(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn sometrue<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<NdArray<bool>> {
    a.any(axis)
}

/// `numpy.ma.ravel(a)`.
pub fn ravel<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    a.ravel()
}

/// `numpy.ma.reshape(a, shape)`.
///
/// # Errors
/// `ValueError` if the size does not match.
pub fn reshape<F: MaFloat>(a: &MaskedArray<F>, shape: &[isize]) -> Result<MaskedArray<F>> {
    a.reshape(shape)
}

/// `numpy.ma.transpose(a, axes)`.
///
/// # Errors
/// `ValueError` for a bad permutation.
pub fn transpose<F: MaFloat>(a: &MaskedArray<F>, axes: Option<&[isize]>) -> Result<MaskedArray<F>> {
    a.transpose(axes)
}

/// `numpy.ma.swapaxes(a, a1, a2)`.
///
/// # Errors
/// `AxisError` if out of range.
pub fn swapaxes<F: MaFloat>(a: &MaskedArray<F>, a1: isize, a2: isize) -> Result<MaskedArray<F>> {
    a.swapaxes(a1, a2)
}

/// `numpy.ma.squeeze(a)`.
///
/// # Errors
/// `ValueError` for an axis that is not of length one.
pub fn squeeze<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<MaskedArray<F>> {
    a.squeeze(axis)
}

/// `numpy.ma.take(a, indices, axis)`.
///
/// # Errors
/// `IndexError` for an index out of range.
pub fn take<F: MaFloat>(
    a: &MaskedArray<F>,
    indices: &[isize],
    axis: Option<isize>,
) -> Result<MaskedArray<F>> {
    a.take(indices, axis)
}

/// `numpy.ma.repeat(a, n, axis)`.
///
/// # Errors
/// `AxisError` if out of range.
pub fn repeat<F: MaFloat>(
    a: &MaskedArray<F>,
    repeats: usize,
    axis: Option<isize>,
) -> Result<MaskedArray<F>> {
    a.repeat(repeats, axis)
}

/// `numpy.ma.copy(a)`.
pub fn copy<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    a.copy()
}

/// `numpy.ma.shape(a)`.
pub fn shape<F: MaFloat>(a: &MaskedArray<F>) -> Vec<usize> {
    a.shape().to_vec()
}

/// `numpy.ma.size(a)`.
pub fn size<F: MaFloat>(a: &MaskedArray<F>) -> usize {
    a.size()
}

/// `numpy.ma.ndim(a)`.
pub fn ndim<F: MaFloat>(a: &MaskedArray<F>) -> usize {
    a.ndim()
}

/// `numpy.ma.asanyarray(a)`.
pub fn asanyarray<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    a.view()
}

/// `numpy.ma.resize(x, new_shape)`: the data and the mask repeat to fill the new shape.
///
/// # Errors
/// `ValueError` for a negative size.
pub fn resize<F: MaFloat>(x: &MaskedArray<F>, new_shape: &[usize]) -> Result<MaskedArray<F>> {
    let d = manipulation::resize(x.data(), new_shape)?;
    let m = x
        .mask()
        .map(|m| manipulation::resize(m, new_shape))
        .transpose()?;
    Ok(x.rebuilt_pub(d, m))
}

/// `numpy.ma.diagonal(a, offset)`.
///
/// # Errors
/// `ValueError` unless at least 2-D.
pub fn diagonal<F: MaFloat>(a: &MaskedArray<F>, offset: isize) -> Result<MaskedArray<F>> {
    let d = a.data().diagonal(offset)?.copy();
    let m = a
        .mask()
        .map(|m| m.diagonal(offset).map(|x| x.copy()))
        .transpose()?;
    Ok(a.rebuilt_pub(d, m))
}

/// `numpy.ma.trace(a, offset)`: the sum along the diagonal, masked entries counting as zero.
///
/// # Errors
/// `ValueError` unless at least 2-D.
pub fn trace<F: MaFloat>(a: &MaskedArray<F>, offset: isize) -> Result<F> {
    a.filled(Some(F::zero())).trace(offset)
}

/// `numpy.ma.nonzero(a)`: where the unmasked entries are not zero.
///
/// # Errors
/// `ValueError` for a 0-d array.
pub fn nonzero<F: MaFloat>(a: &MaskedArray<F>) -> Result<Vec<NdArray<usize>>> {
    a.filled(Some(F::zero())).nonzero()
}

/// `numpy.ma.round(a, decimals)`.
pub fn round<F: MaFloat>(a: &MaskedArray<F>, decimals: i32) -> MaskedArray<F> {
    let ten = F::from(10.0).unwrap_or_else(F::one);
    let scale = ten.powi(decimals.abs());
    let even = |x: F| {
        let half = F::from(0.5).unwrap_or_else(F::one);
        if (x - x.trunc()).abs() == half {
            let two = F::from(2.0).unwrap_or_else(F::one);
            (x / two).round() * two
        } else {
            x.round()
        }
    };
    let data = a.data().map(|&x| {
        if decimals >= 0 {
            even(x * scale) / scale
        } else {
            even(x / scale) * scale
        }
    });
    a.rebuilt_pub(data, a.mask().map(NdArray::copy))
}

/// `numpy.ma.around(a, decimals)`: as [`round`], but masked entries keep their data.
pub fn around<F: MaFloat>(a: &MaskedArray<F>, decimals: i32) -> MaskedArray<F> {
    let rounded = round(a, decimals);
    let data = match a.mask() {
        None => rounded.data().copy(),
        Some(m) => rounded
            .data()
            .zip_with(a.data(), |&r, &d| (r, d))
            .and_then(|rd| rd.zip_with(m, |&(r, d), &masked| if masked { d } else { r }))
            .unwrap_or_else(|_| a.data().copy()),
    };
    a.rebuilt_pub(data, a.mask().map(NdArray::copy))
}

/// `numpy.ma.clip(a, min, max)`.
pub fn clip<F: MaFloat>(a: &MaskedArray<F>, min: F, max: F) -> MaskedArray<F> {
    a.rebuilt_pub(a.data().clip(&min, &max), a.mask().map(NdArray::copy))
}

/// `numpy.ma.compress(condition, a, axis)`: keep the entries where the condition holds.
///
/// # Errors
/// `AxisError` if out of range.
pub fn compress<F: MaFloat>(
    condition: &[bool],
    a: &MaskedArray<F>,
    axis: Option<isize>,
) -> Result<MaskedArray<F>> {
    let d = a.data().compress(condition, axis)?;
    let m = a.mask().map(|m| m.compress(condition, axis)).transpose()?;
    Ok(a.rebuilt_pub(d, m))
}

/// `numpy.ma.put(a, indices, values)`: assign by flat index; each entry assigned becomes unmasked (unless hard).
///
/// # Errors
/// `IndexError` if an index is out of range.
pub fn put<F: MaFloat>(a: &mut MaskedArray<F>, indices: &[usize], values: &[F]) -> Result<()> {
    for (i, &at) in indices.iter().enumerate() {
        let v = values[i % values.len().max(1)];
        a.set_flat(at, Some(v))?;
    }
    Ok(())
}

/// `numpy.ma.putmask(a, mask, values)`.
///
/// # Errors
/// `IndexError` if out of range.
pub fn putmask<F: MaFloat>(a: &mut MaskedArray<F>, mask: &[bool], values: &[F]) -> Result<()> {
    let at: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect();
    let vals: Vec<F> = at
        .iter()
        .map(|&i| values[i % values.len().max(1)])
        .collect();
    for (i, v) in at.into_iter().zip(vals) {
        a.set_flat(i, Some(v))?;
    }
    Ok(())
}

/// `numpy.ma.expand_dims(a, axis)`.
///
/// # Errors
/// `AxisError` if out of range.
pub fn expand_dims<F: MaFloat>(a: &MaskedArray<F>, axis: isize) -> Result<MaskedArray<F>> {
    let d = a.data().expand_dims(axis)?;
    let m = a.mask().map(|m| m.expand_dims(axis)).transpose()?;
    Ok(a.rebuilt_pub(d, m))
}

fn with_atleast<F: MaFloat>(
    a: &MaskedArray<F>,
    f: impl Fn(&NdArray<f64>) -> NdArray<f64>,
) -> MaskedArray<F> {
    let shape = f(&NdArray::from_fn(a.shape(), |_| 0.0)).shape().to_vec();
    let d = NdArray::from_vec(a.data().to_vec(), &shape).unwrap_or_else(|_| a.data().copy());
    let m = a
        .mask()
        .map(|m| NdArray::from_vec(m.to_vec(), &shape).unwrap_or_else(|_| m.copy()));
    a.rebuilt_pub(d, m)
}

/// `numpy.ma.atleast_1d(a)`.
pub fn atleast_1d<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    with_atleast(a, manipulation::atleast_1d)
}

/// `numpy.ma.atleast_2d(a)`.
pub fn atleast_2d<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    with_atleast(a, manipulation::atleast_2d)
}

/// `numpy.ma.atleast_3d(a)`.
pub fn atleast_3d<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    with_atleast(a, manipulation::atleast_3d)
}

/// `numpy.ma.append(a, b, axis)`: `None` flattens both first.
///
/// # Errors
/// As [`concatenate`].
pub fn append<F: MaFloat>(
    a: &MaskedArray<F>,
    b: &MaskedArray<F>,
    axis: Option<isize>,
) -> Result<MaskedArray<F>> {
    match axis {
        Some(ax) => concatenate(&[a, b], ax),
        None => concatenate(&[&a.ravel(), &b.ravel()], 0),
    }
}

/// `numpy.ma.stack(arrays, axis)`.
///
/// # Errors
/// As `numpy.stack`.
pub fn stack<F: MaFloat>(arrays: &[&MaskedArray<F>], axis: isize) -> Result<MaskedArray<F>> {
    let expanded: Vec<MaskedArray<F>> = {
        let nd = isize::try_from(arrays.first().map_or(0, |a| a.ndim())).unwrap_or(0) + 1;
        let ax = if axis < 0 { axis + nd } else { axis };
        arrays
            .iter()
            .map(|a| expand_dims(a, ax))
            .collect::<Result<_>>()?
    };
    let refs: Vec<&MaskedArray<F>> = expanded.iter().collect();
    let nd = isize::try_from(arrays.first().map_or(0, |a| a.ndim())).unwrap_or(0) + 1;
    concatenate(&refs, if axis < 0 { axis + nd } else { axis })
}

/// `numpy.ma.row_stack(arrays)`: same as `vstack`.
///
/// # Errors
/// As [`concatenate`].
pub fn row_stack<F: MaFloat>(arrays: &[&MaskedArray<F>]) -> Result<MaskedArray<F>> {
    super::vstack(arrays)
}

/// `numpy.ma.column_stack(arrays)`: 1-D arrays become columns.
///
/// # Errors
/// As [`concatenate`].
pub fn column_stack<F: MaFloat>(arrays: &[&MaskedArray<F>]) -> Result<MaskedArray<F>> {
    let cols: Vec<MaskedArray<F>> = arrays
        .iter()
        .map(|a| {
            if a.ndim() < 2 {
                a.reshape(&[-1, 1])
            } else {
                Ok(a.copy())
            }
        })
        .collect::<Result<_>>()?;
    let refs: Vec<&MaskedArray<F>> = cols.iter().collect();
    concatenate(&refs, 1)
}

/// `numpy.ma.dstack(arrays)`: along the third axis.
///
/// # Errors
/// As [`concatenate`].
pub fn dstack<F: MaFloat>(arrays: &[&MaskedArray<F>]) -> Result<MaskedArray<F>> {
    let cubes: Vec<MaskedArray<F>> = arrays.iter().map(|a| atleast_3d(a)).collect();
    let refs: Vec<&MaskedArray<F>> = cubes.iter().collect();
    concatenate(&refs, 2)
}

/// `numpy.ma.hsplit(a, sections)`.
///
/// # Errors
/// `ValueError` unless the sections divide the axis.
pub fn hsplit<F: MaFloat>(a: &MaskedArray<F>, sections: usize) -> Result<Vec<MaskedArray<F>>> {
    let ds = manipulation::hsplit(a.data(), sections)?;
    let ms = a
        .mask()
        .map(|m| manipulation::hsplit(m, sections))
        .transpose()?;
    Ok(ds
        .into_iter()
        .enumerate()
        .map(|(i, d)| a.rebuilt_pub(d.copy(), ms.as_ref().map(|m| m[i].copy())))
        .collect())
}

/// `numpy.ma.diag(v, k)`.
///
/// # Errors
/// `ValueError` unless 1-D or 2-D.
pub fn diag<F: MaFloat>(v: &MaskedArray<F>, k: isize) -> Result<MaskedArray<F>> {
    let d = crate::diag(v.data(), k)?;
    let m = v
        .mask()
        .map(|m| crate::diag(&m.map(|&b| usize::from(b)), k).map(|x| x.map(|&b| b != 0)))
        .transpose()?;
    Ok(v.rebuilt_pub(d, m))
}

/// `numpy.ma.diagflat(v, k)`.
///
/// # Errors
/// As [`diag`].
pub fn diagflat<F: MaFloat>(v: &MaskedArray<F>, k: isize) -> Result<MaskedArray<F>> {
    diag(&v.flatten(), k)
}

/// `numpy.ma.identity(n)`.
pub fn identity<F: MaFloat>(n: usize) -> MaskedArray<F> {
    MaskedArray::new(crate::identity(n), None)
        .unwrap_or_else(|_| unreachable!("no mask to mismatch"))
}

/// `numpy.ma.arange(start, stop, step)`.
///
/// # Errors
/// `ValueError` for a zero step.
pub fn arange<F: MaFloat>(start: F, stop: F, step: F) -> Result<MaskedArray<F>> {
    MaskedArray::new(crate::arange(start, stop, step)?, None)
}

/// `numpy.ma.zeros_like(a)`.
pub fn zeros_like<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    a.rebuilt_pub(
        NdArray::from_fn(a.shape(), |_| F::zero()),
        a.mask().map(NdArray::copy),
    )
}

/// `numpy.ma.ones_like(a)`.
pub fn ones_like<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    a.rebuilt_pub(
        NdArray::from_fn(a.shape(), |_| F::one()),
        a.mask().map(NdArray::copy),
    )
}

/// `numpy.ma.empty_like(a)`.
pub fn empty_like<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    zeros_like(a)
}

/// `numpy.ma.fromfunction(f, shape)`.
pub fn fromfunction<F: MaFloat>(shape: &[usize], f: impl FnMut(&[usize]) -> F) -> MaskedArray<F> {
    MaskedArray::new(NdArray::from_fn(shape, f), None)
        .unwrap_or_else(|_| unreachable!("no mask to mismatch"))
}

/// `numpy.ma.indices(dimensions)`.
pub fn indices<F: MaFloat>(dimensions: &[usize]) -> MaskedArray<F> {
    let i = crate::indices(dimensions);
    MaskedArray::new(i.map(|&v| F::from(v).unwrap_or_else(F::zero)), None)
        .unwrap_or_else(|_| unreachable!("no mask to mismatch"))
}

/// `numpy.ma.where(condition, x, y)`: `x` where the (filled with false) condition holds, else `y`; masked where the
/// chosen one is, or the condition is.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn where_<F: MaFloat>(
    condition: &MaskedArray<bool>,
    x: &MaskedArray<F>,
    y: &MaskedArray<F>,
) -> Result<MaskedArray<F>> {
    let cf = condition.filled(Some(false));
    let cm = condition.getmaskarray();
    let pick = |c: &NdArray<bool>, a: &NdArray<F>, b: &NdArray<F>| -> Result<NdArray<F>> {
        let shape = crate::broadcast_shapes(&[c.shape(), a.shape(), b.shape()])?;
        let (c, a, b) = (
            c.broadcast_to(&shape)?,
            a.broadcast_to(&shape)?,
            b.broadcast_to(&shape)?,
        );
        let ab = a.zip_with(&b, |&p, &q| (p, q))?;
        ab.zip_with(&c, |&(p, q), &t| if t { p } else { q })
    };
    let data = pick(&cf, x.data(), y.data())?;
    let xm = x.getmaskarray();
    let ym = y.getmaskarray();
    let shape = data.shape().to_vec();
    let m = {
        let (c, a, b) = (
            cf.broadcast_to(&shape)?,
            xm.broadcast_to(&shape)?,
            ym.broadcast_to(&shape)?,
        );
        let ab = a.zip_with(&b, |&p, &q| (p, q))?;
        let m = ab.zip_with(&c, |&(p, q), &t| if t { p } else { q })?;
        m.zip_with(&cm.broadcast_to(&shape)?, |&p, &q| p || q)?
    };
    MaskedArray::new(data, funcs::make_mask(&m, true))
}

// ----- sets ---------------------------------------------------------------------------------------------------------

/// `numpy.ma.unique(ar1)`: the sorted distinct values; the masked entries come last, as one.
///
/// # Errors
/// Never in practice.
pub fn unique<F: MaFloat>(ar1: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let mut values = ar1.compressed().to_vec();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    values.dedup_by(|a, b| a == b);
    let masked = ar1.is_masked();
    let n = values.len();
    if masked {
        // the masked entry keeps the data of the first masked one
        let first = ar1
            .data()
            .to_vec()
            .into_iter()
            .zip(ar1.getmaskarray().to_vec())
            .find_map(|(d, m)| m.then_some(d))
            .unwrap_or_else(|| ar1.fill_value());
        values.push(first);
    }
    let mut mask = vec![false; n];
    if masked {
        mask.push(true);
    }
    MaskedArray::new(
        NdArray::from_values(values),
        masked.then(|| NdArray::from_values(mask)),
    )
}

/// `numpy.ma.union1d(ar1, ar2)`.
///
/// # Errors
/// Never in practice.
pub fn union1d<F: MaFloat>(ar1: &MaskedArray<F>, ar2: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    unique(&concatenate(&[&ar1.ravel(), &ar2.ravel()], 0)?)
}

/// `numpy.ma.intersect1d(ar1, ar2)`: the values in both (masked counts as one value).
///
/// # Errors
/// Never in practice.
pub fn intersect1d<F: MaFloat>(
    ar1: &MaskedArray<F>,
    ar2: &MaskedArray<F>,
) -> Result<MaskedArray<F>> {
    let (a, b) = (unique(ar1)?, unique(ar2)?);
    let aux = concatenate(&[&a, &b], 0)?.sort(0, true)?;
    let (d, m) = (aux.data().to_vec(), aux.getmaskarray().to_vec());
    let mut out = Vec::new();
    let mut out_mask = Vec::new();
    for i in 1..d.len() {
        if (m[i] && m[i - 1]) || (!m[i] && !m[i - 1] && d[i] == d[i - 1]) {
            out.push(d[i - 1]);
            out_mask.push(m[i - 1]);
        }
    }
    let any = out_mask.contains(&true);
    MaskedArray::new(
        NdArray::from_values(out),
        any.then(|| NdArray::from_values(out_mask)),
    )
}

/// `numpy.ma.setxor1d(ar1, ar2)`: the values in exactly one.
///
/// # Errors
/// Never in practice.
pub fn setxor1d<F: MaFloat>(ar1: &MaskedArray<F>, ar2: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let (a, b) = (unique(ar1)?, unique(ar2)?);
    let aux = concatenate(&[&a, &b], 0)?;
    if aux.size() == 0 {
        return Ok(aux);
    }
    let aux = aux.sort(0, true)?;
    let auxf = aux.filled(None).to_vec();
    let n = auxf.len();
    let mut flag = vec![true];
    flag.extend((1..n).map(|i| auxf[i] != auxf[i - 1]));
    flag.push(true);
    let keep: Vec<bool> = (0..n).map(|i| flag[i + 1] == flag[i]).collect();
    let (d, m) = (aux.data().to_vec(), aux.getmaskarray().to_vec());
    let out: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    let mask: Vec<bool> = out.iter().map(|&i| m[i]).collect();
    let any = mask.contains(&true);
    MaskedArray::new(
        NdArray::from_values(out.iter().map(|&i| d[i]).collect()),
        (any || ar1.mask().is_some() || ar2.mask().is_some()).then(|| NdArray::from_values(mask)),
    )
}

/// `numpy.ma.in1d(ar1, ar2, invert)`: whether each entry of `ar1` is in `ar2` (masked matches masked).
///
/// # Errors
/// Never in practice.
pub fn in1d<F: MaFloat>(
    ar1: &MaskedArray<F>,
    ar2: &MaskedArray<F>,
    invert: bool,
) -> Result<MaskedArray<bool>> {
    let (d2, m2) = (ar2.data().to_vec(), ar2.getmaskarray().to_vec());
    let (d1, m1) = (ar1.data().to_vec(), ar1.getmaskarray().to_vec());
    let hit: Vec<bool> = d1
        .iter()
        .zip(&m1)
        .map(|(&v, &masked)| {
            let found = d2
                .iter()
                .zip(&m2)
                .any(|(&w, &mw)| if masked { mw } else { !mw && v == w });
            found != invert
        })
        .collect();
    MaskedArray::new(NdArray::from_values(hit), ar1.mask().map(NdArray::copy))
}

/// `numpy.ma.isin(element, test_elements, invert)`: like [`in1d`], in the shape of `element`.
///
/// # Errors
/// Never in practice.
pub fn isin<F: MaFloat>(
    element: &MaskedArray<F>,
    test_elements: &MaskedArray<F>,
    invert: bool,
) -> Result<MaskedArray<bool>> {
    let flat = in1d(&element.ravel(), test_elements, invert)?;
    let shape: Vec<isize> = element.shape().iter().map(|&n| n as isize).collect();
    flat.reshape(&shape)
}

/// `numpy.ma.setdiff1d(ar1, ar2)`: the distinct values of `ar1` not in `ar2`.
///
/// # Errors
/// Never in practice.
pub fn setdiff1d<F: MaFloat>(ar1: &MaskedArray<F>, ar2: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let a = unique(ar1)?;
    let b = unique(ar2)?;
    let keep = in1d(&a, &b, true)?;
    let flags = keep.data().to_vec();
    let (d, m) = (a.data().to_vec(), a.getmaskarray().to_vec());
    let idx: Vec<usize> = (0..d.len()).filter(|&i| flags[i]).collect();
    let mask: Vec<bool> = idx.iter().map(|&i| m[i]).collect();
    let any = mask.contains(&true);
    MaskedArray::new(
        NdArray::from_values(idx.iter().map(|&i| d[i]).collect()),
        (any || ar1.mask().is_some() || ar2.mask().is_some()).then(|| NdArray::from_values(mask)),
    )
}

// ----- comparisons of whole arrays ------------------------------------------------------------------------------

/// `numpy.ma.allequal(a, b, fill_value)`: whether the unmasked entries agree (masked ones count as `fill_value`).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn allequal<F: MaFloat>(
    a: &MaskedArray<F>,
    b: &MaskedArray<F>,
    fill_value: bool,
) -> Result<bool> {
    let m = funcs::mask_or(a.mask(), b.mask(), true)?;
    let eq = a.data().zip_with(b.data(), |&x, &y| x == y)?;
    match m {
        None => Ok(eq.to_vec().iter().all(|&v| v)),
        Some(m) if fill_value => {
            let filled = eq.zip_with(&m, |&e, &masked| masked || e)?;
            Ok(filled.to_vec().iter().all(|&v| v))
        }
        Some(_) => Ok(false),
    }
}

/// `numpy.ma.allclose(a, b, masked_equal, rtol, atol)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn allclose<F: MaFloat>(
    a: &MaskedArray<F>,
    b: &MaskedArray<F>,
    masked_equal: bool,
    rtol: F,
    atol: F,
) -> Result<bool> {
    let m = funcs::mask_or(a.mask(), b.mask(), false)?;
    let shape = crate::broadcast_shapes(&[a.shape(), b.shape()])?;
    let (xa, xb) = (
        a.data().broadcast_to(&shape)?,
        b.data().broadcast_to(&shape)?,
    );
    let mask = match &m {
        Some(m) => m.broadcast_to(&shape)?,
        None => NdArray::from_fn(&shape, |_| false),
    };
    let (x, y, masked) = (xa.to_vec(), xb.to_vec(), mask.to_vec());
    for i in 0..x.len() {
        if masked[i] {
            if !masked_equal {
                return Ok(false);
            }
            continue;
        }
        let (u, v) = (x[i], y[i]);
        if u.is_infinite() || v.is_infinite() {
            if u != v {
                return Ok(false);
            }
        } else if (u - v).abs() > atol + rtol * v.abs() || u.is_nan() || v.is_nan() {
            return Ok(false);
        }
    }
    Ok(true)
}

// ----- products and statistics ----------------------------------------------------------------------------------

/// `numpy.ma.inner(a, b)`: masked entries count as zero.
///
/// # Errors
/// `ValueError` if the last axes differ.
pub fn inner<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let r = crate::inner(&a.filled(Some(F::zero())), &b.filled(Some(F::zero())))?;
    MaskedArray::new(r, None)
}

/// `numpy.ma.innerproduct(a, b)`.
///
/// # Errors
/// As [`inner`].
pub fn innerproduct<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    inner(a, b)
}

/// `numpy.ma.outer(a, b)`: masked where either factor is.
///
/// # Errors
/// Never in practice.
pub fn outer<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let fa = a.filled(Some(F::zero())).ravel();
    let fb = b.filled(Some(F::zero())).ravel();
    let d = crate::outer(&fa, &fb)?;
    if a.mask().is_none() && b.mask().is_none() {
        return MaskedArray::new(d, None);
    }
    let ma = a.getmaskarray().ravel();
    let mb = b.getmaskarray().ravel();
    let (va, vb) = (ma.to_vec(), mb.to_vec());
    let m = NdArray::from_fn(&[va.len(), vb.len()], |ix| va[ix[0]] || vb[ix[1]]);
    MaskedArray::new(d, funcs::make_mask(&m, true))
}

/// `numpy.ma.outerproduct(a, b)`.
///
/// # Errors
/// As [`outer`].
pub fn outerproduct<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    outer(a, b)
}

/// `numpy.ma.convolve(a, v, mode, propagate_mask)`.
///
/// # Errors
/// `ValueError` unless both are 1-D and non-empty.
pub fn convolve<F: MaFloat>(
    a: &MaskedArray<F>,
    v: &MaskedArray<F>,
    mode: ConvolveMode,
    propagate_mask: bool,
) -> Result<MaskedArray<F>> {
    conv_or_corr(a, v, mode, propagate_mask, false)
}

/// `numpy.ma.correlate(a, v, mode, propagate_mask)`.
///
/// # Errors
/// `ValueError` unless both are 1-D and non-empty.
pub fn correlate<F: MaFloat>(
    a: &MaskedArray<F>,
    v: &MaskedArray<F>,
    mode: ConvolveMode,
    propagate_mask: bool,
) -> Result<MaskedArray<F>> {
    conv_or_corr(a, v, mode, propagate_mask, true)
}

fn conv_or_corr<F: MaFloat>(
    a: &MaskedArray<F>,
    v: &MaskedArray<F>,
    mode: ConvolveMode,
    propagate_mask: bool,
    correlation: bool,
) -> Result<MaskedArray<F>> {
    if a.size() == 0 || v.size() == 0 {
        return Err(NumError::value("Array arguments cannot be empty"));
    }
    let run = |x: &NdArray<F>, y: &NdArray<F>| -> Result<NdArray<F>> {
        if correlation {
            let rev: Vec<F> = y.to_vec().into_iter().rev().collect();
            crate::convolve(x, &NdArray::from_vec(rev, y.shape())?, mode)
        } else {
            crate::convolve(x, y, mode)
        }
    };
    let as_f =
        |m: &NdArray<bool>, flip: bool| m.map(|&b| if b != flip { F::one() } else { F::zero() });
    let ones = |shape: &[usize]| NdArray::from_fn(shape, |_| F::one());
    let (ma, mv) = (a.getmaskarray(), v.getmaskarray());
    let (data, mask) = if propagate_mask {
        // contributed to by an invalid item of either input
        let by_a = run(&as_f(&ma, false), &ones(v.shape()))?;
        let by_v = run(&ones(a.shape()), &as_f(&mv, false))?;
        (
            run(a.data(), v.data())?,
            by_a.zip_with(&by_v, |&p, &q| p != F::zero() || q != F::zero())?,
        )
    } else {
        // not contributed to by any pair of valid items
        let live = run(&as_f(&ma, true), &as_f(&mv, true))?;
        (
            run(&a.filled(Some(F::zero())), &v.filled(Some(F::zero())))?,
            live.map(|&l| l == F::zero()),
        )
    };
    MaskedArray::new(data, Some(mask))
}

/// `numpy.ma.vander(x, n)`: rows of masked entries are zero.
///
/// # Errors
/// `ValueError` unless 1-D.
pub fn vander<F: MaFloat>(x: &MaskedArray<F>, n: Option<usize>) -> Result<NdArray<F>> {
    let v = crate::vander(x.data(), n, false)?;
    let cols = v.shape()[1];
    let m = x.getmaskarray().to_vec();
    let data = v.to_vec();
    let out: Vec<F> = data
        .iter()
        .enumerate()
        .map(|(k, &val)| if m[k / cols] { F::zero() } else { val })
        .collect();
    NdArray::from_vec(out, v.shape())
}

/// `numpy.ma.diff(a, n, axis)`: differences, masked where either operand is.
///
/// # Errors
/// `ValueError` for a 0-d array.
pub fn diff<F: MaFloat>(a: &MaskedArray<F>, n: usize, axis: isize) -> Result<MaskedArray<F>> {
    if a.ndim() == 0 {
        return Err(NumError::value(
            "diff requires input that is at least one dimensional",
        ));
    }
    let mut cur = a.copy();
    for _ in 0..n {
        let ax = normalize_axis_public(axis, cur.ndim())?;
        let len = cur.shape()[ax];
        if len == 0 {
            break;
        }
        let hi: Vec<isize> = (1..len as isize).collect();
        let lo: Vec<isize> = (0..len as isize - 1).collect();
        let (upper, lower) = (
            cur.take(&hi, Some(ax as isize))?,
            cur.take(&lo, Some(ax as isize))?,
        );
        // np.diff subtracts with the ufunc, which computes the data under the mask too
        let data = upper.data().zip_with(lower.data(), |&x, &y| x - y)?;
        cur = MaskedArray::new(data, funcs::mask_or(upper.mask(), lower.mask(), false)?)?;
    }
    Ok(cur)
}

/// `numpy.ma.cov(x, rowvar, bias, ddof)`: covariance with masked entries left out pair by pair.
///
/// # Errors
/// `ValueError` unless at most 2-D.
pub fn cov<F: MaFloat>(
    x: &MaskedArray<F>,
    rowvar: bool,
    bias: bool,
    ddof: Option<usize>,
) -> Result<MaskedArray<F>> {
    let ddof = ddof.unwrap_or(usize::from(!bias));
    let x2 = if x.ndim() == 2 {
        x.copy()
    } else {
        x.reshape(&[1, -1])?
    };
    let rowvar = rowvar || x2.shape()[0] == 1;
    let work = if rowvar { x2.copy() } else { x2.t() };
    let (rows, cols) = (work.shape()[0], work.shape()[1]);
    let mask = work.getmaskarray().to_vec();
    let data = work.data().to_vec();
    let mut anom = vec![F::zero(); rows * cols];
    for i in 0..rows {
        let lane = MaskedArray::new(
            NdArray::from_values(data[i * cols..(i + 1) * cols].to_vec()),
            Some(NdArray::from_values(
                mask[i * cols..(i + 1) * cols].to_vec(),
            )),
        )?;
        let mean = lane.mean(None)?;
        let mu = mean.data().to_vec()[0];
        for j in 0..cols {
            anom[i * cols + j] = if mask[i * cols + j] {
                F::zero()
            } else {
                data[i * cols + j] - mu
            };
        }
    }
    let notmask: Vec<F> = mask
        .iter()
        .map(|&b| if b { F::zero() } else { F::one() })
        .collect();
    let mut out = vec![F::zero(); rows * rows];
    let mut omask = vec![false; rows * rows];
    for i in 0..rows {
        for j in 0..rows {
            let fact: f64 = (0..cols)
                .map(|k| {
                    (notmask[i * cols + k] * notmask[j * cols + k])
                        .to_f64()
                        .unwrap_or(0.0)
                })
                .sum::<f64>()
                - ddof as f64;
            let dot = (0..cols).fold(F::zero(), |s, k| {
                s + anom[i * cols + k] * anom[j * cols + k]
            });
            out[i * rows + j] = dot / F::from(fact).unwrap_or_else(F::one);
            omask[i * rows + j] = fact <= 0.0;
        }
    }
    let res = MaskedArray::new(
        NdArray::from_vec(out, &[rows, rows])?,
        Some(NdArray::from_vec(omask, &[rows, rows])?),
    )?;
    res.squeeze(None)
}

/// `numpy.ma.corrcoef(x, rowvar)`.
///
/// # Errors
/// As [`cov`].
pub fn corrcoef<F: MaFloat>(x: &MaskedArray<F>, rowvar: bool) -> Result<MaskedArray<F>> {
    let c = cov(x, rowvar, false, None)?;
    if c.ndim() < 2 {
        return Ok(c);
    }
    let n = c.shape()[0];
    let std: Vec<F> = (0..n)
        .map(|i| c.data().to_vec()[i * n + i].sqrt())
        .collect();
    let (d, m) = (c.data().to_vec(), c.getmaskarray().to_vec());
    let out: Vec<F> = (0..n * n)
        .map(|k| d[k] / (std[k / n] * std[k % n]))
        .collect();
    MaskedArray::new(
        NdArray::from_vec(out, &[n, n])?,
        Some(NdArray::from_vec(m, &[n, n])?),
    )
}

/// `numpy.ma.polyfit(x, y, deg)`: the fit to the entries unmasked in both.
///
/// # Errors
/// As `numpy.polyfit`.
pub fn polyfit(
    x: &MaskedArray<f64>,
    y: &MaskedArray<f64>,
    deg: usize,
) -> Result<crate::poly::PolyFit> {
    let m = funcs::mask_or(x.mask(), y.mask(), true)?;
    let (xd, yd) = (x.data().to_vec(), y.data().to_vec());
    let keep: Vec<bool> = match &m {
        Some(m) => m.to_vec().into_iter().map(|b| !b).collect(),
        None => vec![true; xd.len()],
    };
    let xs: Vec<f64> = xd
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(&v, _)| v)
        .collect();
    let ys: Vec<f64> = yd
        .iter()
        .zip(&keep)
        .filter(|(_, k)| **k)
        .map(|(&v, _)| v)
        .collect();
    crate::polyfit(
        &NdArray::from_values(xs),
        &NdArray::from_values(ys),
        deg,
        None,
        None,
        None,
    )
}

/// `numpy.ma.unwrap(p)`: phase unwrapping of the unmasked entries (masked ones keep their place).
///
/// # Errors
/// As `numpy.unwrap`.
pub fn unwrap(p: &MaskedArray<f64>) -> Result<MaskedArray<f64>> {
    let r = crate::unwrap(&p.filled(Some(0.0)), None, -1, std::f64::consts::TAU)?;
    MaskedArray::new(r, p.mask().map(NdArray::copy))
}

/// `numpy.ma.apply_along_axis(func1d, axis, arr)`: `func1d` on every 1-D lane (as a masked array).
///
/// # Errors
/// `AxisError` if out of range.
pub fn apply_along_axis<F: MaFloat>(
    func1d: impl Fn(&MaskedArray<F>) -> MaskedArray<F>,
    axis: isize,
    arr: &MaskedArray<F>,
) -> Result<MaskedArray<F>> {
    let ax = normalize_axis_public(axis, arr.ndim())?;
    let last = [-1_isize];
    let d = arr.data().moveaxis(&[ax as isize], &last)?;
    let m = arr.getmaskarray().moveaxis(&[ax as isize], &last)?;
    let n = arr.shape()[ax];
    let (dv, mv) = (d.to_vec(), m.to_vec());
    let mut out_d = Vec::new();
    let mut out_m = Vec::new();
    let mut out_len = 1;
    let lanes = dv.len().checked_div(n).unwrap_or(0);
    for l in 0..lanes {
        let lane = MaskedArray::new(
            NdArray::from_values(dv[l * n..(l + 1) * n].to_vec()),
            Some(NdArray::from_values(mv[l * n..(l + 1) * n].to_vec())),
        )?;
        let r = func1d(&lane);
        out_len = r.size();
        out_d.extend(r.data().to_vec());
        out_m.extend(r.getmaskarray().to_vec());
    }
    let mut shape: Vec<usize> = arr.shape().to_vec();
    shape.remove(ax);
    if out_len != 1 || arr.ndim() == 1 && false {
        shape.insert(ax, out_len);
    }
    let any = out_m.contains(&true);
    MaskedArray::new(
        NdArray::from_vec(out_d, &shape)?,
        any.then(|| NdArray::from_vec(out_m, &shape)).transpose()?,
    )
}

/// `numpy.ma.apply_over_axes(func, a, axes)`: apply along each axis in turn, keeping the dimensions.
///
/// # Errors
/// `AxisError` if out of range; `ValueError` if the result cannot be put back in shape.
pub fn apply_over_axes<F: MaFloat>(
    func: impl Fn(&MaskedArray<F>, isize) -> Result<MaskedArray<F>>,
    a: &MaskedArray<F>,
    axes: &[isize],
) -> Result<MaskedArray<F>> {
    let mut val = a.copy();
    for &axis in axes {
        let nd = isize::try_from(val.ndim()).unwrap_or(0);
        let axis = if axis < 0 { axis + nd } else { axis };
        let res = func(&val, axis)?;
        val = if res.ndim() == val.ndim() {
            res
        } else if res.ndim() + 1 == val.ndim() {
            expand_dims(&res, axis)?
        } else {
            return Err(NumError::value(
                "function is not returning an array of the correct shape",
            ));
        };
    }
    Ok(val)
}

/// `numpy.ma.compress_nd(x, axis)`: drop the slices along each axis that hold a masked entry.
///
/// # Errors
/// `AxisError` if an axis is out of range.
pub fn compress_nd<F: MaFloat>(x: &MaskedArray<F>, axis: Option<&[isize]>) -> Result<NdArray<F>> {
    let Some(mask) = x.mask() else {
        return Ok(x.data().copy());
    };
    if !mask.to_vec().contains(&true) {
        return Ok(x.data().copy());
    }
    if mask.to_vec().iter().all(|&b| b) {
        return Ok(NdArray::from_values(Vec::new()));
    }
    let axes: Vec<usize> = match axis {
        None => (0..x.ndim()).collect(),
        Some(a) => a
            .iter()
            .map(|&ax| normalize_axis_public(ax, x.ndim()))
            .collect::<Result<_>>()?,
    };
    let mut data = x.data().copy();
    for ax in axes {
        let others: Vec<isize> = (0..x.ndim())
            .filter(|&k| k != ax)
            .map(|k| k as isize)
            .collect();
        let any = if others.is_empty() {
            mask.copy()
        } else {
            let swapped = mask.moveaxis(&[ax as isize], &[0])?;
            let flat = swapped.reshape(&[mask.shape()[ax] as isize, -1])?;
            flat.any(Some(1))?
        };
        let keep: Vec<bool> = any.to_vec().into_iter().map(|b| !b).collect();
        data = data.compress(&keep, Some(ax as isize))?;
    }
    Ok(data)
}

/// The coordinates of the first and of the last unmasked entry of each lane, one array per dimension.
pub type Edges = (Vec<NdArray<usize>>, Vec<NdArray<usize>>);

/// `numpy.ma.notmasked_edges(a, axis)` along an axis: for the first and then the last unmasked entry of every lane that
/// has one, its coordinates (one array per dimension).
///
/// # Errors
/// `AxisError` if out of range.
pub fn notmasked_edges<F: MaFloat>(a: &MaskedArray<F>, axis: isize) -> Result<Edges> {
    let ax = normalize_axis_public(axis, a.ndim())?;
    let m = a.getmaskarray();
    let n = a.shape()[ax];
    let moved = m.moveaxis(&[ax as isize], &[-1])?;
    let flags = moved.to_vec();
    let others: Vec<usize> = (0..a.ndim()).filter(|&k| k != ax).collect();
    let lane_shape: Vec<usize> = others.iter().map(|&k| a.shape()[k]).collect();
    let lanes = flags.len().checked_div(n).unwrap_or(0);
    let coords = |lane: usize| -> Vec<usize> {
        let mut rest = lane;
        let mut c = vec![0; lane_shape.len()];
        for k in (0..lane_shape.len()).rev() {
            c[k] = rest % lane_shape[k].max(1);
            rest /= lane_shape[k].max(1);
        }
        c
    };
    let build = |last: bool| -> Result<Vec<NdArray<usize>>> {
        let mut cols: Vec<Vec<usize>> = vec![Vec::new(); a.ndim()];
        for lane in 0..lanes {
            let w = &flags[lane * n..(lane + 1) * n];
            let at = if last {
                w.iter().rposition(|&b| !b)
            } else {
                w.iter().position(|&b| !b)
            };
            let Some(at) = at else { continue };
            let c = coords(lane);
            for (slot, dim) in others.iter().enumerate() {
                cols[*dim].push(c[slot]);
            }
            cols[ax].push(at);
        }
        Ok(cols.into_iter().map(NdArray::from_values).collect())
    };
    Ok((build(false)?, build(true)?))
}

/// `numpy.ma.notmasked_contiguous(a, axis)` for a 2-D array: for each lane across `axis`, the runs of unmasked entries as
/// inclusive `(start, stop)`.
///
/// # Errors
/// `ValueError` unless 1-D or 2-D.
pub fn notmasked_contiguous<F: MaFloat>(
    a: &MaskedArray<F>,
    axis: isize,
) -> Result<Vec<Vec<(usize, usize)>>> {
    if a.ndim() > 2 {
        return Err(NumError::value("Currently limited to at most 2D array."));
    }
    if a.ndim() == 1 {
        return Ok(vec![super::flatnotmasked_contiguous(a)]);
    }
    let ax = normalize_axis_public(axis, 2)?;
    let other = (ax + 1) % 2;
    let mut out = Vec::new();
    for i in 0..a.shape()[other] {
        let idx = [i as isize];
        let lane = a.take(&idx, Some(other as isize))?.ravel();
        out.push(super::flatnotmasked_contiguous(&lane));
    }
    Ok(out)
}

/// `numpy.ma.ndenumerate(a, compressed)`: `(index, value)` of the unmasked entries (all of them if not `compressed`,
/// masked ones as `None`).
pub fn ndenumerate<F: MaFloat>(
    a: &MaskedArray<F>,
    compressed: bool,
) -> Vec<(Vec<usize>, Option<F>)> {
    let shape = a.shape().to_vec();
    let values = a.tolist();
    let mut out = Vec::new();
    for (flat, v) in values.into_iter().enumerate() {
        if compressed && v.is_none() {
            continue;
        }
        let mut idx = vec![0; shape.len()];
        let mut rest = flat;
        for k in (0..shape.len()).rev() {
            idx[k] = rest % shape[k].max(1);
            rest /= shape[k].max(1);
        }
        out.push((idx, v));
    }
    out
}

/// `numpy.ma.mr_[...]`: concatenate 1-D masked arrays.
///
/// # Errors
/// As [`concatenate`].
pub fn mr_<F: MaFloat>(parts: &[&MaskedArray<F>]) -> Result<MaskedArray<F>> {
    concatenate(parts, 0)
}

/// `numpy.ma.choose(indices, choices)`: `choices[indices[i]][i]`; masked where the index or the chosen entry is.
///
/// # Errors
/// `ValueError` if shapes differ; `IndexError` for an index out of range.
pub fn choose<F: MaFloat>(
    indices: &MaskedArray<i64>,
    choices: &[&MaskedArray<F>],
) -> Result<MaskedArray<F>> {
    let idx = indices.filled(Some(0)).to_vec();
    let im = indices.getmaskarray().to_vec();
    let n = idx.len();
    let data: Vec<Vec<F>> = choices.iter().map(|c| c.filled(None).to_vec()).collect();
    let masks: Vec<Vec<bool>> = choices.iter().map(|c| c.getmaskarray().to_vec()).collect();
    let mut out = Vec::with_capacity(n);
    let mut mask = Vec::with_capacity(n);
    for i in 0..n {
        let k = usize::try_from(idx[i])
            .ok()
            .filter(|&k| k < choices.len())
            .ok_or_else(|| NumError::value("invalid entry in choice array"))?;
        out.push(data[k][i]);
        mask.push(masks[k][i] || im[i]);
    }
    let any = mask.contains(&true);
    MaskedArray::new(
        NdArray::from_vec(out, indices.shape())?,
        any.then(|| NdArray::from_vec(mask, indices.shape()))
            .transpose()?,
    )
}

// ----- operators -----------------------------------------------------------------------------------------------------

macro_rules! operator {
    ($($tr:ident, $method:ident, $f:ident;)*) => {$(
        impl<F: MaFloat> $tr<&MaskedArray<F>> for &MaskedArray<F> {
            type Output = Result<MaskedArray<F>>;

            fn $method(self, rhs: &MaskedArray<F>) -> Self::Output {
                funcs::$f(self, rhs)
            }
        }

        impl<F: MaFloat> $tr<F> for &MaskedArray<F> {
            type Output = Result<MaskedArray<F>>;

            fn $method(self, rhs: F) -> Self::Output {
                let scalar = MaskedArray::new(NdArray::from_vec(vec![rhs], &[])?, None)?;
                funcs::$f(self, &scalar)
            }
        }
    )*};
}

operator! {
    Add, add, add;
    Sub, sub, subtract;
    Mul, mul, multiply;
    Div, div, divide;
}

/// `a % b` as the ufunc: the remainder of the data (Python's sign rule), masked where either is and where `b` is nearly
/// zero, where the data is one.
fn rem_ufunc<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let tiny = F::min_positive_value();
    let raw = a.data().zip_with(b.data(), |&x, &y| float_divmod(x, y).1)?;
    let domain = a
        .data()
        .zip_with(b.data(), |&x, &y| x.abs() * tiny >= y.abs())?;
    let mut m = domain.clone();
    for src in [a.mask(), b.mask()].into_iter().flatten() {
        m = m.zip_with(src, |&p, &q| p || q)?;
    }
    let data = raw.zip_with(&domain, |&r, &bad| if bad { F::one() } else { r })?;
    Ok(a.rebuilt_pub(data, Some(m)))
}

impl<F: MaFloat> Rem<&MaskedArray<F>> for &MaskedArray<F> {
    type Output = Result<MaskedArray<F>>;

    fn rem(self, rhs: &MaskedArray<F>) -> Self::Output {
        rem_ufunc(self, rhs)
    }
}

impl<F: MaFloat> Rem<F> for &MaskedArray<F> {
    type Output = Result<MaskedArray<F>>;

    fn rem(self, rhs: F) -> Self::Output {
        rem_ufunc(
            self,
            &MaskedArray::new(NdArray::from_vec(vec![rhs], &[])?, None)?,
        )
    }
}

macro_rules! scalar_rem_left {
    ($($t:ty),*) => {$(
        impl Rem<&MaskedArray<$t>> for $t {
            type Output = Result<MaskedArray<$t>>;

            fn rem(self, rhs: &MaskedArray<$t>) -> Self::Output {
                rem_ufunc(&MaskedArray::new(NdArray::from_vec(vec![self], &[])?, None)?, rhs)
            }
        }
    )*};
}

scalar_rem_left!(f64, f32);

impl<F: MaFloat> Neg for &MaskedArray<F> {
    type Output = Result<MaskedArray<F>>;

    fn neg(self) -> Self::Output {
        // the operator is the ufunc: the data under the mask is negated too
        Ok(self.rebuilt_pub(self.data().map(|&v| -v), self.mask().map(NdArray::copy)))
    }
}

impl<F: MaFloat> MaskedArray<F> {
    /// `a ** b` (`numpy.ma.power`): masked where the power is not finite, which then holds the fill value.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn pow(&self, other: &Self) -> Result<Self> {
        let m = funcs::mask_or(self.mask(), other.mask(), true)?;
        let power = self.data().zip_with(other.data(), |&x, &y| x.powf(y))?;
        let result = match &m {
            None => power,
            Some(mask) => {
                let fa = self.data().broadcast_to(power.shape())?;
                let mb = mask.broadcast_to(power.shape())?;
                power
                    .zip_with(&fa, |&p, &f| (p, f))?
                    .zip_with(&mb, |&(p, f), &masked| if masked { f } else { p })?
            }
        };
        let invalid = result.map(|v| !v.is_finite());
        let any_invalid = invalid.to_vec().contains(&true);
        let mask = match m {
            Some(mask) => {
                let mask = mask.broadcast_to(result.shape())?.copy();
                Some(mask.zip_with(&invalid, |&p, &q| p || q)?)
            }
            None => any_invalid.then(|| invalid.copy()),
        };
        let fill = self.fill_value();
        let data = result.zip_with(&invalid, |&r, &bad| if bad { fill } else { r })?;
        Ok(self.rebuilt_pub(data, mask))
    }

    /// `a.item()`: the one element's data.
    ///
    /// # Errors
    /// `ValueError` unless the array has one element.
    pub fn item(&self) -> Result<F> {
        if self.size() != 1 {
            return Err(NumError::value(
                "can only convert an array of size 1 to a Python scalar",
            ));
        }
        Ok(self.data().to_vec()[0])
    }

    /// `a.fill(value)`: every entry of the data takes the value; the mask stays.
    pub fn fill(&mut self, value: F) {
        self.data = NdArray::from_fn(self.data.shape(), |_| value);
    }

    /// `a.real`.
    pub fn real(&self) -> Self {
        self.copy()
    }

    /// `a.imag`: zeros for a real array.
    pub fn imag(&self) -> Self {
        zeros_like(self)
    }

    /// `a.conj()` / `a.conjugate()`.
    pub fn conj(&self) -> Self {
        self.copy()
    }

    /// `a.nbytes`.
    pub fn nbytes(&self) -> usize {
        self.size() * std::mem::size_of::<F>()
    }

    /// `a.itemsize`.
    pub fn itemsize(&self) -> usize {
        std::mem::size_of::<F>()
    }

    /// `a.flat`: the values in C order, `None` for masked ones.
    pub fn flat(&self) -> Vec<Option<F>> {
        self.tolist()
    }

    /// `a.get_fill_value()`.
    pub fn get_fill_value(&self) -> F {
        self.fill_value()
    }

    /// `a.iscontiguous()`.
    pub fn iscontiguous(&self) -> bool {
        self.data().is_c_contiguous()
    }

    /// `a.searchsorted(v)` on the filled data.
    ///
    /// # Errors
    /// `ValueError` unless 1-D.
    pub fn searchsorted(&self, v: &NdArray<F>, right: bool) -> Result<NdArray<usize>> {
        self.filled(None).searchsorted(v, right)
    }

    /// `a.trace(offset)`.
    ///
    /// # Errors
    /// `ValueError` unless at least 2-D.
    pub fn trace(&self, offset: isize) -> Result<F> {
        trace(self, offset)
    }

    /// `a.diagonal(offset)`.
    ///
    /// # Errors
    /// `ValueError` unless at least 2-D.
    pub fn diagonal(&self, offset: isize) -> Result<Self> {
        diagonal(self, offset)
    }

    /// `a.compress(condition, axis)`.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn compress(&self, condition: &[bool], axis: Option<isize>) -> Result<Self> {
        compress(condition, self, axis)
    }

    /// `a.clip(min, max)`.
    pub fn clip(&self, min: F, max: F) -> Self {
        clip(self, min, max)
    }

    /// `a.nonzero()`.
    ///
    /// # Errors
    /// `ValueError` for a 0-d array.
    pub fn nonzero(&self) -> Result<Vec<NdArray<usize>>> {
        nonzero(self)
    }

    /// `a.resize(shape)`: always an error, as in NumPy, whose masked array does not own its data; use [`resize`].
    ///
    /// # Errors
    /// Always `ValueError`: "A masked array does not own its data and therefore cannot be resized.\nUse the
    /// numpy.ma.resize function instead."
    pub fn resize(&self, _shape: &[usize]) -> Result<Self> {
        Err(NumError::value(
            "A masked array does not own its data and therefore cannot be resized.\nUse the numpy.ma.resize function instead.",
        ))
    }

    /// `a.product(axis)`.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn product(&self, axis: Option<isize>) -> Result<Self> {
        self.prod(axis)
    }

    /// `a.astype::<U>()`: the data converted, the mask kept.
    ///
    /// # Errors
    /// `ValueError` if a value does not convert.
    pub fn astype<U: MaFloat>(&self) -> Result<MaskedArray<U>> {
        let d = self.data().astype::<U>()?;
        MaskedArray::new(d, self.mask().map(NdArray::copy))
    }

    /// `a.round(decimals)`.
    pub fn round(&self, decimals: i32) -> Self {
        round(self, decimals)
    }

    /// `numpy.ma.minimum_fill_value` of this array.
    pub fn minimum_fill(&self) -> F {
        minimum_fill_value()
    }

    /// `numpy.ma.maximum_fill_value` of this array.
    pub fn maximum_fill(&self) -> F {
        maximum_fill_value()
    }
}

macro_rules! compare_op {
    ($($(#[$doc:meta])* $name:ident => $f:expr, $on_mask:expr;)*) => {
        impl<F: MaFloat> MaskedArray<F> {$(
            $(#[$doc])*
            ///
            /// # Errors
            /// `ValueError` if the shapes do not broadcast.
            pub fn $name(&self, other: &Self) -> Result<MaskedArray<bool>> {
                let check = self.data().zip_with(other.data(), |&x, &y| $f(x, y))?;
                let mask = funcs::mask_or(self.mask(), other.mask(), false)?;
                let Some(m) = mask else { return MaskedArray::new(check, None) };
                let (sm, om) = (self.getmaskarray(), other.getmaskarray());
                let on_mask: Option<fn(bool, bool) -> bool> = $on_mask;
                let data = match on_mask {
                    Some(g) => {
                        let masks = sm.zip_with(&om, |&p, &q| g(p, q))?;
                        let shape = check.shape().to_vec();
                        check
                            .zip_with(&m.broadcast_to(&shape)?, |&c, &masked| (c, masked))?
                            .zip_with(&masks.broadcast_to(&shape)?, |&(c, masked), &x| if masked { x } else { c })?
                    }
                    None => check,
                };
                MaskedArray::new(data, Some(m))
            }
        )*}
    };
}

compare_op! {
    /// `a == b` (`__eq__`): masked entries are equal if both are masked, unequal if one is.
    cmp_eq => |x: F, y: F| x == y, Some(|p, q| p == q);
    /// `a != b` (`__ne__`).
    cmp_ne => |x: F, y: F| x != y, Some(|p, q| p != q);
    /// `a < b` (`__lt__`): the data is compared under the mask too.
    cmp_lt => |x: F, y: F| x < y, None;
    /// `a <= b` (`__le__`).
    cmp_le => |x: F, y: F| x <= y, None;
    /// `a > b` (`__gt__`).
    cmp_gt => |x: F, y: F| x > y, None;
    /// `a >= b` (`__ge__`).
    cmp_ge => |x: F, y: F| x >= y, None;
}

impl<F: MaFloat> PartialEq for MaskedArray<F> {
    fn eq(&self, other: &Self) -> bool {
        self.shape() == other.shape() && self.tolist() == other.tolist()
    }
}

impl<F: MaFloat> MaskedArray<F> {
    /// The array rebuilt around other data and mask, keeping the fill value and hardness.
    pub(crate) fn rebuilt_pub(&self, data: NdArray<F>, mask: Option<NdArray<bool>>) -> Self {
        self.rebuilt(data, mask)
    }
}

// ----- the rest of the methods and dunders -------------------------------------------------------------------------------

/// `numpy.ma.angle(z, deg)`: the argument of a real array, `0` or `pi` (or degrees).
pub fn angle<F: MaFloat>(z: &MaskedArray<F>, deg: bool) -> MaskedArray<F> {
    let pi = F::from(std::f64::consts::PI).unwrap_or_else(F::one);
    let full = F::from(180.0).unwrap_or_else(F::one);
    let data = z.data().map(|&v| {
        let a = if v < F::zero() { pi } else { F::zero() };
        if deg { a * full / pi } else { a }
    });
    let data = match z.mask() {
        None => data,
        Some(m) => data
            .zip_with(z.data(), |&r, &d| (r, d))
            .and_then(|rd| rd.zip_with(m, |&(r, d), &masked| if masked { d } else { r }))
            .unwrap_or_else(|_| z.data().copy()),
    };
    z.rebuilt_pub(data, z.mask().map(NdArray::copy))
}

/// `numpy.ma.assert_array_equal(x, y)`: the unmasked entries must agree and the masks match.
///
/// # Errors
/// `AssertionError` if they differ.
pub fn assert_array_equal<F: MaFloat>(x: &MaskedArray<F>, y: &MaskedArray<F>) -> Result<()> {
    if x.shape() != y.shape() || x.tolist() != y.tolist() {
        return Err(NumError::new(
            crate::error::ErrorKind::Assertion,
            "Arrays are not equal",
        ));
    }
    Ok(())
}

/// `numpy.ma.frombuffer(buffer, count, offset)`: floats read from bytes, nothing masked.
///
/// # Errors
/// As `numpy.frombuffer`.
pub fn frombuffer(buffer: &[u8], count: Option<usize>, offset: usize) -> Result<MaskedArray<f64>> {
    MaskedArray::new(crate::frombuffer::<f64>(buffer, count, offset)?, None)
}

/// Python's `divmod` of two floats, as `npy_divmod` computes it.
fn float_divmod<F: MaFloat>(a: F, b: F) -> (F, F) {
    if b == F::zero() {
        return (a / b, F::nan());
    }
    let mut m = a % b;
    let mut d = (a - m) / b;
    if m != F::zero() {
        if (b < F::zero()) != (m < F::zero()) {
            m = m + b;
            d = d - F::one();
        }
    } else {
        m = if b < F::zero() { -F::zero() } else { F::zero() };
    }
    let div = if d == F::zero() {
        if (a / b) < F::zero() {
            -F::zero()
        } else {
            F::zero()
        }
    } else {
        let fl = d.floor();
        if d - fl > F::from(0.5).unwrap_or_else(F::one) {
            fl + F::one()
        } else {
            fl
        }
    };
    (div, m)
}

/// `divmod(a, b)` (`numpy.ma.divmod`): floor division and remainder, the data computed under the mask too.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn divmod<F: MaFloat>(
    a: &MaskedArray<F>,
    b: &MaskedArray<F>,
) -> Result<(MaskedArray<F>, MaskedArray<F>)> {
    let q = a.data().zip_with(b.data(), |&x, &y| float_divmod(x, y).0)?;
    let r = a.data().zip_with(b.data(), |&x, &y| float_divmod(x, y).1)?;
    let mask = funcs::mask_or(a.mask(), b.mask(), false)?;
    Ok((
        MaskedArray::new(q, mask.as_ref().map(NdArray::copy))?,
        MaskedArray::new(r, mask)?,
    ))
}

macro_rules! in_place {
    ($($(#[$doc:meta])* $name:ident => $f:ident;)*) => {
        impl<F: MaFloat> MaskedArray<F> {$(
            $(#[$doc])*
            ///
            /// # Errors
            /// `ValueError` if the shapes do not broadcast.
            pub fn $name(&mut self, other: &Self) -> Result<()> {
                let fill = self.fill_value();
                let hard = self.hardmask();
                let mut out = funcs::$f(self, other)?;
                out.set_fill_value(fill);
                out.hardmask = hard;
                *self = out;
                Ok(())
            }
        )*}
    };
}

in_place! {
    /// `a += b` (`__iadd__`).
    iadd => add;
    /// `a -= b` (`__isub__`).
    isub => subtract;
    /// `a *= b` (`__imul__`).
    imul => multiply;
    /// `a /= b` (`__itruediv__`).
    itruediv => divide;
}

impl<F: MaFloat> MaskedArray<F> {
    /// `a //= b` (`__ifloordiv__`): the data under the mask is divided by one.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn ifloordiv(&mut self, other: &Self) -> Result<()> {
        self.masked_in_place(other, funcs::floor_divide, |d| d.floor())
    }

    /// `a %= b` (`__imod__`): the data under the mask is taken modulo one.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn imod(&mut self, other: &Self) -> Result<()> {
        // in place there is no domain: the remainder of the data, masked where either is
        let data = self
            .data()
            .zip_with(other.data(), |&x, &y| float_divmod(x, y).1)?;
        let mask = funcs::mask_or(self.mask(), other.mask(), false)?;
        let (fill, hard) = (self.fill_value(), self.hardmask());
        let mut out = MaskedArray::new(data, mask)?;
        out.set_fill_value(fill);
        out.hardmask = hard;
        *self = out;
        Ok(())
    }

    fn masked_in_place(
        &mut self,
        other: &Self,
        op: impl Fn(&Self, &Self) -> Result<Self>,
        under_mask: impl Fn(F) -> F,
    ) -> Result<()> {
        let (fill, hard) = (self.fill_value(), self.hardmask());
        let before = self.data().copy();
        let out = op(self, other)?;
        let m = out.getmaskarray();
        let data =
            before
                .zip_with(out.data(), |&d, &r| (d, r))?
                .zip_with(
                    &m,
                    |&(d, r), &masked| if masked { under_mask(d) } else { r },
                )?;
        let mut done = out.rebuilt_pub(data, out.mask().map(NdArray::copy));
        done.set_fill_value(fill);
        done.hardmask = hard;
        *self = done;
        Ok(())
    }
}

impl<F: MaFloat> MaskedArray<F> {
    /// `a **= b` (`__ipow__`).
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn ipow(&mut self, other: &Self) -> Result<()> {
        *self = self.pow(other)?;
        Ok(())
    }

    /// `abs(a)` (`__abs__`).
    ///
    /// # Errors
    /// Never in practice.
    pub fn abs(&self) -> Result<Self> {
        funcs::absolute(self)
    }

    /// `a.conjugate()`.
    pub fn conjugate(&self) -> Self {
        self.conj()
    }

    /// `len(a)`.
    pub fn len(&self) -> usize {
        self.shape().first().copied().unwrap_or(0)
    }

    /// Whether the array has no entries.
    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    /// `bool(a)` (`__bool__`): of the one element.
    ///
    /// # Errors
    /// `ValueError` unless the array has one element.
    pub fn to_bool(&self) -> Result<bool> {
        Ok(self.item()? != F::zero())
    }

    /// `float(a)` (`__float__`): the one element, or NaN if masked.
    ///
    /// # Errors
    /// `ValueError` unless the array has one element.
    pub fn to_float(&self) -> Result<f64> {
        if self
            .getmaskarray()
            .to_vec()
            .first()
            .copied()
            .unwrap_or(false)
            && self.size() == 1
        {
            return Ok(f64::NAN);
        }
        Ok(self.item()?.to_f64().unwrap_or(f64::NAN))
    }

    /// `int(a)` (`__int__`): the one element, truncated.
    ///
    /// # Errors
    /// `ValueError` unless one element; `TypeError`-like `ValueError` if masked or not finite.
    pub fn to_int(&self) -> Result<i64> {
        if self.is_masked() {
            return Err(NumError::value(
                "Cannot convert masked element to a Python int.",
            ));
        }
        self.item()?
            .to_i64()
            .ok_or_else(|| NumError::value("cannot convert float NaN to integer"))
    }

    /// `v in a` (`__contains__`): whether an unmasked entry equals the value.
    pub fn contains(&self, v: F) -> bool {
        self.tolist().into_iter().flatten().any(|x| x == v)
    }

    /// `a.put(indices, values)`.
    ///
    /// # Errors
    /// `IndexError` if an index is out of range.
    pub fn put(&mut self, indices: &[usize], values: &[F]) -> Result<()> {
        put(self, indices, values)
    }

    /// `indices.choose(choices)`: the data of the chosen arrays (masked or not), under the mask of the indices.
    ///
    /// # Errors
    /// `ValueError` for an index out of range.
    pub fn choose(indices: &MaskedArray<i64>, choices: &[&Self]) -> Result<Self> {
        let idx = indices.data().to_vec();
        let data: Vec<Vec<F>> = choices.iter().map(|c| c.data().to_vec()).collect();
        let out: Vec<F> = idx
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                usize::try_from(k)
                    .ok()
                    .and_then(|k| data.get(k))
                    .map(|d| d[i])
                    .ok_or_else(|| NumError::value("invalid entry in choice array"))
            })
            .collect::<Result<_>>()?;
        MaskedArray::new(
            NdArray::from_vec(out, indices.shape())?,
            indices.mask().map(NdArray::copy),
        )
    }

    /// `a.ids()`.
    pub fn ids(&self) -> (usize, usize) {
        ids(self)
    }

    /// `a.strides` in bytes.
    pub fn strides(&self) -> Vec<isize> {
        self.data().strides()
    }

    /// `a.flags`.
    pub fn flags(&self) -> crate::ndarray::Flags {
        self.data().flags()
    }

    /// `a.base`: as in NumPy, the data array (the same shape and values as [`MaskedArray::data`], for an owned array,
    /// a view or a slice alike; never `None`). Remaining difference: NumPy's base is a distinct array object (for a
    /// slice or view it shows the values of that slice, not the parent's whole buffer, as here too), and `base is x`
    /// identity is not modelled; this one shares the buffer of `data()`.
    pub fn base(&self) -> Option<NdArray<F>> {
        Some(self.data().view())
    }

    /// `a.dtype`.
    pub fn dtype(&self) -> crate::dtype::DType {
        F::dtype()
    }

    /// `a.tobytes()`: the data (masked entries filled) as bytes.
    pub fn tobytes(&self) -> Vec<u8> {
        self.filled(None).tobytes()
    }

    /// `a.byteswap()` of the data.
    ///
    /// # Errors
    /// Never in practice.
    pub fn byteswap(&self) -> Result<Self> {
        Ok(self.rebuilt_pub(self.data().byteswap(false)?, self.mask().map(NdArray::copy)))
    }

    /// `a.tofile(path, sep)`: NumPy leaves it out for masked arrays.
    ///
    /// # Errors
    /// Always `NotImplementedError`.
    pub fn tofile(&self, _file: impl AsRef<std::path::Path>, _sep: &str) -> Result<()> {
        Err(NumError::new(
            crate::error::ErrorKind::NotImplemented,
            "MaskedArray.tofile() not implemented yet.",
        ))
    }

    /// `a.T` under its Python name.
    pub fn transposed(&self) -> Self {
        self.t()
    }

    /// `repr(a)`:
    ///
    /// ```text
    /// masked_array(data=[1.0, --, 3.0],
    ///              mask=[False,  True, False],
    ///        fill_value=1e+20)
    /// ```
    ///
    /// Arrays of more than two dimensions print their rows without NumPy's blank lines between blocks.
    pub fn repr(&self) -> String {
        let multi = self.ndim() > 1;
        let base = if multi { 7 } else { 18 };
        let data = if self.is_masked() {
            self.nested(
                |v| v.map_or_else(|| "--".to_string(), PrintElem::scalar_str),
                ", ",
                base,
            )
        } else {
            let prefix = if multi {
                "  data="
            } else {
                "masked_array(data="
            };
            array2string(self.data(), None, ", ", prefix, ",")
        };
        let mask = match self.mask() {
            None => "False".to_string(),
            Some(m) => {
                let prefix = if multi {
                    "  mask="
                } else {
                    "             mask="
                };
                array2string(m, None, ", ", prefix, ",")
            }
        };
        let name = self.dtype().name().to_string();
        let all_masked = self.size() > 0 && self.getmaskarray().to_vec().iter().all(|&b| b);
        let dtype = if name != "float64" || self.size() == 0 || all_masked {
            format!(
                ",\n{}dtype={name}",
                if multi { "  " } else { "            " }
            )
        } else {
            String::new()
        };
        let fill = self.fill_value().scalar_str();
        if multi {
            format!("masked_array(\n  data={data},\n  mask={mask},\n  fill_value={fill}{dtype})")
        } else {
            format!(
                "masked_array(data={data},\n             mask={mask},\n       fill_value={fill}{dtype})"
            )
        }
    }

    /// `str(a)`: `[1.0 -- 3.0]`.
    pub fn str(&self) -> String {
        if self.is_masked() {
            self.nested(
                |v| v.map_or_else(|| "--".to_string(), PrintElem::scalar_str),
                " ",
                0,
            )
        } else {
            crate::printing::array_str(self.data())
        }
    }

    fn nested(&self, show: impl Fn(Option<F>) -> String, sep: &str, base: usize) -> String {
        let items = self.tolist();
        let mut at = 0;
        nested_level(self.shape(), &items, &mut at, &show, sep, base, 0)
    }
}

fn nested_level<T: Copy>(
    shape: &[usize],
    items: &[T],
    at: &mut usize,
    show: &dyn Fn(T) -> String,
    sep: &str,
    base: usize,
    depth: usize,
) -> String {
    match shape {
        [] => {
            *at += 1;
            show(items[*at - 1])
        }
        [n, rest @ ..] => {
            let parts: Vec<String> = (0..*n)
                .map(|_| nested_level(rest, items, at, show, sep, base, depth + 1))
                .collect();
            let joiner = if rest.is_empty() {
                sep.to_string()
            } else {
                format!("{}\n{}", sep.trim_end(), " ".repeat(base + depth + 1))
            };
            format!("[{}]", parts.join(&joiner))
        }
    }
}

impl<F: MaFloat> Neg for MaskedArray<F> {
    type Output = Result<MaskedArray<F>>;

    fn neg(self) -> Self::Output {
        -&self
    }
}

macro_rules! scalar_on_the_left {
    ($($t:ty),*) => {$(
        impl Add<&MaskedArray<$t>> for $t {
            type Output = Result<MaskedArray<$t>>;

            fn add(self, rhs: &MaskedArray<$t>) -> Self::Output {
                let scalar = MaskedArray::new(NdArray::from_vec(vec![self], &[])?, None)?;
                funcs::add(&scalar, rhs)
            }
        }

        impl Mul<&MaskedArray<$t>> for $t {
            type Output = Result<MaskedArray<$t>>;

            fn mul(self, rhs: &MaskedArray<$t>) -> Self::Output {
                let scalar = MaskedArray::new(NdArray::from_vec(vec![self], &[])?, None)?;
                funcs::multiply(&scalar, rhs)
            }
        }

        impl Sub<&MaskedArray<$t>> for $t {
            type Output = Result<MaskedArray<$t>>;

            fn sub(self, rhs: &MaskedArray<$t>) -> Self::Output {
                let scalar = MaskedArray::new(NdArray::from_vec(vec![self], &[])?, None)?;
                funcs::subtract(&scalar, rhs)
            }
        }

        impl Div<&MaskedArray<$t>> for $t {
            type Output = Result<MaskedArray<$t>>;

            fn div(self, rhs: &MaskedArray<$t>) -> Self::Output {
                let scalar = MaskedArray::new(NdArray::from_vec(vec![self], &[])?, None)?;
                funcs::divide(&scalar, rhs)
            }
        }
    )*};
}

scalar_on_the_left!(f64, f32);

macro_rules! bit_operator {
    ($($tr:ident, $method:ident, $f:expr;)*) => {$(
        impl std::ops::$tr<&MaskedArray<i64>> for &MaskedArray<i64> {
            type Output = Result<MaskedArray<i64>>;

            /// The operator is the ufunc: the data under the mask is computed too.
            fn $method(self, rhs: &MaskedArray<i64>) -> Self::Output {
                let data = self.data().zip_with(rhs.data(), |&x, &y| $f(x, y))?;
                MaskedArray::new(data, funcs::mask_or(self.mask(), rhs.mask(), false)?)
            }
        }
    )*};
}

bit_operator! {
    BitAnd, bitand, |x: i64, y: i64| x & y;
    BitOr, bitor, |x: i64, y: i64| x | y;
    BitXor, bitxor, |x: i64, y: i64| x ^ y;
    Shl, shl, |x: i64, y: i64| u32::try_from(y).ok().and_then(|s| x.checked_shl(s)).unwrap_or(0);
    Shr, shr, |x: i64, y: i64| u32::try_from(y).ok().and_then(|s| x.checked_shr(s)).unwrap_or(if x < 0 { -1 } else { 0 });
}

macro_rules! in_place_int {
    ($($(#[$doc:meta])* $name:ident => $f:expr;)*) => {
        impl MaskedArray<i64> {$(
            $(#[$doc])*
            ///
            /// # Errors
            /// `ValueError` if the shapes do not broadcast.
            pub fn $name(&mut self, other: &Self) -> Result<()> {
                let data = self.data().zip_with(other.data(), |&x, &y| $f(x, y))?;
                let mask = funcs::mask_or(self.mask(), other.mask(), false)?;
                let (fill, hard) = (self.fill_value(), self.hardmask());
                let mut out = MaskedArray::new(data, mask)?;
                out.set_fill_value(fill);
                out.hardmask = hard;
                *self = out;
                Ok(())
            }
        )*}
    };
}

in_place_int! {
    /// `a &= b` (`__iand__`).
    iand => |x: i64, y: i64| x & y;
    /// `a |= b` (`__ior__`).
    ior => |x: i64, y: i64| x | y;
    /// `a ^= b` (`__ixor__`).
    ixor => |x: i64, y: i64| x ^ y;
    /// `a <<= b` (`__ilshift__`).
    ilshift => |x: i64, y: i64| u32::try_from(y).ok().and_then(|s| x.checked_shl(s)).unwrap_or(0);
    /// `a >>= b` (`__irshift__`).
    irshift => |x: i64, y: i64| u32::try_from(y).ok().and_then(|s| x.checked_shr(s)).unwrap_or(if x < 0 { -1 } else { 0 });
}

#[cfg(test)]
mod tests {
    use super::super::{
        clump_masked, clump_unmasked, compress_cols, compress_rowcols, compress_rows,
        flatnotmasked_contiguous, flatnotmasked_edges, mask_rowcols,
    };
    use super::*;

    fn arr(v: &[f64], m: &[bool]) -> MaskedArray<f64> {
        MaskedArray::new(
            NdArray::from_values(v.to_vec()),
            Some(NdArray::from_values(m.to_vec())),
        )
        .unwrap()
    }

    #[test]
    fn comparison_is_masked_where_either_is() {
        let a = arr(&[1.0, 2.0, 3.0], &[false, true, false]);
        let b = arr(&[1.0, 5.0, 0.0], &[false, false, true]);
        let eq = equal(&a, &b).unwrap();
        assert_eq!(eq.mask().unwrap().to_vec(), [false, true, true]);
        assert!(eq.data().to_vec()[0]);
    }

    #[test]
    fn eq_operator_treats_masked_as_equal_if_both_are() {
        let a = arr(&[1.0, 2.0], &[true, true]);
        let b = arr(&[9.0, 9.0], &[true, false]);
        assert_eq!(a.cmp_eq(&b).unwrap().data().to_vec(), [true, false]);
        assert_eq!(a.cmp_ne(&b).unwrap().data().to_vec(), [false, true]);
    }

    #[test]
    fn maximum_takes_the_other_where_one_is_masked() {
        let a = arr(&[1.0, 8.0], &[false, true]);
        let b = arr(&[5.0, 2.0], &[false, false]);
        let m = maximum(&a, &b).unwrap();
        assert_eq!(m.data().to_vec(), [5.0, 2.0]);
        assert_eq!(m.mask().unwrap().to_vec(), [false, true]);
    }

    #[test]
    fn remainder_operator_has_pythons_sign_and_a_domain() {
        let a = arr(&[-7.0, 7.0, 5.0], &[false, false, false]);
        let b = arr(&[3.0, -3.0, 0.0], &[false, false, false]);
        let r = (&a % &b).unwrap();
        assert_eq!(r.data().to_vec(), [2.0, -2.0, 1.0]);
        assert_eq!(r.mask().unwrap().to_vec(), [false, false, true]);
    }

    #[test]
    fn divmod_follows_python() {
        let a = arr(&[7.0, -7.0], &[false, false]);
        let b = arr(&[2.0, 2.0], &[false, false]);
        let (q, r) = divmod(&a, &b).unwrap();
        assert_eq!(q.data().to_vec(), [3.0, -4.0]);
        assert_eq!(r.data().to_vec(), [1.0, 1.0]);
    }

    #[test]
    fn pow_masks_invalid_results_with_the_fill_value() {
        let a = arr(&[4.0, -8.0], &[false, false]);
        let b = arr(&[0.5, 0.5], &[false, false]);
        let p = a.pow(&b).unwrap();
        assert_eq!(p.mask().unwrap().to_vec(), [false, true]);
        assert_eq!(p.data().to_vec(), [2.0, 1e20]);
    }

    #[test]
    fn unique_keeps_one_masked_entry() {
        let a = arr(&[3.0, 1.0, 3.0, 7.0], &[false, false, false, true]);
        let u = unique(&a).unwrap();
        assert_eq!(u.tolist(), [Some(1.0), Some(3.0), None]);
    }

    #[test]
    fn set_operations_ignore_masked_values_but_keep_one() {
        let a = arr(&[1.0, 2.0, 3.0], &[false, false, true]);
        let b = arr(&[2.0, 3.0], &[false, false]);
        assert_eq!(intersect1d(&a, &b).unwrap().tolist(), [Some(2.0)]);
        assert_eq!(setdiff1d(&a, &b).unwrap().tolist(), [Some(1.0), None]);
        assert_eq!(union1d(&a, &b).unwrap().size(), 4);
    }

    #[test]
    fn in1d_and_isin_agree() {
        let a = arr(&[1.0, 2.0, 5.0, 2.0], &[false, false, false, false]);
        let b = arr(&[2.0, 9.0], &[false, false]);
        let flags = in1d(&a, &b, false).unwrap();
        assert_eq!(flags.data().to_vec(), [false, true, false, true]);
        let inv = in1d(&a, &b, true).unwrap();
        assert_eq!(inv.data().to_vec(), [true, false, true, false]);
        assert_eq!(
            isin(&a, &b, false).unwrap().data().to_vec(),
            flags.data().to_vec()
        );
    }

    #[test]
    fn convolve_propagates_or_not() {
        let a = arr(&[1.0, 2.0, 3.0], &[false, true, false]);
        let v = arr(&[1.0, 1.0], &[false, false]);
        let p = convolve(&a, &v, ConvolveMode::Full, true).unwrap();
        assert_eq!(p.mask().unwrap().to_vec(), [false, true, true, false]);
        let q = convolve(&a, &v, ConvolveMode::Full, false).unwrap();
        assert!(!q.mask().unwrap().to_vec().contains(&true));
    }

    #[test]
    fn clumps_and_edges() {
        let a = arr(&[0.0; 6], &[true, false, false, true, false, true]);
        assert_eq!(clump_unmasked(&a), [(1, 3), (4, 5)]);
        assert_eq!(clump_masked(&a), [(0, 1), (3, 4), (5, 6)]);
        assert_eq!(flatnotmasked_edges(&a), Some((1, 4)));
        assert_eq!(flatnotmasked_contiguous(&a), [(1, 2), (4, 4)]);
    }

    #[test]
    fn compress_and_mask_rowcols() {
        let a = MaskedArray::new(
            NdArray::from_vec((1..=9).map(f64::from).collect(), &[3, 3]).unwrap(),
            Some(
                NdArray::from_vec(
                    vec![false, false, false, false, true, false, false, false, false],
                    &[3, 3],
                )
                .unwrap(),
            ),
        )
        .unwrap();
        assert_eq!(
            compress_rows(&a).unwrap().to_vec(),
            [1.0, 2.0, 3.0, 7.0, 8.0, 9.0]
        );
        assert_eq!(
            compress_cols(&a).unwrap().to_vec(),
            [1.0, 3.0, 4.0, 6.0, 7.0, 9.0]
        );
        assert_eq!(
            compress_rowcols(&a, None).unwrap().to_vec(),
            [1.0, 3.0, 7.0, 9.0]
        );
        let masked = mask_rowcols(&a, None).unwrap();
        assert_eq!(masked.count(None).unwrap().to_vec(), [4]);
    }

    #[test]
    fn hard_mask_keeps_masked_entries() {
        let mut a = arr(&[1.0, 2.0], &[false, true]);
        a.harden_mask();
        a.set_flat(1, Some(5.0)).unwrap();
        assert_eq!(a.tolist(), [Some(1.0), None]);
        a.soften_mask();
        a.set_flat(1, Some(5.0)).unwrap();
        assert_eq!(a.tolist(), [Some(1.0), Some(5.0)]);
    }

    #[test]
    fn repr_and_str() {
        let a = arr(&[1.0, 2.5, 3.0], &[false, true, false]);
        assert_eq!(a.str(), "[1.0 -- 3.0]");
        assert_eq!(
            a.repr(),
            "masked_array(data=[1.0, --, 3.0],\n             mask=[False,  True, False],\n       fill_value=1e+20)"
        );
    }

    #[test]
    fn scalar_on_the_left_keeps_the_scalar_under_the_mask() {
        let a = arr(&[1.0, 2.0], &[false, true]);
        let r = (10.0 + &a).unwrap();
        assert_eq!(r.data().to_vec(), [11.0, 10.0]);
    }

    #[test]
    fn in_place_operators_keep_the_fill_value() {
        let mut a = arr(&[1.0, 2.0], &[false, true]).with_fill_value(-1.0);
        a.iadd(&arr(&[1.0, 1.0], &[false, false])).unwrap();
        assert_eq!(a.fill_value(), -1.0);
        assert_eq!(a.data().to_vec(), [2.0, 2.0]);
    }

    #[test]
    fn tofile_is_not_implemented_as_in_numpy() {
        let a = arr(&[1.0], &[false]);
        assert_eq!(
            a.tofile("/nonexistent/x", "").unwrap_err().kind().name(),
            "NotImplementedError"
        );
    }

    #[test]
    fn integer_masked_arrays() {
        let a = MaskedArray::new(
            NdArray::from_values(vec![12_i64, 10]),
            Some(NdArray::from_values(vec![false, true])),
        )
        .unwrap();
        let b = MaskedArray::new(NdArray::from_values(vec![5_i64, 3]), None).unwrap();
        let r = (&a & &b).unwrap();
        assert_eq!(r.data().to_vec(), [4, 2]);
        assert_eq!(a.fill_value(), 999_999);
    }
}
