//! Functional programming: `apply_along_axis`, `apply_over_axes`, `piecewise`, `vectorize`, `frompyfunc`.

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;
use num_core::Zero;

/// `numpy.apply_along_axis(func1d, axis, arr)`: `func1d` applied to every one-dimensional lane along `axis`. A lane that
/// maps to a scalar (zero-dimensional) drops the axis; one that maps to an array of `k` dimensions puts them in its place.
///
/// # Errors
/// `AxisError` if the axis is out of range; `ValueError` if `func1d` gives results of different shapes or none.
pub fn apply_along_axis<T: Clone, U: Clone>(
    func1d: impl Fn(&NdArray<T>) -> NdArray<U>,
    axis: isize,
    arr: &NdArray<T>,
) -> Result<NdArray<U>> {
    let ax = crate::ndarray::normalize_axis_public(axis, arr.ndim())?;
    let moved = arr.moveaxis(&[isize::try_from(ax).unwrap_or(0)], &[-1])?;
    let outer_shape = moved.shape()[..moved.ndim() - 1].to_vec();
    let lane_len = moved.shape()[moved.ndim() - 1];
    let count: usize = outer_shape.iter().product();
    if count == 0 {
        return Err(NumError::value(
            "Cannot apply_along_axis when any iteration dimensions are 0",
        ));
    }
    let flat = moved.reshape(&[
        isize::try_from(count).unwrap_or(0),
        isize::try_from(lane_len).unwrap_or(0),
    ])?;
    let mut results = Vec::with_capacity(count);
    for i in 0..count {
        let lane = flat
            .slice(&[crate::ndarray::Idx::at(isize::try_from(i).unwrap_or(0))])?
            .copy();
        results.push(func1d(&lane));
    }
    let inner_shape = results[0].shape().to_vec();
    if results.iter().any(|r| r.shape() != inner_shape.as_slice()) {
        return Err(NumError::value(
            "setting an array element with a sequence. The requested array has an inhomogeneous shape",
        ));
    }
    let refs: Vec<&NdArray<U>> = results.iter().collect();
    let stacked = crate::stack(&refs, 0)?;
    let mut shape = outer_shape.clone();
    shape.extend_from_slice(&inner_shape);
    let out = stacked.reshape(
        &shape
            .iter()
            .map(|&n| isize::try_from(n).unwrap_or(0))
            .collect::<Vec<_>>(),
    )?;
    // the lane's axis position is taken by the result's dimensions
    let k = inner_shape.len();
    let lead = outer_shape.len();
    if k == 0 {
        return Ok(out);
    }
    let sources: Vec<isize> = (lead..lead + k)
        .map(|d| isize::try_from(d).unwrap_or(0))
        .collect();
    let targets: Vec<isize> = (ax..ax + k)
        .map(|d| isize::try_from(d).unwrap_or(0))
        .collect();
    Ok(out.moveaxis(&sources, &targets)?.copy())
}

/// `numpy.apply_over_axes(func, a, axes)`: `func(a, axis)` for each axis in turn, keeping the dimensions (a result with one
/// dimension less gets the axis back with length one).
///
/// # Errors
/// `AxisError` for an axis out of range; `ValueError` if `func` changes the number of dimensions by more than one.
pub fn apply_over_axes<T: Clone>(
    func: impl Fn(&NdArray<T>, isize) -> Result<NdArray<T>>,
    a: &NdArray<T>,
    axes: &[isize],
) -> Result<NdArray<T>> {
    let mut val = a.copy();
    for &axis in axes {
        let ax = if axis < 0 {
            axis + isize::try_from(val.ndim()).unwrap_or(0)
        } else {
            axis
        };
        let res = func(&val, ax)?;
        val = if res.ndim() == val.ndim() {
            res
        } else if res.ndim() + 1 == val.ndim() {
            res.expand_dims(ax)?
        } else {
            return Err(NumError::value(
                "function is not returning an array of the correct shape",
            ));
        };
    }
    Ok(val)
}

/// A function of the selected elements of an array, for [`Piece`].
pub type ElementFunc<T> = Box<dyn Fn(&NdArray<T>) -> NdArray<T>>;

/// One entry of the function list of [`piecewise`].
pub enum Piece<T> {
    /// This value wherever the condition holds.
    Value(T),
    /// This function of the selected elements.
    Func(ElementFunc<T>),
}

impl<T> std::fmt::Debug for Piece<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Value(_) => "Piece::Value",
            Self::Func(_) => "Piece::Func",
        })
    }
}

/// `numpy.piecewise(x, condlist, funclist)`: where `condlist[k]` holds, the value (or function of the selected elements) of
/// `funclist[k]`; zero elsewhere, or the extra last entry of `funclist` if it has one more entry than `condlist`.
///
/// # Errors
/// `ValueError` if the lists do not fit each other, or a condition or function result does not fit `x`.
pub fn piecewise<T: Clone + Zero>(
    x: &NdArray<T>,
    condlist: &[&NdArray<bool>],
    funclist: &[Piece<T>],
) -> Result<NdArray<T>> {
    let n = condlist.len();
    if funclist.len() != n && funclist.len() != n + 1 {
        return Err(NumError::value(format!(
            "with {n} condition(s), either {n} or {} functions are expected",
            n + 1
        )));
    }
    let mut conds: Vec<Vec<bool>> = condlist
        .iter()
        .map(|c| c.broadcast_to(x.shape()).map(|v| v.to_vec()))
        .collect::<Result<_>>()?;
    if funclist.len() == n + 1 {
        let otherwise: Vec<bool> = (0..x.size()).map(|i| !conds.iter().any(|c| c[i])).collect();
        conds.push(otherwise);
    }
    let xs = x.to_vec();
    let mut y = vec![T::zero(); x.size()];
    for (cond, piece) in conds.iter().zip(funclist) {
        let picked: Vec<usize> = (0..x.size()).filter(|&i| cond[i]).collect();
        if picked.is_empty() {
            continue;
        }
        match piece {
            Piece::Value(v) => picked.iter().for_each(|&i| y[i] = v.clone()),
            Piece::Func(func) => {
                let subset = NdArray::from_values(picked.iter().map(|&i| xs[i].clone()).collect());
                let out = func(&subset).to_vec();
                if out.len() != picked.len() {
                    return Err(NumError::value(
                        "shape mismatch: value array could not be broadcast to indexing result",
                    ));
                }
                for (&i, v) in picked.iter().zip(out) {
                    y[i] = v;
                }
            }
        }
    }
    NdArray::from_vec(y, x.shape())
}

/// `numpy.vectorize(pyfunc)`: a function of one element made into a function of arrays.
pub fn vectorize<T, U>(pyfunc: impl Fn(&T) -> U) -> impl Fn(&NdArray<T>) -> NdArray<U> {
    move |x| x.map(&pyfunc)
}

/// `numpy.frompyfunc(func, nin=1, nout=1)` for one input: the same as [`vectorize`].
pub fn frompyfunc<T, U>(func: impl Fn(&T) -> U) -> impl Fn(&NdArray<T>) -> NdArray<U> {
    vectorize(func)
}

/// `numpy.frompyfunc(func, 2, 1)`: a function of two elements made into a function of two broadcast arrays.
pub fn frompyfunc2<T, U, V>(
    func: impl Fn(&T, &U) -> V,
) -> impl Fn(&NdArray<T>, &NdArray<U>) -> Result<NdArray<V>> {
    move |x, y| x.zip_with(y, &func)
}
