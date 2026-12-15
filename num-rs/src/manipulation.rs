//! Array manipulation routines: `reshape`, `concatenate`, `stack`, `split`, `tile`, `flip`, ...
//!
//! The functions that return views (`reshape`, `transpose`, `squeeze`, `flip`, `split`, ...) say so.

use crate::error::{NumError, Result};
use crate::ndarray::{Idx, NdArray};

fn axis_of(axis: isize, ndim: usize) -> Result<usize> {
    let n = isize::try_from(ndim).unwrap_or(isize::MAX);
    let a = if axis < 0 { axis + n } else { axis };
    if a < 0 || a >= n {
        return Err(NumError::axis(axis, ndim));
    }
    Ok(usize::try_from(a).unwrap_or(0))
}

/// `numpy.shape(a)`.
#[must_use]
pub fn shape<T>(a: &NdArray<T>) -> Vec<usize> {
    a.shape().to_vec()
}

/// `numpy.ndim(a)`.
#[must_use]
pub fn ndim<T>(a: &NdArray<T>) -> usize {
    a.ndim()
}

/// `numpy.size(a)`.
#[must_use]
pub fn size<T>(a: &NdArray<T>) -> usize {
    a.size()
}

/// `numpy.reshape(a, shape)`: a view when `a` is contiguous.
///
/// # Errors
/// See [`NdArray::reshape`].
pub fn reshape<T: Clone>(a: &NdArray<T>, shape: &[isize]) -> Result<NdArray<T>> {
    a.reshape(shape)
}

/// `numpy.ravel(a)`.
#[must_use]
pub fn ravel<T: Clone>(a: &NdArray<T>) -> NdArray<T> {
    a.ravel()
}

/// `numpy.transpose(a, axes)`: a view.
///
/// # Errors
/// See [`NdArray::transpose`].
pub fn transpose<T>(a: &NdArray<T>, axes: Option<&[isize]>) -> Result<NdArray<T>> {
    a.transpose(axes)
}

/// `numpy.swapaxes(a, axis1, axis2)`: a view.
///
/// # Errors
/// See [`NdArray::swapaxes`].
pub fn swapaxes<T>(a: &NdArray<T>, axis1: isize, axis2: isize) -> Result<NdArray<T>> {
    a.swapaxes(axis1, axis2)
}

/// `numpy.moveaxis(a, source, destination)`: a view.
///
/// # Errors
/// See [`NdArray::moveaxis`].
pub fn moveaxis<T>(a: &NdArray<T>, source: &[isize], destination: &[isize]) -> Result<NdArray<T>> {
    a.moveaxis(source, destination)
}

/// `numpy.squeeze(a, axis)`: a view.
///
/// # Errors
/// See [`NdArray::squeeze`].
pub fn squeeze<T>(a: &NdArray<T>, axis: Option<isize>) -> Result<NdArray<T>> {
    a.squeeze(axis)
}

/// `numpy.expand_dims(a, axis)`: a view.
///
/// # Errors
/// See [`NdArray::expand_dims`].
pub fn expand_dims<T>(a: &NdArray<T>, axis: isize) -> Result<NdArray<T>> {
    a.expand_dims(axis)
}

/// `numpy.broadcast_to(a, shape)`: a view.
///
/// # Errors
/// See [`NdArray::broadcast_to`].
pub fn broadcast_to<T>(a: &NdArray<T>, shape: &[usize]) -> Result<NdArray<T>> {
    a.broadcast_to(shape)
}

/// `numpy.broadcast_arrays(*args)`: views of all, broadcast to their common shape.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast together.
pub fn broadcast_arrays<T>(arrays: &[&NdArray<T>]) -> Result<Vec<NdArray<T>>> {
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let shape = crate::ndarray::broadcast_shapes(&shapes)?;
    arrays.iter().map(|a| a.broadcast_to(&shape)).collect()
}

/// `a` with a new axis of length one at each of `axes`, in order.
fn with_axes<T>(a: &NdArray<T>, axes: &[isize]) -> NdArray<T> {
    axes.iter().fold(a.view(), |v, &axis| {
        v.expand_dims(axis)
            .unwrap_or_else(|_| unreachable!("axis within bounds"))
    })
}

/// `numpy.atleast_1d(a)`: a view.
#[must_use]
pub fn atleast_1d<T>(a: &NdArray<T>) -> NdArray<T> {
    with_axes(a, if a.ndim() == 0 { &[0] } else { &[] })
}

/// `numpy.atleast_2d(a)`: a view; a vector becomes a row.
#[must_use]
pub fn atleast_2d<T>(a: &NdArray<T>) -> NdArray<T> {
    with_axes(
        a,
        match a.ndim() {
            0 => &[0, 0],
            1 => &[0],
            _ => &[],
        },
    )
}

/// `numpy.atleast_3d(a)`: a view; a vector `(n)` becomes `(1, n, 1)`, a matrix `(m, n)` becomes `(m, n, 1)`.
#[must_use]
pub fn atleast_3d<T>(a: &NdArray<T>) -> NdArray<T> {
    with_axes(
        a,
        match a.ndim() {
            0 => &[0, 0, 0],
            1 => &[0, 2],
            2 => &[2],
            _ => &[],
        },
    )
}

/// The slices `picks` (positions along `ax`) of an array, in that order: whole runs of the elements after the axis are
/// copied at once.
fn gather_axis<T: Clone>(source: &NdArray<T>, ax: usize, picks: &[usize]) -> Result<NdArray<T>> {
    let n = source.shape()[ax];
    let inner: usize = source.shape()[ax + 1..].iter().product();
    let outer: usize = source.shape()[..ax].iter().product();
    let gather = |values: &[T]| {
        let mut data = Vec::with_capacity(outer * picks.len() * inner);
        for o in 0..outer {
            if inner == 1 {
                data.extend(picks.iter().map(|&p| values[o * n + p].clone()));
                continue;
            }
            for &p in picks {
                let at = (o * n + p) * inner;
                data.extend_from_slice(&values[at..at + inner]);
            }
        }
        data
    };
    let data = gather(&source.c_data());
    let mut shape = source.shape().to_vec();
    shape[ax] = picks.len();
    NdArray::from_vec(data, &shape)
}

/// `numpy.concatenate(arrays, axis)`.
///
/// # Errors
/// `ValueError` for no arrays, zero-dimensional arrays, or shapes that differ off the axis; `AxisError`.
pub fn concatenate<T: Clone>(arrays: &[&NdArray<T>], axis: isize) -> Result<NdArray<T>> {
    let first = arrays
        .first()
        .ok_or_else(|| NumError::value("need at least one array to concatenate"))?;
    let nd = first.ndim();
    if nd == 0 {
        return Err(NumError::value(
            "zero-dimensional arrays cannot be concatenated",
        ));
    }
    let axis = axis_of(axis, nd)?;
    for (k, a) in arrays.iter().enumerate() {
        if a.ndim() != nd {
            return Err(NumError::value(format!(
                "all the input array dimensions except for the concatenation axis must match exactly, but along dimension 0, the array at index 0 has {nd} dimension(s) and the array at index {k} has {} dimension(s)",
                a.ndim()
            )));
        }
        if (0..nd).any(|d| d != axis && a.shape()[d] != first.shape()[d]) {
            return Err(NumError::value(format!(
                "all the input array dimensions except for the concatenation axis must match exactly, but along dimension {}, the array at index 0 and the array at index {k} have different sizes",
                (0..nd)
                    .find(|&d| d != axis && a.shape()[d] != first.shape()[d])
                    .unwrap_or(0)
            )));
        }
    }
    let mut shape = first.shape().to_vec();
    shape[axis] = arrays.iter().map(|a| a.shape()[axis]).sum();
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut data = Vec::with_capacity(shape.iter().product());
    if outer == 1 {
        for a in arrays {
            a.append_to(&mut data);
        }
    } else {
        let parts: Vec<_> = arrays
            .iter()
            .map(|a| (a.c_data(), a.shape()[axis] * inner))
            .collect();
        for o in 0..outer {
            for (values, chunk) in &parts {
                data.extend_from_slice(&values[o * chunk..(o + 1) * chunk]);
            }
        }
    }
    NdArray::from_vec(data, &shape)
}

/// `numpy.stack(arrays, axis)`: the arrays joined along a new axis.
///
/// # Errors
/// `ValueError` unless all arrays have the same shape; `AxisError`.
pub fn stack<T: Clone>(arrays: &[&NdArray<T>], axis: isize) -> Result<NdArray<T>> {
    let first = arrays
        .first()
        .ok_or_else(|| NumError::value("need at least one array to stack"))?;
    if arrays.iter().any(|a| a.shape() != first.shape()) {
        return Err(NumError::value("all input arrays must have the same shape"));
    }
    let expanded = arrays
        .iter()
        .map(|a| a.expand_dims(axis))
        .collect::<Result<Vec<_>>>()?;
    concatenate(
        &expanded.iter().collect::<Vec<_>>(),
        axis_of(axis, first.ndim() + 1).map(|a| a as isize)?,
    )
}

/// `numpy.hstack(arrays)`: along the first axis for vectors, the second for the rest.
///
/// # Errors
/// See [`concatenate`].
pub fn hstack<T: Clone>(arrays: &[&NdArray<T>]) -> Result<NdArray<T>> {
    let parts: Vec<NdArray<T>> = arrays.iter().map(|a| atleast_1d(a)).collect();
    let axis = if parts.first().is_some_and(|a| a.ndim() == 1) {
        0
    } else {
        1
    };
    concatenate(&parts.iter().collect::<Vec<_>>(), axis)
}

/// `numpy.vstack(arrays)`: along the first axis, vectors as rows.
///
/// # Errors
/// See [`concatenate`].
pub fn vstack<T: Clone>(arrays: &[&NdArray<T>]) -> Result<NdArray<T>> {
    let parts: Vec<NdArray<T>> = arrays.iter().map(|a| atleast_2d(a)).collect();
    concatenate(&parts.iter().collect::<Vec<_>>(), 0)
}

/// `numpy.dstack(arrays)`: along the third axis.
///
/// # Errors
/// See [`concatenate`].
pub fn dstack<T: Clone>(arrays: &[&NdArray<T>]) -> Result<NdArray<T>> {
    let parts: Vec<NdArray<T>> = arrays.iter().map(|a| atleast_3d(a)).collect();
    concatenate(&parts.iter().collect::<Vec<_>>(), 2)
}

/// `numpy.column_stack(arrays)`: vectors become columns of a matrix.
///
/// # Errors
/// See [`concatenate`].
pub fn column_stack<T: Clone>(arrays: &[&NdArray<T>]) -> Result<NdArray<T>> {
    // one-dimensional arrays of one length (the usual case): the columns are written into the result directly
    if let Some(first) = arrays.first() {
        let n = first.size();
        if first.ndim() == 1 && arrays.iter().all(|a| a.ndim() == 1 && a.size() == n) && n > 0 {
            let k = arrays.len();
            let cols: Vec<_> = arrays.iter().map(|a| a.c_data()).collect();
            let mut out = vec![cols[0][0].clone(); n * k];
            if let [a, b] = &cols[..] {
                for ((o, x), y) in out
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(a.iter())
                    .zip(b.iter())
                {
                    o[0] = x.clone();
                    o[1] = y.clone();
                }
            } else {
                for (j, col) in cols.iter().enumerate() {
                    for (o, x) in out[j..].iter_mut().step_by(k).zip(col.iter()) {
                        *o = x.clone();
                    }
                }
            }
            return NdArray::from_vec(out, &[n, k]);
        }
    }
    let parts: Vec<NdArray<T>> = arrays
        .iter()
        .map(|a| {
            if a.ndim() < 2 {
                atleast_2d(a).t()
            } else {
                a.view()
            }
        })
        .collect();
    concatenate(&parts.iter().collect::<Vec<_>>(), 1)
}

/// The part of `a` from `start` to `stop` along `axis`, a view.
fn range_along<T>(a: &NdArray<T>, axis: usize, start: usize, stop: usize) -> Result<NdArray<T>> {
    let mut index = vec![Idx::all(); a.ndim()];
    index[axis] = Idx::range(
        isize::try_from(start).unwrap_or(0),
        isize::try_from(stop).unwrap_or(0),
    );
    a.slice(&index)
}

/// `numpy.array_split(a, sections, axis)`: `sections` views, the first `len % sections` one longer.
///
/// # Errors
/// `ValueError` for zero sections; `AxisError`.
pub fn array_split<T>(a: &NdArray<T>, sections: usize, axis: isize) -> Result<Vec<NdArray<T>>> {
    if sections == 0 {
        return Err(NumError::value("number sections must be larger than 0."));
    }
    let axis = axis_of(axis, a.ndim())?;
    let (each, extras) = (a.shape()[axis] / sections, a.shape()[axis] % sections);
    let mut at = 0;
    (0..sections)
        .map(|k| {
            let len = each + usize::from(k < extras);
            let part = range_along(a, axis, at, at + len);
            at += len;
            part
        })
        .collect()
}

/// `numpy.split(a, sections, axis)`: `sections` equal views.
///
/// # Errors
/// `ValueError` if the axis does not divide evenly; `AxisError`.
pub fn split<T>(a: &NdArray<T>, sections: usize, axis: isize) -> Result<Vec<NdArray<T>>> {
    let ax = axis_of(axis, a.ndim())?;
    if sections == 0 || !a.shape()[ax].is_multiple_of(sections) {
        return Err(NumError::value(
            "array split does not result in an equal division",
        ));
    }
    array_split(a, sections, axis)
}

/// `numpy.split(a, indices, axis)`: views cut before each index (negative from the end).
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn split_at<T>(a: &NdArray<T>, indices: &[isize], axis: isize) -> Result<Vec<NdArray<T>>> {
    let ax = axis_of(axis, a.ndim())?;
    let len = isize::try_from(a.shape()[ax]).unwrap_or(0);
    let clamp =
        |i: isize| usize::try_from((if i < 0 { i + len } else { i }).clamp(0, len)).unwrap_or(0);
    let mut cuts = vec![0_usize];
    cuts.extend(indices.iter().map(|&i| clamp(i)));
    cuts.push(a.shape()[ax]);
    cuts.windows(2)
        .map(|w| range_along(a, ax, w[0], w[1].max(w[0])))
        .collect()
}

/// `numpy.hsplit(a, sections)`.
///
/// # Errors
/// See [`split`].
pub fn hsplit<T>(a: &NdArray<T>, sections: usize) -> Result<Vec<NdArray<T>>> {
    split(a, sections, if a.ndim() == 1 { 0 } else { 1 })
}

/// `numpy.vsplit(a, sections)`.
///
/// # Errors
/// See [`split`]; `ValueError` below two dimensions.
pub fn vsplit<T>(a: &NdArray<T>, sections: usize) -> Result<Vec<NdArray<T>>> {
    if a.ndim() < 2 {
        return Err(NumError::value(
            "vsplit only works on arrays of 2 or more dimensions",
        ));
    }
    split(a, sections, 0)
}

/// `numpy.tile(a, reps)`.
#[must_use]
pub fn tile<T: Clone>(a: &NdArray<T>, reps: &[usize]) -> NdArray<T> {
    let nd = a.ndim().max(reps.len());
    let mut shape = vec![1_usize; nd - a.ndim()];
    shape.extend_from_slice(a.shape());
    let mut times = vec![1_usize; nd - reps.len()];
    times.extend_from_slice(reps);
    let mut cur = NdArray::from_vec(a.to_vec(), &shape).unwrap_or_else(|_| a.copy());
    for (ax, &times) in times.iter().enumerate() {
        if times == 1 {
            continue;
        }
        // along this axis every block of `n * inner` elements is written `times` times in a row
        let n = cur.shape()[ax];
        let inner: usize = cur.shape()[ax + 1..].iter().product();
        let outer: usize = cur.shape()[..ax].iter().product();
        let values = cur.c_data();
        let mut data = Vec::with_capacity(values.len() * times);
        for o in 0..outer {
            let block = &values[o * n * inner..(o + 1) * n * inner];
            for _ in 0..times {
                data.extend_from_slice(block);
            }
        }
        let mut next = cur.shape().to_vec();
        next[ax] *= times;
        drop(values);
        cur = NdArray::from_vec(data, &next).unwrap_or(cur);
    }
    cur
}

fn shape_of_repeat(shape: &[usize], repeats: usize) -> Vec<usize> {
    shape.iter().map(|n| n * repeats).collect()
}

/// `numpy.repeat(a, repeats, axis)`: each element repeated; `None` works on the flattened array.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn repeat<T: Clone>(a: &NdArray<T>, repeats: usize, axis: Option<isize>) -> Result<NdArray<T>> {
    let (source, ax) = match axis {
        None => (a.ravel(), 0),
        Some(axis) => (a.view(), axis_of(axis, a.ndim())?),
    };
    if source.ndim() == 1 {
        let src = source.c_data();
        // sized once, then each element written over its `repeats` places
        let mut data: Vec<T> = Vec::new();
        if let (Some(first), true) = (src.first(), repeats > 0) {
            data.resize(src.len() * repeats, first.clone());
            for (part, x) in data.chunks_exact_mut(repeats).zip(src.iter()) {
                part.fill(x.clone());
            }
        }
        return NdArray::from_vec(data, &shape_of_repeat(source.shape(), repeats));
    }
    let picks: Vec<usize> = (0..source.shape()[ax] * repeats)
        .map(|i| i / repeats)
        .collect();
    gather_axis(&source, ax, &picks)
}

/// `numpy.flip(a, axis)`: reversed along `axis` (all axes for `None`), a view.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn flip<T>(a: &NdArray<T>, axis: Option<isize>) -> Result<NdArray<T>> {
    let mut index = vec![Idx::all(); a.ndim()];
    match axis {
        None => index.iter_mut().for_each(|i| *i = Idx::all().by(-1)),
        Some(axis) => index[axis_of(axis, a.ndim())?] = Idx::all().by(-1),
    }
    a.slice(&index)
}

/// `numpy.fliplr(a)`: reversed along the second axis, a view.
///
/// # Errors
/// `ValueError` below two dimensions.
pub fn fliplr<T>(a: &NdArray<T>) -> Result<NdArray<T>> {
    if a.ndim() < 2 {
        return Err(NumError::value("Input must be >= 2-d."));
    }
    flip(a, Some(1))
}

/// `numpy.flipud(a)`: reversed along the first axis, a view.
///
/// # Errors
/// `ValueError` for a zero-dimensional array.
pub fn flipud<T>(a: &NdArray<T>) -> Result<NdArray<T>> {
    if a.ndim() < 1 {
        return Err(NumError::value("Input must be >= 1-d."));
    }
    flip(a, Some(0))
}

/// `numpy.roll(a, shift, axis)`: elements shifted along `axis` (the flattened array for `None`), wrapping around.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn roll<T: Clone>(a: &NdArray<T>, shift: isize, axis: Option<isize>) -> Result<NdArray<T>> {
    let mut shifts = vec![0; a.ndim()];
    let Some(axis) = axis else {
        // the flattened array, in the shape of the input
        return rolled(&a.c_data(), &[a.size()], &[shift], a.shape());
    };
    shifts[axis_of(axis, a.ndim())?] = shift;
    rolled(&a.c_data(), a.shape(), &shifts, a.shape())
}

/// `a` rolled by `shifts[d]` along every axis `d` at once, in one pass (`shifts` has one entry per axis).
pub(crate) fn roll_axes<T: Clone>(a: &NdArray<T>, shifts: &[isize]) -> Result<NdArray<T>> {
    rolled(&a.c_data(), a.shape(), shifts, a.shape())
}

/// The C-order data `values` of shape `shape`, rolled, as an array of the shape `out_shape` (of the same size).
fn rolled<T: Clone>(
    values: &[T],
    shape: &[usize],
    shifts: &[isize],
    out_shape: &[usize],
) -> Result<NdArray<T>> {
    // the shift of each axis as a position in `0..len`
    let mut by: Vec<usize> = shape
        .iter()
        .zip(shifts)
        .map(|(&n, &s)| {
            let n = isize::try_from(n.max(1)).unwrap_or(1);
            usize::try_from(s.rem_euclid(n)).unwrap_or(0)
        })
        .collect();
    // the axes after the last one that moves are copied together with it, as one run of `tail` values a step
    let last = by.iter().rposition(|&s| s != 0).unwrap_or(0);
    let tail: usize = shape.iter().skip(last + 1).product();
    let n = shape.get(last).copied().unwrap_or(1);
    by.truncate(last + 1);
    let mut out = Vec::with_capacity(values.len());
    if !values.is_empty() {
        // the value at position `i` of an axis comes from position `i - shift`
        let cut = (n - by.get(last).copied().unwrap_or(0) % n) % n * tail;
        let lines = values.len() / (n * tail);
        let mut index = vec![0_usize; last];
        for _ in 0..lines {
            let line = (0..last).fold(0, |line, d| {
                line * shape[d] + (index[d] + shape[d] - by[d]) % shape[d]
            });
            let row = &values[line * n * tail..(line + 1) * n * tail];
            out.extend_from_slice(&row[cut..]);
            out.extend_from_slice(&row[..cut]);
            for d in (0..last).rev() {
                index[d] += 1;
                if index[d] < shape[d] {
                    break;
                }
                index[d] = 0;
            }
        }
    }
    NdArray::from_vec(out, out_shape)
}

/// `numpy.append(a, values, axis)`.
///
/// # Errors
/// See [`concatenate`].
pub fn append<T: Clone>(
    a: &NdArray<T>,
    values: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    match axis {
        None => concatenate(&[&a.ravel(), &values.ravel()], 0),
        Some(axis) => concatenate(&[a, values], axis),
    }
}

/// `numpy.take(a, indices, axis)`: the elements at `indices` along `axis` (the flattened array for `None`).
///
/// # Errors
/// `IndexError` for an index out of bounds; `AxisError`.
pub fn take<T: Clone>(
    a: &NdArray<T>,
    indices: &[isize],
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    // the flattened array, or a one-dimensional one: one pass that checks the indices (a plain loop, which vectorises) and
    // one that copies the elements
    if (axis.is_none() || a.ndim() == 1) && a.is_c_contiguous() {
        let data = a.c_data();
        let n = isize::try_from(data.len()).unwrap_or(0);
        let mut bad = false;
        for &i in indices {
            bad |= i >= n || i < -n;
        }
        if !bad {
            let out: Vec<T> = indices
                .iter()
                .map(|&i| data[usize::try_from(if i < 0 { i + n } else { i }).unwrap_or(0)].clone())
                .collect();
            return NdArray::from_vec(out, &[indices.len()]);
        }
    }
    let (source, ax) = match axis {
        None => (a.ravel(), 0),
        Some(axis) => (a.view(), axis_of(axis, a.ndim())?),
    };
    let n = isize::try_from(source.shape()[ax]).unwrap_or(0);
    let picks = indices
        .iter()
        .map(|&i| {
            let j = if i < 0 { i + n } else { i };
            if j < 0 || j >= n {
                Err(NumError::index(format!(
                    "index {i} is out of bounds for axis {ax} with size {n}"
                )))
            } else {
                Ok(usize::try_from(j).unwrap_or(0))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    gather_axis(&source, ax, &picks)
}

/// `numpy.delete(a, indices, axis)`: without the entries at `indices` (of the flattened array for `None`).
///
/// # Errors
/// `IndexError` for an index out of bounds; `AxisError`.
pub fn delete<T: Clone>(
    a: &NdArray<T>,
    indices: &[isize],
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    let (source, ax) = match axis {
        None => (a.ravel(), 0),
        Some(axis) => (a.view(), axis_of(axis, a.ndim())?),
    };
    let n = isize::try_from(source.shape()[ax]).unwrap_or(0);
    let mut gone = Vec::new();
    for &i in indices {
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            return Err(NumError::index(format!(
                "index {i} is out of bounds for axis {ax} with size {n}"
            )));
        }
        gone.push(j);
    }
    let keep: Vec<isize> = (0..n).filter(|j| !gone.contains(j)).collect();
    take(&source, &keep, Some(isize::try_from(ax).unwrap_or(0)))
}

/// `numpy.insert(a, index, values, axis)`: `values` inserted before `index` (in the flattened array for `None`).
///
/// # Errors
/// `IndexError` for an index out of bounds; `ValueError` if `values` do not fit; `AxisError`.
pub fn insert<T: Clone>(
    a: &NdArray<T>,
    index: isize,
    values: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    let (source, ax) = match axis {
        None => (a.ravel(), 0),
        Some(axis) => (a.view(), axis_of(axis, a.ndim())?),
    };
    let nd = source.ndim();
    let n = isize::try_from(source.shape()[ax]).unwrap_or(0);
    let at = if index < 0 { index + n } else { index };
    if at < 0 || at > n {
        return Err(NumError::index(format!(
            "index {index} is out of bounds for axis {ax} with size {n}"
        )));
    }
    let at = usize::try_from(at).unwrap_or(0);
    let mut shape = vec![1_usize; nd.saturating_sub(values.ndim())];
    shape.extend_from_slice(values.shape());
    let mut vals = values.reshape(
        &shape
            .iter()
            .map(|&s| isize::try_from(s).unwrap_or(0))
            .collect::<Vec<_>>(),
    )?;
    vals = vals.moveaxis(&[0], &[isize::try_from(ax).unwrap_or(0)])?;
    let mut slab = source.shape().to_vec();
    slab[ax] = vals.shape()[ax];
    let vals = vals.broadcast_to(&slab)?;
    let before = range_along(&source, ax, 0, at)?;
    let after = range_along(&source, ax, at, source.shape()[ax])?;
    concatenate(&[&before, &vals, &after], isize::try_from(ax).unwrap_or(0))
}

/// `numpy.rot90(m, k, axes)`: rotated by 90 degrees `k` times in the plane of two axes, a view.
///
/// # Errors
/// `ValueError` unless the axes are two different ones of the array; `AxisError`.
pub fn rot90<T>(m: &NdArray<T>, k: isize, axes: (isize, isize)) -> Result<NdArray<T>> {
    let (a0, a1) = (axis_of(axes.0, m.ndim())?, axis_of(axes.1, m.ndim())?);
    if a0 == a1 {
        return Err(NumError::value("Axes must be different."));
    }
    let (i0, i1) = (
        isize::try_from(a0).unwrap_or(0),
        isize::try_from(a1).unwrap_or(0),
    );
    match k.rem_euclid(4) {
        0 => Ok(m.view()),
        1 => flip(m, Some(i1))?.swapaxes(i0, i1),
        2 => flip(&flip(m, Some(i0))?, Some(i1)),
        _ => flip(&m.swapaxes(i0, i1)?, Some(i1)),
    }
}

/// `numpy.resize(a, new_shape)`: the flattened data repeated to fill the new shape.
///
/// # Errors
/// `ValueError` for an empty `a` and a non-empty shape.
pub fn resize<T: Clone>(a: &NdArray<T>, new_shape: &[usize]) -> Result<NdArray<T>> {
    let source = a.c_data();
    let values: &[T] = &source;
    let size: usize = new_shape.iter().product();
    if values.is_empty() && size > 0 {
        return Err(NumError::value(
            "cannot resize an empty array to a non-empty shape",
        ));
    }
    // the values repeated whole, the last copy cut short
    let mut data = Vec::with_capacity(size);
    while data.len() < size {
        let take = (size - data.len()).min(values.len());
        data.extend_from_slice(&values[..take]);
    }
    NdArray::from_vec(data, new_shape)
}

/// `numpy.dsplit(a, sections)`: split along the third axis.
///
/// # Errors
/// See [`split`]; `ValueError` below three dimensions.
pub fn dsplit<T>(a: &NdArray<T>, sections: usize) -> Result<Vec<NdArray<T>>> {
    if a.ndim() < 3 {
        return Err(NumError::value(
            "dsplit only works on arrays of 3 or more dimensions",
        ));
    }
    split(a, sections, 2)
}

/// `numpy.ascontiguousarray(a)`: `a` itself if it is contiguous, else a copy.
#[must_use]
pub fn ascontiguousarray<T: Clone>(a: &NdArray<T>) -> NdArray<T> {
    if a.is_c_contiguous() {
        a.view()
    } else {
        a.copy()
    }
}

/// `numpy.sort(a, axis)`: a sorted copy.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn sort<T: Clone + PartialOrd + 'static>(a: &NdArray<T>, axis: isize) -> Result<NdArray<T>> {
    a.sorted(axis)
}

/// `numpy.argsort(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn argsort<T: Clone + PartialOrd + 'static>(
    a: &NdArray<T>,
    axis: isize,
) -> Result<NdArray<usize>> {
    a.argsort(axis)
}

/// `numpy.copyto(dst, src)`: `src` broadcast to `dst` and copied in.
///
/// # Errors
/// `ValueError` if `src` does not broadcast to `dst`.
pub fn copyto<T: Clone>(dst: &NdArray<T>, src: &NdArray<T>) -> Result<()> {
    dst.assign(src)
}

/// `numpy.matrix_transpose(x)`: the last two axes swapped, a view.
///
/// # Errors
/// `ValueError` below two dimensions.
pub fn matrix_transpose<T>(x: &NdArray<T>) -> Result<NdArray<T>> {
    if x.ndim() < 2 {
        return Err(NumError::value(
            "Input array must be at least 2-dimensional, but it is 1",
        ));
    }
    x.swapaxes(-2, -1)
}

/// `numpy.rollaxis(a, axis, start)`: `axis` rolled back until it lies before `start`, a view.
///
/// # Errors
/// `AxisError` if `axis` or `start` is out of range.
pub fn rollaxis<T>(a: &NdArray<T>, axis: isize, start: isize) -> Result<NdArray<T>> {
    let n = a.ndim();
    let ax = axis_of(axis, n)?;
    let ni = isize::try_from(n).unwrap_or(0);
    let mut st = if start < 0 { start + ni } else { start };
    if st < 0 || st > ni {
        return Err(NumError::axis(start, n + 1));
    }
    let mut st_u = usize::try_from(st).unwrap_or(0);
    if ax < st_u {
        st_u -= 1;
    }
    st = isize::try_from(st_u).unwrap_or(0);
    let _ = st;
    if ax == st_u {
        return Ok(a.view());
    }
    let mut order: Vec<isize> = (0..n)
        .filter(|&d| d != ax)
        .map(|d| isize::try_from(d).unwrap_or(0))
        .collect();
    order.insert(st_u, isize::try_from(ax).unwrap_or(0));
    a.transpose(Some(&order))
}

/// `numpy.unstack(array, axis)`: views of the slices along `axis`, which is dropped.
///
/// # Errors
/// `ValueError` for a zero-dimensional array; `AxisError`.
pub fn unstack<T>(array: &NdArray<T>, axis: isize) -> Result<Vec<NdArray<T>>> {
    if array.ndim() == 0 {
        return Err(NumError::value("Input array must be at least 1-d."));
    }
    let ax = axis_of(axis, array.ndim())?;
    (0..array.shape()[ax])
        .map(|k| {
            let mut index = vec![Idx::all(); array.ndim()];
            index[ax] = Idx::at(isize::try_from(k).unwrap_or(0));
            array.slice(&index)
        })
        .collect()
}

/// `numpy.trim_zeros(filt, trim, axis)`: leading (`f`) and trailing (`b`) slices that are all zero removed. `axis = None`
/// trims every axis.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn trim_zeros<T: Clone + num_core::Zero>(
    filt: &NdArray<T>,
    trim: &str,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    let axes: Vec<usize> = match axis {
        None => (0..filt.ndim()).collect(),
        Some(axis) => vec![axis_of(axis, filt.ndim())?],
    };
    let mut out = filt.view();
    for ax in axes {
        let len = out.shape()[ax];
        let occupied: Vec<bool> = (0..len)
            .map(|k| {
                let mut index = vec![Idx::all(); out.ndim()];
                index[ax] = Idx::at(isize::try_from(k).unwrap_or(0));
                out.slice(&index)
                    .is_ok_and(|s| s.to_vec().iter().any(|x| !x.is_zero()))
            })
            .collect();
        let first = if trim.to_lowercase().contains('f') {
            occupied.iter().position(|&o| o)
        } else {
            Some(0)
        };
        let last = if trim.to_lowercase().contains('b') {
            occupied.iter().rposition(|&o| o)
        } else {
            len.checked_sub(1)
        };
        out = match (first, last) {
            (Some(f), Some(l)) if f <= l => range_along(&out, ax, f, l + 1)?,
            _ => range_along(&out, ax, 0, 0)?,
        };
    }
    Ok(out)
}

/// How [`pad`] fills the new border.
#[derive(Clone, Debug, PartialEq)]
pub enum PadMode<T> {
    /// A constant.
    Constant(T),
    /// The edge value repeated.
    Edge,
    /// Mirrored around the edge value, which is not repeated.
    Reflect,
    /// Mirrored, the edge value repeated.
    Symmetric,
    /// The array repeated around.
    Wrap,
}

/// `numpy.pad(array, pad_width, mode)`: `pad_width` is `(before, after)` per axis, or one pair for all.
///
/// # Errors
/// `ValueError` if `pad_width` does not fit the dimensions, or the mode needs a value to copy from an empty axis.
pub fn pad<T: Clone>(
    array: &NdArray<T>,
    pad_width: &[(usize, usize)],
    mode: &PadMode<T>,
) -> Result<NdArray<T>> {
    let nd = array.ndim();
    let widths: Vec<(usize, usize)> = match pad_width.len() {
        1 => vec![pad_width[0]; nd],
        n if n == nd => pad_width.to_vec(),
        _ => {
            return Err(NumError::value(
                "operands could not be broadcast together with remapped shapes [original->remapped]",
            ));
        }
    };
    let shape: Vec<usize> = array
        .shape()
        .iter()
        .zip(&widths)
        .map(|(n, (b, a))| n + b + a)
        .collect();
    if !matches!(mode, PadMode::Constant(_))
        && array
            .shape()
            .iter()
            .zip(&widths)
            .any(|(&n, &(b, a))| n == 0 && b + a > 0)
    {
        return Err(NumError::value(
            "can't extend empty axis 0 using modes other than 'constant' or 'empty'",
        ));
    }
    let values = array.c_data();
    let strides = crate::ndarray::c_strides_of(array.shape());
    // per axis, the source offset of every output position (`None`: the constant); of the last axis only the padded positions,
    // those before and then those after (the middle is copied whole)
    let maps: Vec<Vec<Option<usize>>> = (0..nd)
        .map(|d| {
            let ni = isize::try_from(array.shape()[d]).unwrap_or(0);
            let stride = usize::try_from(strides[d]).unwrap_or(0);
            let (before, len) = (widths[d].0, array.shape()[d]);
            let middle = if d + 1 == nd { len } else { 0 };
            (0..before)
                .chain(before + middle..shape[d])
                .map(|i| {
                    let j =
                        isize::try_from(i).unwrap_or(0) - isize::try_from(widths[d].0).unwrap_or(0);
                    let mapped = if (0..ni).contains(&j) {
                        j
                    } else {
                        match mode {
                            PadMode::Constant(_) => return None,
                            PadMode::Edge => j.clamp(0, ni - 1),
                            PadMode::Wrap => j.rem_euclid(ni),
                            PadMode::Symmetric => {
                                let m = j.rem_euclid(2 * ni);
                                if m < ni { m } else { 2 * ni - 1 - m }
                            }
                            PadMode::Reflect => {
                                if ni == 1 {
                                    0
                                } else {
                                    let period = 2 * (ni - 1);
                                    let m = j.rem_euclid(period);
                                    if m < ni { m } else { period - m }
                                }
                            }
                        }
                    };
                    Some(usize::try_from(mapped).unwrap_or(0) * stride)
                })
                .collect()
        })
        .collect();
    let constant = match mode {
        PadMode::Constant(c) => Some(c),
        _ => None,
    };
    /// Appends the block of the output below `base` (the source offset so far) along axes `axis..`; along the last axis the
    /// unpadded middle (the last stride is one) is copied as a slice.
    #[allow(clippy::too_many_arguments)]
    fn fill<T: Clone>(
        axis: usize,
        base: Option<usize>,
        maps: &[Vec<Option<usize>>],
        values: &[T],
        constant: Option<&T>,
        edge: (usize, usize),
        middle: usize,
        out: &mut Vec<T>,
    ) {
        if axis + 1 == maps.len() {
            let (before, after) = edge;
            let Some(base) = base else {
                if let Some(c) = constant {
                    out.resize(out.len() + before + middle + after, c.clone());
                }
                return;
            };
            let put = |out: &mut Vec<T>, part: &[Option<usize>]| match constant {
                // a constant border has no source positions
                Some(c) => out.resize(out.len() + part.len(), c.clone()),
                None => out.extend(part.iter().flatten().map(|&m| values[base + m].clone())),
            };
            put(out, &maps[axis][..before]);
            out.extend_from_slice(&values[base..base + middle]);
            put(out, &maps[axis][before..]);
            return;
        }
        for &m in &maps[axis] {
            fill(
                axis + 1,
                base.zip(m).map(|(b, m)| b + m),
                maps,
                values,
                constant,
                edge,
                middle,
                out,
            );
        }
    }
    let size: usize = shape.iter().product();
    let mut data = Vec::with_capacity(size);
    if nd == 0 {
        data.extend_from_slice(&values);
    } else {
        fill(
            0,
            Some(0),
            &maps,
            &values,
            constant,
            widths[nd - 1],
            array.shape()[nd - 1],
            &mut data,
        );
    }
    NdArray::from_vec(data, &shape)
}

/// One level of the nested lists [`block`] takes.
#[derive(Clone, Debug)]
pub enum Block<'a, T> {
    /// An array.
    Array(&'a NdArray<T>),
    /// A list of blocks, joined along the axis of its depth.
    List(Vec<Block<'a, T>>),
}

/// `numpy.block(arrays)`: arrays assembled from nested lists; the innermost lists join along the last axis, the next
/// ones along the axis before it, and so on.
///
/// # Errors
/// `ValueError` for empty lists or lists nested to different depths; see also [`concatenate`].
pub fn block<T: Clone>(arrays: &Block<'_, T>) -> Result<NdArray<T>> {
    fn depth<T>(b: &Block<'_, T>) -> Result<usize> {
        match b {
            Block::Array(_) => Ok(0),
            Block::List(items) => {
                let depths = items.iter().map(depth).collect::<Result<Vec<_>>>()?;
                let first = *depths.first().ok_or_else(|| {
                    NumError::value("List at arrays with index 0 cannot be empty")
                })?;
                if depths.iter().any(|&d| d != first) {
                    return Err(NumError::value("List depths are mismatched"));
                }
                Ok(first + 1)
            }
        }
    }
    fn max_ndim<T>(b: &Block<'_, T>) -> usize {
        match b {
            Block::Array(a) => a.ndim(),
            Block::List(items) => items.iter().map(max_ndim).max().unwrap_or(0),
        }
    }
    fn assemble<T: Clone>(
        b: &Block<'_, T>,
        level: usize,
        ndim: usize,
        total: usize,
    ) -> Result<NdArray<T>> {
        match b {
            Block::Array(a) => {
                let mut v = a.view();
                while v.ndim() < ndim {
                    v = v.expand_dims(0)?;
                }
                Ok(v)
            }
            Block::List(items) => {
                let parts = items
                    .iter()
                    .map(|i| assemble(i, level + 1, ndim, total))
                    .collect::<Result<Vec<_>>>()?;
                let axis = isize::try_from(ndim).unwrap_or(0)
                    - isize::try_from(total - level).unwrap_or(0);
                concatenate(&parts.iter().collect::<Vec<_>>(), axis)
            }
        }
    }
    let total = depth(arrays)?;
    let ndim = max_ndim(arrays).max(total);
    assemble(arrays, 0, ndim, total)
}

/// What `numpy.iterable` can say about a value: whether one can loop over it.
pub trait MaybeIterable {
    /// Whether the value is something to iterate over.
    fn is_iterable(&self) -> bool;
}

macro_rules! not_iterable {
    ($($t:ty),*) => {$(impl MaybeIterable for $t { fn is_iterable(&self) -> bool { false } })*};
}
not_iterable!(
    bool, i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, char
);

impl<T> MaybeIterable for Vec<T> {
    fn is_iterable(&self) -> bool {
        true
    }
}
impl<T> MaybeIterable for NdArray<T> {
    fn is_iterable(&self) -> bool {
        self.ndim() > 0
    }
}
impl<T> MaybeIterable for &[T] {
    fn is_iterable(&self) -> bool {
        true
    }
}
impl<T> MaybeIterable for std::ops::Range<T> {
    fn is_iterable(&self) -> bool {
        true
    }
}
impl<A, B> MaybeIterable for (A, B) {
    fn is_iterable(&self) -> bool {
        true
    }
}
impl MaybeIterable for &str {
    fn is_iterable(&self) -> bool {
        true
    }
}
impl MaybeIterable for String {
    fn is_iterable(&self) -> bool {
        true
    }
}

/// `numpy.iterable(y)`: whether `y` can be iterated over (arrays, sequences, strings; not numbers).
#[must_use]
pub fn iterable<T: MaybeIterable>(y: &T) -> bool {
    y.is_iterable()
}

#[cfg(test)]
mod column_stack_tests {
    use super::*;

    /// What the general route (the arrays as columns, concatenated) gives.
    fn general<T: Clone>(arrays: &[&NdArray<T>]) -> NdArray<T> {
        let parts: Vec<NdArray<T>> = arrays.iter().map(|a| atleast_2d(a).t()).collect();
        concatenate(&parts.iter().collect::<Vec<_>>(), 1).unwrap()
    }

    #[test]
    fn column_stack_of_vectors() {
        let a = NdArray::from_values(vec![1.0, f64::NAN, -0.0, f64::INFINITY]);
        let b = NdArray::from_values(vec![5.0, 6.0, 7.0, 8.0]);
        let c = NdArray::from_values(vec![9.0, 10.0, 11.0, 12.0]);
        for set in [
            vec![&a],
            vec![&a, &b],
            vec![&a, &b, &c],
            vec![&c, &a, &b, &a],
        ] {
            let (x, y) = (column_stack(&set).unwrap(), general(&set));
            assert_eq!(x.shape(), y.shape());
            let (xv, yv) = (x.to_vec(), y.to_vec());
            assert!(xv.iter().zip(&yv).all(|(p, q)| p.to_bits() == q.to_bits()));
        }
        // strings (not Copy), a single element, empty vectors, a mismatch, and a matrix among them
        let s = NdArray::from_values(vec!["a".to_string(), "b".to_string()]);
        let t = NdArray::from_values(vec!["c".to_string(), "d".to_string()]);
        assert_eq!(
            column_stack(&[&s, &t]).unwrap().to_vec(),
            ["a", "c", "b", "d"]
        );
        let one = NdArray::from_values(vec![1.0]);
        assert_eq!(column_stack(&[&one, &one]).unwrap().shape(), [1, 2]);
        let none: NdArray<f64> = NdArray::from_values(vec![]);
        assert_eq!(column_stack(&[&none, &none]).unwrap().shape(), [0, 2]);
        assert!(column_stack(&[&a, &one]).is_err());
        let m = NdArray::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2]).unwrap();
        assert_eq!(column_stack(&[&a, &m]).unwrap().shape(), [4, 3]);
    }
}

#[cfg(test)]
mod layout_kernel_tests {
    use super::*;

    fn matrix(r: usize, c: usize) -> NdArray<i64> {
        NdArray::from_vec((0..r * c).map(|i| i as i64).collect(), &[r, c]).unwrap()
    }

    #[test]
    fn roll_of_each_and_all_axes_matches_the_definition() {
        for (r, c) in [(0, 3), (3, 0), (1, 1), (4, 5)] {
            let base = matrix(r, c);
            for a in [base.view(), base.t()] {
                let (r, c) = (a.shape()[0], a.shape()[1]);
                let values = a.to_vec();
                for (s, t) in [(0, 0), (1, 0), (0, -2), (7, 11)] {
                    let want: Vec<i64> = (0..r * c)
                        .map(|p| {
                            let i = (p as isize / c as isize - s).rem_euclid(r as isize) as usize;
                            let j = (p as isize % c as isize - t).rem_euclid(c as isize) as usize;
                            values[i * c + j]
                        })
                        .collect();
                    assert_eq!(
                        roll_axes(&a, &[s, t]).unwrap().to_vec(),
                        want,
                        "{r} {c} {s} {t}"
                    );
                }
                assert_eq!(
                    roll(&a, 1, Some(1)).unwrap(),
                    roll_axes(&a, &[0, 1]).unwrap()
                );
                let flat = roll(&a, 2, None).unwrap();
                assert_eq!(flat.shape(), a.shape());
                if !values.is_empty() {
                    let mut want = values.clone();
                    want.rotate_right(2 % values.len());
                    assert_eq!(flat.to_vec(), want);
                }
            }
        }
    }

    #[test]
    fn padding_with_borders_wider_than_the_array() {
        let v = NdArray::from_values(vec![1, 2, 3]);
        let pad1 = |mode: &PadMode<i32>, w: (usize, usize)| pad(&v, &[w], mode).unwrap().to_vec();
        assert_eq!(pad1(&PadMode::Constant(9), (2, 1)), [9, 9, 1, 2, 3, 9]);
        assert_eq!(
            pad1(&PadMode::Reflect, (4, 3)),
            [1, 2, 3, 2, 1, 2, 3, 2, 1, 2]
        );
        assert_eq!(pad1(&PadMode::Edge, (0, 2)), [1, 2, 3, 3, 3]);
        assert_eq!(pad1(&PadMode::Wrap, (2, 0)), [2, 3, 1, 2, 3]);
        assert_eq!(pad1(&PadMode::Symmetric, (0, 0)), [1, 2, 3]);
        let empty = NdArray::from_values(Vec::<i32>::new());
        let padded = pad(&empty, &[(1, 2)], &PadMode::Constant(5)).unwrap();
        assert_eq!(padded.to_vec(), [5, 5, 5]);
        let one = NdArray::from_vec(vec![7], &[1, 1]).unwrap();
        let padded = pad(&one.t(), &[(1, 1)], &PadMode::Constant(0)).unwrap();
        assert_eq!(padded.to_vec(), [0, 0, 0, 0, 7, 0, 0, 0, 0]);
    }
}
