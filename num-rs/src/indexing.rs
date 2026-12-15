//! Indexing routines: `nonzero`, `where`, `argwhere`, `indices`, `tril_indices`, `compress`, `unravel_index`, ...

use crate::error::{NumError, Result};
use crate::ndarray::{NdArray, broadcast_shapes};
use crate::promotion::ResultType;
use num_core::Zero;

/// What to do with an index outside the axis (`mode=` of `numpy.choose`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// An `IndexError`/`ValueError`.
    Raise,
    /// Wrap around.
    Wrap,
    /// Clip to the nearest valid index.
    Clip,
}

/// The positions of the elements that are not zero, found without a branch on the data: every position is written and the
/// write index moves on only past a hit, so the speed does not depend on how the zeros are spread.
pub(crate) fn nonzero_positions<T: Zero>(data: &[T]) -> Vec<usize> {
    let hits = data.iter().filter(|x| !x.is_zero()).count();
    // one slot more, for the write that follows the last hit
    let mut out = vec![0_usize; hits + 1];
    let mut at = 0;
    for (k, x) in data.iter().enumerate() {
        out[at] = k;
        at += usize::from(!x.is_zero());
    }
    out.truncate(hits);
    out
}

/// `numpy.nonzero(a)`: one array of positions per axis.
///
/// # Errors
/// `ValueError` for a zero-dimensional array.
pub fn nonzero<T: Zero + Clone>(a: &NdArray<T>) -> Result<Vec<NdArray<usize>>> {
    if a.ndim() == 0 {
        return Err(NumError::value(
            "Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() instead.",
        ));
    }
    let data = a.c_data();
    let nd = a.ndim();
    if nd == 1 {
        return Ok(vec![NdArray::from_values(nonzero_positions(&data))]);
    }
    // one pass with a counter for the index, appending to one vector per axis
    let shape = a.shape().to_vec();
    let mut axes: Vec<Vec<usize>> = vec![Vec::new(); nd];
    let mut index = vec![0_usize; nd];
    for x in data.iter() {
        if !x.is_zero() {
            for (axis, &i) in axes.iter_mut().zip(&index) {
                axis.push(i);
            }
        }
        for d in (0..nd).rev() {
            index[d] += 1;
            if index[d] < shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    Ok(axes.into_iter().map(NdArray::from_values).collect())
}

/// `numpy.argwhere(a)`: the positions of the non-zero elements, one row each.
#[must_use]
pub fn argwhere<T: Zero + Clone>(a: &NdArray<T>) -> NdArray<usize> {
    let nd = a.ndim();
    let shape = a.shape().to_vec();
    let mut rows = Vec::new();
    let mut count = 0;
    for (k, x) in a.to_vec().iter().enumerate() {
        if !x.is_zero() {
            let mut rest = k;
            let mut index = vec![0; nd];
            for d in (0..nd).rev() {
                index[d] = rest % shape[d];
                rest /= shape[d];
            }
            rows.extend(index);
            count += 1;
        }
    }
    NdArray::from_vec(rows, &[count, nd]).unwrap_or_else(|_| unreachable!("count rows of nd"))
}

/// `numpy.where(condition, x, y)`: `x` where the condition holds, `y` elsewhere, all three broadcast together. `x` and `y`
/// may differ in type; the result has their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn r#where<T: ResultType<U>, U: Copy>(
    condition: &NdArray<bool>,
    x: &NdArray<T>,
    y: &NdArray<U>,
) -> Result<NdArray<T::Out>> {
    let shape = broadcast_shapes(&[condition.shape(), x.shape(), y.shape()])?;
    let c = condition.broadcast_to(&shape)?;
    let c = c.c_data();
    // a scalar `x` or `y` (the usual `where(c, a, 0)`) stays one value: nothing the size of the result is made of it
    let scalar_x = (x.size() == 1).then(|| x.c_data()[0]);
    let scalar_y = (y.size() == 1).then(|| y.c_data()[0]);
    let data: Vec<T::Out> = match (scalar_x, scalar_y) {
        (Some(x), Some(y)) => {
            let (x, y) = (T::left(x), T::right(y));
            c.iter().map(|&c| if c { x } else { y }).collect()
        }
        (Some(x), None) => {
            let x = T::left(x);
            let y = y.broadcast_to(&shape)?;
            let y = y.c_data();
            c.iter()
                .zip(y.iter())
                .map(|(&c, &y)| if c { x } else { T::right(y) })
                .collect()
        }
        (None, Some(y)) => {
            let y = T::right(y);
            let x = x.broadcast_to(&shape)?;
            let x = x.c_data();
            c.iter()
                .zip(x.iter())
                .map(|(&c, &x)| if c { T::left(x) } else { y })
                .collect()
        }
        (None, None) => {
            let (x, y) = (x.broadcast_to(&shape)?, y.broadcast_to(&shape)?);
            let (x, y) = (x.c_data(), y.c_data());
            c.iter()
                .zip(x.iter().zip(y.iter()))
                .map(|(&c, (&x, &y))| if c { T::left(x) } else { T::right(y) })
                .collect()
        }
    };
    NdArray::from_vec(data, &shape)
}

/// `numpy.indices(dimensions)`: an array of shape `(len(dimensions), *dimensions)` of the coordinate along each axis.
#[must_use]
pub fn indices(dimensions: &[usize]) -> NdArray<usize> {
    let mut shape = vec![dimensions.len()];
    shape.extend_from_slice(dimensions);
    NdArray::from_fn(&shape, |ix| ix[1 + ix[0]])
}

fn triangle_indices(
    n: usize,
    m: usize,
    keep: impl Fn(isize) -> bool,
) -> (NdArray<usize>, NdArray<usize>) {
    let (mut rows, mut cols) = (Vec::new(), Vec::new());
    for i in 0..n {
        for j in 0..m {
            if keep(isize::try_from(j).unwrap_or(0) - isize::try_from(i).unwrap_or(0)) {
                rows.push(i);
                cols.push(j);
            }
        }
    }
    (NdArray::from_values(rows), NdArray::from_values(cols))
}

/// `numpy.tril_indices(n, k, m)`: the positions on and below the `k`-th diagonal of an `n` by `m` matrix.
#[must_use]
pub fn tril_indices(n: usize, k: isize, m: Option<usize>) -> (NdArray<usize>, NdArray<usize>) {
    triangle_indices(n, m.unwrap_or(n), |d| d <= k)
}

/// `numpy.triu_indices(n, k, m)`: the positions on and above the `k`-th diagonal of an `n` by `m` matrix.
#[must_use]
pub fn triu_indices(n: usize, k: isize, m: Option<usize>) -> (NdArray<usize>, NdArray<usize>) {
    triangle_indices(n, m.unwrap_or(n), |d| d >= k)
}

/// `numpy.tril_indices_from(a, k)`.
///
/// # Errors
/// `ValueError` unless `a` is two-dimensional.
pub fn tril_indices_from<T>(a: &NdArray<T>, k: isize) -> Result<(NdArray<usize>, NdArray<usize>)> {
    match a.shape() {
        [n, m] => Ok(tril_indices(*n, k, Some(*m))),
        _ => Err(NumError::value("input array must be 2-d")),
    }
}

/// `numpy.triu_indices_from(a, k)`.
///
/// # Errors
/// `ValueError` unless `a` is two-dimensional.
pub fn triu_indices_from<T>(a: &NdArray<T>, k: isize) -> Result<(NdArray<usize>, NdArray<usize>)> {
    match a.shape() {
        [n, m] => Ok(triu_indices(*n, k, Some(*m))),
        _ => Err(NumError::value("input array must be 2-d")),
    }
}

/// `numpy.diag_indices(n, ndim)`: the positions of the main diagonal of an `ndim`-dimensional cube of side `n`.
#[must_use]
pub fn diag_indices(n: usize, ndim: usize) -> Vec<NdArray<usize>> {
    (0..ndim)
        .map(|_| NdArray::from_values((0..n).collect()))
        .collect()
}

/// `numpy.compress(condition, a, axis)`: the slices along `axis` where the condition holds (the flattened array for `None`).
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn compress<T: Clone>(
    condition: &[bool],
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    let picks: Vec<isize> = condition
        .iter()
        .enumerate()
        .filter(|(_, c)| **c)
        .map(|(i, _)| isize::try_from(i).unwrap_or(0))
        .collect();
    crate::manipulation::take(a, &picks, axis)
}

/// `numpy.unravel_index(indices, shape)`: one array of coordinates per axis for flat positions in C order.
///
/// # Errors
/// `ValueError` for an index outside the shape.
pub fn unravel_index(indices: &[usize], shape: &[usize]) -> Result<Vec<NdArray<usize>>> {
    let size: usize = shape.iter().product();
    if let Some(i) = indices.iter().find(|&&i| i >= size) {
        return Err(NumError::value(format!(
            "index {i} is out of bounds for array with size {size}"
        )));
    }
    Ok((0..shape.len())
        .map(|d| {
            let below: usize = shape[d + 1..].iter().product();
            NdArray::from_values(indices.iter().map(|&i| i / below % shape[d]).collect())
        })
        .collect())
}

/// `numpy.ravel_multi_index(multi_index, dims)`: the flat C-order positions of coordinates (one slice per axis).
///
/// # Errors
/// `ValueError` for a coordinate outside the dimensions or lists of different lengths.
pub fn ravel_multi_index(multi_index: &[&[usize]], dims: &[usize]) -> Result<NdArray<usize>> {
    if multi_index.len() != dims.len() {
        return Err(NumError::value(
            "parameter multi_index must be a sequence of length ".to_string()
                + &dims.len().to_string(),
        ));
    }
    let n = multi_index.first().map_or(0, |m| m.len());
    if multi_index.iter().any(|m| m.len() != n) {
        return Err(NumError::value(
            "all the coordinate arrays must have the same length",
        ));
    }
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut flat = 0;
        for (d, m) in multi_index.iter().enumerate() {
            if m[k] >= dims[d] {
                return Err(NumError::value("invalid entry in coordinates array"));
            }
            flat = flat * dims[d] + m[k];
        }
        out.push(flat);
    }
    Ok(NdArray::from_values(out))
}

/// `numpy.take_along_axis(a, indices, axis)`: picks along `axis` with an index array shaped like `a` off that axis.
///
/// # Errors
/// `IndexError` for an index out of bounds; `ValueError` if the shapes do not match; `AxisError`.
pub fn take_along_axis<T: Clone>(
    a: &NdArray<T>,
    indices: &NdArray<usize>,
    axis: isize,
) -> Result<NdArray<T>> {
    let nd = a.ndim();
    let ax = crate::ndarray::normalize_axis_public(axis, nd)?;
    if indices.ndim() != nd {
        return Err(NumError::value(
            "`indices` and `arr` must have the same number of dimensions",
        ));
    }
    let shape = along_shape(a.shape(), indices.shape(), ax)?;
    let picks = indices.broadcast_to(&shape)?;
    let picks = picks.c_data();
    let len = a.shape()[ax];
    // every index is checked first, so that the gathering loops have nothing but the copy to do
    if let Some(&pick) = picks.iter().find(|&&p| p >= len) {
        return Err(NumError::index(format!(
            "index {pick} is out of bounds for axis {ax} with size {len}"
        )));
    }
    let mut out = Vec::with_capacity(picks.len());
    if !picks.is_empty() {
        let mut base_shape = shape.clone();
        base_shape[ax] = len;
        let base = a.broadcast_to(&base_shape)?;
        let values = base.c_data();
        let inner: usize = shape[ax + 1..].iter().product();
        // one block of the axes from `ax` on for each position before it
        let blocks = picks
            .chunks_exact(shape[ax] * inner)
            .zip(values.chunks_exact(len * inner));
        for (block, values) in blocks {
            if inner == 1 {
                out.extend(block.iter().map(|&p| values[p].clone()));
            } else {
                for row in block.chunks_exact(inner) {
                    out.extend(
                        row.iter()
                            .enumerate()
                            .map(|(i, &p)| values[p * inner + i].clone()),
                    );
                }
            }
        }
    }
    NdArray::from_vec(out, &shape)
}

/// `numpy.diagonal(a, offset, axis1, axis2)`: a view.
///
/// # Errors
/// See [`NdArray::diagonal_axes`].
pub fn diagonal<T: Clone>(
    a: &NdArray<T>,
    offset: isize,
    axis1: isize,
    axis2: isize,
) -> Result<NdArray<T>> {
    a.diagonal_axes(offset, axis1, axis2)
}

/// `numpy.diag_indices_from(arr)`.
///
/// # Errors
/// `ValueError` unless `arr` has two or more dimensions of equal length.
pub fn diag_indices_from<T>(arr: &NdArray<T>) -> Result<Vec<NdArray<usize>>> {
    if arr.ndim() < 2 {
        return Err(NumError::value("input array must be at least 2-d"));
    }
    if arr.shape().iter().any(|&n| n != arr.shape()[0]) {
        return Err(NumError::value(
            "All dimensions of input must be of equal length",
        ));
    }
    Ok(diag_indices(arr.shape()[0], arr.ndim()))
}

/// `numpy.fill_diagonal(a, val, wrap)`.
///
/// # Errors
/// See [`NdArray::fill_diagonal`].
pub fn fill_diagonal<T: Clone>(a: &NdArray<T>, val: T, wrap: bool) -> Result<()> {
    a.fill_diagonal(val, wrap)
}

/// `numpy.put(a, ind, v)` (mode `raise`).
///
/// # Errors
/// See [`NdArray::put`].
pub fn put<T: Clone>(a: &NdArray<T>, ind: &[isize], v: &[T]) -> Result<()> {
    a.put(ind, v)
}

/// `numpy.putmask(a, mask, values)`.
///
/// # Errors
/// See [`NdArray::putmask`].
pub fn putmask<T: Clone>(a: &NdArray<T>, mask: &NdArray<bool>, values: &[T]) -> Result<()> {
    a.putmask(mask, values)
}

/// `numpy.place(arr, mask, vals)`.
///
/// # Errors
/// See [`NdArray::place`].
pub fn place<T: Clone>(arr: &NdArray<T>, mask: &NdArray<bool>, vals: &[T]) -> Result<()> {
    arr.place(mask, vals)
}

/// `numpy.ix_(*args)`: an open mesh from sequences, to index the cross product with.
///
/// # Errors
/// `ValueError` unless every argument is one-dimensional.
pub fn ix_<T: Clone>(args: &[&NdArray<T>]) -> Result<Vec<NdArray<T>>> {
    let n = args.len();
    args.iter()
        .enumerate()
        .map(|(k, a)| {
            if a.ndim() != 1 {
                return Err(NumError::value("Cross index must be 1 dimensional"));
            }
            let mut shape = vec![1_isize; n];
            shape[k] = isize::try_from(a.size()).unwrap_or(0);
            a.reshape(&shape)
        })
        .collect()
}

/// `numpy.mask_indices(n, mask_func, k)`: where `mask_func` (such as [`triu`]) leaves a non-zero in an `n` by `n` matrix of ones.
///
/// # Errors
/// Whatever `mask_func` returns.
pub fn mask_indices(
    n: usize,
    mask_func: impl Fn(&NdArray<i64>, isize) -> Result<NdArray<i64>>,
    k: isize,
) -> Result<(NdArray<usize>, NdArray<usize>)> {
    let masked = mask_func(&crate::ones::<i64>(&[n, n]), k)?;
    let mut hits = nonzero(&masked)?;
    let cols = hits
        .pop()
        .unwrap_or_else(|| NdArray::from_values(Vec::new()));
    let rows = hits
        .pop()
        .unwrap_or_else(|| NdArray::from_values(Vec::new()));
    Ok((rows, cols))
}

/// `numpy.select(condlist, choicelist, default)`: for each position the choice of the first condition that holds.
///
/// # Errors
/// `ValueError` for no conditions, lists of different lengths, or shapes that do not broadcast.
pub fn select<T: Clone>(
    condlist: &[&NdArray<bool>],
    choicelist: &[&NdArray<T>],
    default: T,
) -> Result<NdArray<T>> {
    if condlist.len() != choicelist.len() {
        return Err(NumError::value(
            "list of cases must be same length as list of conditions",
        ));
    }
    if condlist.is_empty() {
        return Err(NumError::value(
            "select with an empty condition list is not possible",
        ));
    }
    let mut shapes: Vec<&[usize]> = condlist.iter().map(|c| c.shape()).collect();
    shapes.extend(choicelist.iter().map(|c| c.shape()));
    let shape = broadcast_shapes(&shapes)?;
    let conds = condlist
        .iter()
        .map(|c| c.broadcast_to(&shape).map(|v| v.to_vec()))
        .collect::<Result<Vec<_>>>()?;
    let choices = choicelist
        .iter()
        .map(|c| c.broadcast_to(&shape).map(|v| v.to_vec()))
        .collect::<Result<Vec<_>>>()?;
    let size: usize = shape.iter().product();
    let data = (0..size)
        .map(|i| {
            conds
                .iter()
                .position(|c| c[i])
                .map_or_else(|| default.clone(), |k| choices[k][i].clone())
        })
        .collect();
    NdArray::from_vec(data, &shape)
}

/// `numpy.choose(a, choices, mode)`: element `i` comes from `choices[a[i]]`, all broadcast together.
///
/// # Errors
/// `ValueError` for no choices, an index out of range in `Raise` mode, or shapes that do not broadcast.
pub fn choose<T: Clone>(
    a: &NdArray<isize>,
    choices: &[&NdArray<T>],
    mode: Mode,
) -> Result<NdArray<T>> {
    if choices.is_empty() {
        return Err(NumError::value("0-length sequence."));
    }
    let mut shapes: Vec<&[usize]> = vec![a.shape()];
    shapes.extend(choices.iter().map(|c| c.shape()));
    let shape = broadcast_shapes(&shapes)?;
    let picks = a.broadcast_to(&shape)?.to_vec();
    let values = choices
        .iter()
        .map(|c| c.broadcast_to(&shape).map(|v| v.to_vec()))
        .collect::<Result<Vec<_>>>()?;
    let n = isize::try_from(choices.len()).unwrap_or(0);
    let data = picks
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let k = match mode {
                Mode::Raise if p < 0 || p >= n => {
                    return Err(NumError::value("invalid entry in choice array"));
                }
                Mode::Raise => p,
                Mode::Wrap => p.rem_euclid(n),
                Mode::Clip => p.clamp(0, n - 1),
            };
            Ok(values[usize::try_from(k).unwrap_or(0)][i].clone())
        })
        .collect::<Result<Vec<T>>>()?;
    NdArray::from_vec(data, &shape)
}

/// The shape both `indices` and `a` are broadcast to off `axis`, and `axis` itself as in `indices`.
fn along_shape(a_shape: &[usize], idx_shape: &[usize], ax: usize) -> Result<Vec<usize>> {
    let mut a_off = a_shape.to_vec();
    let mut i_off = idx_shape.to_vec();
    a_off.remove(ax);
    i_off.remove(ax);
    let mut shape = broadcast_shapes(&[&a_off, &i_off])?;
    shape.insert(ax, idx_shape[ax]);
    Ok(shape)
}

/// `numpy.put_along_axis(arr, indices, values, axis)`: sets `arr[..., indices, ...]` along `axis`.
///
/// # Errors
/// `IndexError` for an index out of bounds; `ValueError` if the shapes do not match; `AxisError`.
pub fn put_along_axis<T: Clone>(
    arr: &NdArray<T>,
    indices: &NdArray<isize>,
    values: &NdArray<T>,
    axis: isize,
) -> Result<()> {
    let nd = arr.ndim();
    let ax = crate::ndarray::normalize_axis_public(axis, nd)?;
    if indices.ndim() != nd {
        return Err(NumError::value(
            "`indices` and `arr` must have the same number of dimensions",
        ));
    }
    let shape = along_shape(arr.shape(), indices.shape(), ax)?;
    let picks = indices.broadcast_to(&shape)?.to_vec();
    let vals = values.broadcast_to(&shape)?.to_vec();
    let n = isize::try_from(arr.shape()[ax]).unwrap_or(0);
    let target = arr.view();
    let mut at = 0;
    let mut result = Ok(());
    let mut positions = Vec::with_capacity(picks.len());
    let _ = NdArray::<()>::from_fn(&shape, |ix| {
        let p = picks[at];
        at += 1;
        let j = if p < 0 { p + n } else { p };
        if j < 0 || j >= n {
            result = Err(NumError::index(format!(
                "index {p} is out of bounds for axis {ax} with size {n}"
            )));
        } else {
            let mut full: Vec<isize> = ix
                .iter()
                .map(|&i| isize::try_from(i).unwrap_or(0))
                .collect();
            full[ax] = j;
            for (d, f) in full.iter_mut().enumerate() {
                if d != ax && arr.shape()[d] == 1 {
                    *f = 0;
                }
            }
            positions.push(full);
        }
    });
    result?;
    for (pos, v) in positions.iter().zip(vals) {
        target.set(pos, v)?;
    }
    Ok(())
}

/// `numpy.shares_memory(a, b)`: whether the two arrays have an element of the buffer in common (exact).
#[must_use]
pub fn shares_memory<T, U>(a: &NdArray<T>, b: &NdArray<U>) -> bool {
    if !a.same_buffer(b) {
        return false;
    }
    let mut mine = a.offsets();
    mine.sort_unstable();
    b.offsets().iter().any(|o| mine.binary_search(o).is_ok())
}

/// `numpy.may_share_memory(a, b)`: whether the stretches of the buffer the two arrays span overlap (a quick bounds test).
#[must_use]
pub fn may_share_memory<T, U>(a: &NdArray<T>, b: &NdArray<U>) -> bool {
    if !a.same_buffer(b) {
        return false;
    }
    let (x, y) = (a.offsets(), b.offsets());
    match (
        x.iter().min().zip(x.iter().max()),
        y.iter().min().zip(y.iter().max()),
    ) {
        (Some((alo, ahi)), Some((blo, bhi))) => alo <= bhi && blo <= ahi,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The positions by the slow route: every element's multi-index from its flat position.
    fn reference<T: Zero + Clone>(a: &NdArray<T>) -> Vec<Vec<usize>> {
        let hits = argwhere(a);
        let n = hits.shape()[0];
        let data = hits.to_vec();
        (0..a.ndim())
            .map(|d| (0..n).map(|k| data[k * a.ndim() + d]).collect())
            .collect()
    }

    fn got<T: Zero + Clone>(a: &NdArray<T>) -> Vec<Vec<usize>> {
        nonzero(a).unwrap().iter().map(NdArray::to_vec).collect()
    }

    #[test]
    fn nonzero_matches_the_index_arithmetic() {
        let empty: NdArray<f64> = NdArray::from_values(vec![]);
        assert_eq!(got(&empty), vec![Vec::<usize>::new()]);
        let one = NdArray::from_values(vec![0.0]);
        assert_eq!(got(&one), vec![Vec::<usize>::new()]);
        let one = NdArray::from_values(vec![-0.0, f64::NAN, f64::INFINITY, 5e-324, 0.0, 2.0]);
        assert_eq!(got(&one), vec![vec![1, 2, 3, 5]]);
        let m = NdArray::from_vec((0..60).map(|i| f64::from(i % 3)).collect(), &[3, 4, 5]).unwrap();
        assert_eq!(got(&m), reference(&m));
        // a transposed view (not contiguous) and an array with a zero length axis
        assert_eq!(got(&m.t()), reference(&m.t()));
        let z: NdArray<i32> = NdArray::from_vec(vec![], &[0, 3]).unwrap();
        assert_eq!(got(&z), vec![Vec::<usize>::new(), Vec::new()]);
        let zero_d = NdArray::from_vec(vec![1], &[]).unwrap();
        assert!(nonzero(&zero_d).is_err());
    }
}

#[cfg(test)]
mod nonzero_position_tests {
    use super::*;

    #[test]
    fn positions_of_the_hits_without_a_branch() {
        for n in [0_usize, 1, 2, 7, 64, 1000] {
            for pattern in 0..4 {
                let v: Vec<f64> = (0..n)
                    .map(|i| match pattern {
                        0 => 0.0,
                        1 => 1.0,
                        2 => f64::from(u8::from(i % 3 == 0)),
                        _ => {
                            if i == n - 1 {
                                f64::NAN
                            } else {
                                0.0
                            }
                        }
                    })
                    .collect();
                let want: Vec<usize> = (0..n).filter(|&i| v[i] != 0.0).collect();
                assert_eq!(nonzero_positions(&v), want, "n {n} pattern {pattern}");
                let a = NdArray::from_values(v);
                assert_eq!(nonzero(&a).unwrap()[0].to_vec(), want);
                assert_eq!(crate::flatnonzero(&a).to_vec(), want);
            }
        }
        // -0.0 is zero
        assert!(nonzero_positions(&[-0.0, 0.0]).is_empty());
    }
}

#[cfg(test)]
mod where_and_pick_tests {
    use super::*;

    #[test]
    fn where_with_scalar_and_array_sides() {
        let c = NdArray::from_vec(vec![true, false, false, true], &[2, 2]).unwrap();
        let a = NdArray::from_vec(vec![1.0, f64::NAN, 3.0, -0.0], &[2, 2]).unwrap();
        let z = NdArray::from_vec(vec![9.0], &[]).unwrap();
        let bits = |v: NdArray<f64>| v.to_vec().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let want = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(r#where(&c, &a, &z).unwrap()),
            want(&[1.0, 9.0, 9.0, -0.0])
        );
        assert_eq!(
            bits(r#where(&c, &z, &a).unwrap()),
            want(&[9.0, f64::NAN, 3.0, 9.0])
        );
        assert_eq!(bits(r#where(&c, &z, &z).unwrap()), want(&[9.0; 4]));
        assert_eq!(
            bits(r#where(&c.t(), &a, &a.t()).unwrap()),
            want(&[1.0, 3.0, f64::NAN, -0.0])
        );
    }

    #[test]
    fn take_along_axis_on_views_and_bad_indices() {
        let a = NdArray::from_vec((0..6).collect::<Vec<i32>>(), &[2, 3]).unwrap();
        let ix = NdArray::from_vec(vec![2_usize, 0, 1, 1], &[2, 2]).unwrap();
        assert_eq!(take_along_axis(&a, &ix, 1).unwrap().to_vec(), [2, 0, 4, 4]);
        let ix = NdArray::from_vec(vec![1_usize, 0, 1], &[1, 3]).unwrap();
        assert_eq!(take_along_axis(&a, &ix, 0).unwrap().to_vec(), [3, 1, 5]);
        // a transposed array is read through its strides
        assert_eq!(
            take_along_axis(&a.t(), &ix.t(), 1).unwrap().to_vec(),
            [3, 1, 5]
        );
        let none = NdArray::from_vec(Vec::<usize>::new(), &[2, 0]).unwrap();
        assert_eq!(take_along_axis(&a, &none, 1).unwrap().shape(), &[2, 0]);
        let bad = NdArray::from_vec(vec![0_usize, 3], &[1, 2]).unwrap();
        assert!(take_along_axis(&a, &bad, 1).is_err());
    }
}
