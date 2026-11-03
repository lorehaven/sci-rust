//! Indexing routines: `nonzero`, `where`, `argwhere`, `indices`, `tril_indices`, `compress`, `unravel_index`, ...

use crate::error::{NumError, Result};
use crate::ndarray::{NdArray, broadcast_shapes};
use num_core::Zero;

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
    let hits = argwhere(a);
    let n = hits.shape()[0];
    let data = hits.to_vec();
    Ok((0..a.ndim())
        .map(|d| NdArray::from_values((0..n).map(|k| data[k * a.ndim() + d]).collect()))
        .collect())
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

/// `numpy.where(condition, x, y)`: `x` where the condition holds, `y` elsewhere, all three broadcast together.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn r#where<T: Clone>(
    condition: &NdArray<bool>,
    x: &NdArray<T>,
    y: &NdArray<T>,
) -> Result<NdArray<T>> {
    let shape = broadcast_shapes(&[condition.shape(), x.shape(), y.shape()])?;
    let (c, x, y) = (
        condition.broadcast_to(&shape)?.to_vec(),
        x.broadcast_to(&shape)?.to_vec(),
        y.broadcast_to(&shape)?.to_vec(),
    );
    let data = c
        .into_iter()
        .zip(x.into_iter().zip(y))
        .map(|(c, (x, y))| if c { x } else { y })
        .collect();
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
    let ax = {
        let n = isize::try_from(nd).unwrap_or(0);
        let x = if axis < 0 { axis + n } else { axis };
        if x < 0 || x >= n {
            return Err(NumError::axis(axis, nd));
        }
        usize::try_from(x).unwrap_or(0)
    };
    if indices.ndim() != nd {
        return Err(NumError::value(
            "`indices` and `arr` must have the same number of dimensions",
        ));
    }
    let values = a.to_vec();
    let picks = indices.to_vec();
    let strides = crate::ndarray::c_strides_of(a.shape());
    let mut error = None;
    let mut at = 0;
    let out = NdArray::from_fn(indices.shape(), |ix| {
        let pick = picks[at];
        at += 1;
        if pick >= a.shape()[ax] {
            error = Some(NumError::index(format!(
                "index {pick} is out of bounds for axis {ax} with size {}",
                a.shape()[ax]
            )));
            return values[0].clone();
        }
        let offset: usize = ix
            .iter()
            .enumerate()
            .map(|(d, &i)| {
                (if d == ax {
                    pick
                } else {
                    i.min(a.shape()[d].saturating_sub(1))
                }) * usize::try_from(strides[d]).unwrap_or(0)
            })
            .sum();
        values[offset].clone()
    });
    error.map_or(Ok(out), Err)
}
