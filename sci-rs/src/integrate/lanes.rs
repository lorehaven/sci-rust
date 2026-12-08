//! Applying a one-dimensional rule along an axis of an array.

use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

pub(super) fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The axis as an index, or an `AxisError`.
pub(super) fn axis_index(axis: isize, ndim: usize) -> Result<usize> {
    let ax = if axis < 0 { axis + ndim as isize } else { axis };
    if ax < 0 || ax >= ndim as isize {
        return Err(NumError::new(
            ErrorKind::Axis,
            format!("axis {axis} is out of bounds for array of dimension {ndim}"),
        ));
    }
    Ok(ax as usize)
}

/// Maps every lane of `y` along `axis` to a lane of `out_len` values (`None` drops the axis, the lane giving one value).
pub(super) fn map_lanes(
    y: &NdArray<f64>,
    axis: isize,
    out_len: Option<usize>,
    f: impl Fn(&[f64]) -> Result<Vec<f64>>,
) -> Result<NdArray<f64>> {
    let nd = y.ndim();
    let ax = axis_index(axis, nd)?;
    // the lanes of the last axis are contiguous already; any other axis is gathered by the one copy of `to_vec`
    let moved = y.moveaxis(&[ax as isize], &[-1])?;
    let len = moved.shape()[nd - 1];
    let flat = moved.to_vec();
    let mut out = Vec::new();
    if len == 0 {
        out.extend(f(&[])?);
    } else {
        for chunk in flat.chunks(len) {
            out.extend(f(chunk)?);
        }
    }
    let mut shape: Vec<usize> = moved.shape()[..nd - 1].to_vec();
    match out_len {
        None => NdArray::from_vec(out, &shape),
        Some(m) => {
            shape.push(m);
            if ax == nd - 1 {
                return NdArray::from_vec(out, &shape);
            }
            NdArray::from_vec(out, &shape)?
                .moveaxis(&[-1], &[ax as isize])
                .map(|v| v.copy())
        }
    }
}
