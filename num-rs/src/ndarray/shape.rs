//! Changing the shape: `reshape`, `transpose`, `squeeze`, `broadcast_to` and the like.

use super::{NdArray, c_strides, shape_repr};
use crate::error::{NumError, Result};

/// `axis` (negative from the end) as a position in `0..ndim`.
pub(crate) fn normalize_axis(axis: isize, ndim: usize) -> Result<usize> {
    let n = isize::try_from(ndim).unwrap_or(isize::MAX);
    let a = if axis < 0 { axis + n } else { axis };
    if a < 0 || a >= n {
        return Err(NumError::axis(axis, ndim));
    }
    Ok(usize::try_from(a).unwrap_or(0))
}

impl<T> NdArray<T> {
    /// `a.reshape(shape)`: one entry may be `-1`, to be worked out. A contiguous array gives a view, any other a copy.
    ///
    /// # Errors
    /// `ValueError` if the sizes do not match or more than one entry is `-1`.
    pub fn reshape(&self, shape: &[isize]) -> Result<Self>
    where
        T: Clone,
    {
        let size = self.size();
        let unknown = shape.iter().filter(|&&n| n < 0).count();
        if unknown > 1 || shape.iter().any(|&n| n < -1) {
            return Err(NumError::value("can only specify one unknown dimension"));
        }
        let known: usize = shape
            .iter()
            .filter(|&&n| n >= 0)
            .map(|&n| usize::try_from(n).unwrap_or(0))
            .product();
        let target: Vec<usize> = shape
            .iter()
            .map(|&n| match usize::try_from(n) {
                Ok(n) => Some(n),
                Err(_) if known != 0 && size.is_multiple_of(known) => Some(size / known),
                Err(_) => None,
            })
            .collect::<Option<_>>()
            .ok_or_else(|| {
                NumError::value(format!(
                    "cannot reshape array of size {size} into shape {}",
                    shape_repr(
                        &shape
                            .iter()
                            .map(|&n| usize::try_from(n).unwrap_or(0))
                            .collect::<Vec<_>>()
                    )
                ))
            })?;
        if target.iter().product::<usize>() != size {
            return Err(NumError::value(format!(
                "cannot reshape array of size {size} into shape {}",
                shape_repr(&target)
            )));
        }
        if self.is_c_contiguous() {
            Ok(self.with_layout(target.clone(), c_strides(&target), self.offset))
        } else {
            Self::from_vec(self.to_vec(), &target)
        }
    }

    /// `a.ravel()`: one dimension, a view if the array is contiguous.
    #[must_use]
    pub fn ravel(&self) -> Self
    where
        T: Clone,
    {
        self.reshape(&[-1])
            .unwrap_or_else(|_| unreachable!("any array can be flattened"))
    }

    /// `a.flatten()`: a one-dimensional copy.
    #[must_use]
    pub fn flatten(&self) -> Self
    where
        T: Clone,
    {
        Self::from_values(self.to_vec())
    }

    /// `a.transpose(axes)`: the axes permuted (reversed for `None`), a view.
    ///
    /// # Errors
    /// `ValueError` if `axes` is not a permutation of the axes; `AxisError` if one is out of range.
    pub fn transpose(&self, axes: Option<&[isize]>) -> Result<Self> {
        let nd = self.ndim();
        let order: Vec<usize> = match axes {
            None => (0..nd).rev().collect(),
            Some(axes) => {
                if axes.len() != nd {
                    return Err(NumError::value("axes don't match array"));
                }
                let mut order = Vec::with_capacity(nd);
                for &a in axes {
                    let a = normalize_axis(a, nd)?;
                    if order.contains(&a) {
                        return Err(NumError::value("repeated axis in transpose"));
                    }
                    order.push(a);
                }
                order
            }
        };
        let shape = order.iter().map(|&a| self.shape[a]).collect();
        let strides = order.iter().map(|&a| self.strides[a]).collect();
        Ok(self.with_layout(shape, strides, self.offset))
    }

    /// `a.T`: the axes reversed, a view.
    #[must_use]
    pub fn t(&self) -> Self {
        self.transpose(None)
            .unwrap_or_else(|_| unreachable!("no axes given"))
    }

    /// `a.swapaxes(axis1, axis2)`, a view.
    ///
    /// # Errors
    /// `AxisError` if an axis is out of range.
    pub fn swapaxes(&self, axis1: isize, axis2: isize) -> Result<Self> {
        let (i, j) = (
            normalize_axis(axis1, self.ndim())?,
            normalize_axis(axis2, self.ndim())?,
        );
        let mut order: Vec<isize> = (0..self.ndim())
            .map(|a| isize::try_from(a).unwrap_or(0))
            .collect();
        order.swap(i, j);
        self.transpose(Some(&order))
    }

    /// `numpy.moveaxis(a, source, destination)`, a view.
    ///
    /// # Errors
    /// `AxisError` for an axis out of range; `ValueError` if `source` and `destination` differ in length or repeat an axis.
    pub fn moveaxis(&self, source: &[isize], destination: &[isize]) -> Result<Self> {
        let nd = self.ndim();
        if source.len() != destination.len() {
            return Err(NumError::value(
                "`source` and `destination` arguments must have the same number of elements",
            ));
        }
        let src = source
            .iter()
            .map(|&a| normalize_axis(a, nd))
            .collect::<Result<Vec<_>>>()?;
        let dst = destination
            .iter()
            .map(|&a| normalize_axis(a, nd))
            .collect::<Result<Vec<_>>>()?;
        for list in [&src, &dst] {
            if list.iter().enumerate().any(|(k, a)| list[..k].contains(a)) {
                return Err(NumError::value(
                    "repeated axis in `source` or `destination` argument",
                ));
            }
        }
        let mut order: Vec<usize> = (0..nd).filter(|a| !src.contains(a)).collect();
        let mut placed: Vec<(usize, usize)> = dst.into_iter().zip(src).collect();
        placed.sort_unstable();
        for (d, s) in placed {
            order.insert(d, s);
        }
        let order: Vec<isize> = order
            .into_iter()
            .map(|a| isize::try_from(a).unwrap_or(0))
            .collect();
        self.transpose(Some(&order))
    }

    /// `a.squeeze(axis)`: the axes of length one removed (all of them, or just `axis`), a view.
    ///
    /// # Errors
    /// `AxisError` for an axis out of range; `ValueError` if `axis` is not of length one.
    pub fn squeeze(&self, axis: Option<isize>) -> Result<Self> {
        let keep: Vec<usize> = match axis {
            None => (0..self.ndim()).filter(|&a| self.shape[a] != 1).collect(),
            Some(axis) => {
                let axis = normalize_axis(axis, self.ndim())?;
                if self.shape[axis] != 1 {
                    return Err(NumError::value(
                        "cannot select an axis to squeeze out which has size not equal to one",
                    ));
                }
                (0..self.ndim()).filter(|&a| a != axis).collect()
            }
        };
        Ok(self.with_layout(
            keep.iter().map(|&a| self.shape[a]).collect(),
            keep.iter().map(|&a| self.strides[a]).collect(),
            self.offset,
        ))
    }

    /// `numpy.expand_dims(a, axis)`: a new axis of length one at `axis`, a view.
    ///
    /// # Errors
    /// `AxisError` if `axis` is outside `-(ndim + 1)..=ndim`.
    pub fn expand_dims(&self, axis: isize) -> Result<Self> {
        let at = normalize_axis(axis, self.ndim() + 1)?;
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        shape.insert(at, 1);
        strides.insert(at, 0);
        Ok(self.with_layout(shape, strides, self.offset))
    }

    /// `numpy.broadcast_to(a, shape)`: a read-mostly view in which length-one axes (and new leading axes) repeat.
    ///
    /// # Errors
    /// `ValueError` if the array cannot be broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        let nd = shape.len();
        let fail = || {
            NumError::value(format!(
                "operands could not be broadcast together with remapped shapes [original->remapped]: {}  and requested shape {}",
                shape_repr(&self.shape),
                shape_repr(shape)
            ))
        };
        if self.ndim() > nd {
            return Err(NumError::value(
                "input operand has more dimensions than allowed by the axis remapping",
            ));
        }
        let lead = nd - self.ndim();
        let mut strides = vec![0_isize; nd];
        for a in 0..self.ndim() {
            let (have, want) = (self.shape[a], shape[lead + a]);
            if have == want {
                strides[lead + a] = self.strides[a];
            } else if have != 1 {
                return Err(fail());
            }
        }
        Ok(self.with_layout(shape.to_vec(), strides, self.offset))
    }
}
