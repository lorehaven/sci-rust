//! Indexing: single elements and basic slicing (views).

use std::ops::{Range, RangeFrom, RangeFull, RangeTo};

use super::NdArray;
use crate::error::{NumError, Result};

/// One part of an index expression: `a[1, :, None, ...]` is `[Idx::at(1), Idx::all(), Idx::new_axis(), Idx::ellipsis()]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Idx {
    /// An integer: picks that position and drops the axis. Negative counts from the end.
    At(isize),
    /// `start:stop:step`, each optional.
    Range {
        /// Start, or the first element (the last for a negative step).
        start: Option<isize>,
        /// Stop, excluded.
        stop: Option<isize>,
        /// Step; zero is a `ValueError`.
        step: Option<isize>,
    },
    /// `None` / `numpy.newaxis`: a new axis of length one.
    NewAxis,
    /// `...`: as many `:` as it takes.
    Ellipsis,
}

impl Idx {
    /// An integer index.
    #[must_use]
    pub const fn at(i: isize) -> Self {
        Self::At(i)
    }

    /// `:`
    #[must_use]
    pub const fn all() -> Self {
        Self::Range {
            start: None,
            stop: None,
            step: None,
        }
    }

    /// `start:stop`
    #[must_use]
    pub const fn range(start: isize, stop: isize) -> Self {
        Self::Range {
            start: Some(start),
            stop: Some(stop),
            step: None,
        }
    }

    /// `start:stop:step`, each optional.
    #[must_use]
    pub const fn slice(start: Option<isize>, stop: Option<isize>, step: Option<isize>) -> Self {
        Self::Range { start, stop, step }
    }

    /// `numpy.newaxis`
    #[must_use]
    pub const fn new_axis() -> Self {
        Self::NewAxis
    }

    /// `...`
    #[must_use]
    pub const fn ellipsis() -> Self {
        Self::Ellipsis
    }

    /// The same slice with a step: `Idx::all().by(-1)` is `::-1`. An integer index is unchanged.
    #[must_use]
    pub const fn by(self, step: isize) -> Self {
        match self {
            Self::Range { start, stop, .. } => Self::Range {
                start,
                stop,
                step: Some(step),
            },
            other => other,
        }
    }
}

impl From<isize> for Idx {
    fn from(i: isize) -> Self {
        Self::At(i)
    }
}

impl From<i32> for Idx {
    fn from(i: i32) -> Self {
        Self::At(i as isize)
    }
}

impl From<Range<isize>> for Idx {
    fn from(r: Range<isize>) -> Self {
        Self::range(r.start, r.end)
    }
}

impl From<RangeFrom<isize>> for Idx {
    fn from(r: RangeFrom<isize>) -> Self {
        Self::slice(Some(r.start), None, None)
    }
}

impl From<RangeTo<isize>> for Idx {
    fn from(r: RangeTo<isize>) -> Self {
        Self::slice(None, Some(r.end), None)
    }
}

impl From<RangeFull> for Idx {
    fn from(_: RangeFull) -> Self {
        Self::all()
    }
}

/// `(start, count, step)` of a slice laid on an axis of length `len` (`PySlice_AdjustIndices`).
fn resolve(
    start: Option<isize>,
    stop: Option<isize>,
    step: Option<isize>,
    len: usize,
) -> Result<(isize, usize, isize)> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err(NumError::value("slice step cannot be zero"));
    }
    let len = isize::try_from(len).unwrap_or(isize::MAX);
    let (lower, upper) = if step < 0 { (-1, len - 1) } else { (0, len) };
    let adjust = |bound: Option<isize>, default: isize| match bound {
        None => default,
        Some(b) if b < 0 => (b + len).max(lower),
        Some(b) => b.min(upper),
    };
    let start = adjust(start, if step < 0 { upper } else { lower });
    let stop = adjust(stop, if step < 0 { lower } else { upper });
    let count = if step < 0 {
        if stop < start {
            (start - stop - 1) / -step + 1
        } else {
            0
        }
    } else if start < stop {
        (stop - start - 1) / step + 1
    } else {
        0
    };
    Ok((start, usize::try_from(count).unwrap_or(0), step))
}

impl<T> NdArray<T> {
    /// The position in the buffer of the element at `index`.
    fn locate(&self, index: &[isize]) -> Result<usize> {
        if index.len() > self.ndim() {
            return Err(NumError::index(format!(
                "too many indices for array: array is {}-dimensional, but {} were indexed",
                self.ndim(),
                index.len()
            )));
        }
        if index.len() < self.ndim() {
            return Err(NumError::index(format!(
                "index needs {} indices, {} given (a smaller index selects a sub-array: use `slice`)",
                self.ndim(),
                index.len()
            )));
        }
        let mut position = isize::try_from(self.offset).unwrap_or(isize::MAX);
        for (axis, (&i, (&n, &stride))) in index
            .iter()
            .zip(self.shape.iter().zip(&self.strides))
            .enumerate()
        {
            let len = isize::try_from(n).unwrap_or(isize::MAX);
            let j = if i < 0 { i + len } else { i };
            if j < 0 || j >= len {
                return Err(NumError::index(format!(
                    "index {i} is out of bounds for axis {axis} with size {n}"
                )));
            }
            position += j * stride;
        }
        Ok(usize::try_from(position).unwrap_or(0))
    }

    /// `a[i, j, ...]` for a full index: the element.
    ///
    /// # Errors
    /// `IndexError` if the index is out of bounds or has the wrong number of parts.
    pub fn get(&self, index: &[isize]) -> Result<T>
    where
        T: Clone,
    {
        let at = self.locate(index)?;
        Ok(self.buf.borrow()[at].clone())
    }

    /// `a[i, j, ...] = value`. It takes `&self`: the buffer is shared with the views of it, as in NumPy.
    ///
    /// # Errors
    /// `IndexError` if the index is out of bounds or has the wrong number of parts.
    pub fn set(&self, index: &[isize], value: T) -> Result<()> {
        self.ensure_writeable()?;
        let at = self.locate(index)?;
        self.buf.borrow_mut()[at] = value;
        Ok(())
    }

    /// `a[index]` for basic indexing (integers, slices, `newaxis`, `...`): a *view*.
    ///
    /// # Errors
    /// `IndexError` for too many indices, an integer out of bounds or a second `...`; `ValueError` for a zero step.
    pub fn slice(&self, index: &[Idx]) -> Result<Self> {
        let consumed = index
            .iter()
            .filter(|i| matches!(i, Idx::At(_) | Idx::Range { .. }))
            .count();
        if consumed > self.ndim() {
            return Err(NumError::index(format!(
                "too many indices for array: array is {}-dimensional, but {consumed} were indexed",
                self.ndim()
            )));
        }
        if index.iter().filter(|i| matches!(i, Idx::Ellipsis)).count() > 1 {
            return Err(NumError::index(
                "an index can only have a single ellipsis ('...')",
            ));
        }
        let mut shape = Vec::new();
        let mut strides = Vec::new();
        let mut offset = isize::try_from(self.offset).unwrap_or(isize::MAX);
        let mut axis = 0;
        for part in index {
            match *part {
                Idx::NewAxis => {
                    shape.push(1);
                    strides.push(0);
                }
                Idx::Ellipsis => {
                    for _ in 0..self.ndim() - consumed {
                        shape.push(self.shape[axis]);
                        strides.push(self.strides[axis]);
                        axis += 1;
                    }
                }
                Idx::At(i) => {
                    let n = self.shape[axis];
                    let len = isize::try_from(n).unwrap_or(isize::MAX);
                    let j = if i < 0 { i + len } else { i };
                    if j < 0 || j >= len {
                        return Err(NumError::index(format!(
                            "index {i} is out of bounds for axis {axis} with size {n}"
                        )));
                    }
                    offset += j * self.strides[axis];
                    axis += 1;
                }
                Idx::Range { start, stop, step } => {
                    let (first, count, step) = resolve(start, stop, step, self.shape[axis])?;
                    if count > 0 {
                        offset += first * self.strides[axis];
                    }
                    shape.push(count);
                    strides.push(self.strides[axis] * step);
                    axis += 1;
                }
            }
        }
        while axis < self.ndim() {
            shape.push(self.shape[axis]);
            strides.push(self.strides[axis]);
            axis += 1;
        }
        Ok(self.with_layout(shape, strides, usize::try_from(offset).unwrap_or(0)))
    }

    /// `a[index] = other`: `other` is broadcast to the selection and copied into it.
    ///
    /// # Errors
    /// The errors of [`NdArray::slice`], and `ValueError` if `other` does not broadcast to the selection.
    pub fn assign_at(&self, index: &[Idx], other: &Self) -> Result<()>
    where
        T: Clone,
    {
        self.slice(index)?.assign(other)
    }

    /// `a[...] = other`: `other` is broadcast to this shape and copied in (also when it is a view of this array).
    ///
    /// # Errors
    /// `ValueError` if `other` does not broadcast to this shape.
    pub fn assign(&self, other: &Self) -> Result<()>
    where
        T: Clone,
    {
        self.ensure_writeable()?;
        let values = other.broadcast_to(&self.shape)?.to_vec();
        let mut buf = self.buf.borrow_mut();
        for (o, v) in self.offsets().into_iter().zip(values) {
            buf[o] = v;
        }
        Ok(())
    }
}

impl<T: Clone> NdArray<T> {
    /// `a.diagonal(offset)` of the first two axes.
    ///
    /// # Errors
    /// `ValueError` for fewer than two dimensions.
    pub fn diagonal(&self, offset: isize) -> Result<Self> {
        self.diagonal_axes(offset, 0, 1)
    }

    /// `a.diagonal(offset, axis1, axis2)`: a view; the two axes are replaced by the diagonal, as the last axis.
    ///
    /// # Errors
    /// `ValueError` for fewer than two dimensions or the same axis twice; `AxisError`.
    pub fn diagonal_axes(&self, offset: isize, axis1: isize, axis2: isize) -> Result<Self> {
        if self.ndim() < 2 {
            return Err(NumError::value(
                "diag requires an array of at least two dimensions",
            ));
        }
        let (a1, a2) = (
            super::shape::normalize_axis(axis1, self.ndim())?,
            super::shape::normalize_axis(axis2, self.ndim())?,
        );
        if a1 == a2 {
            return Err(NumError::value("axis1 and axis2 cannot be the same"));
        }
        let (n, m) = (
            isize::try_from(self.shape[a1]).unwrap_or(0),
            isize::try_from(self.shape[a2]).unwrap_or(0),
        );
        let (i0, j0) = if offset >= 0 {
            (0, offset)
        } else {
            (-offset, 0)
        };
        let count = (n - i0).min(m - j0).max(0);
        let start = if count > 0 {
            i0 * self.strides[a1] + j0 * self.strides[a2]
        } else {
            0
        };
        let keep: Vec<usize> = (0..self.ndim()).filter(|&d| d != a1 && d != a2).collect();
        let mut shape: Vec<usize> = keep.iter().map(|&d| self.shape[d]).collect();
        let mut strides: Vec<isize> = keep.iter().map(|&d| self.strides[d]).collect();
        shape.push(usize::try_from(count).unwrap_or(0));
        strides.push(self.strides[a1] + self.strides[a2]);
        Ok(self.with_layout(
            shape,
            strides,
            usize::try_from(isize::try_from(self.offset).unwrap_or(0) + start).unwrap_or(0),
        ))
    }
}

impl<T: Clone> NdArray<T> {
    /// `numpy.put(a, indices, values)`: sets the elements at these positions of the flattened array; `values` repeat if
    /// there are fewer than indices.
    ///
    /// # Errors
    /// `IndexError` for an index out of bounds; `ValueError` for no values.
    pub fn put(&self, indices: &[isize], values: &[T]) -> Result<()> {
        self.ensure_writeable()?;
        if values.is_empty() && !indices.is_empty() {
            return Err(NumError::value("cannot replace elements of an empty array"));
        }
        let offsets = self.offsets();
        let n = isize::try_from(offsets.len()).unwrap_or(0);
        let mut buf = self.buf.borrow_mut();
        for (k, &i) in indices.iter().enumerate() {
            let j = if i < 0 { i + n } else { i };
            if j < 0 || j >= n {
                return Err(NumError::index(format!(
                    "index {i} is out of bounds for axis 0 with size {n}"
                )));
            }
            buf[offsets[usize::try_from(j).unwrap_or(0)]] = values[k % values.len()].clone();
        }
        Ok(())
    }

    /// `numpy.putmask(a, mask, values)`: where `mask` is true the elements take `values` (repeated), in order.
    ///
    /// # Errors
    /// `ValueError` if the mask has another shape or there are no values.
    pub fn putmask(&self, mask: &NdArray<bool>, values: &[T]) -> Result<()> {
        self.ensure_writeable()?;
        if mask.shape() != self.shape() {
            return Err(NumError::value(
                "putmask: mask and data must be the same size",
            ));
        }
        if values.is_empty() {
            return Err(NumError::value("putmask: values must not be empty"));
        }
        let offsets = self.offsets();
        let mut buf = self.buf.borrow_mut();
        for (k, (&o, &m)) in offsets.iter().zip(&mask.to_vec()).enumerate() {
            if m {
                buf[o] = values[k % values.len()].clone();
            }
        }
        Ok(())
    }

    /// `numpy.fill_diagonal(a, value, wrap)`: the main diagonal (all indices equal) of an array of two or more dimensions.
    /// `wrap` carries on below a tall matrix's square part, after a row of gap, as NumPy does.
    ///
    /// # Errors
    /// `ValueError` for fewer than two dimensions, or more than two with unequal lengths.
    pub fn fill_diagonal(&self, value: T, wrap: bool) -> Result<()> {
        self.ensure_writeable()?;
        let nd = self.ndim();
        if nd < 2 {
            return Err(NumError::value("array must be at least 2-d"));
        }
        let (step, end) = if nd == 2 {
            let cols = self.shape[1];
            (
                cols + 1,
                if wrap {
                    self.size()
                } else {
                    self.size().min(cols * cols)
                },
            )
        } else {
            if self.shape.iter().any(|&n| n != self.shape[0]) {
                return Err(NumError::value(
                    "All dimensions of input must be of equal length",
                ));
            }
            let n = self.shape[0];
            (
                (0..nd).map(|d| n.pow(u32::try_from(d).unwrap_or(0))).sum(),
                self.size(),
            )
        };
        let offsets = self.offsets();
        let mut buf = self.buf.borrow_mut();
        for p in (0..end).step_by(step.max(1)) {
            buf[offsets[p]] = value.clone();
        }
        Ok(())
    }

    /// `numpy.place(arr, mask, vals)`: where `mask` is true the elements take `vals` in turn (repeated).
    ///
    /// # Errors
    /// `ValueError` if the mask has another size, or there are no values to place.
    pub fn place(&self, mask: &NdArray<bool>, values: &[T]) -> Result<()> {
        self.ensure_writeable()?;
        if mask.size() != self.size() {
            return Err(NumError::value(
                "place: mask and data must be the same size",
            ));
        }
        let flags = mask.to_vec();
        if values.is_empty() {
            return if flags.iter().any(|&m| m) {
                Err(NumError::value("Cannot insert from an empty array!"))
            } else {
                Ok(())
            };
        }
        let offsets = self.offsets();
        let mut buf = self.buf.borrow_mut();
        let mut k = 0;
        for (&o, m) in offsets.iter().zip(flags) {
            if m {
                buf[o] = values[k % values.len()].clone();
                k += 1;
            }
        }
        Ok(())
    }
}
