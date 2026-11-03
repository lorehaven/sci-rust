//! Slices: `a[start:stop:step]`, `a[start:stop:step] = values` and `del a[start:stop:step]`.

use std::ops::{Range, RangeFrom, RangeFull, RangeTo};

use crate::array::PythonArray;
use crate::error::{ListError, Result};
use crate::index::PyInt;

/// The three parts of a Python slice, each optional.
///
/// Build one from a Rust range (`1..3`, `..3`, `-3..`, `..`), or with [`Slice::new`], and give it a step with
/// [`Slice::by`]:
///
/// ```
/// use python_array::prelude::*;
///
/// let a = list![1, 2, 3, 4, 5];
/// assert_eq!(a.slice(1..3).unwrap(), list![2, 3]);                   // a[1:3]
/// assert_eq!(a.slice(-2..).unwrap(), list![4, 5]);                   // a[-2:]
/// assert_eq!(a.slice(Slice::all().by(-1)).unwrap(), list![5, 4, 3, 2, 1]);   // a[::-1]
/// assert_eq!(a.slice(Slice::all().by(2)).unwrap(), list![1, 3, 5]);  // a[::2]
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slice {
    /// Where it starts (`None`: the first element, or the last for a negative step).
    pub start: Option<isize>,
    /// Where it stops, excluded (`None`: the end, or the beginning for a negative step).
    pub stop: Option<isize>,
    /// The step (`None`: 1). Zero is a `ValueError`.
    pub step: Option<isize>,
}

impl Slice {
    /// `start:stop:step`, each as given.
    #[must_use]
    pub const fn new(start: Option<isize>, stop: Option<isize>, step: Option<isize>) -> Self {
        Self { start, stop, step }
    }

    /// `:`, the whole list.
    #[must_use]
    pub const fn all() -> Self {
        Self::new(None, None, None)
    }

    /// The same slice with this step: `Slice::all().by(-1)` is `::-1`.
    #[must_use]
    pub fn by<N: PyInt>(self, step: N) -> Self {
        Self {
            step: Some(step.to_isize()),
            ..self
        }
    }

    /// The elements this slice selects out of a list of `len` elements, as `CPython` works them out
    /// (`PySlice_Unpack` and `PySlice_AdjustIndices`).
    pub(crate) fn resolve(&self, len: usize) -> Result<Resolved> {
        let step = self.step.unwrap_or(1);
        if step == 0 {
            return Err(ListError::value("slice step cannot be zero"));
        }
        let len = isize::try_from(len).unwrap_or(isize::MAX);
        let (lower, upper) = if step < 0 { (-1, len - 1) } else { (0, len) };
        let adjust = |bound: Option<isize>, default: isize| match bound {
            None => default,
            Some(b) if b < 0 => (b + len).max(lower),
            Some(b) => b.min(upper),
        };
        let start = adjust(self.start, if step < 0 { upper } else { lower });
        let stop = adjust(self.stop, if step < 0 { lower } else { upper });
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
        Ok(Resolved {
            start,
            stop,
            step,
            count: usize::try_from(count).unwrap_or(0),
        })
    }
}

/// A slice laid on a list of a known length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Resolved {
    pub(crate) start: isize,
    pub(crate) stop: isize,
    pub(crate) step: isize,
    pub(crate) count: usize,
}

impl Resolved {
    /// The positions it selects, in order.
    pub(crate) fn positions(self) -> impl Iterator<Item = usize> {
        (0..self.count).filter_map(move |k| {
            let k = isize::try_from(k).ok()?;
            usize::try_from(self.start + k * self.step).ok()
        })
    }
}

impl<N: PyInt> From<Range<N>> for Slice {
    fn from(r: Range<N>) -> Self {
        Self::new(Some(r.start.to_isize()), Some(r.end.to_isize()), None)
    }
}

impl<N: PyInt> From<RangeFrom<N>> for Slice {
    fn from(r: RangeFrom<N>) -> Self {
        Self::new(Some(r.start.to_isize()), None, None)
    }
}

impl<N: PyInt> From<RangeTo<N>> for Slice {
    fn from(r: RangeTo<N>) -> Self {
        Self::new(None, Some(r.end.to_isize()), None)
    }
}

impl From<RangeFull> for Slice {
    fn from(_: RangeFull) -> Self {
        Self::all()
    }
}

impl<T> PythonArray<T> {
    /// `a[start:stop:step]`: a new list of the selected elements.
    ///
    /// # Errors
    /// `ValueError` if the step is zero.
    pub fn slice(&self, slice: impl Into<Slice>) -> Result<Self>
    where
        T: Clone,
    {
        let at = slice.into().resolve(self.len())?;
        Ok(at.positions().map(|p| self.data[p].clone()).collect())
    }

    /// `a[start:stop:step] = values`.
    ///
    /// With a step of 1 the selected elements are replaced by `values`, whatever their number, and the list grows or
    /// shrinks. With any other step the number of `values` must equal the number of elements selected.
    ///
    /// # Errors
    /// `ValueError` if the step is zero, or the step is not 1 and the sizes differ.
    pub fn set_slice<I: IntoIterator<Item = T>>(
        &mut self,
        slice: impl Into<Slice>,
        values: I,
    ) -> Result<()> {
        let at = slice.into().resolve(self.len())?;
        let values: Vec<T> = values.into_iter().collect();
        if at.step == 1 {
            let start = usize::try_from(at.start).unwrap_or(0);
            let stop = usize::try_from(at.stop).unwrap_or(0).max(start);
            drop(self.data.splice(start..stop, values));
            return Ok(());
        }
        if values.len() != at.count {
            return Err(ListError::value(format!(
                "attempt to assign sequence of size {} to extended slice of size {}",
                values.len(),
                at.count
            )));
        }
        for (p, v) in at.positions().zip(values) {
            self.data[p] = v;
        }
        Ok(())
    }

    /// `del a[start:stop:step]`.
    ///
    /// # Errors
    /// `ValueError` if the step is zero.
    pub fn del_slice(&mut self, slice: impl Into<Slice>) -> Result<()> {
        let at = slice.into().resolve(self.len())?;
        if at.count == 0 {
            return Ok(());
        }
        if at.step == 1 {
            let start = usize::try_from(at.start).unwrap_or(0);
            let stop = usize::try_from(at.stop).unwrap_or(0);
            self.data.drain(start..stop);
            return Ok(());
        }
        let mut keep = vec![true; self.len()];
        for p in at.positions() {
            keep[p] = false;
        }
        let mut next = 0;
        self.data.retain(|_| {
            next += 1;
            keep[next - 1]
        });
        Ok(())
    }
}
