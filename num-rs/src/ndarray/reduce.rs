//! Reductions along an axis: `sum`, `prod`, `min`, `max`, `argmin`, `argmax`, `mean`, `any`, `all`.

use std::ops::{Add, Mul};

use super::NdArray;
use super::shape::normalize_axis;
use crate::error::{NumError, Result};
use num_core::{One, Zero};

impl<T: Clone> NdArray<T> {
    /// The array as rows along `axis` (`None`: one row of everything) and the shape that is left.
    pub(crate) fn lanes(&self, axis: Option<isize>) -> Result<(Vec<usize>, Vec<Vec<T>>)> {
        match axis {
            None => Ok((Vec::new(), vec![self.to_vec()])),
            Some(axis) => {
                let axis = normalize_axis(axis, self.ndim())?;
                let moved = self.moveaxis(&[isize::try_from(axis).unwrap_or(0)], &[-1])?;
                let len = self.shape[axis];
                let data = moved.to_vec();
                let rows = if len == 0 {
                    vec![Vec::new(); moved.size_without_last()]
                } else {
                    data.chunks(len).map(<[T]>::to_vec).collect()
                };
                let mut left = self.shape.clone();
                left.remove(axis);
                Ok((left, rows))
            }
        }
    }

    fn size_without_last(&self) -> usize {
        self.shape[..self.ndim().saturating_sub(1)].iter().product()
    }

    fn reduce<U>(
        &self,
        axis: Option<isize>,
        mut f: impl FnMut(&[T]) -> Result<U>,
    ) -> Result<NdArray<U>> {
        let (left, rows) = self.lanes(axis)?;
        let data = rows.iter().map(|r| f(r)).collect::<Result<Vec<U>>>()?;
        NdArray::from_vec(data, &left)
    }

    /// The lanes along `axis` folded with `f` from `init`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub(crate) fn reduce_with(
        &self,
        axis: Option<isize>,
        init: T,
        f: impl Fn(T, T) -> T,
    ) -> Result<NdArray<T>> {
        self.reduce(axis, |r| Ok(r.iter().cloned().fold(init.clone(), &f)))
    }

    /// `a.sum(axis)`: `None` adds everything up (a zero-dimensional result).
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn sum(&self, axis: Option<isize>) -> Result<NdArray<T>>
    where
        T: Zero + Add<Output = T>,
    {
        self.reduce(axis, |r| {
            Ok(r.iter().cloned().fold(T::zero(), |a, b| a + b))
        })
    }

    /// `a.prod(axis)`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn prod(&self, axis: Option<isize>) -> Result<NdArray<T>>
    where
        T: One + Mul<Output = T>,
    {
        self.reduce(axis, |r| Ok(r.iter().cloned().fold(T::one(), |a, b| a * b)))
    }

    /// `a.min(axis)`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range; `ValueError` for an empty lane.
    pub fn min(&self, axis: Option<isize>) -> Result<NdArray<T>>
    where
        T: PartialOrd,
    {
        self.reduce(axis, |r| {
            r.iter()
                .cloned()
                .reduce(|a, b| if b < a { b } else { a })
                .ok_or_else(|| {
                    NumError::value(
                        "zero-size array to reduction operation minimum which has no identity",
                    )
                })
        })
    }

    /// `a.max(axis)`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range; `ValueError` for an empty lane.
    pub fn max(&self, axis: Option<isize>) -> Result<NdArray<T>>
    where
        T: PartialOrd,
    {
        self.reduce(axis, |r| {
            r.iter()
                .cloned()
                .reduce(|a, b| if b > a { b } else { a })
                .ok_or_else(|| {
                    NumError::value(
                        "zero-size array to reduction operation maximum which has no identity",
                    )
                })
        })
    }

    /// `a.argmin(axis)`: the first position of the smallest element.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range; `ValueError` for an empty lane.
    pub fn argmin(&self, axis: Option<isize>) -> Result<NdArray<usize>>
    where
        T: PartialOrd,
    {
        self.reduce(axis, |r| {
            (0..r.len())
                .reduce(|a, b| if r[b] < r[a] { b } else { a })
                .ok_or_else(|| NumError::value("attempt to get argmin of an empty sequence"))
        })
    }

    /// `a.argmax(axis)`: the first position of the largest element.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range; `ValueError` for an empty lane.
    pub fn argmax(&self, axis: Option<isize>) -> Result<NdArray<usize>>
    where
        T: PartialOrd,
    {
        self.reduce(axis, |r| {
            (0..r.len())
                .reduce(|a, b| if r[b] > r[a] { b } else { a })
                .ok_or_else(|| NumError::value("attempt to get argmax of an empty sequence"))
        })
    }

    /// `a.mean(axis)`, as `f64`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn mean(&self, axis: Option<isize>) -> Result<NdArray<f64>>
    where
        T: num_core::ToPrimitive,
    {
        self.reduce(axis, |r| {
            let total: f64 = r.iter().map(|x| x.to_f64().unwrap_or(f64::NAN)).sum();
            Ok(total / r.len() as f64)
        })
    }

    /// `a.any(axis)`: whether any element is non-zero.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn any(&self, axis: Option<isize>) -> Result<NdArray<bool>>
    where
        T: crate::logic::Truthy,
    {
        self.reduce(axis, |r| Ok(r.iter().any(crate::logic::Truthy::truthy)))
    }

    /// `a.all(axis)`: whether every element is non-zero.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn all(&self, axis: Option<isize>) -> Result<NdArray<bool>>
    where
        T: crate::logic::Truthy,
    {
        self.reduce(axis, |r| Ok(r.iter().all(crate::logic::Truthy::truthy)))
    }
}

impl<T: Clone> NdArray<T> {
    /// Each lane along `axis` replaced by `f(lane)` (which must give `out_len` values): a new array.
    pub(crate) fn along_axis<U: Clone>(
        &self,
        axis: usize,
        out_len: usize,
        mut f: impl FnMut(&[T]) -> Vec<U>,
    ) -> Result<NdArray<U>> {
        let nd = self.ndim();
        let last = isize::try_from(nd).unwrap_or(0) - 1;
        let moved = self.moveaxis(&[isize::try_from(axis).unwrap_or(0)], &[last])?;
        let len = self.shape[axis];
        let data = moved.to_vec();
        let mut out = Vec::with_capacity(data.len());
        if len > 0 {
            for lane in data.chunks(len) {
                out.extend(f(lane));
            }
        }
        let mut shape = moved.shape().to_vec();
        if let Some(last) = shape.last_mut() {
            *last = out_len;
        }
        let result = NdArray::from_vec(out, &shape)?;
        Ok(result
            .moveaxis(&[last], &[isize::try_from(axis).unwrap_or(0)])?
            .copy())
    }

    /// The flattened array for `None`, else the array itself and the axis.
    pub(crate) fn flat_or_axis(&self, axis: Option<isize>) -> Result<(Self, usize)> {
        match axis {
            None => Ok((self.flatten(), 0)),
            Some(axis) => Ok((self.view(), normalize_axis(axis, self.ndim())?)),
        }
    }

    /// `a.cumsum(axis)`: running sums along `axis` (of the flattened array for `None`).
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn cumsum(&self, axis: Option<isize>) -> Result<NdArray<T>>
    where
        T: Add<Output = T>,
    {
        let (a, ax) = self.flat_or_axis(axis)?;
        a.along_axis(ax, a.shape()[ax], |lane| {
            let mut total: Option<T> = None;
            lane.iter()
                .map(|x| {
                    let next = match total.take() {
                        Some(t) => t + x.clone(),
                        None => x.clone(),
                    };
                    total = Some(next.clone());
                    next
                })
                .collect()
        })
    }

    /// `a.cumprod(axis)`: running products along `axis` (of the flattened array for `None`).
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn cumprod(&self, axis: Option<isize>) -> Result<NdArray<T>>
    where
        T: Mul<Output = T>,
    {
        let (a, ax) = self.flat_or_axis(axis)?;
        a.along_axis(ax, a.shape()[ax], |lane| {
            let mut total: Option<T> = None;
            lane.iter()
                .map(|x| {
                    let next = match total.take() {
                        Some(t) => t * x.clone(),
                        None => x.clone(),
                    };
                    total = Some(next.clone());
                    next
                })
                .collect()
        })
    }

    /// `a.clip(min, max)`.
    #[must_use]
    pub fn clip(&self, min: &T, max: &T) -> NdArray<T>
    where
        T: PartialOrd,
    {
        self.map(|x| {
            if x < min {
                min.clone()
            } else if x > max {
                max.clone()
            } else {
                x.clone()
            }
        })
    }

    /// `a.trace(offset)`: the sum along the diagonal of a matrix.
    ///
    /// # Errors
    /// `ValueError` unless the array is two-dimensional.
    pub fn trace(&self, offset: isize) -> Result<T>
    where
        T: Zero + Add<Output = T>,
    {
        let d = self.diagonal(offset)?;
        d.sum(None)?.item()
    }

    /// `a.var(axis)`: the variance (`ddof = 0`), as `f64`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn var(&self, axis: Option<isize>) -> Result<NdArray<f64>>
    where
        T: num_core::ToPrimitive,
    {
        self.reduce(axis, |r| {
            let xs: Vec<f64> = r.iter().map(|x| x.to_f64().unwrap_or(f64::NAN)).collect();
            let n = xs.len() as f64;
            let mean = xs.iter().sum::<f64>() / n;
            Ok(xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n)
        })
    }

    /// `a.std(axis)`: the standard deviation (`ddof = 0`), as `f64`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn std(&self, axis: Option<isize>) -> Result<NdArray<f64>>
    where
        T: num_core::ToPrimitive,
    {
        Ok(self.var(axis)?.map(|v| v.sqrt()))
    }

    /// `numpy.argsort(a, axis)`: the positions that sort each lane, stably.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn argsort(&self, axis: isize) -> Result<NdArray<usize>>
    where
        T: PartialOrd,
    {
        let ax = normalize_axis(axis, self.ndim())?;
        self.along_axis(ax, self.shape[ax], |lane| {
            let mut order: Vec<usize> = (0..lane.len()).collect();
            order.sort_by(|&i, &j| {
                lane[i]
                    .partial_cmp(&lane[j])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            order
        })
    }

    /// `numpy.sort(a, axis)`: a sorted copy.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn sorted(&self, axis: isize) -> Result<NdArray<T>>
    where
        T: PartialOrd,
    {
        let ax = normalize_axis(axis, self.ndim())?;
        self.along_axis(ax, self.shape[ax], |lane| {
            let mut v = lane.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v
        })
    }

    /// `a.sort(axis)`: sorts in place (through the buffer, so views of `a` see it).
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn sort(&self, axis: isize) -> Result<()>
    where
        T: PartialOrd,
    {
        self.assign(&self.sorted(axis)?)
    }

    /// `numpy.searchsorted(a, v, side)` for a sorted vector `a`: where each of `values` would go (`right`: after equals).
    ///
    /// # Errors
    /// `ValueError` unless `a` is one-dimensional.
    pub fn searchsorted(&self, values: &NdArray<T>, right: bool) -> Result<NdArray<usize>>
    where
        T: PartialOrd,
    {
        if self.ndim() != 1 {
            return Err(NumError::value("object too deep for desired array"));
        }
        let a = self.to_vec();
        Ok(values.map(|v| a.partition_point(|x| if right { x <= v } else { x < v })))
    }
}
