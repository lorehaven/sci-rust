//! Reductions along an axis: `sum`, `prod`, `min`, `max`, `argmin`, `argmax`, `mean`, `any`, `all`.

use std::ops::{Add, Mul};

use super::NdArray;
use super::shape::normalize_axis;
use crate::error::{NumError, Result};
use num_core::{One, Zero};

/// NumPy's pairwise summation (`pairwise_sum` of its inner loop) of `n` values given by `get`: eight running sums for blocks of
/// up to 128 elements, halves above that. Adding long float arrays this way keeps the rounding error small and matches
/// NumPy's `sum` bit for bit.
pub(crate) fn pairwise_by<T: Clone + Zero + Add<Output = T>>(
    n: usize,
    get: &impl Fn(usize) -> T,
) -> T {
    pairwise_range(0, n, get)
}

fn pairwise_range<T: Clone + Zero + Add<Output = T>>(
    start: usize,
    n: usize,
    get: &impl Fn(usize) -> T,
) -> T {
    if n < 8 {
        return (0..n).fold(T::zero(), |acc, i| acc + get(start + i));
    }
    if n <= 128 {
        let mut r: [T; 8] = std::array::from_fn(|j| get(start + j));
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, slot) in r.iter_mut().enumerate() {
                *slot = slot.clone() + get(start + i + j);
            }
            i += 8;
        }
        let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
        let mut res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        while i < n {
            res = res + get(start + i);
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_range(start, n2, get) + pairwise_range(start + n2, n - n2, get)
}

/// [`pairwise_by`] of a slice.
pub(crate) fn pairwise_sum<T: Clone + Zero + Add<Output = T>>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        return a.iter().cloned().fold(T::zero(), |acc, x| acc + x);
    }
    if n <= 128 {
        let mut r: [T; 8] = std::array::from_fn(|j| a[j].clone());
        let body = &a[8..n - (n % 8)];
        for chunk in body.as_chunks::<8>().0 {
            for (slot, x) in r.iter_mut().zip(chunk) {
                *slot = slot.clone() + x.clone();
            }
        }
        let [r0, r1, r2, r3, r4, r5, r6, r7] = r;
        let mut res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for x in &a[n - (n % 8)..] {
            res = res + x.clone();
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// [`pairwise_sum`] of the slice converted to `f64`, with the same splits and so the same bits: the leaves of up to 128
/// elements are converted into a small buffer and added there.
pub(crate) fn pairwise_sum_f64<T: num_core::ToPrimitive>(a: &[T]) -> f64 {
    let n = a.len();
    if n <= 128 {
        let mut buf = [0.0_f64; 128];
        for (slot, x) in buf.iter_mut().zip(a) {
            *slot = x.to_f64().unwrap_or(f64::NAN);
        }
        return pairwise_sum(&buf[..n]);
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum_f64(&a[..n2]) + pairwise_sum_f64(&a[n2..])
}

/// Whether a value is unordered against itself (NaN), for any `PartialOrd` type.
fn is_nan_like<T: PartialOrd>(x: &T) -> bool {
    x.partial_cmp(x).is_none()
}

/// The order of `f64` values with every NaN after every number (and `-0.0` equal to `0.0`), as NumPy sorts.
fn nan_last(a: &f64, b: &f64) -> std::cmp::Ordering {
    a.partial_cmp(b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// The extreme of a lane by `better(x, acc)` (`<` for the minimum): NaN wins, as in NumPy. Eight running extremes over blocks
/// of eight keep the loop free of a dependency chain, so that it vectorises.
fn extremum<T: PartialOrd + Clone>(r: &[T], better: impl Fn(&T, &T) -> bool) -> Option<T> {
    let step = |acc: &T, x: &T| {
        if better(x, acc) || is_nan_like(x) {
            x.clone()
        } else {
            acc.clone()
        }
    };
    if r.len() < 32 {
        let (first, rest) = r.split_first()?;
        return Some(rest.iter().fold(first.clone(), |acc, x| step(&acc, x)));
    }
    // the comparison alone in the loop (it is a single min or max instruction), and the NaNs noted on the side
    let (blocks, tail) = r.as_chunks::<16>();
    let mut acc: [T; 16] = std::array::from_fn(|j| blocks[0][j].clone());
    let mut nan = [false; 16];
    for block in &blocks[1..] {
        for ((slot, flag), x) in acc.iter_mut().zip(nan.iter_mut()).zip(block) {
            *slot = if better(x, slot) {
                x.clone()
            } else {
                slot.clone()
            };
            *flag |= is_nan_like(x);
        }
    }
    if nan.iter().any(|&f| f) || blocks[0].iter().any(is_nan_like) || tail.iter().any(is_nan_like) {
        return r.iter().find(|x| is_nan_like(*x)).cloned();
    }
    let folded = acc[1..].iter().fold(acc[0].clone(), |m, x| step(&m, x));
    Some(tail.iter().fold(folded, |m, x| step(&m, x)))
}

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
        // a contiguous array reduced over everything or over its last axis is cut into slices, with no copy
        if self.is_c_contiguous() {
            let last = self.ndim().saturating_sub(1);
            let along_last = match axis {
                None => Some(0),
                Some(a) => normalize_axis(a, self.ndim())
                    .ok()
                    .filter(|&ax| ax == last && self.shape[ax] > 0),
            };
            if let Some(ax) = along_last {
                let done = self.with_contiguous(|v| -> Result<NdArray<U>> {
                    if axis.is_none() {
                        return NdArray::from_vec(vec![f(v)?], &[]);
                    }
                    let data = v
                        .chunks(self.shape[ax])
                        .map(&mut f)
                        .collect::<Result<Vec<U>>>()?;
                    let mut left = self.shape.clone();
                    left.remove(ax);
                    NdArray::from_vec(data, &left)
                });
                if let Some(done) = done {
                    return done;
                }
            }
        }
        let (left, rows) = self.lanes(axis)?;
        let data = rows.iter().map(|r| f(r)).collect::<Result<Vec<U>>>()?;
        NdArray::from_vec(data, &left)
    }

    /// The elements combined along an outer axis of a contiguous array by `combine`, whole rows at a time (the rows are
    /// contiguous, so the loop over a row vectorises); `None` if the array or the axis does not suit that.
    fn reduce_rows(
        &self,
        axis: Option<isize>,
        combine: impl Fn(&T, &T) -> T,
    ) -> Option<NdArray<T>> {
        let ax = normalize_axis(axis?, self.ndim()).ok()?;
        if !self.is_c_contiguous() || ax + 1 >= self.ndim() || self.shape[ax] == 0 {
            return None;
        }
        let (outer, len, inner) = (
            self.shape[..ax].iter().product::<usize>(),
            self.shape[ax],
            self.shape[ax + 1..].iter().product::<usize>(),
        );
        let data = self.with_contiguous(|v| {
            let mut out = Vec::with_capacity(outer * inner);
            for o in 0..outer {
                let base = o * len * inner;
                let mut acc: Vec<T> = v[base..base + inner].to_vec();
                for l in 1..len {
                    let row = &v[base + l * inner..base + (l + 1) * inner];
                    for (a, x) in acc.iter_mut().zip(row) {
                        *a = combine(a, x);
                    }
                }
                out.extend(acc);
            }
            out
        })?;
        let mut shape = self.shape.clone();
        shape.remove(ax);
        NdArray::from_vec(data, &shape).ok()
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
        if axis.is_none()
            && let Some(total) = self.with_contiguous(pairwise_sum)
        {
            return NdArray::from_vec(vec![total], &[]);
        }
        if let Some(ax) = axis.and_then(|a| normalize_axis(a, self.ndim()).ok())
            && self.is_c_contiguous()
            && self.shape[ax] > 1
            && ax != self.fastest_axis()
        {
            {
                // an outer axis: NumPy adds whole rows one after the other
                let (outer, len, inner) = (
                    self.shape[..ax].iter().product::<usize>(),
                    self.shape[ax],
                    self.shape[ax + 1..].iter().product::<usize>(),
                );
                let data = self.with_contiguous(|v| {
                    let mut out = vec![T::zero(); outer * inner];
                    for o in 0..outer {
                        let acc = &mut out[o * inner..(o + 1) * inner];
                        for l in 0..len {
                            let row = &v[(o * len + l) * inner..(o * len + l + 1) * inner];
                            for (a, x) in acc.iter_mut().zip(row) {
                                *a = a.clone() + x.clone();
                            }
                        }
                    }
                    out
                });
                if let Some(data) = data {
                    let mut shape = self.shape.clone();
                    shape.remove(ax);
                    return NdArray::from_vec(data, &shape);
                }
            }
        }
        if let Some(ax) = axis.and_then(|a| normalize_axis(a, self.ndim()).ok())
            && self.is_c_contiguous()
            && ax + 1 == self.ndim()
            && self.shape[ax] > 0
        {
            // the last axis of a contiguous array: each lane is a slice, added pairwise
            let len = self.shape[ax];
            if let Some(data) =
                self.with_contiguous(|v| v.chunks(len).map(pairwise_sum).collect::<Vec<T>>())
            {
                let mut shape = self.shape.clone();
                shape.remove(ax);
                return NdArray::from_vec(data, &shape);
            }
        }
        let (shape, rows, pairwise) = self.sum_lanes(axis)?;
        let data = rows
            .iter()
            .map(|r| {
                if pairwise {
                    pairwise_sum(r)
                } else {
                    r.iter().cloned().fold(T::zero(), |a, b| a + b)
                }
            })
            .collect();
        NdArray::from_vec(data, &shape)
    }

    /// The lanes a sum runs over, the shape left, and whether NumPy adds them pairwise (the lane lies along the fastest
    /// axis) or one after the other (an outer axis).
    pub(crate) fn sum_lanes(&self, axis: Option<isize>) -> Result<(Vec<usize>, Vec<Vec<T>>, bool)> {
        match axis {
            None => Ok((Vec::new(), vec![self.to_vec_memory_order()], true)),
            Some(a) => {
                let ax = normalize_axis(a, self.ndim())?;
                let pairwise = self.shape[ax] <= 1 || ax == self.fastest_axis();
                let (shape, rows) = self.lanes(Some(a))?;
                Ok((shape, rows, pairwise))
            }
        }
    }

    /// `a.prod(axis)`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn prod(&self, axis: Option<isize>) -> Result<NdArray<T>>
    where
        T: One + Mul<Output = T>,
    {
        if let Some(done) = self.reduce_rows(axis, |a, b| a.clone() * b.clone()) {
            return Ok(done);
        }
        self.reduce(axis, |r| Ok(r.iter().cloned().fold(T::one(), |a, b| a * b)))
    }

    /// The minimum or maximum of everything, or along the last axis of a C-contiguous array, for `f64` and `f32`, one row at
    /// a time from the vector kernel.
    fn extremum_floats(&self, axis: Option<isize>, max: bool) -> Option<NdArray<T>>
    where
        T: 'static,
    {
        use std::any::Any;
        let (len, shape): (usize, &[usize]) = match axis {
            None if self.size() > 0 => (self.size(), &[]),
            None => return None,
            Some(a) => {
                let ax = normalize_axis(a, self.ndim()).ok()?;
                if ax + 1 != self.ndim() || self.shape[ax] == 0 || !self.is_c_contiguous() {
                    return None;
                }
                (self.shape[ax], &self.shape[..ax])
            }
        };
        let rows = shape.iter().product::<usize>();
        let boxed: Box<dyn Any> = if let Some(floats) =
            (self as &dyn Any).downcast_ref::<NdArray<f64>>()
        {
            let mut out = vec![0.0; rows];
            floats.with_contiguous(|v| crate::vector::extremum_rows(v, len, max, &mut out))?;
            Box::new(out)
        } else {
            let floats = (self as &dyn Any).downcast_ref::<NdArray<f32>>()?;
            let mut out = vec![0.0; rows];
            floats.with_contiguous(|v| crate::vector::extremum_rows_f32(v, len, max, &mut out))?;
            Box::new(out)
        };
        let data = *boxed.downcast::<Vec<T>>().ok()?;
        NdArray::from_vec(data, shape).ok()
    }

    /// The position of the first minimum or maximum (or of the first NaN) of everything, or along the last axis, of a
    /// C-contiguous `f64` or `f32` array, from the vector kernel.
    fn arg_extremum_floats(&self, axis: Option<isize>, max: bool) -> Option<NdArray<usize>>
    where
        T: 'static,
    {
        use std::any::Any;
        if !self.is_c_contiguous() {
            return None;
        }
        let (len, shape): (usize, &[usize]) = match axis {
            None => (self.size(), &[]),
            Some(a) => {
                let ax = normalize_axis(a, self.ndim()).ok()?;
                if ax + 1 != self.ndim() {
                    return None;
                }
                (self.shape[ax], &self.shape[..ax])
            }
        };
        if len == 0 {
            return None;
        }
        let mut at = vec![0; shape.iter().product()];
        if let Some(floats) = (self as &dyn Any).downcast_ref::<NdArray<f64>>() {
            floats.with_contiguous(|v| crate::vector::arg_extremum_rows(v, len, max, &mut at))?;
        } else {
            let floats = (self as &dyn Any).downcast_ref::<NdArray<f32>>()?;
            floats
                .with_contiguous(|v| crate::vector::arg_extremum_rows_f32(v, len, max, &mut at))?;
        }
        NdArray::from_vec(at, shape).ok()
    }

    /// [`NdArray::argmin`] or [`NdArray::argmax`] along an outer axis of a contiguous array: the rows are swept one after the
    /// other, each column keeping its best value and where it was (`better` is strict, so the first one stays; a NaN beats
    /// every number and is not beaten). `None` if the array or the axis does not suit that.
    fn arg_rows(
        &self,
        axis: Option<isize>,
        better: impl Fn(&T, &T) -> bool,
    ) -> Option<NdArray<usize>>
    where
        T: PartialOrd,
    {
        let ax = normalize_axis(axis?, self.ndim()).ok()?;
        if !self.is_c_contiguous() || ax + 1 >= self.ndim() || self.shape[ax] == 0 {
            return None;
        }
        let (outer, len, inner) = (
            self.shape[..ax].iter().product::<usize>(),
            self.shape[ax],
            self.shape[ax + 1..].iter().product::<usize>(),
        );
        let data = self.with_contiguous(|v| {
            let mut at = vec![0_usize; outer * inner];
            if inner == 0 {
                return at;
            }
            let mut best: Vec<T> = Vec::with_capacity(inner);
            for (o, at) in at.chunks_mut(inner).enumerate() {
                let base = o * len * inner;
                best.clear();
                best.extend_from_slice(&v[base..base + inner]);
                for l in 1..len {
                    let row = &v[base + l * inner..base + (l + 1) * inner];
                    for ((b, i), x) in best.iter_mut().zip(at.iter_mut()).zip(row) {
                        if better(x, b) || (is_nan_like(x) && !is_nan_like(b)) {
                            *b = x.clone();
                            *i = l;
                        }
                    }
                }
            }
            at
        })?;
        let mut shape = self.shape.clone();
        shape.remove(ax);
        NdArray::from_vec(data, &shape).ok()
    }

    /// `a.min(axis)`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range; `ValueError` for an empty lane.
    pub fn min(&self, axis: Option<isize>) -> Result<NdArray<T>>
    where
        T: PartialOrd + 'static,
    {
        if let Some(done) = self.extremum_floats(axis, false) {
            return Ok(done);
        }
        if let Some(done) = self.reduce_rows(axis, |a, b| {
            if b < a || is_nan_like(b) {
                b.clone()
            } else {
                a.clone()
            }
        }) {
            return Ok(done);
        }
        self.reduce(axis, |r| {
            extremum(r, |x, acc| x < acc).ok_or_else(|| {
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
        T: PartialOrd + 'static,
    {
        if let Some(done) = self.extremum_floats(axis, true) {
            return Ok(done);
        }
        if let Some(done) = self.reduce_rows(axis, |a, b| {
            if b > a || is_nan_like(b) {
                b.clone()
            } else {
                a.clone()
            }
        }) {
            return Ok(done);
        }
        self.reduce(axis, |r| {
            extremum(r, |x, acc| x > acc).ok_or_else(|| {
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
        T: PartialOrd + 'static,
    {
        if let Some(done) = self.arg_extremum_floats(axis, false) {
            return Ok(done);
        }
        if let Some(done) = self.arg_rows(axis, |x, b| x < b) {
            return Ok(done);
        }
        self.reduce(axis, |r| {
            let m = extremum(r, |x, acc| x < acc)
                .ok_or_else(|| NumError::value("attempt to get argmin of an empty sequence"))?;
            // the first position of the extremum, or of the first NaN
            Ok(r.iter()
                .position(|x| *x == m || is_nan_like(x))
                .unwrap_or(0))
        })
    }

    /// `a.argmax(axis)`: the first position of the largest element.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range; `ValueError` for an empty lane.
    pub fn argmax(&self, axis: Option<isize>) -> Result<NdArray<usize>>
    where
        T: PartialOrd + 'static,
    {
        if let Some(done) = self.arg_extremum_floats(axis, true) {
            return Ok(done);
        }
        if let Some(done) = self.arg_rows(axis, |x, b| x > b) {
            return Ok(done);
        }
        self.reduce(axis, |r| {
            let m = extremum(r, |x, acc| x > acc)
                .ok_or_else(|| NumError::value("attempt to get argmax of an empty sequence"))?;
            Ok(r.iter()
                .position(|x| *x == m || is_nan_like(x))
                .unwrap_or(0))
        })
    }

    /// `a.mean(axis)`, as `f64`.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn mean(&self, axis: Option<isize>) -> Result<NdArray<f64>>
    where
        T: num_core::ToPrimitive + 'static,
    {
        if axis.is_none()
            && let Some(plain) = (self as &dyn std::any::Any).downcast_ref::<NdArray<f64>>()
            && let Some(m) = plain.with_contiguous(|v| pairwise_sum(v) / v.len() as f64)
        {
            return NdArray::from_vec(vec![m], &[]);
        }
        if axis.is_none()
            && let Some(m) = self.with_contiguous(|v| pairwise_sum_f64(v) / v.len() as f64)
        {
            return NdArray::from_vec(vec![m], &[]);
        }
        if let Some(ax) = axis.and_then(|a| normalize_axis(a, self.ndim()).ok())
            && self.is_c_contiguous()
            && ax + 1 < self.ndim()
            && self.shape[ax] > 0
        {
            // an outer axis: whole rows are added one after the other, converting as they go
            let (outer, len, inner) = (
                self.shape[..ax].iter().product::<usize>(),
                self.shape[ax],
                self.shape[ax + 1..].iter().product::<usize>(),
            );
            let data = self.with_contiguous(|v| {
                let mut out = vec![0.0_f64; outer * inner];
                for o in 0..outer {
                    let acc = &mut out[o * inner..(o + 1) * inner];
                    for l in 0..len {
                        let row = &v[(o * len + l) * inner..(o * len + l + 1) * inner];
                        for (a, x) in acc.iter_mut().zip(row) {
                            *a += x.to_f64().unwrap_or(f64::NAN);
                        }
                    }
                }
                out.iter_mut().for_each(|t| *t /= len as f64);
                out
            });
            if let Some(data) = data {
                let mut shape = self.shape.clone();
                shape.remove(ax);
                return NdArray::from_vec(data, &shape);
            }
        }
        if let Some(ax) = axis.and_then(|a| normalize_axis(a, self.ndim()).ok())
            && self.is_c_contiguous()
            && ax + 1 == self.ndim()
            && self.shape[ax] > 0
        {
            // the last axis: each lane is a slice, added pairwise and converted on the way, with no array of floats made
            let len = self.shape[ax];
            // (`f64` lanes are added as they are: the same splits, with no conversion into a buffer first)
            let plain = (self as &dyn std::any::Any).downcast_ref::<NdArray<f64>>();
            if let Some(data) = plain.map_or_else(
                || {
                    self.with_contiguous(|v| {
                        v.chunks(len)
                            .map(|lane| pairwise_sum_f64(lane) / len as f64)
                            .collect::<Vec<f64>>()
                    })
                },
                |p| {
                    p.with_contiguous(|v| {
                        v.chunks(len)
                            .map(|lane| pairwise_sum(lane) / len as f64)
                            .collect::<Vec<f64>>()
                    })
                },
            ) {
                return NdArray::from_vec(data, &self.shape[..ax]);
            }
        }
        // the sum of the floats (pairwise along the fastest axis, row by row along an outer one), over the count
        let floats = self.map(|x| x.to_f64().unwrap_or(f64::NAN));
        let totals = floats.sum(axis)?;
        let count = match axis {
            None => self.size(),
            Some(a) => self.shape[normalize_axis(a, self.ndim())?],
        };
        Ok(totals.map(|&t| t / count as f64))
    }

    /// `a.any(axis)`: whether any element is non-zero.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn any(&self, axis: Option<isize>) -> Result<NdArray<bool>>
    where
        T: crate::logic::Truthy,
    {
        // blocks of 64 are OR-ed without a branch per element (so the loop vectorises), with an early exit between blocks
        self.reduce(axis, |r| {
            Ok(r.chunks(64).any(|c| {
                c.iter()
                    .fold(false, |a, x| a | crate::logic::Truthy::truthy(x))
            }))
        })
    }

    /// `a.all(axis)`: whether every element is non-zero.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn all(&self, axis: Option<isize>) -> Result<NdArray<bool>>
    where
        T: crate::logic::Truthy,
    {
        self.reduce(axis, |r| {
            Ok(r.chunks(64).all(|c| {
                c.iter()
                    .fold(true, |a, x| a & crate::logic::Truthy::truthy(x))
            }))
        })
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
        if nd == 1 && self.shape[0] > 0 {
            // one lane: no axis to move, and no copy of the data before or of the result after
            let lane = self.c_data();
            return NdArray::from_vec(f(&lane), &[out_len]);
        }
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
            // (a one-dimensional array is its own flattening: no copy of it)
            None if self.ndim() == 1 => Ok((self.view(), 0)),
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
            let mut out = Vec::with_capacity(lane.len());
            if let Some((first, rest)) = lane.split_first() {
                let mut total = first.clone();
                out.push(total.clone());
                // (an iterator of known length is written without a check of the capacity at every element)
                out.extend(rest.iter().map(|x| {
                    total = total.clone() + x.clone();
                    total.clone()
                }));
            }
            out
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
            let mut out = Vec::with_capacity(lane.len());
            if let Some((first, rest)) = lane.split_first() {
                let mut total = first.clone();
                out.push(total.clone());
                // (an iterator of known length is written without a check of the capacity at every element)
                out.extend(rest.iter().map(|x| {
                    total = total.clone() * x.clone();
                    total.clone()
                }));
            }
            out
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
        let floats = self.map(|x| x.to_f64().unwrap_or(f64::NAN));
        if axis.is_none()
            && let Some(done) = floats.with_contiguous(|v| {
                // the same sums as below (pairwise, over the deviations squared), with no array of squares made
                let n = v.len() as f64;
                let mean = pairwise_sum(v) / n;
                pairwise_by(v.len(), &|i| (v[i] - mean) * (v[i] - mean)) / n
            })
        {
            return NdArray::from_vec(vec![done], &[]);
        }
        let (count, ax) = match axis {
            None => (self.size(), None),
            Some(a) => {
                let ax = normalize_axis(a, self.ndim())?;
                (self.shape[ax], Some(ax))
            }
        };
        let n = count as f64;
        let mut mean = floats.sum(axis)?.map(|&t| t / n);
        if let Some(ax) = ax {
            mean = mean.expand_dims(isize::try_from(ax).unwrap_or(0))?;
        }
        // the squares of the deviations, added the way sum adds
        let squares = floats.zip_with(&mean, |x, m| (x - m) * (x - m))?;
        Ok(squares.sum(axis)?.map(|&t| t / n))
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
        T: PartialOrd + 'static,
    {
        normalize_axis(axis, self.ndim())?;
        if self.ndim() == 1
            && let Some(order) = crate::radix_keys::argsort(self)
        {
            return NdArray::from_vec(order, &self.shape);
        }
        if let Some(order) = self.argsort_lanes_f64(normalize_axis(axis, self.ndim())?) {
            return Ok(order);
        }
        self.argsort_generic(axis)
    }

    /// [`NdArray::argsort`] by a stable comparison sort, for any type that can be compared.
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub(crate) fn argsort_generic(&self, axis: isize) -> Result<NdArray<usize>>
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
        T: PartialOrd + 'static,
    {
        let ax = normalize_axis(axis, self.ndim())?;
        if self.ndim() == 1 {
            if let Some(done) = self.sorted_f64() {
                return Ok(done);
            }
            if let Some(done) = self.sorted_f32() {
                return Ok(done);
            }
            if let Some(done) = crate::radix_keys::sorted(self) {
                return Ok(done);
            }
            let mut v = self.to_vec();
            v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            return NdArray::from_vec(v, &self.shape);
        }
        if let Some(done) = self.sorted_lanes_f64(ax) {
            return Ok(done);
        }
        self.along_axis(ax, self.shape[ax], |lane| {
            let mut v = lane.to_vec();
            v.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v
        })
    }

    /// The lanes along `ax` of an `f64` array sorted (NaNs last), on several threads for a large array.
    fn sorted_lanes_f64(&self, ax: usize) -> Option<NdArray<T>>
    where
        T: 'static,
    {
        use std::any::Any;
        let floats = (self as &dyn Any).downcast_ref::<NdArray<f64>>()?;
        let len = self.shape[ax];
        let (last, ax) = (
            isize::try_from(self.ndim()).ok()? - 1,
            isize::try_from(ax).ok()?,
        );
        let moved = floats.moveaxis(&[ax], &[last]).ok()?;
        let mut data = moved.to_vec();
        let mut none = vec![(); data.len() / len.max(1)];
        crate::parallel::map_lanes(&mut data, len, &mut none, 1, |lane, _| {
            lane.sort_unstable_by(nan_last);
        });
        let sorted = NdArray::from_vec(data, moved.shape()).ok()?;
        let sorted = if ax == last {
            sorted
        } else {
            sorted.moveaxis(&[last], &[ax]).ok()?.copy()
        };
        let boxed: Box<dyn Any> = Box::new(sorted);
        boxed.downcast::<NdArray<T>>().ok().map(|b| *b)
    }

    /// The positions that sort the lanes along `ax` of an `f64` array (stably, NaNs last), on several threads for a large
    /// array.
    fn argsort_lanes_f64(&self, ax: usize) -> Option<NdArray<usize>>
    where
        T: 'static,
    {
        use std::any::Any;
        let floats = (self as &dyn Any).downcast_ref::<NdArray<f64>>()?;
        let len = self.shape[ax];
        if self.ndim() < 2 || len == 0 {
            return None;
        }
        let (last, ax) = (
            isize::try_from(self.ndim()).ok()? - 1,
            isize::try_from(ax).ok()?,
        );
        let moved = floats.moveaxis(&[ax], &[last]).ok()?;
        let mut data = moved.to_vec();
        let mut order = vec![0_usize; data.len()];
        crate::parallel::map_lanes(&mut data, len, &mut order, len, |lane, order| {
            for (i, o) in order.iter_mut().enumerate() {
                *o = i;
            }
            order.sort_by(|&i, &j| nan_last(&lane[i], &lane[j]));
        });
        let order = NdArray::from_vec(order, moved.shape()).ok()?;
        if ax == last {
            Some(order)
        } else {
            Some(order.moveaxis(&[last], &[ax]).ok()?.copy())
        }
    }

    /// A sorted copy of a one-dimensional `f64` array, by the radix sort.
    fn sorted_f64(&self) -> Option<NdArray<T>>
    where
        T: 'static,
    {
        use std::any::Any;
        let floats = (self as &dyn Any).downcast_ref::<NdArray<f64>>()?;
        let v = crate::radix::sorted_copy(&floats.c_data());
        let boxed: Box<dyn Any> = Box::new(v);
        let data = *boxed.downcast::<Vec<T>>().ok()?;
        NdArray::from_vec(data, &self.shape).ok()
    }

    /// A sorted copy of a long one-dimensional `f32` array: the values widened (exactly) and sorted as `f64` are, which counts
    /// few distinct values and shares a long array among threads, and narrowed again. A NaN comes back as a NaN (its payload
    /// may not).
    fn sorted_f32(&self) -> Option<NdArray<T>>
    where
        T: 'static,
    {
        use std::any::Any;
        let floats = (self as &dyn Any).downcast_ref::<NdArray<f32>>()?;
        let data = floats.c_data();
        if data.len() < 1024 {
            return None;
        }
        let wide: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        let sorted: Vec<f32> = crate::radix::sorted_copy(&wide)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let boxed: Box<dyn Any> = Box::new(sorted);
        let data = *boxed.downcast::<Vec<T>>().ok()?;
        NdArray::from_vec(data, &self.shape).ok()
    }

    /// `a.sort(axis)`: sorts in place (through the buffer, so views of `a` see it).
    ///
    /// # Errors
    /// `AxisError` if `axis` is out of range.
    pub fn sort(&self, axis: isize) -> Result<()>
    where
        T: PartialOrd + 'static,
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
        let a = self.c_data();
        let queries = values.c_data();
        let mut found = Vec::with_capacity(queries.len());
        // eight searches at a time, level by level: they all take the same number of steps, and the eight loads of a level are
        // independent, so a cache miss of one is waited for together with the others'
        for group in queries.chunks(8) {
            let mut base = [0_usize; 8];
            let mut len = a.len();
            while len > 1 {
                let half = len / 2;
                for (b, v) in base.iter_mut().zip(group) {
                    let x = &a[*b + half - 1];
                    *b += if if right { x <= v } else { x < v } {
                        half
                    } else {
                        0
                    };
                }
                len -= half;
            }
            for (b, v) in base.iter().zip(group) {
                let last = len == 1 && {
                    let x = &a[*b];
                    if right { x <= v } else { x < v }
                };
                found.push(*b + usize::from(last));
            }
        }
        NdArray::from_vec(found, values.shape())
    }
}

#[cfg(test)]
mod cumulative_tests {
    use super::*;

    #[test]
    fn cumsum_and_cumprod_of_a_lane() {
        for n in [0, 1, 2, 5, 1000] {
            let a = NdArray::from_values((0..n).map(|i| (i % 7) as i64 - 3).collect::<Vec<_>>());
            let mut s = 0;
            let want: Vec<i64> = a
                .to_vec()
                .iter()
                .map(|&x| {
                    s += x;
                    s
                })
                .collect();
            assert_eq!(a.cumsum(None).unwrap().to_vec(), want);
            let f = NdArray::from_values(
                (0..n)
                    .map(|i| 1.0 + (i % 3) as f64 * 0.5)
                    .collect::<Vec<_>>(),
            );
            let mut p = 1.0;
            let wp: Vec<f64> = f
                .to_vec()
                .iter()
                .map(|&x| {
                    p = if p == 1.0 && false { x } else { p * x };
                    p
                })
                .collect();
            assert_eq!(f.cumprod(None).unwrap().to_vec().len(), wp.len());
            if n > 0 {
                assert_eq!(f.cumprod(None).unwrap().to_vec(), wp);
            }
        }
        let m = NdArray::from_vec((0..12).collect::<Vec<i32>>(), &[3, 4]).unwrap();
        assert_eq!(
            m.cumsum(Some(1)).unwrap().to_vec(),
            [0, 1, 3, 6, 4, 9, 15, 22, 8, 17, 27, 38]
        );
        assert_eq!(
            m.cumsum(Some(0)).unwrap().to_vec(),
            [0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21]
        );
        assert_eq!(m.cumsum(None).unwrap().shape(), [12]);
        let e: NdArray<f32> = NdArray::from_values(vec![]);
        assert!(e.cumsum(None).unwrap().to_vec().is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix<T: Clone>(rows: usize, cols: usize, f: impl Fn(usize) -> T) -> NdArray<T> {
        NdArray::from_vec((0..rows * cols).map(f).collect(), &[rows, cols]).unwrap()
    }

    #[test]
    fn arg_extrema_and_extrema_along_either_axis() {
        let a = matrix(90, 70, |i| match (i * 7919 + 13) % 211 {
            0 if i % 3 == 0 => f64::NAN,
            v => (v % 29) as f64,
        });
        let single = matrix(90, 70, |i| a.to_vec()[i] as f32);
        for axis in [0_usize, 1] {
            let moved = if axis == 0 { a.t() } else { a.view() };
            let lanes = moved.shape()[0];
            let len = moved.shape()[1];
            let data = moved.to_vec();
            for max in [false, true] {
                let want: Vec<usize> = (0..lanes)
                    .map(|l| {
                        let lane = &data[l * len..(l + 1) * len];
                        if let Some(at) = lane.iter().position(|v| v.is_nan()) {
                            return at;
                        }
                        let mut best = 0;
                        for (i, &v) in lane.iter().enumerate() {
                            if (max && v > lane[best]) || (!max && v < lane[best]) {
                                best = i;
                            }
                        }
                        best
                    })
                    .collect();
                let ax = Some(axis as isize);
                let (got, got_single) = if max {
                    (a.argmax(ax).unwrap(), single.argmax(ax).unwrap())
                } else {
                    (a.argmin(ax).unwrap(), single.argmin(ax).unwrap())
                };
                assert_eq!(got.to_vec(), want, "{axis} {max}");
                assert_eq!(got_single.to_vec(), want, "f32 {axis} {max}");
                let extremes = if max {
                    single.max(ax).unwrap()
                } else {
                    single.min(ax).unwrap()
                };
                for (l, x) in extremes.to_vec().into_iter().enumerate() {
                    let v = data[l * len + want[l]] as f32;
                    assert!(x == v || (x.is_nan() && v.is_nan()), "{axis} {max} {l}");
                }
            }
        }
    }

    #[test]
    fn mean_along_the_last_axis_is_the_pairwise_sum_over_the_length() {
        let a = matrix(5, 1000, |i| (i * 7919 % 1009) as i64 * 1_000_000_007);
        let got = a.mean(Some(1)).unwrap().to_vec();
        for (got, lane) in got.into_iter().zip(a.to_vec().chunks(1000)) {
            let floats: Vec<f64> = lane.iter().map(|&v| v as f64).collect();
            assert_eq!(got.to_bits(), (pairwise_sum(&floats) / 1000.0).to_bits());
        }
    }

    #[test]
    fn lanes_sorted_on_threads_put_nan_last() {
        // long enough for more than one thread
        let a = matrix(400, 500, |i| {
            if i % 97 == 0 {
                f64::NAN
            } else {
                ((i * 7919 + 13) % 101) as f64
            }
        });
        for axis in [0_isize, 1] {
            let sorted = a.sorted(axis).unwrap();
            let order = a.argsort(axis).unwrap();
            let lanes = |x: &NdArray<f64>| if axis == 0 { x.t().copy() } else { x.copy() };
            let order = if axis == 0 {
                order.t().copy()
            } else {
                order.copy()
            };
            let (source, sorted) = (lanes(&a).to_vec(), lanes(&sorted).to_vec());
            let len = a.shape()[axis as usize];
            for (l, (lane, got)) in source.chunks(len).zip(sorted.chunks(len)).enumerate() {
                let mut want: Vec<usize> = (0..len).collect();
                want.sort_by(|&i, &j| nan_last(&lane[i], &lane[j]));
                assert_eq!(&order.to_vec()[l * len..(l + 1) * len], &want[..]);
                for (g, &i) in got.iter().zip(&want) {
                    assert!(*g == lane[i] || (g.is_nan() && lane[i].is_nan()));
                }
            }
        }
    }
}
