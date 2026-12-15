//! `numpy.ma`: arrays with missing or invalid entries.
//!
//! A [`MaskedArray`] is data plus a mask (`true` = masked). It follows `numpy/ma/core.py`: a result is masked where any
//! operand is, and where the operation leaves its domain (`sqrt` of a negative, division by zero, ...); there the data
//! keeps the first operand's value. Sums and the like fill the masked entries with the identity of the operation and run
//! the ordinary reduction, so they add in NumPy's order, bit for bit.
//!
//! The mask is `None` for `numpy.ma.nomask` (no entry masked).

use std::fmt;

use crate::error::{NumError, Result};
use crate::logic::Truthy;
use crate::manipulation;
use crate::nanfuncs::NanFloat;
use crate::ndarray::{NdArray, normalize_axis_public};
use crate::printing::PrintElem;
use crate::promotion::Number;
use crate::statistics::sort_floats;

mod extras;
mod funcs;
mod more;

pub use extras::*;
pub use funcs::*;
pub use more::*;

/// A float type the masked arrays take: `f32` and `f64`.
pub trait MaFloat:
    MaElem
    + NanFloat
    + Number
    + PrintElem
    + crate::dtype::HasDType
    + crate::dtype::Bytes
    + Truthy
    + fmt::Display
    + std::ops::Rem<Output = Self>
{
    /// `e^x` of every value.
    #[doc(hidden)]
    fn exp_all(values: &[Self]) -> Vec<Self> {
        values.iter().map(|x| x.exp()).collect()
    }
}

impl MaFloat for f32 {}
impl MaFloat for f64 {
    fn exp_all(values: &[Self]) -> Vec<Self> {
        let mut out = vec![0.0; values.len()];
        for (xs, to) in values
            .chunks(crate::vecmath::BLOCK)
            .zip(out.chunks_mut(crate::vecmath::BLOCK))
        {
            crate::vecmath::exp_block(xs, to);
        }
        out
    }
}

/// An element type a masked array can hold, with its default fill value (`numpy.ma.default_fill_value`).
pub trait MaElem: Copy + 'static {
    /// The value masked entries take when the array is filled.
    fn default_fill() -> Self;
}

impl MaElem for f64 {
    fn default_fill() -> Self {
        1e20
    }
}

impl MaElem for f32 {
    fn default_fill() -> Self {
        1e20
    }
}

impl MaElem for bool {
    fn default_fill() -> Self {
        true
    }
}

macro_rules! ma_elem_int {
    ($($t:ty),*) => {$(
        impl MaElem for $t {
            fn default_fill() -> Self {
                <$t>::try_from(999_999_i64).unwrap_or(<$t>::MAX)
            }
        }
    )*};
}

ma_elem_int!(i8, i16, i32, i64, u8, u16, u32, u64, usize, isize);

/// `numpy.ma.MaskType`: masks hold booleans.
pub type MaskType = bool;

/// `numpy.ma.MAError`: an error specific to masked arrays.
pub const MA_ERROR: &str = "MAError";
/// `numpy.ma.MaskError`: an error about a mask.
pub const MASK_ERROR: &str = "MaskError";

/// `numpy.ma.default_fill_value` of a float: `1e20`.
pub fn default_fill_value<F: MaFloat>() -> F {
    F::from(1e20).unwrap_or_else(F::max_value)
}

/// `numpy.ma.minimum_fill_value` of a float: `+inf`, the value that never wins a minimum.
pub fn minimum_fill_value<F: MaFloat>() -> F {
    F::infinity()
}

/// `numpy.ma.maximum_fill_value` of a float: `-inf`.
pub fn maximum_fill_value<F: MaFloat>() -> F {
    F::neg_infinity()
}

/// An array with a mask: `true` marks an entry as missing or invalid.
#[derive(Debug)]
pub struct MaskedArray<T: MaElem> {
    data: NdArray<T>,
    mask: Option<NdArray<bool>>,
    fill_value: T,
    hardmask: bool,
}

impl<T: MaElem> Clone for MaskedArray<T> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.copy(),
            mask: self.mask.as_ref().map(NdArray::copy),
            fill_value: self.fill_value,
            hardmask: self.hardmask,
        }
    }
}

/// The shape a mask is checked against.
fn check_shape(data: &NdArray<impl Clone>, mask: &NdArray<bool>) -> Result<()> {
    if data.shape() != mask.shape() {
        return Err(NumError::value(format!(
            "Mask and data not compatible: data size is {}, mask size is {}.",
            data.size(),
            mask.size()
        )));
    }
    Ok(())
}

impl<T: MaElem> MaskedArray<T> {
    /// `numpy.ma.masked_array(data, mask)`; `mask` of `None` is `nomask`.
    ///
    /// # Errors
    /// `ValueError` if the mask and the data differ in size.
    pub fn new(data: NdArray<T>, mask: Option<NdArray<bool>>) -> Result<Self> {
        let mask = match mask {
            Some(m) => {
                check_shape(&data, &m)?;
                Some(m)
            }
            None => None,
        };
        Ok(Self {
            data,
            mask,
            fill_value: T::default_fill(),
            hardmask: false,
        })
    }

    /// `numpy.ma.masked_array(data, mask, fill_value=...)`.
    ///
    /// # Errors
    /// `ValueError` if the mask and the data differ in size.
    pub fn with_fill_value(mut self, fill_value: T) -> Self {
        self.fill_value = fill_value;
        self
    }

    /// `a.data`: the data, masked entries included.
    pub fn data(&self) -> &NdArray<T> {
        &self.data
    }

    /// `a.mask`: `None` for `nomask`.
    pub fn mask(&self) -> Option<&NdArray<bool>> {
        self.mask.as_ref()
    }

    /// `a.shape`.
    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }

    /// `a.ndim`.
    pub fn ndim(&self) -> usize {
        self.data.ndim()
    }

    /// `a.size`.
    pub fn size(&self) -> usize {
        self.data.size()
    }

    /// `a.fill_value`.
    pub fn fill_value(&self) -> T {
        self.fill_value
    }

    /// `a.set_fill_value(v)` / `a.fill_value = v`.
    pub fn set_fill_value(&mut self, v: T) {
        self.fill_value = v;
    }

    /// `a.hardmask`.
    pub fn hardmask(&self) -> bool {
        self.hardmask
    }

    /// `a.harden_mask()`: masked entries stay masked when assigned to.
    pub fn harden_mask(&mut self) -> &mut Self {
        self.hardmask = true;
        self
    }

    /// `a.soften_mask()`.
    pub fn soften_mask(&mut self) -> &mut Self {
        self.hardmask = false;
        self
    }

    /// `a.recordmask`: the mask of an array without named fields is the mask itself.
    pub fn recordmask(&self) -> Option<&NdArray<bool>> {
        self.mask.as_ref()
    }

    /// `numpy.ma.getmaskarray(a)`: the mask as a full array.
    pub fn getmaskarray(&self) -> NdArray<bool> {
        self.mask
            .as_ref()
            .map_or_else(|| NdArray::from_fn(self.shape(), |_| false), NdArray::copy)
    }

    /// `a.shrink_mask()`: `nomask` if nothing is masked.
    pub fn shrink_mask(&mut self) -> &mut Self {
        if self
            .mask
            .as_ref()
            .is_some_and(|m| !m.to_vec().contains(&true))
        {
            self.mask = None;
        }
        self
    }

    /// `a.unshare_mask()`: a mask of its own.
    pub fn unshare_mask(&mut self) -> &mut Self {
        if let Some(m) = &self.mask {
            self.mask = Some(m.copy());
        }
        self
    }

    /// `a.mask = m` (`None` is `nomask`); a hard mask can only gain masked entries.
    ///
    /// # Errors
    /// `ValueError` if the mask differs in size.
    pub fn set_mask(&mut self, mask: Option<NdArray<bool>>) -> Result<()> {
        match mask {
            None => {
                if !self.hardmask {
                    self.mask = None;
                }
            }
            Some(m) => {
                check_shape(&self.data, &m)?;
                if self.hardmask {
                    let old = self.getmaskarray();
                    self.mask = Some(old.zip_with(&m, |&a, &b| a || b)?);
                } else {
                    self.mask = Some(m);
                }
            }
        }
        Ok(())
    }

    /// `a.filled(fill_value)`: the data with masked entries replaced (by the array's fill value if `None`).
    pub fn filled(&self, fill_value: Option<T>) -> NdArray<T> {
        let fill = fill_value.unwrap_or(self.fill_value);
        match &self.mask {
            None => self.data.copy(),
            Some(m) => self
                .data
                .zip_with(m, |&d, &masked| if masked { fill } else { d })
                .unwrap_or_else(|_| unreachable!("mask has the shape of the data")),
        }
    }

    /// `a.compressed()`: the unmasked entries, flattened.
    pub fn compressed(&self) -> NdArray<T> {
        let data = self.data.to_vec();
        let keep: Vec<T> = match &self.mask {
            None => data,
            Some(m) => data
                .into_iter()
                .zip(m.to_vec())
                .filter_map(|(d, masked)| (!masked).then_some(d))
                .collect(),
        };
        NdArray::from_values(keep)
    }

    /// `a.count(axis)`: how many entries are not masked.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn count(&self, axis: Option<isize>) -> Result<NdArray<usize>> {
        match &self.mask {
            None => {
                let n = match axis {
                    None => self.size(),
                    Some(ax) => self.shape()[normalize_axis_public(ax, self.ndim())?],
                };
                let shape = reduced_shape(self.shape(), axis)?;
                Ok(NdArray::from_fn(&shape, |_| n))
            }
            Some(m) => m.map(|&b| usize::from(!b)).sum(axis),
        }
    }

    /// `a.count_masked(axis)` / `numpy.ma.count_masked`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn count_masked(&self, axis: Option<isize>) -> Result<NdArray<usize>> {
        let shape = reduced_shape(self.shape(), axis)?;
        match &self.mask {
            None => Ok(NdArray::from_fn(&shape, |_| 0)),
            Some(m) => m.map(|&b| usize::from(b)).sum(axis),
        }
    }

    /// `numpy.ma.is_masked(a)`: whether any entry is masked.
    pub fn is_masked(&self) -> bool {
        self.mask
            .as_ref()
            .is_some_and(|m| m.to_vec().contains(&true))
    }

    /// `a.copy()`.
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// `a.tolist()`: `None` for masked entries.
    pub fn tolist(&self) -> Vec<Option<T>> {
        let m = self.getmaskarray().to_vec();
        self.data
            .to_vec()
            .into_iter()
            .zip(m)
            .map(|(d, masked)| (!masked).then_some(d))
            .collect()
    }

    /// `a[index]` for a flat position.
    ///
    /// # Errors
    /// `IndexError` if out of range.
    pub fn get_flat(&self, index: usize) -> Result<Option<T>> {
        self.tolist().get(index).copied().ok_or_else(|| {
            NumError::index(format!(
                "index {index} is out of bounds for axis 0 with size {}",
                self.size()
            ))
        })
    }

    /// `a[index] = value` for a flat position: a masked entry takes the value and is unmasked, unless the mask is hard.
    ///
    /// # Errors
    /// `IndexError` if out of range.
    pub fn set_flat(&mut self, index: usize, value: Option<T>) -> Result<()> {
        if index >= self.size() {
            return Err(NumError::index(format!(
                "index {index} is out of bounds for axis 0 with size {}",
                self.size()
            )));
        }
        let mut data = self.data.to_vec();
        let mut mask = self.getmaskarray().to_vec();
        match value {
            Some(v) => {
                if !(self.hardmask && mask[index]) {
                    data[index] = v;
                    mask[index] = false;
                }
            }
            None => mask[index] = true,
        }
        self.data = NdArray::from_vec(data, self.shape())?;
        self.mask = Some(NdArray::from_vec(mask, self.shape())?);
        Ok(())
    }

    fn rebuilt(&self, data: NdArray<T>, mask: Option<NdArray<bool>>) -> Self {
        Self {
            data,
            mask,
            fill_value: self.fill_value,
            hardmask: self.hardmask,
        }
    }

    /// Apply a shape operation to data and mask alike.
    fn both(
        &self,
        f: impl Fn(&NdArray<T>) -> Result<NdArray<T>>,
        g: impl Fn(&NdArray<bool>) -> Result<NdArray<bool>>,
    ) -> Result<Self> {
        let data = f(&self.data)?;
        let mask = self.mask.as_ref().map(g).transpose()?;
        Ok(self.rebuilt(data, mask))
    }

    /// `a.reshape(shape)`.
    ///
    /// # Errors
    /// `ValueError` if the size does not match.
    pub fn reshape(&self, shape: &[isize]) -> Result<Self> {
        self.both(|d| d.reshape(shape), |m| m.reshape(shape))
    }

    /// `a.ravel()`.
    pub fn ravel(&self) -> Self {
        self.rebuilt(self.data.ravel(), self.mask.as_ref().map(NdArray::ravel))
    }

    /// `a.flatten()`.
    pub fn flatten(&self) -> Self {
        self.rebuilt(
            self.data.flatten(),
            self.mask.as_ref().map(NdArray::flatten),
        )
    }

    /// `a.transpose(axes)`.
    ///
    /// # Errors
    /// `ValueError` for a bad permutation.
    pub fn transpose(&self, axes: Option<&[isize]>) -> Result<Self> {
        self.both(|d| d.transpose(axes), |m| m.transpose(axes))
    }

    /// `a.T`.
    pub fn t(&self) -> Self {
        self.transpose(None).unwrap_or_else(|_| self.clone())
    }

    /// `a.swapaxes(a1, a2)`.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn swapaxes(&self, a1: isize, a2: isize) -> Result<Self> {
        self.both(|d| d.swapaxes(a1, a2), |m| m.swapaxes(a1, a2))
    }

    /// `a.squeeze()`.
    ///
    /// # Errors
    /// `ValueError` for an axis that is not of length one.
    pub fn squeeze(&self, axis: Option<isize>) -> Result<Self> {
        self.both(|d| d.squeeze(axis), |m| m.squeeze(axis))
    }

    /// `a.take(indices, axis)`.
    ///
    /// # Errors
    /// `IndexError` for an index out of range.
    pub fn take(&self, indices: &[isize], axis: Option<isize>) -> Result<Self> {
        self.both(|d| d.take(indices, axis), |m| m.take(indices, axis))
    }

    /// `a.repeat(n, axis)`.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn repeat(&self, repeats: usize, axis: Option<isize>) -> Result<Self> {
        self.both(|d| d.repeat(repeats, axis), |m| m.repeat(repeats, axis))
    }
}

impl<F: MaFloat> MaskedArray<F> {
    /// `a.argsort(axis, endwith)`: masked entries sort to the end (or the start if `endwith` is false).
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn argsort(&self, axis: isize, endwith: bool) -> Result<NdArray<usize>> {
        let ax = normalize_axis_public(axis, self.ndim().max(1))?;
        let (lo, hi) = (minimum_fill_value::<F>(), maximum_fill_value::<F>());
        let key = if endwith { lo } else { hi };
        // masked entries get a key that sorts last (first), ties keep order (stable sort)
        let mask = self.getmaskarray();
        let data = self
            .data
            .zip_with(&mask, |&d, &m| if m { key } else { d })?;
        let order = data.argsort(ax as isize)?;
        // stable ordering of masked among themselves is by position, as numpy's fill-and-argsort gives
        Ok(order)
    }

    /// `a.sort(axis, endwith)`: a sorted copy, masked entries at the end (start).
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn sort(&self, axis: isize, endwith: bool) -> Result<Self> {
        let order = self.argsort(axis, endwith)?;
        let ax = normalize_axis_public(axis, self.ndim().max(1))?;
        let d = crate::indexing::take_along_axis(&self.data, &order, ax as isize)?;
        let m = crate::indexing::take_along_axis(&self.getmaskarray(), &order, ax as isize)?;
        let mut out = self.rebuilt(d, Some(m));
        out.shrink_mask();
        Ok(out)
    }
}

/// The shape a reduction along `axis` leaves.
fn reduced_shape(shape: &[usize], axis: Option<isize>) -> Result<Vec<usize>> {
    match axis {
        None => Ok(Vec::new()),
        Some(ax) => {
            let ax = normalize_axis_public(ax, shape.len())?;
            let mut s = shape.to_vec();
            s.remove(ax);
            Ok(s)
        }
    }
}

/// The mask a reduction leaves: masked where every entry of the lane is.
fn all_masked(mask: Option<&NdArray<bool>>, axis: Option<isize>) -> Result<Option<NdArray<bool>>> {
    mask.map(|m| m.all(axis)).transpose()
}

impl<F: MaFloat> MaskedArray<F> {
    fn reduced(&self, data: NdArray<F>, mask: Option<NdArray<bool>>) -> Self {
        let mask = if data.ndim() == 0 {
            mask.filter(|m| m.to_vec().contains(&true))
        } else {
            mask
        };
        Self {
            data,
            mask,
            fill_value: self.fill_value,
            hardmask: false,
        }
    }

    /// `a.sum(axis)`: masked entries count as zero; masked where the whole lane is.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn sum(&self, axis: Option<isize>) -> Result<Self> {
        let d = self.filled(Some(F::zero())).sum(axis)?;
        Ok(self.reduced(d, all_masked(self.mask.as_ref(), axis)?))
    }

    /// `a.prod(axis)`: masked entries count as one.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn prod(&self, axis: Option<isize>) -> Result<Self> {
        let d = self.filled(Some(F::one())).prod(axis)?;
        Ok(self.reduced(d, all_masked(self.mask.as_ref(), axis)?))
    }

    /// `a.mean(axis)`: the sum over the count of unmasked entries.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn mean(&self, axis: Option<isize>) -> Result<Self> {
        let cnt = self.count(axis)?;
        let total = self.filled(Some(F::zero())).sum(axis)?;
        let mut mask = all_masked(self.mask.as_ref(), axis)?;
        let (data, m) = divide_counts(&total, &cnt, 0)?;
        if m.to_vec().contains(&true) {
            let base = mask
                .take()
                .unwrap_or_else(|| NdArray::from_fn(m.shape(), |_| false));
            mask = Some(base.zip_with(&m, |&a, &b| a || b)?);
        }
        Ok(self.reduced(data, mask))
    }

    /// `a.anom(axis)`: the deviations from the mean.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn anom(&self, axis: Option<isize>) -> Result<Self> {
        let m = self.mean(axis)?;
        let mean = match axis {
            None => m.data,
            Some(ax) => m.data.expand_dims(ax_for_keepdims(ax, self.ndim())?)?,
        };
        let m = self.getmaskarray();
        let data = self
            .data
            .zip_with(&mean, |&a, &b| (a, a - b))?
            .zip_with(&m, |&(a, d), &masked| if masked { a } else { d })?;
        Ok(self.rebuilt(data, self.mask.as_ref().map(NdArray::copy)))
    }

    /// `a.var(axis, ddof)`.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn var(&self, axis: Option<isize>, ddof: usize) -> Result<Self> {
        let cnt = self.count(axis)?;
        let anom = self.anom(axis)?;
        let squared = anom.data.map(|&v| v * v);
        let filled = match &anom.mask {
            None => squared,
            Some(m) => squared.zip_with(m, |&v, &masked| if masked { F::zero() } else { v })?,
        };
        let total = filled.sum(axis)?;
        let mut mask = all_masked(self.mask.as_ref(), axis)?;
        let (data, m) = divide_counts(&total, &cnt, ddof)?;
        if m.to_vec().contains(&true) {
            let base = mask
                .take()
                .unwrap_or_else(|| NdArray::from_fn(m.shape(), |_| false));
            mask = Some(base.zip_with(&m, |&a, &b| a || b)?);
        }
        Ok(self.reduced(data, mask.filter(|m| m.to_vec().contains(&true))))
    }

    /// `a.std(axis, ddof)`.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn std(&self, axis: Option<isize>, ddof: usize) -> Result<Self> {
        let v = self.var(axis, ddof)?;
        let data = v.data.map(|x| x.sqrt());
        // numpy takes the square root as a masked ufunc, whose mask is always a full array
        let mask = v.getmaskarray();
        Ok(self.reduced(data, Some(mask)))
    }

    /// A min or max: lanes that are all masked hold the fill value (zero for the scalar `masked`).
    fn extremum(&self, d: NdArray<F>, axis: Option<isize>) -> Result<Self> {
        let mask = all_masked(self.mask.as_ref(), axis)?;
        let fill = if d.ndim() == 0 {
            F::zero()
        } else {
            self.fill_value
        };
        let d = match &mask {
            Some(m) => d.zip_with(m, |&v, &masked| if masked { fill } else { v })?,
            None => d,
        };
        Ok(self.reduced(d, mask))
    }

    /// `a.min(axis)`.
    ///
    /// # Errors
    /// `AxisError` if out of range; `ValueError` for an empty array.
    pub fn min(&self, axis: Option<isize>) -> Result<Self> {
        let d = self.filled(Some(minimum_fill_value())).min(axis)?;
        self.extremum(d, axis)
    }

    /// `a.max(axis)`.
    ///
    /// # Errors
    /// `AxisError` if out of range; `ValueError` for an empty array.
    pub fn max(&self, axis: Option<isize>) -> Result<Self> {
        let d = self.filled(Some(maximum_fill_value())).max(axis)?;
        self.extremum(d, axis)
    }

    /// `a.ptp(axis)`: `max - min`.
    ///
    /// # Errors
    /// as [`MaskedArray::max`].
    pub fn ptp(&self, axis: Option<isize>) -> Result<Self> {
        let (hi, lo) = (self.max(axis)?, self.min(axis)?);
        let data = hi.data.zip_with(&lo.data, |&a, &b| a - b)?;
        Ok(self.reduced(data, all_masked(self.mask.as_ref(), axis)?))
    }

    /// `a.argmax(axis)`: masked entries are filled with the smallest value first.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn argmax(&self, axis: Option<isize>) -> Result<NdArray<usize>> {
        self.filled(Some(maximum_fill_value())).argmax(axis)
    }

    /// `a.argmin(axis)`.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn argmin(&self, axis: Option<isize>) -> Result<NdArray<usize>> {
        self.filled(Some(minimum_fill_value())).argmin(axis)
    }

    /// `a.cumsum(axis)`: masked entries count as zero and stay masked.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn cumsum(&self, axis: Option<isize>) -> Result<Self> {
        let d = self.filled(Some(F::zero())).cumsum(axis)?;
        let m = self.mask.as_ref().map(|m| match axis {
            None => m.ravel(),
            Some(_) => m.copy(),
        });
        Ok(self.rebuilt(d, m))
    }

    /// `a.cumprod(axis)`.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn cumprod(&self, axis: Option<isize>) -> Result<Self> {
        let d = self.filled(Some(F::one())).cumprod(axis)?;
        let m = self.mask.as_ref().map(|m| match axis {
            None => m.ravel(),
            Some(_) => m.copy(),
        });
        Ok(self.rebuilt(d, m))
    }

    /// `a.any(axis)`: masked entries are ignored.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn any(&self, axis: Option<isize>) -> Result<NdArray<bool>> {
        self.filled(Some(F::zero())).any(axis)
    }

    /// `a.all(axis)`: masked entries are ignored.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn all(&self, axis: Option<isize>) -> Result<NdArray<bool>> {
        self.filled(Some(F::one())).all(axis)
    }

    /// `numpy.ma.median(a, axis)`: the median of the unmasked entries of each lane; masked for an empty lane.
    ///
    /// # Errors
    /// `AxisError` if out of range.
    pub fn median(&self, axis: Option<isize>) -> Result<Self> {
        let (shape, lanes) = self.lanes(axis)?;
        let mut data = Vec::with_capacity(lanes.len());
        let mut mask = Vec::with_capacity(lanes.len());
        for lane in &lanes {
            if lane.is_empty() {
                data.push(F::zero());
                mask.push(true);
                continue;
            }
            let s = sort_floats(lane);
            let n = s.len();
            data.push(if n % 2 == 1 {
                s[n / 2]
            } else {
                (s[n / 2 - 1] + s[n / 2]) / F::from(2.0).unwrap_or_else(F::one)
            });
            mask.push(false);
        }
        let mask = NdArray::from_vec(mask, &shape)?;
        Ok(self.reduced(NdArray::from_vec(data, &shape)?, Some(mask)))
    }

    /// The unmasked entries of each lane along `axis` (all of them if `None`), and the shape of the result.
    fn lanes(&self, axis: Option<isize>) -> Result<(Vec<usize>, Vec<Vec<F>>)> {
        let shape = reduced_shape(self.shape(), axis)?;
        let Some(ax) = axis else {
            return Ok((shape, vec![self.compressed().to_vec()]));
        };
        let ax = normalize_axis_public(ax, self.ndim())?;
        let d = self.data.moveaxis(&[ax as isize], &[-1])?.to_vec();
        let m = self
            .getmaskarray()
            .moveaxis(&[ax as isize], &[-1])?
            .to_vec();
        let n = self.shape()[ax];
        let lanes = if n == 0 {
            vec![Vec::new(); shape.iter().product()]
        } else {
            d.chunks(n)
                .zip(m.chunks(n))
                .map(|(dc, mc)| {
                    dc.iter()
                        .zip(mc)
                        .filter_map(|(&v, &masked)| (!masked).then_some(v))
                        .collect()
                })
                .collect()
        };
        Ok((shape, lanes))
    }

    /// `a.view()` sharing the data.
    pub fn view(&self) -> Self {
        Self {
            data: self.data.view(),
            mask: self.mask.as_ref().map(NdArray::view),
            fill_value: self.fill_value,
            hardmask: self.hardmask,
        }
    }
}

fn ax_for_keepdims(axis: isize, ndim: usize) -> Result<isize> {
    Ok(isize::try_from(normalize_axis_public(axis, ndim)?).unwrap_or(0))
}

/// `total / (cnt - ddof)`, and where that division leaves its domain (a count of zero or less).
fn divide_counts<F: MaFloat>(
    total: &NdArray<F>,
    cnt: &NdArray<usize>,
    ddof: usize,
) -> Result<(NdArray<F>, NdArray<bool>)> {
    let bad = cnt.map(|&c| c <= ddof);
    let data = total.zip_with(cnt, |&t, &c| {
        if c <= ddof {
            t
        } else {
            t / F::from(c - ddof).unwrap_or_else(F::one)
        }
    })?;
    Ok((data, bad))
}

impl<F: MaFloat> fmt::Display for MaskedArray<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = self
            .tolist()
            .into_iter()
            .map(|v| v.map_or_else(|| "--".to_string(), |x| format!("{x}")))
            .collect::<Vec<_>>();
        write!(f, "[{}]", shown.join(" "))
    }
}

/// Join arrays along an axis (`numpy.ma.concatenate`).
///
/// # Errors
/// As `numpy.concatenate`.
pub fn concatenate<F: MaFloat>(arrays: &[&MaskedArray<F>], axis: isize) -> Result<MaskedArray<F>> {
    let data: Vec<&NdArray<F>> = arrays.iter().map(|a| &a.data).collect();
    let masks: Vec<NdArray<bool>> = arrays.iter().map(|a| a.getmaskarray()).collect();
    let mask_refs: Vec<&NdArray<bool>> = masks.iter().collect();
    let d = manipulation::concatenate(&data, axis)?;
    let m = manipulation::concatenate(&mask_refs, axis)?;
    let any = arrays.iter().any(|a| a.mask.is_some());
    let first = arrays
        .first()
        .map_or_else(default_fill_value, |a| a.fill_value);
    Ok(MaskedArray {
        data: d,
        mask: any.then_some(m),
        fill_value: first,
        hardmask: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arr(v: &[f64], m: &[bool]) -> MaskedArray<f64> {
        MaskedArray::new(
            NdArray::from_values(v.to_vec()),
            Some(NdArray::from_values(m.to_vec())),
        )
        .unwrap()
    }

    #[test]
    fn sum_skips_masked() {
        let a = arr(&[1.0, 2.0, 3.0], &[false, true, false]);
        assert_eq!(a.sum(None).unwrap().data().to_vec(), [4.0]);
        assert_eq!(a.count(None).unwrap().to_vec(), [2]);
    }

    #[test]
    fn mean_var_of_masked() {
        let a = arr(&[1.0, 2.0, 3.0, 100.0], &[false, false, false, true]);
        assert_eq!(a.mean(None).unwrap().data().to_vec(), [2.0]);
        assert_eq!(a.var(None, 0).unwrap().data().to_vec(), [2.0 / 3.0]);
    }

    #[test]
    fn all_masked_gives_masked() {
        let a = arr(&[1.0, 2.0], &[true, true]);
        let s = a.sum(None).unwrap();
        assert_eq!(s.mask().unwrap().to_vec(), [true]);
        assert!(a.mean(None).unwrap().is_masked());
    }

    #[test]
    fn sort_puts_masked_last() {
        let a = arr(&[3.0, 1.0, 2.0], &[false, true, false]);
        let s = a.sort(0, true).unwrap();
        assert_eq!(s.tolist(), [Some(2.0), Some(3.0), None]);
    }

    #[test]
    fn median_ignores_masked() {
        let a = arr(&[1.0, 9.0, 3.0, 5.0], &[false, true, false, false]);
        assert_eq!(a.median(None).unwrap().data().to_vec(), [3.0]);
    }
}
