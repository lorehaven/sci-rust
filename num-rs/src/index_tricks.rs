//! The index tricks: `r_`, `c_`, `mgrid`, `ogrid`, `s_` and `index_exp`.
//!
//! NumPy writes them as objects that are indexed (`np.r_[1:4, 7]`); Rust has no such syntax, so each is a function that
//! takes the same pieces as a list.

use std::ops::{Add, Mul};

use num_core::{NumCast, ToPrimitive};

use crate::error::{NumError, Result};
use crate::ndarray::{Idx, NdArray};

/// A piece of `r_[...]` or `c_[...]`.
#[derive(Clone, Debug)]
pub enum RPart<T> {
    /// An array (or list) as it is.
    Array(NdArray<T>),
    /// A scalar: an array of one element.
    Scalar(T),
    /// A slice `start:stop:step` with a real step: `arange(start, stop, step)`.
    Range {
        /// First value.
        start: T,
        /// End, not included.
        stop: T,
        /// Step.
        step: T,
    },
    /// A slice with an imaginary step `start:stop:numj`: `linspace(start, stop, num)`.
    Linspace {
        /// First value.
        start: f64,
        /// Last value.
        stop: f64,
        /// Number of points.
        num: usize,
    },
}

/// How the pieces of [`concatenator`] are put together: `r_` is `axis 0, ndmin 1, trans1d -1`, `c_` is `axis -1, ndmin 2,
/// trans1d 0`.
#[derive(Clone, Copy, Debug)]
pub struct Concatenator {
    /// The axis to join along.
    pub axis: isize,
    /// Pieces get at least this many dimensions.
    pub ndmin: usize,
    /// Where the original axis goes when a piece has fewer dimensions than `ndmin` (-1: no change).
    pub trans1d: isize,
}

fn to_ndmin<T: Clone>(a: &NdArray<T>, ndmin: usize) -> Result<NdArray<T>> {
    if a.ndim() >= ndmin {
        return Ok(a.view());
    }
    let mut shape = vec![1_isize; ndmin - a.ndim()];
    shape.extend(a.shape().iter().map(|&n| isize::try_from(n).unwrap_or(0)));
    a.reshape(&shape)
}

/// The engine of `r_` and `c_` (`AxisConcatenator.__getitem__`).
///
/// # Errors
/// `ValueError` for no pieces or shapes that do not fit, `AxisError`.
pub fn concatenator<T>(parts: &[RPart<T>], how: Concatenator) -> Result<NdArray<T>>
where
    T: Copy + NumCast + ToPrimitive + Add<Output = T> + Mul<Output = T>,
{
    let mut objs: Vec<NdArray<T>> = Vec::with_capacity(parts.len());
    for part in parts {
        let (base, from_slice) = match part {
            RPart::Array(a) => (a.view(), false),
            RPart::Scalar(v) => (NdArray::from_values(vec![*v]).reshape(&[])?, false),
            RPart::Range { start, stop, step } => (crate::arange(*start, *stop, *step)?, true),
            RPart::Linspace { start, stop, num } => {
                let l = crate::linspace(*start, *stop, *num, true);
                (
                    l.map(|&v| {
                        <T as NumCast>::from(v).unwrap_or_else(|| {
                            <T as NumCast>::from(0).unwrap_or_else(|| unreachable!())
                        })
                    }),
                    true,
                )
            }
        };
        let item_ndim = base.ndim();
        let mut obj = to_ndmin(&base, how.ndmin)?;
        if from_slice {
            if how.trans1d != -1 {
                obj = obj.swapaxes(-1, how.trans1d)?;
            }
        } else if how.trans1d != -1 && item_ndim < how.ndmin {
            let k2 = how.ndmin - item_ndim;
            let mut k1 = how.trans1d;
            if k1 < 0 {
                k1 += isize::try_from(k2).unwrap_or(0) + 1;
            }
            let k1 = usize::try_from(k1).unwrap_or(0);
            let def: Vec<isize> = (0..how.ndmin)
                .map(|i| isize::try_from(i).unwrap_or(0))
                .collect();
            let mut axes: Vec<isize> = def[..k1].to_vec();
            axes.extend_from_slice(&def[k2..]);
            axes.extend_from_slice(&def[k1..k2]);
            obj = obj.transpose(Some(&axes))?;
        }
        objs.push(obj);
    }
    let refs: Vec<&NdArray<T>> = objs.iter().collect();
    crate::concatenate(&refs, how.axis)
}

/// `numpy.r_[...]`: pieces joined along the first axis (slices become `arange` or `linspace`, scalars one-element arrays).
///
/// # Errors
/// `ValueError` for no pieces or shapes that do not fit.
pub fn r_<T>(parts: &[RPart<T>]) -> Result<NdArray<T>>
where
    T: Copy + NumCast + ToPrimitive + Add<Output = T> + Mul<Output = T>,
{
    concatenator(
        parts,
        Concatenator {
            axis: 0,
            ndmin: 1,
            trans1d: -1,
        },
    )
}

/// `numpy.c_[...]`: pieces joined along the last axis, one-dimensional pieces as columns.
///
/// # Errors
/// `ValueError` for no pieces or shapes that do not fit.
pub fn c_<T>(parts: &[RPart<T>]) -> Result<NdArray<T>>
where
    T: Copy + NumCast + ToPrimitive + Add<Output = T> + Mul<Output = T>,
{
    concatenator(
        parts,
        Concatenator {
            axis: -1,
            ndmin: 2,
            trans1d: 0,
        },
    )
}

/// How a slice of `mgrid[...]` or `ogrid[...]` steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GridStep {
    /// A real step: `start:stop:step`.
    By(f64),
    /// An imaginary step `start:stop:numj`: this many points, both ends included.
    Count(usize),
}

/// One slice of `mgrid[...]` or `ogrid[...]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridSlice {
    /// `start` (0 when omitted).
    pub start: f64,
    /// `stop`.
    pub stop: f64,
    /// The step (1 when omitted).
    pub step: GridStep,
}

impl GridSlice {
    /// `start:stop`.
    #[must_use]
    pub const fn new(start: f64, stop: f64) -> Self {
        Self {
            start,
            stop,
            step: GridStep::By(1.0),
        }
    }

    /// `start:stop:step`.
    #[must_use]
    pub const fn with_step(start: f64, stop: f64, step: f64) -> Self {
        Self {
            start,
            stop,
            step: GridStep::By(step),
        }
    }

    /// `start:stop:numj`.
    #[must_use]
    pub const fn points(start: f64, stop: f64, num: usize) -> Self {
        Self {
            start,
            stop,
            step: GridStep::Count(num),
        }
    }

    fn size(&self) -> usize {
        match self.step {
            GridStep::Count(n) => n,
            GridStep::By(step) => ((self.stop - self.start) / step).ceil().max(0.0) as usize,
        }
    }

    fn values(&self) -> Vec<f64> {
        let n = self.size();
        match self.step {
            GridStep::Count(count) => {
                let step = if count == 1 {
                    1.0
                } else {
                    (self.stop - self.start) / (count as f64 - 1.0)
                };
                (0..n).map(|i| i as f64 * step + self.start).collect()
            }
            GridStep::By(step) => (0..n).map(|i| i as f64 * step + self.start).collect(),
        }
    }
}

/// `numpy.mgrid[a:b:c]` with one slice: the one-dimensional range (`arange`, or `linspace` for a count).
#[must_use]
pub fn mgrid1(slice: GridSlice) -> NdArray<f64> {
    match slice.step {
        GridStep::By(_) => {
            let v: Vec<f64> = (0..slice.size())
                .map(|i| {
                    slice.start
                        + i as f64
                            * match slice.step {
                                GridStep::By(s) => s,
                                GridStep::Count(_) => 1.0,
                            }
                })
                .collect();
            NdArray::from_values(v)
        }
        GridStep::Count(_) => NdArray::from_values(slice.values()),
    }
}

/// `numpy.mgrid[a:b, c:d, ...]`: the dense mesh, an array of shape `(len(slices), n1, n2, ...)`.
///
/// # Errors
/// `ValueError` for no slices.
pub fn mgrid(slices: &[GridSlice]) -> Result<NdArray<f64>> {
    if slices.is_empty() {
        return Err(NumError::value("mgrid needs at least one slice"));
    }
    let sizes: Vec<usize> = slices.iter().map(GridSlice::size).collect();
    let total: usize = sizes.iter().product();
    let mut data = Vec::with_capacity(slices.len() * total);
    for (k, s) in slices.iter().enumerate() {
        let vals = s.values();
        let inner: usize = sizes[k + 1..].iter().product();
        for flat in 0..total {
            data.push(vals[(flat / inner.max(1)) % sizes[k].max(1)]);
        }
    }
    let mut shape = vec![slices.len()];
    shape.extend(sizes);
    NdArray::from_vec(data, &shape)
}

/// `numpy.ogrid[a:b, c:d, ...]`: the open mesh, one array per slice, each of full length on its own axis and one elsewhere.
///
/// # Errors
/// `ValueError` for no slices.
pub fn ogrid(slices: &[GridSlice]) -> Result<Vec<NdArray<f64>>> {
    if slices.is_empty() {
        return Err(NumError::value("ogrid needs at least one slice"));
    }
    let n = slices.len();
    slices
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let mut shape = vec![1_usize; n];
            shape[k] = s.size();
            NdArray::from_vec(s.values(), &shape)
        })
        .collect()
}

/// `numpy.s_[...]`: the index expression as written (here a list of [`Idx`]).
#[must_use]
pub fn s_(index: &[Idx]) -> Vec<Idx> {
    index.to_vec()
}

/// `numpy.index_exp[...]`: like [`s_`], and always a list (a tuple in NumPy).
#[must_use]
pub fn index_exp(index: &[Idx]) -> Vec<Idx> {
    index.to_vec()
}
