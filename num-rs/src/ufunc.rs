//! `numpy.ufunc`: a binary function with its `reduce`, `accumulate`, `outer`, `at` and `reduceat` methods.
//!
//! A `Ufunc<T>` is one function on one element type (NumPy's ufuncs have a loop per type): `Ufunc::<f64>::add()` is
//! `numpy.add` for `float64`.

use crate::error::{NumError, Result};
use crate::ndarray::{Idx, NdArray};
use crate::promotion::Arith;
use num_core::{One, Zero};

/// A binary function on `T` that works on arrays: `numpy.add`, `numpy.maximum`, ...
#[derive(Clone, Copy, Debug)]
pub struct Ufunc<T> {
    name: &'static str,
    func: fn(T, T) -> T,
    identity: Option<T>,
}

impl<T: Copy> Ufunc<T> {
    /// A ufunc from a function and its identity (the value `reduce` gives for nothing at all, if it has one).
    #[must_use]
    pub const fn new(name: &'static str, func: fn(T, T) -> T, identity: Option<T>) -> Self {
        Self {
            name,
            func,
            identity,
        }
    }

    /// `ufunc.__name__`.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// `ufunc.nin`: the number of inputs.
    #[must_use]
    pub const fn nin(&self) -> usize {
        2
    }

    /// `ufunc.nout`: the number of outputs.
    #[must_use]
    pub const fn nout(&self) -> usize {
        1
    }

    /// `ufunc.nargs`: inputs and outputs.
    #[must_use]
    pub const fn nargs(&self) -> usize {
        3
    }

    /// `ufunc.ntypes`: the number of loops. A `Ufunc<T>` has the one for `T`.
    #[must_use]
    pub const fn ntypes(&self) -> usize {
        1
    }

    /// `ufunc.types`: the loops, as NumPy writes them (`dd->d`), for `T` only.
    #[must_use]
    pub fn types(&self) -> Vec<String>
    where
        T: crate::dtype::HasDType,
    {
        let code = type_code(T::dtype().name());
        vec![format!("{code}{code}->{code}")]
    }

    /// `ufunc.signature`: `None` for the elementwise functions.
    #[must_use]
    pub const fn signature(&self) -> Option<&'static str> {
        None
    }

    /// `ufunc.identity`: what reducing nothing gives (`0` for `add`, `1` for `multiply`, `None` for `maximum`).
    #[must_use]
    pub const fn identity(&self) -> Option<T> {
        self.identity
    }

    /// `ufunc(x1, x2)`: the function on two arrays, broadcast.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn call(&self, x1: &NdArray<T>, x2: &NdArray<T>) -> Result<NdArray<T>> {
        x1.zip_with(x2, |&a, &b| (self.func)(a, b))
    }

    fn fold(&self, lane: &[T]) -> Result<T> {
        let mut it = lane.iter().copied();
        match it.next() {
            Some(first) => Ok(it.fold(first, self.func)),
            None => self.identity.ok_or_else(|| {
                NumError::value(format!(
                    "zero-size array to reduction operation {} which has no identity",
                    self.name
                ))
            }),
        }
    }

    /// `ufunc.reduce(array, axis)`: the function applied along `axis` (all axes for `None`) from the first element on.
    ///
    /// # Errors
    /// `ValueError` for an empty lane when the ufunc has no identity; `AxisError`.
    pub fn reduce(&self, array: &NdArray<T>, axis: Option<isize>) -> Result<NdArray<T>> {
        let (shape, rows) = array.lanes(axis)?;
        NdArray::from_vec(
            rows.iter().map(|r| self.fold(r)).collect::<Result<_>>()?,
            &shape,
        )
    }

    /// `ufunc.accumulate(array, axis)`: the running result of the function along `axis`.
    ///
    /// # Errors
    /// `TypeError` for a zero-dimensional array; `AxisError` for an axis out of range.
    pub fn accumulate(&self, array: &NdArray<T>, axis: isize) -> Result<NdArray<T>> {
        if array.ndim() == 0 {
            return Err(NumError::new(
                crate::error::ErrorKind::Type,
                "cannot accumulate on a scalar",
            ));
        }
        let ax = crate::ndarray::normalize_axis_public(axis, array.ndim())?;
        array.along_axis(ax, array.shape()[ax], |lane| {
            let mut out: Vec<T> = Vec::with_capacity(lane.len());
            for &x in lane {
                let next = out.last().map_or(x, |&acc| (self.func)(acc, x));
                out.push(next);
            }
            out
        })
    }

    /// `ufunc.outer(A, B)`: the function on every pair, shaped like `A` followed by `B`.
    ///
    /// # Errors
    /// Never in practice.
    pub fn outer(&self, a: &NdArray<T>, b: &NdArray<T>) -> Result<NdArray<T>> {
        let (av, bv) = (a.to_vec(), b.to_vec());
        let mut shape = a.shape().to_vec();
        shape.extend_from_slice(b.shape());
        let data = av
            .iter()
            .flat_map(|&x| bv.iter().map(move |&y| (self.func)(x, y)))
            .collect();
        NdArray::from_vec(data, &shape)
    }

    /// `ufunc.at(a, indices, b)`: `a[i] = f(a[i], b[k])` in place for each index in turn, so repeated indices all count.
    /// `a` is indexed along its first axis; `b` is broadcast to the shape of `a[indices]`.
    ///
    /// # Errors
    /// `IndexError` for an index out of bounds; `ValueError` if `b` does not broadcast.
    pub fn at(&self, a: &NdArray<T>, indices: &[isize], b: &NdArray<T>) -> Result<()> {
        if a.ndim() == 0 {
            return Err(NumError::index(
                "too many indices for array: array is 0-dimensional, but 1 were indexed",
            ));
        }
        let mut target = vec![indices.len()];
        target.extend_from_slice(&a.shape()[1..]);
        let b = b.broadcast_to(&target)?;
        for (k, &i) in indices.iter().enumerate() {
            let row = a.slice(&[Idx::at(i)])?;
            let operand = b.slice(&[Idx::at(isize::try_from(k).unwrap_or(0))])?;
            row.assign(&row.zip_with(&operand, |&x, &y| (self.func)(x, y))?)?;
        }
        Ok(())
    }

    /// `ufunc.reduceat(array, indices, axis)`: reductions of the slices `indices[i]..indices[i + 1]` along `axis` (the last
    /// one to the end); where an index is not below the next, the single element at it.
    ///
    /// # Errors
    /// `IndexError` for an index out of range; `AxisError`.
    pub fn reduceat(
        &self,
        array: &NdArray<T>,
        indices: &[isize],
        axis: isize,
    ) -> Result<NdArray<T>> {
        let ax = crate::ndarray::normalize_axis_public(axis, array.ndim())?;
        let n = array.shape()[ax];
        let starts = indices
            .iter()
            .map(|&i| {
                usize::try_from(i).ok().filter(|&u| u < n).ok_or_else(|| {
                    NumError::index(format!(
                        "index {i} out-of-bounds in {}.reduceat [0, {n})",
                        self.name
                    ))
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        let mut failure = None;
        let out = array.along_axis(ax, starts.len(), |lane| {
            (0..starts.len())
                .map(|k| {
                    let (s, e) = (starts[k], starts.get(k + 1).copied().unwrap_or(n));
                    let slice = if s < e { &lane[s..e] } else { &lane[s..=s] };
                    self.fold(slice).unwrap_or_else(|err| {
                        failure = Some(err);
                        lane[s]
                    })
                })
                .collect()
        })?;
        failure.map_or(Ok(out), Err)
    }
}

fn type_code(name: &str) -> char {
    match name {
        "bool" => '?',
        "int8" => 'b',
        "uint8" => 'B',
        "int16" => 'h',
        "uint16" => 'H',
        "int32" => 'i',
        "uint32" => 'I',
        "int64" => 'l',
        "uint64" => 'L',
        "float32" => 'f',
        "float64" => 'd',
        "complex64" => 'F',
        _ => 'D',
    }
}

impl<T: Arith + Zero + One> Ufunc<T> {
    /// `numpy.add`.
    #[must_use]
    pub fn add() -> Self {
        Self::new("add", Arith::add_, Some(T::zero()))
    }

    /// `numpy.subtract`.
    #[must_use]
    pub fn subtract() -> Self {
        Self::new("subtract", Arith::sub_, None)
    }

    /// `numpy.multiply`.
    #[must_use]
    pub fn multiply() -> Self {
        Self::new("multiply", Arith::mul_, Some(T::one()))
    }
}

impl<T: Copy + PartialOrd> Ufunc<T> {
    /// `numpy.maximum` (a NaN wins).
    #[must_use]
    pub fn maximum() -> Self {
        Self::new(
            "maximum",
            |a, b| {
                if a.partial_cmp(&a).is_none() || b.partial_cmp(&b).is_none() {
                    if a.partial_cmp(&a).is_none() { a } else { b }
                } else if b > a {
                    b
                } else {
                    a
                }
            },
            None,
        )
    }

    /// `numpy.minimum` (a NaN wins).
    #[must_use]
    pub fn minimum() -> Self {
        Self::new(
            "minimum",
            |a, b| {
                if a.partial_cmp(&a).is_none() || b.partial_cmp(&b).is_none() {
                    if a.partial_cmp(&a).is_none() { a } else { b }
                } else if b < a {
                    b
                } else {
                    a
                }
            },
            None,
        )
    }
}

impl Ufunc<bool> {
    /// `numpy.logical_and` on booleans.
    #[must_use]
    pub const fn logical_and() -> Self {
        Self::new("logical_and", |a, b| a && b, Some(true))
    }

    /// `numpy.logical_or` on booleans.
    #[must_use]
    pub const fn logical_or() -> Self {
        Self::new("logical_or", |a, b| a || b, Some(false))
    }

    /// `numpy.logical_xor` on booleans.
    #[must_use]
    pub const fn logical_xor() -> Self {
        Self::new("logical_xor", |a, b| a != b, Some(false))
    }
}
