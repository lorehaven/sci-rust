//! Methods of `ndarray` that are a routine of NumPy's seen from the array: `a.take(...)`, `a.repeat(...)`, `a.tolist()`.

use super::{Flags, NdArray, Nested};
use crate::error::Result;
use num_core::Complex;

impl<T: Clone> NdArray<T> {
    /// `a.tolist()`: the nested lists, innermost last.
    #[must_use]
    pub fn tolist(&self) -> Nested<T> {
        fn level<T: Clone>(shape: &[usize], data: &[T], at: &mut usize) -> Nested<T> {
            match shape {
                [] => {
                    *at += 1;
                    Nested::Item(data[*at - 1].clone())
                }
                [n, rest @ ..] => Nested::List((0..*n).map(|_| level(rest, data, at)).collect()),
            }
        }
        level(&self.shape, &self.to_vec(), &mut 0)
    }

    /// `a.data`: the elements as the buffer holds them (the whole buffer, in storage order; use [`NdArray::to_vec`] for
    /// this array's elements in C order).
    #[must_use]
    pub fn data(&self) -> Vec<T> {
        self.buf.borrow().clone()
    }

    /// `a.flags`.
    #[must_use]
    pub fn flags(&self) -> Flags {
        Flags {
            c_contiguous: self.is_c_contiguous(),
            f_contiguous: self.is_f_contiguous(),
            owndata: std::rc::Rc::strong_count(&self.buf) == 1
                && self.offset == 0
                && self.buf.borrow().len() == self.size(),
            writeable: self.writeable.get(),
        }
    }

    /// `a.T` as NumPy spells it for a method call: the axes reversed, a view.
    #[must_use]
    #[allow(non_snake_case)]
    pub fn T(&self) -> Self {
        self.t()
    }

    /// `a.repeat(repeats, axis)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn repeat(&self, repeats: usize, axis: Option<isize>) -> Result<Self> {
        crate::manipulation::repeat(self, repeats, axis)
    }

    /// `a.take(indices, axis)`.
    ///
    /// # Errors
    /// `IndexError` for an index out of bounds; `AxisError`.
    pub fn take(&self, indices: &[isize], axis: Option<isize>) -> Result<Self> {
        crate::manipulation::take(self, indices, axis)
    }

    /// `a.compress(condition, axis)`.
    ///
    /// # Errors
    /// `AxisError` if the axis is out of range.
    pub fn compress(&self, condition: &[bool], axis: Option<isize>) -> Result<Self> {
        crate::indexing::compress(condition, self, axis)
    }

    /// `a.nonzero()`.
    ///
    /// # Errors
    /// `ValueError` for a zero-dimensional array.
    pub fn nonzero(&self) -> Result<Vec<NdArray<usize>>>
    where
        T: num_core::Zero,
    {
        crate::indexing::nonzero(self)
    }

    /// `a.partition(kth, axis)`: rearranged so that the element at `kth` is where a sort would put it, the ones before it
    /// not greater and the ones after it not smaller (this one sorts the lanes, which satisfies that).
    ///
    /// # Errors
    /// `ValueError` if `kth` is out of bounds; `AxisError`.
    pub fn partition(&self, kth: isize, axis: isize) -> Result<Self>
    where
        T: PartialOrd + 'static,
    {
        crate::sorting::partition(self, kth, axis)
    }

    /// `a.argpartition(kth, axis)`.
    ///
    /// # Errors
    /// `ValueError` if `kth` is out of bounds; `AxisError`.
    pub fn argpartition(&self, kth: isize, axis: isize) -> Result<NdArray<usize>>
    where
        T: PartialOrd + 'static,
    {
        crate::sorting::argpartition(self, kth, axis)
    }
}

impl<T: Clone + num_core::Zero> NdArray<T> {
    /// `a.resize(new_shape)`: the flattened data cut to the new size, or padded with zeros when the new shape is
    /// larger (NumPy resizes in place and the `refcheck` argument concerns Python references, so neither applies
    /// here: this gives the new array). Unlike [`crate::resize`] (`numpy.resize`), the data is not repeated.
    ///
    /// # Errors
    /// `ValueError` if the shape cannot be built (never for a valid shape).
    pub fn resize(&self, new_shape: &[usize]) -> Result<Self> {
        let size: usize = new_shape.iter().product();
        let mut data = self.to_vec();
        data.resize(size, T::zero());
        Self::from_vec(data, new_shape)
    }
}

impl NdArray<isize> {
    /// `a.choose(choices, mode)` for an array of indices into `choices`.
    ///
    /// # Errors
    /// See [`crate::choose`].
    pub fn choose<T: Clone>(
        &self,
        choices: &[&NdArray<T>],
        mode: crate::indexing::Mode,
    ) -> Result<NdArray<T>> {
        crate::indexing::choose(self, choices, mode)
    }
}

impl NdArray<f64> {
    /// `a.round(decimals)`: to the nearest, halves to even (as NumPy does).
    #[must_use]
    pub fn round(&self, decimals: i32) -> Self {
        let scale = 10_f64.powi(decimals.abs());
        self.map(|&x| {
            if decimals >= 0 {
                (x * scale).round_ties_even() / scale
            } else {
                (x / scale).round_ties_even() * scale
            }
        })
    }
}

impl<T: Clone + num_core::Float> NdArray<Complex<T>> {
    /// `a.real`.
    #[must_use]
    pub fn real(&self) -> NdArray<T> {
        self.map(|z| z.re)
    }

    /// `a.imag`.
    #[must_use]
    pub fn imag(&self) -> NdArray<T> {
        self.map(|z| z.im)
    }

    /// `a.conj()`.
    #[must_use]
    pub fn conj(&self) -> Self {
        self.map(|z| Complex {
            re: z.re,
            im: -z.im,
        })
    }
}
