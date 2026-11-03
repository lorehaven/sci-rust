//! Elementwise work with broadcasting, and the operators built on it.

use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

use super::{NdArray, shape_repr};
use crate::error::{NumError, Result};
use crate::math::DivMod;
use crate::promotion::{Arith, ResultType, TrueDiv};

/// `numpy.broadcast_shapes(*shapes)`.
///
/// # Errors
/// `ValueError` if the shapes cannot be broadcast together.
pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    let nd = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1_usize; nd];
    for shape in shapes {
        let lead = nd - shape.len();
        for (a, &n) in shape.iter().enumerate() {
            let slot = &mut out[lead + a];
            if *slot == 1 {
                *slot = n;
            } else if n != 1 && n != *slot {
                let list = shapes
                    .iter()
                    .map(|s| {
                        format!(
                            "({}{})",
                            s.iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(","),
                            if s.len() == 1 { "," } else { "" }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                return Err(NumError::value(format!(
                    "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape {} and arg 1 ({list})",
                    shape_repr(shapes[0])
                )));
            }
        }
    }
    Ok(out)
}

impl<T> NdArray<T> {
    /// `numpy.vectorize(f)(a)`: `f` applied to every element.
    pub fn map<U>(&self, mut f: impl FnMut(&T) -> U) -> NdArray<U> {
        let buf = self.buf.borrow();
        let data = if self.is_c_contiguous() {
            buf[self.offset..self.offset + self.size()]
                .iter()
                .map(&mut f)
                .collect()
        } else {
            self.offsets().into_iter().map(|o| f(&buf[o])).collect()
        };
        NdArray::from_vec(data, &self.shape).unwrap_or_else(|_| unreachable!("same shape"))
    }

    /// `f(a, b)` for every pair of elements, the two broadcast against each other.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn zip_with<U, V>(
        &self,
        other: &NdArray<U>,
        mut f: impl FnMut(&T, &U) -> V,
    ) -> Result<NdArray<V>> {
        let shape = broadcast_shapes(&[&self.shape, &other.shape]).map_err(|_| {
            NumError::value(format!(
                "operands could not be broadcast together with shapes {} {} ",
                shape_repr(&self.shape).replace(", ", ","),
                shape_repr(&other.shape).replace(", ", ",")
            ))
        })?;
        if self.shape == shape
            && other.shape == shape
            && self.is_c_contiguous()
            && other.is_c_contiguous()
        {
            let (abuf, bbuf) = (self.buf.borrow(), other.buf.borrow());
            let n = self.size();
            let data = abuf[self.offset..self.offset + n]
                .iter()
                .zip(&bbuf[other.offset..other.offset + n])
                .map(|(x, y)| f(x, y))
                .collect();
            return NdArray::from_vec(data, &shape);
        }
        let (a, b) = (self.broadcast_to(&shape)?, other.broadcast_to(&shape)?);
        let (abuf, bbuf) = (a.buf.borrow(), b.buf.borrow());
        let size: usize = shape.iter().product();
        let nd = shape.len();
        if size == 0 {
            return NdArray::from_vec(Vec::new(), &shape);
        }
        let to_pos = |p: isize| usize::try_from(p).unwrap_or(0);
        let mut pa = isize::try_from(a.offset).unwrap_or(0);
        let mut pb = isize::try_from(b.offset).unwrap_or(0);
        if nd == 0 {
            return NdArray::from_vec(vec![f(&abuf[to_pos(pa)], &bbuf[to_pos(pb)])], &shape);
        }
        // walk the outer axes with an odometer and run each stretch along the last axis in a tight loop (the common cases
        // of a stride of one or zero, a scalar or a row broadcast, over slices)
        let inner = shape[nd - 1];
        let (sa, sb) = (a.strides[nd - 1], b.strides[nd - 1]);
        let mut data = Vec::with_capacity(size);
        let mut index = vec![0_usize; nd - 1];
        for _ in 0..size / inner {
            let (ia, ib) = (to_pos(pa), to_pos(pb));
            match (sa, sb) {
                (1, 1) => data.extend(
                    abuf[ia..ia + inner]
                        .iter()
                        .zip(&bbuf[ib..ib + inner])
                        .map(|(x, y)| f(x, y)),
                ),
                (1, 0) => {
                    let y = &bbuf[ib];
                    data.extend(abuf[ia..ia + inner].iter().map(|x| f(x, y)));
                }
                (0, 1) => {
                    let x = &abuf[ia];
                    data.extend(bbuf[ib..ib + inner].iter().map(|y| f(x, y)));
                }
                (0, 0) => {
                    let (x, y) = (&abuf[ia], &bbuf[ib]);
                    data.extend((0..inner).map(|_| f(x, y)));
                }
                _ => {
                    let (mut qa, mut qb) = (pa, pb);
                    for _ in 0..inner {
                        data.push(f(&abuf[to_pos(qa)], &bbuf[to_pos(qb)]));
                        qa += sa;
                        qb += sb;
                    }
                }
            }
            for axis in (0..nd - 1).rev() {
                index[axis] += 1;
                pa += a.strides[axis];
                pb += b.strides[axis];
                if index[axis] < shape[axis] {
                    break;
                }
                let n = isize::try_from(shape[axis]).unwrap_or(0);
                pa -= a.strides[axis] * n;
                pb -= b.strides[axis] * n;
                index[axis] = 0;
            }
        }
        NdArray::from_vec(data, &shape)
    }

    /// `numpy.equal(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn equal(&self, other: &Self) -> Result<NdArray<bool>>
    where
        T: PartialEq,
    {
        self.zip_with(other, |x, y| x == y)
    }

    /// `numpy.not_equal(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn not_equal(&self, other: &Self) -> Result<NdArray<bool>>
    where
        T: PartialEq,
    {
        self.zip_with(other, |x, y| x != y)
    }

    /// `numpy.less(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn less(&self, other: &Self) -> Result<NdArray<bool>>
    where
        T: PartialOrd,
    {
        self.zip_with(other, |x, y| x < y)
    }

    /// `numpy.less_equal(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn less_equal(&self, other: &Self) -> Result<NdArray<bool>>
    where
        T: PartialOrd,
    {
        self.zip_with(other, |x, y| x <= y)
    }

    /// `numpy.greater(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn greater(&self, other: &Self) -> Result<NdArray<bool>>
    where
        T: PartialOrd,
    {
        self.zip_with(other, |x, y| x > y)
    }

    /// `numpy.greater_equal(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn greater_equal(&self, other: &Self) -> Result<NdArray<bool>>
    where
        T: PartialOrd,
    {
        self.zip_with(other, |x, y| x >= y)
    }
}

macro_rules! binary_operator {
    ($trait:ident, $method:ident, $name:literal, $bound:path, $out:ty, |$x:ident, $y:ident| $body:expr) => {
        impl<T: ResultType<U>, U: Copy> $trait<&NdArray<U>> for &NdArray<T>
        where
            T::Out: $bound,
        {
            type Output = NdArray<$out>;

            #[doc = concat!("Elementwise `", $name, "` with broadcasting; the elements become their common type (`numpy.result_type`), integers wrap around, `/` divides as floats.\n\n# Panics\nIf the shapes do not broadcast; [`NdArray::zip_with`] gives the error instead.")]
            fn $method(self, rhs: &NdArray<U>) -> NdArray<$out> {
                self.zip_with(rhs, |&a, &b| {
                    let ($x, $y) = (T::left(a), T::right(b));
                    $body
                })
                .unwrap_or_else(|e| panic!("{e}"))
            }
        }

        impl<T: ResultType<U>, U: Copy> $trait<NdArray<U>> for NdArray<T>
        where
            T::Out: $bound,
        {
            type Output = NdArray<$out>;

            fn $method(self, rhs: NdArray<U>) -> NdArray<$out> {
                (&self).$method(&rhs)
            }
        }

        impl<T: ResultType<U>, U: Copy> $trait<&NdArray<U>> for NdArray<T>
        where
            T::Out: $bound,
        {
            type Output = NdArray<$out>;

            fn $method(self, rhs: &NdArray<U>) -> NdArray<$out> {
                (&self).$method(rhs)
            }
        }
    };
}

binary_operator!(Add, add, "+", Arith, T::Out, |x, y| x.add_(y));
binary_operator!(Sub, sub, "-", Arith, T::Out, |x, y| x.sub_(y));
binary_operator!(Mul, mul, "*", Arith, T::Out, |x, y| x.mul_(y));
binary_operator!(Div, div, "/", TrueDiv, <T::Out as TrueDiv>::Out, |x, y| x
    .true_div(y));
binary_operator!(Rem, rem, "%", DivMod, T::Out, |x, y| x.py_rem(y));

macro_rules! scalar_operator {
    ($($t:ty),*) => {$(
        scalar_operator!(@one $t, Add, add, $t);
        scalar_operator!(@one $t, Sub, sub, $t);
        scalar_operator!(@one $t, Mul, mul, $t);
        scalar_operator!(@one $t, Div, div, <$t as TrueDiv>::Out);
        scalar_operator!(@one $t, Rem, rem, $t);
    )*};
    (@one $t:ty, $trait:ident, $method:ident, $out:ty) => {
        impl $trait<$t> for &NdArray<$t> {
            type Output = NdArray<$out>;

            fn $method(self, rhs: $t) -> NdArray<$out> {
                self.$method(&NdArray::from_values(vec![rhs]))
            }
        }

        impl $trait<$t> for NdArray<$t> {
            type Output = NdArray<$out>;

            fn $method(self, rhs: $t) -> NdArray<$out> {
                (&self).$method(rhs)
            }
        }
    };
}

scalar_operator!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64);

impl<T: Arith> Neg for &NdArray<T> {
    type Output = NdArray<T>;

    fn neg(self) -> NdArray<T> {
        self.map(|&x| x.neg_())
    }
}

impl<T: Arith> Neg for NdArray<T> {
    type Output = Self;

    fn neg(self) -> Self {
        -&self
    }
}
