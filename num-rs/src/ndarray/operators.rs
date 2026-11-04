//! The rest of the Python operators of `ndarray`: bit-wise operators, in-place operators (`+=` writes through views),
//! `in`, and the conversions of a one-element array to a scalar (`bool(a)`, `int(a)`, `float(a)`, `complex(a)`).

use std::ops::{
    AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, DivAssign,
    MulAssign, Not, RemAssign, Shl, ShlAssign, Shr, ShrAssign, SubAssign,
};

use num_core::Complex;

use super::NdArray;
use crate::DivMod;
use crate::bitwise::{BitOps, Shift};
use crate::error::{ErrorKind, NumError, Result};
use crate::logic::Truthy;
use crate::promotion::{Arith, Cast, TrueDiv};

macro_rules! bit_operator {
    ($trait:ident, $method:ident, $bound:ident, $call:ident, $name:literal) => {
        impl<T: $bound> $trait<&NdArray<T>> for &NdArray<T> {
            type Output = NdArray<T>;

            #[doc = concat!("Elementwise `", $name, "` with broadcasting.\n\n# Panics\nIf the shapes do not broadcast.")]
            fn $method(self, rhs: &NdArray<T>) -> NdArray<T> {
                self.zip_with(rhs, |&a, &b| a.$call(b)).unwrap_or_else(|e| panic!("{e}"))
            }
        }

        impl<T: $bound> $trait<NdArray<T>> for NdArray<T> {
            type Output = NdArray<T>;

            fn $method(self, rhs: NdArray<T>) -> NdArray<T> {
                (&self).$method(&rhs)
            }
        }

        impl<T: $bound> $trait<&NdArray<T>> for NdArray<T> {
            type Output = NdArray<T>;

            fn $method(self, rhs: &NdArray<T>) -> NdArray<T> {
                (&self).$method(rhs)
            }
        }
    };
}

bit_operator!(BitAnd, bitand, BitOps, and_, "&");
bit_operator!(BitOr, bitor, BitOps, or_, "|");
bit_operator!(BitXor, bitxor, BitOps, xor_, "^");
bit_operator!(Shl, shl, Shift, shl_, "<<");
bit_operator!(Shr, shr, Shift, shr_, ">>");

impl<T: BitOps> Not for &NdArray<T> {
    type Output = NdArray<T>;

    /// `~a` (the logical not for booleans).
    fn not(self) -> NdArray<T> {
        self.map(|&v| v.not_())
    }
}

impl<T: BitOps> Not for NdArray<T> {
    type Output = Self;

    fn not(self) -> Self {
        !&self
    }
}

macro_rules! assign_operator {
    ($trait:ident, $method:ident, $name:literal, $bound:path, |$a:ident, $b:ident| $body:expr) => {
        impl<T: $bound> $trait<&NdArray<T>> for NdArray<T> {
            #[doc = concat!("In-place `", $name, "`: the result is written into this array and every view of it.\n\n# Panics\nIf the shapes do not broadcast to this array's shape, or the array is read-only.")]
            fn $method(&mut self, rhs: &NdArray<T>) {
                let result = self
                    .zip_with(rhs, |&$a, &$b| $body)
                    .and_then(|r| self.assign(&r))
                    .map_err(|e| e.to_string());
                if let Err(message) = result {
                    panic!("{message}");
                }
            }
        }

        impl<T: $bound> $trait<NdArray<T>> for NdArray<T> {
            fn $method(&mut self, rhs: NdArray<T>) {
                self.$method(&rhs);
            }
        }
    };
}

assign_operator!(AddAssign, add_assign, "+=", Arith, |a, b| a.add_(b));
assign_operator!(SubAssign, sub_assign, "-=", Arith, |a, b| a.sub_(b));
assign_operator!(MulAssign, mul_assign, "*=", Arith, |a, b| a.mul_(b));
assign_operator!(RemAssign, rem_assign, "%=", DivMod, |a, b| a.py_rem(b));
assign_operator!(BitAndAssign, bitand_assign, "&=", BitOps, |a, b| a.and_(b));
assign_operator!(BitOrAssign, bitor_assign, "|=", BitOps, |a, b| a.or_(b));
assign_operator!(BitXorAssign, bitxor_assign, "^=", BitOps, |a, b| a.xor_(b));
assign_operator!(ShlAssign, shl_assign, "<<=", Shift, |a, b| a.shl_(b));
assign_operator!(ShrAssign, shr_assign, ">>=", Shift, |a, b| a.shr_(b));

impl<T: TrueDiv<Out = T>> DivAssign<&NdArray<T>> for NdArray<T> {
    /// In-place `/=` (floats and complex numbers): written into this array and every view of it.
    ///
    /// # Panics
    /// If the shapes do not broadcast to this array's shape, or the array is read-only.
    fn div_assign(&mut self, rhs: &NdArray<T>) {
        let result = self
            .zip_with(rhs, |&a, &b| a.true_div(b))
            .and_then(|r| self.assign(&r))
            .map_err(|e| e.to_string());
        if let Err(message) = result {
            panic!("{message}");
        }
    }
}

impl<T: TrueDiv<Out = T>> DivAssign<NdArray<T>> for NdArray<T> {
    fn div_assign(&mut self, rhs: NdArray<T>) {
        self.div_assign(&rhs);
    }
}

impl<T: Clone> NdArray<T> {
    /// `value in a` (`ndarray.__contains__`): whether any element equals `value`.
    #[must_use]
    pub fn contains(&self, value: &T) -> bool
    where
        T: PartialEq,
    {
        self.to_vec().iter().any(|v| v == value)
    }

    fn the_one(&self) -> Result<T> {
        if self.size() == 1 {
            self.item()
        } else {
            Err(NumError::new(
                ErrorKind::Type,
                "only length-1 arrays can be converted to Python scalars",
            ))
        }
    }

    /// `bool(a)` (`ndarray.__bool__`): the truth of a one-element array.
    ///
    /// # Errors
    /// `ValueError` if the array has more than one element (the truth value is ambiguous), and for an empty one.
    pub fn to_bool(&self) -> Result<bool>
    where
        T: Truthy,
    {
        match self.size() {
            1 => Ok(self.item()?.truthy()),
            0 => Err(NumError::value(
                "The truth value of an empty array is ambiguous. Use `array.size > 0` to check that an array is not empty.",
            )),
            _ => Err(NumError::value(
                "The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()",
            )),
        }
    }

    /// `int(a)` (`ndarray.__int__`): a one-element array as an integer (floats are truncated).
    ///
    /// # Errors
    /// `TypeError` unless the array has exactly one element.
    pub fn to_int(&self) -> Result<i64>
    where
        T: Cast<i64>,
    {
        Ok(self.the_one()?.cast())
    }

    /// `float(a)` (`ndarray.__float__`): a one-element array as a float.
    ///
    /// # Errors
    /// `TypeError` unless the array has exactly one element.
    pub fn to_float(&self) -> Result<f64>
    where
        T: Cast<f64>,
    {
        Ok(self.the_one()?.cast())
    }

    /// `complex(a)` (`ndarray.__complex__`): a one-element array as a complex number.
    ///
    /// # Errors
    /// `TypeError` unless the array has exactly one element.
    pub fn to_complex(&self) -> Result<Complex<f64>>
    where
        T: Cast<f64>,
    {
        Ok(Complex {
            re: self.the_one()?.cast(),
            im: 0.0,
        })
    }
}

impl<T: Copy> NdArray<T> {
    /// `abs(a)` (`ndarray.__abs__`).
    #[must_use]
    pub fn abs(&self) -> NdArray<T>
    where
        T: crate::Absolute,
    {
        crate::absolute(self)
    }

    /// `a // b` (`ndarray.__floordiv__`).
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn floor_divide<U: Copy>(
        &self,
        other: &NdArray<U>,
    ) -> Result<NdArray<<T as crate::promotion::ResultType<U>>::Out>>
    where
        T: crate::promotion::ResultType<U>,
        <T as crate::promotion::ResultType<U>>::Out: DivMod,
    {
        crate::floor_divide(self, other)
    }

    /// `divmod(a, b)` (`ndarray.__divmod__`).
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn divmod(&self, other: &NdArray<T>) -> Result<(NdArray<T>, NdArray<T>)>
    where
        T: DivMod,
    {
        crate::divmod(self, other)
    }

    /// `a ** b` (`ndarray.__pow__`) for floats.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn power<U: Copy + Sync>(
        &self,
        other: &NdArray<U>,
    ) -> Result<NdArray<<T as crate::promotion::ResultType<U>>::Out>>
    where
        T: crate::promotion::ResultType<U> + Sync,
        <T as crate::promotion::ResultType<U>>::Out: num_core::Float + 'static,
    {
        crate::power(self, other)
    }

    /// `a @ b` (`ndarray.__matmul__`).
    ///
    /// # Errors
    /// `ValueError` if the shapes do not fit.
    pub fn matmul<U: Copy>(
        &self,
        other: &NdArray<U>,
    ) -> Result<NdArray<<T as crate::promotion::ResultType<U>>::Out>>
    where
        T: crate::promotion::ResultType<U>,
        <T as crate::promotion::ResultType<U>>::Out: crate::promotion::Number,
    {
        crate::matmul(self, other)
    }

    /// In-place `a //= b` (`ndarray.__ifloordiv__`).
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast to this array's shape, or the array is read-only.
    pub fn floor_divide_assign(&self, other: &NdArray<T>) -> Result<()>
    where
        T: DivMod,
    {
        self.assign(&self.zip_with(other, |&a, &b| a.floor_div(b))?)
    }

    /// In-place `a **= b` (`ndarray.__ipow__`) for floats.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast to this array's shape, or the array is read-only.
    pub fn power_assign(&self, other: &NdArray<T>) -> Result<()>
    where
        T: num_core::Float,
    {
        self.assign(&self.zip_with(other, |&a, &b| a.powf(b))?)
    }
}
