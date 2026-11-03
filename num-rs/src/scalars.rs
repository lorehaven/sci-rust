//! The scalar types of NumPy: `float64`, `int32`, `complex128`, ... as names for Rust's numbers, the class hierarchy
//! (`generic`, `integer`, `floating`, ...) as traits, and `float16` as a type of its own.
//!
//! A NumPy scalar is a number with the attributes of an array (`.dtype`, `.shape`, `.real`, ...). Here those are the
//! methods of the [`Generic`] trait, which every scalar type has.

#![allow(non_camel_case_types, non_snake_case)]

use std::cmp::Ordering;
use std::fmt;

use num_core::Complex;

use crate::dtype::{Bytes, DType, Dt, HasDType};
use crate::ndarray::{Flags, NdArray};

// ---- the names -------------------------------------------------------------------------------------------------------

/// `numpy.int8` (also `byte`).
pub type int8 = i8;
/// `numpy.int16` (also `short`).
pub type int16 = i16;
/// `numpy.int32` (also `intc`).
pub type int32 = i32;
/// `numpy.int64` (also `int_`, `long`, `longlong`).
pub type int64 = i64;
/// `numpy.uint8` (also `ubyte`).
pub type uint8 = u8;
/// `numpy.uint16` (also `ushort`).
pub type uint16 = u16;
/// `numpy.uint32` (also `uintc`).
pub type uint32 = u32;
/// `numpy.uint64` (also `uint`, `ulong`, `ulonglong`).
pub type uint64 = u64;
/// `numpy.float32` (also `single`).
pub type float32 = f32;
/// `numpy.float64` (also `double`).
pub type float64 = f64;
/// `numpy.complex64` (also `csingle`).
pub type complex64 = Complex<f32>;
/// `numpy.complex128` (also `cdouble`).
pub type complex128 = Complex<f64>;
/// `numpy.byte`.
pub type byte = i8;
/// `numpy.ubyte`.
pub type ubyte = u8;
/// `numpy.short`.
pub type short = i16;
/// `numpy.ushort`.
pub type ushort = u16;
/// `numpy.intc`.
pub type intc = i32;
/// `numpy.uintc`.
pub type uintc = u32;
/// `numpy.int_`.
pub type int_ = i64;
/// `numpy.uint`.
pub type uint = u64;
/// `numpy.long`.
pub type long = i64;
/// `numpy.ulong`.
pub type ulong = u64;
/// `numpy.longlong`.
pub type longlong = i64;
/// `numpy.ulonglong`.
pub type ulonglong = u64;
/// `numpy.intp`.
pub type intp = isize;
/// `numpy.uintp`.
pub type uintp = usize;
/// `numpy.single`.
pub type single = f32;
/// `numpy.double`.
pub type double = f64;
/// `numpy.csingle`.
pub type csingle = Complex<f32>;
/// `numpy.cdouble`.
pub type cdouble = Complex<f64>;
/// `numpy.bool_` (also `numpy.bool`).
pub type bool_ = bool;
/// `numpy.str_`.
pub type str_ = String;
/// `numpy.bytes_`.
pub type bytes_ = Vec<u8>;
/// `numpy.half`.
pub type half = float16;

// ---- float16 ---------------------------------------------------------------------------------------------------------

/// `numpy.float16`: an IEEE 754 half-precision number (1 sign bit, 5 exponent bits, 10 fraction bits).
#[derive(Clone, Copy, Default)]
pub struct float16(u16);

impl float16 {
    /// The number with these bits.
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// The bits.
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// The nearest half to a single-precision number (ties to even; overflow gives infinity).
    #[must_use]
    pub fn from_f32(value: f32) -> Self {
        let x = value.to_bits();
        let sign = ((x >> 16) & 0x8000) as u16;
        let exp = ((x >> 23) & 0xFF) as i32;
        let frac = x & 0x007F_FFFF;
        if exp == 0xFF {
            return Self(
                sign | 0x7C00
                    | if frac != 0 {
                        0x0200 | (frac >> 13) as u16
                    } else {
                        0
                    },
            );
        }
        let e = exp - 127 + 15;
        if e >= 0x1F {
            return Self(sign | 0x7C00);
        }
        if e <= 0 {
            if e < -10 {
                return Self(sign);
            }
            let m = frac | 0x0080_0000;
            let shift = (14 - e) as u32;
            let mut half = (m >> shift) as u16;
            let rest = m & ((1 << shift) - 1);
            let mid = 1 << (shift - 1);
            if rest > mid || (rest == mid && half & 1 == 1) {
                half += 1;
            }
            return Self(sign | half);
        }
        let mut half = sign | ((e as u16) << 10) | (frac >> 13) as u16;
        let rest = frac & 0x1FFF;
        if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        Self(half)
    }

    /// The nearest half to a double-precision number.
    #[must_use]
    pub fn from_f64(value: f64) -> Self {
        // through f32 would round twice; go straight for the cases where that matters
        let single = value as f32;
        let candidate = Self::from_f32(single);
        let back = f64::from(candidate.to_f32());
        if single.is_finite() && (f64::from(single) - value).abs() > 0.0 {
            // value is not exactly representable as f32: pick the half that is nearer to `value`
            let up = Self(candidate.0.wrapping_add(1));
            let down = Self(candidate.0.wrapping_sub(1));
            let mut best = candidate;
            let mut best_err = (back - value).abs();
            for other in [up, down] {
                let v = f64::from(other.to_f32());
                if v.is_finite() && (v - value).abs() < best_err {
                    best = other;
                    best_err = (v - value).abs();
                }
            }
            return best;
        }
        candidate
    }

    /// The value as a single-precision number (exact).
    #[must_use]
    pub fn to_f32(self) -> f32 {
        let h = u32::from(self.0);
        let sign = (h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1F;
        let frac = h & 0x03FF;
        let bits = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                let mut e = 127 - 15 + 1;
                let mut f = frac;
                while f & 0x0400 == 0 {
                    f <<= 1;
                    e -= 1;
                }
                sign | ((e as u32) << 23) | ((f & 0x03FF) << 13)
            }
        } else if exp == 0x1F {
            sign | 0x7F80_0000 | (frac << 13)
        } else {
            sign | ((exp + 127 - 15) << 23) | (frac << 13)
        };
        f32::from_bits(bits)
    }

    /// The value as a double-precision number (exact).
    #[must_use]
    pub fn to_f64(self) -> f64 {
        f64::from(self.to_f32())
    }

    /// Whether the value is NaN.
    #[must_use]
    pub fn is_nan(self) -> bool {
        self.0 & 0x7C00 == 0x7C00 && self.0 & 0x03FF != 0
    }
}

impl PartialEq for float16 {
    fn eq(&self, other: &Self) -> bool {
        self.to_f32() == other.to_f32()
    }
}

impl PartialOrd for float16 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.to_f32().partial_cmp(&other.to_f32())
    }
}

impl fmt::Debug for float16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl float16 {
    /// The shortest digits that read back as this half, and the decimal exponent of the first one.
    fn digits(self) -> (String, i32) {
        for places in 0..9 {
            let text = format!("{:.*e}", places, self.to_f32().abs());
            if text
                .parse::<f32>()
                .is_ok_and(|v| Self::from_f32(v) == self.abs())
            {
                let (mantissa, exp) = text.split_once('e').unwrap_or((&text, "0"));
                let mut digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
                while digits.len() > 1 && digits.ends_with('0') {
                    digits.pop();
                }
                return (digits, exp.parse().unwrap_or(0));
            }
        }
        (String::from("0"), 0)
    }

    fn abs(self) -> Self {
        Self(self.0 & 0x7FFF)
    }
}

impl fmt::Display for float16 {
    /// `str(np.float16(x))`: positional from `1e-4` up to (not including) `1e3`, scientific outside that.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_nan() {
            return f.write_str("nan");
        }
        let sign = if self.0 & 0x8000 != 0 { "-" } else { "" };
        if self.0 & 0x7FFF == 0x7C00 {
            return write!(f, "{sign}inf");
        }
        if self.0 & 0x7FFF == 0 {
            return write!(f, "{sign}0.0");
        }
        let (digits, exp) = self.digits();
        let magnitude = self.to_f32().abs();
        if !(1e-4..1e3).contains(&magnitude) {
            let mantissa = if digits.len() > 1 {
                format!("{}.{}", &digits[..1], &digits[1..])
            } else {
                digits
            };
            return write!(
                f,
                "{sign}{mantissa}e{}{:02}",
                if exp < 0 { '-' } else { '+' },
                exp.unsigned_abs()
            );
        }
        if exp >= 0 {
            let n = exp as usize + 1;
            let (int, frac) = if digits.len() >= n {
                (digits[..n].to_string(), digits[n..].to_string())
            } else {
                (
                    format!("{digits}{}", "0".repeat(n - digits.len())),
                    String::new(),
                )
            };
            write!(
                f,
                "{sign}{int}.{}",
                if frac.is_empty() { "0" } else { &frac }
            )
        } else {
            write!(f, "{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    }
}

impl From<f32> for float16 {
    fn from(value: f32) -> Self {
        Self::from_f32(value)
    }
}

impl From<float16> for f32 {
    fn from(value: float16) -> Self {
        value.to_f32()
    }
}

impl From<float16> for f64 {
    fn from(value: float16) -> Self {
        value.to_f64()
    }
}

macro_rules! half_operator {
    ($($trait:ident, $method:ident, $op:tt;)*) => {$(
        impl std::ops::$trait for float16 {
            type Output = float16;

            fn $method(self, rhs: float16) -> float16 {
                float16::from_f32(self.to_f32() $op rhs.to_f32())
            }
        }
    )*};
}

half_operator! { Add, add, +; Sub, sub, -; Mul, mul, *; Div, div, /; Rem, rem, %; }

impl std::ops::Neg for float16 {
    type Output = float16;

    fn neg(self) -> float16 {
        Self(self.0 ^ 0x8000)
    }
}

impl HasDType for float16 {
    fn dtype() -> DType {
        DType::of(Dt::Float16)
    }
}

impl Bytes for float16 {
    const SIZE: usize = 2;

    fn write_bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.0.to_ne_bytes());
    }

    fn read_bytes(bytes: &[u8]) -> Self {
        Self(u16::from_ne_bytes([bytes[0], bytes[1]]))
    }
}

// ---- the class hierarchy ---------------------------------------------------------------------------------------------

/// `numpy.generic`: every scalar type. The methods are the attributes and methods that a NumPy scalar shares with an array.
pub trait Generic: Copy + HasDType + Bytes {
    /// The type of `real` and `imag`.
    type Real: Generic;

    /// `generic.real`.
    fn real(self) -> Self::Real;

    /// `generic.imag`.
    fn imag(self) -> Self::Real;

    /// `generic.dtype`.
    fn dtype(&self) -> DType {
        <Self as HasDType>::dtype()
    }

    /// `generic.itemsize`: bytes.
    fn itemsize(&self) -> usize {
        <Self as Bytes>::SIZE
    }

    /// `generic.ndim`: always 0.
    fn ndim(&self) -> usize {
        0
    }

    /// `generic.shape`: always `()`.
    fn shape(&self) -> Vec<usize> {
        Vec::new()
    }

    /// `generic.size`: always 1.
    fn size(&self) -> usize {
        1
    }

    /// `generic.strides`: always `()`.
    fn strides(&self) -> Vec<isize> {
        Vec::new()
    }

    /// `generic.T`: the scalar itself.
    fn T(self) -> Self {
        self
    }

    /// `generic.base`: none (a scalar owns its data).
    fn base(&self) -> Option<NdArray<Self>> {
        None
    }

    /// `generic.data`: the bytes.
    fn data(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(<Self as Bytes>::SIZE);
        self.write_bytes(&mut out);
        out
    }

    /// `generic.flags`: contiguous, aligned, owning, and (as for NumPy scalars) not writeable.
    fn flags(&self) -> Flags {
        Flags {
            c_contiguous: true,
            f_contiguous: true,
            owndata: true,
            writeable: false,
        }
    }

    /// `generic.flat`: a one-element array with the value.
    fn flat(&self) -> NdArray<Self> {
        NdArray::from_values(vec![*self])
    }

    /// `generic.squeeze()`: the scalar itself.
    fn squeeze(self) -> Self {
        self
    }

    /// `generic.byteswap()`: the value with its bytes reversed.
    fn byteswap(self) -> Self {
        let mut bytes = Vec::with_capacity(<Self as Bytes>::SIZE);
        self.write_bytes(&mut bytes);
        for part in bytes.chunks_mut(<Self as Bytes>::PART) {
            part.reverse();
        }
        Self::read_bytes(&bytes)
    }

    /// `generic.setflags()`: nothing to set on a scalar.
    fn setflags(&self) {}
}

macro_rules! generic_real {
    ($($t:ty => $zero:expr),*) => {$(impl Generic for $t {
        type Real = $t;
        fn real(self) -> $t { self }
        fn imag(self) -> $t { $zero }
    })*};
}

generic_real!(bool => false, i8 => 0, i16 => 0, i32 => 0, i64 => 0, isize => 0, u8 => 0, u16 => 0, u32 => 0, u64 => 0,
    usize => 0, f32 => 0.0, f64 => 0.0, float16 => float16::from_bits(0));

impl Generic for Complex<f32> {
    type Real = f32;
    fn real(self) -> f32 {
        self.re
    }
    fn imag(self) -> f32 {
        self.im
    }
}

impl Generic for Complex<f64> {
    type Real = f64;
    fn real(self) -> f64 {
        self.re
    }
    fn imag(self) -> f64 {
        self.im
    }
}

/// `numpy.integer`: the integer types.
pub trait Integer: Generic {}
/// `numpy.signedinteger`: `int8` to `int64`.
pub trait SignedInteger: Integer {}
/// `numpy.unsignedinteger`: `uint8` to `uint64`.
pub trait UnsignedInteger: Integer {}
/// `numpy.inexact`: floating-point and complex types.
pub trait Inexact: Generic {}
/// `numpy.floating`: `float16`, `float32`, `float64`.
pub trait Floating: Inexact {}
/// `numpy.complexfloating`: `complex64`, `complex128`.
pub trait ComplexFloating: Inexact {}
/// `numpy.character`: `str_` and `bytes_` (they are not `Copy`, so not `Generic`; this marks the type).
pub trait Character {}
/// `numpy.flexible`: `character` and `void`.
pub trait Flexible {}

macro_rules! mark {
    ($trait:ident: $($t:ty),*) => {$(impl $trait for $t {})*};
}

mark!(Integer: i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
mark!(SignedInteger: i8, i16, i32, i64, isize);
mark!(UnsignedInteger: u8, u16, u32, u64, usize);
mark!(Inexact: f32, f64, float16, Complex<f32>, Complex<f64>);
mark!(Floating: f32, f64, float16);
mark!(ComplexFloating: Complex<f32>, Complex<f64>);
mark!(Character: String, Vec<u8>);
mark!(Flexible: String, Vec<u8>);
