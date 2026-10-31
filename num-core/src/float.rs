//! Floating-point operations.

use core::ops::Neg;

use crate::identities::Num;
use crate::primitive::NumCast;

/// The operations of a floating-point number, implemented for `f32` and `f64`.
#[allow(clippy::wrong_self_convention)]
pub trait Float: Num + Copy + NumCast + PartialOrd + Neg<Output = Self> {
    /// Not a number.
    #[must_use]
    fn nan() -> Self;
    /// Positive infinity.
    #[must_use]
    fn infinity() -> Self;
    /// Negative infinity.
    #[must_use]
    fn neg_infinity() -> Self;
    /// Negative zero.
    #[must_use]
    fn neg_zero() -> Self;
    /// The smallest finite value.
    #[must_use]
    fn min_value() -> Self;
    /// The smallest positive normal value.
    #[must_use]
    fn min_positive_value() -> Self;
    /// The largest finite value.
    #[must_use]
    fn max_value() -> Self;
    /// Machine epsilon.
    #[must_use]
    fn epsilon() -> Self;
    /// Whether `self` is `NaN`.
    fn is_nan(self) -> bool;
    /// Whether `self` is infinite.
    fn is_infinite(self) -> bool;
    /// Whether `self` is neither infinite nor `NaN`.
    fn is_finite(self) -> bool;
    /// Whether `self` is normal.
    fn is_normal(self) -> bool;
    /// Whether `self` is subnormal.
    fn is_subnormal(self) -> bool;
    /// The floating-point category of `self`.
    fn classify(self) -> core::num::FpCategory;
    /// Whether the sign bit is clear.
    fn is_sign_positive(self) -> bool;
    /// Whether the sign bit is set.
    fn is_sign_negative(self) -> bool;
    /// `-1`, `0` or `1` by sign, `NaN` for `NaN`; signed zeros keep their sign.
    #[must_use]
    fn signum(self) -> Self;
    /// `self * a + b` with one rounding.
    #[must_use]
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// `self` raised to an integer power.
    #[must_use]
    fn powi(self, n: i32) -> Self;
    /// `(sin(self), cos(self))`.
    fn sin_cos(self) -> (Self, Self);
    /// Positive difference: `max(self - other, 0)`.
    #[must_use]
    fn abs_sub(self, other: Self) -> Self;
    /// `(mantissa, exponent, sign)` with `self = sign * mantissa * 2^exponent`.
    fn integer_decode(self) -> (u64, i16, i8);
    /// Largest integer less than or equal to `self`.
    #[must_use]
    fn floor(self) -> Self;
    /// Smallest integer greater than or equal to `self`.
    #[must_use]
    fn ceil(self) -> Self;
    /// Nearest integer, ties away from zero.
    #[must_use]
    fn round(self) -> Self;
    /// Integer part, rounding toward zero.
    #[must_use]
    fn trunc(self) -> Self;
    /// Fractional part.
    #[must_use]
    fn fract(self) -> Self;
    /// Absolute value.
    #[must_use]
    fn abs(self) -> Self;
    /// Square root.
    #[must_use]
    fn sqrt(self) -> Self;
    /// `e^self`.
    #[must_use]
    fn exp(self) -> Self;
    /// `2^self`.
    #[must_use]
    fn exp2(self) -> Self;
    /// Natural logarithm.
    #[must_use]
    fn ln(self) -> Self;
    /// Base-2 logarithm.
    #[must_use]
    fn log2(self) -> Self;
    /// Base-10 logarithm.
    #[must_use]
    fn log10(self) -> Self;
    /// Cube root.
    #[must_use]
    fn cbrt(self) -> Self;
    /// Sine.
    #[must_use]
    fn sin(self) -> Self;
    /// Cosine.
    #[must_use]
    fn cos(self) -> Self;
    /// Tangent.
    #[must_use]
    fn tan(self) -> Self;
    /// Arcsine.
    #[must_use]
    fn asin(self) -> Self;
    /// Arccosine.
    #[must_use]
    fn acos(self) -> Self;
    /// Arctangent.
    #[must_use]
    fn atan(self) -> Self;
    /// `e^self - 1`, accurate near zero.
    #[must_use]
    fn exp_m1(self) -> Self;
    /// `ln(1 + self)`, accurate near zero.
    #[must_use]
    fn ln_1p(self) -> Self;
    /// Hyperbolic sine.
    #[must_use]
    fn sinh(self) -> Self;
    /// Hyperbolic cosine.
    #[must_use]
    fn cosh(self) -> Self;
    /// Hyperbolic tangent.
    #[must_use]
    fn tanh(self) -> Self;
    /// Inverse hyperbolic sine.
    #[must_use]
    fn asinh(self) -> Self;
    /// Inverse hyperbolic cosine.
    #[must_use]
    fn acosh(self) -> Self;
    /// Inverse hyperbolic tangent.
    #[must_use]
    fn atanh(self) -> Self;
    /// Reciprocal.
    #[must_use]
    fn recip(self) -> Self;
    /// Radians to degrees.
    #[must_use]
    fn to_degrees(self) -> Self;
    /// Degrees to radians.
    #[must_use]
    fn to_radians(self) -> Self;
    /// `self` raised to the power `n`.
    #[must_use]
    fn powf(self, n: Self) -> Self;
    /// Logarithm of `self` in the given `base`.
    #[must_use]
    fn log(self, base: Self) -> Self;
    /// The larger of the two, ignoring a `NaN`.
    #[must_use]
    fn max(self, other: Self) -> Self;
    /// The smaller of the two, ignoring a `NaN`.
    #[must_use]
    fn min(self, other: Self) -> Self;
    /// `sqrt(self^2 + other^2)` without undue overflow.
    #[must_use]
    fn hypot(self, other: Self) -> Self;
    /// Four-quadrant arctangent of `self / other`.
    #[must_use]
    fn atan2(self, other: Self) -> Self;
    /// `self` with the sign of `sign`.
    #[must_use]
    fn copysign(self, sign: Self) -> Self;
}
impl Float for f32 {
    #[inline]
    fn nan() -> Self {
        Self::NAN
    }
    #[inline]
    fn infinity() -> Self {
        Self::INFINITY
    }
    #[inline]
    fn neg_infinity() -> Self {
        Self::NEG_INFINITY
    }
    #[inline]
    fn neg_zero() -> Self {
        -0.0
    }
    #[inline]
    fn min_value() -> Self {
        Self::MIN
    }
    #[inline]
    fn min_positive_value() -> Self {
        Self::MIN_POSITIVE
    }
    #[inline]
    fn max_value() -> Self {
        Self::MAX
    }
    #[inline]
    fn epsilon() -> Self {
        Self::EPSILON
    }
    #[inline]
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }
    #[inline]
    fn is_infinite(self) -> bool {
        Self::is_infinite(self)
    }
    #[inline]
    fn is_finite(self) -> bool {
        Self::is_finite(self)
    }
    #[inline]
    fn is_normal(self) -> bool {
        Self::is_normal(self)
    }
    #[inline]
    fn is_subnormal(self) -> bool {
        Self::is_subnormal(self)
    }
    #[inline]
    fn classify(self) -> core::num::FpCategory {
        Self::classify(self)
    }
    #[inline]
    fn is_sign_positive(self) -> bool {
        Self::is_sign_positive(self)
    }
    #[inline]
    fn is_sign_negative(self) -> bool {
        Self::is_sign_negative(self)
    }
    #[inline]
    fn signum(self) -> Self {
        Self::signum(self)
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self::mul_add(self, a, b)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        Self::powi(self, n)
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        Self::sin_cos(self)
    }
    #[inline]
    fn abs_sub(self, other: Self) -> Self {
        if self <= other { 0.0 } else { self - other }
    }
    fn integer_decode(self) -> (u64, i16, i8) {
        let bits = self.to_bits();
        let sign: i8 = if bits >> 31 == 0 { 1 } else { -1 };
        let mut exponent = ((bits >> 23) & 0xff) as i16;
        let mantissa = if exponent == 0 {
            (bits & 0x007f_ffff) << 1
        } else {
            (bits & 0x007f_ffff) | 0x0080_0000
        };
        exponent -= 127 + 23;
        (<u64 as From<u32>>::from(mantissa), exponent, sign)
    }
    #[inline]
    fn floor(self) -> Self {
        Self::floor(self)
    }
    #[inline]
    fn ceil(self) -> Self {
        Self::ceil(self)
    }
    #[inline]
    fn round(self) -> Self {
        Self::round(self)
    }
    #[inline]
    fn trunc(self) -> Self {
        Self::trunc(self)
    }
    #[inline]
    fn fract(self) -> Self {
        Self::fract(self)
    }
    #[inline]
    fn abs(self) -> Self {
        Self::abs(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }
    #[inline]
    fn exp(self) -> Self {
        Self::exp(self)
    }
    #[inline]
    fn exp2(self) -> Self {
        Self::exp2(self)
    }
    #[inline]
    fn ln(self) -> Self {
        Self::ln(self)
    }
    #[inline]
    fn log2(self) -> Self {
        Self::log2(self)
    }
    #[inline]
    fn log10(self) -> Self {
        Self::log10(self)
    }
    #[inline]
    fn cbrt(self) -> Self {
        Self::cbrt(self)
    }
    #[inline]
    fn sin(self) -> Self {
        Self::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        Self::cos(self)
    }
    #[inline]
    fn tan(self) -> Self {
        Self::tan(self)
    }
    #[inline]
    fn asin(self) -> Self {
        Self::asin(self)
    }
    #[inline]
    fn acos(self) -> Self {
        Self::acos(self)
    }
    #[inline]
    fn atan(self) -> Self {
        Self::atan(self)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        Self::exp_m1(self)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        Self::ln_1p(self)
    }
    #[inline]
    fn sinh(self) -> Self {
        Self::sinh(self)
    }
    #[inline]
    fn cosh(self) -> Self {
        Self::cosh(self)
    }
    #[inline]
    fn tanh(self) -> Self {
        Self::tanh(self)
    }
    #[inline]
    fn asinh(self) -> Self {
        Self::asinh(self)
    }
    #[inline]
    fn acosh(self) -> Self {
        Self::acosh(self)
    }
    #[inline]
    fn atanh(self) -> Self {
        Self::atanh(self)
    }
    #[inline]
    fn recip(self) -> Self {
        Self::recip(self)
    }
    #[inline]
    fn to_degrees(self) -> Self {
        Self::to_degrees(self)
    }
    #[inline]
    fn to_radians(self) -> Self {
        Self::to_radians(self)
    }
    #[inline]
    fn powf(self, n: Self) -> Self {
        Self::powf(self, n)
    }
    #[inline]
    fn log(self, base: Self) -> Self {
        Self::log(self, base)
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        Self::hypot(self, other)
    }
    #[inline]
    fn atan2(self, other: Self) -> Self {
        Self::atan2(self, other)
    }
    #[inline]
    fn copysign(self, sign: Self) -> Self {
        Self::copysign(self, sign)
    }
}

impl Float for f64 {
    #[inline]
    fn nan() -> Self {
        Self::NAN
    }
    #[inline]
    fn infinity() -> Self {
        Self::INFINITY
    }
    #[inline]
    fn neg_infinity() -> Self {
        Self::NEG_INFINITY
    }
    #[inline]
    fn neg_zero() -> Self {
        -0.0
    }
    #[inline]
    fn min_value() -> Self {
        Self::MIN
    }
    #[inline]
    fn min_positive_value() -> Self {
        Self::MIN_POSITIVE
    }
    #[inline]
    fn max_value() -> Self {
        Self::MAX
    }
    #[inline]
    fn epsilon() -> Self {
        Self::EPSILON
    }
    #[inline]
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }
    #[inline]
    fn is_infinite(self) -> bool {
        Self::is_infinite(self)
    }
    #[inline]
    fn is_finite(self) -> bool {
        Self::is_finite(self)
    }
    #[inline]
    fn is_normal(self) -> bool {
        Self::is_normal(self)
    }
    #[inline]
    fn is_subnormal(self) -> bool {
        Self::is_subnormal(self)
    }
    #[inline]
    fn classify(self) -> core::num::FpCategory {
        Self::classify(self)
    }
    #[inline]
    fn is_sign_positive(self) -> bool {
        Self::is_sign_positive(self)
    }
    #[inline]
    fn is_sign_negative(self) -> bool {
        Self::is_sign_negative(self)
    }
    #[inline]
    fn signum(self) -> Self {
        Self::signum(self)
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self::mul_add(self, a, b)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        Self::powi(self, n)
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        Self::sin_cos(self)
    }
    #[inline]
    fn abs_sub(self, other: Self) -> Self {
        if self <= other { 0.0 } else { self - other }
    }
    fn integer_decode(self) -> (u64, i16, i8) {
        let bits = self.to_bits();
        let sign: i8 = if bits >> 63 == 0 { 1 } else { -1 };
        let mut exponent = ((bits >> 52) & 0x7ff) as i16;
        let mantissa = if exponent == 0 {
            (bits & 0x000f_ffff_ffff_ffff) << 1
        } else {
            (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000
        };
        exponent -= 1023 + 52;
        (mantissa, exponent, sign)
    }
    #[inline]
    fn floor(self) -> Self {
        Self::floor(self)
    }
    #[inline]
    fn ceil(self) -> Self {
        Self::ceil(self)
    }
    #[inline]
    fn round(self) -> Self {
        Self::round(self)
    }
    #[inline]
    fn trunc(self) -> Self {
        Self::trunc(self)
    }
    #[inline]
    fn fract(self) -> Self {
        Self::fract(self)
    }
    #[inline]
    fn abs(self) -> Self {
        Self::abs(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }
    #[inline]
    fn exp(self) -> Self {
        Self::exp(self)
    }
    #[inline]
    fn exp2(self) -> Self {
        Self::exp2(self)
    }
    #[inline]
    fn ln(self) -> Self {
        Self::ln(self)
    }
    #[inline]
    fn log2(self) -> Self {
        Self::log2(self)
    }
    #[inline]
    fn log10(self) -> Self {
        Self::log10(self)
    }
    #[inline]
    fn cbrt(self) -> Self {
        Self::cbrt(self)
    }
    #[inline]
    fn sin(self) -> Self {
        Self::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        Self::cos(self)
    }
    #[inline]
    fn tan(self) -> Self {
        Self::tan(self)
    }
    #[inline]
    fn asin(self) -> Self {
        Self::asin(self)
    }
    #[inline]
    fn acos(self) -> Self {
        Self::acos(self)
    }
    #[inline]
    fn atan(self) -> Self {
        Self::atan(self)
    }
    #[inline]
    fn exp_m1(self) -> Self {
        Self::exp_m1(self)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        Self::ln_1p(self)
    }
    #[inline]
    fn sinh(self) -> Self {
        Self::sinh(self)
    }
    #[inline]
    fn cosh(self) -> Self {
        Self::cosh(self)
    }
    #[inline]
    fn tanh(self) -> Self {
        Self::tanh(self)
    }
    #[inline]
    fn asinh(self) -> Self {
        Self::asinh(self)
    }
    #[inline]
    fn acosh(self) -> Self {
        Self::acosh(self)
    }
    #[inline]
    fn atanh(self) -> Self {
        Self::atanh(self)
    }
    #[inline]
    fn recip(self) -> Self {
        Self::recip(self)
    }
    #[inline]
    fn to_degrees(self) -> Self {
        Self::to_degrees(self)
    }
    #[inline]
    fn to_radians(self) -> Self {
        Self::to_radians(self)
    }
    #[inline]
    fn powf(self, n: Self) -> Self {
        Self::powf(self, n)
    }
    #[inline]
    fn log(self, base: Self) -> Self {
        Self::log(self, base)
    }
    #[inline]
    fn max(self, other: Self) -> Self {
        Self::max(self, other)
    }
    #[inline]
    fn min(self, other: Self) -> Self {
        Self::min(self, other)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        Self::hypot(self, other)
    }
    #[inline]
    fn atan2(self, other: Self) -> Self {
        Self::atan2(self, other)
    }
    #[inline]
    fn copysign(self, sign: Self) -> Self {
        Self::copysign(self, sign)
    }
}
