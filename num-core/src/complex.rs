//! Complex numbers.

use core::fmt;
use core::iter::{Product, Sum};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::float::Float;
use crate::identities::{Num, One, Zero};
use crate::primitive::{NumCast, ToPrimitive};

/// A complex number in Cartesian form, `re + im·i`.
///
/// The arithmetic is written exactly as `num-complex` writes it (the same
/// products and sums in the same order, division by `norm_sqr`), so results are
/// bit-identical to code that used that crate.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(C)]
pub struct Complex<T> {
    /// Real part.
    pub re: T,
    /// Imaginary part.
    pub im: T,
}

impl<T> Complex<T> {
    /// Builds `re + im·i`.
    #[inline]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

impl<T: Copy + Num> Complex<T> {
    /// The imaginary unit.
    #[inline]
    #[must_use]
    pub fn i() -> Self {
        Self::new(T::zero(), T::one())
    }

    /// `re² + im²`.
    #[inline]
    pub fn norm_sqr(&self) -> T {
        self.re * self.re + self.im * self.im
    }

    /// Multiplies both parts by `t`.
    #[inline]
    #[must_use]
    pub fn scale(&self, t: T) -> Self {
        Self::new(self.re * t, self.im * t)
    }

    /// Divides both parts by `t`.
    #[inline]
    #[must_use]
    pub fn unscale(&self, t: T) -> Self {
        Self::new(self.re / t, self.im / t)
    }
}

impl<T: Copy + Num + Neg<Output = T>> Complex<T> {
    /// The conjugate, `re - im·i`.
    #[inline]
    #[must_use]
    pub fn conj(&self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// `1 / self`.
    #[inline]
    #[must_use]
    pub fn inv(&self) -> Self {
        let norm_sqr = self.norm_sqr();
        Self::new(self.re / norm_sqr, -self.im / norm_sqr)
    }
}

impl<T: Float> Complex<T> {
    /// `|self|`, as `hypot(re, im)`.
    #[inline]
    pub fn norm(self) -> T {
        self.re.hypot(self.im)
    }

    /// The principal argument.
    #[inline]
    pub fn arg(self) -> T {
        self.im.atan2(self.re)
    }

    /// `(|self|, arg)`.
    #[inline]
    pub fn to_polar(self) -> (T, T) {
        (self.norm(), self.arg())
    }

    /// `r·e^(iθ)`.
    #[inline]
    #[must_use]
    pub fn from_polar(r: T, theta: T) -> Self {
        Self::new(r * theta.cos(), r * theta.sin())
    }

    /// `e^(iφ)`.
    #[inline]
    #[must_use]
    pub fn cis(phase: T) -> Self {
        Self::new(phase.cos(), phase.sin())
    }

    /// `e^self`.
    #[must_use]
    pub fn exp(self) -> Self {
        let Self { re, mut im } = self;
        // the infinite and NaN corner cases
        if re.is_infinite() {
            if re < T::zero() {
                if !im.is_finite() {
                    return Self::new(T::zero(), T::zero());
                }
            } else if im == T::zero() || !im.is_finite() {
                if im.is_infinite() {
                    im = T::nan();
                }
                return Self::new(re, im);
            }
        } else if re.is_nan() && im == T::zero() {
            return self;
        }
        Self::from_polar(re.exp(), im)
    }

    /// The principal natural logarithm.
    #[must_use]
    pub fn ln(self) -> Self {
        let (r, theta) = self.to_polar();
        Self::new(r.ln(), theta)
    }

    /// The principal square root.
    #[must_use]
    pub fn sqrt(self) -> Self {
        let two = T::one() + T::one();
        if self.im.is_zero() {
            if self.re.is_sign_positive() {
                Self::new(self.re.sqrt(), self.im)
            } else {
                let re = T::zero();
                let im = (-self.re).sqrt();
                if self.im.is_sign_positive() {
                    Self::new(re, im)
                } else {
                    Self::new(re, -im)
                }
            }
        } else if self.re.is_zero() {
            let x = (self.im.abs() / two).sqrt();
            if self.im.is_sign_positive() {
                Self::new(x, x)
            } else {
                Self::new(x, -x)
            }
        } else {
            let (r, theta) = self.to_polar();
            Self::from_polar(r.sqrt(), theta / two)
        }
    }

    /// Whether either part is `NaN`.
    #[inline]
    pub fn is_nan(self) -> bool {
        !self.is_infinite() && (self.re.is_nan() || self.im.is_nan())
    }

    /// Whether either part is infinite.
    #[inline]
    pub fn is_infinite(self) -> bool {
        self.re.is_infinite() || self.im.is_infinite()
    }

    /// Whether both parts are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

/// Operations on a complex number, also available on the real types so generic
/// code can treat both alike.
pub trait ComplexFloat: Copy {
    /// The real type underneath.
    type Real: Float;
    /// Whether the value is `NaN`.
    fn is_nan(self) -> bool;
    /// Whether the value is infinite.
    fn is_infinite(self) -> bool;
    /// Whether the value is finite.
    fn is_finite(self) -> bool;
    /// The real part.
    fn re(self) -> Self::Real;
    /// The imaginary part.
    fn im(self) -> Self::Real;
    /// The modulus.
    fn abs(self) -> Self::Real;
    /// The conjugate.
    #[must_use]
    fn conj(self) -> Self;
    /// The square root.
    #[must_use]
    fn sqrt(self) -> Self;
}

impl<T: Float> ComplexFloat for Complex<T> {
    type Real = T;
    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }
    fn is_infinite(self) -> bool {
        Self::is_infinite(self)
    }
    fn is_finite(self) -> bool {
        Self::is_finite(self)
    }
    fn re(self) -> T {
        self.re
    }
    fn im(self) -> T {
        self.im
    }
    fn abs(self) -> T {
        self.norm()
    }
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }
}

macro_rules! real_complex_float {
    ($($t:ty),*) => {$(
        impl ComplexFloat for $t {
            type Real = $t;
            fn is_nan(self) -> bool { <$t>::is_nan(self) }
            fn is_infinite(self) -> bool { <$t>::is_infinite(self) }
            fn is_finite(self) -> bool { <$t>::is_finite(self) }
            fn re(self) -> $t { self }
            fn im(self) -> $t { 0.0 }
            fn abs(self) -> $t { <$t>::abs(self) }
            fn conj(self) -> $t { self }
            fn sqrt(self) -> $t { <$t>::sqrt(self) }
        }
    )*};
}
real_complex_float!(f32, f64);

// ---- arithmetic ------------------------------------------------------------

impl<T: Copy + Num> Add for Complex<T> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl<T: Copy + Num> Sub for Complex<T> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

// (a + ib)(c + id) = (ac - bd) + i(ad + bc)
impl<T: Copy + Num> Mul for Complex<T> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        let re = self.re * o.re - self.im * o.im;
        let im = self.re * o.im + self.im * o.re;
        Self::new(re, im)
    }
}

// (a + ib)/(c + id) = [(ac + bd) + i(bc - ad)] / (c² + d²)
impl<T: Copy + Num> Div for Complex<T> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        let norm_sqr = o.norm_sqr();
        let re = self.re * o.re + self.im * o.im;
        let im = self.im * o.re - self.re * o.im;
        Self::new(re / norm_sqr, im / norm_sqr)
    }
}

impl<T: Copy + Num + Neg<Output = T>> Neg for Complex<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl<T: Copy + Num> Add<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn add(self, o: T) -> Self {
        Self::new(self.re + o, self.im)
    }
}

impl<T: Copy + Num> Sub<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn sub(self, o: T) -> Self {
        Self::new(self.re - o, self.im)
    }
}

impl<T: Copy + Num> Mul<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn mul(self, o: T) -> Self {
        Self::new(self.re * o, self.im * o)
    }
}

impl<T: Copy + Num> Div<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn div(self, o: T) -> Self {
        Self::new(self.re / o, self.im / o)
    }
}

macro_rules! real_lhs {
    ($($t:ty),*) => {$(
        impl Add<Complex<$t>> for $t {
            type Output = Complex<$t>;
            #[inline]
            fn add(self, o: Complex<$t>) -> Complex<$t> {
                Complex::new(self + o.re, o.im)
            }
        }
        impl Sub<Complex<$t>> for $t {
            type Output = Complex<$t>;
            #[inline]
            fn sub(self, o: Complex<$t>) -> Complex<$t> {
                Complex::new(self - o.re, -o.im)
            }
        }
        impl Mul<Complex<$t>> for $t {
            type Output = Complex<$t>;
            #[inline]
            fn mul(self, o: Complex<$t>) -> Complex<$t> {
                Complex::new(self * o.re, self * o.im)
            }
        }
        impl Div<Complex<$t>> for $t {
            type Output = Complex<$t>;
            #[inline]
            fn div(self, o: Complex<$t>) -> Complex<$t> {
                // `self` taken as `self + 0i`, as the complex quotient does
                let norm_sqr = o.norm_sqr();
                let re = self * o.re;
                let im = <$t as Zero>::zero() - self * o.im;
                Complex::new(re / norm_sqr, im / norm_sqr)
            }
        }
    )*};
}
real_lhs!(f32, f64);

macro_rules! assign_ops {
    ($($tr:ident $m:ident $op:tt),*) => {$(
        impl<T: Copy + Num> $tr for Complex<T> {
            #[inline]
            fn $m(&mut self, o: Self) {
                *self = *self $op o;
            }
        }
        impl<T: Copy + Num> $tr<T> for Complex<T> {
            #[inline]
            fn $m(&mut self, o: T) {
                *self = *self $op o;
            }
        }
    )*};
}
assign_ops!(AddAssign add_assign +, SubAssign sub_assign -, MulAssign mul_assign *, DivAssign div_assign /);

// references on either side, for the operators generic code writes `&a + &b` with
macro_rules! ref_binop {
    ($($tr:ident $m:ident $op:tt),*) => {$(
        impl<T: Copy + Num> $tr<&Complex<T>> for Complex<T> {
            type Output = Complex<T>;
            #[inline]
            fn $m(self, o: &Complex<T>) -> Complex<T> {
                self $op *o
            }
        }
        impl<T: Copy + Num> $tr<Complex<T>> for &Complex<T> {
            type Output = Complex<T>;
            #[inline]
            fn $m(self, o: Complex<T>) -> Complex<T> {
                *self $op o
            }
        }
        impl<T: Copy + Num> $tr<&Complex<T>> for &Complex<T> {
            type Output = Complex<T>;
            #[inline]
            fn $m(self, o: &Complex<T>) -> Complex<T> {
                *self $op *o
            }
        }
    )*};
}
ref_binop!(Add add +, Sub sub -, Mul mul *, Div div /);

impl<T: Copy + Num> Zero for Complex<T> {
    #[inline]
    fn zero() -> Self {
        Self::new(T::zero(), T::zero())
    }
    #[inline]
    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }
}

impl<T: Copy + Num> One for Complex<T> {
    #[inline]
    fn one() -> Self {
        Self::new(T::one(), T::zero())
    }
}

impl<T> From<T> for Complex<T>
where
    T: Copy + Num,
{
    #[inline]
    fn from(re: T) -> Self {
        Self::new(re, T::zero())
    }
}

/// The real part converts; the imaginary part is ignored.
impl<T: ToPrimitive + Copy> ToPrimitive for Complex<T> {
    fn to_i64(&self) -> Option<i64> {
        self.re.to_i64()
    }
    fn to_u64(&self) -> Option<u64> {
        self.re.to_u64()
    }
    fn to_f32(&self) -> Option<f32> {
        self.re.to_f32()
    }
    fn to_f64(&self) -> Option<f64> {
        self.re.to_f64()
    }
}

impl<T: NumCast + Num + Copy> NumCast for Complex<T> {
    fn from<N: ToPrimitive>(n: N) -> Option<Self> {
        T::from(n).map(|re| Self::new(re, T::zero()))
    }
}

impl<T: Copy + Num> Sum for Complex<T> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::zero(), |a, b| a + b)
    }
}

impl<T: Copy + Num> Product for Complex<T> {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::one(), |a, b| a * b)
    }
}

impl<T: fmt::Display> fmt::Display for Complex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `1+2i` / `1-2i`; a precision applies to both parts
        if let Some(p) = f.precision() {
            write!(f, "{:.*}{:+.*}i", p, self.re, p, self.im)
        } else {
            write!(f, "{}{:+}i", self.re, self.im)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplication_and_division_follow_the_textbook_formulas() {
        let a = Complex::new(1.0_f64, 2.0);
        let b = Complex::new(3.0, -1.0);
        assert_eq!(a * b, Complex::new(5.0, 5.0));
        assert_eq!(a / b, Complex::new(0.1, 0.7));
    }

    #[test]
    fn norm_is_hypot() {
        assert_eq!(Complex::new(3.0_f64, 4.0).norm(), 5.0);
    }

    #[test]
    fn display_signs_the_imaginary_part() {
        assert_eq!(Complex::new(1.0_f64, -2.0).to_string(), "1-2i");
        assert_eq!(Complex::new(1.0_f64, 2.0).to_string(), "1+2i");
    }

    #[test]
    fn sqrt_of_negative_real_is_imaginary() {
        assert_eq!(Complex::new(-4.0_f64, 0.0).sqrt(), Complex::new(0.0, 2.0));
    }
}
