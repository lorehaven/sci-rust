//! Numeric capabilities for the scalar types linear algebra operates on.
//!
//! [`Number`](crate::element::Number) is deliberately broad: it is a blanket
//! impl over anything `Copy + Num`, which includes the integer types, and
//! [`Indexable`](crate::element::Indexable) depends on that. Methods like
//! `conjugate` or `modulus` cannot be added to it — a blanket impl has no way
//! to supply them, and there is no sensible `sqrt` for `i32`.
//!
//! So the numeric-analysis capabilities live here instead, in a trait layered
//! *on* `Number` and implemented explicitly for the four types BLAS and LAPACK
//! are written for. Kernels that need to conjugate, take a magnitude, or reach
//! for a machine constant bound on [`Scalar`] rather than inventing a local
//! trait each time.
//!
//! The `Real` associated type is what makes mixed real/complex routines
//! expressible. LAPACK is full of them: `CLARSCL2` scales a *complex* matrix
//! by a *real* vector, `SCASUM` sums complex magnitudes into a real total.
//! Without a way to name "the real type belonging to this scalar", each such
//! routine has to be written twice.

use num_core::complex::Complex;

use crate::element::Number;

/// A real or complex floating point scalar.
pub trait Scalar: Number {
    /// The real type this scalar is built from. `f32` for `Complex<f32>`, and
    /// `f32` for `f32` itself.
    type Real: RealScalar;

    /// Complex conjugate; the identity for real types.
    #[must_use]
    fn conjugate(self) -> Self;

    /// The reference BLAS `CABS1` magnitude: `|x|` for a real scalar,
    /// `|Re| + |Im|` for a complex one.
    ///
    /// This is the 1-norm, **not** the modulus — it is what `CAXPY`,
    /// `SCASUM` and `ICAMAX` actually compute, and substituting
    /// [`Scalar::modulus`] would give different answers.
    #[must_use]
    fn abs1(self) -> Self::Real;

    /// The true magnitude: `|x|` for a real scalar, `sqrt(Re² + Im²)` for a
    /// complex one.
    #[must_use]
    fn modulus(self) -> Self::Real;

    /// The real part.
    #[must_use]
    fn real_part(self) -> Self::Real;

    /// The imaginary part; zero for real types.
    #[must_use]
    fn imag_part(self) -> Self::Real;

    /// Builds a scalar from a real value, with zero imaginary part.
    #[must_use]
    fn from_real(re: Self::Real) -> Self;

    /// Multiplies by a real factor, component by component.
    ///
    /// This is what the reference does when a complex array meets a real
    /// scalar (`ZDSCAL`, `ZDROT`, the real rotations in `ZLASR`, ...). It is
    /// *not* the same as multiplying by `from_real(r)`: that computes
    /// `re*r - im*0` and `re*0 + im*r`, which differs in the sign of a zero
    /// result and turns an infinite component into NaN.
    #[must_use]
    fn scale_real(self, r: Self::Real) -> Self;

    /// Division matching the reference Fortran complex divide.
    ///
    /// For real types this is ordinary IEEE division. For complex types the
    /// naive `(ac + bd) / (c² + d²)` that `num-complex` uses rounds differently
    /// from what gfortran emits (libgcc's `__divdc3`/`__divsc3`, which uses
    /// Smith's algorithm), so the complex implementations reproduce Smith's
    /// method instead. Kernels shared across real and complex types — the
    /// triangular solves in particular — divide through this so they stay
    /// bit-for-bit identical to the reference at every element type.
    #[must_use]
    fn fortran_div(self, rhs: Self) -> Self;
}

/// A [`Scalar`] that is itself real, and so carries the full floating point
/// interface: `sqrt`, `hypot`, machine constants and the rest.
pub trait RealScalar: Scalar<Real = Self> + num_core::traits::Float + PartialOrd {}

impl RealScalar for f32 {}
impl RealScalar for f64 {}

macro_rules! impl_real_scalar {
    ($t:ty) => {
        impl Scalar for $t {
            type Real = $t;

            fn conjugate(self) -> Self {
                self
            }
            fn abs1(self) -> Self::Real {
                self.abs()
            }
            fn modulus(self) -> Self::Real {
                self.abs()
            }
            fn real_part(self) -> Self::Real {
                self
            }
            fn imag_part(self) -> Self::Real {
                0.0
            }
            fn from_real(re: Self::Real) -> Self {
                re
            }
            fn scale_real(self, r: Self::Real) -> Self {
                self * r
            }
            fn fortran_div(self, rhs: Self) -> Self {
                self / rhs
            }
        }
    };
}

impl_real_scalar!(f32);
impl_real_scalar!(f64);

macro_rules! impl_complex_scalar {
    ($t:ty) => {
        impl Scalar for Complex<$t> {
            type Real = $t;

            fn conjugate(self) -> Self {
                Self::new(self.re, -self.im)
            }
            fn abs1(self) -> Self::Real {
                self.re.abs() + self.im.abs()
            }
            fn modulus(self) -> Self::Real {
                self.norm()
            }
            fn real_part(self) -> Self::Real {
                self.re
            }
            fn imag_part(self) -> Self::Real {
                self.im
            }
            fn from_real(re: Self::Real) -> Self {
                Self::new(re, 0.0)
            }
            fn scale_real(self, r: Self::Real) -> Self {
                Self::new(self.re * r, self.im * r)
            }
            // The separate multiplies and adds are deliberate: libgcc does not
            // fuse these, so contracting them into an FMA (what `mul_add` would
            // do) rounds differently from the reference. That is the whole
            // reason this method exists, so the FMA lint is suppressed here.
            #[allow(clippy::suboptimal_flops)]
            fn fortran_div(self, rhs: Self) -> Self {
                // Smith's algorithm, as libgcc's complex divide. Both orders are written as one
                // sequence of selects: which of `|c|`, `|d|` is larger is unpredictable in
                // data, and a branch on it costs a misprediction about every other division.
                let (a, b) = (self.re, self.im);
                let (c, d) = (rhs.re, rhs.im);
                let swap = c.abs() < d.abs();
                let (p, q) = if swap { (d, c) } else { (c, d) };
                let (s, t) = if swap { (a, b) } else { (b, a) };
                let ratio = q / p;
                let denom = (q * ratio) + p;
                let re_num = (s * ratio) + t;
                let (im_swap, im_plain) = ((t * ratio) - s, s - (t * ratio));
                let im_num = if swap { im_swap } else { im_plain };
                Self::new(re_num / denom, im_num / denom)
            }
        }
    };
}

impl_complex_scalar!(f32);
impl_complex_scalar!(f64);

#[cfg(test)]
mod tests {
    // Exact comparisons throughout: every value here is exactly representable.
    #![allow(clippy::float_cmp)]

    use super::Scalar;
    use num_core::complex::Complex;

    #[test]
    fn conjugation_is_identity_on_reals_and_flips_complex() {
        assert_eq!((2.5_f32).conjugate(), 2.5);
        assert_eq!(
            Complex::new(1.5_f64, 2.5).conjugate(),
            Complex::new(1.5, -2.5)
        );
    }

    /// Real scaling is componentwise: a zero imaginary part keeps its sign
    /// handling (`0 * -1 = -0`) and infinities do not turn into NaN.
    #[test]
    fn scale_real_is_componentwise() {
        let z = Complex::new(2.0_f64, 0.0).scale_real(-1.0);
        assert_eq!(z.re, -2.0);
        assert!(z.im == 0.0 && z.im.is_sign_negative());
        let w = Complex::new(f64::INFINITY, 1.0).scale_real(2.0);
        assert_eq!(w, Complex::new(f64::INFINITY, 2.0));
        assert_eq!((3.0_f32).scale_real(2.0), 6.0);
    }

    /// The two magnitudes differ, and the difference matters: for 3-4i the
    /// modulus is 5 but CABS1 is 7.
    #[test]
    fn abs1_is_the_one_norm_and_modulus_is_not() {
        let z = Complex::new(3.0_f64, -4.0);
        assert_eq!(z.abs1(), 7.0);
        assert_eq!(z.modulus(), 5.0);

        assert_eq!((-3.0_f64).abs1(), 3.0);
        assert_eq!((-3.0_f64).modulus(), 3.0);
    }

    /// Real division is ordinary division; complex division is componentwise
    /// when the divisor is real, which the naive `num-complex` formula is not.
    #[test]
    fn fortran_div_is_real_division_and_smith_for_complex() {
        assert_eq!((6.0_f64).fortran_div(4.0), 1.5);
        assert_eq!(
            Complex::new(1.0_f64, 2.0).fortran_div(Complex::new(4.0, 0.0)),
            Complex::new(0.25, 0.5)
        );
        // Survives a divisor whose square would overflow the naive formula.
        let huge = Complex::new(1e200_f64, 1e200);
        assert_eq!(huge.fortran_div(huge), Complex::new(1.0, 0.0));
    }

    #[test]
    fn parts_round_trip_through_from_real() {
        let z = Complex::new(1.5_f32, -2.5);
        assert_eq!(z.real_part(), 1.5);
        assert_eq!(z.imag_part(), -2.5);
        assert_eq!(Complex::<f32>::from_real(4.0), Complex::new(4.0, 0.0));
        assert_eq!(f64::from_real(4.0), 4.0);
        assert_eq!((7.0_f64).imag_part(), 0.0);
    }
}
