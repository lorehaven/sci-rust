//! The `CABS1` magnitude used throughout the reference BLAS.
//!
//! Several routines need "the size of one element" as a real number, and the
//! reference always spells it the same way: `ABS(x)` for a real element and
//! `ABS(REAL(z)) + ABS(AIMAG(z))` for a complex one. That second form is the
//! 1-norm, **not** the modulus `sqrt(re² + im²)` — it is deliberately cheaper
//! and it is what `CAXPY`, `SCASUM`, `ICAMAX` and friends actually compute.
//! Substituting the modulus would give different answers.
//!
//! The associated `Real` type is what makes this usable generically: a complex
//! element has a real magnitude, so the accumulator type in `asum` is not the
//! element type.

/// The reference BLAS `CABS1` magnitude of a single element.
pub trait Abs1: Copy {
    /// The real type this magnitude is measured in. For a complex element this
    /// is its component type, not the element type itself.
    type Real: num::traits::Float;

    /// `|x|` for a real element, `|Re(z)| + |Im(z)|` for a complex one.
    fn abs1(self) -> Self::Real;
}

impl Abs1 for f32 {
    type Real = Self;
    fn abs1(self) -> Self::Real {
        self.abs()
    }
}

impl Abs1 for f64 {
    type Real = Self;
    fn abs1(self) -> Self::Real {
        self.abs()
    }
}

impl Abs1 for num::complex::Complex<f32> {
    type Real = f32;
    fn abs1(self) -> Self::Real {
        self.re.abs() + self.im.abs()
    }
}

impl Abs1 for num::complex::Complex<f64> {
    type Real = f64;
    fn abs1(self) -> Self::Real {
        self.re.abs() + self.im.abs()
    }
}

#[cfg(test)]
mod tests {
    // Exact comparisons on purpose: these are single arithmetic operations
    // with exactly representable operands.
    #![allow(clippy::float_cmp)]

    use super::Abs1;
    use num::complex::Complex;

    #[test]
    fn real_magnitude_is_plain_abs() {
        assert_eq!((-2.5_f32).abs1(), 2.5);
        assert_eq!((3.25_f64).abs1(), 3.25);
    }

    /// The distinguishing property: the 1-norm, not the modulus. For 3+4i the
    /// modulus is 5 but CABS1 is 7.
    #[test]
    fn complex_magnitude_is_the_one_norm_not_the_modulus() {
        assert_eq!(Complex::new(3.0_f32, -4.0).abs1(), 7.0);
        assert_eq!(Complex::new(-3.0_f64, 4.0).abs1(), 7.0);
    }

    #[test]
    fn zero_has_zero_magnitude() {
        assert_eq!(Complex::new(0.0_f64, -0.0).abs1(), 0.0);
    }
}
