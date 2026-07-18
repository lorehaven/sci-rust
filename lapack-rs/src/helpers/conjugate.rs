//! Complex conjugation for the numeric element types used by BLAS/LAPACK.
//!
//! Several BLAS routines distinguish `TRANS = 'T'` (transpose) from
//! `TRANS = 'C'` (conjugate transpose). For real element types the two are the
//! same operation, but for complex types `'C'` must conjugate the matrix
//! entries. This trait lets the type-generic kernels express that distinction
//! without knowing whether they are instantiated at a real or complex type.

/// Complex conjugation, defined as the identity for real types.
pub trait Conjugate {
    /// Returns the complex conjugate, or `self` for real types.
    #[must_use]
    fn conjugate(self) -> Self;
}

impl Conjugate for f32 {
    fn conjugate(self) -> Self {
        self
    }
}

impl Conjugate for f64 {
    fn conjugate(self) -> Self {
        self
    }
}

impl<T: Clone + num::traits::Num + core::ops::Neg<Output = T>> Conjugate
    for num::complex::Complex<T>
{
    fn conjugate(self) -> Self {
        Self::new(self.re, -self.im)
    }
}

#[cfg(test)]
mod tests {
    // These assertions compare floats exactly on purpose: reproducing the
    // reference bit-for-bit is precisely the property under test.
    #![allow(clippy::float_cmp)]

    use super::Conjugate;
    use num::complex::Complex;

    #[test]
    fn conjugation_is_identity_for_real_types() {
        assert!((1.5_f32).conjugate().to_bits() == (1.5_f32).to_bits());
        assert!((-2.25_f64).conjugate().to_bits() == (-2.25_f64).to_bits());
    }

    #[test]
    fn conjugation_negates_the_imaginary_part() {
        assert_eq!(
            Complex::new(1.5_f64, 2.5).conjugate(),
            Complex::new(1.5, -2.5)
        );
        assert_eq!(
            Complex::new(1.5_f32, -2.5).conjugate(),
            Complex::new(1.5, 2.5)
        );
    }

    #[test]
    fn conjugation_is_an_involution() {
        let z = Complex::new(0.75_f64, -3.5);
        assert_eq!(z.conjugate().conjugate(), z);
    }

    #[test]
    fn conjugation_leaves_a_real_valued_complex_unchanged() {
        // This is exactly why a test using real-valued complex data cannot
        // tell TRANS='T' from TRANS='C'.
        let z = Complex::new(2.0_f64, 0.0);
        assert_eq!(z.conjugate().re, z.re);
    }
}
