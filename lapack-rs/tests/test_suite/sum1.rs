//! Unit tests for `sum1`, with expected values taken from reference LAPACK
//! `SCSUM1`/`DZSUM1`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::sum1::{dzsum1, scsum1};
    use num_core::complex::Complex;

    /// Sum of the true moduli of the elements.
    #[test]
    fn sums_the_moduli() {
        // Moduli: 5 (3+4i) and 13 (5+12i) -> total 18.
        let cx = FortranArray::new(&[Complex::new(3.0_f32, 4.0), Complex::new(5.0, 12.0)], &[2]);
        assert_eq!(scsum1(2, &cx, 1), 18.0);
    }

    /// The modulus is `sqrt(Re^2 + Im^2)`, not `|Re| + |Im|`: for `3 + 4i` the
    /// answer is 5, not 7.
    #[test]
    fn uses_true_modulus() {
        let cx = FortranArray::new(&[Complex::new(3.0_f64, 4.0)], &[1]);
        assert_eq!(dzsum1(1, &cx, 1), 5.0);
    }

    /// A non-positive length yields zero.
    #[test]
    fn zero_length_is_zero() {
        let cx = FortranArray::new(&[Complex::new(1.0_f64, 1.0)], &[1]);
        assert_eq!(dzsum1(0, &cx, 1), 0.0);
    }

    /// A stride sums only the visited elements.
    #[test]
    fn respects_the_stride() {
        // incx = 2 visits elements 1 and 3: moduli 5 and 1 -> 6.
        let cx = FortranArray::new(
            &[
                Complex::new(3.0_f32, 4.0),
                Complex::new(9.0, 9.0), // skipped
                Complex::new(1.0, 0.0),
            ],
            &[3],
        );
        assert_eq!(scsum1(2, &cx, 2), 6.0);
    }
}
