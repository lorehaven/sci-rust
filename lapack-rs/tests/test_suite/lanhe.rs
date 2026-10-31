//! Unit tests for `lanhe`, with expected values taken from reference LAPACK
//! `CLANHE`/`ZLANHE`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lanhe::{clanhe, zlanhe};
    use lapack_rs::options::{Norm, Uplo};
    use num_core::complex::Complex;

    /// Hermitian 2x2: diagonal `[3, -7]` (real), `A(1,2) = 3+4i`, stored upper.
    fn a_upper() -> FortranArray<Complex<f64>> {
        FortranArray::new(
            &[
                Complex::new(3.0, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(3.0, 4.0),
                Complex::new(-7.0, 0.0),
            ],
            &[2, 2],
        )
    }

    #[test]
    fn max_norm_uses_true_modulus_off_diagonal() {
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        // |3+4i| = 5, which exceeds |-7| = 7? No: 7 > 5, so max is 7.
        assert_eq!(
            zlanhe(Norm::Max, Uplo::Upper, 2, &a_upper(), 2, &mut work),
            7.0
        );
    }

    #[test]
    fn diagonal_takes_only_the_real_part() {
        // A single-entry matrix with an artificially non-real diagonal (not a
        // valid Hermitian matrix, but exercises that only Re(a11) is read).
        let a = FortranArray::new(&[Complex::new(-9.0_f32, 100.0)], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f32; 1], &[1]);
        assert_eq!(clanhe(Norm::Max, Uplo::Upper, 1, &a, 1, &mut work), 9.0);
    }

    #[test]
    fn frobenius_norm() {
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        let v = zlanhe(Norm::Frobenius, Uplo::Upper, 2, &a_upper(), 2, &mut work);
        // sqrt(3^2 + (-7)^2 + 2*(3^2+4^2)) = sqrt(9+49+50) = sqrt(108).
        assert!((v - 108.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[Complex::new(0.0_f64, 0.0)], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(zlanhe(norm, Uplo::Upper, 0, &empty, 1, &mut work), 0.0);
        }
    }
}
