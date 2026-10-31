//! Unit tests for `lansy`, with expected values taken from reference LAPACK
//! `SLANSY`/`DLANSY`/`CLANSY`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lansy::{clansy, dlansy};
    use lapack_rs::options::{Norm, Uplo};
    use num_core::complex::Complex;

    /// Symmetric 3x3 matrix, stored upper: diag `[1,-5,3]`, off-diag `A(1,2)=2`,
    /// `A(1,3)=0`, `A(2,3)=4`:
    /// ```text
    /// [ 1  2  0]
    /// [ 2 -5  4]
    /// [ 0  4  3]
    /// ```
    fn a_upper() -> FortranArray<f64> {
        FortranArray::new(&[1.0, 0.0, 0.0, 2.0, -5.0, 0.0, 0.0, 4.0, 3.0], &[3, 3])
    }
    fn a_lower() -> FortranArray<f64> {
        FortranArray::new(&[1.0, 2.0, 0.0, 0.0, -5.0, 4.0, 0.0, 0.0, 3.0], &[3, 3])
    }

    #[test]
    fn max_norm_matches_either_triangle() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        assert_eq!(
            dlansy(Norm::Max, Uplo::Upper, 3, &a_upper(), 3, &mut work),
            5.0
        );
        assert_eq!(
            dlansy(Norm::Max, Uplo::Lower, 3, &a_lower(), 3, &mut work),
            5.0
        );
    }

    #[test]
    fn one_norm_equals_inf_norm_for_symmetric_matrix() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        // Row/column 2 sum: |2|+|-5|+|4| = 11, the largest.
        let one = dlansy(Norm::One, Uplo::Upper, 3, &a_upper(), 3, &mut work);
        let inf = dlansy(Norm::Inf, Uplo::Lower, 3, &a_lower(), 3, &mut work);
        assert_eq!(one, 11.0);
        assert_eq!(inf, 11.0);
    }

    #[test]
    fn upper_and_lower_storage_agree() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        let vu = dlansy(Norm::Frobenius, Uplo::Upper, 3, &a_upper(), 3, &mut work);
        let vl = dlansy(Norm::Frobenius, Uplo::Lower, 3, &a_lower(), 3, &mut work);
        assert_eq!(vu, vl);
        // sqrt(1+25+9 + 2*(4+0+16)) = sqrt(75).
        assert!((vu - 75.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[0.0_f64; 1], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlansy(norm, Uplo::Upper, 0, &empty, 1, &mut work), 0.0);
        }
    }

    /// Complex symmetric (not Hermitian): the diagonal is used as-is, at full
    /// modulus, unlike `lanhe`.
    #[test]
    fn complex_diagonal_uses_full_modulus() {
        let a = FortranArray::new(&[Complex::new(3.0_f32, 4.0)], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f32; 1], &[1]);
        assert_eq!(clansy(Norm::Max, Uplo::Upper, 1, &a, 1, &mut work), 5.0);
    }
}
