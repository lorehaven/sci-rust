//! Unit tests for `lansb`, with expected values taken from reference LAPACK
//! `SLANSB`/`DLANSB`/`CLANSB`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lansb::dlansb;
    use lapack_rs::options::{Norm, Uplo};

    /// Symmetric tridiagonal (k=1) 3x3, same values as the `lanst` tests:
    /// diag `[1,-5,3]`, off-diag `[2,4]`.
    /// Upper storage (ldab=2): column j holds `[super-diag; diag]`.
    fn ab_upper() -> FortranArray<f64> {
        // col0: [pad, 1]; col1: [2, -5]; col2: [4, 3]. Padding row unused.
        FortranArray::new(&[0.0, 1.0, 2.0, -5.0, 4.0, 3.0], &[2, 3])
    }
    /// Lower storage (ldab=2): column j holds `[diag; sub-diag]`.
    fn ab_lower() -> FortranArray<f64> {
        FortranArray::new(&[1.0, 2.0, -5.0, 4.0, 3.0, 0.0], &[2, 3])
    }

    #[test]
    fn max_norm_matches_either_triangle() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        assert_eq!(
            dlansb(Norm::Max, Uplo::Upper, 3, 1, &ab_upper(), 2, &mut work),
            5.0
        );
        assert_eq!(
            dlansb(Norm::Max, Uplo::Lower, 3, 1, &ab_lower(), 2, &mut work),
            5.0
        );
    }

    #[test]
    fn one_norm_equals_inf_norm_for_symmetric_matrix() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        let one = dlansb(Norm::One, Uplo::Upper, 3, 1, &ab_upper(), 2, &mut work);
        let inf = dlansb(Norm::Inf, Uplo::Lower, 3, 1, &ab_lower(), 2, &mut work);
        assert_eq!(one, 11.0);
        assert_eq!(inf, 11.0);
    }

    #[test]
    fn upper_and_lower_storage_agree_and_match_lanst() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        let vu = dlansb(
            Norm::Frobenius,
            Uplo::Upper,
            3,
            1,
            &ab_upper(),
            2,
            &mut work,
        );
        let vl = dlansb(
            Norm::Frobenius,
            Uplo::Lower,
            3,
            1,
            &ab_lower(),
            2,
            &mut work,
        );
        assert_eq!(vu, vl);
        assert!((vu - 75.0_f64.sqrt()).abs() < 1e-12);
    }

    /// `k = 0` is a diagonal matrix: no off-diagonal accumulation at all.
    #[test]
    fn k_zero_is_diagonal_only() {
        let ab = FortranArray::new(&[2.0, -3.0, 5.0], &[1, 3]);
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        assert_eq!(dlansb(Norm::One, Uplo::Upper, 3, 0, &ab, 1, &mut work), 5.0);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[0.0_f64; 1], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlansb(norm, Uplo::Upper, 0, 0, &empty, 1, &mut work), 0.0);
        }
    }
}
