//! Unit tests for `potf2`, with expected values taken from reference LAPACK
//! `SPOTF2`/`DPOTF2`/`CPOTF2`/`ZPOTF2`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::options::Uplo;
    use lapack_rs::potf2::dpotf2;

    /// A known positive-definite matrix:
    /// ```text
    /// [ 4  2]      [2 0] [2 1]
    /// [ 2  2]  =   [1 1] [0 1]   (L*L^T, lower)
    /// ```
    fn a_lower() -> FortranArray<f64> {
        FortranArray::new(&[4.0, 2.0, 0.0, 2.0], &[2, 2])
    }
    fn a_upper() -> FortranArray<f64> {
        // Same matrix, upper storage: U^T*U with U=[[2,1],[0,1]].
        FortranArray::new(&[4.0, 0.0, 2.0, 2.0], &[2, 2])
    }

    #[test]
    fn factors_lower() {
        let mut a = a_lower();
        let info = dpotf2(Uplo::Lower, 2, &mut a, 2).unwrap();
        assert_eq!(info, 0);
        let d = a.get_data();
        assert!((d[0] - 2.0).abs() < 1e-12); // L(1,1)
        assert!((d[1] - 1.0).abs() < 1e-12); // L(2,1)
        assert!((d[3] - 1.0).abs() < 1e-12); // L(2,2)
    }

    #[test]
    fn factors_upper() {
        let mut a = a_upper();
        let info = dpotf2(Uplo::Upper, 2, &mut a, 2).unwrap();
        assert_eq!(info, 0);
        let d = a.get_data();
        assert!((d[0] - 2.0).abs() < 1e-12); // U(1,1)
        assert!((d[2] - 1.0).abs() < 1e-12); // U(1,2)
        assert!((d[3] - 1.0).abs() < 1e-12); // U(2,2)
    }

    #[test]
    fn reconstructs_a_3x3() {
        // A well-conditioned SPD matrix (diagonally dominant).
        let mut a = FortranArray::new(
            &[10.0, 2.0, 1.0, 2.0, 8.0, 3.0, 1.0, 3.0, 6.0],
            &[3, 3],
        );
        let a_orig = a.get_data().to_vec();
        let info = dpotf2(Uplo::Lower, 3, &mut a, 3).unwrap();
        assert_eq!(info, 0);
        let l = a.get_data();
        // Reconstruct L*L^T and compare to the original lower triangle.
        for i in 0..3 {
            for j in 0..=i {
                let mut sum = 0.0;
                for k in 0..=j {
                    sum += l[i + k * 3] * l[j + k * 3];
                }
                assert!(
                    (sum - a_orig[i + j * 3]).abs() < 1e-10,
                    "mismatch at ({i},{j}): {sum} vs {}",
                    a_orig[i + j * 3]
                );
            }
        }
    }

    #[test]
    fn non_positive_definite_reports_info() {
        // Leading 1x1 minor is already non-positive.
        let mut a = FortranArray::new(&[-1.0, 0.0, 0.0, 5.0], &[2, 2]);
        let info = dpotf2(Uplo::Lower, 2, &mut a, 2).unwrap();
        assert_eq!(info, 1);
    }

    #[test]
    fn rejects_negative_n() {
        let mut a = FortranArray::new(&[0.0_f64], &[1, 1]);
        let err = dpotf2(Uplo::Lower, -1, &mut a, 1).unwrap_err();
        assert_eq!(err.info(), -2);
    }

    #[test]
    fn rejects_lda_too_small() {
        let mut a = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let err = dpotf2(Uplo::Lower, 2, &mut a, 1).unwrap_err();
        assert_eq!(err.info(), -4);
    }

    #[test]
    fn n_zero_is_a_no_op() {
        let mut a = FortranArray::new(&[0.0_f64; 1], &[1, 1]);
        assert_eq!(dpotf2(Uplo::Lower, 0, &mut a, 1).unwrap(), 0);
    }
}
