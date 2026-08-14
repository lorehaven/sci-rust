//! Unit tests for `lantr`, with expected values taken from reference LAPACK
//! `SLANTR`/`DLANTR`/`CLANTR`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lantr::dlantr;
    use lapack_rs::options::{Diag, Norm, Uplo};

    /// Upper triangular 3x3:
    /// ```text
    /// [ 2  3  4]
    /// [ 0  5  6]
    /// [ 0  0  7]
    /// ```
    fn a_upper() -> FortranArray<f64> {
        FortranArray::new(&[2.0, 0.0, 0.0, 3.0, 5.0, 0.0, 4.0, 6.0, 7.0], &[3, 3])
    }

    #[test]
    fn nonunit_diag_max_norm() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        assert_eq!(
            dlantr(
                Norm::Max,
                Uplo::Upper,
                Diag::NonUnit,
                3,
                3,
                &a_upper(),
                3,
                &mut work
            ),
            7.0
        );
    }

    #[test]
    fn unit_diag_ignores_stored_diagonal_and_floors_at_one() {
        // With a unit diagonal, only the strict upper part (3,4,6 -- all < 7
        // still holds, but the point is the diagonal 2,5,7 must be ignored)
        // matters; max is still driven by the largest off-diagonal entry.
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        assert_eq!(
            dlantr(
                Norm::Max,
                Uplo::Upper,
                Diag::Unit,
                3,
                3,
                &a_upper(),
                3,
                &mut work
            ),
            6.0
        );
        // A matrix whose off-diagonal entries are all below 1 still floors at 1.
        let small = FortranArray::new(&[9.0, 0.0, 0.5, 9.0], &[2, 2]);
        assert_eq!(
            dlantr(
                Norm::Max,
                Uplo::Upper,
                Diag::Unit,
                2,
                2,
                &small,
                2,
                &mut work
            ),
            1.0
        );
    }

    #[test]
    fn one_norm_unit_diag_seeds_each_column_with_one() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        // Column sums with implicit 1 diagonal: col0=1, col1=1+3=4, col2=1+4+6=11.
        assert_eq!(
            dlantr(
                Norm::One,
                Uplo::Upper,
                Diag::Unit,
                3,
                3,
                &a_upper(),
                3,
                &mut work
            ),
            11.0
        );
    }

    #[test]
    fn rectangular_m_less_than_n() {
        // 2x3 upper trapezoidal: row0=[1,2,3], row1=[0,4,5].
        let a = FortranArray::new(&[1.0, 0.0, 2.0, 4.0, 3.0, 5.0], &[2, 3]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        // Column sums: 1, 2+4=6, 3+5=8 -> 8.
        assert_eq!(
            dlantr(
                Norm::One,
                Uplo::Upper,
                Diag::NonUnit,
                2,
                3,
                &a,
                2,
                &mut work
            ),
            8.0
        );
    }

    #[test]
    fn min_dimension_zero_is_zero() {
        let empty = FortranArray::new(&[0.0_f64; 1], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(
                dlantr(norm, Uplo::Upper, Diag::NonUnit, 0, 3, &empty, 1, &mut work),
                0.0
            );
        }
    }

    #[test]
    fn frobenius_unit_diag_counts_the_implicit_ones() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        let v = dlantr(
            Norm::Frobenius,
            Uplo::Upper,
            Diag::Unit,
            3,
            3,
            &a_upper(),
            3,
            &mut work,
        );
        // 3 implicit 1's plus the strict upper entries 3,4,6:
        // sqrt(3 + 9+16+36) = sqrt(64) = 8.
        assert!((v - 8.0).abs() < 1e-12);
    }
}
