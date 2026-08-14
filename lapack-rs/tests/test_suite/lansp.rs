//! Unit tests for `lansp`, with expected values taken from reference LAPACK
//! `SLANSP`/`DLANSP`/`CLANSP`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lansp::dlansp;
    use lapack_rs::options::{Norm, Uplo};

    /// Same matrix as the `lansy` tests, packed upper: columns
    /// `[1]`, `[2,-5]`, `[0,4,3]` concatenated -> `[1, 2, -5, 0, 4, 3]`.
    fn ap_upper() -> FortranArray<f64> {
        FortranArray::new(&[1.0, 2.0, -5.0, 0.0, 4.0, 3.0], &[6])
    }
    /// Packed lower: columns `[1,2,0]`, `[-5,4]`, `[3]` -> `[1,2,0,-5,4,3]`.
    fn ap_lower() -> FortranArray<f64> {
        FortranArray::new(&[1.0, 2.0, 0.0, -5.0, 4.0, 3.0], &[6])
    }

    #[test]
    fn max_norm_matches_either_triangle() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        assert_eq!(
            dlansp(Norm::Max, Uplo::Upper, 3, &ap_upper(), &mut work),
            5.0
        );
        assert_eq!(
            dlansp(Norm::Max, Uplo::Lower, 3, &ap_lower(), &mut work),
            5.0
        );
    }

    #[test]
    fn one_norm_equals_inf_norm_for_symmetric_matrix() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        let one = dlansp(Norm::One, Uplo::Upper, 3, &ap_upper(), &mut work);
        let inf = dlansp(Norm::Inf, Uplo::Lower, 3, &ap_lower(), &mut work);
        assert_eq!(one, 11.0);
        assert_eq!(inf, 11.0);
    }

    #[test]
    fn upper_and_lower_storage_agree() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        let vu = dlansp(Norm::Frobenius, Uplo::Upper, 3, &ap_upper(), &mut work);
        let vl = dlansp(Norm::Frobenius, Uplo::Lower, 3, &ap_lower(), &mut work);
        assert_eq!(vu, vl);
        assert!((vu - 75.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[0.0_f64; 1], &[1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlansp(norm, Uplo::Upper, 0, &empty, &mut work), 0.0);
        }
    }

    #[test]
    fn n_one_is_the_single_diagonal_entry() {
        let ap = FortranArray::new(&[4.0_f64], &[1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlansp(norm, Uplo::Upper, 1, &ap, &mut work), 4.0);
        }
    }
}
