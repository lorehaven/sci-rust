//! Unit tests for `lanhp`, with expected values taken from reference LAPACK
//! `CLANHP`/`ZLANHP`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lanhp::zlanhp;
    use lapack_rs::options::{Norm, Uplo};
    use num_core::complex::Complex;

    /// Same Hermitian 2x2 as the `lanhe` tests, packed upper:
    /// `[A(1,1), A(1,2), A(2,2)] = [3, 3+4i, -7]`.
    fn ap_upper() -> FortranArray<Complex<f64>> {
        FortranArray::new(
            &[
                Complex::new(3.0, 0.0),
                Complex::new(3.0, 4.0),
                Complex::new(-7.0, 0.0),
            ],
            &[3],
        )
    }

    #[test]
    fn max_norm_uses_true_modulus_off_diagonal() {
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        assert_eq!(
            zlanhp(Norm::Max, Uplo::Upper, 2, &ap_upper(), &mut work),
            7.0
        );
    }

    #[test]
    fn diagonal_takes_only_the_real_part() {
        let ap = FortranArray::new(&[Complex::new(-9.0_f32, 100.0)], &[1]);
        let mut work = FortranArray::new(&[0.0_f32; 1], &[1]);
        assert_eq!(
            lapack_rs::lanhp::clanhp(Norm::Max, Uplo::Upper, 1, &ap, &mut work),
            9.0
        );
    }

    #[test]
    fn frobenius_norm() {
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        let v = zlanhp(Norm::Frobenius, Uplo::Upper, 2, &ap_upper(), &mut work);
        assert!((v - 108.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[Complex::new(0.0_f64, 0.0)], &[1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(zlanhp(norm, Uplo::Upper, 0, &empty, &mut work), 0.0);
        }
    }
}
