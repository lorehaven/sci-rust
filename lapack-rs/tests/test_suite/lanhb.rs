//! Unit tests for `lanhb`, with expected values taken from reference LAPACK
//! `CLANHB`/`ZLANHB`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lanhb::{clanhb, zlanhb};
    use lapack_rs::options::{Norm, Uplo};
    use num_core::complex::Complex;

    /// Hermitian tridiagonal (k=1) 2x2: diagonal `[3,-7]`, `A(1,2)=3+4i`.
    /// Upper storage (ldab=2): col0=[pad,3], col1=[3+4i,-7].
    fn ab_upper() -> FortranArray<Complex<f64>> {
        FortranArray::new(
            &[
                Complex::new(0.0, 0.0),
                Complex::new(3.0, 0.0),
                Complex::new(3.0, 4.0),
                Complex::new(-7.0, 0.0),
            ],
            &[2, 2],
        )
    }

    #[test]
    fn max_norm_uses_true_modulus_off_diagonal() {
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        assert_eq!(
            zlanhb(Norm::Max, Uplo::Upper, 2, 1, &ab_upper(), 2, &mut work),
            7.0
        );
    }

    #[test]
    fn diagonal_takes_only_the_real_part() {
        let ab = FortranArray::new(&[Complex::new(-9.0_f32, 100.0)], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f32; 1], &[1]);
        assert_eq!(clanhb(Norm::Max, Uplo::Upper, 1, 0, &ab, 1, &mut work), 9.0);
    }

    #[test]
    fn frobenius_norm() {
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        let v = zlanhb(
            Norm::Frobenius,
            Uplo::Upper,
            2,
            1,
            &ab_upper(),
            2,
            &mut work,
        );
        assert!((v - 108.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[Complex::new(0.0_f64, 0.0)], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(zlanhb(norm, Uplo::Upper, 0, 0, &empty, 1, &mut work), 0.0);
        }
    }
}
