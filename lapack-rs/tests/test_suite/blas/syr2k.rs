#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::syr2k::*;
    use lapack_rs::options::{Trans, Uplo};
    use num_core::complex::Complex;

    /// `C := A*Bᵀ + B*Aᵀ` with A=[1,2]ᵀ, B=[1,1]ᵀ (k=1). Upper = [[2,3],[_,4]].
    #[test]
    fn symmetric_rank_two_k() {
        let a = FortranArray::new(&[1., 2.], &[2, 1]);
        let b = FortranArray::new(&[1., 1.], &[2, 1]);
        let mut c = FortranArray::new(&[0.; 4], &[2, 2]);
        dsyr2k(
            Uplo::Upper,
            Trans::NoTranspose,
            2,
            1,
            1.0,
            &a,
            2,
            &b,
            2,
            0.0,
            &mut c,
            2,
        )
        .unwrap();
        assert_eq!(c, FortranArray::new(&[2., 0., 3., 4.], &[2, 2]));
    }

    #[test]
    fn complex_syr2k_rejects_conjugate_transpose() {
        let a = FortranArray::new(&[Complex::new(0.0_f32, 0.); 4], &[2, 2]);
        let mut c = FortranArray::new(&[Complex::new(0.0_f32, 0.); 4], &[2, 2]);
        let e = csyr2k(
            Uplo::Upper,
            Trans::ConjugateTranspose,
            2,
            1,
            Complex::new(1., 0.),
            &a,
            2,
            &a,
            2,
            Complex::new(0., 0.),
            &mut c,
            2,
        );
        assert_eq!(e.unwrap_err().info(), -2);
    }

    #[test]
    fn her2k_rejects_transpose() {
        let a = FortranArray::new(&[Complex::new(0.0_f32, 0.); 4], &[2, 2]);
        let mut c = FortranArray::new(&[Complex::new(0.0_f32, 0.); 4], &[2, 2]);
        let e = cher2k(
            Uplo::Upper,
            Trans::Transpose,
            2,
            1,
            Complex::new(1., 0.),
            &a,
            2,
            &a,
            2,
            0.0,
            &mut c,
            2,
        );
        assert_eq!(e.unwrap_err().info(), -2);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn her2k_diagonal_is_real() {
        let a = FortranArray::new(&[Complex::new(1., 1.), Complex::new(2., -1.)], &[2, 1]);
        let b = FortranArray::new(&[Complex::new(0., 1.), Complex::new(1., 2.)], &[2, 1]);
        let mut c: FortranArray<Complex<f32>> = FortranArray::new(
            &[
                Complex::new(5., 3.),
                Complex::new(0., 0.),
                Complex::new(1., 1.),
                Complex::new(2., 7.),
            ],
            &[2, 2],
        );
        cher2k(
            Uplo::Upper,
            Trans::NoTranspose,
            2,
            1,
            Complex::new(1., 2.),
            &a,
            2,
            &b,
            2,
            1.0,
            &mut c,
            2,
        )
        .unwrap();
        assert_eq!(c[(1_i32, 1_i32)].im, 0.0);
        assert_eq!(c[(2_i32, 2_i32)].im, 0.0);
    }

    fn valid_call(n: i32, k: i32, lda: i32, ldb: i32, ldc: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let b = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let mut c = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        ssyr2k(
            Uplo::Upper,
            Trans::NoTranspose,
            n,
            k,
            1.0,
            &a,
            lda,
            &b,
            ldb,
            1.0,
            &mut c,
            ldc,
        )
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 2, 8, 8, 8).unwrap_err().info(), -3);
    }
    #[test]
    fn negative_k_rejected() {
        assert_eq!(valid_call(3, -1, 8, 8, 8).unwrap_err().info(), -4);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(8, 3, 4, 8, 8).unwrap_err().info(), -7);
    }
    #[test]
    fn small_ldb_rejected() {
        assert_eq!(valid_call(8, 3, 8, 4, 8).unwrap_err().info(), -9);
    }
    #[test]
    fn small_ldc_rejected() {
        assert_eq!(valid_call(8, 3, 8, 8, 4).unwrap_err().info(), -12);
    }
}
