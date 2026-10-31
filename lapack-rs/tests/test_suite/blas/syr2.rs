#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::syr2::*;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    /// `A := x*yᵀ + y*xᵀ`, upper, x=[1,2], y=[1,1]. Upper = [[2,3],[_,4]].
    #[test]
    fn symmetric_rank_two() {
        let x = FortranArray::new(&[1., 2.], &[2]);
        let y = FortranArray::new(&[1., 1.], &[2]);
        let mut a = FortranArray::new(&[0.; 4], &[2, 2]);
        dsyr2(Uplo::Upper, 2, 1.0, &x, 1, &y, 1, &mut a, 2).unwrap();
        assert_eq!(a, FortranArray::new(&[2., 0., 3., 4.], &[2, 2]));
    }

    /// `her2` keeps the diagonal real.
    #[test]
    #[allow(clippy::float_cmp)]
    fn hermitian_diagonal_is_real() {
        let x = FortranArray::new(&[Complex::new(1., 1.), Complex::new(2., -1.)], &[2]);
        let y = FortranArray::new(&[Complex::new(0., 1.), Complex::new(1., 1.)], &[2]);
        let mut a: FortranArray<Complex<f32>> = FortranArray::new(
            &[
                Complex::new(5., 3.),
                Complex::new(0., 0.),
                Complex::new(1., 1.),
                Complex::new(2., 7.),
            ],
            &[2, 2],
        );
        cher2(
            Uplo::Upper,
            2,
            Complex::new(1., 2.),
            &x,
            1,
            &y,
            1,
            &mut a,
            2,
        )
        .unwrap();
        assert_eq!(a[(1_i32, 1_i32)].im, 0.0);
        assert_eq!(a[(2_i32, 2_i32)].im, 0.0);
    }

    fn valid_call(n: i32, incx: i32, incy: i32, lda: i32) -> lapack_rs::error::Result<()> {
        let x = FortranArray::new(&[0.0_f32; 32], &[32]);
        let y = FortranArray::new(&[0.0_f32; 32], &[32]);
        let mut a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        ssyr2(Uplo::Upper, n, 1.0, &x, incx, &y, incy, &mut a, lda)
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 1, 1, 8).unwrap_err().info(), -2);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 0, 1, 8).unwrap_err().info(), -5);
    }
    #[test]
    fn zero_incy_rejected() {
        assert_eq!(valid_call(4, 1, 0, 8).unwrap_err().info(), -7);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(8, 1, 1, 4).unwrap_err().info(), -9);
    }
}
