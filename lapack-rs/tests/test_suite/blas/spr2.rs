#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::spr2::*;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    /// `A := x*yᵀ + y*xᵀ` packed, upper, x=[1,2], y=[1,1]. ap = [2, 3, 4].
    #[test]
    fn symmetric_packed_rank_two() {
        let x = FortranArray::new(&[1., 2.], &[2]);
        let y = FortranArray::new(&[1., 1.], &[2]);
        let mut ap = FortranArray::new(&[0.; 3], &[3]);
        dspr2(Uplo::Upper, 2, 1.0, &x, 1, &y, 1, &mut ap).unwrap();
        assert_eq!(ap, FortranArray::new(&[2., 3., 4.], &[3]));
    }

    /// `hpr2` keeps the diagonal real.
    #[test]
    #[allow(clippy::float_cmp)]
    fn hermitian_diagonal_is_real() {
        let x = FortranArray::new(&[Complex::new(1., 1.), Complex::new(2., -1.)], &[2]);
        let y = FortranArray::new(&[Complex::new(0., 1.), Complex::new(1., 1.)], &[2]);
        let mut ap: FortranArray<Complex<f32>> = FortranArray::new(
            &[
                Complex::new(5., 8.),
                Complex::new(1., 1.),
                Complex::new(3., 4.),
            ],
            &[3],
        );
        chpr2(Uplo::Upper, 2, Complex::new(1., 2.), &x, 1, &y, 1, &mut ap).unwrap();
        assert_eq!(ap[1_i32].im, 0.0);
        assert_eq!(ap[3_i32].im, 0.0);
    }

    fn valid_call(n: i32, incx: i32, incy: i32) -> lapack_rs::error::Result<()> {
        let x = FortranArray::new(&[0.0_f32; 32], &[32]);
        let y = FortranArray::new(&[0.0_f32; 32], &[32]);
        let mut ap = FortranArray::new(&[0.0_f32; 64], &[64]);
        sspr2(Uplo::Upper, n, 1.0, &x, incx, &y, incy, &mut ap)
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 1, 1).unwrap_err().info(), -2);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 0, 1).unwrap_err().info(), -5);
    }
    #[test]
    fn zero_incy_rejected() {
        assert_eq!(valid_call(4, 1, 0).unwrap_err().info(), -7);
    }
}
