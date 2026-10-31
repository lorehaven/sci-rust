#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::spr::*;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    /// `A := x*xᵀ` packed, upper, x=[1,2,3]. ap = [1, 2,4, 3,6,9].
    #[test]
    fn symmetric_packed_rank_one() {
        let x = FortranArray::new(&[1., 2., 3.], &[3]);
        let mut ap = FortranArray::new(&[0.; 6], &[6]);
        dspr(Uplo::Upper, 3, 1.0, &x, 1, &mut ap).unwrap();
        assert_eq!(ap, FortranArray::new(&[1., 2., 4., 3., 6., 9.], &[6]));
    }

    /// `hpr` (real alpha) keeps the diagonal real.
    #[test]
    #[allow(clippy::float_cmp)]
    fn hermitian_diagonal_is_real() {
        let x = FortranArray::new(&[Complex::new(1., 1.), Complex::new(2., -1.)], &[2]);
        let mut ap: FortranArray<Complex<f32>> = FortranArray::new(
            &[
                Complex::new(5., 8.),
                Complex::new(1., 1.),
                Complex::new(3., 4.),
            ],
            &[3],
        );
        chpr(Uplo::Upper, 2, 2.0, &x, 1, &mut ap).unwrap();
        assert_eq!(ap[1_i32].im, 0.0);
        assert_eq!(ap[3_i32].im, 0.0);
    }

    fn valid_call(n: i32, incx: i32) -> lapack_rs::error::Result<()> {
        let x = FortranArray::new(&[0.0_f32; 32], &[32]);
        let mut ap = FortranArray::new(&[0.0_f32; 64], &[64]);
        sspr(Uplo::Upper, n, 1.0, &x, incx, &mut ap)
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 1).unwrap_err().info(), -2);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 0).unwrap_err().info(), -5);
    }
}
