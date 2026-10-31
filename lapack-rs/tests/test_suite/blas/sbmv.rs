#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::sbmv::*;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    /// Symmetric tridiagonal (k=1) `[[2,1,0],[1,2,1],[0,1,2]]`, upper band.
    /// y = A*[1,1,1] = [3, 4, 3].
    #[test]
    fn symmetric_band_product() {
        // upper band lda=k+1=2: row1 = superdiag, row2 = diag.
        let a = FortranArray::new(&[0., 2., 1., 2., 1., 2.], &[2, 3]);
        let x = FortranArray::new(&[1., 1., 1.], &[3]);
        let mut y = FortranArray::new(&[0., 0., 0.], &[3]);
        dsbmv(Uplo::Upper, 3, 1, 1.0, &a, 2, &x, 1, 0.0, &mut y, 1).unwrap();
        assert_eq!(y, FortranArray::new(&[3., 4., 3.], &[3]));
    }

    fn valid_call(n: i32, k: i32, lda: i32, incx: i32, incy: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let x = FortranArray::new(&[0.0_f32; 32], &[32]);
        let mut y = FortranArray::new(&[0.0_f32; 32], &[32]);
        ssbmv(Uplo::Upper, n, k, 1.0, &a, lda, &x, incx, 1.0, &mut y, incy)
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 1, 2, 1, 1).unwrap_err().info(), -2);
    }
    #[test]
    fn negative_k_rejected() {
        assert_eq!(valid_call(3, -1, 2, 1, 1).unwrap_err().info(), -3);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(3, 2, 2, 1, 1).unwrap_err().info(), -6);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(3, 1, 2, 0, 1).unwrap_err().info(), -8);
    }
    #[test]
    fn zero_incy_rejected() {
        assert_eq!(valid_call(3, 1, 2, 1, 0).unwrap_err().info(), -11);
    }

    /// hbmv reads a real diagonal; a complex diagonal's imaginary part is ignored.
    #[test]
    fn hermitian_band_ignores_imaginary_diagonal() {
        // k=0 (diagonal only), upper: row1 = diag. A = diag(3+9i) treated as real 3.
        let a = FortranArray::new(&[Complex::new(3., 9.)], &[1, 1]);
        let x = FortranArray::new(&[Complex::new(2., 0.)], &[1]);
        let mut y = FortranArray::new(&[Complex::new(0., 0.)], &[1]);
        chbmv(
            Uplo::Upper,
            1,
            0,
            Complex::new(1., 0.),
            &a,
            1,
            &x,
            1,
            Complex::new(0., 0.),
            &mut y,
            1,
        )
        .unwrap();
        assert_eq!(y, FortranArray::new(&[Complex::new(6., 0.)], &[1]));
    }
}
