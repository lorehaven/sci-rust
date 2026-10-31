#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::spmv::*;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    /// Symmetric packed `[[1,2,3],[2,4,5],[3,5,6]]` (upper: ap=[1,2,4,3,5,6]).
    /// y = A*[1,1,1] = [6,11,14].
    #[test]
    fn symmetric_packed_product() {
        let ap = FortranArray::new(&[1., 2., 4., 3., 5., 6.], &[6]);
        let x = FortranArray::new(&[1., 1., 1.], &[3]);
        let mut y = FortranArray::new(&[0., 0., 0.], &[3]);
        dspmv(Uplo::Upper, 3, 1.0, &ap, &x, 1, 0.0, &mut y, 1).unwrap();
        assert_eq!(y, FortranArray::new(&[6., 11., 14.], &[3]));
    }

    /// Hermitian packed `[[3,2+i],[2-i,5]]` (ap=[3, 2+i, 5]) vs symmetric.
    #[test]
    fn hermitian_differs_from_symmetric() {
        let ap = FortranArray::new(
            &[
                Complex::new(3., 0.),
                Complex::new(2., 1.),
                Complex::new(5., 0.),
            ],
            &[3],
        );
        let x = FortranArray::new(&[Complex::new(1., 0.), Complex::new(1., 0.)], &[2]);
        let (one, zero) = (Complex::new(1.0_f32, 0.), Complex::new(0.0_f32, 0.));
        let mut yh = FortranArray::new(&[zero; 2], &[2]);
        chpmv(Uplo::Upper, 2, one, &ap, &x, 1, zero, &mut yh, 1).unwrap();
        assert_eq!(
            yh,
            FortranArray::new(&[Complex::new(5., 1.), Complex::new(7., -1.)], &[2]),
            "hpmv"
        );
        let mut ys = FortranArray::new(&[zero; 2], &[2]);
        cspmv(Uplo::Upper, 2, one, &ap, &x, 1, zero, &mut ys, 1).unwrap();
        assert_ne!(yh, ys);
    }

    fn valid_call(n: i32, incx: i32, incy: i32) -> lapack_rs::error::Result<()> {
        let ap = FortranArray::new(&[1.0_f32; 64], &[64]);
        let x = FortranArray::new(&[0.0_f32; 32], &[32]);
        let mut y = FortranArray::new(&[0.0_f32; 32], &[32]);
        sspmv(Uplo::Upper, n, 1.0, &ap, &x, incx, 1.0, &mut y, incy)
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 1, 1).unwrap_err().info(), -2);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 0, 1).unwrap_err().info(), -6);
    }
    #[test]
    fn zero_incy_rejected() {
        assert_eq!(valid_call(4, 1, 0).unwrap_err().info(), -9);
    }
}
