#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::symv::*;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    type SymvFn<N> = fn(
        Uplo,
        i32,
        N,
        &FortranArray<N>,
        i32,
        &FortranArray<N>,
        i32,
        N,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    fn scalar<N: Number + num_core::NumCast>(v: f64) -> N {
        num_core::cast(v).expect("cast")
    }

    /// Symmetric matrix `[[1,2,3],[2,4,5],[3,5,6]]` (upper stored). With
    /// `x = [1,1,1]`, `y = A*x = [6,11,14]`.
    #[rstest]
    #[case::f32(ssymv)]
    #[case::f64(dsymv)]
    #[case::c32(csymv)]
    #[case::c64(zsymv)]
    fn symmetric_product<N: Number + num_core::NumCast>(#[case] symv_fn: SymvFn<N>) {
        let a = convert(&FortranArray::new(
            &[1., 0., 0., 2., 4., 0., 3., 5., 6.],
            &[3, 3],
        ));
        let x = convert(&FortranArray::new(&[1., 1., 1.], &[3]));
        let mut y = convert(&FortranArray::new(&[0., 0., 0.], &[3]));
        symv_fn(
            Uplo::Upper,
            3,
            scalar(1.0),
            &a,
            3,
            &x,
            1,
            scalar(0.0),
            &mut y,
            1,
        )
        .unwrap();
        assert_eq!(y, convert(&FortranArray::new(&[6., 11., 14.], &[3])));
    }

    /// Hermitian `[[3, 2+i],[2-i, 5]]` vs the same storage read as symmetric.
    /// `x = [1,1]`: hemv gives `[5+i, 7-i]`, csymv gives `[5+i, 7+i]`.
    #[test]
    fn hermitian_differs_from_symmetric() {
        let a = FortranArray::new(
            &[
                Complex::new(3., 0.),
                Complex::new(0., 0.),
                Complex::new(2., 1.),
                Complex::new(5., 0.),
            ],
            &[2, 2],
        );
        let x = FortranArray::new(&[Complex::new(1., 0.), Complex::new(1., 0.)], &[2]);
        let (one, zero) = (Complex::new(1.0_f32, 0.), Complex::new(0.0_f32, 0.));

        let mut yh = FortranArray::new(&[zero; 2], &[2]);
        chemv(Uplo::Upper, 2, one, &a, 2, &x, 1, zero, &mut yh, 1).unwrap();
        assert_eq!(
            yh,
            FortranArray::new(&[Complex::new(5., 1.), Complex::new(7., -1.)], &[2]),
            "hemv"
        );

        let mut ys = FortranArray::new(&[zero; 2], &[2]);
        csymv(Uplo::Upper, 2, one, &a, 2, &x, 1, zero, &mut ys, 1).unwrap();
        assert_eq!(
            ys,
            FortranArray::new(&[Complex::new(5., 1.), Complex::new(7., 1.)], &[2]),
            "symv"
        );
        assert_ne!(yh, ys);
    }

    fn valid_call(n: i32, lda: i32, incx: i32, incy: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let x = FortranArray::new(&[0.0_f32; 32], &[32]);
        let mut y = FortranArray::new(&[0.0_f32; 32], &[32]);
        ssymv(Uplo::Upper, n, 1.0, &a, lda, &x, incx, 1.0, &mut y, incy)
    }

    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 8, 1, 1).unwrap_err().info(), -2);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(8, 4, 1, 1).unwrap_err().info(), -5);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 8, 0, 1).unwrap_err().info(), -7);
    }
    #[test]
    fn zero_incy_rejected() {
        assert_eq!(valid_call(4, 8, 1, 0).unwrap_err().info(), -10);
    }
}
