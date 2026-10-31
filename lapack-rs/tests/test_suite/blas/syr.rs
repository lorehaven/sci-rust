#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::syr::*;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    type SyrFn<N> = fn(
        Uplo,
        i32,
        N,
        &FortranArray<N>,
        i32,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    fn scalar<N: Number + num_core::NumCast>(v: f64) -> N {
        num_core::cast(v).expect("cast")
    }

    /// `A := x*xᵀ` from zero, upper, `x = [1,2,3]`. Upper triangle holds the
    /// outer product; column-major with the untouched lower left zero.
    #[rstest]
    #[case::f32(ssyr)]
    #[case::f64(dsyr)]
    #[case::c32(csyr)]
    #[case::c64(zsyr)]
    fn symmetric_rank_one<N: Number + num_core::NumCast>(#[case] syr_fn: SyrFn<N>) {
        let x = convert(&FortranArray::new(&[1., 2., 3.], &[3]));
        let mut a = convert(&FortranArray::new(&[0.; 9], &[3, 3]));
        syr_fn(Uplo::Upper, 3, scalar(1.0), &x, 1, &mut a, 3).unwrap();
        assert_eq!(
            a,
            convert(&FortranArray::new(
                &[1., 0., 0., 2., 4., 0., 3., 6., 9.],
                &[3, 3]
            ))
        );
    }

    /// `her` (real alpha, `x*xᴴ`, real diagonal) differs from `csyr` (`x*xᵀ`).
    /// `x = [1, i]`: her gives diagonal `[1, 1]` and off `-i`; csyr gives
    /// diagonal `[1, -1]` and off `i`.
    #[test]
    fn hermitian_differs_from_symmetric() {
        let x = FortranArray::new(&[Complex::new(1., 0.), Complex::new(0., 1.)], &[2]);

        let mut ah = FortranArray::new(&[Complex::new(0., 0.); 4], &[2, 2]);
        cher(Uplo::Upper, 2, 1.0, &x, 1, &mut ah, 2).unwrap();
        assert_eq!(
            ah,
            FortranArray::new(
                &[
                    Complex::new(1., 0.),
                    Complex::new(0., 0.),
                    Complex::new(0., -1.),
                    Complex::new(1., 0.)
                ],
                &[2, 2]
            ),
            "her"
        );

        let mut as_ = FortranArray::new(&[Complex::new(0., 0.); 4], &[2, 2]);
        csyr(Uplo::Upper, 2, Complex::new(1., 0.), &x, 1, &mut as_, 2).unwrap();
        assert_eq!(
            as_,
            FortranArray::new(
                &[
                    Complex::new(1., 0.),
                    Complex::new(0., 0.),
                    Complex::new(0., 1.),
                    Complex::new(-1., 0.)
                ],
                &[2, 2]
            ),
            "csyr"
        );
        assert_ne!(ah, as_);
    }

    fn valid_call(n: i32, incx: i32, lda: i32) -> lapack_rs::error::Result<()> {
        let x = FortranArray::new(&[0.0_f32; 32], &[32]);
        let mut a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        ssyr(Uplo::Upper, n, 1.0, &x, incx, &mut a, lda)
    }

    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 1, 8).unwrap_err().info(), -2);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 0, 8).unwrap_err().info(), -5);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(8, 1, 4).unwrap_err().info(), -7);
    }
}
