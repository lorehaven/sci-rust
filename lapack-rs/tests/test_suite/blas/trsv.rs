#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::trsv::*;
    use lapack_rs::options::{Diag, Trans, Uplo};

    type TrsvFn<N> = fn(
        Uplo,
        Trans,
        Diag,
        i32,
        &FortranArray<N>,
        i32,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    fn upper_3x3<N: Number + num_core::NumCast>() -> FortranArray<N> {
        convert(&FortranArray::new(
            &[1., 0., 0., 2., 4., 0., 3., 5., 6.],
            &[3, 3],
        ))
    }

    /// Solving `A*x = b` with `b = A*[1,2,3] = [14,23,18]` recovers `[1,2,3]`.
    #[rstest]
    #[case::f32_trsv(strsv)]
    #[case::f64_trsv(dtrsv)]
    #[case::c32_trsv(ctrsv)]
    #[case::c64_trsv(ztrsv)]
    fn upper_solve<N: Number + num_core::NumCast>(#[case] trsv_fn: TrsvFn<N>) {
        let a = upper_3x3::<N>();
        let mut x = convert(&FortranArray::new(&[14., 23., 18.], &[3]));
        trsv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            &a,
            3,
            &mut x,
            1,
        )
        .unwrap();
        assert_eq!(x, convert(&FortranArray::new(&[1., 2., 3.], &[3])));
    }

    fn valid_call(n: i32, lda: i32, incx: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[1.0_f32; 64], &[8, 8]);
        let mut x = FortranArray::new(&[0.0_f32; 32], &[32]);
        strsv(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            n,
            &a,
            lda,
            &mut x,
            incx,
        )
    }

    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 8, 1).unwrap_err().info(), -4);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(8, 4, 1).unwrap_err().info(), -6);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 8, 0).unwrap_err().info(), -8);
    }
}
