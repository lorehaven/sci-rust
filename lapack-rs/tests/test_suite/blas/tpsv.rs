#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::tpsv::*;
    use lapack_rs::options::{Diag, Trans, Uplo};

    type TpsvFn<N> = fn(
        Uplo,
        Trans,
        Diag,
        i32,
        &FortranArray<N>,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    /// Upper `[[1,2,3],[0,4,5],[0,0,6]]` packed: ap = [1, 2,4, 3,5,6].
    /// Solving `A*x = [14,23,18]` recovers `[1,2,3]`.
    #[rstest]
    #[case::f32_tpsv(stpsv)]
    #[case::f64_tpsv(dtpsv)]
    #[case::c32_tpsv(ctpsv)]
    #[case::c64_tpsv(ztpsv)]
    fn upper_packed_solve<N: Number + num_core::NumCast>(#[case] tpsv_fn: TpsvFn<N>) {
        let ap = convert(&FortranArray::new(&[1., 2., 4., 3., 5., 6.], &[6]));
        let mut x = convert(&FortranArray::new(&[14., 23., 18.], &[3]));
        tpsv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            &ap,
            &mut x,
            1,
        )
        .unwrap();
        assert_eq!(x, convert(&FortranArray::new(&[1., 2., 3.], &[3])));
    }

    fn valid_call(n: i32, incx: i32) -> lapack_rs::error::Result<()> {
        let ap = FortranArray::new(&[1.0_f32; 64], &[64]);
        let mut x = FortranArray::new(&[0.0_f32; 32], &[32]);
        stpsv(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            n,
            &ap,
            &mut x,
            incx,
        )
    }

    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 1).unwrap_err().info(), -4);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 0).unwrap_err().info(), -7);
    }
}
