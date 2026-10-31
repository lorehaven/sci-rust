#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::tbmv::*;
    use lapack_rs::blas::tbsv::*;
    use lapack_rs::options::{Diag, Trans, Uplo};

    type TbsvFn<N> = fn(
        Uplo,
        Trans,
        Diag,
        i32,
        i32,
        &FortranArray<N>,
        i32,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;
    type TbmvFn<N> = fn(
        Uplo,
        Trans,
        Diag,
        i32,
        i32,
        &FortranArray<N>,
        i32,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    #[allow(clippy::cast_precision_loss)]
    fn upper_band(n: usize, k: usize, lda: usize) -> FortranArray<f32> {
        let mut a = FortranArray::new(&vec![0.; lda * n], &[lda, n]);
        for j in 0..n {
            for i in j.saturating_sub(k)..=j {
                a[(k + 1 - (j - i), j + 1)] = (i + 1 + j) as f32;
            }
        }
        a
    }

    /// `tbsv` inverts `tbmv`: multiplying then solving recovers the input.
    #[rstest]
    #[case::f32(stbsv, stbmv)]
    #[case::f64(dtbsv, dtbmv)]
    #[case::c32(ctbsv, ctbmv)]
    #[case::c64(ztbsv, ztbmv)]
    fn solve_inverts_multiply<N: Number + num_core::NumCast>(
        #[case] tbsv_fn: TbsvFn<N>,
        #[case] tbmv_fn: TbmvFn<N>,
    ) {
        let a = convert(&upper_band(5, 2, 3));
        let x0 = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let mut b = x0.clone();
        tbmv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut b,
            1,
        )
        .unwrap();
        tbsv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut b,
            1,
        )
        .unwrap();
        assert_eq!(b, x0);
    }

    fn valid_call(n: i32, k: i32, lda: i32, incx: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[1.0_f32; 64], &[8, 8]);
        let mut x = FortranArray::new(&[0.0_f32; 32], &[32]);
        stbsv(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            n,
            k,
            &a,
            lda,
            &mut x,
            incx,
        )
    }

    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 2, 3, 1).unwrap_err().info(), -4);
    }
    #[test]
    fn negative_k_rejected() {
        assert_eq!(valid_call(5, -1, 3, 1).unwrap_err().info(), -5);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(5, 2, 2, 1).unwrap_err().info(), -7);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(5, 2, 3, 0).unwrap_err().info(), -9);
    }
}
