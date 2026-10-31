#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::trsm::*;
    use lapack_rs::options::{Diag, Side, Trans, Uplo};
    use num_core::complex::Complex;

    type TrsmFn<N> = fn(
        Side,
        Uplo,
        Trans,
        Diag,
        i32,
        i32,
        N,
        &FortranArray<N>,
        i32,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    fn scalar<N: Number + num_core::NumCast>(v: f64) -> N {
        num_core::cast(v).expect("scalar conversion failed")
    }

    /// Upper triangular `[[1,2,3],[0,4,5],[0,0,6]]`, column-major.
    fn upper_3x3<N: Number + num_core::NumCast>() -> FortranArray<N> {
        convert(&FortranArray::new(
            &[1., 0., 0., 2., 4., 0., 3., 5., 6.],
            &[3, 3],
        ))
    }

    /// Solving `A*X = B` recovers `X`. `B = A*[1,2,3]ᵀ = [14,23,18]ᵀ`.
    #[rstest]
    #[case::f32_trsm(strsm)]
    #[case::f64_trsm(dtrsm)]
    #[case::c32_trsm(ctrsm)]
    #[case::c64_trsm(ztrsm)]
    fn left_upper_solve<N: Number + num_core::NumCast>(#[case] trsm_fn: TrsmFn<N>) {
        let a = upper_3x3::<N>();
        let mut b = convert(&FortranArray::new(&[14., 23., 18.], &[3, 1]));

        trsm_fn(
            Side::Left,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            1,
            scalar(1.0),
            &a,
            3,
            &mut b,
            3,
        )
        .unwrap();

        assert_eq!(b, convert(&FortranArray::new(&[1., 2., 3.], &[3, 1])));
    }

    /// Solving `X*A = B` recovers `X`. `B = [1,2,3]*A = [1,10,31]`.
    #[rstest]
    #[case::f32_trsm(strsm)]
    #[case::f64_trsm(dtrsm)]
    #[case::c32_trsm(ctrsm)]
    #[case::c64_trsm(ztrsm)]
    fn right_upper_solve<N: Number + num_core::NumCast>(#[case] trsm_fn: TrsmFn<N>) {
        let a = upper_3x3::<N>();
        let mut b = convert(&FortranArray::new(&[1., 10., 31.], &[1, 3]));

        trsm_fn(
            Side::Right,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            1,
            3,
            scalar(1.0),
            &a,
            3,
            &mut b,
            1,
        )
        .unwrap();

        assert_eq!(b, convert(&FortranArray::new(&[1., 2., 3.], &[1, 3])));
    }

    /// `alpha` scales the right-hand side: solving `A*X = 2*B` doubles `X`.
    #[rstest]
    #[case::f32_trsm(strsm)]
    #[case::f64_trsm(dtrsm)]
    #[case::c32_trsm(ctrsm)]
    #[case::c64_trsm(ztrsm)]
    fn left_upper_solve_with_alpha<N: Number + num_core::NumCast>(#[case] trsm_fn: TrsmFn<N>) {
        let a = upper_3x3::<N>();
        let mut b = convert(&FortranArray::new(&[14., 23., 18.], &[3, 1]));

        trsm_fn(
            Side::Left,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            1,
            scalar(2.0),
            &a,
            3,
            &mut b,
            3,
        )
        .unwrap();

        // A*X = 2*[14,23,18] => X = 2*[1,2,3].
        assert_eq!(b, convert(&FortranArray::new(&[2., 4., 6.], &[3, 1])));
    }

    /// A genuinely complex unit-triangular matrix separates `Aᴴ` from `Aᵀ`
    /// with clean arithmetic: the unit diagonal means no division, and the sole
    /// off-diagonal `A(1,2) = 2+3i` is conjugated only on the `ᴴ` path. The
    /// stored diagonal `(9,9)` proves it is ignored.
    fn complex_unit_upper_2x2() -> FortranArray<Complex<f32>> {
        FortranArray::new(
            &[
                Complex::new(9., 9.),
                Complex::new(0., 0.),
                Complex::new(2., 3.),
                Complex::new(9., 9.),
            ],
            &[2, 2],
        )
    }

    #[test]
    fn left_complex_conjugate_transpose_differs_from_transpose() {
        let a = complex_unit_upper_2x2();
        let one = Complex::new(1.0_f32, 0.);

        // Aᵀ X = B, unit diagonal: X = [1, -2-2i].
        let mut b_t = FortranArray::new(&[Complex::new(1., 0.), Complex::new(0., 1.)], &[2, 1]);
        ctrsm(
            Side::Left,
            Uplo::Upper,
            Trans::Transpose,
            Diag::Unit,
            2,
            1,
            one,
            &a,
            2,
            &mut b_t,
            2,
        )
        .unwrap();
        assert_eq!(
            b_t,
            FortranArray::new(&[Complex::new(1., 0.), Complex::new(-2., -2.)], &[2, 1]),
            "plain transpose",
        );

        // Aᴴ X = B, unit diagonal: X = [1, -2+4i].
        let mut b_c = FortranArray::new(&[Complex::new(1., 0.), Complex::new(0., 1.)], &[2, 1]);
        ctrsm(
            Side::Left,
            Uplo::Upper,
            Trans::ConjugateTranspose,
            Diag::Unit,
            2,
            1,
            one,
            &a,
            2,
            &mut b_c,
            2,
        )
        .unwrap();
        assert_eq!(
            b_c,
            FortranArray::new(&[Complex::new(1., 0.), Complex::new(-2., 4.)], &[2, 1]),
            "conjugate transpose",
        );

        assert_ne!(b_t, b_c);
    }

    /// `alpha = 0` clears `B` (documented quick path; `A` not referenced).
    #[test]
    fn alpha_zero_clears_b() {
        let a = upper_3x3::<f64>();
        let mut b = FortranArray::new(&[7., 8., 9.], &[3, 1]);

        dtrsm(
            Side::Left,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            1,
            0.0,
            &a,
            3,
            &mut b,
            3,
        )
        .unwrap();

        assert_eq!(b, FortranArray::new(&[0., 0., 0.], &[3, 1]));
    }

    // --- Argument validation --------------------------------------------------

    fn valid_call(side: Side, m: i32, n: i32, lda: i32, ldb: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[1.0_f32; 64], &[8, 8]);
        let mut b = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        strsm(
            side,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            m,
            n,
            1.0,
            &a,
            lda,
            &mut b,
            ldb,
        )
    }

    #[test]
    fn negative_m_is_rejected_at_position_5() {
        assert_eq!(valid_call(Side::Left, -1, 3, 8, 8).unwrap_err().info(), -5);
    }

    #[test]
    fn negative_n_is_rejected_at_position_6() {
        assert_eq!(valid_call(Side::Left, 3, -1, 8, 8).unwrap_err().info(), -6);
    }

    #[test]
    fn small_lda_is_rejected_at_position_9() {
        // Side = Left so nrowa = m = 4; LDA = 3 is too small.
        assert_eq!(valid_call(Side::Left, 4, 3, 3, 8).unwrap_err().info(), -9);
    }

    #[test]
    fn small_ldb_is_rejected_at_position_11() {
        // LDB must be at least max(1, M); M = 4 here, so LDB = 3 is too small.
        assert_eq!(valid_call(Side::Left, 4, 3, 8, 3).unwrap_err().info(), -11);
    }
}
