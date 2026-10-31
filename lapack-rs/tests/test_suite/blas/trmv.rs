#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::trmv::*;
    use lapack_rs::options::{Diag, Trans, Uplo};
    use num_core::complex::Complex;

    type TrmvFn<N> = fn(
        Uplo,
        Trans,
        Diag,
        i32,
        &FortranArray<N>,
        i32,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    /// Upper triangular `[[1,2,3],[0,4,5],[0,0,6]]`, column-major (the strict
    /// lower part is stored as zero but never referenced).
    fn upper_3x3<N: Number + num_core::NumCast>() -> FortranArray<N> {
        convert(&FortranArray::new(
            &[1., 0., 0., 2., 4., 0., 3., 5., 6.],
            &[3, 3],
        ))
    }

    /// Lower triangular `[[1,0,0],[2,4,0],[3,5,6]]`, column-major.
    fn lower_3x3<N: Number + num_core::NumCast>() -> FortranArray<N> {
        convert(&FortranArray::new(
            &[1., 2., 3., 0., 4., 5., 0., 0., 6.],
            &[3, 3],
        ))
    }

    /// `x := A*x` with the upper matrix and `x = [1,2,3]`.
    #[rstest]
    #[case::f32_trmv(strmv)]
    #[case::f64_trmv(dtrmv)]
    #[case::c32_trmv(ctrmv)]
    #[case::c64_trmv(ztrmv)]
    fn upper_no_transpose<N: Number + num_core::NumCast>(#[case] trmv_fn: TrmvFn<N>) {
        let a = upper_3x3::<N>();
        let mut x = convert(&FortranArray::new(&[1., 2., 3.], &[3]));

        trmv_fn(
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

        assert_eq!(x, convert(&FortranArray::new(&[14., 23., 18.], &[3])));
    }

    /// `x := Aᵀ*x` with the upper matrix and `x = [1,2,3]`.
    #[rstest]
    #[case::f32_trmv(strmv)]
    #[case::f64_trmv(dtrmv)]
    #[case::c32_trmv(ctrmv)]
    #[case::c64_trmv(ztrmv)]
    fn upper_transpose<N: Number + num_core::NumCast>(#[case] trmv_fn: TrmvFn<N>) {
        let a = upper_3x3::<N>();
        let mut x = convert(&FortranArray::new(&[1., 2., 3.], &[3]));

        trmv_fn(
            Uplo::Upper,
            Trans::Transpose,
            Diag::NonUnit,
            3,
            &a,
            3,
            &mut x,
            1,
        )
        .unwrap();

        assert_eq!(x, convert(&FortranArray::new(&[1., 10., 31.], &[3])));
    }

    /// `x := L*x` with the lower matrix and `x = [1,2,3]`.
    #[rstest]
    #[case::f32_trmv(strmv)]
    #[case::f64_trmv(dtrmv)]
    #[case::c32_trmv(ctrmv)]
    #[case::c64_trmv(ztrmv)]
    fn lower_no_transpose<N: Number + num_core::NumCast>(#[case] trmv_fn: TrmvFn<N>) {
        let a = lower_3x3::<N>();
        let mut x = convert(&FortranArray::new(&[1., 2., 3.], &[3]));

        trmv_fn(
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            &a,
            3,
            &mut x,
            1,
        )
        .unwrap();

        assert_eq!(x, convert(&FortranArray::new(&[1., 10., 31.], &[3])));
    }

    /// With a unit diagonal the stored diagonal is ignored and treated as 1.
    #[rstest]
    #[case::f32_trmv(strmv)]
    #[case::f64_trmv(dtrmv)]
    #[case::c32_trmv(ctrmv)]
    #[case::c64_trmv(ztrmv)]
    fn upper_unit_diagonal<N: Number + num_core::NumCast>(#[case] trmv_fn: TrmvFn<N>) {
        let a = upper_3x3::<N>();
        let mut x = convert(&FortranArray::new(&[1., 2., 3.], &[3]));

        trmv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::Unit,
            3,
            &a,
            3,
            &mut x,
            1,
        )
        .unwrap();

        // Diagonal forced to 1: [1*1 + 2*2 + 3*3, 1*2 + 5*3, 1*3] = [14, 17, 3].
        assert_eq!(x, convert(&FortranArray::new(&[14., 17., 3.], &[3])));
    }

    /// A negative increment traverses `x` backwards; the result is the same as
    /// the forward sweep, so this checks the descending index bookkeeping.
    #[rstest]
    #[case::f32_trmv(strmv)]
    #[case::f64_trmv(dtrmv)]
    #[case::c32_trmv(ctrmv)]
    #[case::c64_trmv(ztrmv)]
    fn upper_no_transpose_negative_stride<N: Number + num_core::NumCast>(
        #[case] trmv_fn: TrmvFn<N>,
    ) {
        let a = upper_3x3::<N>();
        // x laid out reversed; with incx = -1 it is read as [1,2,3].
        let mut x = convert(&FortranArray::new(&[3., 2., 1.], &[3]));

        trmv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            &a,
            3,
            &mut x,
            -1,
        )
        .unwrap();

        // A*[1,2,3] = [14,23,18], written back reversed.
        assert_eq!(x, convert(&FortranArray::new(&[18., 23., 14.], &[3])));
    }

    /// A genuinely complex upper matrix separates `Aᴴ` from `Aᵀ`.
    /// `[[1+i, 2-i],[0, 3+2i]]`, column-major; `x = [1, i]`.
    fn complex_upper_2x2() -> FortranArray<Complex<f32>> {
        FortranArray::new(
            &[
                Complex::new(1., 1.),
                Complex::new(0., 0.),
                Complex::new(2., -1.),
                Complex::new(3., 2.),
            ],
            &[2, 2],
        )
    }

    #[test]
    fn complex_conjugate_transpose_differs_from_transpose() {
        let a = complex_upper_2x2();

        let mut x_t = FortranArray::new(&[Complex::new(1., 0.), Complex::new(0., 1.)], &[2]);
        ctrmv(
            Uplo::Upper,
            Trans::Transpose,
            Diag::NonUnit,
            2,
            &a,
            2,
            &mut x_t,
            1,
        )
        .unwrap();
        assert_eq!(
            x_t,
            FortranArray::new(&[Complex::new(1., 1.), Complex::new(0., 2.)], &[2]),
            "plain transpose",
        );

        let mut x_c = FortranArray::new(&[Complex::new(1., 0.), Complex::new(0., 1.)], &[2]);
        ctrmv(
            Uplo::Upper,
            Trans::ConjugateTranspose,
            Diag::NonUnit,
            2,
            &a,
            2,
            &mut x_c,
            1,
        )
        .unwrap();
        assert_eq!(
            x_c,
            FortranArray::new(&[Complex::new(1., -1.), Complex::new(4., 4.)], &[2]),
            "conjugate transpose",
        );

        assert_ne!(x_t, x_c);
    }

    // --- Argument validation --------------------------------------------------

    fn valid_call(n: i32, lda: i32, incx: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let mut x = FortranArray::new(&[0.0_f32; 32], &[32]);
        strmv(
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
    fn negative_n_is_rejected_at_position_4() {
        assert_eq!(valid_call(-1, 8, 1).unwrap_err().info(), -4);
    }

    #[test]
    fn small_lda_is_rejected_at_position_6() {
        // LDA must be at least max(1, N); N = 8 here, so LDA = 4 is too small.
        assert_eq!(valid_call(8, 4, 1).unwrap_err().info(), -6);
    }

    #[test]
    fn zero_incx_is_rejected_at_position_8() {
        assert_eq!(valid_call(4, 8, 0).unwrap_err().info(), -8);
    }
}
