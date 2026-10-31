#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::gemv::*;
    use lapack_rs::options::Trans;
    use num_core::complex::Complex;

    type GemvFn<N> = fn(
        Trans,
        i32,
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

    /// Builds a scalar of the test's element type from an `f64`.
    fn scalar<N: Number + num_core::NumCast>(v: f64) -> N {
        num_core::cast(v).expect("scalar conversion failed")
    }

    /// The 3x3 matrix
    /// ```text
    /// 1 2 3
    /// 4 5 6
    /// 7 8 9
    /// ```
    /// stored column-major, as real values convertible to any element type.
    fn matrix_3x3<N: Number + num_core::NumCast>() -> FortranArray<N> {
        convert(&FortranArray::new(
            &[1., 4., 7., 2., 5., 8., 3., 6., 9.],
            &[3, 3],
        ))
    }

    /// `y := A*x` with `x = [1,1,1]`, `alpha = 1`, `beta = 0`. The column sums
    /// of the rows: `[1+2+3, 4+5+6, 7+8+9]`.
    #[rstest]
    #[case::f32_gemv(sgemv)]
    #[case::f64_gemv(dgemv)]
    #[case::c32_gemv(cgemv)]
    #[case::c64_gemv(zgemv)]
    fn no_transpose<N: Number + num_core::NumCast>(#[case] gemv_fn: GemvFn<N>) {
        let a = matrix_3x3::<N>();
        let x = convert(&FortranArray::new(&[1., 1., 1.], &[3]));
        let mut y = convert(&FortranArray::new(&[0., 0., 0.], &[3]));

        gemv_fn(
            Trans::NoTranspose,
            3,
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

        assert_eq!(y, convert(&FortranArray::new(&[6., 15., 24.], &[3])));
    }

    /// `alpha` scales and `beta` blends the prior `y`: with `alpha = 2`,
    /// `beta = 1`, `y0 = [1,1,1]` the result is `2*A*x + y0`.
    #[rstest]
    #[case::f32_gemv(sgemv)]
    #[case::f64_gemv(dgemv)]
    #[case::c32_gemv(cgemv)]
    #[case::c64_gemv(zgemv)]
    fn no_transpose_alpha_beta<N: Number + num_core::NumCast>(#[case] gemv_fn: GemvFn<N>) {
        let a = matrix_3x3::<N>();
        let x = convert(&FortranArray::new(&[1., 1., 1.], &[3]));
        let mut y = convert(&FortranArray::new(&[1., 1., 1.], &[3]));

        gemv_fn(
            Trans::NoTranspose,
            3,
            3,
            scalar(2.0),
            &a,
            3,
            &x,
            1,
            scalar(1.0),
            &mut y,
            1,
        )
        .unwrap();

        // 2*[6,15,24] + [1,1,1]
        assert_eq!(y, convert(&FortranArray::new(&[13., 31., 49.], &[3])));
    }

    /// `y := Aᵀ*x` with `x = [1,1,1]`: the column sums `[1+4+7, 2+5+8, 3+6+9]`.
    #[rstest]
    #[case::f32_gemv(sgemv)]
    #[case::f64_gemv(dgemv)]
    #[case::c32_gemv(cgemv)]
    #[case::c64_gemv(zgemv)]
    fn transpose<N: Number + num_core::NumCast>(#[case] gemv_fn: GemvFn<N>) {
        let a = matrix_3x3::<N>();
        let x = convert(&FortranArray::new(&[1., 1., 1.], &[3]));
        let mut y = convert(&FortranArray::new(&[0., 0., 0.], &[3]));

        gemv_fn(
            Trans::Transpose,
            3,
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

        assert_eq!(y, convert(&FortranArray::new(&[12., 15., 18.], &[3])));
    }

    /// A negative `incx` traverses `x` backwards. With a symmetric-under-reversal
    /// `x = [1,1,1]` the result matches the forward sweep, but the index
    /// bookkeeping still runs the descending path.
    #[rstest]
    #[case::f32_gemv(sgemv)]
    #[case::f64_gemv(dgemv)]
    #[case::c32_gemv(cgemv)]
    #[case::c64_gemv(zgemv)]
    fn no_transpose_negative_increments<N: Number + num_core::NumCast>(#[case] gemv_fn: GemvFn<N>) {
        let a = matrix_3x3::<N>();
        let x = convert(&FortranArray::new(&[3., 2., 1.], &[3]));
        let mut y = convert(&FortranArray::new(&[0., 0., 0.], &[3]));

        // x walked backwards is [1,2,3]; y walked backwards writes [.., .., ..]
        // in reverse, giving the same values as a forward A*[1,2,3].
        gemv_fn(
            Trans::NoTranspose,
            3,
            3,
            scalar(1.0),
            &a,
            3,
            &x,
            -1,
            scalar(0.0),
            &mut y,
            -1,
        )
        .unwrap();

        // Forward A*[1,2,3] = [1+4+9, 4+10+18, 7+16+27] = [14, 32, 50], written
        // into y in reverse order.
        assert_eq!(y, convert(&FortranArray::new(&[50., 32., 14.], &[3])));
    }

    /// A genuinely complex matrix, used to separate `Trans::ConjugateTranspose`
    /// from `Trans::Transpose`. With real-valued complex entries the two agree,
    /// so only non-zero imaginary parts can tell them apart.
    fn complex_2x2() -> FortranArray<Complex<f32>> {
        // Columns: [1+i, 3+2i], [2-i, -1+i].
        FortranArray::new(
            &[
                Complex::new(1., 1.),
                Complex::new(3., 2.),
                Complex::new(2., -1.),
                Complex::new(-1., 1.),
            ],
            &[2, 2],
        )
    }

    fn complex_x() -> FortranArray<Complex<f32>> {
        FortranArray::new(&[Complex::new(1., 0.), Complex::new(0., 1.)], &[2])
    }

    #[test]
    fn complex_conjugate_transpose_differs_from_transpose() {
        let a = complex_2x2();

        let mut y_t = FortranArray::new(&[Complex::new(0., 0.); 2], &[2]);
        cgemv(
            Trans::Transpose,
            2,
            2,
            Complex::new(1., 0.),
            &a,
            2,
            &complex_x(),
            1,
            Complex::new(0., 0.),
            &mut y_t,
            1,
        )
        .unwrap();
        assert_eq!(
            y_t,
            FortranArray::new(&[Complex::new(-1., 4.), Complex::new(1., -2.)], &[2]),
            "plain transpose",
        );

        let mut y_c = FortranArray::new(&[Complex::new(0., 0.); 2], &[2]);
        cgemv(
            Trans::ConjugateTranspose,
            2,
            2,
            Complex::new(1., 0.),
            &a,
            2,
            &complex_x(),
            1,
            Complex::new(0., 0.),
            &mut y_c,
            1,
        )
        .unwrap();
        assert_eq!(
            y_c,
            FortranArray::new(&[Complex::new(3., 2.), Complex::new(3., 0.)], &[2]),
            "conjugate transpose",
        );

        // The whole point: for a complex matrix these must not coincide.
        assert_ne!(y_t, y_c);
    }

    /// `beta = 1` with `alpha = 0` is the documented no-op quick return: `y` is
    /// left exactly as it was, with no reference to `A` or `x`.
    #[test]
    fn alpha_zero_beta_one_is_a_no_op() {
        let a = matrix_3x3::<f64>();
        let x = FortranArray::new(&[1., 2., 3.], &[3]);
        let mut y = FortranArray::new(&[7., 8., 9.], &[3]);

        dgemv(Trans::NoTranspose, 3, 3, 0.0, &a, 3, &x, 1, 1.0, &mut y, 1).unwrap();

        assert_eq!(y, FortranArray::new(&[7., 8., 9.], &[3]));
    }

    // --- Argument validation --------------------------------------------------
    //
    // The reference reports these through XERBLA / INFO; here they are `Err`
    // with the position matching the reference's argument numbering. TRANS is
    // argument 1 in the reference but cannot be invalid here, so it has no
    // corresponding case. This deviation is not exercised by the parity tests,
    // which only ever pass valid arguments.

    fn valid_call(m: i32, n: i32, lda: i32, incx: i32, incy: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[0.0_f32; 16], &[4, 4]);
        let x = FortranArray::new(&[0.0_f32; 8], &[8]);
        let mut y = FortranArray::new(&[0.0_f32; 8], &[8]);
        sgemv(
            Trans::NoTranspose,
            m,
            n,
            1.0,
            &a,
            lda,
            &x,
            incx,
            1.0,
            &mut y,
            incy,
        )
    }

    #[test]
    fn negative_m_is_rejected_at_position_2() {
        assert_eq!(valid_call(-1, 3, 4, 1, 1).unwrap_err().info(), -2);
    }

    #[test]
    fn negative_n_is_rejected_at_position_3() {
        assert_eq!(valid_call(3, -1, 4, 1, 1).unwrap_err().info(), -3);
    }

    #[test]
    fn small_lda_is_rejected_at_position_6() {
        // LDA must be at least max(1, M); M = 4 here, so LDA = 3 is too small.
        assert_eq!(valid_call(4, 3, 3, 1, 1).unwrap_err().info(), -6);
    }

    #[test]
    fn zero_incx_is_rejected_at_position_8() {
        assert_eq!(valid_call(3, 3, 4, 0, 1).unwrap_err().info(), -8);
    }

    #[test]
    fn zero_incy_is_rejected_at_position_11() {
        assert_eq!(valid_call(3, 3, 4, 1, 0).unwrap_err().info(), -11);
    }
}
