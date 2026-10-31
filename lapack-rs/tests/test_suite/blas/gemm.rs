#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::gemm::*;
    use lapack_rs::options::Trans;
    use num_core::complex::Complex;

    type GemmFn<N> = fn(
        Trans,
        Trans,
        i32,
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

    fn scalar<N: Number + num_core::NumCast>(v: f64) -> N {
        num_core::cast(v).expect("scalar conversion failed")
    }

    /// The 3x3 matrix `[[1,2,3],[4,5,6],[7,8,9]]`, column-major.
    fn matrix_3x3<N: Number + num_core::NumCast>() -> FortranArray<N> {
        convert(&FortranArray::new(
            &[1., 4., 7., 2., 5., 8., 3., 6., 9.],
            &[3, 3],
        ))
    }

    /// The 3x3 identity, column-major.
    fn identity_3x3<N: Number + num_core::NumCast>() -> FortranArray<N> {
        convert(&FortranArray::new(
            &[1., 0., 0., 0., 1., 0., 0., 0., 1.],
            &[3, 3],
        ))
    }

    /// `C := A * I = A`, the cleanest check of the N/N accumulation path.
    #[rstest]
    #[case::f32_gemm(sgemm)]
    #[case::f64_gemm(dgemm)]
    #[case::c32_gemm(cgemm)]
    #[case::c64_gemm(zgemm)]
    fn a_times_identity<N: Number + num_core::NumCast>(#[case] gemm_fn: GemmFn<N>) {
        let a = matrix_3x3::<N>();
        let id = identity_3x3::<N>();
        let mut c = convert(&FortranArray::new(&[0.; 9], &[3, 3]));

        gemm_fn(
            Trans::NoTranspose,
            Trans::NoTranspose,
            3,
            3,
            3,
            scalar(1.0),
            &a,
            3,
            &id,
            3,
            scalar(0.0),
            &mut c,
            3,
        )
        .unwrap();

        assert_eq!(c, matrix_3x3::<N>());
    }

    /// `C := Aᵀ * I = Aᵀ`, exercising the transposed-A dot-product path.
    #[rstest]
    #[case::f32_gemm(sgemm)]
    #[case::f64_gemm(dgemm)]
    #[case::c32_gemm(cgemm)]
    #[case::c64_gemm(zgemm)]
    fn a_transpose_times_identity<N: Number + num_core::NumCast>(#[case] gemm_fn: GemmFn<N>) {
        let a = matrix_3x3::<N>();
        let id = identity_3x3::<N>();
        let mut c = convert(&FortranArray::new(&[0.; 9], &[3, 3]));

        gemm_fn(
            Trans::Transpose,
            Trans::NoTranspose,
            3,
            3,
            3,
            scalar(1.0),
            &a,
            3,
            &id,
            3,
            scalar(0.0),
            &mut c,
            3,
        )
        .unwrap();

        // Aᵀ, column-major.
        assert_eq!(
            c,
            convert(&FortranArray::new(
                &[1., 2., 3., 4., 5., 6., 7., 8., 9.],
                &[3, 3]
            ))
        );
    }

    /// `alpha` and `beta` blend: `2*(A*I) + 1*C0`.
    #[rstest]
    #[case::f32_gemm(sgemm)]
    #[case::f64_gemm(dgemm)]
    #[case::c32_gemm(cgemm)]
    #[case::c64_gemm(zgemm)]
    fn alpha_beta_blend<N: Number + num_core::NumCast>(#[case] gemm_fn: GemmFn<N>) {
        let a = matrix_3x3::<N>();
        let id = identity_3x3::<N>();
        let mut c = convert(&FortranArray::new(&[1.; 9], &[3, 3]));

        gemm_fn(
            Trans::NoTranspose,
            Trans::NoTranspose,
            3,
            3,
            3,
            scalar(2.0),
            &a,
            3,
            &id,
            3,
            scalar(1.0),
            &mut c,
            3,
        )
        .unwrap();

        // 2*[1..9] + 1
        assert_eq!(
            c,
            convert(&FortranArray::new(
                &[3., 9., 15., 5., 11., 17., 7., 13., 19.],
                &[3, 3]
            ))
        );
    }

    /// A genuinely complex 2x2 matrix, to separate `Aᴴ` from `Aᵀ`.
    /// Columns `[1+i, 3+2i]`, `[2-i, -1+i]`.
    fn complex_2x2() -> FortranArray<Complex<f32>> {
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

    fn complex_identity() -> FortranArray<Complex<f32>> {
        FortranArray::new(
            &[
                Complex::new(1., 0.),
                Complex::new(0., 0.),
                Complex::new(0., 0.),
                Complex::new(1., 0.),
            ],
            &[2, 2],
        )
    }

    #[test]
    fn complex_conjugate_transpose_differs_from_transpose() {
        let a = complex_2x2();
        let id = complex_identity();

        // Aᵀ * I = Aᵀ (column-major: A(1,1), A(1,2), A(2,1), A(2,2)).
        let mut c_t = FortranArray::new(&[Complex::new(0., 0.); 4], &[2, 2]);
        cgemm(
            Trans::Transpose,
            Trans::NoTranspose,
            2,
            2,
            2,
            Complex::new(1., 0.),
            &a,
            2,
            &id,
            2,
            Complex::new(0., 0.),
            &mut c_t,
            2,
        )
        .unwrap();
        assert_eq!(
            c_t,
            FortranArray::new(
                &[
                    Complex::new(1., 1.),
                    Complex::new(2., -1.),
                    Complex::new(3., 2.),
                    Complex::new(-1., 1.)
                ],
                &[2, 2],
            ),
            "plain transpose",
        );

        // Aᴴ * I = Aᴴ = conj(Aᵀ).
        let mut c_h = FortranArray::new(&[Complex::new(0., 0.); 4], &[2, 2]);
        cgemm(
            Trans::ConjugateTranspose,
            Trans::NoTranspose,
            2,
            2,
            2,
            Complex::new(1., 0.),
            &a,
            2,
            &id,
            2,
            Complex::new(0., 0.),
            &mut c_h,
            2,
        )
        .unwrap();
        assert_eq!(
            c_h,
            FortranArray::new(
                &[
                    Complex::new(1., -1.),
                    Complex::new(2., 1.),
                    Complex::new(3., -2.),
                    Complex::new(-1., -1.)
                ],
                &[2, 2],
            ),
            "conjugate transpose",
        );

        assert_ne!(c_t, c_h);
    }

    /// `alpha = 0`, `beta = 0` yields the zero matrix regardless of `A`/`B`
    /// (the documented NaN/Inf-inhibiting quick path).
    #[test]
    fn alpha_zero_beta_zero_clears_c() {
        let a = matrix_3x3::<f64>();
        let id = identity_3x3::<f64>();
        let mut c = FortranArray::new(&[9.; 9], &[3, 3]);

        dgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            3,
            3,
            3,
            0.0,
            &a,
            3,
            &id,
            3,
            0.0,
            &mut c,
            3,
        )
        .unwrap();

        assert_eq!(c, FortranArray::new(&[0.; 9], &[3, 3]));
    }

    // --- Argument validation --------------------------------------------------
    //
    // Reported through `Err` with the position matching the reference's
    // argument numbering. TRANSA/TRANSB are arguments 1 and 2 in the reference
    // but cannot be invalid here, so they have no corresponding cases. Not
    // exercised by the parity tests, which only pass valid arguments.

    fn valid_call(
        transa: Trans,
        transb: Trans,
        m: i32,
        n: i32,
        k: i32,
        lda: i32,
        ldb: i32,
        ldc: i32,
    ) -> lapack_rs::error::Result<()> {
        // Generously sized dummies; validation returns before any element is
        // referenced, so exact shapes relative to m/n/k do not matter here.
        let a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let b = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let mut c = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        sgemm(
            transa, transb, m, n, k, 1.0, &a, lda, &b, ldb, 1.0, &mut c, ldc,
        )
    }

    #[test]
    fn negative_m_is_rejected_at_position_3() {
        let e = valid_call(Trans::NoTranspose, Trans::NoTranspose, -1, 3, 2, 8, 8, 8);
        assert_eq!(e.unwrap_err().info(), -3);
    }

    #[test]
    fn negative_n_is_rejected_at_position_4() {
        let e = valid_call(Trans::NoTranspose, Trans::NoTranspose, 3, -1, 2, 8, 8, 8);
        assert_eq!(e.unwrap_err().info(), -4);
    }

    #[test]
    fn negative_k_is_rejected_at_position_5() {
        let e = valid_call(Trans::NoTranspose, Trans::NoTranspose, 3, 3, -1, 8, 8, 8);
        assert_eq!(e.unwrap_err().info(), -5);
    }

    #[test]
    fn small_lda_is_rejected_at_position_8() {
        // TRANSA = 'N' so nrowa = m = 4; LDA = 3 is too small.
        let e = valid_call(Trans::NoTranspose, Trans::NoTranspose, 4, 3, 2, 3, 8, 8);
        assert_eq!(e.unwrap_err().info(), -8);
    }

    #[test]
    fn small_ldb_is_rejected_at_position_10() {
        // TRANSB = 'N' so nrowb = k = 4; LDB = 3 is too small.
        let e = valid_call(Trans::NoTranspose, Trans::NoTranspose, 2, 3, 4, 8, 3, 8);
        assert_eq!(e.unwrap_err().info(), -10);
    }

    #[test]
    fn small_ldc_is_rejected_at_position_13() {
        // nrowc = m = 4; LDC = 3 is too small.
        let e = valid_call(Trans::NoTranspose, Trans::NoTranspose, 4, 3, 2, 8, 8, 3);
        assert_eq!(e.unwrap_err().info(), -13);
    }
}
