#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::tbmv::*;
    use lapack_rs::options::{Diag, Trans, Uplo};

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
    fn upper_banded_matrix<I: Indexable, J: Indexable, K: Indexable>(
        n: I,
        k: J,
        lda: K,
    ) -> FortranArray<f32> {
        let n = n.to_usize();
        let k = k.to_usize();
        let lda = lda.to_usize();
        let mut a = FortranArray::new(&vec![0.; lda * n], &[lda, n]);
        for j in 0..n {
            for i in j.saturating_sub(k)..=j {
                a[(k + 1 - (j - i), j + 1)] = (i + 1 + j * n) as f32;
            }
        }
        a
    }

    #[allow(clippy::cast_precision_loss)]
    fn lower_banded_matrix<I: Indexable, J: Indexable, K: Indexable>(
        n: I,
        k: J,
        lda: K,
    ) -> FortranArray<f32> {
        let n = n.to_usize();
        let k = k.to_usize();
        let lda = lda.to_usize();
        let mut a = FortranArray::new(&vec![0.; lda * n], &[lda, n]);
        for j in 0..n {
            for i in j..=(j + k).min(n - 1) {
                a[(1 + i - j, j + 1)] = (i + 1 + j * n) as f32;
            }
        }
        a
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_upper_triangular_n<N: Number + num_core::NumCast>(#[case] tbmv_fn: TbmvFn<N>) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[46., 118., 226., 196., 125.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_upper_triangular_n_negative_stride<N: Number + num_core::NumCast>(
        #[case] tbmv_fn: TbmvFn<N>,
    ) {
        let x = vec![1., 2., 3., 4., 5.]
            .into_iter()
            .rev()
            .collect::<Vec<_>>();
        let mut x = convert(&FortranArray::new(&x, &[5]));
        let expected = convert(&FortranArray::new(&[125., 196., 226., 118., 46.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            -1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_n<N: Number + num_core::NumCast>(#[case] tbmv_fn: TbmvFn<N>) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[1., 16., 58., 136., 250.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_n_negative_stride<N: Number + num_core::NumCast>(
        #[case] tbmv_fn: TbmvFn<N>,
    ) {
        let x = vec![1., 2., 3., 4., 5.]
            .into_iter()
            .rev()
            .collect::<Vec<_>>();
        let mut x = convert(&FortranArray::new(&x, &[5]));
        let expected = convert(&FortranArray::new(&[250., 136., 58., 16., 1.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            -1,
        );

        assert_eq!(x, expected);
    }

    /// Zeros in `x` must not disturb the index bookkeeping on the
    /// non-unit-increment path. Ground truth from reference BLAS STBMV:
    /// x=[5,0,3,0,1], 'L','N','N', n=5, k=2, lda=3, incx=-1 => [170,42,42,2,1].
    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_n_negative_stride_with_zeros<N: Number + num_core::NumCast>(
        #[case] tbmv_fn: TbmvFn<N>,
    ) {
        let mut x = convert(&FortranArray::new(&[5., 0., 3., 0., 1.], &[5]));
        let expected = convert(&FortranArray::new(&[170., 42., 42., 2., 1.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            -1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_upper_triangular_t<N: Number + num_core::NumCast>(#[case] tbmv_fn: TbmvFn<N>) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[1., 20., 74., 164., 290.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Upper,
            Trans::Transpose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_upper_triangular_t_negative_stride<N: Number + num_core::NumCast>(
        #[case] tbmv_fn: TbmvFn<N>,
    ) {
        let x = vec![1., 2., 3., 4., 5.]
            .into_iter()
            .rev()
            .collect::<Vec<_>>();
        let mut x = convert(&FortranArray::new(&x, &[5]));
        let expected = convert(&FortranArray::new(&[290., 164., 74., 20., 1.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Upper,
            Trans::Transpose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            -1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_t<N: Number + num_core::NumCast>(#[case] tbmv_fn: TbmvFn<N>) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[14., 74., 170., 176., 125.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Lower,
            Trans::Transpose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_t_negative_stride<N: Number + num_core::NumCast>(
        #[case] tbmv_fn: TbmvFn<N>,
    ) {
        let x = vec![1., 2., 3., 4., 5.]
            .into_iter()
            .rev()
            .collect::<Vec<_>>();
        let mut x = convert(&FortranArray::new(&x, &[5]));
        let expected = convert(&FortranArray::new(&[125., 176., 170., 74., 14.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Lower,
            Trans::Transpose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            -1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_unit_upper_triangular<N: Number + num_core::NumCast>(#[case] tbmv_fn: TbmvFn<N>) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[46., 106., 190., 124., 5.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::Unit,
            5,
            2,
            &a,
            3,
            &mut x,
            1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_unit_lower_triangular<N: Number + num_core::NumCast>(#[case] tbmv_fn: TbmvFn<N>) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[1., 4., 22., 64., 130.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::Unit,
            5,
            2,
            &a,
            3,
            &mut x,
            1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_non_unit_stride<N: Number + num_core::NumCast>(#[case] tbmv_fn: TbmvFn<N>) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[46., 118., 226., 196., 125.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            1,
        );

        assert_eq!(x, expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_zero_elements<N: Number + num_core::NumCast>(#[case] tbmv_fn: TbmvFn<N>) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[0., 0., 0., 0., 0.], &[5]));

        let a = convert(&FortranArray::new(&[0.; 15], &[3, 5]));
        let _ = tbmv_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            5,
            2,
            &a,
            3,
            &mut x,
            -1,
        );

        assert_eq!(x, expected);
    }

    /// A genuinely complex band matrix, used to separate `TRANS='C'`
    /// (conjugate transpose) from `TRANS='T'` (plain transpose).
    ///
    /// The other tests in this file build `A` with `convert`, which produces
    /// complex values with a zero imaginary part -- and for those, conjugation
    /// is a no-op, so `'C'` and `'T'` agree no matter what the implementation
    /// does. Only a matrix with non-zero imaginary parts can tell them apart.
    #[allow(clippy::cast_precision_loss)]
    fn complex_upper_band() -> FortranArray<num_core::complex::Complex<f32>> {
        let mut a = FortranArray::new(&[num_core::complex::Complex::new(0., 0.); 12], &[3, 4]);
        for j in 1..=4_i32 {
            for i in 1.max(j - 2)..=j {
                a[(3 - (j - i), j)] =
                    num_core::complex::Complex::new((i + j) as f32, (i - 2 * j) as f32);
            }
        }
        a
    }

    fn complex_x() -> FortranArray<num_core::complex::Complex<f32>> {
        FortranArray::new(
            &[
                num_core::complex::Complex::new(1., 2.),
                num_core::complex::Complex::new(0., 0.),
                num_core::complex::Complex::new(-1., 0.5),
                num_core::complex::Complex::new(2., -1.),
            ],
            &[4],
        )
    }

    /// Ground truth from reference BLAS CTBMV, 'U','C','N', n=4, k=2, lda=3.
    #[test]
    fn test_complex_conjugate_transpose_differs_from_transpose() {
        let a = complex_upper_band();

        let mut x_c = complex_x();
        ctbmv(
            Uplo::Upper,
            Trans::ConjugateTranspose,
            Diag::NonUnit,
            4,
            2,
            &a,
            3,
            &mut x_c,
            1,
        )
        .unwrap();
        let expected_c = FortranArray::new(
            &[
                num_core::complex::Complex::new(0., 5.),
                num_core::complex::Complex::new(-3., 9.),
                num_core::complex::Complex::new(-13.5, 13.),
                num_core::complex::Complex::new(10.5, -1.5),
            ],
            &[4],
        );
        assert_eq!(x_c, expected_c, "conjugate transpose");

        let mut x_t = complex_x();
        ctbmv(
            Uplo::Upper,
            Trans::Transpose,
            Diag::NonUnit,
            4,
            2,
            &a,
            3,
            &mut x_t,
            1,
        )
        .unwrap();
        let expected_t = FortranArray::new(
            &[
                num_core::complex::Complex::new(4., 3.),
                num_core::complex::Complex::new(9., 3.),
                num_core::complex::Complex::new(9.5, 9.),
                num_core::complex::Complex::new(7.5, -7.5),
            ],
            &[4],
        );
        assert_eq!(x_t, expected_t, "plain transpose");

        // The whole point: for a complex matrix these must not coincide.
        assert_ne!(expected_c, expected_t);
    }
}
