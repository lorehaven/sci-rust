#[cfg(test)]
mod tests {
    use rstest::rstest;

    use fortran_array::prelude::*;
    use lapack_rs::blas::tbmv::*;
    use crate::shared::convert::convert;

    type TbmvFn<T> = fn(
        char,
        char,
        char,
        i32,
        i32,
        &FortranArray<T>,
        i32,
        &mut FortranArray<T>,
        i32,
    ) -> Result<(), (i32, &'static str)>;

    #[allow(clippy::cast_precision_loss)]
    fn upper_banded_matrix<I: Indexable, J: Indexable, K: Indexable>(n: I, k: J, lda: K) -> FortranArray<f32> {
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
    fn lower_banded_matrix<I: Indexable, J: Indexable, K: Indexable>(n: I, k: J, lda: K) -> FortranArray<f32> {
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
    fn test_upper_triangular_n<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[46., 118., 226., 196., 125.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('U', 'N', 'N', 5, 2, &a, 3, &mut x, 1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_upper_triangular_n_negative_stride<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let x = vec![1., 2., 3., 4., 5.].into_iter().rev().collect::<Vec<_>>();
        let mut x = convert(&FortranArray::new(&x, &[5]));
        let expected = convert(&FortranArray::new(&[125., 196., 226., 118., 46.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('U', 'N', 'N', 5, 2, &a, 3, &mut x, -1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_n<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[1., 16., 58., 136., 250.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('L', 'N', 'N', 5, 2, &a, 3, &mut x, 1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_n_negative_stride<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let x = vec![1., 2., 3., 4., 5.].into_iter().rev().collect::<Vec<_>>();
        let mut x = convert(&FortranArray::new(&x, &[5]));
        let expected = convert(&FortranArray::new(&[250., 136., 58., 16., 1.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('L', 'N', 'N', 5, 2, &a, 3, &mut x, -1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_upper_triangular_t<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[1., 20., 74., 164., 290.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('U', 'T', 'N', 5, 2, &a, 3, &mut x, 1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_upper_triangular_t_negative_stride<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let x = vec![1., 2., 3., 4., 5.].into_iter().rev().collect::<Vec<_>>();
        let mut x = convert(&FortranArray::new(&x, &[5]));
        let expected = convert(&FortranArray::new(&[290., 164., 74., 20., 1.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('U', 'T', 'N', 5, 2, &a, 3, &mut x, -1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_t<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[14., 74., 170., 176., 125.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('L', 'T', 'N', 5, 2, &a, 3, &mut x, 1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_lower_triangular_t_negative_stride<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let x = vec![1., 2., 3., 4., 5.].into_iter().rev().collect::<Vec<_>>();
        let mut x = convert(&FortranArray::new(&x, &[5]));
        let expected = convert(&FortranArray::new(&[125., 176., 170., 74., 14.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('L', 'T', 'N', 5, 2, &a, 3, &mut x, -1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_unit_upper_triangular<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[46., 106., 190., 124., 5.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('U', 'N', 'U', 5, 2, &a, 3, &mut x, 1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_unit_lower_triangular<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[1., 4., 22., 64., 130.], &[5]));

        let a = convert(&lower_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('L', 'N', 'U', 5, 2, &a, 3, &mut x, 1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_non_unit_stride<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[46., 118., 226., 196., 125.], &[5]));

        let a = convert(&upper_banded_matrix(5, 2, 3));
        let _ = tbmv_fn('U', 'N', 'N', 5, 2, &a, 3, &mut x, 1);

        assert_eq!(x,  expected);
    }

    #[rstest]
    #[case::f32_tbmv(stbmv)]
    #[case::f64_tbmv(dtbmv)]
    #[case::c32_tbmv(ctbmv)]
    #[case::c64_tbmv(ztbmv)]
    fn test_zero_elements<T: Number + num::NumCast>(
        #[case] tbmv_fn: TbmvFn<T>,
    ) {
        let mut x = convert(&FortranArray::new(&[1., 2., 3., 4., 5.], &[5]));
        let expected = convert(&FortranArray::new(&[0., 0., 0., 0., 0.], &[5]));

        let a = convert(&FortranArray::new(&[0.; 15], &[3, 5]));
        let _ = tbmv_fn('U', 'N', 'N', 5, 2, &a, 3, &mut x, -1);

        assert_eq!(x,  expected);
    }
}
