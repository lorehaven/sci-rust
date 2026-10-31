#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::scal::*;

    type ScalFn<N, S> = fn(i32, S, &mut FortranArray<N>, i32);

    /// Ground truth from reference BLAS SSCAL: n=4, sa=2, incx=2 over an
    /// 8-element vector scales elements 1,3,5,7 and leaves 2,4,6,8 alone.
    #[rstest]
    #[case::f32_scal(sscal)]
    #[case::f64_scal(dscal)]
    fn test_strided_scaling_touches_every_other_element<N: Number + num_core::NumCast>(
        #[case] scal_fn: ScalFn<N, N>,
    ) {
        let mut x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3., 4., 5., 6., 7., 8.], &[8]));
        let expected = convert::<f32, N>(&FortranArray::new(
            &[2., 2., 6., 4., 10., 6., 14., 8.],
            &[8],
        ));

        scal_fn(4, num_core::cast(2.0).unwrap(), &mut x, 2);
        assert_eq!(x, expected);
    }

    /// A scalar of exactly one is a documented quick return in the reference.
    #[rstest]
    #[case::f32_scal(sscal)]
    #[case::f64_scal(dscal)]
    fn test_scaling_by_one_leaves_the_vector_untouched<N: Number + num_core::NumCast>(
        #[case] scal_fn: ScalFn<N, N>,
    ) {
        let mut x = convert::<f32, N>(&FortranArray::new(&[1., -2., 3.], &[3]));
        let expected = x.clone();
        scal_fn(3, N::one(), &mut x, 1);
        assert_eq!(x, expected);
    }

    /// Unlike copy/axpy/swap, scal treats a non-positive increment as a quick
    /// return rather than as a backwards traversal.
    #[rstest]
    #[case::f32_scal(sscal)]
    #[case::f64_scal(dscal)]
    fn test_non_positive_increment_is_a_quick_return<N: Number + num_core::NumCast>(
        #[case] scal_fn: ScalFn<N, N>,
    ) {
        let original = convert::<f32, N>(&FortranArray::new(&[1., 2., 3.], &[3]));
        for inc in [0, -1, -2] {
            let mut x = original.clone();
            scal_fn(3, num_core::cast(5.0).unwrap(), &mut x, inc);
            assert_eq!(x, original, "incx={inc} must not modify the vector");
        }
    }

    /// Ground truth from reference BLAS CSCAL: multiplying by i rotates each
    /// element a quarter turn, (1+2i)*i = -2+i.
    #[test]
    fn test_complex_scalar_multiplies_as_complex() {
        let mut cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f32, 2.0),
                num_core::complex::Complex::new(3.0, -1.0),
            ],
            &[2],
        );
        cscal(2, num_core::complex::Complex::new(0.0, 1.0), &mut cx, 1);

        assert_eq!(
            cx,
            FortranArray::new(
                &[
                    num_core::complex::Complex::new(-2.0_f32, 1.0),
                    num_core::complex::Complex::new(1.0, 3.0),
                ],
                &[2],
            )
        );
    }

    /// Ground truth from reference BLAS CSSCAL. The scalar is REAL against a
    /// COMPLEX vector -- the reference scales the real and imaginary parts
    /// separately rather than promoting the scalar, and this test pins that
    /// signature, which is easy to get wrong by making the scalar complex.
    #[test]
    fn test_real_scalar_scales_a_complex_vector() {
        let mut cx = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f32, 2.0),
                num_core::complex::Complex::new(3.0, -1.0),
                num_core::complex::Complex::new(0.5, 0.25),
            ],
            &[3],
        );
        csscal(3, 2.0_f32, &mut cx, 1);

        assert_eq!(
            cx,
            FortranArray::new(
                &[
                    num_core::complex::Complex::new(2.0_f32, 4.0),
                    num_core::complex::Complex::new(6.0, -2.0),
                    num_core::complex::Complex::new(1.0, 0.5),
                ],
                &[3],
            )
        );
    }

    #[test]
    fn test_double_precision_real_scalar_scales_a_complex_vector() {
        let mut cx = FortranArray::new(&[num_core::complex::Complex::new(1.0_f64, 2.0)], &[1]);
        zdscal(1, 2.0_f64, &mut cx, 1);
        assert_eq!(
            cx,
            FortranArray::new(&[num_core::complex::Complex::new(2.0_f64, 4.0)], &[1])
        );
    }

    #[rstest]
    #[case::f32_scal(sscal)]
    #[case::f64_scal(dscal)]
    fn test_empty_vector<N: Number + num_core::NumCast>(#[case] scal_fn: ScalFn<N, N>) {
        let original = convert::<f32, N>(&FortranArray::new(&[1., 2.], &[2]));
        let mut x = original.clone();
        scal_fn(0, num_core::cast(9.0).unwrap(), &mut x, 1);
        assert_eq!(x, original);
    }
}
