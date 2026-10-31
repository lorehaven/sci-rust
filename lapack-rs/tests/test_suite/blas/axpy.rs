#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::axpy::*;

    type AxpyFn<N> = fn(i32, N, &FortranArray<N>, i32, &mut FortranArray<N>, i32);

    #[rstest]
    #[case::f32_axpy(saxpy)]
    #[case::f64_axpy(daxpy)]
    #[case::c32_axpy(caxpy)]
    #[case::c64_axpy(zaxpy)]
    fn test_unit_stride<N: Number + num_core::NumCast>(#[case] axpy_fn: AxpyFn<N>) {
        let x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3.], &[3]));
        let mut y = convert::<f32, N>(&FortranArray::new(&[10., 20., 30.], &[3]));
        let expected = convert::<f32, N>(&FortranArray::new(&[13., 26., 39.], &[3]));

        axpy_fn(3, num_core::cast(3.0).unwrap(), &x, 1, &mut y, 1);
        assert_eq!(y, expected);
    }

    /// Ground truth from reference BLAS SAXPY, n=4, sa=3, incx=1, incy=-1.
    /// y is traversed backwards, so y(1) receives 3*x(4) + y(1) = 22.
    #[rstest]
    #[case::f32_axpy(saxpy)]
    #[case::f64_axpy(daxpy)]
    #[case::c32_axpy(caxpy)]
    #[case::c64_axpy(zaxpy)]
    fn test_negative_destination_stride<N: Number + num_core::NumCast>(#[case] axpy_fn: AxpyFn<N>) {
        let x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3., 4.], &[4]));
        let mut y = convert::<f32, N>(&FortranArray::new(&[10., 20., 30., 40.], &[4]));
        let expected = convert::<f32, N>(&FortranArray::new(&[22., 29., 36., 43.], &[4]));

        axpy_fn(4, num_core::cast(3.0).unwrap(), &x, 1, &mut y, -1);
        assert_eq!(y, expected);
    }

    /// The reference returns early on a zero scalar. For the complex variants
    /// the guard is `|Re| + |Im| == 0`, not a comparison against complex zero.
    #[rstest]
    #[case::f32_axpy(saxpy)]
    #[case::f64_axpy(daxpy)]
    #[case::c32_axpy(caxpy)]
    #[case::c64_axpy(zaxpy)]
    fn test_zero_scalar_leaves_the_destination_untouched<N: Number + num_core::NumCast>(
        #[case] axpy_fn: AxpyFn<N>,
    ) {
        let x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3.], &[3]));
        let original = convert::<f32, N>(&FortranArray::new(&[10., 20., 30.], &[3]));
        let mut y = original.clone();

        axpy_fn(3, N::zero(), &x, 1, &mut y, 1);
        assert_eq!(y, original);
    }

    #[test]
    fn test_complex_scalar_multiplies_as_complex() {
        // (0+i) * (1+2i) + (0+0i) = -2+i
        let x = FortranArray::new(&[num_core::complex::Complex::new(1.0_f32, 2.0)], &[1]);
        let mut y = FortranArray::new(&[num_core::complex::Complex::new(0.0_f32, 0.0)], &[1]);
        caxpy(
            1,
            num_core::complex::Complex::new(0.0, 1.0),
            &x,
            1,
            &mut y,
            1,
        );
        assert_eq!(
            y,
            FortranArray::new(&[num_core::complex::Complex::new(-2.0_f32, 1.0)], &[1])
        );
    }
}
