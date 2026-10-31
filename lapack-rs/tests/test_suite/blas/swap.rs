#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::swap::*;

    type SwapFn<N> = fn(i32, &mut FortranArray<N>, i32, &mut FortranArray<N>, i32);

    #[rstest]
    #[case::f32_swap(sswap)]
    #[case::f64_swap(dswap)]
    #[case::c32_swap(cswap)]
    #[case::c64_swap(zswap)]
    fn test_unit_stride_exchanges_both_vectors<N: Number + num_core::NumCast>(
        #[case] swap_fn: SwapFn<N>,
    ) {
        let mut x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3.], &[3]));
        let mut y = convert::<f32, N>(&FortranArray::new(&[7., 8., 9.], &[3]));
        let x0 = x.clone();
        let y0 = y.clone();

        swap_fn(3, &mut x, 1, &mut y, 1);
        assert_eq!(x, y0);
        assert_eq!(y, x0);
    }

    /// Ground truth from reference BLAS SSWAP, n=3, incx=1, incy=-1: y is
    /// traversed backwards, so both vectors come out reversed relative to a
    /// straight exchange.
    #[rstest]
    #[case::f32_swap(sswap)]
    #[case::f64_swap(dswap)]
    #[case::c32_swap(cswap)]
    #[case::c64_swap(zswap)]
    fn test_opposing_strides<N: Number + num_core::NumCast>(#[case] swap_fn: SwapFn<N>) {
        let mut x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3.], &[3]));
        let mut y = convert::<f32, N>(&FortranArray::new(&[7., 8., 9.], &[3]));

        swap_fn(3, &mut x, 1, &mut y, -1);

        assert_eq!(
            x,
            convert::<f32, N>(&FortranArray::new(&[9., 8., 7.], &[3]))
        );
        assert_eq!(
            y,
            convert::<f32, N>(&FortranArray::new(&[3., 2., 1.], &[3]))
        );
    }

    #[rstest]
    #[case::f32_swap(sswap)]
    #[case::f64_swap(dswap)]
    fn test_zero_length_is_a_no_op<N: Number + num_core::NumCast>(#[case] swap_fn: SwapFn<N>) {
        let mut x = convert::<f32, N>(&FortranArray::new(&[1., 2.], &[2]));
        let mut y = convert::<f32, N>(&FortranArray::new(&[7., 8.], &[2]));
        let (x0, y0) = (x.clone(), y.clone());

        swap_fn(0, &mut x, 1, &mut y, 1);
        assert_eq!(x, x0);
        assert_eq!(y, y0);
    }
}
