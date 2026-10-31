#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::copy::*;

    type CopyFn<N> = fn(i32, &FortranArray<N>, i32, &mut FortranArray<N>, i32);

    #[rstest]
    #[case::f32_copy(scopy)]
    #[case::f64_copy(dcopy)]
    #[case::c32_copy(ccopy)]
    #[case::c64_copy(zcopy)]
    fn test_unit_stride_copies_verbatim<N: Number + num_core::NumCast>(#[case] copy_fn: CopyFn<N>) {
        let x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3., 4.], &[4]));
        let mut y = convert::<f32, N>(&FortranArray::new(&[0., 0., 0., 0.], &[4]));
        copy_fn(4, &x, 1, &mut y, 1);
        assert_eq!(y, x);
    }

    /// Ground truth from reference BLAS SCOPY with incx=-1: a negative stride
    /// traverses the source backwards, so y receives x reversed.
    #[rstest]
    #[case::f32_copy(scopy)]
    #[case::f64_copy(dcopy)]
    #[case::c32_copy(ccopy)]
    #[case::c64_copy(zcopy)]
    fn test_negative_source_stride_reverses<N: Number + num_core::NumCast>(
        #[case] copy_fn: CopyFn<N>,
    ) {
        let x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3., 4.], &[4]));
        let mut y = convert::<f32, N>(&FortranArray::new(&[0., 0., 0., 0.], &[4]));
        let expected = convert::<f32, N>(&FortranArray::new(&[4., 3., 2., 1.], &[4]));

        copy_fn(4, &x, -1, &mut y, 1);
        assert_eq!(y, expected);
    }

    /// A destination stride of 2 writes into every other slot and must leave
    /// the ones in between alone.
    #[rstest]
    #[case::f32_copy(scopy)]
    #[case::f64_copy(dcopy)]
    fn test_strided_destination_skips_slots<N: Number + num_core::NumCast>(
        #[case] copy_fn: CopyFn<N>,
    ) {
        let x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3.], &[3]));
        let mut y = convert::<f32, N>(&FortranArray::new(&[9., 9., 9., 9., 9.], &[5]));
        let expected = convert::<f32, N>(&FortranArray::new(&[1., 9., 2., 9., 3.], &[5]));

        copy_fn(3, &x, 1, &mut y, 2);
        assert_eq!(y, expected);
    }

    #[rstest]
    #[case::f32_copy(scopy)]
    #[case::f64_copy(dcopy)]
    #[case::c32_copy(ccopy)]
    #[case::c64_copy(zcopy)]
    fn test_zero_length_is_a_no_op<N: Number + num_core::NumCast>(#[case] copy_fn: CopyFn<N>) {
        let x = convert::<f32, N>(&FortranArray::new(&[1., 2.], &[2]));
        let original = convert::<f32, N>(&FortranArray::new(&[7., 8.], &[2]));
        let mut y = original.clone();
        copy_fn(0, &x, 1, &mut y, 1);
        assert_eq!(y, original);
    }
}
