#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::lacrt::*;

    type LacrtFn<N> = fn(i32, &mut FortranArray<N>, i32, &mut FortranArray<N>, i32, N, N);

    // ========== Test: Unit Increments (Fast Path) ==========

    #[fixture]
    fn unit_incx_cx() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4.], &[4])
    }

    #[fixture]
    fn unit_incx_cy() -> FortranArray<f32> {
        FortranArray::new(&[5., 6., 7., 8.], &[4])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_unit_increments<N: Number + num_core::NumCast>(
        #[from(unit_incx_cx)] cx: FortranArray<f32>,
        #[from(unit_incx_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(0.6).unwrap();
        let s: N = num_core::cast(0.8).unwrap();

        lacrt_fn(4, &mut cx, 1, &mut cy, 1, c, s);

        // Verify transformation: cx[i] = c * cx_orig[i] + s * cy_orig[i]
        //                        cy[i] = c * cy_orig[i] - s * cx_orig[i]
        for i in 1..=4 {
            let expected_cx = c * cx_orig[i] + s * cy_orig[i];
            let expected_cy = c * cy_orig[i] - s * cx_orig[i];

            assert_eq!(cx[i], expected_cx);
            assert_eq!(cy[i], expected_cy);
        }
    }

    // ========== Test: Positive Non-Unit Increments ==========

    #[fixture]
    fn pos_incx_cx() -> FortranArray<f32> {
        FortranArray::new(&[1., 0., 2., 0., 3., 0., 4., 0.], &[8])
    }

    #[fixture]
    fn pos_incx_cy() -> FortranArray<f32> {
        FortranArray::new(&[5., 0., 6., 0., 7., 0., 8., 0.], &[8])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_positive_increments<N: Number + num_core::NumCast>(
        #[from(pos_incx_cx)] cx: FortranArray<f32>,
        #[from(pos_incx_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(0.6).unwrap();
        let s: N = num_core::cast(0.8).unwrap();

        lacrt_fn(4, &mut cx, 2, &mut cy, 2, c, s);

        // Verify transformation at positions 1, 3, 5, 7 (incx=2, incy=2)
        for i in 0..4 {
            let ix = 1 + i * 2;
            let iy = 1 + i * 2;

            let expected_cx = c * cx_orig[ix] + s * cy_orig[iy];
            let expected_cy = c * cy_orig[iy] - s * cx_orig[ix];

            assert_eq!(cx[ix], expected_cx);
            assert_eq!(cy[iy], expected_cy);
        }
    }

    // ========== Test: Negative Increments ==========

    #[fixture]
    fn neg_incx_cx() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4.], &[4])
    }

    #[fixture]
    fn neg_incx_cy() -> FortranArray<f32> {
        FortranArray::new(&[5., 6., 7., 8.], &[4])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_negative_increments<N: Number + num_core::NumCast>(
        #[from(neg_incx_cx)] cx: FortranArray<f32>,
        #[from(neg_incx_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(0.6).unwrap();
        let s: N = num_core::cast(0.8).unwrap();

        // Negative increments: start from end and go backwards
        lacrt_fn(4, &mut cx, -1, &mut cy, -1, c, s);

        // With negative increments, indices are: 4, 3, 2, 1
        let n = 4;
        let ix_start = -(-n + 1) + 1; // = 4
        let iy_start = -(-n + 1) + 1; // = 4

        for i in 0..4 {
            let ix = ix_start + -i;
            let iy = iy_start + -i;

            let expected_cx = c * cx_orig[ix] + s * cy_orig[iy];
            let expected_cy = c * cy_orig[iy] - s * cx_orig[ix];

            assert_eq!(cx[ix], expected_cx);
            assert_eq!(cy[iy], expected_cy);
        }
    }

    // ========== Test: Mixed Increments (One Negative) ==========

    #[fixture]
    fn mixed_incx_cx() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4.], &[4])
    }

    #[fixture]
    fn mixed_incx_cy() -> FortranArray<f32> {
        FortranArray::new(&[5., 6., 7., 8.], &[4])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_mixed_increments<N: Number + num_core::NumCast>(
        #[from(mixed_incx_cx)] cx: FortranArray<f32>,
        #[from(mixed_incx_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(0.6).unwrap();
        let s: N = num_core::cast(0.8).unwrap();

        // Positive incx, negative incy
        lacrt_fn(4, &mut cx, 1, &mut cy, -1, c, s);

        let n = 4;
        // cx walks forward from 1, cy walks backward from n (incy = -1).
        for (ix, iy) in (1..=n).zip((1..=n).rev()) {
            let expected_cx = c * cx_orig[ix] + s * cy_orig[iy];
            let expected_cy = c * cy_orig[iy] - s * cx_orig[ix];

            assert_eq!(cx[ix], expected_cx);
            assert_eq!(cy[iy], expected_cy);
        }
    }

    // ========== Test: Zero N (Empty Vectors) ==========

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_zero_n<N: Number + num_core::NumCast>(#[case] lacrt_fn: LacrtFn<N>) {
        let empty = FortranArray::<f32>::empty();
        let mut cx = convert::<f32, N>(&empty);
        let mut cy = convert::<f32, N>(&empty);

        let c: N = num_core::cast(1.0).unwrap();
        let s: N = num_core::cast(0.0).unwrap();

        // Should return early without any operations
        lacrt_fn(0, &mut cx, 1, &mut cy, 1, c, s);

        assert_eq!(cx.len(), 0);
        assert_eq!(cy.len(), 0);
    }

    // ========== Test: Negative N ==========

    #[fixture]
    fn negative_n_cx() -> FortranArray<f32> {
        FortranArray::new(&[1.], &[1])
    }

    #[fixture]
    fn negative_n_cy() -> FortranArray<f32> {
        FortranArray::new(&[2.], &[1])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_negative_n<N: Number + num_core::NumCast>(
        #[from(negative_n_cx)] cx: FortranArray<f32>,
        #[from(negative_n_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(1.0).unwrap();
        let s: N = num_core::cast(0.0).unwrap();

        // Should return early without any operations
        lacrt_fn(-5, &mut cx, 1, &mut cy, 1, c, s);

        // Vectors should remain unchanged
        assert_eq!(cx[1], cx_orig[1]);
        assert_eq!(cy[1], cy_orig[1]);
    }

    // ========== Test: Single Element ==========

    #[fixture]
    fn single_cx() -> FortranArray<f32> {
        FortranArray::new(&[3.], &[1])
    }

    #[fixture]
    fn single_cy() -> FortranArray<f32> {
        FortranArray::new(&[4.], &[1])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_single_element<N: Number + num_core::NumCast>(
        #[from(single_cx)] cx: FortranArray<f32>,
        #[from(single_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(0.8).unwrap();
        let s: N = num_core::cast(0.6).unwrap();

        lacrt_fn(1, &mut cx, 1, &mut cy, 1, c, s);

        let expected_cx = c * cx_orig[1] + s * cy_orig[1];
        let expected_cy = c * cy_orig[1] - s * cx_orig[1];

        assert_eq!(cx[1], expected_cx);
        assert_eq!(cy[1], expected_cy);
    }

    // ========== Test: Large Increment ==========

    #[fixture]
    fn large_inc_cx() -> FortranArray<f32> {
        FortranArray::new(&[1., 0., 0., 2., 0., 0., 3., 0., 0.], &[9])
    }

    #[fixture]
    fn large_inc_cy() -> FortranArray<f32> {
        FortranArray::new(&[4., 0., 0., 5., 0., 0., 6., 0., 0.], &[9])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_large_increment<N: Number + num_core::NumCast>(
        #[from(large_inc_cx)] cx: FortranArray<f32>,
        #[from(large_inc_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(0.5).unwrap();
        let s: N = num_core::cast(0.5).unwrap();

        lacrt_fn(3, &mut cx, 3, &mut cy, 3, c, s);

        // Verify at positions 1, 4, 7
        for i in 0..3 {
            let ix = 1 + i * 3;
            let iy = 1 + i * 3;

            let expected_cx = c * cx_orig[ix] + s * cy_orig[iy];
            let expected_cy = c * cy_orig[iy] - s * cx_orig[ix];

            assert_eq!(cx[ix], expected_cx);
            assert_eq!(cy[iy], expected_cy);
        }
    }

    // ========== Test: Identity Transformation (c=1, s=0) ==========

    #[fixture]
    fn identity_cx() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3.], &[3])
    }

    #[fixture]
    fn identity_cy() -> FortranArray<f32> {
        FortranArray::new(&[4., 5., 6.], &[3])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_identity_transformation<N: Number + num_core::NumCast>(
        #[from(identity_cx)] cx: FortranArray<f32>,
        #[from(identity_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(1.0).unwrap();
        let s: N = num_core::cast(0.0).unwrap();

        lacrt_fn(3, &mut cx, 1, &mut cy, 1, c, s);

        // Should remain unchanged
        for i in 1..=3 {
            assert_eq!(cx[i], cx_orig[i]);
            assert_eq!(cy[i], cy_orig[i]);
        }
    }

    // ========== Test: Swap Transformation (c=0, s=1) ==========

    #[fixture]
    fn swap_cx() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3.], &[3])
    }

    #[fixture]
    fn swap_cy() -> FortranArray<f32> {
        FortranArray::new(&[4., 5., 6.], &[3])
    }

    #[rstest]
    #[case::c32_lacrt(clacrt)]
    #[case::c64_lacrt(zlacrt)]
    fn test_swap_transformation<N: Number + num_core::NumCast>(
        #[from(swap_cx)] cx: FortranArray<f32>,
        #[from(swap_cy)] cy: FortranArray<f32>,
        #[case] lacrt_fn: LacrtFn<N>,
    ) {
        let mut cx = convert::<f32, N>(&cx);
        let mut cy = convert::<f32, N>(&cy);
        let cx_orig = cx.clone();
        let cy_orig = cy.clone();

        let c: N = num_core::cast(0.0).unwrap();
        let s: N = num_core::cast(1.0).unwrap();

        lacrt_fn(3, &mut cx, 1, &mut cy, 1, c, s);

        // cx should get cy values, cy should get -cx values
        for i in 1..=3 {
            assert_eq!(cx[i], cy_orig[i]);
            assert_eq!(cy[i], num_core::cast::<f32, N>(0.0).unwrap() - cx_orig[i]);
        }
    }
}
