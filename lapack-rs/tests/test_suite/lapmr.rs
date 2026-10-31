#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::lapmr::*;

    type LapmrFn<N> = fn(bool, i32, i32, &mut FortranArray<N>, i32, &mut FortranArray<i32>);

    // ========== Test: Forward Permutation - Simple Case ==========

    #[fixture]
    fn forward_simple_x() -> FortranArray<f32> {
        // 3x2 matrix:
        // [ 1  2 ]
        // [ 3  4 ]
        // [ 5  6 ]
        FortranArray::new(&[1., 3., 5., 2., 4., 6.], &[3, 2])
    }

    #[fixture]
    fn forward_simple_k() -> FortranArray<i32> {
        // Permutation: row 2 -> row 1, row 3 -> row 2, row 1 -> row 3
        FortranArray::new(&[2, 3, 1], &[3])
    }

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_forward_simple<N: Number + num_core::NumCast>(
        #[from(forward_simple_x)] x: FortranArray<f32>,
        #[from(forward_simple_k)] k: FortranArray<i32>,
        #[case] lapmr_fn: LapmrFn<N>,
    ) {
        let mut x = convert::<f32, N>(&x);
        let mut k = k;
        let k_orig = k.clone();

        lapmr_fn(true, 3, 2, &mut x, 3, &mut k);

        // After forward permutation with K = [2, 3, 1]:
        // X(2,*) -> X(1,*)  =>  [3, 4] -> row 1
        // X(3,*) -> X(2,*)  =>  [5, 6] -> row 2
        // X(1,*) -> X(3,*)  =>  [1, 2] -> row 3
        assert_eq!(x[(1, 1)], num_core::cast(3.0).unwrap());
        assert_eq!(x[(1, 2)], num_core::cast(4.0).unwrap());
        assert_eq!(x[(2, 1)], num_core::cast(5.0).unwrap());
        assert_eq!(x[(2, 2)], num_core::cast(6.0).unwrap());
        assert_eq!(x[(3, 1)], num_core::cast(1.0).unwrap());
        assert_eq!(x[(3, 2)], num_core::cast(2.0).unwrap());

        // K should be restored to original
        for i in 1..=3 {
            assert_eq!(k[i], k_orig[i]);
        }
    }

    // ========== Test: Backward Permutation - Simple Case ==========

    #[fixture]
    fn backward_simple_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 3., 5., 2., 4., 6.], &[3, 2])
    }

    #[fixture]
    fn backward_simple_k() -> FortranArray<i32> {
        FortranArray::new(&[2, 3, 1], &[3])
    }

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_backward_simple<N: Number + num_core::NumCast>(
        #[from(backward_simple_x)] x: FortranArray<f32>,
        #[from(backward_simple_k)] k: FortranArray<i32>,
        #[case] lapmr_fn: LapmrFn<N>,
    ) {
        let mut x = convert::<f32, N>(&x);
        let mut k = k;
        let k_orig = k.clone();

        lapmr_fn(false, 3, 2, &mut x, 3, &mut k);

        // After backward permutation with K = [2, 3, 1]:
        // X(1,*) -> X(2,*)  =>  [1, 2] -> row 2
        // X(2,*) -> X(3,*)  =>  [3, 4] -> row 3
        // X(3,*) -> X(1,*)  =>  [5, 6] -> row 1
        assert_eq!(x[(1, 1)], num_core::cast(5.0).unwrap());
        assert_eq!(x[(1, 2)], num_core::cast(6.0).unwrap());
        assert_eq!(x[(2, 1)], num_core::cast(1.0).unwrap());
        assert_eq!(x[(2, 2)], num_core::cast(2.0).unwrap());
        assert_eq!(x[(3, 1)], num_core::cast(3.0).unwrap());
        assert_eq!(x[(3, 2)], num_core::cast(4.0).unwrap());

        // K should be restored
        for i in 1..=3 {
            assert_eq!(k[i], k_orig[i]);
        }
    }

    // ========== Test: Identity Permutation ==========

    #[fixture]
    fn identity_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4., 5., 6., 7., 8., 9.], &[3, 3])
    }

    #[fixture]
    fn identity_k() -> FortranArray<i32> {
        FortranArray::new(&[1, 2, 3], &[3])
    }

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_identity_permutation<N: Number + num_core::NumCast>(
        #[from(identity_x)] x: FortranArray<f32>,
        #[from(identity_k)] k: FortranArray<i32>,
        #[case] lapmr_fn: LapmrFn<N>,
    ) {
        let mut x = convert::<f32, N>(&x);
        let x_orig = x.clone();
        let mut k = k;

        lapmr_fn(true, 3, 3, &mut x, 3, &mut k);

        // Identity permutation should not change the matrix
        for i in 1..=3 {
            for j in 1..=3 {
                assert_eq!(x[(i, j)], x_orig[(i, j)]);
            }
        }
    }

    // ========== Test: Swap Two Rows ==========

    #[fixture]
    fn swap_x() -> FortranArray<f32> {
        // 3x2 matrix in column-major order:
        // Row 1: [1., 4.]
        // Row 2: [2., 5.]
        // Row 3: [3., 6.]
        FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[3, 2])
    }

    #[fixture]
    fn swap_k() -> FortranArray<i32> {
        // Swap rows 1 and 2, keep row 3
        FortranArray::new(&[2, 1, 3], &[3])
    }

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_swap_two_rows<N: Number + num_core::NumCast>(
        #[from(swap_x)] x: FortranArray<f32>,
        #[from(swap_k)] k: FortranArray<i32>,
        #[case] lapmr_fn: LapmrFn<N>,
    ) {
        let mut x = convert::<f32, N>(&x);
        let mut k = k;

        lapmr_fn(true, 3, 2, &mut x, 3, &mut k);

        // After forward permutation with K = [2, 1, 3]:
        // X(2,*) -> X(1,*): [2., 5.] -> row 1
        // X(1,*) -> X(2,*): [1., 4.] -> row 2
        // X(3,*) -> X(3,*): [3., 6.] -> row 3
        assert_eq!(x[(1, 1)], num_core::cast(2.0).unwrap());
        assert_eq!(x[(1, 2)], num_core::cast(5.0).unwrap());
        assert_eq!(x[(2, 1)], num_core::cast(1.0).unwrap());
        assert_eq!(x[(2, 2)], num_core::cast(4.0).unwrap());
        assert_eq!(x[(3, 1)], num_core::cast(3.0).unwrap());
        assert_eq!(x[(3, 2)], num_core::cast(6.0).unwrap());
    }

    // ========== Test: Reverse Order ==========

    #[fixture]
    fn reverse_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4., 2., 4., 6., 8.], &[4, 2])
    }

    #[fixture]
    fn reverse_k() -> FortranArray<i32> {
        FortranArray::new(&[4, 3, 2, 1], &[4])
    }

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_reverse_order<N: Number + num_core::NumCast>(
        #[from(reverse_x)] x: FortranArray<f32>,
        #[from(reverse_k)] k: FortranArray<i32>,
        #[case] lapmr_fn: LapmrFn<N>,
    ) {
        let mut x = convert::<f32, N>(&x);
        let mut k = k;

        lapmr_fn(true, 4, 2, &mut x, 4, &mut k);

        // Rows should be reversed
        assert_eq!(x[(1, 1)], num_core::cast(4.0).unwrap());
        assert_eq!(x[(1, 2)], num_core::cast(8.0).unwrap());
        assert_eq!(x[(2, 1)], num_core::cast(3.0).unwrap());
        assert_eq!(x[(2, 2)], num_core::cast(6.0).unwrap());
        assert_eq!(x[(3, 1)], num_core::cast(2.0).unwrap());
        assert_eq!(x[(3, 2)], num_core::cast(4.0).unwrap());
        assert_eq!(x[(4, 1)], num_core::cast(1.0).unwrap());
        assert_eq!(x[(4, 2)], num_core::cast(2.0).unwrap());
    }

    // ========== Test: Single Row (m = 1) ==========

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_single_row<N: Number + num_core::NumCast>(#[case] lapmr_fn: LapmrFn<N>) {
        let mut x = convert::<f32, N>(&FortranArray::new(&[1., 2., 3.], &[1, 3]));
        let x_orig = x.clone();
        let mut k = FortranArray::new(&[1], &[1]);

        lapmr_fn(true, 1, 3, &mut x, 1, &mut k);

        // Single row should remain unchanged
        for j in 1..=3 {
            assert_eq!(x[(1, j)], x_orig[(1, j)]);
        }
    }

    // ========== Test: Zero Rows (m = 0) ==========

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_zero_rows<N: Number + num_core::NumCast>(#[case] lapmr_fn: LapmrFn<N>) {
        let mut x = FortranArray::<N>::empty();
        let mut k = FortranArray::<i32>::empty();

        // Should not crash
        lapmr_fn(true, 0, 0, &mut x, 1, &mut k);
        assert_eq!(x.len(), 0);
    }

    // ========== Test: Single Column ==========

    #[fixture]
    fn single_col_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4.], &[4, 1])
    }

    #[fixture]
    fn single_col_k() -> FortranArray<i32> {
        FortranArray::new(&[3, 1, 4, 2], &[4])
    }

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_single_column<N: Number + num_core::NumCast>(
        #[from(single_col_x)] x: FortranArray<f32>,
        #[from(single_col_k)] k: FortranArray<i32>,
        #[case] lapmr_fn: LapmrFn<N>,
    ) {
        let mut x = convert::<f32, N>(&x);
        let mut k = k;

        lapmr_fn(true, 4, 1, &mut x, 4, &mut k);

        // Check permutation applied correctly
        assert_eq!(x[(1, 1)], num_core::cast(3.0).unwrap());
        assert_eq!(x[(2, 1)], num_core::cast(1.0).unwrap());
        assert_eq!(x[(3, 1)], num_core::cast(4.0).unwrap());
        assert_eq!(x[(4, 1)], num_core::cast(2.0).unwrap());
    }

    // ========== Test: Forward then Backward ==========

    #[fixture]
    fn roundtrip_x() -> FortranArray<f32> {
        FortranArray::new(&[1., 2., 3., 4., 5., 6., 7., 8., 9.], &[3, 3])
    }

    #[fixture]
    fn roundtrip_k() -> FortranArray<i32> {
        FortranArray::new(&[3, 1, 2], &[3])
    }

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_forward_backward_roundtrip<N: Number + num_core::NumCast>(
        #[from(roundtrip_x)] x: FortranArray<f32>,
        #[from(roundtrip_k)] k: FortranArray<i32>,
        #[case] lapmr_fn: LapmrFn<N>,
    ) {
        let mut x = convert::<f32, N>(&x);
        let x_orig = x.clone();
        let mut k = k;

        // Apply forward permutation
        lapmr_fn(true, 3, 3, &mut x, 3, &mut k);

        // Apply backward permutation
        lapmr_fn(false, 3, 3, &mut x, 3, &mut k);

        // Should get back original matrix
        for i in 1..=3 {
            for j in 1..=3 {
                assert_eq!(x[(i, j)], x_orig[(i, j)]);
            }
        }
    }

    // ========== Test: Cyclic Permutation ==========

    #[fixture]
    fn cyclic_x() -> FortranArray<f32> {
        FortranArray::new(
            &[10., 20., 30., 40., 50., 100., 200., 300., 400., 500.],
            &[5, 2],
        )
    }

    #[fixture]
    fn cyclic_k() -> FortranArray<i32> {
        // 5-cycle: 1 -> 2 -> 3 -> 4 -> 5 -> 1
        FortranArray::new(&[2, 3, 4, 5, 1], &[5])
    }

    #[rstest]
    #[case::f32_lapmr(slapmr)]
    #[case::f64_lapmr(dlapmr)]
    #[case::c32_lapmr(clapmr)]
    #[case::c64_lapmr(zlapmr)]
    fn test_cyclic_permutation<N: Number + num_core::NumCast>(
        #[from(cyclic_x)] x: FortranArray<f32>,
        #[from(cyclic_k)] k: FortranArray<i32>,
        #[case] lapmr_fn: LapmrFn<N>,
    ) {
        let mut x = convert::<f32, N>(&x);
        let mut k = k;

        lapmr_fn(true, 5, 2, &mut x, 5, &mut k);

        // After forward permutation: X(K(i),*) -> X(i,*)
        // Row 2 -> Row 1
        assert_eq!(x[(1, 1)], num_core::cast(20.0).unwrap());
        assert_eq!(x[(1, 2)], num_core::cast(200.0).unwrap());
        // Row 3 -> Row 2
        assert_eq!(x[(2, 1)], num_core::cast(30.0).unwrap());
        assert_eq!(x[(2, 2)], num_core::cast(300.0).unwrap());
        // Row 4 -> Row 3
        assert_eq!(x[(3, 1)], num_core::cast(40.0).unwrap());
        assert_eq!(x[(3, 2)], num_core::cast(400.0).unwrap());
        // Row 5 -> Row 4
        assert_eq!(x[(4, 1)], num_core::cast(50.0).unwrap());
        assert_eq!(x[(4, 2)], num_core::cast(500.0).unwrap());
        // Row 1 -> Row 5
        assert_eq!(x[(5, 1)], num_core::cast(10.0).unwrap());
        assert_eq!(x[(5, 2)], num_core::cast(100.0).unwrap());
    }
}
