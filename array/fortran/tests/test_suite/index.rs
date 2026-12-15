#[cfg(test)]
mod tests_indexing_1d {
    use crate::assert_eq_float;
    use fortran_array::prelude::*;
    use rstest::{fixture, rstest};

    #[fixture]
    fn array() -> FortranArray<f64> {
        FortranArray::new(&[1., 2., 3.], &[3])
    }

    #[rstest]
    #[case(1, 1.)]
    #[case(2, 2.)]
    #[case(3, 3.)]
    fn test_index(
        #[from(array)] arr: FortranArray<f64>,
        #[case] idx: usize,
        #[case] expected: f64,
    ) {
        assert_eq_float!(arr[idx], expected);
    }

    #[rstest]
    #[case(&[1], 1.)]
    #[case(&[2], 2.)]
    #[case(&[3], 3.)]
    #[should_panic(expected = "(Indexable, Indexable) index can only be used on 2D arrays")]
    #[case(&[1, 2], 3.)]
    #[should_panic(expected = "3-D index can only be used on 3-D arrays")]
    #[case(&[1, 2, 3], 3.)]
    fn test_get(
        #[from(array)] arr: FortranArray<f64>,
        #[case] idx: &[usize],
        #[case] expected: f64,
    ) {
        assert_eq_float!(arr.get(idx), expected);
    }

    #[rstest]
    #[case(1, 1., 2.)]
    #[case(2, 2., 3.)]
    #[case(3, 3., 2.)]
    fn test_index_mut(
        #[from(array)] mut arr: FortranArray<f64>,
        #[case] idx: usize,
        #[case] old_value: f64,
        #[case] new_value: f64,
    ) {
        assert_eq_float!(arr[idx], old_value);
        arr[idx] = new_value;
        assert_eq_float!(arr[idx], new_value);
    }

    #[rstest]
    #[case(&[1], 1., 2.)]
    #[case(&[2], 2., 3.)]
    #[case(&[3], 3., 2.)]
    #[should_panic(expected = "(Indexable, Indexable) index can only be used on 2D arrays")]
    #[case(&[1, 2], 3., 3.)]
    #[should_panic(expected = "3-D index can only be used on 3-D arrays")]
    #[case(&[1, 2, 3], 3., 3.)]
    fn test_get_mut(
        #[from(array)] mut arr: FortranArray<f64>,
        #[case] idx: &[usize],
        #[case] old_value: f64,
        #[case] new_value: f64,
    ) {
        assert_eq_float!(arr.get(idx), old_value);
        *arr.get_mut(idx) = new_value;
        assert_eq_float!(arr.get(idx), new_value);
    }
}

#[cfg(test)]
mod tests_indexing_2d {
    use crate::assert_eq_float;
    use fortran_array::prelude::*;
    use rstest::{fixture, rstest};

    #[fixture]
    fn array() -> FortranArray<f64> {
        FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3])
    }

    #[rstest]
    #[case((2, 1), 2.)]
    #[case((1, 2), 3.)]
    #[case((2, 3), 6.)]
    fn test_index(
        #[from(array)] arr: FortranArray<f64>,
        #[case] idx: (usize, usize),
        #[case] expected: f64,
    ) {
        assert_eq_float!(arr[idx], expected);
    }

    #[rstest]
    #[case(&[2, 1], 2.)]
    #[case(&[1, 2], 3.)]
    #[case(&[2, 3], 6.)]
    #[case(&[1], 1.)]
    #[case(&[5], 5.)]
    #[should_panic(expected = "3-D index can only be used on 3-D arrays")]
    #[case(&[1, 2, 3], 3.)]
    fn test_get(
        #[from(array)] arr: FortranArray<f64>,
        #[case] idx: &[usize],
        #[case] expected: f64,
    ) {
        assert_eq_float!(arr.get(idx), expected);
    }

    #[rstest]
    #[case((1, 2), 3., 2.)]
    #[case((2, 1), 2., 3.)]
    #[case((2, 3), 6., 5.)]
    fn test_index_mut(
        #[from(array)] mut arr: FortranArray<f64>,
        #[case] idx: (usize, usize),
        #[case] old_value: f64,
        #[case] new_value: f64,
    ) {
        assert_eq_float!(arr[idx], old_value);
        arr[idx] = new_value;
        assert_eq_float!(arr[idx], new_value);
    }

    #[rstest]
    #[case(&[1, 2], 3., 2.)]
    #[case(&[2, 1], 2., 3.)]
    #[case(&[2, 3], 6., 5.)]
    #[case(&[1], 1., 7.)]
    #[case(&[5], 5., 7.)]
    #[should_panic(expected = "3-D index can only be used on 3-D arrays")]
    #[case(&[1, 2, 3], 3., 3.)]
    fn test_get_mut(
        #[from(array)] mut arr: FortranArray<f64>,
        #[case] idx: &[usize],
        #[case] old_value: f64,
        #[case] new_value: f64,
    ) {
        assert_eq_float!(arr.get(idx), old_value);
        *arr.get_mut(idx) = new_value;
        assert_eq_float!(arr.get(idx), new_value);
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests_fortran_semantics {
    use fortran_array::prelude::*;

    /// 2 x 3, A(i, j) = 10 i + j, in array element order.
    fn a23() -> FortranArray<f64> {
        FortranArray::from_vec(vec![11., 21., 12., 22., 13., 23.], &[2, 3])
    }

    #[test]
    fn a_single_subscript_counts_in_array_element_order() {
        let a = a23();
        assert_eq!(a[1], 11.);
        assert_eq!(a[2], 21.);
        assert_eq!(a[3], 12.);
        assert_eq!(a[6_usize], 23.);
    }

    #[test]
    fn a_subscript_past_the_extent_reaches_the_next_column() {
        // the leading-dimension idiom: only the storage bounds the access
        let a = a23();
        assert_eq!(a[(3, 1)], 12.);
        assert_eq!(a[(1, 3)], 13.);
    }

    #[test]
    // the check is made in debug builds only (see `FortranArray` subscripts)
    #[cfg(debug_assertions)]
    #[should_panic(expected = "must be at least 1")]
    fn a_subscript_below_the_lower_bound_panics() {
        let a = a23();
        let _ = a[(0, 1)];
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_subscript_past_the_storage_panics() {
        let a = a23();
        let _ = a[(1, 4)];
    }

    #[test]
    fn rank_three_and_four() {
        let a = FortranArray::from_vec((1..=24).map(f64::from).collect(), &[2, 3, 4]);
        assert_eq!(a[(1, 1, 1)], 1.);
        assert_eq!(a[(2, 1, 1)], 2.);
        assert_eq!(a[(1, 2, 1)], 3.);
        assert_eq!(a[(1, 1, 2)], 7.);
        assert_eq!(a[(2, 3, 4)], 24.);
        assert_eq!(a[5], 5.);
        assert_eq!(a.get(&[2, 3, 4]), 24.);

        let mut b = FortranArray::from_vec((1..=24).map(f64::from).collect(), &[2, 3, 2, 2]);
        assert_eq!(b[(2, 3, 2, 2)], 24.);
        b[(1, 2, 1, 2)] = -1.;
        assert_eq!(b[15], -1.);
    }

    #[test]
    #[should_panic(expected = "3-D index can only be used on 3-D arrays")]
    fn a_wrong_number_of_subscripts_panics() {
        let a = a23();
        let _ = a[(1, 1, 1)];
    }

    #[test]
    fn declared_lower_bounds() {
        // DIMENSION V(0:3), M(-1:0, 2:4)
        let v = FortranArray::with_bounds(vec![10., 11., 12., 13.], &[(0, 3)]);
        assert_eq!(v[0], 10.);
        assert_eq!(v[3], 13.);
        assert_eq!(v.lower_bounds(), &[0]);
        assert_eq!(v.upper_bounds(), vec![3]);

        let m = FortranArray::with_bounds(vec![1., 2., 3., 4., 5., 6.], &[(-1, 0), (2, 4)]);
        assert_eq!(m.get_shape(), &[2, 3]);
        assert_eq!(m[(-1, 2)], 1.);
        assert_eq!(m[(0, 2)], 2.);
        assert_eq!(m[(-1, 3)], 3.);
        assert_eq!(m[(0, 4)], 6.);
        // a single subscript on a matrix is a position, not a subscript
        assert_eq!(m[4], 4.);
        assert_eq!(m.get(&[-1, 3]), 3.);
        assert_eq!(v.get(&[0]), 10.);
    }

    #[test]
    // the check is made in debug builds only (see `FortranArray` subscripts)
    #[cfg(debug_assertions)]
    #[should_panic(expected = "must be at least -1")]
    fn a_declared_lower_bound_is_checked() {
        let m = FortranArray::with_bounds(vec![1., 2., 3., 4.], &[(-1, 0), (1, 2)]);
        let _ = m[(-2, 1)];
    }

    #[test]
    fn zero_size_arrays() {
        let v = FortranArray::<f64>::with_bounds(vec![], &[(1, 0)]);
        assert_eq!(v.get_shape(), &[0]);
        assert!(v.is_empty());
        assert_eq!(v.upper_bounds(), vec![0]);
        let m = FortranArray::<f64>::from_vec(vec![], &[0, 3]);
        assert_eq!(m.get_shape(), &[0, 3]);
        assert_eq!(format!("{m:#}"), "");
        let w = FortranArray::<f64>::from_vec(vec![], &[3, 0]);
        assert_eq!(w.len(), 0);
        assert_eq!(w.as_mat().cols(), 0);
    }

    #[test]
    fn views_are_one_based_whatever_the_array_declares() {
        // a dummy argument declares its own bounds, not the actual's
        let m = FortranArray::with_bounds(vec![1., 2., 3., 4.], &[(0, 1), (5, 6)]);
        let v = m.as_mat();
        assert_eq!(v[(1, 1)], 1.);
        assert_eq!(v[(2, 2)], 4.);
    }
}
