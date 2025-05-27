#[cfg(test)]
mod tests_indexing_1d {
    use fortran_array::FortranArray;
    use rstest::{fixture, rstest};
    use crate::assert_eq_float;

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
    #[should_panic(expected = "Expected 1D or 2D index, but got 3-D index: [1, 2, 3]")]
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
    #[should_panic(expected = "Expected 1D or 2D index, but got 3-D index: [1, 2, 3]")]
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
    use fortran_array::FortranArray;
    use rstest::{fixture, rstest};
    use crate::assert_eq_float;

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
    #[should_panic(expected = "(Indexable) index can only be used on 1D arrays")]
    #[case(&[1], 3.)]
    #[should_panic(expected = "Expected 1D or 2D index, but got 3-D index: [1, 2, 3]")]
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
    #[should_panic(expected = "(Indexable) index can only be used on 1D arrays")]
    #[case(&[1], 3., 3.)]
    #[should_panic(expected = "Expected 1D or 2D index, but got 3-D index: [1, 2, 3]")]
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
