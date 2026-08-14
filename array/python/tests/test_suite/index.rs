#[cfg(test)]
mod tests_indexing {
    use crate::assert_eq_float;
    use python_array::prelude::*;
    use rstest::{fixture, rstest};

    #[fixture]
    fn array() -> PythonArray<f64> {
        PythonArray::new(&[1., 2., 3.], &[3])
    }

    #[fixture]
    fn array_nested() -> PythonArray<PythonArray<f64>> {
        PythonArray::new(
            &[
                PythonArray::new(&[1., 2., 3.], &[3]),
                PythonArray::new(&[4., 5., 6.], &[3]),
            ],
            &[2],
        )
    }

    #[rstest]
    #[case(0, 1.)]
    #[case(1, 2.)]
    #[case(2, 3.)]
    fn test_index(#[from(array)] arr: PythonArray<f64>, #[case] idx: usize, #[case] expected: f64) {
        assert_eq_float!(arr[idx], expected);
    }

    #[rstest]
    #[case(0, PythonArray::new(&[1., 2., 3.], &[3]))]
    #[case(1, PythonArray::new(&[4., 5., 6.], &[3]))]
    fn test_index_nested(
        #[from(array_nested)] arr: PythonArray<PythonArray<f64>>,
        #[case] idx: usize,
        #[case] expected: PythonArray<f64>,
    ) {
        assert_eq!(arr[idx].clone(), expected);
    }

    #[rstest]
    #[case(&[0], 1.)]
    #[case(&[1], 2.)]
    #[case(&[2], 3.)]
    fn test_get(
        #[from(array)] arr: PythonArray<f64>,
        #[case] idx: &[usize],
        #[case] expected: f64,
    ) {
        assert_eq_float!(arr.get(idx), expected);
    }

    #[rstest]
    #[case(0, 1., 2.)]
    #[case(1, 2., 3.)]
    #[case(2, 3., 2.)]
    fn test_index_mut(
        #[from(array)] mut arr: PythonArray<f64>,
        #[case] idx: usize,
        #[case] old_value: f64,
        #[case] new_value: f64,
    ) {
        assert_eq_float!(arr[idx], old_value);
        arr[idx] = new_value;
        assert_eq_float!(arr[idx], new_value);
    }

    #[rstest]
    #[case(0, PythonArray::new(&[1., 2., 3.], &[3]), PythonArray::new(&[4., 5., 6.], &[3]))]
    fn test_index_mut_nested(
        #[from(array_nested)] mut arr: PythonArray<PythonArray<f64>>,
        #[case] idx: usize,
        #[case] old_value: PythonArray<f64>,
        #[case] new_value: PythonArray<f64>,
    ) {
        assert_eq!(arr[idx], old_value);
        arr[idx] = new_value.clone();
        assert_eq!(&arr[idx], &new_value);
    }

    #[rstest]
    #[case(&[0], 1., 2.)]
    #[case(&[1], 2., 3.)]
    #[case(&[2], 3., 2.)]
    fn test_get_mut(
        #[from(array)] mut arr: PythonArray<f64>,
        #[case] idx: &[usize],
        #[case] old_value: f64,
        #[case] new_value: f64,
    ) {
        assert_eq_float!(arr.get(idx), old_value);
        *arr.get_mut(idx) = new_value;
        assert_eq_float!(arr.get(idx), new_value);
    }
}
