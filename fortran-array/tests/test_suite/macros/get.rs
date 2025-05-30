#[cfg(test)]
mod tests {
    use rstest::rstest;
    use fortran_array::FortranArray;
    use fortran_array::get;
    use crate::assert_eq_float;

    #[allow(clippy::cast_precision_loss)]
    fn create_test_array(shape: &[usize]) -> FortranArray<f64> {
        let size = shape.iter().product::<usize>();
        let data = (1..=size).map(|x| x as f64).collect::<Vec<_>>();
        FortranArray::new(&data, shape)
    }

    #[rstest]
    #[case(&[3], &[1], None, 1.)]
    #[case(&[3], &[2], None, 2.)]
    #[case(&[3], &[3], None, 3.)]
    #[case(&[2, 2], &[1, 1], None, 1.)]
    #[case(&[2, 2], &[2, 1], None, 2.)]
    #[case(&[2, 2], &[1, 2], None, 3.)]
    #[case(&[2, 2], &[2, 2], None, 4.)]
    #[case(&[3], &[2], Some(10.), 10.)]
    #[case(&[2, 2], &[1, 2], Some(20.), 20.)]
    #[should_panic(expected = "(Indexable, Indexable) index can only be used on 2D arrays")]
    #[case(&[3], &[1, 1], None, 0.)]
    #[should_panic(expected = "(Indexable) index can only be used on 1D arrays")]
    #[case(&[2, 2], &[1], None, 0.)]
    #[should_panic(expected = "Only 1D and 2D arrays are supported")]
    #[case(&[2, 2, 2], &[1, 1], None, 0.)]
    fn test_get_macro(
        #[case] shape: &[usize],
        #[case] idx: &[usize],
        #[case] value: Option<f64>,
        #[case] expected: f64,
    ) {
        let mut arr = create_test_array(shape);
        let result = match (idx.len(), value) {
            // Immutable access cases
            (1, None) => get!(arr, (idx[0])),
            (2, None) => get!(arr, (idx[0], idx[1])),
            // Mutable update cases
            (1, Some(val)) => {
                get!(arr, (idx[0]), mut, = val);
                get!(arr, (idx[0]))
            }
            (2, Some(val)) => {
                get!(arr, (idx[0], idx[1]), mut, = val);
                get!(arr, (idx[0], idx[1]))
            }
            _ => panic!("Invalid test case"),
        };

        assert_eq_float!(result, expected);
    }
}
