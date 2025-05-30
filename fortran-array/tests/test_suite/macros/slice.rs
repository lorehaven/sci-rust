#[cfg(test)]
mod tests {
    use rstest::rstest;
    use fortran_array::FortranArray;
    use fortran_array::slice;

    #[rstest]
    #[case(&[6], "1:3", None, &[1., 2., 3.])]
    #[case(&[6], ":", None, &[1., 2., 3., 4., 5., 6.])]
    #[case(&[2, 3], "1,:", None, &[1., 3., 5.])]
    #[case(&[2, 3], "1:2,2:3", None, &[3., 4., 5., 6.])]
    #[case(&[2, 3], "1,1:2", Some(vec![10., 11.]), &[10., 2., 11., 4., 5., 6.])]
    #[case(&[2, 3], "2,2", Some(vec![99.]), &[1., 2., 3., 99., 5., 6.])]
    #[case(&[2, 3], "3:5,1", Some(vec![10., 20., 30.]), &[1., 2., 10., 20., 30., 6.])]
    #[case(&[2, 3], "1:5:2,1", Some(vec![10., 20., 30.]), &[10., 2., 20., 4., 30., 6.])]
    #[case(&[2, 3], ":,:", Some(vec![9., 8., 7., 6., 5., 4.]), &[9., 8., 7., 6., 5., 4.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[6], ":,:", Some(vec![9., 8., 7., 6., 5., 4.]), &[9., 8., 7., 6., 5., 4.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[2, 3], ":", Some(vec![9., 8., 7., 6., 5., 4.]), &[9., 8., 7., 6., 5., 4.])]
    fn test_slice_macro(
        #[case] shape: &[usize],
        #[case] slice: &str,
        #[case] values: Option<Vec<f64>>,
        #[case] expected: &[f64],
    ) {
        let mut arr = FortranArray::new(&[1., 2., 3., 4., 5., 6.], shape);
        let result = match (slice, values) {
            // Immutable slicing cases
            ("1:3", None) => slice!(arr.clone(), [1:3]),
            (":", None) => slice!(arr.clone(), [:]),
            ("1,:", None) => slice!(arr.clone(), [1, :]),
            ("1:2,2:3", None) => slice!(arr.clone(), [1:2, 2:3]),
            // Update cases
            ("1,1:2", Some(vals)) => {
                slice!(arr, [1, 1:2], mut, = *vals);
                slice!(arr, [:, :])
            },
            ("2,2", Some(vals)) => {
                slice!(arr, [2, 2], mut, = *vals);
                slice!(arr, [:, :])
            },
            ("3:5,1", Some(vals)) => {
                slice!(arr, [3:5, 1], mut, = *vals);
                slice!(arr, [:, :])
            },
            ("1:5:2,1", Some(vals)) => {
                slice!(arr, [1:5:2, 1], mut, = *vals);
                slice!(arr, [:, :])
            },
            (":,:", Some(vals)) => {
                slice!(arr, [:, :], mut, = *vals);
                slice!(arr, [:, :])
            },
            ("2:4", Some(vals)) => {
                slice!(arr, [2:4], mut, = *vals);
                slice!(arr, [:, :])
            },
            (":", Some(vals)) => {
                slice!(arr, [:], mut, = *vals);
                slice!(arr, [:, :])
            },
            _ => panic!("Invalid test case"),
        };
        assert_eq!(result.data(), expected);
    }
}
