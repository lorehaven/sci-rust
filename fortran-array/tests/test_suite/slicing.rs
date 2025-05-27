#[cfg(test)]
mod tests_slicing_1d {
    use fortran_array::{FortranArray, slicing::{FortranIndex, Slice}};
    use rstest::{fixture, rstest};

    #[fixture]
    fn array() -> FortranArray<f64> {
        FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[6])
    }

    #[rstest]
    #[case(&[FortranIndex::Slice(Slice::new(1, 2))], vec![1., 2.])]
    #[case(&[FortranIndex::Slice(Slice::new(2, 4))], vec![2., 3., 4.])]
    #[case(&[FortranIndex::Slice(Slice::new(1, 6))], vec![1., 2., 3., 4., 5., 6.])]
    #[case(&[FortranIndex::Slice(Slice::with_step(1, 5, 2))], vec![1., 3., 5.])]
    #[case(&[FortranIndex::Whole], vec![1., 2., 3., 4., 5., 6.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[FortranIndex::Single(1), FortranIndex::Slice(Slice::new(1, 3))], vec![1., 3., 5.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[FortranIndex::Single(2), FortranIndex::Whole], vec![2., 4., 6.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[FortranIndex::Whole, FortranIndex::Whole], vec![1., 2., 3., 4., 5., 6.])]
    fn test_get_slice(
        #[from(array)] arr: FortranArray<f64>,
        #[case] slice: &[FortranIndex<usize>],
        #[case] expected: Vec<f64>,
    ) {
        let sliced = arr.get_slice(slice);
        assert_eq!(sliced.data(), expected);
    }

    #[rstest]
    #[case(&[FortranIndex::Single(2)], &[99.], &[1., 99., 3., 4., 5., 6.])]
    #[case(&[FortranIndex::Slice(Slice::new(3, 5))], &[10., 20., 30.], &[1., 2., 10., 20., 30., 6.])]
    #[case(&[FortranIndex::Slice(Slice::with_step(1, 5, 2))], &[10., 20., 30.], &[10., 2., 20., 4., 30., 6.])]
    #[case(&[FortranIndex::Whole], &[9., 8., 7., 6., 5., 4.], &[9., 8., 7., 6., 5., 4.])]
    #[should_panic(expected = "Mismatch between number of indices and values")]
    #[case(&[FortranIndex::Slice(Slice::new(2, 4))], &[1., 2.], &[0.; 6])]
    fn test_update_slice(
        #[from(array)] mut arr: FortranArray<f64>,
        #[case] slice: &[FortranIndex<usize>],
        #[case] values: &[f64],
        #[case] expected: &[f64],
    ) {
        arr.update_slice(slice, values);
        if expected.len() == arr.len() {
            assert_eq!(arr.data(), expected);
        }
    }
}

#[cfg(test)]
mod tests_slicing_2d {
    use fortran_array::{FortranArray, slicing::{FortranIndex, Slice}};
    use rstest::{fixture, rstest};

    #[fixture]
    fn array() -> FortranArray<f64> {
        FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3])
    }

    #[rstest]
    #[case(&[FortranIndex::Single(1), FortranIndex::Slice(Slice::new(1, 3))], vec![1., 3., 5.])]
    #[case(&[FortranIndex::Slice(Slice::new(1, 2)), FortranIndex::Single(2)], vec![3., 4.])]
    #[case(&[FortranIndex::Slice(Slice::new(1, 2)), FortranIndex::Slice(Slice::new(2, 3))], vec![3., 4., 5., 6.])]
    #[case(&[FortranIndex::Slice(Slice::new(1, 2)), FortranIndex::Slice(Slice::with_step(1, 3, 2))], vec![1., 2., 5., 6.])]
    #[case(&[FortranIndex::Whole, FortranIndex::Single(1)], vec![1., 2.])]
    #[case(&[FortranIndex::Single(2), FortranIndex::Whole], vec![2., 4., 6.])]
    #[case(&[FortranIndex::Whole, FortranIndex::Whole], vec![1., 2., 3., 4., 5., 6.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[FortranIndex::Slice(Slice::new(1, 2))], vec![1., 2.])]
    fn test_get_slice(
        #[from(array)] arr: FortranArray<f64>,
        #[case] slice: &[FortranIndex<usize>],
        #[case] expected: Vec<f64>,
    ) {
        let sliced = arr.get_slice(slice);
        assert_eq!(sliced.data(), expected);
    }

    #[rstest]
    #[case(&[FortranIndex::Single(1), FortranIndex::Single(2)], &[42.], &[1., 2., 42., 4., 5., 6.])]
    #[case(&[FortranIndex::Whole, FortranIndex::Single(3)], &[99., 88.], &[1., 2., 3., 4., 99., 88.])]
    #[case(&[FortranIndex::Slice(Slice::new(1, 2)), FortranIndex::Slice(Slice::new(1, 2))], &[10., 20., 30., 40.], &[10., 20., 30., 40., 5., 6.])]
    #[case(&[FortranIndex::Slice(Slice::new(1, 2)), FortranIndex::Slice(Slice::with_step(1, 3, 2))], &[10., 20., 30., 40.], &[10., 20., 3., 4., 30., 40.])]
    #[case(&[FortranIndex::Whole, FortranIndex::Whole], &[6., 5., 4., 3., 2., 1.], &[6., 5., 4., 3., 2., 1.])]
    #[should_panic(expected = "Mismatch between number of indices and values")]
    #[case(&[FortranIndex::Whole, FortranIndex::Whole], &[1., 2., 3.], &[0.; 6])]
    fn test_update_slice_2d(
        #[from(array)] mut arr: FortranArray<f64>,
        #[case] slice: &[FortranIndex<usize>],
        #[case] values: &[f64],
        #[case] expected: &[f64],
    ) {
        arr.update_slice(slice, values);
        if expected.len() == arr.len() {
            assert_eq!(arr.data(), expected);
        }
    }
}
