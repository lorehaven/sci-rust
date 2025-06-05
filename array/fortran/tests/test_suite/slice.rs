#[cfg(test)]
mod tests_slicing_1d {
    use rstest::{fixture, rstest};
    use fortran_array::prelude::*;

    #[fixture]
    fn array() -> FortranArray<f64> {
        FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[6])
    }

    #[rstest]
    #[case(&[SliceIndex::Slice(Slice::new(1, 2))], vec![1., 2.])]
    #[case(&[SliceIndex::Slice(Slice::new(2, 4))], vec![2., 3., 4.])]
    #[case(&[SliceIndex::Slice(Slice::new(1, 6))], vec![1., 2., 3., 4., 5., 6.])]
    #[case(&[SliceIndex::Slice(Slice::with_step(1, 5, 2))], vec![1., 3., 5.])]
    #[case(&[SliceIndex::Whole], vec![1., 2., 3., 4., 5., 6.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[SliceIndex::Single(1), SliceIndex::Slice(Slice::new(1, 3))], vec![1., 3., 5.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[SliceIndex::Single(2), SliceIndex::Whole], vec![2., 4., 6.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[SliceIndex::Whole, SliceIndex::Whole], vec![1., 2., 3., 4., 5., 6.])]
    fn test_get_slice(
        #[from(array)] arr: FortranArray<f64>,
        #[case] slice: &[SliceIndex<usize>],
        #[case] expected: Vec<f64>,
    ) {
        let sliced = arr.get_slice(slice);
        assert_eq!(sliced.get_data(), expected);
    }

    #[rstest]
    #[case(&[SliceIndex::Single(2)], &[99.], &[1., 99., 3., 4., 5., 6.])]
    #[case(&[SliceIndex::Slice(Slice::new(3, 5))], &[10., 20., 30.], &[1., 2., 10., 20., 30., 6.])]
    #[case(&[SliceIndex::Slice(Slice::with_step(1, 5, 2))], &[10., 20., 30.], &[10., 2., 20., 4., 30., 6.])]
    #[case(&[SliceIndex::Whole], &[9., 8., 7., 6., 5., 4.], &[9., 8., 7., 6., 5., 4.])]
    #[should_panic(expected = "Mismatch between number of indices and values")]
    #[case(&[SliceIndex::Slice(Slice::new(2, 4))], &[1., 2.], &[0.; 6])]
    fn test_update_slice(
        #[from(array)] mut arr: FortranArray<f64>,
        #[case] slice: &[SliceIndex<usize>],
        #[case] values: &[f64],
        #[case] expected: &[f64],
    ) {
        arr.update_slice(slice, values);
        if expected.len() == arr.len() {
            assert_eq!(arr.get_data(), expected);
        }
    }
}

#[cfg(test)]
mod tests_slicing_2d {
    use rstest::{fixture, rstest};

    use base_array::prelude::*;
    use fortran_array::prelude::*;

    #[fixture]
    fn array() -> FortranArray<f64> {
        FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3])
    }

    #[rstest]
    #[case(&[SliceIndex::Single(1), SliceIndex::Slice(Slice::new(1, 3))], vec![1., 3., 5.])]
    #[case(&[SliceIndex::Slice(Slice::new(1, 2)), SliceIndex::Single(2)], vec![3., 4.])]
    #[case(&[SliceIndex::Slice(Slice::new(1, 2)), SliceIndex::Slice(Slice::new(2, 3))], vec![3., 4., 5., 6.])]
    #[case(&[SliceIndex::Slice(Slice::new(1, 2)), SliceIndex::Slice(Slice::with_step(1, 3, 2))], vec![1., 2., 5., 6.])]
    #[case(&[SliceIndex::Whole, SliceIndex::Single(1)], vec![1., 2.])]
    #[case(&[SliceIndex::Single(2), SliceIndex::Whole], vec![2., 4., 6.])]
    #[case(&[SliceIndex::Whole, SliceIndex::Whole], vec![1., 2., 3., 4., 5., 6.])]
    #[should_panic(expected = "Indices length must match array shape length")]
    #[case(&[SliceIndex::Slice(Slice::new(1, 2))], vec![1., 2.])]
    fn test_get_slice(
        #[from(array)] arr: FortranArray<f64>,
        #[case] slice: &[SliceIndex<usize>],
        #[case] expected: Vec<f64>,
    ) {
        let sliced = arr.get_slice(slice);
        assert_eq!(sliced.get_data(), expected);
    }

    #[rstest]
    #[case(&[SliceIndex::Single(1), SliceIndex::Single(2)], &[42.], &[1., 2., 42., 4., 5., 6.])]
    #[case(&[SliceIndex::Whole, SliceIndex::Single(3)], &[99., 88.], &[1., 2., 3., 4., 99., 88.])]
    #[case(&[SliceIndex::Slice(Slice::new(1, 2)), SliceIndex::Slice(Slice::new(1, 2))], &[10., 20., 30., 40.], &[10., 20., 30., 40., 5., 6.])]
    #[case(&[SliceIndex::Slice(Slice::new(1, 2)), SliceIndex::Slice(Slice::with_step(1, 3, 2))], &[10., 20., 30., 40.], &[10., 20., 3., 4., 30., 40.])]
    #[case(&[SliceIndex::Whole, SliceIndex::Whole], &[6., 5., 4., 3., 2., 1.], &[6., 5., 4., 3., 2., 1.])]
    #[should_panic(expected = "Mismatch between number of indices and values")]
    #[case(&[SliceIndex::Whole, SliceIndex::Whole], &[1., 2., 3.], &[0.; 6])]
    fn test_update_slice_2d(
        #[from(array)] mut arr: FortranArray<f64>,
        #[case] slice: &[SliceIndex<usize>],
        #[case] values: &[f64],
        #[case] expected: &[f64],
    ) {
        arr.update_slice(slice, values);
        if expected.len() == arr.len() {
            assert_eq!(arr.get_data(), expected);
        }
    }
}
