#[cfg(test)]
mod tests {
    use python_array::prelude::*;
    use rstest::*;

    #[rstest]
    #[case(&[1, 2, 3], 6)]
    #[case(&[0], 0)]
    #[case(&[-1, 1], 0)]
    #[case(&[], 0)]
    fn test_for_each(#[case] input: &[i32], #[case] expected_sum: i32) {
        let array = PythonArray::new(input, &[input.len()]);
        let mut sum = 0;
        array.for_each(|&x| sum += x);
        assert_eq!(sum, expected_sum);
    }

    #[rstest]
    #[case(&[1, 2, 3], 6)]
    #[case(&[0], 0)]
    #[case(&[-1, 1], 0)]
    #[case(&[], 0)]
    fn test_for_each_fn(#[case] input: &[i32], #[case] expected_sum: i32) {
        let array = PythonArray::new(input, &[input.len()]);
        let mut sum = 0;
        for_each(&array, |&x| sum += x);
        assert_eq!(sum, expected_sum);
    }

    #[rstest]
    #[case(&[1, 2, 3], &[2, 4, 6])]
    #[case(&[0], &[0])]
    #[case(&[-1, 1], &[-2, 2])]
    #[case(&[], &[])]
    fn test_map(#[case] input: &[i32], #[case] expected: &[i32]) {
        let array = PythonArray::new(input, &[input.len()]);
        let result = array.map(|&x| x * 2);
        assert_eq!(result.get_data(), expected);
    }

    #[rstest]
    #[case(&[1, 2, 3], &[2, 4, 6])]
    #[case(&[0], &[0])]
    #[case(&[-1, 1], &[-2, 2])]
    #[case(&[], &[])]
    fn test_map_fn(#[case] input: &[i32], #[case] expected: &[i32]) {
        let array = PythonArray::new(input, &[input.len()]);
        let result = map(&array, |&x| x * 2);
        assert_eq!(result.get_data(), expected);
    }

    #[rstest]
    #[case(&[1, 2, 3, 4], &[2, 4])]
    #[case(&[1], &[])]
    #[case(&[-2, 2, -4, 4], &[2, 4])]
    #[case(&[], &[])]
    fn test_filter(#[case] input: &[i32], #[case] expected: &[i32]) {
        let array = PythonArray::new(input, &[input.len()]);
        let result = array.filter(|&x| x > 0 && x % 2 == 0);
        assert_eq!(result.get_data(), expected);
    }

    #[rstest]
    #[case(&[1, 2, 3, 4], &[2, 4])]
    #[case(&[1], &[])]
    #[case(&[-2, 2, -4, 4], &[2, 4])]
    #[case(&[], &[])]
    fn test_filter_fn(#[case] input: &[i32], #[case] expected: &[i32]) {
        let array = PythonArray::new(input, &[input.len()]);
        let result = filter(&array, |&x| x > 0 && x % 2 == 0);
        assert_eq!(result.get_data(), expected);
    }
}
