#[cfg(test)]
mod tests_ops {
    use rstest::rstest;
    use python_array::prelude::*;
    
    #[rstest]
    #[case(PythonArray::new(&[1], &[1]), PythonArray::new(&[2], &[1]), PythonArray::new(&[1, 2], &[2]))]
    #[case(PythonArray::new(&[1, 2, 3], &[3]), PythonArray::new(&[4, 5, 6], &[3]), PythonArray::new(&[1, 2, 3, 4, 5, 6], &[6]))]
    fn test_add_op(
        #[case] arr_1: PythonArray<i32>,
        #[case] arr_2: PythonArray<i32>,
        #[case] expected: PythonArray<i32>,
    ) {
        assert_eq!(expected, arr_1 + arr_2);
    }
    
    #[rstest]
    #[case(PythonArray::new(&[1], &[1]), 3, PythonArray::new(&[1, 1, 1], &[3]))]
    #[case(PythonArray::new(&[1, 2, 3], &[3]), 2, PythonArray::new(&[1, 2, 3, 1, 2, 3], &[6]))]
    fn test_mul_op(
        #[case] arr: PythonArray<i32>,
        #[case] mul: usize,
        #[case] expected: PythonArray<i32>,
    ) {
        assert_eq!(expected, arr * mul);
    }

    #[rstest]
    #[should_panic(expected = "not implemented")]
    fn unimplemented_test_sub_op() {
        let _ = PythonArray::new(&[1], &[1]) - PythonArray::new(&[1], &[1]);
    }

    #[rstest]
    #[should_panic(expected = "not implemented")]
    fn unimplemented_test_mul_op() {
        let _ = PythonArray::new(&[1], &[1]) * PythonArray::new(&[1], &[1]);
    }

    #[rstest]
    #[case(PythonArray::new(&[1], &[1]), 3, false)]
    #[case(PythonArray::new(&[1, 2, 3], &[3]), 2, true)]
    fn test_in_op(
        #[case] arr: PythonArray<i32>,
        #[case] element: i32,
        #[case] expected: bool,
    ) {
        assert_eq!(expected, element._in(&arr));
    }
}
