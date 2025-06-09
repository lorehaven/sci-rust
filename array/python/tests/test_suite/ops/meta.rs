#[cfg(test)]
mod tests {
    use rstest::*;
    use python_array::prelude::*;

    #[fixture]
    fn empty_array() -> PythonArray<i32> {
        PythonArray::new(&[], &[0])
    }

    #[fixture]
    fn simple_array() -> PythonArray<i32> {
        PythonArray::new(&[1, 2, 3, 4], &[4])
    }

    #[fixture]
    fn unsorted_array() -> PythonArray<i32> {
        PythonArray::new(&[3, 4, 2, 1], &[4])
    }

    #[fixture]
    fn duplicate_array() -> PythonArray<i32> {
        PythonArray::new(&[1, 2, 2, 3, 3, 3], &[6])
    }

    // append tests
    #[rstest]
    #[case(&1, vec![1, 2, 3, 4, 1])]
    #[case(&5, vec![1, 2, 3, 4, 5])]
    fn test_append(
        #[from(simple_array)] mut array: PythonArray<i32>,
        #[case] item: &i32,
        #[case] expected: Vec<i32>,
    ) {
        array.append(item);
        assert_eq!(array.get_data(), &expected);
    }

    // extend tests
    #[rstest]
    #[case(PythonArray::new(&[5, 6], &[2]), vec![1, 2, 3, 4, 5, 6])]
    #[case(PythonArray::new(&[], &[0]), vec![1, 2, 3, 4])]
    fn test_extend(
        #[from(simple_array)] mut array: PythonArray<i32>,
        #[case] items: PythonArray<i32>,
        #[case] expected: Vec<i32>,
    ) {
        array.extend(&items);
        assert_eq!(array.get_data(), &expected);
    }

    // insert tests
    #[rstest]
    #[case(0, &5, vec![5, 1, 2, 3, 4])]
    #[case(2, &5, vec![1, 2, 5, 3, 4])]
    #[case(4, &5, vec![1, 2, 3, 4, 5])]
    fn test_insert(
        #[from(simple_array)] mut array: PythonArray<i32>,
        #[case] idx: usize,
        #[case] item: &i32,
        #[case] expected: Vec<i32>,
    ) {
        array.insert(idx, item);
        assert_eq!(array.get_data(), &expected);
    }

    // remove tests
    #[rstest]
    #[case(0, vec![2, 3, 4])]
    #[case(2, vec![1, 2, 4])]
    #[case(3, vec![1, 2, 3])]
    fn test_remove(
        #[from(simple_array)] mut array: PythonArray<i32>,
        #[case] idx: usize,
        #[case] expected: Vec<i32>,
    ) {
        array.remove(idx);
        assert_eq!(array.get_data(), &expected);
    }

    // del tests
    #[rstest]
    #[case(0, vec![2, 3, 4])]
    #[case(-1, vec![1, 2, 3])]
    #[case(-2, vec![1, 2, 4])]
    fn test_del(
        #[from(simple_array)] mut array: PythonArray<i32>,
        #[case] idx: i32,
        #[case] expected: Vec<i32>,
    ) {
        array.del(idx);
        assert_eq!(array.get_data(), &expected);
    }

    // pop tests
    #[rstest]
    fn test_pop(#[from(simple_array)] mut array: PythonArray<i32>) {
        assert_eq!(array.pop(), Some(4));
        assert_eq!(array.get_data(), &[1, 2, 3]);
    }

    // contains tests
    #[rstest]
    #[case(&1, true)]
    #[case(&5, false)]
    fn test_contains(
        #[from(simple_array)] array: PythonArray<i32>,
        #[case] item: &i32,
        #[case] expected: bool,
    ) {
        assert_eq!(array.contains(item), expected);
    }

    // copy tests
    #[rstest]
    fn test_copy(#[from(simple_array)] array: PythonArray<i32>) {
        let copied = array.copy();
        assert_eq!(copied.get_data(), array.get_data());
        assert_eq!(copied.get_shape(), array.get_shape());
    }

    // clear tests
    #[rstest]
    fn test_clear(#[from(simple_array)] mut array: PythonArray<i32>) {
        array.clear();
        assert!(array.get_data().is_empty());
    }

    // index tests
    #[rstest]
    #[case(0, Some(1))]
    #[case(-1, Some(4))]
    #[case(-4, Some(1))]
    #[case(4, None)]
    #[case(-5, None)]
    fn test_index(
        #[from(simple_array)] mut array: PythonArray<i32>,
        #[case] idx: i32,
        #[case] expected: Option<i32>,
    ) {
        assert_eq!(array.index(idx), expected);
    }

    // count tests
    #[rstest]
    #[case(&1, 1)]
    #[case(&2, 2)]
    #[case(&3, 3)]
    #[case(&4, 0)]
    fn test_count(
        #[from(duplicate_array)] mut array: PythonArray<i32>,
        #[case] item: &i32,
        #[case] expected: usize,
    ) {
        assert_eq!(array.count(item), expected);
    }

    // sort tests
    #[rstest]
    #[case(false, vec![1, 2, 3, 4])]
    #[case(true, vec![4, 3, 2, 1])]
    fn test_sort(
        #[from(simple_array)] mut array: PythonArray<i32>,
        #[case] reverse: bool,
        #[case] expected: Vec<i32>,
    ) {
        array.sort(reverse);
        assert_eq!(array.get_data(), &expected);
    }

    // sorted tests
    #[rstest]
    #[case(false, vec![1, 2, 3, 4])]
    #[case(true, vec![4, 3, 2, 1])]
    fn test_sorted(
        #[from(unsorted_array)] mut array: PythonArray<i32>,
        #[case] reverse: bool,
        #[case] expected: Vec<i32>,
    ) {
        let sorted = array.sorted(reverse);
        assert_eq!(sorted.get_data(), &expected);
        assert_ne!(array.get_data(), &expected); // Original should be unchanged
    }

    // sort_by tests
    #[rstest]
    #[case(false, vec![1, 2, 3, 4])]
    #[case(true, vec![4, 3, 2, 1])]
    fn test_sort_by(
        #[from(simple_array)] mut array: PythonArray<i32>,
        #[case] reverse: bool,
        #[case] expected: Vec<i32>,
    ) {
        array.sort_by(|x| *x, reverse);
        assert_eq!(array.get_data(), &expected);
    }

    // sorted_by tests
    #[rstest]
    #[case(false, vec![1, 2, 3, 4])]
    #[case(true, vec![4, 3, 2, 1])]
    fn test_sorted_by(
        #[from(unsorted_array)] mut array: PythonArray<i32>,
        #[case] reverse: bool,
        #[case] expected: Vec<i32>,
    ) {
        let sorted = array.sorted_by(|x| *x, reverse);
        assert_eq!(sorted.get_data(), &expected);
        assert_ne!(array.get_data(), &expected); // Original should be unchanged
    }

    // len tests
    #[rstest]
    fn test_len(
        #[from(empty_array)] empty: PythonArray<i32>,
        #[from(simple_array)] simple: PythonArray<i32>,
    ) {
        assert_eq!(len(&empty), 0);
        assert_eq!(len(&simple), 4);
    }
}
