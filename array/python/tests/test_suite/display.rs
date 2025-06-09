use python_array::prelude::*;

#[test]
fn test_empty_array_display() {
    let array: PythonArray<i32> = PythonArray::empty();
    assert_eq!(array.to_string(), "[]");
}

#[test]
fn test_1d_array_display() {
    let array = PythonArray::new(&[1, 2, 3], &[3]);
    assert_eq!(array.to_string(), "[1, 2, 3]");
}

#[test]
fn test_2d_array_display() {
    let array = PythonArray::new(&[1, 2, 3, 4], &[2, 2]);
    assert_eq!(array.to_string(), "[[1, 2], [3, 4]]");
}

#[test]
fn test_2d_array_irregular_display() {
    let array = PythonArray::new(&[1, 2, 3, 4, 5, 6, 7, 8], &[2, 4]);
    assert_eq!(array.to_string(), "[[1, 2, 3, 4], [5, 6, 7, 8]]");
}

#[test]
fn test_3d_array_display() {
    let array = PythonArray::new(&[1, 2, 3, 4, 5, 6, 7, 8], &[2, 2, 2]);
    assert_eq!(array.to_string(), "[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]");
}
