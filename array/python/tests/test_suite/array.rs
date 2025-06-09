use rstest::rstest;
use python_array::prelude::*;

#[rstest]
fn test_new_empty() {
    let arr = PythonArray::<i32>::empty();
    assert_eq!(arr.len(), 0);
    assert_eq!(arr.get_shape().len(), 1);
}

#[rstest]
fn test_new_1d() {
    let arr = PythonArray::new(&[1., 2., 3.], &[3]);
    assert_eq!(arr.len(), 3);
    assert_eq!(arr.get_shape().len(), 1);
}

#[rstest]
fn test_new_2d() {
    let arr = PythonArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    assert_eq!(arr.len(), 6);
    assert_eq!(arr.get_shape().len(), 2);
}

#[rstest]
fn test_flatten() {
    let arr = PythonArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    assert_eq!(arr.flatten().get_shape().len(), 1);
    assert_eq!(arr.flatten().get_shape()[0], 6);
}
