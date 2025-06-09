use num_traits::{One, Zero};
use python_array::prelude::*;

#[test]
fn test_zero() {
    let array: PythonArray<i32> = PythonArray::zero();
    assert_eq!(array.to_string(), "[0]");
}

#[test]
fn test_one() {
    let array: PythonArray<i32> = PythonArray::one();
    assert_eq!(array.to_string(), "[1]");
}
