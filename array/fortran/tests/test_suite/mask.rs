use fortran_array::prelude::*;
use rstest::rstest;

#[rstest]
fn test_pack_basic() {
    let arr = FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let packed = arr.pack(|&x| x > 3.);
    assert_eq!(packed, vec![4., 5., 6.]);
}

#[rstest]
fn test_pack_none() {
    let arr = FortranArray::new(&[1., 2., 3.], &[3]);
    let packed = arr.pack(|&x| x > 10.);
    assert_eq!(packed, Vec::<f64>::new());
}

#[rstest]
fn test_update_where_increment() {
    let mut arr = FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    arr.r#where(|&x| x > 3., |val| *val += 10.);
    let expected = vec![1., 2., 3., 14., 15., 16.];
    assert_eq!(arr.get_data(), expected);
}

#[rstest]
fn test_update_where_set_zero() {
    let mut arr = FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    arr.r#where(|&x| x % 2. == 0., |val| *val = 0.);
    let expected = vec![1., 0., 3., 0., 5., 0.];
    assert_eq!(arr.get_data(), expected);
}

#[rstest]
fn test_update_where_no_match() {
    let mut arr = FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let before = arr.get_data().to_vec();
    arr.r#where(|&x| x > 10., |val| *val = 0.);
    assert_eq!(arr.get_data(), before);
}
