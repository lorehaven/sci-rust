use fortran_array::FortranArray;
use rstest::rstest;

#[rstest]
fn test_print_1d() {
    let arr = FortranArray::new(&[1., 2., 3.], &[3]);
    assert_eq!(arr.to_string(), "1.00 2.00 3.00");
    assert_eq!(format!("{arr:.0}"), "1 2 3");
}

#[rstest]
fn test_print_2d() {
    let arr = FortranArray::new(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    assert_eq!(arr.to_string(), "1.00 2.00 3.00 4.00 5.00 6.00");
    assert_eq!(format!("{arr:.0}"), "1 2 3 4 5 6");
    assert_eq!(format!("{arr:#.0}"), "1 3 5\n2 4 6");
}

#[rstest]
fn test_empty_array() {
    let arr = FortranArray::<i32>::new(&[], &[]);
    assert_eq!(arr.to_string(), "");
}
