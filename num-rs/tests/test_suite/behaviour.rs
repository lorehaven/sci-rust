//! What the NumPy comparison cannot say: complex numbers, `top_k` (newer than the NumPy the golden file is made with),
//! shared views and the Rust-side API.

use num_core::Complex;
use num_rs::prelude::*;

fn z(re: f64, im: f64) -> Complex<f64> {
    Complex { re, im }
}

#[test]
fn complex_parts_and_conjugate() {
    let a = array(vec![z(1.0, 2.0), z(3.0, -4.0)]);
    assert_eq!(a.real().to_vec(), [1.0, 3.0]);
    assert_eq!(a.imag().to_vec(), [2.0, -4.0]);
    assert_eq!(a.conj().imag().to_vec(), [-2.0, 4.0]);
}

#[test]
fn sort_complex_by_real_then_imaginary() {
    let a = array(vec![z(3.0, 1.0), z(1.0, 2.0), z(1.0, 1.0)]);
    let s = sort_complex(&a).unwrap().to_vec();
    assert_eq!(s, [z(1.0, 1.0), z(1.0, 2.0), z(3.0, 1.0)]);
}

#[test]
fn top_k_largest_and_smallest() {
    let a = array2(vec![vec![1_i64, 2, 3, 4], vec![4, 3, 2, 1]]).unwrap();
    let (values, indices) = top_k(&a, 2, -1, true).unwrap();
    assert_eq!(values.to_vec(), [4, 3, 4, 3]);
    assert_eq!(indices.to_vec(), [3, 2, 0, 1]);
    let (values, indices) = top_k(&a, 2, 0, true).unwrap();
    assert_eq!(values.to_vec(), [4, 3, 3, 4, 1, 2, 2, 1]);
    assert_eq!(indices.to_vec(), [1, 1, 0, 0, 0, 0, 1, 1]);
    let (values, indices) = top_k(&a, 2, 1, false).unwrap();
    assert_eq!(values.to_vec(), [1, 2, 1, 2]);
    assert_eq!(indices.to_vec(), [0, 1, 3, 2]);
}

#[test]
fn top_k_puts_nan_last_and_checks_k() {
    let a = array(vec![1.0, 2.0, 3.0, f64::NAN]);
    let (values, indices) = top_k(&a, 2, -1, true).unwrap();
    assert_eq!(values.to_vec(), [3.0, 2.0]);
    assert_eq!(indices.to_vec(), [2, 1]);
    assert!(top_k(&a, 5, -1, true).is_err());
}

#[test]
fn views_share_the_buffer_and_clones_do_not() {
    let a = arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap();
    let v = a.view();
    let c = a.clone();
    a.set(&[0, 0], 99).unwrap();
    assert_eq!(v.get(&[0, 0]).unwrap(), 99);
    assert_eq!(c.get(&[0, 0]).unwrap(), 0);
    assert!(a.shares_memory_with(&v) && !a.shares_memory_with(&c));
}

#[test]
fn error_messages_are_numpys() {
    let a = arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap();
    assert_eq!(
        a.get(&[2, 0]).unwrap_err().to_string(),
        "IndexError: index 2 is out of bounds for axis 0 with size 2"
    );
    assert_eq!(
        a.reshape(&[4, 2]).unwrap_err().message(),
        "cannot reshape array of size 6 into shape (4, 2)"
    );
    assert_eq!(
        a.sum(Some(2)).unwrap_err().to_string(),
        "AxisError: axis 2 is out of bounds for array of dimension 2"
    );
}

#[test]
#[should_panic(expected = "ValueError")]
fn operators_panic_on_shapes_that_do_not_broadcast() {
    let a = arange(0_i64, 3, 1).unwrap();
    let b = arange(0_i64, 4, 1).unwrap();
    let _ = &a + &b;
}

#[test]
fn nested_lists() {
    let a = arange(0_i64, 4, 1).unwrap().reshape(&[2, 2]).unwrap();
    assert_eq!(
        a.tolist(),
        Nested::List(vec![
            Nested::List(vec![Nested::Item(0), Nested::Item(1)]),
            Nested::List(vec![Nested::Item(2), Nested::Item(3)]),
        ])
    );
}

#[test]
fn diagonal_is_a_writable_view() {
    let m = arange(0_i64, 9, 1).unwrap().reshape(&[3, 3]).unwrap();
    diagonal(&m, 0, 0, 1).unwrap().fill(0).unwrap();
    assert_eq!(m.to_vec(), [0, 1, 2, 3, 0, 5, 6, 7, 0]);
}

#[test]
fn files_round_trip() {
    let dir = std::env::temp_dir().join(format!("num-rs-io-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = array(vec![1.5_f64, -2.0, 3.25]);
    let (bin, txt) = (dir.join("a.bin"), dir.join("a.txt"));
    a.tofile(&bin, "").unwrap();
    assert_eq!(
        fromfile::<f64>(&bin, None, "", 0).unwrap().to_vec(),
        a.to_vec()
    );
    assert_eq!(
        fromfile::<f64>(&bin, Some(2), "", 8).unwrap().to_vec(),
        [-2.0, 3.25]
    );
    a.tofile(&txt, ",").unwrap();
    assert_eq!(std::fs::read_to_string(&txt).unwrap(), "1.5,-2,3.25");
    assert_eq!(
        fromfile::<f64>(&txt, None, ",", 0).unwrap().to_vec(),
        a.to_vec()
    );
    std::fs::write(&txt, "1 2\n3 4\n").unwrap();
    assert_eq!(
        loadtxt::<i32>(&txt, &LoadTxt::default()).unwrap().shape(),
        [2, 2]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn missing_file_is_an_os_error() {
    let e = fromfile::<f64>("/nonexistent/num-rs", None, "", 0).unwrap_err();
    assert_eq!(e.kind().name(), "OSError");
}

#[test]
fn complex_bytes_and_swap() {
    let a = array(vec![z(1.0, -2.0)]);
    let back = frombuffer::<Complex<f64>>(&a.tobytes(), None, 0).unwrap();
    assert_eq!(back.to_vec(), a.to_vec());
    assert_eq!(
        a.byteswap(false).unwrap().byteswap(false).unwrap().to_vec(),
        a.to_vec()
    );
}

#[test]
fn data_is_the_whole_buffer() {
    let a = arange(0_i64, 6, 1).unwrap();
    assert_eq!(
        a.slice(&[Idx::range(2, 4)]).unwrap().data(),
        [0, 1, 2, 3, 4, 5]
    );
}

#[test]
fn complex_logic_and_kinds() {
    let a = array(vec![z(1.0, 0.0), z(1.0, 2.0)]);
    assert_eq!(iscomplex(&a).to_vec(), [false, true]);
    assert_eq!(isreal(&a).to_vec(), [true, false]);
    assert!(iscomplexobj(&a) && !isrealobj(&a));
    assert_eq!(
        isnan(&array(vec![z(f64::NAN, 0.0), z(1.0, 1.0)])).to_vec(),
        [true, false]
    );
    assert_eq!(logical_not(&a).to_vec(), [false, false]);
}

#[test]
fn complex_arithmetic_through_operators() {
    let a = array(vec![z(1.0, 1.0)]);
    let b = array(vec![z(2.0, -1.0)]);
    assert_eq!((&a + &b).to_vec(), [z(3.0, 0.0)]);
    assert_eq!((&a * &b).to_vec(), [z(3.0, 1.0)]);
    assert_eq!((&a / &b).to_vec().len(), 1);
    assert_eq!((-&a).to_vec(), [z(-1.0, -1.0)]);
}

#[test]
fn operators_with_unequal_types_use_the_common_type() {
    let a = array(vec![1_i32, 2]);
    let b = array(vec![0.5_f64, 0.5]);
    let c: NdArray<f64> = &a + &b;
    assert_eq!(c.to_vec(), [1.5, 2.5]);
    let d: NdArray<f64> = &a / &array(vec![2_i32, 2]);
    assert_eq!(d.to_vec(), [0.5, 1.0]);
}

#[test]
fn statistics_of_integers_are_floats() {
    let a = array(vec![1_i32, 2, 3, 4]);
    let m: NdArray<f64> = mean(&a, None).unwrap();
    assert_eq!(m.item().unwrap(), 2.5);
    assert_eq!(median(&a, None).unwrap().item().unwrap(), 2.5);
}
