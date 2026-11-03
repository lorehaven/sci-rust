//! What the Python comparison cannot say: the Rust-side API, panics and conversions.

use python_array::prelude::*;

#[test]
#[should_panic(expected = "list index out of range")]
fn index_out_of_range_panics() {
    let a = list![1, 2, 3];
    let _ = a[3];
}

#[test]
fn index_mut_and_negative() {
    let mut a = list![1, 2, 3];
    a[-1] = 9;
    a[0] += 1;
    assert_eq!(a, [2, 2, 9]);
}

#[test]
fn error_messages_are_pythons() {
    let mut a = list![1, 2, 3];
    assert_eq!(
        a.remove(&9).unwrap_err().to_string(),
        "ValueError: list.remove(x): x not in list"
    );
    assert_eq!(
        a.pop_at(7).unwrap_err().to_string(),
        "IndexError: pop index out of range"
    );
    assert_eq!(
        list![0; 0].pop().unwrap_err().message(),
        "pop from empty list"
    );
    assert_eq!(
        a.set(5, 0).unwrap_err().message(),
        "list assignment index out of range"
    );
    assert_eq!(
        a.slice(Slice::all().by(0)).unwrap_err().message(),
        "slice step cannot be zero"
    );
    assert_eq!(
        a.set_slice(Slice::all().by(2), [1, 2, 3])
            .unwrap_err()
            .message(),
        "attempt to assign sequence of size 3 to extended slice of size 2"
    );
}

#[test]
fn collects_extends_and_iterates() {
    let mut a: PythonArray<i32> = (1..4).collect();
    a.extend([4, 5]);
    Extend::extend(&mut a, [6]);
    let doubled: Vec<i32> = a.iter().map(|x| x * 2).collect();
    assert_eq!(doubled, [2, 4, 6, 8, 10, 12]);
    for x in &mut a {
        *x += 1;
    }
    assert_eq!(a.into_iter().sum::<i32>(), 27);
}

#[test]
fn holds_any_element_type() {
    let a = list![String::from("x"), String::from("y")];
    assert_eq!(a.repr(), "['x', 'y']");
    assert_eq!(a.to_string(), "['x', 'y']");
    let b = list![(1, true), (2, false)];
    assert!(b.contains(&(2, false)));
}

#[test]
fn conversions() {
    let v = vec![1, 2, 3];
    let a = PythonArray::from(v.clone());
    assert_eq!(a, v);
    assert_eq!(Vec::from(a.clone()), v);
    assert_eq!(PythonArray::from_slice(&v), a);
    assert_eq!(PythonArray::from([1, 2, 3]), a);
    assert_eq!(a.len(), 3);
    assert!(!a.is_empty());
    assert_eq!(format!("{a:?}"), "[1, 2, 3]");
}

#[test]
fn macro_forms() {
    let rep = list![7; 3];
    assert_eq!(rep, [7, 7, 7]);
    let empty: PythonArray<u8> = list![];
    assert!(empty.is_empty());
    assert_eq!(list![1, 2, 3,], [1, 2, 3]);
}

#[test]
fn in_operator() {
    assert!(2._in(&list![1, 2, 3]));
    assert!(!5._in(&list![1, 2, 3]));
}

#[test]
fn nan_sorts_like_python() {
    // Python's sort uses only `<`: with a NaN present the order is whatever that gives, but the sort must not panic
    let mut a = list![2.0, f64::NAN, 1.0];
    a.sort(false);
    assert_eq!(a.len(), 3);
}
