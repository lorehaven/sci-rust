//! `iterators` against NumPy: the cases of `tests/golden/cases/iterators.py`.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::prelude::*;
use python_array::prelude::PyRepr;

pub type Case = (&'static str, Box<dyn Fn() -> String>);

/// `tolist()` of an array, as Python prints it.
fn rep<T: PyRepr + Clone>(a: &NdArray<T>) -> String {
    fn level<T: PyRepr>(shape: &[usize], data: &[T], at: &mut usize) -> String {
        match shape {
            [] => {
                *at += 1;
                data[*at - 1].py_repr()
            }
            [n, rest @ ..] => {
                let items: Vec<String> = (0..*n).map(|_| level(rest, data, at)).collect();
                format!("[{}]", items.join(", "))
            }
        }
    }
    level(a.shape(), &a.to_vec(), &mut 0)
}

fn arr<T: PyRepr + Clone>(r: Result<NdArray<T>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
}

fn name<T>(r: Result<T>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |_| "no error".into())
}

fn f(items: &[f64]) -> NdArray<f64> {
    NdArray::from_values(items.to_vec())
}

pub fn cases() -> Vec<Case> {
    vec![
        (
            "iter_flat_list",
            Box::new(|| {
                format!(
                    "{:?}",
                    arange(0_i64, 24, 1)
                        .unwrap()
                        .reshape(&[2, 3, 4])
                        .unwrap()
                        .flat()
                        .take(5)
                        .collect::<Vec<_>>()
                )
            }),
        ),
        (
            "iter_flat_getitem",
            Box::new(|| {
                let it = arange(0_i64, 24, 1)
                    .unwrap()
                    .reshape(&[2, 3, 4])
                    .unwrap()
                    .flat();
                format!(
                    "[{}, {}, {}]",
                    it.get(0).unwrap(),
                    it.get(-1).unwrap(),
                    it.get(13).unwrap()
                )
            }),
        ),
        (
            "iter_flat_out_of_range",
            Box::new(|| {
                name(
                    arange(0_i64, 24, 1)
                        .unwrap()
                        .reshape(&[2, 3, 4])
                        .unwrap()
                        .flat()
                        .get(24),
                )
            }),
        ),
        (
            "iter_flat_slice",
            Box::new(|| {
                rep(&arange(0_i64, 24, 1)
                    .unwrap()
                    .reshape(&[2, 3, 4])
                    .unwrap()
                    .flat()
                    .slice(Some(2), Some(20), Some(5))
                    .unwrap())
            }),
        ),
        (
            "iter_flat_slice_negative",
            Box::new(|| {
                rep(&arange(0_i64, 24, 1)
                    .unwrap()
                    .reshape(&[2, 3, 4])
                    .unwrap()
                    .flat()
                    .slice(None, None, Some(-7))
                    .unwrap())
            }),
        ),
        (
            "iter_flat_setitem",
            Box::new(|| {
                let a = arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap();
                a.flat().set(4, 99).unwrap();
                rep(&a)
            }),
        ),
        (
            "iter_flat_assign_all",
            Box::new(|| {
                let a = zeros::<i64>(&[2, 3]);
                a.flat().assign_all(&[1, 2]).unwrap();
                rep(&a)
            }),
        ),
        (
            "iter_flat_copy_independent",
            Box::new(|| {
                let a = arange(0_i64, 4, 1).unwrap();
                let c = a.flat().copy();
                c.set(&[0], 9).unwrap();
                format!("[{}, {}]", rep(&a), rep(&c))
            }),
        ),
        (
            "iter_flat_index_coords",
            Box::new(|| {
                let mut it = arange(0_i64, 24, 1)
                    .unwrap()
                    .reshape(&[2, 3, 4])
                    .unwrap()
                    .flat();
                for _ in 0..5 {
                    it.next();
                }
                format!("[{}, {:?}]", it.index(), it.coords())
            }),
        ),
        (
            "iter_flat_len",
            Box::new(|| {
                arange(0_i64, 24, 1)
                    .unwrap()
                    .reshape(&[2, 3, 4])
                    .unwrap()
                    .flat()
                    .len()
                    .to_string()
            }),
        ),
        (
            "iter_flat_noncontiguous",
            Box::new(|| {
                format!(
                    "{:?}",
                    arange(0_i64, 6, 1)
                        .unwrap()
                        .reshape(&[2, 3])
                        .unwrap()
                        .t()
                        .flat()
                        .collect::<Vec<_>>()
                )
            }),
        ),
        (
            "iter_ndindex",
            Box::new(|| format!("{:?}", NdIndex::new(&[2, 3]).collect::<Vec<_>>())),
        ),
        (
            "iter_ndindex_3d",
            Box::new(|| format!("{:?}", NdIndex::new(&[2, 1, 2]).collect::<Vec<_>>())),
        ),
        (
            "iter_ndindex_empty",
            Box::new(|| format!("{:?}", NdIndex::new(&[2, 0]).collect::<Vec<_>>())),
        ),
        (
            "iter_ndindex_scalar",
            Box::new(|| format!("{:?}", NdIndex::new(&[]).collect::<Vec<_>>())),
        ),
        (
            "iter_ndenumerate",
            Box::new(|| {
                format!(
                    "[{}]",
                    Ndenumerate::new(&arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap())
                        .map(|(i, v)| format!("[{:?}, {v}]", i))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "iter_broadcast_shape",
            Box::new(|| {
                let (x, y) = (
                    arange(0_i64, 3, 1).unwrap().reshape(&[3, 1]).unwrap(),
                    arange(0_i64, 4, 1).unwrap(),
                );
                let b = Broadcast::new(&[&x, &y]).unwrap();
                format!(
                    "[{:?}, {}, {}, {}, {}]",
                    b.shape(),
                    b.ndim(),
                    b.ndim(),
                    b.size(),
                    b.numiter()
                )
            }),
        ),
        (
            "iter_broadcast_pairs",
            Box::new(|| {
                let (x, y) = (
                    arange(0_i64, 2, 1).unwrap().reshape(&[2, 1]).unwrap(),
                    arange(0_i64, 3, 1).unwrap(),
                );
                format!(
                    "[{}]",
                    Broadcast::new(&[&x, &y])
                        .unwrap()
                        .map(|p| format!("[{}, {}]", p[0], p[1]))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }),
        ),
        (
            "iter_broadcast_index",
            Box::new(|| {
                let x = arange(0_i64, 2, 1).unwrap();
                let mut b = Broadcast::new(&[&x, &x]).unwrap();
                b.next();
                b.next();
                b.index().to_string()
            }),
        ),
        (
            "iter_broadcast_mismatch",
            Box::new(|| name(Broadcast::new(&[&zeros::<f64>(&[3]), &zeros::<f64>(&[4])]))),
        ),
        (
            "iter_broadcast_reset",
            Box::new(|| {
                let x = arange(0_i64, 3, 1).unwrap();
                let mut b = Broadcast::new(&[&x, &x]).unwrap();
                b.next();
                b.reset();
                b.index().to_string()
            }),
        ),
        (
            "iter_arrayterator_blocks",
            Box::new(|| {
                format!(
                    "[{}]",
                    Arrayterator::new(
                        &arange(0_i64, 60, 1).unwrap().reshape(&[3, 4, 5]).unwrap(),
                        Some(7)
                    )
                    .blocks()
                    .iter()
                    .map(|b| rep(b))
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "iter_arrayterator_default",
            Box::new(|| {
                format!(
                    "[{}]",
                    Arrayterator::new(
                        &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(),
                        None
                    )
                    .blocks()
                    .iter()
                    .map(|b| rep(b))
                    .collect::<Vec<_>>()
                    .join(", ")
                )
            }),
        ),
        (
            "iter_arrayterator_shape",
            Box::new(|| {
                format!(
                    "{:?}",
                    Arrayterator::new(
                        &arange(0_i64, 60, 1).unwrap().reshape(&[3, 4, 5]).unwrap(),
                        Some(7)
                    )
                    .shape()
                )
            }),
        ),
        (
            "iter_arrayterator_flat",
            Box::new(|| {
                format!(
                    "{:?}",
                    Arrayterator::new(
                        &arange(0_i64, 30, 1).unwrap().reshape(&[2, 3, 5]).unwrap(),
                        Some(4)
                    )
                    .flat()
                )
            }),
        ),
        (
            "iter_arrayterator_sub",
            Box::new(|| {
                let it = Arrayterator::new(
                    &arange(0_i64, 60, 1).unwrap().reshape(&[3, 4, 5]).unwrap(),
                    Some(6),
                )
                .sub(&[
                    (Some(1), Some(3), None),
                    (None, None, Some(2)),
                    (Some(1), Some(4), None),
                ]);
                format!("[{:?}, {}]", it.shape(), rep(&it.to_array()))
            }),
        ),
        (
            "iter_numpyversion_2.5.4",
            Box::new(|| {
                let v = NumpyVersion::new("2.5.4").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_2.6.0.dev0+git20260101",
            Box::new(|| {
                let v = NumpyVersion::new("2.6.0.dev0+git20260101").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_1.9.0rc1",
            Box::new(|| {
                let v = NumpyVersion::new("1.9.0rc1").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_1.9.0",
            Box::new(|| {
                let v = NumpyVersion::new("1.9.0").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_2.0.0b2",
            Box::new(|| {
                let v = NumpyVersion::new("2.0.0b2").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_1.19.0a1",
            Box::new(|| {
                let v = NumpyVersion::new("1.19.0a1").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_2.5.4.dev0",
            Box::new(|| {
                let v = NumpyVersion::new("2.5.4.dev0").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_10.0.1",
            Box::new(|| {
                let v = NumpyVersion::new("10.0.1").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_1.2.3rc10",
            Box::new(|| {
                let v = NumpyVersion::new("1.2.3rc10").unwrap();
                format!(
                    "[{}, {}, {}, '{}', {}, '{}']",
                    v.major,
                    v.minor,
                    v.bugfix,
                    v.pre_release,
                    v.is_devversion.py_repr(),
                    v.version
                )
            }),
        ),
        (
            "iter_numpyversion_cmp_1.9.0_1.8.2",
            Box::new(|| {
                let (x, y) = (
                    NumpyVersion::new("1.9.0").unwrap(),
                    NumpyVersion::new("1.8.2").unwrap(),
                );
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    (x < y).py_repr(),
                    (x <= y).py_repr(),
                    (x == y).py_repr(),
                    (x > y).py_repr(),
                    (x >= y).py_repr(),
                    (x != y).py_repr()
                )
            }),
        ),
        (
            "iter_numpyversion_cmp_1.9.0_1.9.0rc1",
            Box::new(|| {
                let (x, y) = (
                    NumpyVersion::new("1.9.0").unwrap(),
                    NumpyVersion::new("1.9.0rc1").unwrap(),
                );
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    (x < y).py_repr(),
                    (x <= y).py_repr(),
                    (x == y).py_repr(),
                    (x > y).py_repr(),
                    (x >= y).py_repr(),
                    (x != y).py_repr()
                )
            }),
        ),
        (
            "iter_numpyversion_cmp_1.9.0rc1_1.9.0rc2",
            Box::new(|| {
                let (x, y) = (
                    NumpyVersion::new("1.9.0rc1").unwrap(),
                    NumpyVersion::new("1.9.0rc2").unwrap(),
                );
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    (x < y).py_repr(),
                    (x <= y).py_repr(),
                    (x == y).py_repr(),
                    (x > y).py_repr(),
                    (x >= y).py_repr(),
                    (x != y).py_repr()
                )
            }),
        ),
        (
            "iter_numpyversion_cmp_2.0.0.dev0_2.0.0",
            Box::new(|| {
                let (x, y) = (
                    NumpyVersion::new("2.0.0.dev0").unwrap(),
                    NumpyVersion::new("2.0.0").unwrap(),
                );
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    (x < y).py_repr(),
                    (x <= y).py_repr(),
                    (x == y).py_repr(),
                    (x > y).py_repr(),
                    (x >= y).py_repr(),
                    (x != y).py_repr()
                )
            }),
        ),
        (
            "iter_numpyversion_cmp_2.0.0b1_2.0.0a3",
            Box::new(|| {
                let (x, y) = (
                    NumpyVersion::new("2.0.0b1").unwrap(),
                    NumpyVersion::new("2.0.0a3").unwrap(),
                );
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    (x < y).py_repr(),
                    (x <= y).py_repr(),
                    (x == y).py_repr(),
                    (x > y).py_repr(),
                    (x >= y).py_repr(),
                    (x != y).py_repr()
                )
            }),
        ),
        (
            "iter_numpyversion_cmp_1.2.3_1.2.3",
            Box::new(|| {
                let (x, y) = (
                    NumpyVersion::new("1.2.3").unwrap(),
                    NumpyVersion::new("1.2.3").unwrap(),
                );
                format!(
                    "[{}, {}, {}, {}, {}, {}]",
                    (x < y).py_repr(),
                    (x <= y).py_repr(),
                    (x == y).py_repr(),
                    (x > y).py_repr(),
                    (x >= y).py_repr(),
                    (x != y).py_repr()
                )
            }),
        ),
        (
            "iter_numpyversion_bad",
            Box::new(|| name(NumpyVersion::new("1.x"))),
        ),
    ]
}
