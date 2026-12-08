//! Sorting, searching and counting: `argmax`, `partition`, `lexsort`, `searchsorted`, `unique`, `top_k`, ...

use std::cmp::Ordering;

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;
use num_core::{Complex, Zero};

/// `numpy.argmax(a, axis)`.
///
/// # Errors
/// See [`NdArray::argmax`].
pub fn argmax<T: Clone + PartialOrd + 'static>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<usize>> {
    a.argmax(axis)
}

/// `numpy.argmin(a, axis)`.
///
/// # Errors
/// See [`NdArray::argmin`].
pub fn argmin<T: Clone + PartialOrd + 'static>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<usize>> {
    a.argmin(axis)
}

/// `numpy.searchsorted(a, v, side)`: `right` puts equal values after the existing ones.
///
/// # Errors
/// See [`NdArray::searchsorted`].
pub fn searchsorted<T: Clone + PartialOrd>(
    a: &NdArray<T>,
    v: &NdArray<T>,
    right: bool,
) -> Result<NdArray<usize>> {
    a.searchsorted(v, right)
}

/// `numpy.count_nonzero(a, axis)`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn count_nonzero<T: Clone + Zero>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<usize>> {
    let (shape, rows) = a.lanes(axis)?;
    NdArray::from_vec(
        rows.iter()
            .map(|r| r.iter().filter(|x| !x.is_zero()).count())
            .collect(),
        &shape,
    )
}

/// `numpy.flatnonzero(a)`: the positions of the non-zero elements of the flattened array.
#[must_use]
pub fn flatnonzero<T: Clone + Zero>(a: &NdArray<T>) -> NdArray<usize> {
    NdArray::from_values(crate::indexing::nonzero_positions(&a.c_data()))
}

/// `numpy.extract(condition, arr)`: the elements of the flattened `arr` where the flattened condition holds.
///
/// # Errors
/// `IndexError` if the condition reaches past the end of `arr`.
pub fn extract<T: Clone>(condition: &NdArray<bool>, arr: &NdArray<T>) -> Result<NdArray<T>> {
    let values = arr.to_vec();
    let mut out = Vec::new();
    for (i, c) in condition.to_vec().into_iter().enumerate() {
        if c {
            out.push(values.get(i).cloned().ok_or_else(|| {
                NumError::index(format!(
                    "index {i} is out of bounds for axis 0 with size {}",
                    values.len()
                ))
            })?);
        }
    }
    Ok(NdArray::from_values(out))
}

fn check_kth(kth: isize, len: usize) -> Result<()> {
    let n = isize::try_from(len).unwrap_or(0);
    let k = if kth < 0 { kth + n } else { kth };
    if k < 0 || k >= n {
        return Err(NumError::value(format!(
            "kth(={kth}) out of bounds ({len})"
        )));
    }
    Ok(())
}

/// `numpy.partition(a, kth, axis)`: the element at `kth` is where a sort puts it, the ones before it are not greater and the
/// ones after it not smaller. (Here every lane is sorted, which satisfies that.)
///
/// # Errors
/// `ValueError` if `kth` is out of bounds; `AxisError`.
pub fn partition<T: Clone + PartialOrd + 'static>(
    a: &NdArray<T>,
    kth: isize,
    axis: isize,
) -> Result<NdArray<T>> {
    let ax = a.ndim().checked_sub(1).map(|_| axis);
    let ax = ax.ok_or_else(|| NumError::axis(axis, 0))?;
    let n = a.shape()[crate::ndarray::normalize_axis_public(ax, a.ndim())?];
    check_kth(kth, n)?;
    a.sorted(axis)
}

/// `numpy.argpartition(a, kth, axis)`.
///
/// # Errors
/// `ValueError` if `kth` is out of bounds; `AxisError`.
pub fn argpartition<T: Clone + PartialOrd + 'static>(
    a: &NdArray<T>,
    kth: isize,
    axis: isize,
) -> Result<NdArray<usize>> {
    let n = a.shape()[crate::ndarray::normalize_axis_public(axis, a.ndim())?];
    check_kth(kth, n)?;
    a.argsort(axis)
}

/// `numpy.lexsort(keys, axis)`: the order that sorts by the last key, ties by the one before it, and so on (stable).
///
/// # Errors
/// `ValueError` for no keys or keys of different shapes; `AxisError`.
pub fn lexsort<T: Clone + PartialOrd>(keys: &[&NdArray<T>], axis: isize) -> Result<NdArray<usize>> {
    let first = keys
        .first()
        .ok_or_else(|| NumError::value("need sequence of keys with len > 0 in lexsort"))?;
    if keys.iter().any(|k| k.shape() != first.shape()) {
        return Err(NumError::value("all keys need to be the same shape"));
    }
    let ax = crate::ndarray::normalize_axis_public(axis, first.ndim())?;
    let lanes: Vec<Vec<Vec<T>>> = keys
        .iter()
        .map(|k| {
            k.lanes(Some(isize::try_from(ax).unwrap_or(0)))
                .map(|(_, rows)| rows)
        })
        .collect::<Result<_>>()?;
    let n = first.shape()[ax];
    let mut order = Vec::new();
    for row in 0..lanes[0].len() {
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&i, &j| {
            for key in lanes.iter().rev() {
                match key[row][i].partial_cmp(&key[row][j]) {
                    Some(Ordering::Equal) | None => {}
                    Some(other) => return other,
                }
            }
            Ordering::Equal
        });
        order.extend(idx);
    }
    let mut shape = first.shape().to_vec();
    shape.remove(ax);
    shape.push(n);
    let last = isize::try_from(shape.len()).unwrap_or(1) - 1;
    NdArray::from_vec(order, &shape)?
        .moveaxis(&[last], &[isize::try_from(ax).unwrap_or(0)])
        .map(|m| m.copy())
}

/// `numpy.top_k(a, k, axis, largest, sorted)`: the `k` largest (or smallest) elements along an axis and where they were.
/// Ties keep their order in `a`; a NaN comes last in either mode.
///
/// # Errors
/// `ValueError` if `k` is more than the axis is long; `AxisError`.
pub fn top_k<T: Clone + PartialOrd>(
    a: &NdArray<T>,
    k: usize,
    axis: isize,
    largest: bool,
) -> Result<(NdArray<T>, NdArray<usize>)> {
    let ax = crate::ndarray::normalize_axis_public(axis, a.ndim())?;
    if k > a.shape()[ax] {
        return Err(NumError::value(format!(
            "k(={k}) out of bounds ({})",
            a.shape()[ax]
        )));
    }
    let unordered = |x: &T| x.partial_cmp(x).is_none();
    let rank = |x: &T, y: &T| match (unordered(x), unordered(y)) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => {
            let o = x.partial_cmp(y).unwrap_or(Ordering::Equal);
            if largest { o.reverse() } else { o }
        }
    };
    let indices = a.along_axis(ax, k, |lane| {
        let mut idx: Vec<usize> = (0..lane.len()).collect();
        idx.sort_by(|&i, &j| rank(&lane[i], &lane[j]));
        idx.truncate(k);
        idx
    })?;
    let values = crate::indexing::take_along_axis(a, &indices, axis)?;
    Ok((values, indices))
}

/// What [`unique`] finds.
#[derive(Clone, Debug, PartialEq)]
pub struct Unique<T> {
    /// The sorted distinct values.
    pub values: NdArray<T>,
    /// Where each first occurred in the flattened input.
    pub index: NdArray<usize>,
    /// For each element of the input (same shape), its position in `values`.
    pub inverse: NdArray<usize>,
    /// How often each value occurs.
    pub counts: NdArray<usize>,
}

/// `numpy.unique(ar, return_index, return_inverse, return_counts)` for the flattened array; all four are always worked out.
///
/// # Panics
/// Never: the arrays built here have the sizes they are given.
#[must_use]
pub fn unique<T: Clone + PartialOrd + 'static>(ar: &NdArray<T>) -> Unique<T> {
    unique_parts(ar, true, true)
}

/// [`unique`] without the arrays that are not wanted (they are left empty): the first occurrences, the inverse.
///
/// # Panics
/// Never: the arrays built here have the sizes they are given.
#[must_use]
pub(crate) fn unique_parts<T: Clone + PartialOrd + 'static>(
    ar: &NdArray<T>,
    want_index: bool,
    want_inverse: bool,
) -> Unique<T> {
    if let Some(mut done) = crate::radix_keys::unique(&ar.ravel(), want_index, want_inverse) {
        if want_inverse && ar.ndim() != 1 {
            // the inverse has the shape of the input
            done.inverse = NdArray::from_vec(done.inverse.to_vec(), ar.shape())
                .unwrap_or_else(|_| unreachable!("same size"));
        }
        return done;
    }
    unique_generic(ar, want_index, want_inverse)
}

/// [`unique_parts`] for any type that can be compared, by a stable comparison sort.
#[must_use]
pub(crate) fn unique_generic<T: Clone + PartialOrd>(
    ar: &NdArray<T>,
    want_index: bool,
    want_inverse: bool,
) -> Unique<T> {
    // the values travel with their positions, so that the sort reads memory in order (a stable sort keeps equal values in
    // the order of their positions, which makes the first of each the first occurrence)
    let mut pairs: Vec<(T, usize)> = ar
        .to_vec()
        .into_iter()
        .enumerate()
        .map(|(i, v)| (v, i))
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    let (mut values, mut index, mut counts) = (Vec::new(), Vec::new(), Vec::new());
    let mut inverse = vec![0; if want_inverse { pairs.len() } else { 0 }];
    for (v, i) in pairs {
        if values.last().is_some_and(|last: &T| *last == v) {
            *counts
                .last_mut()
                .unwrap_or_else(|| unreachable!("a value was pushed")) += 1;
        } else {
            values.push(v);
            if want_index {
                index.push(i);
            }
            counts.push(1);
        }
        if want_inverse {
            inverse[i] = values.len() - 1;
        }
    }
    Unique {
        values: NdArray::from_values(values),
        index: NdArray::from_values(index),
        inverse: if want_inverse {
            NdArray::from_vec(inverse, ar.shape()).unwrap_or_else(|_| unreachable!("same size"))
        } else {
            NdArray::from_values(Vec::new())
        },
        counts: NdArray::from_values(counts),
    }
}

/// `numpy.sort_complex(a)`: sorted along the last axis by real part, then imaginary part.
///
/// # Errors
/// `AxisError` for a zero-dimensional array.
pub fn sort_complex(a: &NdArray<Complex<f64>>) -> Result<NdArray<Complex<f64>>> {
    let ax = crate::ndarray::normalize_axis_public(-1, a.ndim())?;
    a.along_axis(ax, a.shape()[ax], |lane| {
        let mut v = lane.to_vec();
        v.sort_by(|x, y| {
            x.re.partial_cmp(&y.re)
                .unwrap_or(Ordering::Equal)
                .then(x.im.partial_cmp(&y.im).unwrap_or(Ordering::Equal))
        });
        v
    })
}

#[cfg(test)]
mod unique_tests {
    use super::*;

    #[test]
    fn unique_first_occurrence_counts_and_inverse() {
        let x = NdArray::from_values(vec![3, 1, 3, 2, 1, 3, 0, 2]);
        let u = unique(&x);
        assert_eq!(u.values.to_vec(), [0, 1, 2, 3]);
        assert_eq!(u.index.to_vec(), [6, 1, 3, 0]);
        assert_eq!(u.counts.to_vec(), [1, 2, 2, 3]);
        assert_eq!(u.inverse.to_vec(), [3, 1, 3, 2, 1, 3, 0, 2]);
        let empty: NdArray<f64> = NdArray::from_values(vec![]);
        assert!(unique(&empty).values.to_vec().is_empty());
        let one = NdArray::from_values(vec![-0.0, 0.0, 5.0]);
        let u = unique(&one);
        assert_eq!(u.counts.to_vec(), [2, 1]);
        assert_eq!(u.index.to_vec(), [0, 2]);
        // a matrix keeps its shape in the inverse
        let m = NdArray::from_vec(vec![2, 2, 1, 1, 2, 3], &[2, 3]).unwrap();
        let u = unique(&m);
        assert_eq!(u.inverse.shape(), [2, 3]);
        assert_eq!(u.inverse.to_vec(), [1, 1, 0, 0, 1, 2]);
        // many values, few distinct: positions and counts agree with a direct count
        let big = NdArray::from_values((0..5000_i64).map(|i| (i * 7919) % 37).collect());
        let u = unique(&big);
        assert_eq!(u.values.size(), 37);
        let data = big.to_vec();
        for (k, v) in u.values.to_vec().iter().enumerate() {
            assert_eq!(
                u.counts.to_vec()[k],
                data.iter().filter(|x| *x == v).count()
            );
            assert_eq!(
                u.index.to_vec()[k],
                data.iter().position(|x| x == v).unwrap()
            );
        }
    }
}

#[cfg(test)]
mod radix_path_tests {
    use super::*;
    use crate::sets::{unique_counts, unique_inverse, unique_values};

    fn pattern(n: usize, kind: usize) -> Vec<i64> {
        let mut s = 12345_u64 + kind as u64;
        (0..n)
            .map(|i| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let r = (s >> 33) as i64;
                match kind {
                    0 => r % 1000 - 500,          // small range: counted
                    1 => r - (1 << 30),           // 31 bits: a few passes
                    2 => (r << 20) ^ (r >> 3),    // wide: the top bits and runs
                    3 => i as i64,                // sorted
                    4 => (n - i) as i64,          // reversed
                    5 => (r % 5) * 1_000_000_007, // few distinct, wide
                    _ => i64::MIN + (r % 3),      // near the minimum
                }
            })
            .collect()
    }

    #[test]
    fn sort_argsort_and_unique_agree_with_the_comparison_sort() {
        for kind in 0..7 {
            for n in [1000, 1024, 1025, 4097, 30_000] {
                let v = pattern(n, kind);
                let a = NdArray::from_values(v.clone());
                let mut want = v.clone();
                want.sort();
                assert_eq!(
                    a.sorted(0).unwrap().to_vec(),
                    want,
                    "sort kind {kind} n {n}"
                );
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by_key(|&i| v[i]);
                assert_eq!(
                    a.argsort(0).unwrap().to_vec(),
                    order,
                    "argsort kind {kind} n {n}"
                );
                let u = unique(&a);
                let mut vals = want.clone();
                vals.dedup();
                assert_eq!(u.values.to_vec(), vals);
                assert_eq!(unique_values(&a).to_vec(), vals);
                let counts: Vec<usize> = vals
                    .iter()
                    .map(|x| v.iter().filter(|&y| y == x).count())
                    .collect();
                assert_eq!(u.counts.to_vec(), counts);
                assert_eq!(unique_counts(&a).1.to_vec(), counts);
                assert!(
                    u.inverse
                        .to_vec()
                        .iter()
                        .zip(&v)
                        .all(|(&g, x)| vals[g] == *x)
                );
                assert_eq!(unique_inverse(&a).1.to_vec(), u.inverse.to_vec());
                assert!(
                    u.index
                        .to_vec()
                        .iter()
                        .zip(&vals)
                        .all(|(&i, x)| v[i] == *x && !v[..i].contains(x))
                );
            }
        }
    }

    #[test]
    fn floats_keep_numpys_order() {
        let n = 5000;
        let mut state = 99_u64;
        let mut v: Vec<f64> = (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) % 4001) as f64 / 7.0 - 300.0
            })
            .collect();
        v[5] = f64::NAN;
        v[9] = f64::INFINITY;
        v[10] = f64::NEG_INFINITY;
        v[11] = 0.0;
        v[12] = -0.0;
        let a = NdArray::from_values(v.clone());
        // NaN last, equal values (and the two zeros) in the order of their positions
        let order = a.argsort(0).unwrap().to_vec();
        assert_eq!(*order.last().unwrap(), 5);
        let pos = |i: usize| order.iter().position(|&j| j == i).unwrap();
        assert!(pos(11) < pos(12));
        let sorted = a.sorted(0).unwrap().to_vec();
        assert!(
            sorted[n - 1].is_nan()
                && sorted[0] == f64::NEG_INFINITY
                && sorted[n - 2] == f64::INFINITY
        );
        // the same through f32 (widened for the sort)
        let f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        let fs = NdArray::from_values(f.clone()).sorted(0).unwrap().to_vec();
        assert!(fs[n - 1].is_nan() && fs[..n - 1].windows(2).all(|w| w[0] <= w[1]));
        let fo = NdArray::from_values(f).argsort(0).unwrap().to_vec();
        assert_eq!(*fo.last().unwrap(), 5);
        // unique of floats with NaN is left to the comparison sort (each NaN its own group, as before)
        let u = unique(&a);
        assert_eq!(u.counts.to_vec().iter().sum::<usize>(), n);
    }

    #[test]
    fn matrices_and_other_types_take_the_old_way() {
        let m = NdArray::from_vec(pattern(6000, 1), &[60, 100]).unwrap();
        let u = unique(&m);
        assert_eq!(u.inverse.shape(), [60, 100]);
        assert!(
            u.inverse
                .to_vec()
                .iter()
                .zip(m.to_vec())
                .all(|(&g, x)| u.values.to_vec()[g] == x)
        );
        let s = NdArray::from_values((0..3000).map(|i| format!("{}", i % 17)).collect::<Vec<_>>());
        assert_eq!(unique(&s).values.to_vec().len(), 17);
        let u8s = NdArray::from_values((0..5000).map(|i| (i * 7 % 256) as u8).collect::<Vec<_>>());
        assert_eq!(u8s.sorted(0).unwrap().to_vec().len(), 5000);
        assert_eq!(unique(&u8s).values.to_vec().len(), 256);
    }
}
