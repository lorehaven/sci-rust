//! Set routines: `union1d`, `intersect1d`, `setdiff1d`, `setxor1d`, `isin` and the `unique_*` family.
//!
//! Inputs of two types are brought to their common type first (see [`ResultType`]); results are sorted and one-dimensional.

use std::cmp::Ordering;

use crate::error::Result;
use crate::ndarray::NdArray;
use crate::promotion::ResultType;
use crate::sorting::{Unique, unique, unique_generic, unique_parts};

fn order<T: PartialOrd>(a: &T, b: &T) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

fn sorted_unique<T: PartialOrd + Clone>(values: Vec<T>) -> Vec<T> {
    unique_generic(&NdArray::from_values(values), false, false)
        .values
        .to_vec()
}

/// The values of `a` that equal none of `b` (in their order; a NaN equals nothing), by a binary search for each in `b` sorted.
fn without<T: PartialOrd + Copy>(a: &[T], mut b: Vec<T>) -> Vec<T> {
    let is_nan = |x: &T| x.partial_cmp(x).is_none();
    b.retain(|y| !is_nan(y));
    b.sort_unstable_by(order);
    a.iter()
        .copied()
        .filter(|x| is_nan(x) || b.binary_search_by(|y| order(y, x)).is_err())
        .collect()
}

fn common<T: ResultType<U>, U: Copy>(a: &NdArray<T>, b: &NdArray<U>) -> (Vec<T::Out>, Vec<T::Out>) {
    (
        a.to_vec().into_iter().map(T::left).collect(),
        b.to_vec().into_iter().map(T::right).collect(),
    )
}

/// `numpy.unique_all(x)`: the sorted distinct values, where each first occurs, where each element is among them, and the counts.
#[must_use]
pub fn unique_all<T: Clone + PartialOrd + 'static>(x: &NdArray<T>) -> Unique<T> {
    unique(x)
}

/// `numpy.unique_counts(x)`: the sorted distinct values and how often each occurs.
#[must_use]
pub fn unique_counts<T: Clone + PartialOrd + 'static>(
    x: &NdArray<T>,
) -> (NdArray<T>, NdArray<usize>) {
    let u = unique_parts(x, false, false);
    (u.values, u.counts)
}

/// `numpy.unique_inverse(x)`: the sorted distinct values and, for each element of `x`, its position among them.
#[must_use]
pub fn unique_inverse<T: Clone + PartialOrd + 'static>(
    x: &NdArray<T>,
) -> (NdArray<T>, NdArray<usize>) {
    let u = unique_parts(x, false, true);
    (u.values, u.inverse)
}

/// `numpy.unique_values(x)`: the sorted distinct values.
#[must_use]
pub fn unique_values<T: Clone + PartialOrd + 'static>(x: &NdArray<T>) -> NdArray<T> {
    unique_parts(x, false, false).values
}

/// `numpy.union1d(ar1, ar2)`: the sorted distinct values in either.
#[must_use]
pub fn union1d<T: ResultType<U>, U: Copy>(ar1: &NdArray<T>, ar2: &NdArray<U>) -> NdArray<T::Out>
where
    T::Out: PartialOrd,
{
    let (mut a, b) = common(ar1, ar2);
    a.extend(b);
    NdArray::from_values(sorted_unique(a))
}

/// The common values of [`intersect1d_indices`] and where each first occurs in the two inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Intersection<T> {
    /// The sorted distinct values in both.
    pub values: NdArray<T>,
    /// For each, its first position in the flattened first input.
    pub indices1: NdArray<usize>,
    /// For each, its first position in the flattened second input.
    pub indices2: NdArray<usize>,
}

/// `numpy.intersect1d(ar1, ar2, return_indices=True)`.
#[must_use]
pub fn intersect1d_indices<T: ResultType<U>, U: Copy>(
    ar1: &NdArray<T>,
    ar2: &NdArray<U>,
) -> Intersection<T::Out>
where
    T::Out: PartialOrd,
{
    let (a, b) = common(ar1, ar2);
    let (ua, ub) = (
        unique_generic(&NdArray::from_values(a), true, false),
        unique_generic(&NdArray::from_values(b), true, false),
    );
    let (va, vb) = (ua.values.to_vec(), ub.values.to_vec());
    let (ia, ib) = (ua.index.to_vec(), ub.index.to_vec());
    let (mut values, mut i1, mut i2) = (Vec::new(), Vec::new(), Vec::new());
    for (k, x) in va.iter().enumerate() {
        if let Some(j) = vb.iter().position(|y| y == x) {
            values.push(*x);
            i1.push(ia[k]);
            i2.push(ib[j]);
        }
    }
    Intersection {
        values: NdArray::from_values(values),
        indices1: NdArray::from_values(i1),
        indices2: NdArray::from_values(i2),
    }
}

/// `numpy.intersect1d(ar1, ar2)`: the sorted distinct values in both.
#[must_use]
pub fn intersect1d<T: ResultType<U>, U: Copy>(ar1: &NdArray<T>, ar2: &NdArray<U>) -> NdArray<T::Out>
where
    T::Out: PartialOrd,
{
    intersect1d_indices(ar1, ar2).values
}

/// `numpy.setdiff1d(ar1, ar2)`: the sorted distinct values of `ar1` that are not in `ar2`.
#[must_use]
pub fn setdiff1d<T: ResultType<U>, U: Copy>(ar1: &NdArray<T>, ar2: &NdArray<U>) -> NdArray<T::Out>
where
    T::Out: PartialOrd,
{
    let (a, b) = common(ar1, ar2);
    NdArray::from_values(without(&sorted_unique(a), b))
}

/// `numpy.setxor1d(ar1, ar2)`: the sorted distinct values that are in exactly one of the two.
#[must_use]
pub fn setxor1d<T: ResultType<U>, U: Copy>(ar1: &NdArray<T>, ar2: &NdArray<U>) -> NdArray<T::Out>
where
    T::Out: PartialOrd,
{
    let (a, b) = common(ar1, ar2);
    let (ua, ub) = (sorted_unique(a), sorted_unique(b));
    let mut out = without(&ua, ub.clone());
    out.extend(without(&ub, ua));
    out.sort_by(order);
    NdArray::from_values(out)
}

/// `numpy.isin(element, test_elements, invert)`: for each element, whether it is among `test_elements` (or not, if `invert`).
///
/// # Errors
/// Never in practice.
pub fn isin<T: ResultType<U>, U: Copy>(
    element: &NdArray<T>,
    test_elements: &NdArray<U>,
    invert: bool,
) -> Result<NdArray<bool>>
where
    T::Out: PartialOrd + num_core::ToPrimitive,
{
    let mut tests: Vec<T::Out> = test_elements
        .to_vec()
        .into_iter()
        .map(T::right)
        .filter(|t| t.partial_cmp(t).is_some()) // a NaN is equal to nothing
        .collect();
    tests.sort_by(order);
    tests.dedup_by(|a, b| a == b);
    let src = element.c_data();
    let mut out = vec![false; src.len()];
    // whole numbers over a small range: a table of flags, one load per element
    let keys: Option<Vec<i64>> = tests.iter().map(|&t| whole(t)).collect();
    let table = keys.as_deref().and_then(|k| {
        let (lo, hi) = (*k.first()?, *k.last()?);
        let span = usize::try_from(hi - lo).ok()?;
        (span <= (1 << 22).max(src.len() / 4)).then(|| {
            let mut flags = vec![false; span + 1];
            for &key in k {
                flags[usize::try_from(key - lo).unwrap_or(0)] = true;
            }
            (lo, flags)
        })
    });
    if let Some((lo, flags)) = &table {
        for (o, &x) in out.iter_mut().zip(src.iter()) {
            *o = whole(T::left(x))
                .and_then(|k| usize::try_from(k - lo).ok())
                .is_some_and(|k| flags.get(k).copied().unwrap_or(false));
        }
    } else {
        for (o, &x) in out.iter_mut().zip(src.iter()) {
            let x = T::left(x);
            *o = x.partial_cmp(&x).is_some() && tests.binary_search_by(|t| order(t, &x)).is_ok();
        }
    }
    if invert {
        for o in &mut out {
            *o = !*o;
        }
    }
    NdArray::from_vec(out, element.shape())
}

/// The value as an integer, if it is a whole number small enough to be exact in `f64`.
fn whole<T: num_core::ToPrimitive>(x: T) -> Option<i64> {
    let f = x.to_f64()?;
    (f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0).then_some(f as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn differences_of_empty_single_and_nan_inputs() {
        let a = |v: &[f64]| NdArray::from_values(v.to_vec());
        let diff = |x: &[f64], y: &[f64]| setdiff1d(&a(x), &a(y)).to_vec();
        assert_eq!(diff(&[], &[1.0]), [0.0; 0]);
        assert_eq!(diff(&[2.0, 1.0, 2.0], &[]), [1.0, 2.0]);
        assert_eq!(diff(&[1.0], &[1.0]), [0.0; 0]);
        assert_eq!(diff(&[-0.0, 3.0], &[0.0]), [3.0]);
        let kept = diff(&[f64::NAN, 1.0, 5.0], &[f64::NAN, 5.0, 4.0]);
        assert_eq!(kept.iter().filter(|x| x.is_nan()).count(), 1);
        assert_eq!(
            kept.iter().filter(|x| !x.is_nan()).collect::<Vec<_>>(),
            [&1.0]
        );
        assert_eq!(
            setxor1d(&a(&[1.0, 2.0, 3.0]), &a(&[3.0, 4.0, 4.0])).to_vec(),
            [1.0, 2.0, 4.0]
        );
    }
}
