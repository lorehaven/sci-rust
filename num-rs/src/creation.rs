//! Array creation routines: `zeros`, `ones`, `arange`, `linspace`, `eye`, `diag`, `tri`, ...

use std::ops::{Add, Mul};

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;
use num_core::{NumCast, One, ToPrimitive, Zero};

/// `numpy.array(values)`: a one-dimensional array.
#[must_use]
pub fn array<T>(values: Vec<T>) -> NdArray<T> {
    NdArray::from_values(values)
}

/// `numpy.array(rows)`: a two-dimensional array out of equal-length rows.
///
/// # Errors
/// `ValueError` if the rows differ in length.
pub fn array2<T>(rows: Vec<Vec<T>>) -> Result<NdArray<T>> {
    let cols = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|r| r.len() != cols) {
        return Err(NumError::value(
            "setting an array element with a sequence. The requested array has an inhomogeneous shape",
        ));
    }
    let shape = [rows.len(), cols];
    NdArray::from_vec(rows.into_iter().flatten().collect(), &shape)
}

/// `numpy.asarray(a)`: the array itself (a view, as nothing needs converting).
#[must_use]
pub fn asarray<T>(a: &NdArray<T>) -> NdArray<T> {
    a.view()
}

/// `numpy.copy(a)`.
#[must_use]
pub fn copy<T: Clone>(a: &NdArray<T>) -> NdArray<T> {
    a.copy()
}

/// `numpy.full(shape, value)`.
#[must_use]
pub fn full<T: Clone>(shape: &[usize], value: T) -> NdArray<T> {
    let size = shape.iter().product();
    NdArray::from_vec(vec![value; size], shape)
        .unwrap_or_else(|_| unreachable!("one value per element"))
}

/// `numpy.zeros(shape)`.
#[must_use]
pub fn zeros<T: Zero + Clone>(shape: &[usize]) -> NdArray<T> {
    full(shape, T::zero())
}

/// `numpy.ones(shape)`.
#[must_use]
pub fn ones<T: One + Clone>(shape: &[usize]) -> NdArray<T> {
    full(shape, T::one())
}

/// `numpy.empty(shape)`: NumPy leaves the elements as they happen to be; safe Rust cannot, so they are zero.
#[must_use]
pub fn empty<T: Zero + Clone>(shape: &[usize]) -> NdArray<T> {
    zeros(shape)
}

/// `numpy.full_like(a, value)`.
#[must_use]
pub fn full_like<T: Clone, U: Clone>(a: &NdArray<U>, value: T) -> NdArray<T> {
    full(a.shape(), value)
}

/// `numpy.zeros_like(a)`.
#[must_use]
pub fn zeros_like<T: Zero + Clone>(a: &NdArray<T>) -> NdArray<T> {
    zeros(a.shape())
}

/// `numpy.ones_like(a)`.
#[must_use]
pub fn ones_like<T: One + Clone>(a: &NdArray<T>) -> NdArray<T> {
    ones(a.shape())
}

/// `numpy.empty_like(a)`.
#[must_use]
pub fn empty_like<T: Zero + Clone>(a: &NdArray<T>) -> NdArray<T> {
    zeros(a.shape())
}

/// `numpy.eye(n, m, k)`: ones on the `k`-th diagonal of an `n` by `m` matrix (`m` defaults to `n`).
#[must_use]
pub fn eye<T: Zero + One + Clone>(n: usize, m: Option<usize>, k: isize) -> NdArray<T> {
    let m = m.unwrap_or(n);
    // zeros, then the ones written along the diagonal
    let mut data = vec![T::zero(); n * m];
    for i in 0..n {
        if let Some(j) = i.checked_add_signed(k).filter(|&j| j < m) {
            data[i * m + j] = T::one();
        }
    }
    NdArray::from_vec(data, &[n, m]).unwrap_or_else(|_| unreachable!("n * m elements"))
}

/// `numpy.identity(n)`.
#[must_use]
pub fn identity<T: Zero + One + Clone>(n: usize) -> NdArray<T> {
    eye(n, None, 0)
}

/// `numpy.arange(start, stop, step)`: values `start, start + step, ...` up to but not including `stop`.
///
/// # Errors
/// `ValueError` if `step` is zero or a value cannot be represented.
pub fn arange<T>(start: T, stop: T, step: T) -> Result<NdArray<T>>
where
    T: Copy + NumCast + ToPrimitive + Add<Output = T> + Mul<Output = T>,
{
    let (a, b, s) = (
        start.to_f64().unwrap_or(f64::NAN),
        stop.to_f64().unwrap_or(f64::NAN),
        step.to_f64().unwrap_or(f64::NAN),
    );
    if s == 0.0 {
        return Err(NumError::new(
            crate::error::ErrorKind::Value,
            "Maximum allowed size exceeded",
        ));
    }
    let count = ((b - a) / s).ceil().max(0.0) as usize;
    // an index that does not fit the type shows at the last one (the casts are monotonic): one check, then a plain loop
    if count > 0 && num_core::cast::<usize, T>(count - 1).is_none() {
        return Err(NumError::value("value cannot be represented"));
    }
    let data: Vec<T> = (0..count)
        .map(|i| start + num_core::cast::<usize, T>(i).unwrap_or(start) * step)
        .collect();
    Ok(NdArray::from_values(data))
}

/// `numpy.linspace(start, stop, num, endpoint)`.
#[must_use]
pub fn linspace(start: f64, stop: f64, num: usize, endpoint: bool) -> NdArray<f64> {
    let divisions = if endpoint { num.saturating_sub(1) } else { num };
    let step = if divisions > 0 {
        (stop - start) / divisions as f64
    } else {
        0.0
    };
    let mut data: Vec<f64> = (0..num)
        .map(|i| {
            if divisions > 0 {
                start + i as f64 * step
            } else {
                start
            }
        })
        .collect();
    if endpoint && num > 1 {
        data[num - 1] = stop;
    }
    NdArray::from_values(data)
}

/// `numpy.diag(v, k)`: the diagonal of a matrix, or a matrix with the vector on its `k`-th diagonal.
///
/// # Errors
/// `ValueError` unless `v` has one or two dimensions.
pub fn diag<T: Zero + Clone>(v: &NdArray<T>, k: isize) -> Result<NdArray<T>> {
    match v.ndim() {
        1 => {
            let n = v.shape()[0] + usize::try_from(k.abs()).unwrap_or(0);
            let values = v.to_vec();
            let mut data = vec![T::zero(); n * n];
            let off = k.unsigned_abs();
            for (t, x) in values.iter().enumerate() {
                let (i, j) = if k >= 0 { (t, t + off) } else { (t + off, t) };
                data[i * n + j] = x.clone();
            }
            NdArray::from_vec(data, &[n, n])
        }
        2 => v.diagonal(k),
        _ => Err(NumError::value("Input must be 1- or 2-d.")),
    }
}

/// `numpy.tri(n, m, k)`: ones on and below the `k`-th diagonal.
#[must_use]
pub fn tri<T: Zero + One + Clone>(n: usize, m: Option<usize>, k: isize) -> NdArray<T> {
    let m = m.unwrap_or(n);
    let mut data = Vec::with_capacity(n * m);
    for i in 0..n {
        // whole runs of ones and zeros a row, not a comparison an element
        data.resize(i * m + columns_below(i, k.saturating_add(1), m), T::one());
        data.resize((i + 1) * m, T::zero());
    }
    NdArray::from_vec(data, &[n, m]).unwrap_or_else(|_| unreachable!("one element per cell"))
}

/// `i + k` as a column of a matrix of `cols` columns: the number of columns left of the `k`-th diagonal in row `i`.
fn columns_below(i: usize, k: isize, cols: usize) -> usize {
    let at = isize::try_from(i).unwrap_or(isize::MAX).saturating_add(k);
    usize::try_from(at).unwrap_or(0).min(cols)
}

/// `numpy.tril(a, k)`: zero above the `k`-th diagonal (of the last two axes).
///
/// # Errors
/// `ValueError` for fewer than two dimensions.
pub fn tril<T: Zero + Clone>(a: &NdArray<T>, k: isize) -> Result<NdArray<T>> {
    triangle(a, |i, cols| {
        (0, columns_below(i, k.saturating_add(1), cols))
    })
}

/// `numpy.triu(a, k)`: zero below the `k`-th diagonal (of the last two axes).
///
/// # Errors
/// `ValueError` for fewer than two dimensions.
pub fn triu<T: Zero + Clone>(a: &NdArray<T>, k: isize) -> Result<NdArray<T>> {
    triangle(a, |i, cols| (columns_below(i, k, cols), cols))
}

/// `a` with the elements outside the columns `keep(row, columns)` of each row set to zero.
fn triangle<T: Zero + Clone>(
    a: &NdArray<T>,
    keep: impl Fn(usize, usize) -> (usize, usize),
) -> Result<NdArray<T>> {
    let nd = a.ndim();
    if nd < 2 {
        return Err(NumError::value("input array must be at least 2-d"));
    }
    let (rows, cols) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    let values = a.c_data();
    let mut out = Vec::with_capacity(values.len());
    if !values.is_empty() {
        for (r, row) in values.chunks_exact(cols).enumerate() {
            let (lo, hi) = keep(r % rows, cols);
            let start = out.len();
            out.resize(start + lo, T::zero());
            out.extend_from_slice(&row[lo..hi]);
            out.resize(start + cols, T::zero());
        }
    }
    NdArray::from_vec(out, a.shape())
}

/// `numpy.meshgrid(x, y)` with `indexing='xy'`: two coordinate matrices.
#[must_use]
pub fn meshgrid<T: Clone>(x: &NdArray<T>, y: &NdArray<T>) -> (NdArray<T>, NdArray<T>) {
    let (xs, ys) = (x.to_vec(), y.to_vec());
    let shape = [ys.len(), xs.len()];
    // rows copied whole (the first is the second one repeated), not an index per element
    let mut gx = Vec::with_capacity(xs.len() * ys.len());
    for _ in 0..ys.len() {
        gx.extend_from_slice(&xs);
    }
    let mut gy = Vec::with_capacity(gx.capacity());
    for y in &ys {
        gy.resize(gy.len() + xs.len(), y.clone());
    }
    (
        NdArray::from_vec(gx, &shape).unwrap_or_else(|_| unreachable!("one element per cell")),
        NdArray::from_vec(gy, &shape).unwrap_or_else(|_| unreachable!("one element per cell")),
    )
}

/// `numpy.logspace(start, stop, num, endpoint, base)`: `base` to the powers of an evenly spaced range.
#[must_use]
pub fn logspace(start: f64, stop: f64, num: usize, endpoint: bool, base: f64) -> NdArray<f64> {
    let exponents = linspace(start, stop, num, endpoint);
    let data = exponents.c_data();
    let y: &[f64] = &data;
    // the vectorised kernel of `power` when it applies (an ordinary base, finite exponents, results far from the ends of the
    // range), else the C library's `pow`
    if base.is_normal() && base > 0.0 && y.iter().all(|y| y.is_finite()) {
        let mut out = vec![0.0; num];
        let fill_base = |_: usize, buf: &mut [f64]| buf.fill(base);
        let fill_y = |at: usize, buf: &mut [f64]| buf.copy_from_slice(&y[at..at + buf.len()]);
        if crate::fastmath::pow_chunk(0, &mut out, None, &fill_base, &fill_y) {
            return NdArray::from_values(out);
        }
    }
    NdArray::from_values(y.iter().map(|&y| base.powf(y)).collect())
}

/// `numpy.geomspace(start, stop, num, endpoint)`: numbers evenly spaced on a log scale (both ends positive).
///
/// # Errors
/// `ValueError` if `start` or `stop` is zero or they differ in sign.
pub fn geomspace(start: f64, stop: f64, num: usize, endpoint: bool) -> Result<NdArray<f64>> {
    if start == 0.0 || stop == 0.0 {
        return Err(NumError::value("Geometric sequence cannot include zero"));
    }
    if (start < 0.0) != (stop < 0.0) {
        return Err(NumError::value("Geometric sequence cannot mix signs"));
    }
    let sign = if start < 0.0 { -1.0 } else { 1.0 };
    let (a, b) = (start.abs(), stop.abs());
    let mut data = logspace(a.log10(), b.log10(), num, endpoint, 10.0).to_vec();
    if num > 0 {
        data[0] = a;
    }
    if num > 1 && endpoint {
        data[num - 1] = b;
    }
    Ok(NdArray::from_values(
        data.into_iter().map(|x| sign * x).collect(),
    ))
}

/// `numpy.fromfunction(f, shape)`: each element made from its coordinates.
pub fn fromfunction<T>(shape: &[usize], f: impl FnMut(&[usize]) -> T) -> NdArray<T> {
    NdArray::from_fn(shape, f)
}

/// `numpy.diagflat(v, k)`: the flattened input on the `k`-th diagonal of a matrix.
///
/// # Errors
/// Never in practice; it has the signature of [`diag`].
pub fn diagflat<T: Zero + Clone>(v: &NdArray<T>, k: isize) -> Result<NdArray<T>> {
    diag(&v.flatten(), k)
}

/// `numpy.vander(x, n, increasing)`: the Vandermonde matrix of a vector.
///
/// # Errors
/// `ValueError` unless `x` is one-dimensional.
pub fn vander<T>(x: &NdArray<T>, n: Option<usize>, increasing: bool) -> Result<NdArray<T>>
where
    T: Copy + One + Mul<Output = T>,
{
    if x.ndim() != 1 {
        return Err(NumError::value(
            "x must be a one-dimensional array or sequence.",
        ));
    }
    let xs = x.c_data();
    let n = n.unwrap_or(xs.len());
    // each row is the running product 1, x, x*x, ... (the powers as repeated products, as before), written in place
    let mut data = Vec::with_capacity(xs.len() * n);
    for &x in xs.iter() {
        let start = data.len();
        let mut p = T::one();
        for k in 0..n {
            data.push(p);
            if k + 1 < n {
                p = p * x; // (no product past the last power, which could overflow)
            }
        }
        if !increasing {
            data[start..].reverse();
        }
    }
    NdArray::from_vec(data, &[xs.len(), n])
}

/// `numpy.asanyarray(a)`: the array itself (a view).
#[must_use]
pub fn asanyarray<T>(a: &NdArray<T>) -> NdArray<T> {
    a.view()
}

/// `numpy.astype(x, dtype)`: the elements converted to another type.
///
/// # Errors
/// `ValueError` if an element does not fit the new type.
pub fn astype<T: Clone + NumCast + 'static, U: NumCast + 'static>(
    x: &NdArray<T>,
) -> Result<NdArray<U>> {
    x.astype::<U>()
}

/// `numpy.asfortranarray(a)`: the same elements stored column by column.
#[must_use]
pub fn asfortranarray<T: Clone>(a: &NdArray<T>) -> NdArray<T> {
    if a.is_f_contiguous() {
        a.view()
    } else {
        a.to_fortran()
    }
}

/// What [`require`] asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Requirement {
    /// `C`: C-contiguous.
    CContiguous,
    /// `F`: Fortran-contiguous.
    FContiguous,
    /// `O`: owns its data (a copy unless it already does).
    OwnData,
    /// `W`: writeable (always so here).
    Writeable,
}

/// `numpy.require(a, requirements)`: `a` itself if it meets them, else a copy that does.
#[must_use]
pub fn require<T: Clone>(a: &NdArray<T>, requirements: &[Requirement]) -> NdArray<T> {
    let mut out = a.view();
    for r in requirements {
        out = match r {
            Requirement::CContiguous if !out.is_c_contiguous() => out.copy(),
            Requirement::FContiguous if !out.is_f_contiguous() => out.to_fortran(),
            Requirement::OwnData if !out.flags().owndata => out.copy(),
            _ => out,
        };
    }
    out
}

/// `numpy.asarray_chkfinite(a)`: `a`, or a `ValueError` if it has an infinity or a NaN.
///
/// # Errors
/// `ValueError` if an element is not finite.
pub fn asarray_chkfinite(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    if a.to_vec().iter().all(|x| x.is_finite()) {
        Ok(a.view())
    } else {
        Err(NumError::value("array must not contain infs or NaNs"))
    }
}

/// `numpy.fromiter(iter, count)`: a one-dimensional array from an iterator (at most `count` items if given).
///
/// # Errors
/// `ValueError` if the iterator has fewer than `count` items.
pub fn fromiter<T>(iter: impl IntoIterator<Item = T>, count: Option<usize>) -> Result<NdArray<T>> {
    let data: Vec<T> = match count {
        Some(n) => iter.into_iter().take(n).collect(),
        None => iter.into_iter().collect(),
    };
    if count.is_some_and(|n| data.len() < n) {
        return Err(NumError::value("iterator too short"));
    }
    Ok(NdArray::from_values(data))
}

#[cfg(test)]
mod arange_tests {
    use super::*;

    #[test]
    fn arange_values_and_errors() {
        assert_eq!(arange(0_i64, 5, 2).unwrap().to_vec(), [0, 2, 4]);
        assert_eq!(
            arange(0.5_f64, 3.0, 0.5).unwrap().to_vec(),
            [0.5, 1.0, 1.5, 2.0, 2.5]
        );
        assert_eq!(arange(5_i32, 0, -2).unwrap().to_vec(), [5, 3, 1]);
        assert!(arange(3_i32, 3, 1).unwrap().to_vec().is_empty());
        assert!(arange(3_i32, 0, 1).unwrap().to_vec().is_empty());
        assert_eq!(arange(0_u8, 255, 1).unwrap().size(), 255);
        assert!(
            arange(0_u8, 255, 1)
                .unwrap()
                .to_vec()
                .iter()
                .enumerate()
                .all(|(i, &v)| v as usize == i)
        );
        assert!(arange(-100_i8, 100, 1).is_err()); // the index 199 does not fit
        assert!(arange(0_i32, 5, 0).is_err());
        let big = arange(0.0_f64, 1e6, 1.0).unwrap().to_vec();
        assert!(big.iter().enumerate().all(|(i, &v)| v == i as f64));
    }
}

#[cfg(test)]
mod vander_tests {
    use super::*;

    #[test]
    fn vander_is_the_powers_by_repeated_products() {
        let x = NdArray::from_values(vec![2.0_f64, -3.0, 0.5, 0.0, f64::NAN]);
        for (n, inc) in [
            (None, false),
            (None, true),
            (Some(1), false),
            (Some(4), true),
            (Some(0), false),
            (Some(7), false),
        ] {
            let got = vander(&x, n, inc).unwrap();
            let n = n.unwrap_or(5);
            assert_eq!(got.shape(), [5, n]);
            for (r, &v) in x.to_vec().iter().enumerate() {
                for c in 0..n {
                    let power = if inc { c } else { n - 1 - c };
                    let want = (0..power).fold(1.0_f64, |p, _| p * v);
                    let g = got.to_vec()[r * n + c];
                    assert!(
                        g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                        "row {r} col {c}"
                    );
                }
            }
        }
        // integers: no product beyond the last power (which would overflow here)
        let big = NdArray::from_values(vec![i64::MAX, 3]);
        let v = vander(&big, Some(2), true).unwrap();
        assert_eq!(v.to_vec(), [1, i64::MAX, 1, 3]);
        assert!(
            vander(&NdArray::from_values(Vec::<f64>::new()), None, false)
                .unwrap()
                .to_vec()
                .is_empty()
        );
        assert!(
            vander(
                &NdArray::from_vec(vec![1.0; 4], &[2, 2]).unwrap(),
                None,
                false
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod triangle_tests {
    use super::*;

    #[test]
    fn triangles_match_the_definition_for_any_diagonal() {
        for (n, m) in [(0, 3), (3, 0), (1, 1), (3, 5), (5, 3)] {
            for k in [isize::MIN, -6, -1, 0, 1, 6, isize::MAX] {
                let below = |i: usize, j: usize| (j as isize - i as isize) <= k;
                let above = |i: usize, j: usize| (j as isize - i as isize) >= k;
                let cells = || (0..n).flat_map(|i| (0..m).map(move |j| (i, j)));
                let t = tri::<i32>(n, Some(m), k);
                assert_eq!(t.shape(), &[n, m]);
                assert_eq!(
                    t.to_vec(),
                    cells()
                        .map(|(i, j)| if below(i, j) { 1 } else { 0 })
                        .collect::<Vec<_>>()
                );
                let ones = NdArray::from_vec(vec![1.5; 2 * n * m], &[2, n, m]).unwrap();
                for (got, keep) in [
                    (
                        tril(&ones, k).unwrap(),
                        &below as &dyn Fn(usize, usize) -> bool,
                    ),
                    (triu(&ones, k).unwrap(), &above),
                ] {
                    let want: Vec<f64> = cells()
                        .chain(cells())
                        .map(|(i, j)| if keep(i, j) { 1.5 } else { 0.0 })
                        .collect();
                    assert_eq!(got.to_vec(), want, "{n} {m} {k}");
                }
            }
        }
    }
}

#[cfg(test)]
mod logspace_tests {
    use super::*;

    #[test]
    fn logspace_is_the_power_of_each_exponent_for_any_base_and_length() {
        for base in [10.0, 2.0, 0.5, 1.0, 0.0, -2.0, f64::INFINITY, f64::NAN] {
            for num in [0, 1, 2, 255, 256, 257, 700] {
                for stop in [3.0, 400.0] {
                    let y = linspace(-2.0, stop, num, true).to_vec();
                    let got = logspace(-2.0, stop, num, true, base).to_vec();
                    assert_eq!(got.len(), num);
                    for (&g, &y) in got.iter().zip(&y) {
                        let want = base.powf(y);
                        let close = g.to_bits() == want.to_bits()
                            || (g - want).abs() <= 4.0 * f64::EPSILON * want.abs()
                            || (g.is_nan() && want.is_nan());
                        assert!(close, "{base} {num} {y}: {g} {want}");
                    }
                }
            }
        }
    }
}
