//! The functions of `numpy.ma.extras`: weighted averages, runs of masked entries, row and column handling.

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;

use super::{MaFloat, MaskedArray, concatenate};

/// `numpy.ma.average(a, axis, weights)`: the weighted mean of the unmasked entries.
///
/// # Errors
/// `AxisError` if out of range; `ValueError` if the weights do not match.
pub fn average<F: MaFloat>(
    a: &MaskedArray<F>,
    axis: Option<isize>,
    weights: Option<&NdArray<F>>,
) -> Result<MaskedArray<F>> {
    let Some(w) = weights else {
        return a.mean(axis);
    };
    if w.shape() != a.shape() {
        return Err(NumError::value(
            "Axis must be specified when shapes of a and weights differ.",
        ));
    }
    let wm = MaskedArray::new(w.copy(), a.mask().map(NdArray::copy))?;
    let wfilled = wm.filled(Some(F::zero()));
    let scl = wfilled.sum(axis)?;
    let prod = a.data().zip_with(&wfilled, |&x, &y| x * y)?;
    let prod = match a.mask() {
        Some(m) => prod.zip_with(m, |&v, &masked| if masked { F::zero() } else { v })?,
        None => prod,
    };
    let total = prod.sum(axis)?;
    let data = total.zip_with(&scl, |&t, &s| t / s)?;
    let mask = scl.map(|s| *s == F::zero());
    let mask = mask.to_vec().contains(&true).then_some(mask);
    MaskedArray::new(data, mask)
}

/// `numpy.ma.flatnotmasked_edges(a)`: the first and last unmasked positions of a 1-D array.
pub fn flatnotmasked_edges<F: MaFloat>(a: &MaskedArray<F>) -> Option<(usize, usize)> {
    let m = a.getmaskarray().to_vec();
    let first = m.iter().position(|&b| !b)?;
    let last = m.iter().rposition(|&b| !b)?;
    Some((first, last))
}

/// Runs of equal mask value as `(start, end)` pairs, `end` inclusive.
fn runs(mask: &[bool], value: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, &b) in mask.iter().enumerate() {
        match (b == value, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i - 1));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, mask.len() - 1));
    }
    out
}

/// `numpy.ma.flatnotmasked_contiguous(a)`: the runs of unmasked entries as inclusive `(start, end)`.
pub fn flatnotmasked_contiguous<F: MaFloat>(a: &MaskedArray<F>) -> Vec<(usize, usize)> {
    runs(&a.getmaskarray().to_vec(), false)
}

/// `numpy.ma.clump_unmasked(a)`: the runs of unmasked entries as half-open `(start, stop)`.
pub fn clump_unmasked<F: MaFloat>(a: &MaskedArray<F>) -> Vec<(usize, usize)> {
    runs(&a.getmaskarray().to_vec(), false)
        .into_iter()
        .map(|(s, e)| (s, e + 1))
        .collect()
}

/// `numpy.ma.clump_masked(a)`: the runs of masked entries as half-open `(start, stop)`.
pub fn clump_masked<F: MaFloat>(a: &MaskedArray<F>) -> Vec<(usize, usize)> {
    runs(&a.getmaskarray().to_vec(), true)
        .into_iter()
        .map(|(s, e)| (s, e + 1))
        .collect()
}

/// `numpy.ma.compress_rowcols(x, axis)`: drop the rows (0), columns (1) or both (`None`) that hold a masked entry.
///
/// # Errors
/// `NotImplementedError`-like `ValueError` unless 2-D.
pub fn compress_rowcols<F: MaFloat>(x: &MaskedArray<F>, axis: Option<usize>) -> Result<NdArray<F>> {
    if x.ndim() != 2 {
        return Err(NumError::value(
            "compress_rowcols works for 2D arrays only.",
        ));
    }
    let (rows, cols) = (x.shape()[0], x.shape()[1]);
    let m = x.getmaskarray().to_vec();
    let d = x.data().to_vec();
    let bad_row: Vec<bool> = (0..rows)
        .map(|i| (0..cols).any(|j| m[i * cols + j]))
        .collect();
    let bad_col: Vec<bool> = (0..cols)
        .map(|j| (0..rows).any(|i| m[i * cols + j]))
        .collect();
    let keep_rows: Vec<usize> = (0..rows)
        .filter(|&i| !(axis != Some(1) && bad_row[i]))
        .collect();
    let keep_cols: Vec<usize> = (0..cols)
        .filter(|&j| !(axis != Some(0) && bad_col[j]))
        .collect();
    let mut out = Vec::new();
    for &i in &keep_rows {
        for &j in &keep_cols {
            out.push(d[i * cols + j]);
        }
    }
    NdArray::from_vec(out, &[keep_rows.len(), keep_cols.len()])
}

/// `numpy.ma.compress_rows(a)`.
///
/// # Errors
/// As [`compress_rowcols`].
pub fn compress_rows<F: MaFloat>(a: &MaskedArray<F>) -> Result<NdArray<F>> {
    compress_rowcols(a, Some(0))
}

/// `numpy.ma.compress_cols(a)`.
///
/// # Errors
/// As [`compress_rowcols`].
pub fn compress_cols<F: MaFloat>(a: &MaskedArray<F>) -> Result<NdArray<F>> {
    compress_rowcols(a, Some(1))
}

/// `numpy.ma.mask_rowcols(a, axis)`: mask whole rows (0), columns (1) or both (`None`) holding a masked entry.
///
/// # Errors
/// `ValueError` unless 2-D.
pub fn mask_rowcols<F: MaFloat>(a: &MaskedArray<F>, axis: Option<usize>) -> Result<MaskedArray<F>> {
    if a.ndim() != 2 {
        return Err(NumError::value("mask_rowcols works for 2D arrays only."));
    }
    let (rows, cols) = (a.shape()[0], a.shape()[1]);
    let m = a.getmaskarray().to_vec();
    let bad_row: Vec<bool> = (0..rows)
        .map(|i| (0..cols).any(|j| m[i * cols + j]))
        .collect();
    let bad_col: Vec<bool> = (0..cols)
        .map(|j| (0..rows).any(|i| m[i * cols + j]))
        .collect();
    let out: Vec<bool> = (0..rows * cols)
        .map(|k| (axis != Some(1) && bad_row[k / cols]) || (axis != Some(0) && bad_col[k % cols]))
        .collect();
    let mut r = a.copy();
    r.mask = Some(NdArray::from_vec(out, &[rows, cols])?);
    Ok(r)
}

/// `numpy.ma.mask_rows(a)`.
///
/// # Errors
/// As [`mask_rowcols`].
pub fn mask_rows<F: MaFloat>(a: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    mask_rowcols(a, Some(0))
}

/// `numpy.ma.mask_cols(a)`.
///
/// # Errors
/// As [`mask_rowcols`].
pub fn mask_cols<F: MaFloat>(a: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    mask_rowcols(a, Some(1))
}

/// `numpy.ma.hstack(arrays)` of 1-D arrays or along axis 1.
///
/// # Errors
/// As [`concatenate`].
pub fn hstack<F: MaFloat>(arrays: &[&MaskedArray<F>]) -> Result<MaskedArray<F>> {
    let axis = if arrays.first().is_some_and(|a| a.ndim() == 1) {
        0
    } else {
        1
    };
    concatenate(arrays, axis)
}

/// `numpy.ma.vstack(arrays)`: 1-D arrays become rows.
///
/// # Errors
/// As [`concatenate`].
pub fn vstack<F: MaFloat>(arrays: &[&MaskedArray<F>]) -> Result<MaskedArray<F>> {
    let rows: Vec<MaskedArray<F>> = arrays
        .iter()
        .map(|a| {
            if a.ndim() == 1 {
                a.reshape(&[1, -1])
            } else {
                Ok(a.copy())
            }
        })
        .collect::<Result<_>>()?;
    let refs: Vec<&MaskedArray<F>> = rows.iter().collect();
    concatenate(&refs, 0)
}

/// `numpy.ma.ediff1d(a)`: consecutive differences, masked where either operand is.
///
/// # Errors
/// Never in practice.
pub fn ediff1d<F: MaFloat>(a: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let flat = a.ravel();
    let n = flat.size();
    if n < 2 {
        return MaskedArray::new(NdArray::from_values(Vec::new()), None);
    }
    let d = flat.data().to_vec();
    let m = flat.getmaskarray().to_vec();
    let mask: Vec<bool> = (1..n).map(|i| m[i] || m[i - 1]).collect();
    let data: Vec<F> = (1..n)
        .map(|i| if mask[i - 1] { d[i] } else { d[i] - d[i - 1] })
        .collect();
    let any = mask.contains(&true);
    MaskedArray::new(
        NdArray::from_values(data),
        any.then(|| NdArray::from_values(mask)),
    )
}

/// `numpy.ma.dot(a, b)` for 1-D or 2-D arrays, masked entries counting as zero (`strict=False`).
///
/// # Errors
/// `ValueError` if the shapes do not align.
pub fn dot<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let (x, y) = (a.filled(Some(F::zero())), b.filled(Some(F::zero())));
    let d = x.matmul(&y)?;
    MaskedArray::new(d, None)
}

/// `numpy.ma.corrcoef`-free helper: the unmasked mean of a 1-D array as a plain number.
pub fn mean_value<F: MaFloat>(a: &MaskedArray<F>) -> Result<Option<F>> {
    let m = a.mean(None)?;
    if m.is_masked() {
        return Ok(None);
    }
    Ok(m.data().to_vec().first().copied())
}
