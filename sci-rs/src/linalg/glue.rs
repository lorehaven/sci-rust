//! The plumbing between `NdArray` (row-major) and `lapack-rs` (column-major `FortranArray`), and SciPy's input checks.

use fortran_array::prelude::*;
use num_rs::ndarray::NdArray;

use crate::{ErrorKind, NumError, Result};

pub(super) fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

pub(super) fn lin_alg(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::LinAlg, message)
}

pub(super) fn from_lapack(e: &lapack_rs::error::LapackError) -> NumError {
    value_error(format!("{e}"))
}

/// Whether every value is finite (a reduction over integers, which vectorises, instead of an early exit).
pub(super) fn all_finite(v: &[f64]) -> bool {
    v.chunks(1024)
        .map(|c| c.iter().map(|x| u32::from(!x.is_finite())).sum::<u32>())
        .sum::<u32>()
        == 0
}

/// `check_finite=True`: SciPy refuses infinities and NaNs.
pub(super) fn finite(a: &NdArray<f64>) -> Result<()> {
    if all_finite(&a.to_vec()) {
        Ok(())
    } else {
        Err(value_error("array must not contain infs or NaNs"))
    }
}

/// The dimensions of a two-dimensional array.
pub(super) fn dims(a: &NdArray<f64>) -> Result<(usize, usize)> {
    match a.shape() {
        [m, n] => Ok((*m, *n)),
        _ => Err(value_error("expected a two-dimensional array")),
    }
}

/// The order of a square matrix.
pub(super) fn square(a: &NdArray<f64>) -> Result<usize> {
    let (m, n) = dims(a)?;
    if m == n {
        Ok(n)
    } else {
        Err(value_error("expected square matrix"))
    }
}

pub(super) fn dim(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

/// A row-major `m` by `n` matrix as column-major data.
pub(super) fn to_fortran(a: &NdArray<f64>) -> Result<FortranArray<f64>> {
    let (m, n) = dims(a)?;
    let rows = a.to_vec();
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = rows[i * n + j];
        }
    }
    Ok(FortranArray::from_vec(out, &[m.max(1), n.max(1)][..]))
}

/// The leading `m` by `n` block of column-major data (leading dimension `ld`) as a row-major array.
pub(super) fn from_fortran(
    data: &FortranArray<f64>,
    ld: usize,
    m: usize,
    n: usize,
) -> Result<NdArray<f64>> {
    let columns = data.get_data();
    let mut out = vec![0.0; m * n];
    for j in 0..n {
        for i in 0..m {
            out[i * n + j] = columns[j * ld + i];
        }
    }
    NdArray::from_vec(out, &[m, n])
}

pub(super) fn work(len: usize) -> FortranArray<f64> {
    FortranArray::from_vec(vec![0.0; len.max(1)], &[len.max(1)][..])
}

pub(super) fn ints(len: usize) -> FortranArray<i32> {
    FortranArray::from_vec(vec![0; len.max(1)], &[len.max(1)][..])
}

/// A vector or a matrix right-hand side as a matrix, and whether it was a vector.
pub(super) fn as_matrix(b: &NdArray<f64>) -> Result<(NdArray<f64>, bool)> {
    match b.ndim() {
        1 => Ok((b.reshape(&[-1, 1])?, true)),
        2 => Ok((b.copy(), false)),
        _ => Err(value_error("expected a vector or a matrix")),
    }
}

/// A matrix result back to the vector shape of the right-hand side.
pub(super) fn back(x: NdArray<f64>, vector: bool) -> Result<NdArray<f64>> {
    if vector {
        let n = x.shape()[0];
        x.reshape(&[isize::try_from(n).unwrap_or(0)])
    } else {
        Ok(x)
    }
}

/// A zero `rows` by `cols` column-major matrix, for the routines that index it as two-dimensional.
pub(super) fn zeros2(rows: usize, cols: usize) -> FortranArray<f64> {
    let (r, c) = (rows.max(1), cols.max(1));
    FortranArray::from_vec(vec![0.0; r * c], &[r, c][..])
}
