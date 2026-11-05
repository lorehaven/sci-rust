//! `qr_multiply`, and the updates of a QR factorisation: `qr_update` (rank one), `qr_insert` and `qr_delete` (rows or columns).
//!
//! SciPy updates the factors with Givens rotations in `O(n^2)`; here the matrix `Q R` is formed, modified, and factored again with
//! Householder reflections, which gives the same factorisation up to the signs of its columns: `Q R` is the modified matrix, `Q`
//! has orthonormal columns, and the shapes follow SciPy's (full or economic according to the input).

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;

use super::decomp::{QrMode, qr};
use super::decomp2::qr_pivoting;
use super::glue::{dims, value_error};
use crate::Result;

/// Whether rows or columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QrAxis {
    /// Rows.
    Row,
    /// Columns.
    Col,
}

/// The side of `qr_multiply`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QrSide {
    /// `Q c`.
    Left,
    /// `c Q`.
    Right,
}

fn matmul(a: &[f64], ar: usize, ac: usize, b: &[f64], bc: usize) -> Vec<f64> {
    let mut out = vec![0.0; ar * bc];
    for i in 0..ar {
        for k in 0..ac {
            let aik = a[i * ac + k];
            for j in 0..bc {
                out[i * bc + j] += aik * b[k * bc + j];
            }
        }
    }
    out
}

/// What [`qr_multiply`] returns: the product, the economic `R`, and the column permutation when pivoting.
pub type QrMultiplied = (NdArray<f64>, NdArray<f64>, Option<Vec<usize>>);

/// `scipy.linalg.qr_multiply(a, c, mode, pivoting)`: the product of `c` with the economic `Q` of `a`, and the economic `R` (with the
/// column permutation when `pivoting`). `c` is a matrix; for `Right` it is `p x m`, for `Left` `k x p` (`k = min(m, n)`).
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn qr_multiply(
    a: &NdArray<f64>,
    c: &NdArray<f64>,
    side: QrSide,
    pivoting: bool,
) -> Result<QrMultiplied> {
    let (m, n) = dims(a)?;
    let (cr, cc) = dims(c)?;
    let (q, r, p) = if pivoting {
        let (q, r, p) = qr_pivoting(a, QrMode::Economic)?;
        (q, r, Some(p))
    } else {
        let (q, r) = qr(a, QrMode::Economic)?;
        (q, r, None)
    };
    let q = q.ok_or_else(|| value_error("no Q"))?;
    let k = m.min(n);
    let qd = q.to_vec();
    let cd = c.to_vec();
    let out = match side {
        QrSide::Right => {
            if cc != m {
                return Err(value_error(format!(
                    "Array shapes are not compatible for c @ Q operation: {:?} vs {:?}",
                    c.shape(),
                    q.shape()
                )));
            }
            NdArray::from_vec(matmul(&cd, cr, m, &qd, k), &[cr, k])?
        }
        QrSide::Left => {
            if cr != k {
                return Err(value_error(format!(
                    "Array shapes are not compatible for Q @ c operation: {:?} vs {:?}",
                    q.shape(),
                    c.shape()
                )));
            }
            NdArray::from_vec(matmul(&qd, m, k, &cd, cc), &[m, cc])?
        }
    };
    Ok((out, r, p))
}

/// The matrix `Q R` and its mode (full if `Q` is square and `R` has as many rows).
fn product(q: &NdArray<f64>, r: &NdArray<f64>) -> Result<(Vec<f64>, usize, usize, QrMode)> {
    let (m, k) = dims(q)?;
    let (rk, n) = dims(r)?;
    if k != rk {
        return Err(value_error("Q and R have incompatible shapes"));
    }
    let mode = if k == m {
        QrMode::Full
    } else {
        QrMode::Economic
    };
    Ok((matmul(&q.to_vec(), m, k, &r.to_vec(), n), m, n, mode))
}

fn refactor(a: Vec<f64>, m: usize, n: usize, mode: QrMode) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let (q, r) = qr(&NdArray::from_vec(a, &[m, n])?, mode)?;
    Ok((q.ok_or_else(|| value_error("no Q"))?, r))
}

/// `scipy.linalg.qr_update(Q, R, u, v)`: the factorisation of `Q R + u v^T`.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn qr_update(
    q: &NdArray<f64>,
    r: &NdArray<f64>,
    u: &[f64],
    v: &[f64],
) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let (mut a, m, n, mode) = product(q, r)?;
    if u.len() != m || v.len() != n {
        return Err(value_error("u and v do not fit Q and R"));
    }
    for i in 0..m {
        for j in 0..n {
            a[i * n + j] += u[i] * v[j];
        }
    }
    refactor(a, m, n, mode)
}

/// `scipy.linalg.qr_insert(Q, R, u, k, which)`: the factorisation after inserting the rows of `u` before row `k`, or the columns
/// of `u` before column `k` (`u` is `p x n` for rows, `m x p` for columns).
///
/// # Errors
/// `ValueError` for an index outside the matrix or shapes that do not fit.
pub fn qr_insert(
    q: &NdArray<f64>,
    r: &NdArray<f64>,
    u: &NdArray<f64>,
    k: usize,
    axis: QrAxis,
) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let (a, m, n, mode) = product(q, r)?;
    let u2 = if u.ndim() == 1 {
        let len = u.size();
        match axis {
            QrAxis::Row => NdArray::from_vec(u.to_vec(), &[1, len])?,
            QrAxis::Col => NdArray::from_vec(u.to_vec(), &[len, 1])?,
        }
    } else {
        u.copy()
    };
    let (ur, uc) = dims(&u2)?;
    let ud = u2.to_vec();
    match axis {
        QrAxis::Row => {
            if uc != n || k > m {
                return Err(value_error("row insertion does not fit"));
            }
            let mut out = Vec::with_capacity((m + ur) * n);
            out.extend_from_slice(&a[..k * n]);
            out.extend_from_slice(&ud);
            out.extend_from_slice(&a[k * n..]);
            refactor(out, m + ur, n, mode)
        }
        QrAxis::Col => {
            if ur != m || k > n {
                return Err(value_error("column insertion does not fit"));
            }
            let mut out = Vec::with_capacity(m * (n + uc));
            for i in 0..m {
                out.extend_from_slice(&a[i * n..i * n + k]);
                out.extend_from_slice(&ud[i * uc..(i + 1) * uc]);
                out.extend_from_slice(&a[i * n + k..(i + 1) * n]);
            }
            refactor(out, m, n + uc, mode)
        }
    }
}

/// `scipy.linalg.qr_delete(Q, R, k, p, which)`: the factorisation after deleting `p` rows or columns starting at `k`.
///
/// # Errors
/// `ValueError` for a range outside the matrix.
pub fn qr_delete(
    q: &NdArray<f64>,
    r: &NdArray<f64>,
    k: usize,
    p: usize,
    axis: QrAxis,
) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let (a, m, n, mode) = product(q, r)?;
    match axis {
        QrAxis::Row => {
            if p == 0 || k + p > m {
                return Err(value_error("row deletion out of range"));
            }
            let mut out = Vec::with_capacity((m - p) * n);
            out.extend_from_slice(&a[..k * n]);
            out.extend_from_slice(&a[(k + p) * n..]);
            refactor(out, m - p, n, mode)
        }
        QrAxis::Col => {
            if p == 0 || k + p > n {
                return Err(value_error("column deletion out of range"));
            }
            let mut out = Vec::with_capacity(m * (n - p));
            for i in 0..m {
                out.extend_from_slice(&a[i * n..i * n + k]);
                out.extend_from_slice(&a[i * n + k + p..(i + 1) * n]);
            }
            refactor(out, m, n - p, mode)
        }
    }
}

/// `scipy.linalg.clarkson_woodruff_transform(input_matrix, sketch_size, rng=seed)`: the CountSketch `S A` of `A` with `S` a
/// `sketch_size x m` sparse matrix with one random `+-1` in each column. The hash buckets and signs come from the same
/// `default_rng` (PCG64) stream as NumPy's (`integers`, then `choice`), so a seed gives SciPy's matrix.
///
/// # Errors
/// `ValueError` for a zero `sketch_size` or a matrix that is not two-dimensional.
pub fn clarkson_woodruff_transform(
    a: &NdArray<f64>,
    sketch_size: usize,
    seed: u64,
) -> Result<NdArray<f64>> {
    let (m, n) = dims(a)?;
    if sketch_size == 0 {
        return Err(value_error("sketch_size must be positive"));
    }
    let mut rng = num_rs::random::default_rng(Some(u128::from(seed)));
    let rows = rng
        .integers::<i64>(0, sketch_size as i128, &[m], false)?
        .to_vec();
    let picks = rng.choice_indices(2, &[m], true, None, true)?.to_vec();
    let ad = a.to_vec();
    let mut out = vec![0.0; sketch_size * n];
    for i in 0..m {
        let sign = if picks[i] == 0 { 1.0 } else { -1.0 };
        let target = usize::try_from(rows[i]).unwrap_or(0);
        for j in 0..n {
            out[target * n + j] += sign * ad[i * n + j];
        }
    }
    NdArray::from_vec(out, &[sketch_size, n])
}
