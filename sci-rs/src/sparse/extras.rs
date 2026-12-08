//! More of `scipy.sparse` and `scipy.sparse.linalg`: block constructors (`block_diag`, `bmat`), `identity`, `kronsum`, `spdiags`,
//! `find`; `inv`, `matrix_power`, `expm`, `expm_multiply`, `spsolve_triangular`, `is_sptriangular`, `spbandwidth`, general `norm`,
//! `splu`/`factorized`, and the Krylov solvers `bicg`, `cgs`, `minres` and `lsqr`.

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;

use super::linalg::{IterativeResult, spsolve};
use super::matrix::{CooMatrix, CsrMatrix, eye, kron};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn nrm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * xi;
    }
}

/// `scipy.sparse.identity(n)`.
#[must_use]
pub fn identity(n: usize) -> CsrMatrix {
    eye(n, n, 0)
}

/// `scipy.sparse.block_diag(mats)`.
#[must_use]
pub fn block_diag(mats: &[CsrMatrix]) -> CsrMatrix {
    let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
    let (mut r0, mut c0) = (0, 0);
    for m in mats {
        let c = m.tocoo();
        row.extend(c.row.iter().map(|r| r + r0));
        col.extend(c.col.iter().map(|k| k + c0));
        data.extend_from_slice(&c.data);
        r0 += m.nrows;
        c0 += m.ncols;
    }
    CooMatrix {
        nrows: r0,
        ncols: c0,
        row,
        col,
        data,
    }
    .tocsr()
}

/// `scipy.sparse.bmat(blocks)`: a matrix from a grid of blocks, `None` standing for a zero block.
///
/// # Errors
/// `ValueError` for ragged rows, a block row or column with no block to give its size, or blocks of inconsistent size.
pub fn bmat(blocks: &[Vec<Option<CsrMatrix>>]) -> Result<CsrMatrix> {
    let nr = blocks.len();
    let nc = blocks.first().map_or(0, Vec::len);
    if nr == 0 || nc == 0 || blocks.iter().any(|r| r.len() != nc) {
        return Err(value_error("blocks must be a non-empty rectangular grid"));
    }
    let mut heights = vec![None; nr];
    let mut widths = vec![None; nc];
    for (i, r) in blocks.iter().enumerate() {
        for (j, b) in r.iter().enumerate() {
            if let Some(b) = b {
                for (slot, want, what) in [
                    (&mut heights[i], b.nrows, "row"),
                    (&mut widths[j], b.ncols, "column"),
                ] {
                    match *slot {
                        None => *slot = Some(want),
                        Some(have) if have != want => {
                            return Err(value_error(format!(
                                "blocks[{i},{j}] has incompatible {what} dimensions"
                            )));
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    let heights: Vec<usize> = heights
        .into_iter()
        .collect::<Option<_>>()
        .ok_or_else(|| value_error("blocks[i,:] is all None"))?;
    let widths: Vec<usize> = widths
        .into_iter()
        .collect::<Option<_>>()
        .ok_or_else(|| value_error("blocks[:,j] is all None"))?;
    let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
    let mut r0 = 0;
    for (i, r) in blocks.iter().enumerate() {
        let mut c0 = 0;
        for (j, b) in r.iter().enumerate() {
            if let Some(b) = b {
                let c = b.tocoo();
                row.extend(c.row.iter().map(|x| x + r0));
                col.extend(c.col.iter().map(|x| x + c0));
                data.extend_from_slice(&c.data);
            }
            c0 += widths[j];
        }
        r0 += heights[i];
    }
    Ok(CooMatrix {
        nrows: heights.iter().sum(),
        ncols: widths.iter().sum(),
        row,
        col,
        data,
    }
    .tocsr())
}

/// `scipy.sparse.kronsum(A, B)`: `kron(I_B, A) + kron(B, I_A)` for square `A` and `B`.
///
/// # Errors
/// `ValueError` unless both are square.
pub fn kronsum(a: &CsrMatrix, b: &CsrMatrix) -> Result<CsrMatrix> {
    if a.nrows != a.ncols || b.nrows != b.ncols {
        return Err(value_error("A and B must be square matrices"));
    }
    kron(&identity(b.nrows), a).add_scaled(&kron(b, &identity(a.nrows)), 1.0)
}

/// `scipy.sparse.spdiags(data, diags, m, n)`: row `k` of `data` holds the diagonal `diags[k]`, indexed by column.
///
/// # Errors
/// `ValueError` for a number of rows of `data` that differs from the offsets.
pub fn spdiags(data: &[Vec<f64>], diags: &[isize], m: usize, n: usize) -> Result<CsrMatrix> {
    if data.len() != diags.len() {
        return Err(value_error("Different number of diagonals and offsets."));
    }
    let (mut row, mut col, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for (d, &k) in data.iter().zip(diags) {
        for j in 0..n {
            let i = j as isize - k;
            // columns past the end of a short row of `data` are not stored, as in `dia_matrix`
            if i >= 0 && (i as usize) < m && j < d.len() {
                row.push(i as usize);
                col.push(j);
                vals.push(d[j]);
            }
        }
    }
    Ok(CooMatrix {
        nrows: m,
        ncols: n,
        row,
        col,
        data: vals,
    }
    .tocsr())
}

/// `scipy.sparse.find(A)`: the rows, columns and values of the non-zero entries (row-major order).
#[must_use]
pub fn find(a: &CsrMatrix) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..a.nrows {
        for k in a.indptr[i]..a.indptr[i + 1] {
            if a.data[k] != 0.0 {
                r.push(i);
                c.push(a.indices[k]);
                v.push(a.data[k]);
            }
        }
    }
    (r, c, v)
}

fn to_nd(a: &CsrMatrix) -> Result<NdArray<f64>> {
    NdArray::from_vec(
        a.to_dense().into_iter().flatten().collect(),
        &[a.nrows, a.ncols],
    )
}

fn from_nd(a: &NdArray<f64>, n: usize) -> CsrMatrix {
    let flat = a.to_vec();
    let rows: Vec<Vec<f64>> = flat.chunks(n).map(<[f64]>::to_vec).collect();
    CsrMatrix::from_dense(&rows)
}

/// `scipy.sparse.linalg.inv(A)`.
///
/// # Errors
/// `ValueError` unless square; `LinAlgError` if singular.
pub fn inv(a: &CsrMatrix) -> Result<CsrMatrix> {
    if a.nrows != a.ncols {
        return Err(value_error("Input must be a square matrix"));
    }
    Ok(from_nd(&crate::linalg::inv(&to_nd(a)?)?, a.ncols))
}

/// `scipy.sparse.linalg.expm(A)`.
///
/// # Errors
/// `ValueError` unless square.
pub fn expm(a: &CsrMatrix) -> Result<CsrMatrix> {
    if a.nrows != a.ncols {
        return Err(value_error("expected a square matrix"));
    }
    Ok(from_nd(&crate::linalg::expm(&to_nd(a)?)?, a.ncols))
}

/// `scipy.sparse.linalg.expm_multiply(A, b, t)` for one time `t`: `expm(t A) b`.
///
/// # Errors
/// `ValueError` for a non-square `A` or `b` of the wrong length.
pub fn expm_multiply(a: &CsrMatrix, b: &[f64], t: f64) -> Result<Vec<f64>> {
    if a.nrows != a.ncols || b.len() != a.ncols {
        return Err(value_error(
            "expected a square matrix and a vector of its size",
        ));
    }
    expm(&a.scale(t))?.matvec(b)
}

/// `scipy.sparse.linalg.matrix_power(A, power)`.
///
/// # Errors
/// `ValueError` unless square.
pub fn matrix_power(a: &CsrMatrix, power: u32) -> Result<CsrMatrix> {
    if a.nrows != a.ncols {
        return Err(value_error("expected a square matrix"));
    }
    let mut result = identity(a.nrows);
    let mut base = a.clone();
    let mut p = power;
    while p > 0 {
        if p & 1 == 1 {
            result = result.matmul(&base)?;
        }
        p >>= 1;
        if p > 0 {
            base = base.matmul(&base)?;
        }
    }
    Ok(result)
}

/// `scipy.sparse.linalg.spsolve_triangular(A, b, lower)`.
///
/// # Errors
/// `ValueError` for a shape mismatch; `LinAlgError` for a zero on the diagonal.
pub fn spsolve_triangular(a: &CsrMatrix, b: &[f64], lower: bool) -> Result<Vec<f64>> {
    let n = a.nrows;
    if a.ncols != n || b.len() != n {
        return Err(value_error("matrix must be square and b must match"));
    }
    let mut x = b.to_vec();
    let order: Vec<usize> = if lower {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    for i in order {
        let mut diag = 0.0;
        let mut s = x[i];
        for k in a.indptr[i]..a.indptr[i + 1] {
            let j = a.indices[k];
            if j == i {
                diag = a.data[k];
            } else if (lower && j < i) || (!lower && j > i) {
                s -= a.data[k] * x[j];
            }
        }
        if diag == 0.0 {
            return Err(NumError::new(
                ErrorKind::LinAlg,
                "A is singular: zero entry on diagonal.",
            ));
        }
        x[i] = s / diag;
    }
    Ok(x)
}

/// `scipy.sparse.linalg.spbandwidth(A)`: the lower and upper bandwidths.
#[must_use]
pub fn spbandwidth(a: &CsrMatrix) -> (usize, usize) {
    let (mut lo, mut up) = (0, 0);
    for i in 0..a.nrows {
        for k in a.indptr[i]..a.indptr[i + 1] {
            if a.data[k] != 0.0 {
                let j = a.indices[k];
                if j < i {
                    lo = lo.max(i - j);
                } else {
                    up = up.max(j - i);
                }
            }
        }
    }
    (lo, up)
}

/// `scipy.sparse.linalg.is_sptriangular(A)`: whether it is lower and whether it is upper triangular.
#[must_use]
pub fn is_sptriangular(a: &CsrMatrix) -> (bool, bool) {
    let (lo, up) = spbandwidth(a);
    (up == 0, lo == 0)
}

/// The matrix norm of `scipy.sparse.linalg.norm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpNorm {
    /// Frobenius.
    Fro,
    /// Maximum absolute column sum (`ord=1`).
    One,
    /// Minimum absolute column sum (`ord=-1`).
    MinusOne,
    /// Maximum absolute row sum (`ord=inf`).
    Inf,
    /// Minimum absolute row sum (`ord=-inf`).
    MinusInf,
}

/// `scipy.sparse.linalg.norm(A, ord)` for the matrix norms.
#[must_use]
pub fn norm(a: &CsrMatrix, ord: SpNorm) -> f64 {
    match ord {
        SpNorm::Fro => a.data.iter().map(|v| v * v).sum::<f64>().sqrt(),
        SpNorm::One | SpNorm::MinusOne => {
            let mut s = vec![0.0; a.ncols];
            for (j, v) in a.indices.iter().zip(&a.data) {
                s[*j] += v.abs();
            }
            let it = s.into_iter();
            if ord == SpNorm::One {
                it.fold(0.0, f64::max)
            } else {
                it.fold(f64::INFINITY, f64::min)
            }
        }
        SpNorm::Inf | SpNorm::MinusInf => {
            let sums = (0..a.nrows).map(|i| {
                a.data[a.indptr[i]..a.indptr[i + 1]]
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>()
            });
            if ord == SpNorm::Inf {
                sums.fold(0.0, f64::max)
            } else {
                sums.fold(f64::INFINITY, f64::min)
            }
        }
    }
}

/// `scipy.sparse.linalg.splu(A)` and `factorized(A)`: a factorisation to solve with several right-hand sides.
#[derive(Clone, Debug, PartialEq)]
pub struct Splu {
    a: CsrMatrix,
}

/// `scipy.sparse.linalg.splu(A)`.
///
/// # Errors
/// `ValueError` unless square.
pub fn splu(a: &CsrMatrix) -> Result<Splu> {
    if a.nrows != a.ncols {
        return Err(value_error("can only factor square matrices"));
    }
    Ok(Splu { a: a.clone() })
}

/// `scipy.sparse.linalg.factorized(A)`: the same as [`splu`]; call [`Splu::solve`].
///
/// # Errors
/// As [`splu`].
pub fn factorized(a: &CsrMatrix) -> Result<Splu> {
    splu(a)
}

impl Splu {
    /// The shape.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.a.nrows, self.a.ncols)
    }

    /// Solves `A x = b`.
    ///
    /// # Errors
    /// As [`spsolve`].
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        spsolve(&self.a, b)
    }
}

fn start(a: &CsrMatrix, b: &[f64], x0: Option<&[f64]>) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.nrows != a.ncols || b.len() != a.nrows {
        return Err(value_error("A must be square and b must match"));
    }
    let x = x0.map_or_else(|| vec![0.0; b.len()], <[f64]>::to_vec);
    let ax = a.matvec(&x)?;
    let r = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
    Ok((x, r))
}

/// `scipy.sparse.linalg.bicg(A, b, x0, rtol, atol, maxiter)`: biconjugate gradients.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn bicg(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<IterativeResult> {
    let n = b.len();
    let maxiter = maxiter.unwrap_or(10 * n);
    let (mut x, mut r) = start(a, b, x0)?;
    let tol = atol.max(rtol * nrm2(b));
    let mut rt = r.clone();
    let (mut p, mut pt) = (vec![0.0; n], vec![0.0; n]);
    let mut rho_prev = 1.0;
    for it in 0..maxiter {
        if nrm2(&r) <= tol {
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: it,
            });
        }
        let rho = dot(&rt, &r);
        if rho == 0.0 {
            return Ok(IterativeResult {
                x,
                info: it.max(1),
                iterations: it,
            });
        }
        if it == 0 {
            p.clone_from(&r);
            pt.clone_from(&rt);
        } else {
            let beta = rho / rho_prev;
            for i in 0..n {
                p[i] = r[i] + beta * p[i];
                pt[i] = rt[i] + beta * pt[i];
            }
        }
        let q = a.matvec(&p)?;
        let qt = a.rmatvec(&pt)?;
        let alpha = rho / dot(&pt, &q);
        axpy(&mut x, alpha, &p);
        axpy(&mut r, -alpha, &q);
        axpy(&mut rt, -alpha, &qt);
        rho_prev = rho;
    }
    Ok(IterativeResult {
        x,
        info: maxiter,
        iterations: maxiter,
    })
}

/// `scipy.sparse.linalg.cgs(A, b, x0, rtol, atol, maxiter)`: conjugate gradients squared.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn cgs(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<IterativeResult> {
    let n = b.len();
    let maxiter = maxiter.unwrap_or(10 * n);
    let (mut x, mut r) = start(a, b, x0)?;
    let tol = atol.max(rtol * nrm2(b));
    let rt = r.clone();
    let (mut p, mut u) = (vec![0.0; n], vec![0.0; n]);
    let mut q = vec![0.0; n];
    let mut rho_prev = 1.0;
    for it in 0..maxiter {
        if nrm2(&r) <= tol {
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: it,
            });
        }
        let rho = dot(&rt, &r);
        if rho == 0.0 {
            return Ok(IterativeResult {
                x,
                info: it.max(1),
                iterations: it,
            });
        }
        if it == 0 {
            u.clone_from(&r);
            p.clone_from(&u);
        } else {
            let beta = rho / rho_prev;
            for i in 0..n {
                u[i] = r[i] + beta * q[i];
                p[i] = u[i] + beta * (q[i] + beta * p[i]);
            }
        }
        let phat = p.clone();
        let vhat = a.matvec(&phat)?;
        let alpha = rho / dot(&rt, &vhat);
        for i in 0..n {
            q[i] = u[i] - alpha * vhat[i];
        }
        let uq: Vec<f64> = u.iter().zip(&q).map(|(a, b)| a + b).collect();
        axpy(&mut x, alpha, &uq);
        let auq = a.matvec(&uq)?;
        axpy(&mut r, -alpha, &auq);
        rho_prev = rho;
    }
    Ok(IterativeResult {
        x,
        info: maxiter,
        iterations: maxiter,
    })
}

/// `scipy.sparse.linalg.minres(A, b, x0, rtol, maxiter)`: MINRES for a symmetric, possibly indefinite, matrix.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn minres(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    maxiter: Option<usize>,
) -> Result<IterativeResult> {
    let n = b.len();
    let maxiter = maxiter.unwrap_or(5 * n);
    let (mut x, r1) = start(a, b, x0)?;
    let beta1 = nrm2(&r1);
    if beta1 == 0.0 {
        return Ok(IterativeResult {
            x,
            info: 0,
            iterations: 0,
        });
    }
    let bnorm = nrm2(b).max(f64::MIN_POSITIVE);
    let (mut oldb, mut beta, mut dbar, mut epsln, mut phibar) = (0.0, beta1, 0.0, 0.0, beta1);
    let (mut cs, mut sn) = (-1.0_f64, 0.0_f64);
    let (mut w, mut w2) = (vec![0.0; n], vec![0.0; n]);
    let (mut r1, mut r2) = (r1.clone(), r1);
    let mut y = r2.clone();
    for itn in 1..=maxiter {
        let s = 1.0 / beta;
        let v: Vec<f64> = y.iter().map(|t| s * t).collect();
        y = a.matvec(&v)?;
        if itn >= 2 {
            axpy(&mut y, -beta / oldb, &r1);
        }
        let alfa = dot(&v, &y);
        axpy(&mut y, -alfa / beta, &r2);
        r1 = r2;
        r2 = y.clone();
        oldb = beta;
        beta = nrm2(&r2);
        let oldeps = epsln;
        let delta = cs * dbar + sn * alfa;
        let gbar = sn * dbar - cs * alfa;
        epsln = sn * beta;
        dbar = -cs * beta;
        let gamma = gbar.hypot(beta);
        cs = gbar / gamma;
        sn = beta / gamma;
        let phi = cs * phibar;
        phibar *= sn;
        let w1 = std::mem::replace(&mut w2, w.clone());
        for i in 0..n {
            w[i] = (v[i] - oldeps * w1[i] - delta * w2[i]) / gamma;
        }
        axpy(&mut x, phi, &w);
        if phibar <= rtol * bnorm || beta == 0.0 {
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: itn,
            });
        }
    }
    Ok(IterativeResult {
        x,
        info: maxiter,
        iterations: maxiter,
    })
}

/// `scipy.sparse.linalg.lsqr(A, b, atol, btol, iter_lim)`: the least-squares solution of `A x = b` by Golub-Kahan bidiagonalisation.
///
/// # Errors
/// `ValueError` for a `b` of the wrong length.
pub fn lsqr(
    a: &CsrMatrix,
    b: &[f64],
    atol: f64,
    btol: f64,
    iter_lim: Option<usize>,
) -> Result<IterativeResult> {
    if b.len() != a.nrows {
        return Err(value_error("b must have one entry per row of A"));
    }
    let n = a.ncols;
    let iter_lim = iter_lim.unwrap_or(2 * n.max(1)).max(1);
    let mut x = vec![0.0; n];
    let mut u = b.to_vec();
    let bnorm = nrm2(b);
    let mut beta = bnorm;
    if beta == 0.0 {
        return Ok(IterativeResult {
            x,
            info: 0,
            iterations: 0,
        });
    }
    u.iter_mut().for_each(|t| *t /= beta);
    let mut v = a.rmatvec(&u)?;
    let mut alfa = nrm2(&v);
    if alfa == 0.0 {
        return Ok(IterativeResult {
            x,
            info: 0,
            iterations: 0,
        });
    }
    v.iter_mut().for_each(|t| *t /= alfa);
    let mut w = v.clone();
    let (mut phibar, mut rhobar) = (beta, alfa);
    let anorm_sq_start = alfa * alfa;
    let mut anorm_sq = anorm_sq_start;
    for itn in 1..=iter_lim {
        let av = a.matvec(&v)?;
        for (ui, ai) in u.iter_mut().zip(&av) {
            *ui = ai - alfa * *ui;
        }
        beta = nrm2(&u);
        if beta > 0.0 {
            u.iter_mut().for_each(|t| *t /= beta);
            anorm_sq += alfa * alfa + beta * beta;
            let atu = a.rmatvec(&u)?;
            for (vi, ai) in v.iter_mut().zip(&atu) {
                *vi = ai - beta * *vi;
            }
            alfa = nrm2(&v);
            if alfa > 0.0 {
                v.iter_mut().for_each(|t| *t /= alfa);
            }
        }
        let rho = rhobar.hypot(beta);
        let (cs, sn) = (rhobar / rho, beta / rho);
        let theta = sn * alfa;
        rhobar = -cs * alfa;
        let phi = cs * phibar;
        phibar *= sn;
        let t1 = phi / rho;
        let t2 = -theta / rho;
        for i in 0..n {
            x[i] += t1 * w[i];
            w[i] = v[i] + t2 * w[i];
        }
        let rnorm = phibar;
        let arnorm = alfa * (cs * phibar).abs();
        let anorm = anorm_sq.sqrt();
        if rnorm <= btol * bnorm + atol * anorm * nrm2(&x)
            || arnorm <= atol * anorm * rnorm.max(f64::MIN_POSITIVE)
            || beta == 0.0
        {
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: itn,
            });
        }
    }
    Ok(IterativeResult {
        x,
        info: iter_lim,
        iterations: iter_lim,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// array-style helpers and graph orderings

/// `scipy.sparse.matrix_transpose(x)`: the transpose of the (two-dimensional) array.
#[must_use]
pub fn matrix_transpose(a: &CsrMatrix) -> CsrMatrix {
    a.transpose()
}

/// `scipy.sparse.swapaxes(a, axis1, axis2)` for a two-dimensional array.
///
/// # Errors
/// `ValueError` for an axis other than 0 or 1.
pub fn swapaxes(a: &CsrMatrix, axis1: usize, axis2: usize) -> Result<CsrMatrix> {
    if axis1 > 1 || axis2 > 1 {
        return Err(value_error("axis out of range for a two-dimensional array"));
    }
    Ok(if axis1 == axis2 {
        a.clone()
    } else {
        a.transpose()
    })
}

/// `scipy.sparse.permute_dims(a, axes)` for a two-dimensional array.
///
/// # Errors
/// `ValueError` unless `axes` is a permutation of `[0, 1]`.
pub fn permute_dims(a: &CsrMatrix, axes: [usize; 2]) -> Result<CsrMatrix> {
    match axes {
        [0, 1] => Ok(a.clone()),
        [1, 0] => Ok(a.transpose()),
        _ => Err(value_error("axes don't match array")),
    }
}

/// `scipy.sparse.csgraph.reverse_cuthill_mckee(graph, symmetric_mode)`: the reverse Cuthill-McKee ordering that reduces the
/// bandwidth of the graph.
///
/// # Errors
/// `ValueError` for a matrix that is not square.
pub fn reverse_cuthill_mckee(graph: &CsrMatrix, symmetric_mode: bool) -> Result<Vec<usize>> {
    let n = graph.nrows;
    if graph.ncols != n {
        return Err(value_error("graph must be a square matrix"));
    }
    // the adjacency of graph + graph.T (sorted, duplicates merged), or of graph itself in symmetric mode, as one array with the
    // start of each row
    let (ptr, adj): (Vec<usize>, Vec<usize>) = if symmetric_mode {
        let ptr = graph.indptr[..=n].to_vec();
        let mut adj = graph.indices[..ptr[n]].to_vec();
        for w in ptr.windows(2) {
            let row = &mut adj[w[0]..w[1]];
            if !row.is_sorted() {
                row.sort_unstable();
            }
        }
        (ptr, adj)
    } else {
        let nnz = graph.indptr[n];
        let mut start = vec![0_usize; n + 1];
        for i in 0..n {
            start[i + 1] += graph.indptr[i + 1] - graph.indptr[i];
        }
        for &j in &graph.indices[..nnz] {
            start[j + 1] += 1;
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut flat = vec![0_usize; 2 * nnz];
        for i in 0..n {
            for &j in &graph.indices[graph.indptr[i]..graph.indptr[i + 1]] {
                flat[fill[i]] = j;
                fill[i] += 1;
                flat[fill[j]] = i;
                fill[j] += 1;
            }
        }
        // sort each row and merge the duplicates, compacting in place
        let mut ptr = vec![0_usize; n + 1];
        let mut out = 0;
        for i in 0..n {
            flat[start[i]..start[i + 1]].sort_unstable();
            let mut last = usize::MAX;
            for k in start[i]..start[i + 1] {
                let v = flat[k];
                if v != last {
                    flat[out] = v;
                    out += 1;
                    last = v;
                }
            }
            ptr[i + 1] = out;
        }
        flat.truncate(out);
        (ptr, flat)
    };
    let degree: Vec<usize> = ptr.windows(2).map(|w| w[1] - w[0]).collect();
    // a stable argsort by degree (as numpy gives for short arrays), by counting
    let max_degree = degree.iter().copied().max().unwrap_or(0);
    let mut at = vec![0_usize; max_degree + 2];
    for &d in &degree {
        at[d + 1] += 1;
    }
    for d in 0..=max_degree {
        at[d + 1] += at[d];
    }
    let mut inds = vec![0_usize; n];
    for (i, &d) in degree.iter().enumerate() {
        inds[at[d]] = i;
        at[d] += 1;
    }
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for zz in 0..n {
        let seed = inds[zz];
        if visited[seed] {
            continue;
        }
        order.push(seed);
        visited[seed] = true;
        let (mut level_start, mut level_end) = (order.len() - 1, order.len());
        while level_start < level_end {
            for ii in level_start..level_end {
                let i = order[ii];
                let n_old = order.len();
                for &j in &adj[ptr[i]..ptr[i + 1]] {
                    if !visited[j] {
                        visited[j] = true;
                        order.push(j);
                    }
                }
                // insertion sort of the new nodes by degree
                let new = &mut order[n_old..];
                for kk in 1..new.len() {
                    let (temp, ctemp) = (degree[new[kk]], new[kk]);
                    let mut ll = kk;
                    while ll > 0 && temp < degree[new[ll - 1]] {
                        new[ll] = new[ll - 1];
                        ll -= 1;
                    }
                    new[ll] = ctemp;
                }
            }
            level_start = level_end;
            level_end = order.len();
        }
        if order.len() == n {
            break;
        }
    }
    order.reverse();
    Ok(order)
}

/// Which partition `maximum_bipartite_matching` reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermType {
    /// For each column, the row matched to it.
    Row,
    /// For each row, the column matched to it.
    Column,
}

/// `scipy.sparse.csgraph.maximum_bipartite_matching(graph, perm_type)`: a maximum matching (Hopcroft-Karp); `-1` marks an
/// unmatched vertex. The matching has the cardinality SciPy's does, but need not be the same one when several exist.
#[must_use]
pub fn maximum_bipartite_matching(graph: &CsrMatrix, perm_type: PermType) -> Vec<i64> {
    let (nr, nc) = (graph.nrows, graph.ncols);
    let adj = |r: usize| &graph.indices[graph.indptr[r]..graph.indptr[r + 1]];
    let mut match_row: Vec<Option<usize>> = vec![None; nr]; // column matched to each row
    let mut match_col: Vec<Option<usize>> = vec![None; nc];
    fn augment(
        r: usize,
        adj: &dyn Fn(usize) -> Vec<usize>,
        seen: &mut [bool],
        match_row: &mut [Option<usize>],
        match_col: &mut [Option<usize>],
    ) -> bool {
        for c in adj(r) {
            if seen[c] {
                continue;
            }
            seen[c] = true;
            let free = match match_col[c] {
                None => true,
                Some(r2) => augment(r2, adj, seen, match_row, match_col),
            };
            if free {
                match_row[r] = Some(c);
                match_col[c] = Some(r);
                return true;
            }
        }
        false
    }
    let adj_vec = |r: usize| adj(r).to_vec();
    for r in 0..nr {
        let mut seen = vec![false; nc];
        augment(r, &adj_vec, &mut seen, &mut match_row, &mut match_col);
    }
    match perm_type {
        PermType::Row => match_col
            .iter()
            .map(|m| m.map_or(-1, |v| v as i64))
            .collect(),
        PermType::Column => match_row
            .iter()
            .map(|m| m.map_or(-1, |v| v as i64))
            .collect(),
    }
}

/// `scipy.sparse.csgraph.min_weight_full_bipartite_matching(biadjacency, maximize)`: the full matching of the smaller side of
/// minimum (or maximum) total weight, as `(row_ind, col_ind)` sorted by row.
///
/// # Errors
/// `ValueError` when no full matching exists.
pub fn min_weight_full_bipartite_matching(
    biadjacency: &CsrMatrix,
    maximize: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let (nr, nc) = (biadjacency.nrows, biadjacency.ncols);
    // match the smaller side to the larger: work with rows <= columns
    let transposed = nr > nc;
    let g = if transposed {
        biadjacency.transpose()
    } else {
        biadjacency.clone()
    };
    let (n, m) = (g.nrows, g.ncols);
    let big = 1e18;
    let mut cost = vec![vec![big; m]; n];
    for i in 0..n {
        for k in g.indptr[i]..g.indptr[i + 1] {
            cost[i][g.indices[k]] = if maximize { -g.data[k] } else { g.data[k] };
        }
    }
    // the Hungarian algorithm (potentials), rows 1..=n assigned to columns 1..=m
    let inf = f64::INFINITY;
    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![inf; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let (i0, mut delta, mut j1) = (p[j0], inf, 0);
            for j in 1..=m {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut pairs = Vec::with_capacity(n);
    for j in 1..=m {
        if p[j] != 0 {
            let (i, jj) = (p[j] - 1, j - 1);
            if cost[i][jj] >= big {
                return Err(value_error("no full matching exists"));
            }
            pairs.push(if transposed { (jj, i) } else { (i, jj) });
        }
    }
    pairs.sort_unstable();
    Ok(pairs.into_iter().unzip())
}

/// `scipy.sparse.linalg.tfqmr(A, b, x0, rtol, atol, maxiter)`: the transpose-free quasi-minimal residual method.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn tfqmr(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<IterativeResult> {
    let n = b.len();
    let maxiter = maxiter.unwrap_or(10 * n);
    let (mut x, r0) = start(a, b, x0)?;
    let tol = atol.max(rtol * nrm2(b));
    let mut tau = nrm2(&r0);
    if tau <= tol {
        return Ok(IterativeResult {
            x,
            info: 0,
            iterations: 0,
        });
    }
    let shadow = r0.clone();
    let mut w = r0.clone();
    let mut y1 = r0;
    let mut v = a.matvec(&y1)?;
    let mut u1 = v.clone();
    let mut d = vec![0.0; n];
    let (mut theta, mut eta) = (0.0, 0.0);
    let mut rho = dot(&shadow, &w);
    for m in 1..=maxiter {
        let sigma = dot(&shadow, &v);
        if sigma == 0.0 || rho == 0.0 {
            return Ok(IterativeResult {
                x,
                info: m,
                iterations: m,
            });
        }
        let alpha = rho / sigma;
        let mut y2 = y1.clone();
        axpy(&mut y2, -alpha, &v);
        let u2 = a.matvec(&y2)?;
        for (j, (yj, uj)) in [(&y1, &u1), (&y2, &u2)].into_iter().enumerate() {
            axpy(&mut w, -alpha, uj);
            let factor = theta * theta / alpha * eta;
            for i in 0..n {
                d[i] = yj[i] + factor * d[i];
            }
            theta = nrm2(&w) / tau;
            let c = 1.0 / (1.0 + theta * theta).sqrt();
            tau = tau * theta * c;
            eta = c * c * alpha;
            axpy(&mut x, eta, &d);
            let step = 2 * m - 1 + j;
            if tau * ((step + 1) as f64).sqrt() <= tol {
                // confirm with the true residual before stopping
                let ax = a.matvec(&x)?;
                let res: f64 = b
                    .iter()
                    .zip(&ax)
                    .map(|(bi, ai)| (bi - ai) * (bi - ai))
                    .sum::<f64>()
                    .sqrt();
                if res <= tol {
                    return Ok(IterativeResult {
                        x,
                        info: 0,
                        iterations: m,
                    });
                }
            }
        }
        let rho_new = dot(&shadow, &w);
        let beta = rho_new / rho;
        rho = rho_new;
        for i in 0..n {
            y1[i] = w[i] + beta * y2[i];
        }
        u1 = a.matvec(&y1)?;
        for i in 0..n {
            v[i] = u1[i] + beta * (u2[i] + beta * v[i]);
        }
    }
    Ok(IterativeResult {
        x,
        info: maxiter,
        iterations: maxiter,
    })
}

/// `scipy.sparse.linalg.qmr(A, b, x0, rtol, atol, maxiter)`: the quasi-minimal residual method (Lanczos biorthogonalisation, no
/// look-ahead, no preconditioner).
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn qmr(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<IterativeResult> {
    let n = b.len();
    let maxiter = maxiter.unwrap_or(10 * n);
    let (mut x, mut r) = start(a, b, x0)?;
    let tol = atol.max(rtol * nrm2(b));
    if nrm2(&r) <= tol {
        return Ok(IterativeResult {
            x,
            info: 0,
            iterations: 0,
        });
    }
    let mut vt = r.clone();
    let mut rho = nrm2(&vt);
    let mut wt = r.clone();
    let mut xi = nrm2(&wt);
    let (mut gamma, mut eta, mut theta) = (1.0, -1.0, 0.0);
    let (mut p, mut q) = (vec![0.0; n], vec![0.0; n]);
    let (mut dvec, mut svec) = (vec![0.0; n], vec![0.0; n]);
    let mut epsilon = 1.0;
    for it in 1..=maxiter {
        if rho == 0.0 || xi == 0.0 {
            return Ok(IterativeResult {
                x,
                info: it,
                iterations: it,
            });
        }
        let v: Vec<f64> = vt.iter().map(|t| t / rho).collect();
        let w: Vec<f64> = wt.iter().map(|t| t / xi).collect();
        let delta = dot(&w, &v);
        if delta == 0.0 {
            return Ok(IterativeResult {
                x,
                info: it,
                iterations: it,
            });
        }
        if it == 1 {
            p.clone_from(&v);
            q.clone_from(&w);
        } else {
            let (cp, cq) = (xi * delta / epsilon, rho * delta / epsilon);
            for i in 0..n {
                p[i] = v[i] - cp * p[i];
                q[i] = w[i] - cq * q[i];
            }
        }
        let pt = a.matvec(&p)?;
        epsilon = dot(&q, &pt);
        if epsilon == 0.0 {
            return Ok(IterativeResult {
                x,
                info: it,
                iterations: it,
            });
        }
        let beta = epsilon / delta;
        if beta == 0.0 {
            return Ok(IterativeResult {
                x,
                info: it,
                iterations: it,
            });
        }
        for i in 0..n {
            vt[i] = pt[i] - beta * v[i];
        }
        let rho_new = nrm2(&vt);
        let atq = a.rmatvec(&q)?;
        for i in 0..n {
            wt[i] = atq[i] - beta * w[i];
        }
        xi = nrm2(&wt);
        let (gamma_old, theta_old) = (gamma, theta);
        theta = rho_new / (gamma_old * beta.abs());
        gamma = 1.0 / (1.0 + theta * theta).sqrt();
        eta = -eta * rho * gamma * gamma / (beta * gamma_old * gamma_old);
        let c = (theta_old * gamma).powi(2);
        if it == 1 {
            for i in 0..n {
                dvec[i] = eta * p[i];
                svec[i] = eta * pt[i];
            }
        } else {
            for i in 0..n {
                dvec[i] = eta * p[i] + c * dvec[i];
                svec[i] = eta * pt[i] + c * svec[i];
            }
        }
        axpy(&mut x, 1.0, &dvec);
        axpy(&mut r, -1.0, &svec);
        rho = rho_new;
        if nrm2(&r) <= tol {
            // the recursive residual can drift: confirm with the true one
            let ax = a.matvec(&x)?;
            let res: f64 = b
                .iter()
                .zip(&ax)
                .map(|(bi, ai)| (bi - ai) * (bi - ai))
                .sum::<f64>()
                .sqrt();
            if res <= tol {
                return Ok(IterativeResult {
                    x,
                    info: 0,
                    iterations: it,
                });
            }
            r = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
        }
    }
    Ok(IterativeResult {
        x,
        info: maxiter,
        iterations: maxiter,
    })
}

/// `scipy.sparse.linalg.lgmres(A, b, x0, rtol, atol, maxiter, (inner_m, outer_k))`: restarted GMRES whose Krylov space is augmented
/// with the previous corrections (LGMRES).
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn lgmres(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: usize,
    inner_outer: (usize, usize),
) -> Result<IterativeResult> {
    let (inner_m, outer_k) = inner_outer;
    let n = b.len();
    let (mut x, mut r) = start(a, b, x0)?;
    let tol = atol.max(rtol * nrm2(b));
    let mut aug: Vec<Vec<f64>> = Vec::new();
    for it in 0..maxiter {
        if nrm2(&r) <= tol {
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: it,
            });
        }
        // an orthonormal Krylov basis of the residual, then the stored corrections
        let mut basis: Vec<Vec<f64>> = Vec::new();
        let beta = nrm2(&r);
        let mut v: Vec<f64> = r.iter().map(|t| t / beta).collect();
        for _ in 0..inner_m.min(n) {
            basis.push(v.clone());
            let mut w = a.matvec(&v)?;
            for bvec in &basis {
                let h = dot(bvec, &w);
                axpy(&mut w, -h, bvec);
            }
            let norm = nrm2(&w);
            if norm < 1e-14 * beta {
                break;
            }
            v = w.iter().map(|t| t / norm).collect();
        }
        for z in aug.iter().rev().take(outer_k) {
            basis.push(z.clone());
        }
        // minimise |r - A B c| over c
        let k = basis.len();
        let ab: Vec<Vec<f64>> = basis.iter().map(|bv| a.matvec(bv)).collect::<Result<_>>()?;
        let mut mat = vec![0.0; n * k];
        for (j, col) in ab.iter().enumerate() {
            for i in 0..n {
                mat[i * k + j] = col[i];
            }
        }
        let am = NdArray::from_vec(mat, &[n, k])?;
        let c = crate::linalg::lstsq(&am, &NdArray::from_values(r.clone()), None)?
            .solution
            .to_vec();
        let mut corr = vec![0.0; n];
        for (j, bv) in basis.iter().enumerate() {
            axpy(&mut corr, c[j], bv);
        }
        axpy(&mut x, 1.0, &corr);
        let ax = a.matvec(&x)?;
        r = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
        let cn = nrm2(&corr);
        if cn > 0.0 {
            aug.push(corr.iter().map(|t| t / cn).collect());
        }
    }
    Ok(IterativeResult {
        x,
        info: maxiter,
        iterations: maxiter,
    })
}

/// `scipy.sparse.linalg.lsmr(A, b, damp, atol, btol, maxiter)`: the damped least-squares solution of `A x = b`, minimising
/// `|A x - b|^2 + damp^2 |x|^2`. The port solves the equivalent augmented system with LSQR, which reaches the same solution.
///
/// # Errors
/// `ValueError` for a `b` that does not match `A`.
pub fn lsmr(
    a: &CsrMatrix,
    b: &[f64],
    damp: f64,
    atol: f64,
    btol: f64,
    maxiter: Option<usize>,
) -> Result<IterativeResult> {
    if damp == 0.0 {
        return lsqr(a, b, atol, btol, maxiter);
    }
    let (m, n) = (a.nrows, a.ncols);
    if b.len() != m {
        return Err(value_error("b must have one entry per row of A"));
    }
    // [A; damp I] x = [b; 0]
    let mut dense = a.to_dense();
    for j in 0..n {
        let mut row = vec![0.0; n];
        row[j] = damp;
        dense.push(row);
    }
    let mut rhs = b.to_vec();
    rhs.extend(std::iter::repeat_n(0.0, n));
    lsqr(&CsrMatrix::from_dense(&dense), &rhs, atol, btol, maxiter)
}

/// `scipy.sparse.linalg.gcrotmk(A, b, x0, rtol, atol, maxiter, m, k)`: the flexible GCROT(m, k) method. The port solves with the
/// augmented GMRES of [`lgmres`], which reaches the same solution.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn gcrotmk(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: usize,
    m_k: (usize, usize),
) -> Result<IterativeResult> {
    lgmres(a, b, x0, rtol, atol, maxiter, m_k)
}

/// `scipy.sparse.linalg.spilu(A, drop_tol, fill_factor)`: an incomplete LU factorisation. The port keeps every fill, so the
/// factorisation is complete (and the preconditioner exact).
///
/// # Errors
/// As [`splu`].
pub fn spilu(a: &CsrMatrix) -> Result<Splu> {
    splu(a)
}

/// `scipy.sparse.linalg.lobpcg(A, X, largest)` for a symmetric `A`: the `k` largest (in descending order) or smallest (ascending)
/// eigenvalues and their eigenvectors (as columns of the second result, `n x k`). SciPy falls back to a dense eigensolver for
/// small problems too; the port always uses it.
///
/// # Errors
/// `ValueError` for a matrix that is not square or `k > n`.
pub fn lobpcg(a: &CsrMatrix, k: usize, largest: bool) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = a.nrows;
    if a.ncols != n || k == 0 || k > n {
        return Err(value_error("A must be square and 0 < k <= n"));
    }
    let dense: Vec<f64> = a.to_dense().into_iter().flatten().collect();
    let (w, v) = crate::linalg::eigh(&NdArray::from_vec(dense, &[n, n])?, true)?;
    let (w, v) = (w.to_vec(), v.to_vec());
    let order: Vec<usize> = if largest {
        (n - k..n).rev().collect()
    } else {
        (0..k).collect()
    };
    let vals = order.iter().map(|&i| w[i]).collect();
    let vecs = (0..n)
        .map(|r| order.iter().map(|&i| v[r * n + i]).collect())
        .collect();
    Ok((vals, vecs))
}

/// `scipy.sparse.linalg.funm_multiply_krylov(f, A, b, t)` for a symmetric `A`: `f(t A) b`, with `f` acting on the eigenvalues.
///
/// # Errors
/// `ValueError` for a matrix that is not symmetric or does not match `b`.
pub fn funm_multiply_krylov(
    f: impl Fn(f64) -> f64,
    a: &CsrMatrix,
    b: &[f64],
    t: f64,
) -> Result<Vec<f64>> {
    let n = a.nrows;
    if a.ncols != n || b.len() != n {
        return Err(value_error("A must be square and b must match"));
    }
    let d = a.to_dense();
    for i in 0..n {
        for j in 0..i {
            if (d[i][j] - d[j][i]).abs() > 1e-12 * (1.0 + d[i][j].abs()) {
                return Err(value_error("only symmetric matrices are supported"));
            }
        }
    }
    let flat: Vec<f64> = d.into_iter().flatten().collect();
    let (w, v) = crate::linalg::eigh(&NdArray::from_vec(flat, &[n, n])?, true)?;
    let (w, v) = (w.to_vec(), v.to_vec());
    // V f(t w) V^T b
    let proj: Vec<f64> = (0..n)
        .map(|k| (0..n).map(|r| v[r * n + k] * b[r]).sum::<f64>() * f(t * w[k]))
        .collect();
    Ok((0..n)
        .map(|r| (0..n).map(|k| v[r * n + k] * proj[k]).sum())
        .collect())
}

/// The boundary conditions of [`LaplacianNd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaplacianBc {
    /// Zero derivative at the boundary.
    Neumann,
    /// Zero value outside the grid.
    Dirichlet,
    /// The grid wraps around.
    Periodic,
}

/// `scipy.sparse.linalg.LaplacianNd(grid_shape, boundary_conditions)`: the discrete Laplacian on a regular grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaplacianNd {
    grid_shape: Vec<usize>,
    bc: LaplacianBc,
}

impl LaplacianNd {
    /// The Laplacian on a grid of the given shape.
    ///
    /// # Errors
    /// `ValueError` for an empty shape or a zero extent.
    pub fn new(grid_shape: &[usize], bc: LaplacianBc) -> Result<Self> {
        if grid_shape.is_empty() || grid_shape.contains(&0) {
            return Err(value_error("grid_shape must have positive extents"));
        }
        Ok(Self {
            grid_shape: grid_shape.to_vec(),
            bc,
        })
    }

    /// The dense matrix (C-ordered nodes).
    #[must_use]
    pub fn toarray(&self) -> Vec<Vec<f64>> {
        let total: usize = self.grid_shape.iter().product();
        let mut m = vec![vec![0.0; total]; total];
        let dims = self.grid_shape.len();
        let strides: Vec<usize> = (0..dims)
            .map(|d| self.grid_shape[d + 1..].iter().product())
            .collect();
        for node in 0..total {
            let idx: Vec<usize> = (0..dims)
                .map(|d| (node / strides[d]) % self.grid_shape[d])
                .collect();
            for d in 0..dims {
                let len = self.grid_shape[d];
                for step in [-1_i64, 1] {
                    let j = idx[d] as i64 + step;
                    let inside = (0..len as i64).contains(&j);
                    match self.bc {
                        LaplacianBc::Dirichlet => {
                            m[node][node] -= 1.0;
                            if inside {
                                m[node][(node as i64 + step * strides[d] as i64) as usize] += 1.0;
                            }
                        }
                        LaplacianBc::Neumann => {
                            if inside {
                                m[node][node] -= 1.0;
                                m[node][(node as i64 + step * strides[d] as i64) as usize] += 1.0;
                            }
                        }
                        LaplacianBc::Periodic => {
                            let w = j.rem_euclid(len as i64) as usize;
                            m[node][node] -= 1.0;
                            m[node][node - idx[d] * strides[d] + w * strides[d]] += 1.0;
                        }
                    }
                }
            }
        }
        m
    }

    /// The `m` largest eigenvalues (all when `None`), in ascending order.
    #[must_use]
    pub fn eigenvalues(&self, m: Option<usize>) -> Vec<f64> {
        let per_axis: Vec<Vec<f64>> = self
            .grid_shape
            .iter()
            .map(|&n| {
                (0..n)
                    .map(|k| {
                        let kf = k as f64;
                        let nf = n as f64;
                        let s = match self.bc {
                            LaplacianBc::Neumann => (std::f64::consts::PI * kf / (2.0 * nf)).sin(),
                            LaplacianBc::Dirichlet => {
                                (std::f64::consts::PI * (kf + 1.0) / (2.0 * (nf + 1.0))).sin()
                            }
                            LaplacianBc::Periodic => (std::f64::consts::PI * kf / nf).sin(),
                        };
                        -4.0 * s * s
                    })
                    .collect()
            })
            .collect();
        let mut all = vec![0.0];
        for axis in &per_axis {
            all = all
                .iter()
                .flat_map(|a| axis.iter().map(move |b| a + b))
                .collect();
        }
        all.sort_by(f64::total_cmp);
        let take = m.unwrap_or(all.len()).min(all.len());
        all[all.len() - take..].to_vec()
    }
}

/// `scipy.sparse.linalg.onenormest(A)`: the 1-norm of `A`. SciPy estimates it with a randomised block algorithm that is exact
/// for small matrices; here it is always computed exactly (the maximum absolute column sum).
#[must_use]
pub fn onenormest(a: &CsrMatrix) -> f64 {
    super::linalg::norm_one(a)
}

/// A 0-d `.npy` file holding `data` of the dtype `descr`.
fn npy_scalar(descr: &str, data: &[u8]) -> Vec<u8> {
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (), }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    out.extend(data);
    out
}

/// The text of a 0-d byte-string `.npy` member.
fn npy_text(raw: &[u8]) -> Option<String> {
    let hlen = usize::from(u16::from_le_bytes([*raw.get(8)?, *raw.get(9)?]));
    Some(
        String::from_utf8_lossy(raw.get(10 + hlen..)?)
            .trim_end_matches('\0')
            .to_string(),
    )
}

/// `scipy.sparse.save_npz(file, matrix, compressed)` for a CSR matrix: the bytes of the `.npz` archive with the members
/// `indices`, `indptr`, `format`, `shape`, `data` and `_is_array`.
#[must_use]
pub fn save_npz(matrix: &CsrMatrix, compressed: bool) -> Vec<u8> {
    use num_rs::Npz;
    let to_i32 = |v: &[usize]| -> Vec<i32> {
        v.iter()
            .map(|&x| i32::try_from(x).unwrap_or(i32::MAX))
            .collect()
    };
    let vec1 = |n: usize| [n];
    let mut z = Npz::new();
    let ind = to_i32(&matrix.indices);
    let ptr = to_i32(&matrix.indptr);
    if let (Ok(i), Ok(p), Ok(s), Ok(d)) = (
        NdArray::from_vec(ind.clone(), &vec1(ind.len())),
        NdArray::from_vec(ptr.clone(), &vec1(ptr.len())),
        NdArray::from_vec(vec![matrix.nrows as i64, matrix.ncols as i64], &[2]),
        NdArray::from_vec(matrix.data.clone(), &vec1(matrix.data.len())),
    ) {
        z.add("indices", &i);
        z.add("indptr", &p);
        z.add_raw("format", npy_scalar("|S3", b"csr"));
        z.add("shape", &s);
        z.add("data", &d);
        z.add_raw("_is_array", npy_scalar("|b1", &[1]));
    }
    if compressed {
        z.to_compressed_bytes()
    } else {
        z.to_bytes()
    }
}

/// `scipy.sparse.load_npz(file)` for archives of CSR matrices.
///
/// # Errors
/// `ValueError` for a bad archive, missing members or a format other than `csr`.
pub fn load_npz(bytes: &[u8]) -> Result<CsrMatrix> {
    use num_rs::NpzFile;
    let bad = |m: &str| NumError::new(ErrorKind::Value, m.to_string());
    let z = NpzFile::from_bytes(bytes)?;
    let format = z
        .raw("format")
        .and_then(npy_text)
        .ok_or_else(|| bad("the archive has no `format`"))?;
    if format != "csr" {
        return Err(bad("only csr archives are supported"));
    }
    let indices: NdArray<i32> = z.get("indices")?;
    let indptr: NdArray<i32> = z.get("indptr")?;
    let shape: NdArray<i64> = z.get("shape")?;
    let data: NdArray<f64> = z.get("data")?;
    let sh = shape.to_vec();
    if sh.len() != 2 {
        return Err(bad("`shape` must have two entries"));
    }
    let us = |v: Vec<i32>| {
        v.into_iter()
            .map(|x| usize::try_from(x).unwrap_or(0))
            .collect::<Vec<_>>()
    };
    Ok(CsrMatrix {
        nrows: usize::try_from(sh[0]).unwrap_or(0),
        ncols: usize::try_from(sh[1]).unwrap_or(0),
        indptr: us(indptr.to_vec()),
        indices: us(indices.to_vec()),
        data: data.to_vec(),
    })
}

/// `scipy.sparse.random_array(shape, density=, rng=)` for two dimensions: a COO matrix with `round(density * m * n)` entries at
/// distinct random positions (drawn as `Generator.choice(m * n, size, replace=False)` and unravelled in Fortran order) holding
/// uniform values, in the order SciPy draws them.
///
/// # Errors
/// `ValueError` for a density outside `[0, 1]`.
pub fn random_array<B: num_rs::random::BitGenerator>(
    shape: (usize, usize),
    density: f64,
    rng: &mut num_rs::random::Generator<B>,
) -> Result<CooMatrix> {
    if !(0.0..=1.0).contains(&density) {
        return Err(NumError::new(
            ErrorKind::Value,
            "density expected to be 0 <= density <= 1".to_string(),
        ));
    }
    let (m, n) = shape;
    let size = (density * (m * n) as f64).round_ties_even() as usize;
    let picked = rng
        .choice_indices(m * n, &[size], false, None, true)?
        .to_vec();
    let (mut row, mut col) = (Vec::with_capacity(size), Vec::with_capacity(size));
    for p in picked {
        let p = usize::try_from(p).unwrap_or(0);
        row.push(p % m);
        col.push(p / m);
    }
    let data = rng.uniform(0.0, 1.0, &[size])?.to_vec();
    Ok(CooMatrix {
        nrows: m,
        ncols: n,
        row,
        col,
        data,
    })
}

/// `scipy.sparse.random(m, n, density=, rng=)`: as [`random_array`] (SciPy returns a `coo_matrix` instead of a `coo_array`).
///
/// # Errors
/// As [`random_array`].
pub fn random<B: num_rs::random::BitGenerator>(
    m: usize,
    n: usize,
    density: f64,
    rng: &mut num_rs::random::Generator<B>,
) -> Result<CooMatrix> {
    random_array((m, n), density, rng)
}

/// `scipy.sparse.rand(m, n, density=, rng=)`: an alias of [`random`].
///
/// # Errors
/// As [`random_array`].
pub fn rand<B: num_rs::random::BitGenerator>(
    m: usize,
    n: usize,
    density: f64,
    rng: &mut num_rs::random::Generator<B>,
) -> Result<CooMatrix> {
    random_array((m, n), density, rng)
}

/// A sparse N-dimensional array in coordinate format (the `coo_array` of SciPy with `ndim` possibly above two).
#[derive(Clone, Debug, PartialEq)]
pub struct CooNd {
    /// The shape.
    pub shape: Vec<usize>,
    /// One coordinate vector per dimension.
    pub coords: Vec<Vec<usize>>,
    /// The stored values.
    pub data: Vec<f64>,
}

impl From<&CooMatrix> for CooNd {
    fn from(m: &CooMatrix) -> Self {
        Self {
            shape: vec![m.nrows, m.ncols],
            coords: vec![m.row.clone(), m.col.clone()],
            data: m.data.clone(),
        }
    }
}

/// `scipy.sparse.expand_dims(A, axis=)`: inserts a new axis of length one at position `axis` (negative values count from the end of
/// the new shape).
///
/// # Errors
/// `ValueError` if `axis` is outside `[-N-1, N]` for an array of `N` dimensions.
pub fn expand_dims(a: &CooNd, axis: isize) -> Result<CooNd> {
    let ndim = a.shape.len() as isize;
    let idx = if axis >= 0 { axis } else { axis + ndim + 1 };
    if idx < 0 || idx > ndim {
        return Err(NumError::new(
            ErrorKind::Value,
            format!("Invalid axis {axis} for N={ndim}. Must be in [-N-1, N]."),
        ));
    }
    let idx = idx as usize;
    let mut shape = a.shape.clone();
    shape.insert(idx, 1);
    let mut coords = a.coords.clone();
    coords.insert(idx, vec![0; a.data.len()]);
    Ok(CooNd {
        shape,
        coords,
        data: a.data.clone(),
    })
}

#[cfg(test)]
mod rcm_tests {
    use super::*;

    /// The reverse Cuthill-McKee order as it was written with a vector of neighbours per node and a comparison sort by degree.
    fn reference(graph: &CsrMatrix, symmetric_mode: bool) -> Vec<usize> {
        let n = graph.nrows;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for i in 0..n {
            for k in graph.indptr[i]..graph.indptr[i + 1] {
                let j = graph.indices[k];
                adj[i].push(j);
                if !symmetric_mode {
                    adj[j].push(i);
                }
            }
        }
        for row in &mut adj {
            row.sort_unstable();
            if !symmetric_mode {
                row.dedup();
            }
        }
        let degree: Vec<usize> = adj.iter().map(Vec::len).collect();
        let mut inds: Vec<usize> = (0..n).collect();
        inds.sort_by_key(|&i| degree[i]);
        let mut visited = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for &seed in &inds {
            if visited[seed] {
                continue;
            }
            order.push(seed);
            visited[seed] = true;
            let mut head = order.len() - 1;
            while head < order.len() {
                let i = order[head];
                head += 1;
                let mut new: Vec<usize> = Vec::new();
                for &j in &adj[i] {
                    if !visited[j] {
                        visited[j] = true;
                        new.push(j);
                    }
                }
                new.sort_by_key(|&j| degree[j]);
                order.extend(new);
            }
        }
        order.reverse();
        order
    }

    #[test]
    fn reverse_cuthill_mckee_equals_the_reference() {
        let mut state = 31_u64;
        let mut next = |m: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % m) as usize
        };
        for n in [0_usize, 1, 2, 3, 10, 40, 200] {
            for density in [0_usize, 1, 3, 6] {
                let nnz = n * density;
                let (mut r, mut c) = (Vec::new(), Vec::new());
                for _ in 0..nnz {
                    // some self-loops, some repeated entries, directed edges
                    r.push(next(n as u64));
                    c.push(next(n as u64));
                }
                let v = vec![1.0; nnz];
                let g = CooMatrix::new((n, n), r, c, v).expect("coo").tocsr();
                for symmetric in [false, true] {
                    assert_eq!(
                        reverse_cuthill_mckee(&g, symmetric).expect("rcm"),
                        reference(&g, symmetric),
                        "n={n} density={density} symmetric={symmetric}"
                    );
                }
            }
        }
    }
}
