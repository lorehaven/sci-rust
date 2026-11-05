//! More of `scipy.sparse` and `scipy.sparse.linalg`: block constructors (`block_diag`, `bmat`), `identity`, `kronsum`, `spdiags`,
//! `find`; `inv`, `matrix_power`, `expm`, `expm_multiply`, `spsolve_triangular`, `is_sptriangular`, `spbandwidth`, general `norm`,
//! `splu`/`factorized`, and the Krylov solvers `bicg`, `cgs`, `minres` and `lsqr`.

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
