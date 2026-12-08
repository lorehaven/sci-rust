//! `scipy.sparse.linalg`: direct and iterative solvers.

// The index loops mirror the compressed-storage formulas.
#![allow(clippy::needless_range_loop)]

use super::matrix::CsrMatrix;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.sparse.linalg.spsolve(A, b)`: solves `A x = b` for a square sparse matrix by sparse LU (with partial pivoting).
///
/// # Errors
/// `ValueError` for shapes that do not fit; `LinAlgError` for a singular matrix.
pub fn spsolve(a: &CsrMatrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = a.nrows;
    if a.ncols != n || b.len() != n {
        return Err(value_error("matrix must be square and b must match"));
    }
    // a narrow band is solved by LAPACK's banded LU
    let (mut kl, mut ku) = (0usize, 0usize);
    for i in 0..n {
        for k in a.indptr[i]..a.indptr[i + 1] {
            let j = a.indices[k];
            if j < i {
                kl = kl.max(i - j);
            } else {
                ku = ku.max(j - i);
            }
        }
    }
    if n > 32 && (kl + ku + 1) * 8 < n {
        let rows = kl + ku + 1;
        let mut ab = vec![0.0; rows * n];
        for i in 0..n {
            for k in a.indptr[i]..a.indptr[i + 1] {
                let j = a.indices[k];
                ab[(ku + i - j) * n + j] += a.data[k];
            }
        }
        let abm = num_rs::ndarray::NdArray::from_vec(ab, &[rows, n])?;
        let bm = num_rs::ndarray::NdArray::from_values(b.to_vec());
        return Ok(crate::linalg::solve_banded((kl, ku), &abm, &bm)?.to_vec());
    }
    // row-wise sparse elimination on a dense working copy per row map
    let mut rows: Vec<std::collections::BTreeMap<usize, f64>> = (0..n)
        .map(|i| {
            (a.indptr[i]..a.indptr[i + 1])
                .map(|k| (a.indices[k], a.data[k]))
                .collect()
        })
        .collect();
    let mut rhs = b.to_vec();
    for col in 0..n {
        // partial pivoting among rows col..n
        let mut piv = col;
        let mut best = rows[col].get(&col).copied().unwrap_or(0.0).abs();
        for r in col + 1..n {
            let v = rows[r].get(&col).copied().unwrap_or(0.0).abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best == 0.0 {
            return Err(NumError::new(
                ErrorKind::LinAlg,
                "Matrix is exactly singular".to_string(),
            ));
        }
        rows.swap(col, piv);
        rhs.swap(col, piv);
        let pivot_row = rows[col].clone();
        let pv = pivot_row[&col];
        for r in col + 1..n {
            if let Some(&v) = rows[r].get(&col) {
                let f = v / pv;
                for (&c, &pvv) in &pivot_row {
                    let e = rows[r].entry(c).or_insert(0.0);
                    *e -= f * pvv;
                }
                rows[r].remove(&col);
                rhs[r] -= f * rhs[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = rhs[r];
        for (&c, &v) in &rows[r] {
            if c > r {
                s -= v * x[c];
            }
        }
        x[r] = s / rows[r][&r];
    }
    Ok(x)
}

/// The outcome of an iterative solver.
#[derive(Clone, Debug, PartialEq)]
pub struct IterativeResult {
    /// The solution.
    pub x: Vec<f64>,
    /// 0 on convergence, the number of iterations when the limit was reached.
    pub info: usize,
    /// The number of iterations taken.
    pub iterations: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The dot product with eight partial sums (so that it vectorises): not the sum in order of [`dot`], which the iterative solvers
/// keep.
fn dot_fast(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0_f64; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    let tail: f64 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// `w -= c * q`.
fn axpy_minus(w: &mut [f64], c: f64, q: &[f64]) {
    for (wi, qi) in w.iter_mut().zip(q) {
        *wi -= c * qi;
    }
}

fn nrm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// `scipy.sparse.linalg.cg(A, b, x0, rtol, atol, maxiter)`: conjugate gradients for a symmetric positive definite matrix.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn cg(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<IterativeResult> {
    let n = b.len();
    let mut x = x0.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
    let maxiter = maxiter.unwrap_or(n * 10);
    let bnrm2 = nrm2(b);
    if bnrm2 == 0.0 {
        return Ok(IterativeResult {
            x: vec![0.0; n],
            info: 0,
            iterations: 0,
        });
    }
    let tol = atol.max(rtol * bnrm2);
    let ax = a.matvec(&x)?;
    let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
    let mut rho_prev = 0.0;
    let mut p = vec![0.0; n];
    for it in 0..maxiter {
        if nrm2(&r) < tol {
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: it,
            });
        }
        let rho = dot(&r, &r);
        if it == 0 {
            p.clone_from(&r);
        } else {
            let beta = rho / rho_prev;
            for (pi, ri) in p.iter_mut().zip(&r) {
                *pi = ri + beta * *pi;
            }
        }
        let q = a.matvec(&p)?;
        let alpha = rho / dot(&p, &q);
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * q[i];
        }
        rho_prev = rho;
    }
    Ok(IterativeResult {
        x,
        info: maxiter,
        iterations: maxiter,
    })
}

/// `scipy.sparse.linalg.bicgstab(A, b, x0, rtol, atol, maxiter)`.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn bicgstab(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    maxiter: Option<usize>,
) -> Result<IterativeResult> {
    let n = b.len();
    let mut x = x0.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
    let maxiter = maxiter.unwrap_or(n * 10);
    let bnrm2 = nrm2(b);
    if bnrm2 == 0.0 {
        return Ok(IterativeResult {
            x: vec![0.0; n],
            info: 0,
            iterations: 0,
        });
    }
    let tol = atol.max(rtol * bnrm2);
    let ax = a.matvec(&x)?;
    let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
    let rtilde = r.clone();
    let (mut rho, mut alpha, mut omega) = (1.0, 1.0, 1.0);
    let (mut v, mut p) = (vec![0.0; n], vec![0.0; n]);
    for it in 0..maxiter {
        if nrm2(&r) < tol {
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: it,
            });
        }
        let rho_new = dot(&rtilde, &r);
        if rho_new == 0.0 {
            return Ok(IterativeResult {
                x,
                info: it + 1,
                iterations: it,
            });
        }
        let beta = (rho_new / rho) * (alpha / omega);
        rho = rho_new;
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        v = a.matvec(&p)?;
        alpha = rho / dot(&rtilde, &v);
        let s: Vec<f64> = (0..n).map(|i| r[i] - alpha * v[i]).collect();
        if nrm2(&s) < tol {
            for i in 0..n {
                x[i] += alpha * p[i];
            }
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: it + 1,
            });
        }
        let t = a.matvec(&s)?;
        omega = dot(&t, &s) / dot(&t, &t);
        for i in 0..n {
            x[i] += alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
        }
    }
    Ok(IterativeResult {
        x,
        info: maxiter,
        iterations: maxiter,
    })
}

/// `scipy.sparse.linalg.gmres(A, b, x0, rtol, atol, restart, maxiter)`.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn gmres(
    a: &CsrMatrix,
    b: &[f64],
    x0: Option<&[f64]>,
    rtol: f64,
    atol: f64,
    restart: usize,
    maxiter: usize,
) -> Result<IterativeResult> {
    let n = b.len();
    let mut x = x0.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
    let bnrm2 = nrm2(b);
    if bnrm2 == 0.0 {
        return Ok(IterativeResult {
            x: vec![0.0; n],
            info: 0,
            iterations: 0,
        });
    }
    let tol = atol.max(rtol * bnrm2);
    let restart = restart.min(n).max(1);
    let mut total = 0usize;
    for _ in 0..maxiter {
        let ax = a.matvec(&x)?;
        let r: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
        let beta = nrm2(&r);
        if beta < tol {
            return Ok(IterativeResult {
                x,
                info: 0,
                iterations: total,
            });
        }
        let mut basis: Vec<Vec<f64>> = vec![r.iter().map(|v| v / beta).collect()];
        let mut h = vec![vec![0.0; restart]; restart + 1];
        let (mut cs, mut sn) = (vec![0.0; restart], vec![0.0; restart]);
        let mut g = vec![0.0; restart + 1];
        g[0] = beta;
        let mut k_done = 0;
        for j in 0..restart {
            let mut w = a.matvec(&basis[j])?;
            for i in 0..=j {
                h[i][j] = dot(&w, &basis[i]);
                for (wv, bv) in w.iter_mut().zip(&basis[i]) {
                    *wv -= h[i][j] * bv;
                }
            }
            h[j + 1][j] = nrm2(&w);
            if h[j + 1][j] > 0.0 {
                basis.push(w.iter().map(|v| v / h[j + 1][j]).collect());
            } else {
                basis.push(vec![0.0; n]);
            }
            for i in 0..j {
                let t = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = t;
            }
            let denom = h[j][j].hypot(h[j + 1][j]);
            cs[j] = if denom == 0.0 { 1.0 } else { h[j][j] / denom };
            sn[j] = if denom == 0.0 {
                0.0
            } else {
                h[j + 1][j] / denom
            };
            h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j];
            h[j + 1][j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j] *= cs[j];
            total += 1;
            k_done = j + 1;
            if g[j + 1].abs() < tol {
                break;
            }
        }
        let mut y = vec![0.0; k_done];
        for i in (0..k_done).rev() {
            let s: f64 = (i + 1..k_done).map(|j| h[i][j] * y[j]).sum();
            y[i] = (g[i] - s) / h[i][i];
        }
        for (j, yj) in y.iter().enumerate() {
            for (xv, bv) in x.iter_mut().zip(&basis[j]) {
                *xv += yj * bv;
            }
        }
    }
    let ax = a.matvec(&x)?;
    let res = nrm2(
        &b.iter()
            .zip(&ax)
            .map(|(bi, ai)| bi - ai)
            .collect::<Vec<_>>(),
    );
    Ok(IterativeResult {
        x,
        info: if res < tol { 0 } else { total },
        iterations: total,
    })
}

/// `scipy.sparse.linalg.norm(A, 'fro')`.
#[must_use]
pub fn norm_fro(a: &CsrMatrix) -> f64 {
    a.data.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// `scipy.sparse.linalg.norm(A, 1)`: the maximum absolute column sum.
#[must_use]
pub fn norm_one(a: &CsrMatrix) -> f64 {
    let mut s = vec![0.0; a.ncols];
    for k in 0..a.nnz() {
        s[a.indices[k]] += a.data[k].abs();
    }
    s.into_iter().fold(0.0, f64::max)
}

/// Which eigenvalues `eigsh` finds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    /// Largest in magnitude.
    LargestMagnitude,
    /// Largest algebraic.
    LargestAlgebraic,
    /// Smallest algebraic.
    SmallestAlgebraic,
}

/// The eigenvalues (ascending) and the eigenvectors (the columns of an `n x k` matrix, row-major) that `eigsh` found.
#[derive(Clone, Debug, PartialEq)]
pub struct EigshResult {
    /// The eigenvalues, ascending.
    pub values: Vec<f64>,
    /// The eigenvectors, `vectors[i][j]` the `i`-th component of the `j`-th.
    pub vectors: Vec<Vec<f64>>,
}

/// `scipy.sparse.linalg.eigsh(A, k, which, tol)`: `k` eigenvalues and eigenvectors of a symmetric operator, by the Lanczos process
/// with full reorthogonalisation, grown until the Ritz pairs sought have residuals below `tol * |lambda|` (or the whole space is
/// spanned). The eigenvectors are determined up to sign.
///
/// # Errors
/// `ValueError` unless `0 < k < n`, or for a non-square matrix.
pub fn eigsh(a: &CsrMatrix, k: usize, which: Which, tol: f64) -> Result<EigshResult> {
    let (n, nc) = a.shape();
    if n != nc {
        return Err(value_error("expected square matrix"));
    }
    if k == 0 || k >= n {
        return Err(value_error(format!(
            "k must be between 1 and the order of the square input matrix minus 1, k={k}"
        )));
    }
    let tol = if tol == 0.0 { f64::EPSILON } else { tol };
    let mut m = (2 * k + 1).max(20).min(n);
    // the Lanczos process with full reorthogonalisation; when the subspace has to grow, the process goes on from where it stopped
    // (it is the same process as one started again with more steps)
    let mut v: Vec<Vec<f64>> = Vec::with_capacity(2 * m + 1);
    let mut start: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.1 * ((i * 7 + 3) % 11) as f64)
        .collect();
    let s = nrm2(&start);
    start.iter_mut().for_each(|x| *x /= s);
    v.push(start);
    let mut alpha: Vec<f64> = Vec::new();
    let mut beta: Vec<f64> = Vec::new();
    loop {
        for j in alpha.len()..m {
            let mut w = a.matvec(&v[j])?;
            let aj = dot_fast(&w, &v[j]);
            alpha.push(aj);
            for _ in 0..2 {
                for q in &v[..=j] {
                    let c = dot_fast(&w, q);
                    axpy_minus(&mut w, c, q);
                }
            }
            let b = dot_fast(&w, &w).sqrt();
            beta.push(b);
            if b < 1e-14 {
                break;
            }
            v.push(w.iter().map(|x| x / b).collect());
        }
        let size = alpha.len();
        let mut t = vec![0.0; size * size];
        for i in 0..size {
            t[i * size + i] = alpha[i];
            if i + 1 < size {
                t[i * size + i + 1] = beta[i];
                t[(i + 1) * size + i] = beta[i];
            }
        }
        let (theta, s) = crate::linalg::eigh(
            &num_rs::ndarray::NdArray::from_vec(t, &[size, size])?,
            false,
        )?;
        let theta = theta.to_vec();
        let s = s.to_vec();
        // the indices of the wanted Ritz values
        let mut order: Vec<usize> = (0..size).collect();
        match which {
            Which::LargestAlgebraic => order.sort_by(|&x, &y| theta[y].total_cmp(&theta[x])),
            Which::SmallestAlgebraic => order.sort_by(|&x, &y| theta[x].total_cmp(&theta[y])),
            Which::LargestMagnitude => {
                order.sort_by(|&x, &y| theta[y].abs().total_cmp(&theta[x].abs()));
            }
        }
        let wanted: Vec<usize> = order.into_iter().take(k).collect();
        let last_beta = beta[size - 1];
        let converged = size == n
            || last_beta < 1e-14
            || wanted.iter().all(|&i| {
                (last_beta * s[(size - 1) * size + i]).abs()
                    <= tol * theta[i].abs().max(f64::EPSILON.powf(2.0 / 3.0))
            });
        if converged || size >= n {
            let mut chosen = wanted;
            chosen.sort_by(|&x, &y| theta[x].total_cmp(&theta[y]));
            let values: Vec<f64> = chosen.iter().map(|&i| theta[i]).collect();
            let mut vectors = vec![vec![0.0; chosen.len()]; n];
            for (col, &i) in chosen.iter().enumerate() {
                for (row, out) in vectors.iter_mut().enumerate() {
                    out[col] = (0..size).map(|l| v[l][row] * s[l * size + i]).sum();
                }
            }
            return Ok(EigshResult { values, vectors });
        }
        m = (m * 2).min(n);
    }
}

/// `scipy.sparse.linalg.svds(A, k)`: the `k` largest singular values (descending) of a sparse matrix, from the eigenvalues of
/// `A^T A` (so the small singular values are less accurate than the large).
///
/// # Errors
/// As [`eigsh`].
pub fn svds(a: &CsrMatrix, k: usize, tol: f64) -> Result<Vec<f64>> {
    let (m, n) = a.shape();
    let at = a.transpose();
    let gram = if m >= n {
        at.matmul(a)?
    } else {
        a.matmul(&at)?
    };
    let r = eigsh(&gram, k, Which::LargestAlgebraic, tol)?;
    Ok(r.values.iter().rev().map(|v| v.max(0.0).sqrt()).collect())
}

/// Which eigenvalues `eigs` finds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhichEigs {
    /// Largest in magnitude.
    LargestMagnitude,
    /// Largest real part.
    LargestReal,
    /// Smallest real part.
    SmallestReal,
}

/// `scipy.sparse.linalg.eigs(A, k, which, tol)`, eigenvalues only: `k` eigenvalues of a general square matrix as `(re, im)` pairs,
/// by the Arnoldi process with full reorthogonalisation, grown until the sought Ritz values have residuals below `tol * |lambda|`
/// (or the whole space is spanned). The order of the values is by decreasing rank in `which`.
///
/// # Errors
/// `ValueError` unless `0 < k < n - 1`, or for a non-square matrix.
pub fn eigs(a: &CsrMatrix, k: usize, which: WhichEigs, tol: f64) -> Result<Vec<(f64, f64)>> {
    let (n, nc) = a.shape();
    if n != nc {
        return Err(value_error("expected square matrix"));
    }
    if k == 0 || k + 1 >= n {
        return Err(value_error(format!(
            "k must be between 1 and ndim(A) - 2, k={k}"
        )));
    }
    let tol = if tol == 0.0 { f64::EPSILON } else { tol };
    let mut m = (2 * k + 1).max(20).min(n);
    let mut previous: Option<Vec<(f64, f64)>> = None;
    loop {
        let mut v: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        let mut start: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.1 * ((i * 7 + 3) % 11) as f64)
            .collect();
        let s = nrm2(&start);
        start.iter_mut().for_each(|x| *x /= s);
        v.push(start);
        let mut h = vec![0.0; m * m];
        let mut steps = 0;
        let mut last = 0.0;
        for j in 0..m {
            let mut w = a.matvec(&v[j])?;
            for _ in 0..2 {
                for (i, q) in v.iter().enumerate() {
                    let c = dot(&w, q);
                    h[i * m + j] += c;
                    for (wi, qi) in w.iter_mut().zip(q) {
                        *wi -= c * qi;
                    }
                }
            }
            steps = j + 1;
            last = nrm2(&w);
            if j + 1 == m || last < 1e-14 {
                break;
            }
            h[(j + 1) * m + j] = last;
            v.push(w.iter().map(|x| x / last).collect());
        }
        let size = steps;
        let mut hm = vec![0.0; size * size];
        for i in 0..size {
            for j in 0..size {
                hm[i * size + j] = h[i * m + j];
            }
        }
        let ev = crate::linalg::eigvals(&num_rs::ndarray::NdArray::from_vec(hm, &[size, size])?)?
            .to_vec();
        let key = |z: &num_core::Complex<f64>| match which {
            WhichEigs::LargestMagnitude => z.re.hypot(z.im),
            WhichEigs::LargestReal => z.re,
            WhichEigs::SmallestReal => -z.re,
        };
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|&x, &y| key(&ev[y]).total_cmp(&key(&ev[x])));
        let wanted: Vec<usize> = order.into_iter().take(k).collect();
        let found: Vec<(f64, f64)> = wanted.iter().map(|&i| (ev[i].re, ev[i].im)).collect();
        // converged when the space is spanned, the process broke down, or the sought values stopped moving as m grew
        let moved = previous.as_ref().is_none_or(|p: &Vec<(f64, f64)>| {
            p.len() != found.len()
                || p.iter().zip(&found).any(|(x, y)| {
                    (x.0 - y.0).hypot(x.1 - y.1) > tol.max(1e-12) * y.0.hypot(y.1).max(1.0)
                })
        });
        if size >= n || last < 1e-14 || !moved {
            return Ok(found);
        }
        previous = Some(found);
        m = (m * 2).min(n);
    }
}
