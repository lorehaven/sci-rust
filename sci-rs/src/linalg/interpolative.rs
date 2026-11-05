//! `scipy.linalg.interpolative`: the interpolative (skeleton) decomposition `A ~ B P`, where `B` is made of `k` columns of `A`.
//!
//! The deterministic algorithms are ported: a column-pivoted QR picks the skeleton columns and the interpolation coefficients solve
//! the triangular system `R11 proj = R12` (SciPy's `rand=False`). The randomised variants of SciPy draw from the random number
//! generator of the Fortran ID package and are not reproduced; `estimate_rank` is one of them and is not provided.

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;

use super::basic::solve_triangular;
use super::decomp::{QrMode, qr, svd as dense_svd};
use super::decomp2::qr_pivoting;
use super::glue::{dims, value_error};
use crate::Result;

/// What `interp_decomp` is told: an accuracy or a rank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EpsOrRank {
    /// The relative precision: the rank is the number of leading pivots larger than `eps` times the first.
    Eps(f64),
    /// The rank.
    Rank(usize),
}

/// An interpolative decomposition: the rank, the column permutation (the first `k` entries are the skeleton columns) and the
/// `k x (n - k)` interpolation coefficients.
pub type InterpDecomp = (usize, Vec<usize>, NdArray<f64>);

/// `scipy.linalg.interpolative.interp_decomp(A, eps_or_rank, rand=False)`.
///
/// # Errors
/// `ValueError` for a rank outside `1..=min(m, n)` or a non-positive `eps`.
pub fn interp_decomp(a: &NdArray<f64>, spec: EpsOrRank) -> Result<InterpDecomp> {
    let (m, n) = dims(a)?;
    let kmax = m.min(n);
    let (_, r, perm) = qr_pivoting(a, QrMode::Economic)?;
    let rd = r.to_vec();
    let diag = |i: usize| rd[i * n + i].abs();
    let k = match spec {
        EpsOrRank::Rank(k) => {
            if k == 0 || k > kmax {
                return Err(value_error("rank must be between 1 and min(m, n)"));
            }
            k
        }
        EpsOrRank::Eps(eps) => {
            if eps <= 0.0 {
                return Err(value_error("eps must be positive"));
            }
            let first = diag(0);
            (0..kmax)
                .take_while(|&i| diag(i) > eps * first)
                .count()
                .max(1)
        }
    };
    let proj = if k == n {
        NdArray::from_vec(Vec::new(), &[k, 0])?
    } else {
        let r11: Vec<f64> = (0..k)
            .flat_map(|i| (0..k).map(move |j| (i, j)))
            .map(|(i, j)| rd[i * n + j])
            .collect();
        let r12: Vec<f64> = (0..k)
            .flat_map(|i| (k..n).map(move |j| (i, j)))
            .map(|(i, j)| rd[i * n + j])
            .collect();
        solve_triangular(
            &NdArray::from_vec(r11, &[k, k])?,
            &NdArray::from_vec(r12, &[k, n - k])?,
            0,
            false,
            false,
        )?
    };
    // The ID routines stop pivoting after `k` steps, so the columns that are not chosen stay where the swaps leave them; LAPACK
    // goes on pivoting through them. Reproduce the swap order, and order the columns of `proj` to match.
    let mut order: Vec<usize> = (0..n).collect();
    for j in 0..k {
        let pos = order.iter().position(|&c| c == perm[j]).unwrap_or(j);
        order.swap(j, pos);
    }
    let rest = n - k;
    let pd = proj.to_vec();
    let mut reordered = vec![0.0; k * rest];
    for (t, col) in order[k..].iter().enumerate() {
        let src = perm[k..].iter().position(|c| c == col).unwrap_or(t);
        for i in 0..k {
            reordered[i * rest + t] = pd[i * rest + src];
        }
    }
    let proj = NdArray::from_vec(reordered, &[k, rest])?;
    let perm = order;
    Ok((k, perm, proj))
}

/// `reconstruct_skel_matrix(A, k, idx)`: the `k` skeleton columns of `A`.
///
/// # Errors
/// `ValueError` for indices outside `A`.
pub fn reconstruct_skel_matrix(a: &NdArray<f64>, k: usize, idx: &[usize]) -> Result<NdArray<f64>> {
    let (m, n) = dims(a)?;
    if k > idx.len() || idx[..k].iter().any(|&j| j >= n) {
        return Err(value_error("idx out of range"));
    }
    let ad = a.to_vec();
    let out: Vec<f64> = (0..m)
        .flat_map(|i| idx[..k].iter().map(|&j| ad[i * n + j]).collect::<Vec<_>>())
        .collect();
    NdArray::from_vec(out, &[m, k])
}

/// `reconstruct_interp_matrix(idx, proj)`: the `k x n` matrix `P` with `A ~ B P`.
///
/// # Errors
/// `ValueError` if `idx` does not fit `proj`.
pub fn reconstruct_interp_matrix(idx: &[usize], proj: &NdArray<f64>) -> Result<NdArray<f64>> {
    let (k, rest) = dims(proj)?;
    let n = k + rest;
    if idx.len() != n || idx.iter().any(|&j| j >= n) {
        return Err(value_error("idx does not fit proj"));
    }
    let pd = proj.to_vec();
    let mut p = vec![0.0; k * n];
    for i in 0..k {
        p[i * n + idx[i]] = 1.0;
        for j in 0..rest {
            p[i * n + idx[k + j]] = pd[i * rest + j];
        }
    }
    NdArray::from_vec(p, &[k, n])
}

/// `reconstruct_matrix_from_id(B, idx, proj)`: `B P`.
///
/// # Errors
/// As [`reconstruct_interp_matrix`].
pub fn reconstruct_matrix_from_id(
    b: &NdArray<f64>,
    idx: &[usize],
    proj: &NdArray<f64>,
) -> Result<NdArray<f64>> {
    let p = reconstruct_interp_matrix(idx, proj)?;
    let (m, k) = dims(b)?;
    let (pk, n) = dims(&p)?;
    if k != pk {
        return Err(value_error("B and proj do not fit"));
    }
    let (bd, pd) = (b.to_vec(), p.to_vec());
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for l in 0..k {
            let v = bd[i * k + l];
            for j in 0..n {
                out[i * n + j] += v * pd[l * n + j];
            }
        }
    }
    NdArray::from_vec(out, &[m, n])
}

/// The factors `U` (`m x k`), `S` and `V` (`n x k`) of an SVD.
pub type SvdTriple = (NdArray<f64>, Vec<f64>, NdArray<f64>);

/// `id_to_svd(B, idx, proj)`: the SVD of `B P` (its singular vectors are determined up to sign).
///
/// # Errors
/// As [`reconstruct_interp_matrix`].
pub fn id_to_svd(b: &NdArray<f64>, idx: &[usize], proj: &NdArray<f64>) -> Result<SvdTriple> {
    let p = reconstruct_interp_matrix(idx, proj)?;
    let (m, k) = dims(b)?;
    let (_, n) = dims(&p)?;
    let (q, r) = qr(b, QrMode::Economic)?;
    let q = q.ok_or_else(|| value_error("no Q"))?;
    // M = R P (k x n), then M = U_s S Vh
    let (rd, pd) = (r.to_vec(), p.to_vec());
    let mut mm = vec![0.0; k * n];
    for i in 0..k {
        for l in 0..k {
            for j in 0..n {
                mm[i * n + j] += rd[i * k + l] * pd[l * n + j];
            }
        }
    }
    let s = dense_svd(&NdArray::from_vec(mm, &[k, n])?, false, true)?;
    let (us, sv, vh) = (
        s.u.ok_or_else(|| value_error("no U"))?,
        s.s,
        s.vh.ok_or_else(|| value_error("no Vh"))?,
    );
    let kk = sv.size();
    let (qd, usd) = (q.to_vec(), us.to_vec());
    let mut u = vec![0.0; m * kk];
    for i in 0..m {
        for l in 0..k {
            for j in 0..kk {
                u[i * kk + j] += qd[i * k + l] * usd[l * kk + j];
            }
        }
    }
    let vhd = vh.to_vec();
    let mut v = vec![0.0; n * kk];
    for i in 0..kk {
        for j in 0..n {
            v[j * kk + i] = vhd[i * n + j];
        }
    }
    Ok((
        NdArray::from_vec(u, &[m, kk])?,
        sv.to_vec(),
        NdArray::from_vec(v, &[n, kk])?,
    ))
}

/// `scipy.linalg.interpolative.svd(A, eps_or_rank, rand=False)`: an approximate SVD through the interpolative decomposition.
///
/// # Errors
/// As [`interp_decomp`].
pub fn svd(a: &NdArray<f64>, spec: EpsOrRank) -> Result<SvdTriple> {
    let (k, idx, proj) = interp_decomp(a, spec)?;
    id_to_svd(&reconstruct_skel_matrix(a, k, &idx)?, &idx, &proj)
}

/// The spectral norm of `A` (or of `A - B`), by power iteration on `A^T A` to convergence.
fn spectral_norm_of(
    m: usize,
    n: usize,
    apply: &dyn Fn(&[f64]) -> Vec<f64>,
    apply_t: &dyn Fn(&[f64]) -> Vec<f64>,
) -> f64 {
    let mut x: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.37 * ((i * 7 + 3) % 11) as f64)
        .collect();
    let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
    let s = norm(&x);
    x.iter_mut().for_each(|v| *v /= s);
    let _ = m;
    let mut est = 0.0;
    for _ in 0..5000 {
        let y = apply(&x);
        let mut z = apply_t(&y);
        let nz = norm(&z);
        if nz == 0.0 {
            return 0.0;
        }
        z.iter_mut().for_each(|v| *v /= nz);
        let new = norm(&apply(&z));
        x = z;
        if (new - est).abs() <= 1e-15 * new {
            est = new;
            break;
        }
        est = new;
    }
    est
}

fn matvec(a: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
    (0..m)
        .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
        .collect()
}

fn rmatvec(a: &[f64], m: usize, n: usize, y: &[f64]) -> Vec<f64> {
    (0..n)
        .map(|j| (0..m).map(|i| a[i * n + j] * y[i]).sum())
        .collect()
}

/// `estimate_spectral_norm(A)`: the spectral norm. SciPy runs a few steps of randomised power iteration; this one iterates to
/// convergence, so it agrees with SciPy to SciPy's own accuracy.
///
/// # Errors
/// `ValueError` unless `A` is two-dimensional.
pub fn estimate_spectral_norm(a: &NdArray<f64>) -> Result<f64> {
    let (m, n) = dims(a)?;
    let d = a.to_vec();
    Ok(spectral_norm_of(m, n, &|x| matvec(&d, m, n, x), &|y| {
        rmatvec(&d, m, n, y)
    }))
}

/// `estimate_spectral_norm_diff(A, B)`: the spectral norm of `A - B`.
///
/// # Errors
/// `ValueError` for shapes that differ.
pub fn estimate_spectral_norm_diff(a: &NdArray<f64>, b: &NdArray<f64>) -> Result<f64> {
    if a.shape() != b.shape() {
        return Err(value_error("A and B must have the same shape"));
    }
    let (m, n) = dims(a)?;
    let d: Vec<f64> = a
        .to_vec()
        .iter()
        .zip(b.to_vec())
        .map(|(x, y)| x - y)
        .collect();
    Ok(spectral_norm_of(m, n, &|x| matvec(&d, m, n, x), &|y| {
        rmatvec(&d, m, n, y)
    }))
}
