//! `scipy.linalg`'s RQ and pivoted QR factorisations, the polar decomposition, the structure tests, and the SVD-based
//! `orthogonal_procrustes` and `subspace_angles`.

use num_rs::ndarray::NdArray;

use super::decomp::{QrMode, svd};
use super::glue::{
    dim, dims, finite, from_fortran, from_lapack, ints, lin_alg, to_fortran, value_error, work,
};
use crate::Result;

/// What [`qr_pivoting`] returns: `q` (`None` in mode `R`), `r`, and the 0-based column permutation.
pub type PivotedQr = (Option<NdArray<f64>>, NdArray<f64>, Vec<usize>);

/// `scipy.linalg.qr(a, pivoting=True, mode)`: `a[:, p] = q r`, with the columns pivoted by size. Returns `q` (`None` in mode
/// `R`), `r` and the 0-based permutation `p`.
///
/// # Errors
/// `ValueError` for a matrix that is not two-dimensional, or has infinities or NaNs.
pub fn qr_pivoting(a: &NdArray<f64>, mode: QrMode) -> Result<PivotedQr> {
    use fortran_array::prelude::*;
    finite(a)?;
    let (m, n) = dims(a)?;
    let k = m.min(n);
    if m == 0 || n == 0 {
        return Err(value_error("empty matrix"));
    }
    let mut fa = to_fortran(a)?;
    let mut jpvt = ints(n);
    let mut tau = work(k);
    let mut w = work(
        usize::try_from(lapack_rs::geqp3::dgeqp3_work_size(dim(m), dim(n)))
            .unwrap_or(1)
            .max(3 * n + 1),
    );
    lapack_rs::geqp3::dgeqp3(dim(m), dim(n), &mut fa, dim(m), &mut jpvt, &mut tau, &mut w)
        .map_err(|e| from_lapack(&e))?;
    let p: Vec<usize> = jpvt
        .get_data()
        .iter()
        .take(n)
        .map(|&j| usize::try_from(j - 1).unwrap_or(0))
        .collect();
    let factored = from_fortran(&fa, m, m, n)?;
    let fd = factored.to_vec();
    let rows = if mode == QrMode::Economic { k } else { m };
    let mut r = vec![0.0; rows * n];
    for i in 0..rows.min(m) {
        for j in i..n {
            r[i * n + j] = fd[i * n + j];
        }
    }
    let r = NdArray::from_vec(r, &[rows, n])?;
    if mode == QrMode::R {
        return Ok((None, r, p));
    }
    let qcols = if mode == QrMode::Economic { k } else { m };
    let mut q = fa.get_data().to_vec();
    q.resize(m * qcols, 0.0);
    let mut fq = FortranArray::from_vec(q, &[m, qcols][..]);
    let mut w2 = work(64 * qcols.max(1) + 64);
    lapack_rs::orgqr::dorgqr(dim(m), dim(qcols), dim(k), &mut fq, dim(m), &tau, &mut w2)
        .map_err(|e| from_lapack(&e))?;
    Ok((Some(from_fortran(&fq, m, m, qcols)?), r, p))
}

/// The mode of `rq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RqMode {
    /// `'full'`: `r` is `m` by `n`, `q` is `n` by `n`.
    Full,
    /// `'r'`: only `r`.
    R,
    /// `'economic'`: `r` is `m` by `min(m, n)`, `q` is `min(m, n)` by `n`.
    Economic,
}

/// `scipy.linalg.rq(a, mode)`: `a = r q` with `r` upper triangular (to the right) and `q` orthogonal. `q` is `None` in mode `R`.
///
/// # Errors
/// `ValueError` for a matrix that is not two-dimensional, or has infinities or NaNs.
pub fn rq(a: &NdArray<f64>, mode: RqMode) -> Result<(NdArray<f64>, Option<NdArray<f64>>)> {
    finite(a)?;
    let (m, n) = dims(a)?;
    if m == 0 || n == 0 {
        let k = m.min(n);
        return Ok(if mode == RqMode::Economic {
            (
                NdArray::from_vec(Vec::new(), &[m, k])?,
                Some(NdArray::from_vec(Vec::new(), &[k, n])?),
            )
        } else {
            (a.copy(), (mode != RqMode::R).then(|| a.copy()))
        });
    }
    let mut fa = to_fortran(a)?;
    let k = m.min(n);
    let mut tau = work(k);
    let mut w = work(m);
    lapack_rs::gerq2::dgerq2(dim(m), dim(n), &mut fa, dim(m), &mut tau, &mut w)
        .map_err(|e| from_lapack(&e))?;
    let rqm = from_fortran(&fa, m, m, n)?;
    let rd = rqm.to_vec();
    // R = triu(rq, n - m), or its last m columns in economic mode with n >= m
    let (r_cols, col0) = if mode != RqMode::Economic || n < m {
        (n, 0)
    } else {
        (m, n - m)
    };
    let mut rdata = vec![0.0; m * r_cols];
    for i in 0..m {
        for j in 0..r_cols {
            let src = j + col0;
            if (src as isize) - (i as isize) >= (n as isize) - (m as isize) {
                rdata[i * r_cols + j] = rd[i * n + src];
            }
        }
    }
    let rmat = NdArray::from_vec(rdata, &[m, r_cols])?;
    if mode == RqMode::R {
        return Ok((rmat, None));
    }
    // the rows of rq that hold the reflectors, as an array for orgrq
    let (qrows, source): (usize, Vec<f64>) = if n < m {
        (n, rd[(m - n) * n..].to_vec())
    } else if mode == RqMode::Economic {
        (m, rd.clone())
    } else {
        let mut big = vec![0.0; n * n];
        big[(n - m) * n..].copy_from_slice(&rd);
        (n, big)
    };
    let mut fq = to_fortran(&NdArray::from_vec(source, &[qrows, n])?)?;
    let mut w2 = work(64 * qrows.max(1) + 64);
    lapack_rs::orgrq::dorgrq(
        dim(qrows),
        dim(n),
        dim(k),
        &mut fq,
        dim(qrows),
        &tau,
        &mut w2,
    )
    .map_err(|e| from_lapack(&e))?;
    Ok((rmat, Some(from_fortran(&fq, qrows, qrows, n)?)))
}

/// Which side the factor `p` of the polar decomposition stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolarSide {
    /// `a = u p`.
    Right,
    /// `a = p u`.
    Left,
}

/// `scipy.linalg.polar(a, side)`: the polar decomposition, `a = u p` (`p` positive semidefinite) or `a = p u`.
///
/// # Errors
/// As [`svd`].
pub fn polar(a: &NdArray<f64>, side: PolarSide) -> Result<(NdArray<f64>, NdArray<f64>)> {
    finite(a)?;
    let (m, n) = dims(a)?;
    let r = svd(a, false, true)?;
    let (w, s, vh) = (
        r.u.ok_or_else(|| lin_alg("no u"))?.to_vec(),
        r.s.to_vec(),
        r.vh.ok_or_else(|| lin_alg("no vh"))?.to_vec(),
    );
    let k = s.len();
    let mut u = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            u[i * n + j] = (0..k).map(|q| w[i * k + q] * vh[q * n + j]).sum();
        }
    }
    let (p, dimp) = match side {
        PolarSide::Right => {
            // (vh^T * s) @ vh
            let mut p = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    p[i * n + j] = (0..k).map(|q| vh[q * n + i] * s[q] * vh[q * n + j]).sum();
                }
            }
            (p, n)
        }
        PolarSide::Left => {
            // (w * s) @ w^T
            let mut p = vec![0.0; m * m];
            for i in 0..m {
                for j in 0..m {
                    p[i * m + j] = (0..k).map(|q| w[i * k + q] * s[q] * w[j * k + q]).sum();
                }
            }
            (p, m)
        }
    };
    Ok((
        NdArray::from_vec(u, &[m, n])?,
        NdArray::from_vec(p, &[dimp, dimp])?,
    ))
}

/// `scipy.linalg.issymmetric(a, atol, rtol)`: whether a square matrix equals its transpose (within the tolerances if given).
///
/// # Errors
/// `ValueError` if `a` is not a square matrix.
pub fn issymmetric(a: &NdArray<f64>, atol: Option<f64>, rtol: Option<f64>) -> Result<bool> {
    let (m, n) = dims(a)?;
    if m != n {
        return Err(value_error("Input array must be a square matrix"));
    }
    let d = a.to_vec();
    Ok((0..n).all(|i| {
        (0..i).all(|j| {
            let (x, y) = (d[i * n + j], d[j * n + i]);
            match (atol, rtol) {
                (None, None) => x == y,
                _ => (x - y).abs() <= atol.unwrap_or(0.0) + rtol.unwrap_or(0.0) * y.abs(),
            }
        })
    }))
}

/// `scipy.linalg.bandwidth(a)`: the lower and upper bandwidth of a matrix.
///
/// # Errors
/// `ValueError` if `a` is not a two-dimensional array.
pub fn bandwidth(a: &NdArray<f64>) -> Result<(usize, usize)> {
    let (m, n) = dims(a)?;
    let d = a.to_vec();
    let (mut lower, mut upper) = (0, 0);
    for i in 0..m {
        for j in 0..n {
            if d[i * n + j] != 0.0 {
                if i > j {
                    lower = lower.max(i - j);
                } else {
                    upper = upper.max(j - i);
                }
            }
        }
    }
    Ok((lower, upper))
}

/// `scipy.linalg.orthogonal_procrustes(A, B)`: the orthogonal `R` that makes `A R` closest to `B`, and the sum of the singular
/// values of `B^T A` (the scale).
///
/// # Errors
/// `ValueError` if the shapes differ; as [`svd`].
pub fn orthogonal_procrustes(a: &NdArray<f64>, b: &NdArray<f64>) -> Result<(NdArray<f64>, f64)> {
    finite(a)?;
    finite(b)?;
    if a.shape() != b.shape() || a.ndim() != 2 {
        return Err(value_error(format!(
            "the shapes of A and B differ ({:?} vs {:?})",
            a.shape(),
            b.shape()
        )));
    }
    let (m, n) = dims(a)?;
    let (ad, bd) = (a.to_vec(), b.to_vec());
    // (B^T A)^T = A^T B
    let mut bta = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            bta[i * n + j] = (0..m).map(|q| ad[q * n + i] * bd[q * n + j]).sum();
        }
    }
    let r = svd(&NdArray::from_vec(bta, &[n, n])?, true, true)?;
    let (u, s, vh) = (
        r.u.ok_or_else(|| lin_alg("no u"))?.to_vec(),
        r.s.to_vec(),
        r.vh.ok_or_else(|| lin_alg("no vh"))?.to_vec(),
    );
    let mut rot = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            rot[i * n + j] = (0..n).map(|q| u[i * n + q] * vh[q * n + j]).sum();
        }
    }
    Ok((NdArray::from_vec(rot, &[n, n])?, s.iter().sum()))
}

/// `scipy.linalg.ishermitian(a, atol, rtol)`: whether a real square matrix is symmetric (the Hermitian test of a real matrix).
///
/// # Errors
/// `ValueError` if `a` is not a square matrix.
pub fn ishermitian(a: &NdArray<f64>, atol: Option<f64>, rtol: Option<f64>) -> Result<bool> {
    issymmetric(a, atol, rtol)
}

/// `scipy.linalg.pinvh(a, atol, rtol, lower)`: the pseudo-inverse of a symmetric matrix from its eigendecomposition, and the rank.
///
/// # Errors
/// `ValueError` for negative tolerances, a matrix that is not square, or infinities; `LinAlgError` if the eigenproblem fails.
pub fn pinvh(
    a: &NdArray<f64>,
    atol: Option<f64>,
    rtol: Option<f64>,
    lower: bool,
) -> Result<(NdArray<f64>, usize)> {
    finite(a)?;
    let (m, n) = dims(a)?;
    let (atol, rtol) = (
        atol.unwrap_or(0.0),
        rtol.unwrap_or(m.max(n) as f64 * f64::EPSILON),
    );
    if atol < 0.0 || rtol < 0.0 {
        return Err(value_error("atol and rtol values must be positive."));
    }
    let (w, u) = super::decomp::eigh(a, lower)?;
    let (s, ud) = (w.to_vec(), u.to_vec());
    let max_s = s.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let val = atol + max_s * rtol;
    let psigma: Vec<f64> = s
        .iter()
        .map(|&v| if v.abs() > val { 1.0 / v } else { 0.0 })
        .collect();
    let rank = s.iter().filter(|v| v.abs() > val).count();
    let mut b = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            b[i * n + j] = (0..n)
                .map(|q| ud[i * n + q] * psigma[q] * ud[j * n + q])
                .sum();
        }
    }
    Ok((NdArray::from_vec(b, &[n, n])?, rank))
}

/// `scipy.linalg.cdf2rdf(w, v)`: the complex eigendecomposition of a real matrix (`w` in conjugate pairs, adjacent) as the real
/// block-diagonal form `wr` and the real vectors `vr`.
///
/// # Errors
/// `ValueError` unless `w` is a vector, `v` a square matrix of the same order, and the complex eigenvalues come in pairs.
pub fn cdf2rdf(
    w: &NdArray<num_core::Complex<f64>>,
    v: &NdArray<num_core::Complex<f64>>,
) -> Result<(NdArray<f64>, NdArray<f64>)> {
    use num_core::Complex;
    if w.ndim() != 1 {
        return Err(value_error("expected w to be at least 1D"));
    }
    if v.ndim() != 2 {
        return Err(value_error(
            "expected eigenvectors array to have exactly one dimension more than eigenvalues array",
        ));
    }
    let n = w.shape()[0];
    if v.shape()[0] != v.shape()[1] {
        return Err(value_error(
            "expected v to be a square matrix or stacked square matrices: v.shape[-2] = v.shape[-1]",
        ));
    }
    if v.shape()[1] != n {
        return Err(value_error(
            "expected the same number of eigenvalues as eigenvectors",
        ));
    }
    let wv = w.to_vec();
    let complex_idx: Vec<usize> = (0..n).filter(|&i| wv[i].im != 0.0).collect();
    if !complex_idx.len().is_multiple_of(2) {
        return Err(value_error(
            "expected complex-conjugate pairs of eigenvalues",
        ));
    }
    let mut wr = vec![0.0; n * n];
    let mut u = vec![Complex::new(0.0, 0.0); n * n];
    for i in 0..n {
        wr[i * n + i] = wv[i].re;
        u[i * n + i] = Complex::new(1.0, 0.0);
    }
    for pair in complex_idx.chunks(2) {
        let (j, k) = (pair[0], pair[1]);
        wr[j * n + k] = wv[j].im;
        wr[k * n + j] = wv[k].im;
        u[j * n + j] = Complex::new(0.0, 0.5);
        u[j * n + k] = Complex::new(0.5, 0.0);
        u[k * n + j] = Complex::new(0.0, -0.5);
        u[k * n + k] = Complex::new(0.5, 0.0);
    }
    let vd = v.to_vec();
    let mut vr = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = Complex::new(0.0, 0.0);
            for q in 0..n {
                acc += vd[i * n + q] * u[q * n + j];
            }
            vr[i * n + j] = acc.re;
        }
    }
    Ok((
        NdArray::from_vec(wr, &[n, n])?,
        NdArray::from_vec(vr, &[n, n])?,
    ))
}
