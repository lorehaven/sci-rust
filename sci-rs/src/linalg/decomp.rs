//! `scipy.linalg`'s singular value, eigenvalue and QR decompositions, least squares, and the functions built on the SVD.
//!
//! These run the LAPACK routines SciPy calls (`gesdd`, `geev`, `geqrf`, `gelsd`) through `num-rs`'s `linalg`, so the signs and
//! the order of vectors are LAPACK's. Matrices are two-dimensional `f64` arrays (the generalised problems and complex
//! matrices are not taken yet).

use num_core::Complex;
use num_rs::linalg as nl;
use num_rs::ndarray::NdArray;

pub use num_rs::linalg::{Eig, Lstsq, NormOrd, Svd};

use super::glue::{dims, finite, lin_alg, square, value_error};
use crate::Result;

fn two_d(a: &NdArray<f64>) -> Result<(usize, usize)> {
    finite(a)?;
    dims(a)
}

fn wrap<T>(r: num_rs::error::Result<T>) -> Result<T> {
    r.map_err(|e| {
        if e.kind() == crate::ErrorKind::LinAlg {
            lin_alg(e.message().to_string())
        } else {
            e
        }
    })
}

/// `scipy.linalg.svd(a, full_matrices, compute_uv)`: `a = u diag(s) vh`.
///
/// # Errors
/// `LinAlgError` if the SVD does not converge; `ValueError` for a matrix that is not two-dimensional, or has infinities or NaNs.
pub fn svd(a: &NdArray<f64>, full_matrices: bool, compute_uv: bool) -> Result<Svd> {
    two_d(a)?;
    wrap(nl::svd(a, full_matrices, compute_uv, false))
}

/// `scipy.linalg.svdvals(a)`: the singular values, descending.
///
/// # Errors
/// As [`svd`].
pub fn svdvals(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    two_d(a)?;
    wrap(nl::svdvals(a))
}

/// `scipy.linalg.diagsvd(s, M, N)`: the `M` by `N` matrix with the singular values `s` on its diagonal.
///
/// # Errors
/// `ValueError` if `s` is not one-dimensional.
pub fn diagsvd(s: &NdArray<f64>, m: usize, n: usize) -> Result<NdArray<f64>> {
    if s.ndim() != 1 {
        return Err(value_error("expected a one-dimensional array"));
    }
    // diag(s) beside (M < N) or above (M > N) a block of zeros, as SciPy builds it
    let k = s.shape()[0];
    let (rows, cols) = match m.cmp(&n) {
        std::cmp::Ordering::Less => (k, k + (n - m)),
        std::cmp::Ordering::Greater => (k + (m - n), k),
        std::cmp::Ordering::Equal => (k, k),
    };
    let sv = s.to_vec();
    let mut data = vec![0.0; rows * cols];
    for (i, &v) in sv.iter().enumerate() {
        data[i * cols + i] = v;
    }
    NdArray::from_vec(data, &[rows, cols])
}

fn rank_cutoff(s: &[f64], m: usize, n: usize, rcond: Option<f64>) -> usize {
    let rcond = rcond.unwrap_or(f64::EPSILON * m.max(n) as f64);
    let tol = s.iter().copied().fold(0.0, f64::max) * rcond;
    s.iter().filter(|&&v| v > tol).count()
}

/// `orth(A)` with the default tolerance, for the functions built on it.
pub(super) fn orth_basis(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    orth(a, None)
}

/// `scipy.linalg.orth(A, rcond)`: an orthonormal basis of the range of `A`, from its SVD.
///
/// # Errors
/// As [`svd`].
pub fn orth(a: &NdArray<f64>, rcond: Option<f64>) -> Result<NdArray<f64>> {
    let (m, n) = two_d(a)?;
    let r = svd(a, false, true)?;
    let (u, s) = (r.u.ok_or_else(|| lin_alg("no u"))?, r.s.to_vec());
    let num = rank_cutoff(&s, m, n, rcond);
    let k = u.shape()[1];
    let ud = u.to_vec();
    let mut out = Vec::with_capacity(m * num);
    for i in 0..m {
        out.extend_from_slice(&ud[i * k..i * k + num]);
    }
    NdArray::from_vec(out, &[m, num])
}

/// `scipy.linalg.null_space(A, rcond)`: an orthonormal basis of the null space of `A`, from its SVD.
///
/// # Errors
/// As [`svd`].
pub fn null_space(a: &NdArray<f64>, rcond: Option<f64>) -> Result<NdArray<f64>> {
    let (m, n) = two_d(a)?;
    let r = svd(a, true, true)?;
    let (vh, s) = (r.vh.ok_or_else(|| lin_alg("no vh"))?, r.s.to_vec());
    let num = rank_cutoff(&s, m, n, rcond);
    let vd = vh.to_vec();
    // vh[num:, :].T
    let rows = n - num;
    let mut out = vec![0.0; n * rows];
    for i in 0..rows {
        for j in 0..n {
            out[j * rows + i] = vd[(num + i) * n + j];
        }
    }
    NdArray::from_vec(out, &[n, rows])
}

/// `scipy.linalg.pinv(a, atol, rtol)`: the Moore-Penrose pseudo-inverse and the rank, from the SVD. The singular values at or below
/// `atol + rtol * largest` are zero (`rtol`: the larger dimension times machine epsilon; `atol`: 0).
///
/// # Errors
/// As [`svd`].
pub fn pinv(
    a: &NdArray<f64>,
    atol: Option<f64>,
    rtol: Option<f64>,
) -> Result<(NdArray<f64>, usize)> {
    let (m, n) = two_d(a)?;
    let r = svd(a, false, true)?;
    let (u, s, vh) = (
        r.u.ok_or_else(|| lin_alg("no u"))?,
        r.s.to_vec(),
        r.vh.ok_or_else(|| lin_alg("no vh"))?,
    );
    let largest = s.iter().copied().fold(0.0, f64::max);
    let rtol = rtol.unwrap_or(m.max(n) as f64 * f64::EPSILON);
    let cutoff = atol.unwrap_or(0.0) + rtol * largest;
    let rank = s.iter().filter(|&&v| v > cutoff).count();
    let k = s.len();
    // pinv = (vh[:rank]^T / s[:rank]) @ u[:, :rank]^T
    let (ud, vd) = (u.to_vec(), vh.to_vec());
    let mut out = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            let mut acc = 0.0;
            for q in 0..rank {
                acc += vd[q * n + i] / s[q] * ud[j * k + q];
            }
            out[i * m + j] = acc;
        }
    }
    Ok((NdArray::from_vec(out, &[n, m])?, rank))
}

/// `scipy.linalg.lstsq(a, b, cond)`: the least-squares solution of `a x = b` by `gelsd`; `cond` is the cutoff for small singular
/// values (relative to the largest; machine epsilon if `None`).
///
/// # Errors
/// `LinAlgError` if the SVD does not converge; `ValueError` for shapes that do not fit, infinities or NaNs.
pub fn lstsq(a: &NdArray<f64>, b: &NdArray<f64>, cond: Option<f64>) -> Result<Lstsq> {
    let (m, _) = two_d(a)?;
    finite(b)?;
    if b.ndim() == 0 || b.shape()[0] != m {
        return Err(value_error(format!(
            "Shape mismatch: a and b have {m} and {:?} rows",
            b.shape()
        )));
    }
    wrap(nl::lstsq(a, b, Some(cond.unwrap_or(f64::EPSILON))))
}

/// `scipy.linalg.eig(a)`: the eigenvalues and right eigenvectors of a square matrix.
///
/// # Errors
/// `LinAlgError` if the algorithm does not converge; `ValueError` for a matrix that is not square, or has infinities or NaNs.
pub fn eig(a: &NdArray<f64>) -> Result<Eig> {
    square(a)?;
    finite(a)?;
    wrap(nl::eig(a))
}

/// `scipy.linalg.eigvals(a)`: the eigenvalues of a square matrix.
///
/// # Errors
/// As [`eig`].
pub fn eigvals(a: &NdArray<f64>) -> Result<NdArray<Complex<f64>>> {
    square(a)?;
    finite(a)?;
    wrap(nl::eigvals(a))
}

/// The eigenvalues (ascending) and, if asked, the eigenvectors of a symmetric matrix by `syevr`, as SciPy's default driver.
fn eigh_evr(
    a: &NdArray<f64>,
    lower: bool,
    vectors: bool,
) -> Result<(NdArray<f64>, Option<NdArray<f64>>)> {
    use lapack_rs::options::{EigJob, EigRange, Uplo};
    let n = square(a)?;
    finite(a)?;
    if n == 0 {
        return Ok((
            NdArray::from_vec(Vec::new(), &[0])?,
            vectors.then(|| a.copy()),
        ));
    }
    let mut fa = super::glue::to_fortran(a)?;
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    let job = if vectors {
        EigJob::Vectors
    } else {
        EigJob::NoVectors
    };
    let (lwork, liwork) = lapack_rs::syevr::dsyevr_work_size(uplo, super::glue::dim(n));
    let mut w = super::glue::work(n);
    let mut z = super::glue::work(n * n);
    let mut isuppz = super::glue::ints(2 * n);
    let mut wk = super::glue::work(usize::try_from(lwork).unwrap_or(1));
    let mut iwk = super::glue::ints(usize::try_from(liwork).unwrap_or(1));
    let mut found = 0;
    let info = lapack_rs::syevr::dsyevr(
        job,
        EigRange::All,
        uplo,
        super::glue::dim(n),
        &mut fa,
        super::glue::dim(n),
        0.0,
        0.0,
        0,
        0,
        0.0,
        &mut found,
        &mut w,
        &mut z,
        super::glue::dim(n),
        &mut isuppz,
        &mut wk,
        &mut iwk,
    )
    .map_err(|e| super::glue::from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("Eigenvalues did not converge"));
    }
    use fortran_array::prelude::*;
    let values = NdArray::from_vec(w.get_data()[..n].to_vec(), &[n])?;
    let vecs = if vectors {
        Some(super::glue::from_fortran(&z, n, n, n)?)
    } else {
        None
    };
    Ok((values, vecs))
}

/// `scipy.linalg.eigh(a, lower)`: the eigenvalues (ascending) and eigenvectors of a symmetric matrix, from its lower triangle
/// (the upper one if `lower` is false), by `syevr`.
///
/// # Errors
/// As [`eig`].
pub fn eigh(a: &NdArray<f64>, lower: bool) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let (w, v) = eigh_evr(a, lower, true)?;
    Ok((w, v.ok_or_else(|| lin_alg("no eigenvectors"))?))
}

/// `scipy.linalg.eigvalsh(a, lower)`: the eigenvalues of a symmetric matrix, ascending.
///
/// # Errors
/// As [`eig`].
pub fn eigvalsh(a: &NdArray<f64>, lower: bool) -> Result<NdArray<f64>> {
    Ok(eigh_evr(a, lower, false)?.0)
}

/// `scipy.linalg.norm(a, ord)`: a vector or matrix norm (no `axis`: see `num_rs::linalg::norm`).
///
/// # Errors
/// `LinAlgError`/`ValueError` as `numpy.linalg.norm`; `ValueError` for infinities or NaNs only in the sense of the result.
pub fn norm(a: &NdArray<f64>, ord: Option<NormOrd>) -> Result<NdArray<f64>> {
    finite(a)?;
    wrap(nl::norm(a, ord, None, false))
}

/// How `qr` returns its factors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QrMode {
    /// `'full'`: `q` is `m` by `m`, `r` is `m` by `n`.
    Full,
    /// `'economic'`: `q` is `m` by `min(m, n)`, `r` is `min(m, n)` by `n`.
    Economic,
    /// `'r'`: only `r`.
    R,
}

/// `scipy.linalg.qr(a, mode)`: `a = q r`. In mode `R` the first of the pair is `None`.
///
/// # Errors
/// `ValueError` for a matrix that is not two-dimensional, or has infinities or NaNs.
pub fn qr(a: &NdArray<f64>, mode: QrMode) -> Result<(Option<NdArray<f64>>, NdArray<f64>)> {
    two_d(a)?;
    let m = match mode {
        QrMode::Full => nl::QrMode::Complete,
        QrMode::Economic => nl::QrMode::Reduced,
        QrMode::R => nl::QrMode::R,
    };
    let r = wrap(nl::qr(a, m))?;
    if mode == QrMode::R {
        // `r` is the full `m` by `n` matrix, the rows below the diagonal block zero
        let (rows, cols) = dims(a)?;
        let mut data = r.r.to_vec();
        data.resize(rows * cols, 0.0);
        return Ok((None, NdArray::from_vec(data, &[rows, cols])?));
    }
    Ok((r.q, r.r))
}
