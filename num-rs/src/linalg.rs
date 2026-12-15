//! `numpy.linalg`: solving, factorising and measuring matrices, on `lapack-rs`.
//!
//! The decompositions run the LAPACK routines NumPy calls (`gesv`, `getrf`, `potrf`, `geqrf`, `geev`, `syevd`, `gesdd`,
//! `gelsd`), so signs and ordering of eigenvectors and singular vectors are LAPACK's. The arrays are `f64` (or integers that
//! become `f64`); a stack of matrices (`... x M x N`) is handled by looping over the leading axes.

use fortran_array::prelude::*;
use lapack_rs::options::{EigJob, SvdJob, Uplo};
use num_core::Complex;

use crate::dtype::Promote;
use crate::error::{ErrorKind, NumError, Result};
use crate::ndarray::{Idx, NdArray};

#[doc(inline)]
pub use crate::manipulation::matrix_transpose;
#[doc(inline)]
pub use crate::products::{Axes, matmul, outer, tensordot, vecdot};

/// `numpy.linalg.LinAlgError`: an error with [`ErrorKind::LinAlg`].
pub type LinAlgError = NumError;

fn lin_alg(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::LinAlg, message)
}

fn from_lapack(e: &lapack_rs::error::LapackError) -> NumError {
    NumError::value(format!("{e}"))
}

fn at_least_2d(a: &NdArray<f64>) -> Result<()> {
    if a.ndim() < 2 {
        return Err(lin_alg(format!(
            "{}-dimensional array given. Array must be at least two-dimensional",
            a.ndim()
        )));
    }
    Ok(())
}

fn square(a: &NdArray<f64>) -> Result<usize> {
    at_least_2d(a)?;
    let (m, n) = (a.shape()[a.ndim() - 2], a.shape()[a.ndim() - 1]);
    if m != n {
        return Err(lin_alg("Last 2 dimensions of the array must be square"));
    }
    Ok(n)
}

/// A row-major `m` by `n` matrix as the column-major data LAPACK wants.
fn rows_to_columns(rows: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for (i, row) in rows.chunks(n.max(1)).enumerate().take(m) {
        for (j, &v) in row.iter().enumerate() {
            out[j * m + i] = v;
        }
    }
    out
}

fn to_fortran(a: &NdArray<f64>) -> FortranArray<f64> {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    FortranArray::from_vec(rows_to_columns(&a.to_vec(), m, n), a.shape())
}

fn from_fortran(data: &FortranArray<f64>, m: usize, n: usize) -> Result<NdArray<f64>> {
    let columns = data.get_data();
    let mut out = vec![0.0; m * n];
    for (j, column) in columns.chunks(m.max(1)).enumerate().take(n) {
        for (i, &v) in column.iter().enumerate() {
            out[i * n + j] = v;
        }
    }
    NdArray::from_vec(out, &[m, n])
}

fn work(len: usize) -> FortranArray<f64> {
    FortranArray::from_vec(vec![0.0; len.max(1)], &[len.max(1)])
}

fn zeros2(rows: usize, cols: usize) -> FortranArray<f64> {
    let (r, c) = (rows.max(1), cols.max(1));
    FortranArray::from_vec(vec![0.0; r * c], &[r, c])
}

fn ints(len: usize) -> FortranArray<i32> {
    FortranArray::from_vec(vec![0; len.max(1)], &[len.max(1)])
}

fn dim(n: usize) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

/// Runs `f` on each matrix of a stack and stacks what it gives back.
fn batched(
    a: &NdArray<f64>,
    f: impl Fn(&NdArray<f64>) -> Result<Vec<NdArray<f64>>>,
) -> Result<Vec<NdArray<f64>>> {
    at_least_2d(a)?;
    if a.ndim() == 2 {
        return f(a);
    }
    let lead = a.shape()[..a.ndim() - 2].to_vec();
    let count: usize = lead.iter().product();
    let flat = a.reshape(&[
        isize::try_from(count).unwrap_or(0),
        isize::try_from(a.shape()[a.ndim() - 2]).unwrap_or(0),
        isize::try_from(a.shape()[a.ndim() - 1]).unwrap_or(0),
    ])?;
    let mut outputs: Vec<Vec<NdArray<f64>>> = Vec::new();
    for b in 0..count {
        let mat = flat
            .slice(&[Idx::at(isize::try_from(b).unwrap_or(0))])?
            .copy();
        let results = f(&mat)?;
        if outputs.is_empty() {
            outputs = vec![Vec::new(); results.len()];
        }
        for (slot, r) in outputs.iter_mut().zip(results) {
            slot.push(r);
        }
    }
    outputs
        .into_iter()
        .map(|parts| {
            let refs: Vec<&NdArray<f64>> = parts.iter().collect();
            let stacked = crate::stack(&refs, 0)?;
            let mut shape = lead.clone();
            shape.extend_from_slice(&stacked.shape()[1..]);
            stacked.reshape(
                &shape
                    .iter()
                    .map(|&n| isize::try_from(n).unwrap_or(0))
                    .collect::<Vec<_>>(),
            )
        })
        .collect()
}

/// The leading shape of a stack of matrices and each of its matrices (a single matrix: no leading shape).
fn matrices(a: &NdArray<f64>) -> Result<(Vec<usize>, Vec<NdArray<f64>>)> {
    at_least_2d(a)?;
    if a.ndim() == 2 {
        return Ok((Vec::new(), vec![a.copy()]));
    }
    let lead = a.shape()[..a.ndim() - 2].to_vec();
    let count: usize = lead.iter().product();
    let flat = a.reshape(&[
        isize::try_from(count).unwrap_or(0),
        isize::try_from(a.shape()[a.ndim() - 2]).unwrap_or(0),
        isize::try_from(a.shape()[a.ndim() - 1]).unwrap_or(0),
    ])?;
    let mats = (0..count)
        .map(|b| {
            Ok(flat
                .slice(&[Idx::at(isize::try_from(b).unwrap_or(0))])?
                .copy())
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((lead, mats))
}

/// The per-matrix results stacked back under the leading shape.
fn assemble<U: Clone>(lead: &[usize], parts: &[NdArray<U>]) -> Result<NdArray<U>> {
    if lead.is_empty() {
        return parts.first().cloned().ok_or_else(|| lin_alg("no result"));
    }
    let refs: Vec<&NdArray<U>> = parts.iter().collect();
    if refs.is_empty() {
        return Err(NumError::value(
            "linalg: an empty stack of matrices is not supported",
        ));
    }
    let stacked = crate::stack(&refs, 0)?;
    let mut shape = lead.to_vec();
    shape.extend_from_slice(&stacked.shape()[1..]);
    stacked.reshape(
        &shape
            .iter()
            .map(|&n| isize::try_from(n).unwrap_or(0))
            .collect::<Vec<_>>(),
    )
}

fn scalar(v: f64) -> Result<NdArray<f64>> {
    NdArray::from_vec(vec![v], &[])
}

fn solve_one(a: &NdArray<f64>, b: &NdArray<f64>) -> Result<NdArray<f64>> {
    let n = a.shape()[0];
    let nrhs = b.shape()[1];
    let mut fa = to_fortran(a);
    let mut fb = to_fortran(b);
    let mut piv = ints(n);
    let info = lapack_rs::gesv::dgesv(
        dim(n),
        dim(nrhs),
        &mut fa,
        dim(n),
        &mut piv,
        &mut fb,
        dim(n),
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("Singular matrix"));
    }
    from_fortran(&fb, n, nrhs)
}

/// `numpy.linalg.solve(a, b)`: `x` with `a x = b`. A one-dimensional `b` is one right-hand side; otherwise `b` is a stack of
/// `n` by `k` matrices.
///
/// # Errors
/// `LinAlgError` for a singular or non-square `a`; `ValueError` if the shapes do not fit.
pub fn solve<T: Promote<Float = f64>>(a: &NdArray<T>, b: &NdArray<T>) -> Result<NdArray<f64>> {
    let (a, b) = (a.map(|&v| v.promote()), b.map(|&v| v.promote()));
    let n = square(&a)?;
    let vector = b.ndim() == 1;
    let b2 = if vector { b.expand_dims(-1)? } else { b };
    if b2.ndim() < 2 || b2.shape()[b2.ndim() - 2] != n {
        return Err(NumError::value(
            "solve: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (m,m),(m,n)->(m,n)",
        ));
    }
    let k = b2.shape()[b2.ndim() - 1];
    let batch = crate::ndarray::broadcast_shapes(&[
        &a.shape()[..a.ndim() - 2],
        &b2.shape()[..b2.ndim() - 2],
    ])?;
    let (mut sa, mut sb) = (batch.clone(), batch.clone());
    sa.extend([n, n]);
    sb.extend([n, k]);
    let (a, b2) = (a.broadcast_to(&sa)?.copy(), b2.broadcast_to(&sb)?.copy());
    let count: usize = batch.iter().product();
    let (af, bf) = (
        a.reshape(&[
            -1,
            isize::try_from(n).unwrap_or(0),
            isize::try_from(n).unwrap_or(0),
        ])?,
        b2.reshape(&[
            -1,
            isize::try_from(n).unwrap_or(0),
            isize::try_from(k).unwrap_or(0),
        ])?,
    );
    let mut solved = Vec::new();
    for t in 0..count {
        let i = Idx::at(isize::try_from(t).unwrap_or(0));
        solved.push(solve_one(&af.slice(&[i])?.copy(), &bf.slice(&[i])?.copy())?);
    }
    let refs: Vec<&NdArray<f64>> = solved.iter().collect();
    let mut shape = batch;
    shape.extend([n, k]);
    let out = if count == 0 {
        NdArray::from_vec(Vec::new(), &shape)?
    } else {
        crate::stack(&refs, 0)?.reshape(
            &shape
                .iter()
                .map(|&x| isize::try_from(x).unwrap_or(0))
                .collect::<Vec<_>>(),
        )?
    };
    if vector {
        out.squeeze(Some(-1))
    } else {
        Ok(out)
    }
}

/// `numpy.linalg.inv(a)`: the inverse of a matrix (or each of a stack).
///
/// # Errors
/// `LinAlgError` for a singular or non-square matrix.
pub fn inv<T: Promote<Float = f64>>(a: &NdArray<T>) -> Result<NdArray<f64>> {
    let a = a.map(|&v| v.promote());
    let n = square(&a)?;
    Ok(batched(&a, |m| Ok(vec![solve_one(m, &crate::identity::<f64>(n))?]))?.remove(0))
}

fn lu(a: &NdArray<f64>) -> Result<(f64, f64)> {
    let n = a.shape()[0];
    let mut fa = to_fortran(a);
    let mut piv = ints(n);
    let info = lapack_rs::getrf::dgetrf(dim(n), dim(n), &mut fa, dim(n), &mut piv)
        .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Ok((0.0, f64::NEG_INFINITY));
    }
    let data = fa.get_data();
    let swaps = piv
        .get_data()
        .iter()
        .take(n)
        .enumerate()
        .filter(|&(i, &p)| usize::try_from(p).unwrap_or(0) != i + 1)
        .count();
    let mut sign = if swaps % 2 == 1 { -1.0 } else { 1.0 };
    let mut logdet = 0.0;
    for i in 0..n {
        let d = data[i * n + i];
        if d < 0.0 {
            sign = -sign;
        }
        logdet += d.abs().ln();
    }
    Ok((sign, logdet))
}

/// `numpy.linalg.slogdet(a)`: the sign and the natural log of the absolute value of the determinant.
///
/// # Errors
/// `LinAlgError` for a non-square matrix.
pub fn slogdet<T: Promote<Float = f64>>(a: &NdArray<T>) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let a = a.map(|&v| v.promote());
    square(&a)?;
    let mut out = batched(&a, |m| {
        let (s, l) = lu(m)?;
        Ok(vec![scalar(s)?, scalar(l)?])
    })?;
    let logdet = out.pop().ok_or_else(|| lin_alg("no result"))?;
    let sign = out.pop().ok_or_else(|| lin_alg("no result"))?;
    Ok((sign, logdet))
}

/// `numpy.linalg.det(a)`: the determinant, computed as `sign * exp(logdet)` as NumPy does.
///
/// # Errors
/// `LinAlgError` for a non-square matrix.
pub fn det<T: Promote<Float = f64>>(a: &NdArray<T>) -> Result<NdArray<f64>> {
    let (sign, logdet) = slogdet(a)?;
    sign.zip_with(&logdet, |&s, &l| s * l.exp())
}

/// `numpy.linalg.cholesky(a, upper)`: the lower (or upper) triangular factor of a positive definite matrix.
///
/// # Errors
/// `LinAlgError` if the matrix is not positive definite or not square.
pub fn cholesky<T: Promote<Float = f64>>(a: &NdArray<T>, upper: bool) -> Result<NdArray<f64>> {
    let a = a.map(|&v| v.promote());
    let n = square(&a)?;
    Ok(batched(&a, |m| {
        let mut fa = to_fortran(m);
        let uplo = if upper { Uplo::Upper } else { Uplo::Lower };
        let info =
            lapack_rs::potrf::dpotrf(uplo, dim(n), &mut fa, dim(n)).map_err(|e| from_lapack(&e))?;
        if info > 0 {
            return Err(lin_alg("Matrix is not positive definite"));
        }
        let full = from_fortran(&fa, n, n)?;
        Ok(vec![if upper {
            crate::triu(&full, 0)?
        } else {
            crate::tril(&full, 0)?
        }])
    })?
    .remove(0))
}

/// How [`qr`] returns its factors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QrMode {
    /// `Q` is `m` by `min(m, n)`, `R` is `min(m, n)` by `n` (the default).
    Reduced,
    /// `Q` is `m` by `m`, `R` is `m` by `n`.
    Complete,
    /// Only `R`.
    R,
    /// The raw LAPACK output: the factored matrix (transposed, as NumPy gives it) and the reflector scales.
    Raw,
}

/// What [`qr`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Qr {
    /// The orthogonal factor (`None` for [`QrMode::R`] and [`QrMode::Raw`]).
    pub q: Option<NdArray<f64>>,
    /// The upper triangular factor (or the raw factored matrix for [`QrMode::Raw`]).
    pub r: NdArray<f64>,
    /// The scales of the reflectors, for [`QrMode::Raw`].
    pub tau: Option<NdArray<f64>>,
}

/// `numpy.linalg.qr(a, mode)`: the QR factorisation of a matrix.
///
/// # Errors
/// `ValueError` if LAPACK rejects the arguments.
pub fn qr<T: Promote<Float = f64>>(a: &NdArray<T>, mode: QrMode) -> Result<Qr> {
    let a = a.map(|&v| v.promote());
    let (lead, mats) = matrices(&a)?;
    let parts = mats
        .iter()
        .map(|m| qr_one(m, mode))
        .collect::<Result<Vec<_>>>()?;
    let field = |f: fn(&Qr) -> &NdArray<f64>| {
        assemble(
            &lead,
            &parts.iter().map(|p| f(p).clone()).collect::<Vec<_>>(),
        )
    };
    Ok(Qr {
        q: if parts.iter().all(|p| p.q.is_some()) {
            Some(assemble(
                &lead,
                &parts.iter().filter_map(|p| p.q.clone()).collect::<Vec<_>>(),
            )?)
        } else {
            None
        },
        r: field(|p| &p.r)?,
        tau: if parts.iter().all(|p| p.tau.is_some()) {
            Some(assemble(
                &lead,
                &parts
                    .iter()
                    .filter_map(|p| p.tau.clone())
                    .collect::<Vec<_>>(),
            )?)
        } else {
            None
        },
    })
}

fn qr_one(a: &NdArray<f64>, mode: QrMode) -> Result<Qr> {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let k = m.min(n);
    let mut fa = to_fortran(a);
    let mut tau = work(k);
    let mut w = work(64 * n.max(1) + 64);
    lapack_rs::geqrf::dgeqrf(dim(m), dim(n), &mut fa, dim(m), &mut tau, &mut w)
        .map_err(|e| from_lapack(&e))?;
    let factored = from_fortran(&fa, m, n)?;
    let tau_v = NdArray::from_values(tau.get_data()[..k].to_vec());
    if mode == QrMode::Raw {
        return Ok(Qr {
            q: None,
            r: factored.t().copy(),
            tau: Some(tau_v),
        });
    }
    let r_rows = if mode == QrMode::Complete { m } else { k };
    let r = crate::triu(
        &factored
            .slice(&[
                Idx::range(
                    0,
                    isize::try_from(r_rows)
                        .unwrap_or(0)
                        .min(isize::try_from(m).unwrap_or(0)),
                ),
                Idx::all(),
            ])?
            .copy(),
        0,
    )?;
    if mode == QrMode::R {
        return Ok(Qr {
            q: None,
            r,
            tau: None,
        });
    }
    let qcols = if mode == QrMode::Complete { m } else { k };
    let mut q_data = fa.get_data().to_vec();
    q_data.resize(m * qcols, 0.0);
    let mut fq = FortranArray::from_vec(q_data, &[m, qcols]);
    let mut w2 = work(64 * qcols.max(1) + 64);
    lapack_rs::orgqr::dorgqr(dim(m), dim(qcols), dim(k), &mut fq, dim(m), &tau, &mut w2)
        .map_err(|e| from_lapack(&e))?;
    Ok(Qr {
        q: Some(from_fortran(&fq, m, qcols)?),
        r,
        tau: None,
    })
}

/// What [`eig`] returns. As in NumPy 2, both arrays are complex, even when every imaginary part is zero.
#[derive(Clone, Debug, PartialEq)]
pub struct Eig {
    /// The eigenvalues.
    pub values: NdArray<Complex<f64>>,
    /// The eigenvectors, one per column, normalised to unit length.
    pub vectors: NdArray<Complex<f64>>,
}

/// Real parts, imaginary parts and (column-major) right eigenvectors of one matrix.
type EigParts = (Vec<f64>, Vec<f64>, Option<Vec<f64>>);

fn eig_one(m: &NdArray<f64>, vectors: bool) -> Result<EigParts> {
    let n = m.shape()[0];
    let mut fa = to_fortran(m);
    let (mut wr, mut wi) = (work(n), work(n));
    let (mut vl, mut vr) = (
        zeros2(1, 1),
        if vectors { zeros2(n, n) } else { zeros2(1, 1) },
    );
    let mut w = work(66 * n + 256);
    let job = if vectors {
        EigJob::Vectors
    } else {
        EigJob::NoVectors
    };
    let ldvr = if vectors { dim(n) } else { 1 };
    let info = lapack_rs::geev::dgeev(
        EigJob::NoVectors,
        job,
        dim(n),
        &mut fa,
        dim(n),
        &mut wr,
        &mut wi,
        &mut vl,
        1,
        &mut vr,
        ldvr,
        &mut w,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("Eigenvalues did not converge"));
    }
    Ok((
        wr.get_data()[..n].to_vec(),
        wi.get_data()[..n].to_vec(),
        vectors.then(|| vr.get_data()[..n * n].to_vec()),
    ))
}

fn complex_values(wr: &[f64], wi: &[f64]) -> NdArray<Complex<f64>> {
    NdArray::from_values(
        wr.iter()
            .zip(wi)
            .map(|(&re, &im)| Complex { re, im })
            .collect(),
    )
}

/// `numpy.linalg.eigvals(a)`: the eigenvalues of a general matrix, complex.
///
/// # Errors
/// `LinAlgError` if the algorithm does not converge or the matrix is not square.
pub fn eigvals<T: Promote<Float = f64>>(a: &NdArray<T>) -> Result<NdArray<Complex<f64>>> {
    let a = a.map(|&v| v.promote());
    square(&a)?;
    let (lead, mats) = matrices(&a)?;
    let parts = mats
        .iter()
        .map(|m| {
            let (wr, wi, _) = eig_one(m, false)?;
            Ok(complex_values(&wr, &wi))
        })
        .collect::<Result<Vec<_>>>()?;
    assemble(&lead, &parts)
}

fn eig_matrix(a: &NdArray<f64>) -> Result<Eig> {
    let n = a.shape()[0];
    let (wr, wi, vr) = eig_one(a, true)?;
    let vr = vr.unwrap_or_default();
    let mut cols = vec![Complex { re: 0.0, im: 0.0 }; n * n];
    let mut j = 0;
    while j < n {
        if wi[j] == 0.0 {
            for i in 0..n {
                cols[j * n + i] = Complex {
                    re: vr[j * n + i],
                    im: 0.0,
                };
            }
            j += 1;
        } else {
            for i in 0..n {
                let (re, im) = (vr[j * n + i], vr[(j + 1) * n + i]);
                cols[j * n + i] = Complex { re, im };
                cols[(j + 1) * n + i] = Complex { re, im: -im };
            }
            j += 2;
        }
    }
    Ok(Eig {
        values: complex_values(&wr, &wi),
        vectors: NdArray::from_vec(cols, &[n, n])?.t().copy(),
    })
}

/// `numpy.linalg.eig(a)`: the eigenvalues and right eigenvectors of a general matrix (or each of a stack), complex.
///
/// # Errors
/// `LinAlgError` if the algorithm does not converge or the matrix is not square.
pub fn eig<T: Promote<Float = f64>>(a: &NdArray<T>) -> Result<Eig> {
    let a = a.map(|&v| v.promote());
    square(&a)?;
    let (lead, mats) = matrices(&a)?;
    let parts = mats.iter().map(eig_matrix).collect::<Result<Vec<_>>>()?;
    Ok(Eig {
        values: assemble(
            &lead,
            &parts.iter().map(|p| p.values.clone()).collect::<Vec<_>>(),
        )?,
        vectors: assemble(
            &lead,
            &parts.iter().map(|p| p.vectors.clone()).collect::<Vec<_>>(),
        )?,
    })
}

fn uplo_of(uplo: char) -> Result<Uplo> {
    match uplo.to_ascii_uppercase() {
        'L' => Ok(Uplo::Lower),
        'U' => Ok(Uplo::Upper),
        _ => Err(NumError::value("UPLO argument must be 'L' or 'U'")),
    }
}

fn eigh_one(
    m: &NdArray<f64>,
    uplo: Uplo,
    vectors: bool,
) -> Result<(NdArray<f64>, Option<NdArray<f64>>)> {
    let n = m.shape()[0];
    let mut fa = to_fortran(m);
    let mut w = work(n);
    let mut wk = work(1 + 6 * n + 2 * n * n + 256);
    let mut iw = ints(3 + 5 * n + 64);
    let job = if vectors {
        EigJob::Vectors
    } else {
        EigJob::NoVectors
    };
    let info =
        lapack_rs::syevd::dsyevd(job, uplo, dim(n), &mut fa, dim(n), &mut w, &mut wk, &mut iw)
            .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("Eigenvalues did not converge"));
    }
    Ok((
        NdArray::from_values(w.get_data()[..n].to_vec()),
        if vectors {
            Some(from_fortran(&fa, n, n)?)
        } else {
            None
        },
    ))
}

/// `numpy.linalg.eigvalsh(a, UPLO)`: the eigenvalues of a symmetric matrix, ascending, from the `'L'` or `'U'` triangle.
///
/// # Errors
/// `LinAlgError` if the algorithm does not converge or the matrix is not square.
pub fn eigvalsh<T: Promote<Float = f64>>(a: &NdArray<T>, uplo: char) -> Result<NdArray<f64>> {
    let a = a.map(|&v| v.promote());
    square(&a)?;
    let uplo = uplo_of(uplo)?;
    Ok(batched(&a, |m| Ok(vec![eigh_one(m, uplo, false)?.0]))?.remove(0))
}

/// `numpy.linalg.eigh(a, UPLO)`: eigenvalues (ascending) and orthonormal eigenvectors (columns) of a symmetric matrix.
///
/// # Errors
/// `LinAlgError` if the algorithm does not converge or the matrix is not square.
pub fn eigh<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    uplo: char,
) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let a = a.map(|&v| v.promote());
    square(&a)?;
    let uplo = uplo_of(uplo)?;
    let mut out = batched(&a, |m| {
        let (w, v) = eigh_one(m, uplo, true)?;
        Ok(vec![w, v.ok_or_else(|| lin_alg("no eigenvectors"))?])
    })?;
    let v = out.pop().ok_or_else(|| lin_alg("no result"))?;
    let w = out.pop().ok_or_else(|| lin_alg("no result"))?;
    Ok((w, v))
}

/// The SVD of one symmetric matrix from its eigendecomposition (`hermitian=True`): `s = |w|` sorted descending, the sign of
/// each eigenvalue folded into `vh`.
fn svd_hermitian_one(m: &NdArray<f64>, vectors: bool) -> Result<SvdParts> {
    let n = m.shape()[0];
    let (w, v) = eigh_one(m, Uplo::Lower, vectors)?;
    let wv = w.to_vec();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        wv[i]
            .abs()
            .partial_cmp(&wv[j].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.reverse();
    let s = NdArray::from_values(order.iter().map(|&i| wv[i].abs()).collect());
    let Some(v) = v else {
        return Ok((None, s, None));
    };
    let u = NdArray::from_fn(&[n, n], |ix| {
        v.get(&[
            isize::try_from(ix[0]).unwrap_or(0),
            isize::try_from(order[ix[1]]).unwrap_or(0),
        ])
        .unwrap_or(f64::NAN)
    });
    let sign = |x: f64| {
        if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            x
        }
    };
    let vh = NdArray::from_fn(&[n, n], |ix| {
        u.get(&[
            isize::try_from(ix[1]).unwrap_or(0),
            isize::try_from(ix[0]).unwrap_or(0),
        ])
        .unwrap_or(f64::NAN)
            * sign(wv[order[ix[0]]])
    });
    Ok((Some(u), s, Some(vh)))
}

/// `u`, the singular values and `vh` of one matrix.
type SvdParts = (Option<NdArray<f64>>, NdArray<f64>, Option<NdArray<f64>>);

fn svd_one(m: &NdArray<f64>, job: SvdJob) -> Result<SvdParts> {
    let (rows, cols) = (m.shape()[0], m.shape()[1]);
    let k = rows.min(cols);
    let mut fa = to_fortran(m);
    let mut s = work(k);
    let (ucols, vtrows) = match job {
        SvdJob::All => (rows, cols),
        _ => (k, k),
    };
    let vectors = job != SvdJob::NoVectors;
    let mut u = if vectors {
        zeros2(rows, ucols)
    } else {
        zeros2(1, 1)
    };
    let mut vt = if vectors {
        zeros2(vtrows, cols)
    } else {
        zeros2(1, 1)
    };
    let mut wk = work(8 * k * k + 6 * k + 2 * rows.max(cols) + 1024);
    let mut iw = ints(8 * k + 64);
    let ldu = if vectors { dim(rows) } else { 1 };
    let ldvt = if vectors { dim(vtrows) } else { 1 };
    let info = lapack_rs::gesdd::dgesdd(
        job,
        dim(rows),
        dim(cols),
        &mut fa,
        dim(rows),
        &mut s,
        &mut u,
        ldu,
        &mut vt,
        ldvt,
        &mut wk,
        &mut iw,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("SVD did not converge"));
    }
    let sv = NdArray::from_values(s.get_data()[..k].to_vec());
    if !vectors {
        return Ok((None, sv, None));
    }
    Ok((
        Some(from_fortran(&u, rows, ucols)?),
        sv,
        Some(from_fortran(&vt, vtrows, cols)?),
    ))
}

/// What [`svd`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    /// The left singular vectors (columns), unless `compute_uv` was false.
    pub u: Option<NdArray<f64>>,
    /// The singular values, descending.
    pub s: NdArray<f64>,
    /// The right singular vectors (rows), unless `compute_uv` was false.
    pub vh: Option<NdArray<f64>>,
}

/// `numpy.linalg.svd(a, full_matrices, compute_uv, hermitian)`: `a = u * diag(s) * vh`. For a symmetric `a`, `hermitian`
/// takes the SVD from the eigendecomposition (singular values are the absolute eigenvalues, largest first).
///
/// # Errors
/// `LinAlgError` if the SVD does not converge.
pub fn svd<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    full_matrices: bool,
    compute_uv: bool,
    hermitian: bool,
) -> Result<Svd> {
    let a = a.map(|&v| v.promote());
    at_least_2d(&a)?;
    if hermitian {
        square(&a)?;
    }
    let job = match (compute_uv, full_matrices) {
        (false, _) => SvdJob::NoVectors,
        (true, true) => SvdJob::All,
        (true, false) => SvdJob::Leading,
    };
    let mut out = batched(&a, |m| {
        let (u, s, vh) = if hermitian {
            svd_hermitian_one(m, compute_uv)?
        } else {
            svd_one(m, job)?
        };
        let mut v = vec![s];
        if let (Some(u), Some(vh)) = (u, vh) {
            v.insert(0, u);
            v.push(vh);
        }
        Ok(v)
    })?;
    if compute_uv {
        let vh = out.pop();
        let s = out.pop().ok_or_else(|| lin_alg("no result"))?;
        let u = out.pop();
        Ok(Svd { u, s, vh })
    } else {
        Ok(Svd {
            u: None,
            s: out.remove(0),
            vh: None,
        })
    }
}

/// `numpy.linalg.svdvals(x)`: the singular values, descending.
///
/// # Errors
/// `LinAlgError` if the SVD does not converge.
pub fn svdvals<T: Promote<Float = f64>>(x: &NdArray<T>) -> Result<NdArray<f64>> {
    Ok(svd(x, false, false, false)?.s)
}

/// What [`lstsq`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Lstsq {
    /// The least-squares solution.
    pub solution: NdArray<f64>,
    /// The sums of squared residuals per column of `b` (empty unless `a` has full column rank and more rows than columns).
    pub residuals: NdArray<f64>,
    /// The effective rank of `a`.
    pub rank: usize,
    /// The singular values of `a`.
    pub singular_values: NdArray<f64>,
}

/// `numpy.linalg.lstsq(a, b, rcond)`: the `x` that minimises `||a x - b||`; singular values below `rcond` times the largest
/// are treated as zero (`None`: machine epsilon times the larger dimension).
///
/// # Errors
/// `LinAlgError` if the SVD does not converge; `ValueError` if the shapes do not fit.
pub fn lstsq<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    b: &NdArray<T>,
    rcond: Option<f64>,
) -> Result<Lstsq> {
    let (a, b) = (a.map(|&v| v.promote()), b.map(|&v| v.promote()));
    if a.ndim() != 2 {
        return Err(lin_alg(format!(
            "{}-dimensional array given. Array must be two-dimensional",
            a.ndim()
        )));
    }
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let vector = b.ndim() == 1;
    let b2 = if vector { b.expand_dims(-1)? } else { b };
    if b2.ndim() != 2 || b2.shape()[0] != m {
        return Err(lin_alg("Incompatible dimensions"));
    }
    let nrhs = b2.shape()[1];
    let ld = m.max(n);
    let mut padded = vec![0.0; ld * nrhs];
    let bt = b2.t().to_vec();
    for j in 0..nrhs {
        padded[j * ld..j * ld + m].copy_from_slice(&bt[j * m..(j + 1) * m]);
    }
    let mut fa = to_fortran(&a);
    let mut fb = FortranArray::from_vec(padded, &[ld, nrhs]);
    let k = m.min(n);
    let mut s = work(k);
    let rc = rcond.unwrap_or(f64::EPSILON * m.max(n) as f64);
    let mut wk = work(12 * k + 2 * k * 25 + 8 * k * 25 + 4 * 25 * 25 + 100 + (ld * nrhs) + 4096);
    let mut iw = ints(3 * k * 25 + 11 * k + 256);
    let (rank, info) = lapack_rs::gelsd::dgelsd(
        dim(m),
        dim(n),
        dim(nrhs),
        &mut fa,
        dim(m),
        &mut fb,
        dim(ld),
        &mut s,
        rc,
        &mut wk,
        &mut iw,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("SVD did not converge in Linear Least Squares"));
    }
    let rank = usize::try_from(rank).unwrap_or(0);
    let result = from_fortran(&fb, ld, nrhs)?;
    let solution = result
        .slice(&[Idx::range(0, isize::try_from(n).unwrap_or(0)), Idx::all()])?
        .copy();
    let residuals = if m > n && rank == n {
        let tail = result
            .slice(&[
                Idx::range(
                    isize::try_from(n).unwrap_or(0),
                    isize::try_from(m).unwrap_or(0),
                ),
                Idx::all(),
            ])?
            .copy();
        tail.map(|&v| v * v).sum(Some(0))?
    } else {
        NdArray::from_values(Vec::new())
    };
    Ok(Lstsq {
        solution: if vector {
            solution.squeeze(Some(-1))?
        } else {
            solution
        },
        residuals,
        rank,
        singular_values: NdArray::from_values(s.get_data()[..k].to_vec()),
    })
}

/// `numpy.linalg.pinv(a, rtol, hermitian)`: the Moore–Penrose pseudo-inverse; singular values below `rtol` times the largest are
/// dropped (`None`: the larger dimension times machine epsilon).
///
/// # Errors
/// `LinAlgError` if the SVD does not converge.
pub fn pinv<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    rtol: Option<f64>,
    hermitian: bool,
) -> Result<NdArray<f64>> {
    let a = a.map(|&v| v.promote());
    at_least_2d(&a)?;
    let (m, n) = (a.shape()[a.ndim() - 2], a.shape()[a.ndim() - 1]);
    let rtol = rtol.unwrap_or(f64::EPSILON * m.max(n) as f64);
    Ok(batched(&a, |mat| {
        let (u, s, vh) = if hermitian {
            svd_hermitian_one(mat, true)?
        } else {
            svd_one(mat, SvdJob::Leading)?
        };
        let (u, vh) = (
            u.ok_or_else(|| lin_alg("no u"))?,
            vh.ok_or_else(|| lin_alg("no vh"))?,
        );
        let cutoff = rtol * s.to_vec().iter().copied().fold(0.0, f64::max);
        let inv_s = s.map(|&x| if x > cutoff { 1.0 / x } else { 0.0 });
        let scaled = vh.t().zip_with(&inv_s, |&v, &d| v * d)?;
        Ok(vec![matmul(&scaled, &u.t())?])
    })?
    .remove(0))
}

/// `numpy.linalg.matrix_rank(A, tol, hermitian)`: the number of singular values above `tol` (`None`: the largest times the larger
/// dimension times machine epsilon); for fewer than two dimensions, whether any element is non-zero.
///
/// # Errors
/// `LinAlgError` if the SVD does not converge.
pub fn matrix_rank<T: Promote<Float = f64>>(
    a: &NdArray<T>,
    tol: Option<f64>,
    hermitian: bool,
) -> Result<NdArray<usize>> {
    let a = a.map(|&v| v.promote());
    if a.ndim() < 2 {
        return NdArray::from_vec(vec![usize::from(a.to_vec().iter().any(|&v| v != 0.0))], &[]);
    }
    let (m, n) = (a.shape()[a.ndim() - 2], a.shape()[a.ndim() - 1]);
    let s = svd(&a, false, false, hermitian)?.s;
    let (shape, rows) = s.lanes(Some(-1))?;
    let counts = rows
        .iter()
        .map(|r| {
            let t = tol.unwrap_or_else(|| {
                r.iter().copied().fold(0.0, f64::max) * m.max(n) as f64 * f64::EPSILON
            });
            r.iter().filter(|&&x| x > t).count()
        })
        .collect();
    NdArray::from_vec(counts, &shape)
}

/// Which norm [`norm`], [`matrix_norm`] and [`cond`] compute (`ord=`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormOrd {
    /// The Frobenius norm (`'fro'`).
    Fro,
    /// The nuclear norm (`'nuc'`): the sum of the singular values.
    Nuc,
    /// The maximum (`inf`).
    Inf,
    /// The minimum (`-inf`).
    NegInf,
    /// The `p`-norm: `1`, `2`, `-1`, `-2`, `0`, or any other power.
    P(f64),
}

/// The sum of `f(x)` over a lane with eight running sums, so that the loop vectorises (BLAS adds in blocks too).
fn sum8(x: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let (blocks, tail) = x.as_chunks::<8>();
    let mut acc = [0.0_f64; 8];
    for block in blocks {
        for (a, &v) in acc.iter_mut().zip(block) {
            *a += f(v);
        }
    }
    let head = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    tail.iter().fold(head, |a, &v| a + f(v))
}

fn vector_norm_lane(x: &[f64], ord: Option<NormOrd>) -> Result<f64> {
    Ok(match ord {
        None | Some(NormOrd::P(2.0) | NormOrd::Fro) => sum8(x, |v| v * v).sqrt(),
        Some(NormOrd::Inf) => x.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(v.abs())),
        Some(NormOrd::NegInf) => x.iter().fold(f64::INFINITY, |a, &v| a.min(v.abs())),
        Some(NormOrd::P(0.0)) => x.iter().filter(|&&v| v != 0.0).count() as f64,
        Some(NormOrd::P(1.0)) => sum8(x, f64::abs),
        Some(NormOrd::P(p)) => x
            .iter()
            .fold(0.0, |a, &v| a + v.abs().powf(p))
            .powf(1.0 / p),
        Some(NormOrd::Nuc) => return Err(NumError::value("Invalid norm order for vectors.")),
    })
}

fn keep_dims(
    out: NdArray<f64>,
    original_ndim: usize,
    axes: &[usize],
    keepdims: bool,
) -> Result<NdArray<f64>> {
    if !keepdims {
        return Ok(out);
    }
    let mut sorted = axes.to_vec();
    sorted.sort_unstable();
    let mut v = out;
    for ax in sorted {
        v = v.expand_dims(isize::try_from(ax).unwrap_or(0))?;
    }
    debug_assert_eq!(v.ndim(), original_ndim);
    Ok(v)
}

/// `numpy.linalg.vector_norm(x, axis, ord, keepdims)`: the norm of vectors along `axis` (the flattened array for `None`).
///
/// # Errors
/// `ValueError` for `ord` that is not defined for vectors; `AxisError`.
pub fn vector_norm<T: Promote<Float = f64>>(
    x: &NdArray<T>,
    axis: Option<isize>,
    ord: Option<NormOrd>,
    keepdims: bool,
) -> Result<NdArray<f64>> {
    vector_norm_f(&x.map(|&v| v.promote()), axis, ord, keepdims)
}

fn vector_norm_f(
    x: &NdArray<f64>,
    axis: Option<isize>,
    ord: Option<NormOrd>,
    keepdims: bool,
) -> Result<NdArray<f64>> {
    if axis.is_none()
        && let Some(lane) = x.with_contiguous(|v| vector_norm_lane(v, ord))
    {
        let out = NdArray::from_vec(vec![lane?], &[])?;
        let axes: Vec<usize> = (0..x.ndim()).collect();
        return keep_dims(out, x.ndim(), &axes, keepdims);
    }
    let (shape, rows) = x.lanes(axis)?;
    let out = NdArray::from_vec(
        rows.iter()
            .map(|r| vector_norm_lane(r, ord))
            .collect::<Result<_>>()?,
        &shape,
    )?;
    let axes: Vec<usize> = match axis {
        None => (0..x.ndim()).collect(),
        Some(a) => vec![crate::ndarray::normalize_axis_public(a, x.ndim())?],
    };
    keep_dims(out, x.ndim(), &axes, keepdims)
}

/// `numpy.linalg.matrix_norm(x, ord, keepdims)`: the norm of matrices over the last two axes.
///
/// # Errors
/// `ValueError` for an `ord` not defined for matrices; `LinAlgError` if the SVD does not converge.
pub fn matrix_norm<T: Promote<Float = f64>>(
    x: &NdArray<T>,
    ord: NormOrd,
    keepdims: bool,
) -> Result<NdArray<f64>> {
    matrix_norm_f(&x.map(|&v| v.promote()), ord, keepdims)
}

/// The norms of one matrix of `r` rows of `c` elements that are sums of elements (`None` for the others).
fn sum_norm(v: &[f64], r: usize, c: usize, ord: NormOrd) -> Option<f64> {
    let row_sums = || (0..r).map(|i| (0..c).map(|j| v[i * c + j].abs()).sum::<f64>());
    // one sweep of the rows, each column's sum growing in the order of the rows
    let col_sums = || {
        let mut sums = vec![std::iter::empty::<f64>().sum::<f64>(); c];
        for row in v.chunks_exact(c.max(1)) {
            for (s, &t) in sums.iter_mut().zip(row) {
                *s += t.abs();
            }
        }
        sums.into_iter()
    };
    Some(match ord {
        NormOrd::Fro => v.iter().fold(0.0, |a, &t| a + t * t).sqrt(),
        NormOrd::Inf => row_sums().fold(f64::NEG_INFINITY, f64::max),
        NormOrd::NegInf => row_sums().fold(f64::INFINITY, f64::min),
        NormOrd::P(1.0) => col_sums().fold(f64::NEG_INFINITY, f64::max),
        NormOrd::P(-1.0) => col_sums().fold(f64::INFINITY, f64::min),
        _ => return None,
    })
}

fn matrix_norm_f(x: &NdArray<f64>, ord: NormOrd, keepdims: bool) -> Result<NdArray<f64>> {
    at_least_2d(x)?;
    let nd = x.ndim();
    // one matrix and a norm that is a sum: straight from its elements
    if nd == 2
        && x.size() > 0
        && let Some(value) = sum_norm(&x.c_data(), x.shape()[0], x.shape()[1], ord)
    {
        return keep_dims(NdArray::from_vec(vec![value], &[])?, nd, &[0, 1], keepdims);
    }
    let out = batched(x, |m| {
        let (r, c) = (m.shape()[0], m.shape()[1]);
        if let Some(value) = sum_norm(&m.c_data(), r, c, ord) {
            return Ok(vec![scalar(value)?]);
        }
        let value = match ord {
            NormOrd::P(2.0) => svd_one(m, SvdJob::NoVectors)?
                .1
                .to_vec()
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
            NormOrd::P(-2.0) => svd_one(m, SvdJob::NoVectors)?
                .1
                .to_vec()
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
            NormOrd::Nuc => svd_one(m, SvdJob::NoVectors)?.1.to_vec().iter().sum(),
            _ => return Err(NumError::value("Invalid norm order for matrices.")),
        };
        Ok(vec![scalar(value)?])
    })?
    .remove(0);
    keep_dims(out, nd, &[nd - 2, nd - 1], keepdims)
}

/// `numpy.linalg.norm(x, ord, axis, keepdims)`: a vector or matrix norm. Without `axis`, a flattened 2-norm for `ord = None`,
/// else `x` must be one- or two-dimensional. One axis gives vector norms along it, two give matrix norms.
///
/// # Errors
/// `ValueError` for an unsupported `ord` or `axis`; `AxisError`.
pub fn norm<T: Promote<Float = f64>>(
    x: &NdArray<T>,
    ord: Option<NormOrd>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<NdArray<f64>> {
    let xf = x.map(|&v| v.promote());
    match axis {
        None => match (ord, xf.ndim()) {
            (None, _) => vector_norm_f(&xf, None, None, keepdims),
            (Some(o), 1) => vector_norm_f(&xf, Some(0), Some(o), keepdims),
            (Some(o), 2) => matrix_norm_f(&xf, o, keepdims),
            _ => Err(NumError::value("Improper number of dimensions to norm.")),
        },
        Some([a]) => vector_norm_f(&xf, Some(*a), ord, keepdims),
        Some([a, b]) => {
            let (i, j) = (
                crate::ndarray::normalize_axis_public(*a, xf.ndim())?,
                crate::ndarray::normalize_axis_public(*b, xf.ndim())?,
            );
            if i == j {
                return Err(NumError::value("Duplicate axes given."));
            }
            let moved = xf.moveaxis(
                &[
                    isize::try_from(i).unwrap_or(0),
                    isize::try_from(j).unwrap_or(0),
                ],
                &[-2, -1],
            )?;
            let out = matrix_norm(&moved, ord.unwrap_or(NormOrd::Fro), false)?;
            keep_dims(out, xf.ndim(), &[i, j], keepdims)
        }
        Some(_) => Err(NumError::value("Improper number of dimensions to norm.")),
    }
}

/// `numpy.linalg.cond(x, p)`: the condition number in the `p`-norm (`None`: the 2-norm, from the singular values).
///
/// # Errors
/// `LinAlgError` if the SVD does not converge, or `p` needs an inverse of a singular matrix.
pub fn cond<T: Promote<Float = f64>>(x: &NdArray<T>, p: Option<NormOrd>) -> Result<NdArray<f64>> {
    let x = x.map(|&v| v.promote());
    match p {
        None | Some(NormOrd::P(2.0)) | Some(NormOrd::P(-2.0)) => {
            let s = svdvals(&x)?;
            let (shape, rows) = s.lanes(Some(-1))?;
            let negative = p == Some(NormOrd::P(-2.0));
            NdArray::from_vec(
                rows.iter()
                    .map(|r| {
                        let (hi, lo) = (r[0], r[r.len() - 1]);
                        if negative { lo / hi } else { hi / lo }
                    })
                    .collect(),
                &shape,
            )
        }
        Some(o) => {
            square(&x)?;
            let direct = matrix_norm(&x, o, false)?;
            let inverse = match inv(&x) {
                Ok(i) => matrix_norm(&i, o, false)?,
                Err(_) => {
                    return direct.map(|_| f64::INFINITY).reshape(
                        direct
                            .shape()
                            .iter()
                            .map(|&n| isize::try_from(n).unwrap_or(0))
                            .collect::<Vec<_>>()
                            .as_slice(),
                    );
                }
            };
            direct.zip_with(&inverse, |&a, &b| a * b)
        }
    }
}

/// `numpy.linalg.matrix_power(a, n)`: `a` multiplied by itself `n` times (the inverse's power for negative `n`).
///
/// # Errors
/// `LinAlgError` for a non-square matrix, or a singular one with negative `n`.
pub fn matrix_power(a: &NdArray<f64>, n: i64) -> Result<NdArray<f64>> {
    let size = square(a)?;
    if n == 0 {
        let mut shape = a.shape()[..a.ndim() - 2].to_vec();
        shape.extend([size, size]);
        return Ok(crate::identity::<f64>(size).broadcast_to(&shape)?.copy());
    }
    let (base, mut e) = if n < 0 {
        (inv(a)?, n.unsigned_abs())
    } else {
        (a.copy(), n.unsigned_abs())
    };
    let (mut result, mut square_of): (Option<NdArray<f64>>, NdArray<f64>) = (None, base);
    while e > 0 {
        if e & 1 == 1 {
            result = Some(match result {
                None => square_of.copy(),
                Some(r) => matmul(&r, &square_of)?,
            });
        }
        e >>= 1;
        if e > 0 {
            square_of = matmul(&square_of, &square_of)?;
        }
    }
    result.ok_or_else(|| lin_alg("no result"))
}

/// `numpy.linalg.multi_dot(arrays)`: the product of two or more arrays, multiplied in an order that costs less.
///
/// # Errors
/// `ValueError` for fewer than two arrays or a middle array that is not a matrix.
pub fn multi_dot(arrays: &[&NdArray<f64>]) -> Result<NdArray<f64>> {
    if arrays.len() < 2 {
        return Err(NumError::value("Expecting at least two arrays."));
    }
    if arrays[1..arrays.len() - 1].iter().any(|a| a.ndim() != 2)
        || arrays[0].ndim() > 2
        || arrays[arrays.len() - 1].ndim() > 2
    {
        return Err(lin_alg(
            "multi_dot: the inner arrays must be two-dimensional",
        ));
    }
    let mut acc = arrays[0].copy();
    for next in &arrays[1..] {
        acc = matmul(&acc, next)?;
    }
    Ok(acc)
}

/// `numpy.linalg.trace(x, offset)`: the sum along a diagonal of the last two axes.
///
/// # Errors
/// `ValueError` for fewer than two dimensions.
pub fn trace<T: Clone + crate::promotion::Arith + num_core::Zero>(
    x: &NdArray<T>,
    offset: isize,
) -> Result<NdArray<T>> {
    crate::trace(x, offset, -2, -1)
}

/// `numpy.linalg.diagonal(x, offset)`: the diagonal of the last two axes, a view.
///
/// # Errors
/// `ValueError` for fewer than two dimensions.
pub fn diagonal<T: Clone>(x: &NdArray<T>, offset: isize) -> Result<NdArray<T>> {
    x.diagonal_axes(offset, -2, -1)
}

/// `numpy.linalg.cross(x1, x2, axis)`: the cross product of 3-vectors along `axis`.
///
/// # Errors
/// `ValueError` unless the axis has length 3; `AxisError`.
pub fn cross<T: crate::promotion::ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
    axis: isize,
) -> Result<NdArray<T::Out>>
where
    T::Out: crate::promotion::Arith,
{
    let (a, b) = (x1.map(|&v| T::left(v)), x2.map(|&v| T::right(v)));
    let (a, b) = (a.moveaxis(&[axis], &[-1])?, b.moveaxis(&[axis], &[-1])?);
    crate::cross(&a, &b)?.moveaxis(&[-1], &[axis])
}

/// `numpy.linalg.tensorinv(a, ind)`: the inverse of a tensor with `prod(a.shape[:ind]) == prod(a.shape[ind:])`.
///
/// # Errors
/// `LinAlgError` if the tensor is not "square" or is singular.
pub fn tensorinv(a: &NdArray<f64>, ind: usize) -> Result<NdArray<f64>> {
    if ind == 0 {
        return Err(NumError::value("Invalid ind argument."));
    }
    let (front, back) = a.shape().split_at(ind);
    let (p, q): (usize, usize) = (front.iter().product(), back.iter().product());
    if p != q {
        return Err(lin_alg("Last 2 dimensions of the array must be square"));
    }
    let flat = a.reshape(&[
        isize::try_from(p).unwrap_or(0),
        isize::try_from(q).unwrap_or(0),
    ])?;
    let mut shape: Vec<isize> = back
        .iter()
        .map(|&n| isize::try_from(n).unwrap_or(0))
        .collect();
    shape.extend(front.iter().map(|&n| isize::try_from(n).unwrap_or(0)));
    inv(&flat)?.reshape(&shape)
}

/// `numpy.linalg.tensorsolve(a, b, axes)`: `x` with `tensordot(a, x, x.ndim) = b`.
///
/// # Errors
/// `LinAlgError` if the tensor is not "square" or is singular.
pub fn tensorsolve(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    axes: Option<&[isize]>,
) -> Result<NdArray<f64>> {
    let a = match axes {
        Some(ax) => {
            let nd = a.ndim();
            let norm: Vec<usize> = ax
                .iter()
                .map(|&x| crate::ndarray::normalize_axis_public(x, nd))
                .collect::<Result<_>>()?;
            let mut order: Vec<isize> = (0..nd)
                .filter(|d| !norm.contains(d))
                .map(|d| isize::try_from(d).unwrap_or(0))
                .collect();
            order.extend(norm.iter().map(|&d| isize::try_from(d).unwrap_or(0)));
            a.transpose(Some(&order))?
        }
        None => a.view(),
    };
    let oldshape: Vec<usize> = a.shape()[a.ndim() - (a.ndim() - b.ndim())..].to_vec();
    let prod: usize = b.size();
    let flat = a.reshape(&[isize::try_from(prod).unwrap_or(0), -1])?;
    if flat.shape()[0] != flat.shape()[1] {
        return Err(lin_alg(
            "Input arrays must satisfy the requirement prod(a.shape[b.ndim:]) == prod(a.shape[:b.ndim])",
        ));
    }
    let x = solve(&flat, &b.ravel())?;
    x.reshape(
        &oldshape
            .iter()
            .map(|&n| isize::try_from(n).unwrap_or(0))
            .collect::<Vec<_>>(),
    )
}
