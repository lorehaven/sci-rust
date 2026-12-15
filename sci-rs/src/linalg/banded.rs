//! `scipy.linalg`'s banded and tridiagonal solvers and eigenvalue routines.
//!
//! A banded matrix is stored as SciPy stores it: `ab[u + i - j, j] = a[i, j]` for the matrix with `u` upper and `l` lower
//! diagonals (`ab` has `l + u + 1` rows), and for the symmetric or Hermitian forms only the upper (`ab[u + i - j, j]`) or lower
//! (`ab[i - j, j]`) triangle.

use fortran_array::prelude::*;
use lapack_rs::options::{EigJob, EigOrder, EigRange, Uplo};
use num_rs::ndarray::NdArray;

use super::glue::{
    all_finite, as_matrix, back, dim, dims, finite, from_fortran, from_lapack, ints, lin_alg,
    to_fortran, value_error, work, zeros2,
};
use crate::Result;

fn rhs_for(ab: &NdArray<f64>, b: &NdArray<f64>) -> Result<(NdArray<f64>, bool, usize, usize)> {
    finite(ab)?;
    finite(b)?;
    let (rows, m) = dims(ab)?;
    let (bm, vector) = as_matrix(b)?;
    if m != bm.shape()[0] {
        return Err(value_error("shapes of ab and b are not compatible."));
    }
    Ok((bm, vector, rows, m))
}

/// `dgbsv` for a tridiagonal matrix (`kl = ku = 1`, `ab` the three rows of the band, `m > 1`) and the right-hand sides `rhs`: the
/// operations of `dgbtf2` (partial pivoting, the multipliers scaled by the reciprocal of the pivot) and `dgbtrs` written out for that
/// band, so the result is the one `dgbsv` gives, bit for bit. Returns whether a pivot was exactly zero (the right-hand sides are
/// then left in an unspecified state).
fn tridiagonal_gbsv(ab: &[f64], m: usize, rhs: &mut [Vec<f64>]) -> bool {
    // the LAPACK band storage by column: `f` the fill-in row above the superdiagonal `u`, then the diagonal `d`, the subdiagonal `l`
    let mut f = vec![0.0; m];
    let mut u = ab[..m].to_vec();
    let mut d = ab[m..2 * m].to_vec();
    let mut l = ab[2 * m..3 * m].to_vec();
    let mut swapped = vec![false; m];
    let mut ju = 0usize;
    let mut singular = false;
    // a single right-hand side takes its forward substitution in the same pass as the factorisation
    let (mut first, rest) = match rhs {
        [only] => (Some(only.as_mut_slice()), &mut [][..]),
        many => (None, many),
    };
    for j in 0..m {
        if j + 2 < m {
            f[j + 2] = 0.0;
        }
        let has_sub = j + 1 < m;
        // `idamax`: the first of the largest magnitudes
        let swap = has_sub && l[j].abs() > d[j].abs();
        swapped[j] = swap;
        let pivot = if swap { l[j] } else { d[j] };
        if pivot == 0.0 {
            singular = true;
            continue;
        }
        ju = ju.max((j + 1 + usize::from(swap)).min(m - 1));
        if swap {
            // `dswap` of the row of the pivot with the row of the diagonal, over the columns j..=ju
            std::mem::swap(&mut l[j], &mut d[j]);
            if ju > j {
                std::mem::swap(&mut d[j + 1], &mut u[j + 1]);
            }
            if ju > j + 1 {
                std::mem::swap(&mut u[j + 2], &mut f[j + 2]);
            }
        }
        if has_sub {
            l[j] *= 1.0 / d[j];
            let x = l[j];
            // `dger`: the trailing columns lose the multiple of the pivot row
            if ju > j && u[j + 1] != 0.0 {
                d[j + 1] += x * -u[j + 1];
            }
            if ju > j + 1 && f[j + 2] != 0.0 {
                u[j + 2] += x * -f[j + 2];
            }
            if let Some(b) = first.as_deref_mut() {
                if swap {
                    b.swap(j, j + 1);
                }
                let y = b[j];
                if y != 0.0 {
                    b[j + 1] += x * -y;
                }
            }
        }
    }
    if singular {
        return true;
    }
    // `dgbtrs`: the row interchanges and the multipliers, then the back substitution (`dtbsv`)
    let back_substitute = |x: &mut [f64]| {
        for j in (0..m).rev() {
            if x[j] != 0.0 {
                x[j] /= d[j];
                let t = x[j];
                if j >= 1 {
                    x[j - 1] -= t * u[j];
                }
                if j >= 2 {
                    x[j - 2] -= t * f[j];
                }
            }
        }
    };
    if let Some(b) = first {
        back_substitute(b);
    }
    for x in rest {
        for j in 0..m - 1 {
            if swapped[j] {
                x.swap(j, j + 1);
            }
            let y = x[j];
            if y != 0.0 {
                x[j + 1] += l[j] * -y;
            }
        }
        back_substitute(x);
    }
    false
}

/// [`solve_banded`] for right-hand sides held one column per vector and solved in place, with `ab` the `kl + ku + 1` rows of the
/// band one after the other: the same numbers, without the copies into and out of an [`NdArray`].
pub(crate) fn solve_band_columns(
    kl: usize,
    ku: usize,
    m: usize,
    ab: &[f64],
    cols: &mut [Vec<f64>],
) -> Result<()> {
    if !all_finite(ab) || !cols.iter().all(|c| all_finite(c)) {
        return Err(value_error("array must not contain infs or NaNs"));
    }
    if m == 0 || cols.is_empty() {
        return Ok(());
    }
    if m == 1 {
        for c in cols {
            c[0] /= ab[ku];
        }
        return Ok(());
    }
    let singular = if kl == 1 && ku == 1 {
        tridiagonal_gbsv(ab, m, cols)
    } else if kl <= 32 {
        banded_gbsv(ab, kl, ku, m, cols)
    } else {
        let abm = NdArray::from_vec(ab.to_vec(), &[kl + ku + 1, m])?;
        for c in cols {
            let bm = NdArray::from_values(std::mem::take(c));
            *c = solve_banded((kl, ku), &abm, &bm)?.to_vec();
        }
        return Ok(());
    };
    if singular {
        return Err(lin_alg("singular matrix"));
    }
    Ok(())
}

/// `dgbsv` for a general band (`kl` lower and `ku` upper diagonals, `kl <= 32` so that `dgbtrf` takes its unblocked path, `ab` as
/// SciPy stores it, `m > 1`) and the right-hand sides `rhs`: the operations of `dgbtf2` and `dgbtrs` (with `dtbsv`) written out on
/// the LAPACK band storage, so the result is the one `dgbsv` gives, bit for bit. Returns whether a pivot was exactly zero.
fn banded_gbsv(ab: &[f64], kl: usize, ku: usize, m: usize, rhs: &mut [Vec<f64>]) -> bool {
    let kv = kl + ku;
    let ld = 2 * kl + ku + 1;
    // column `j` of the band is `a[j * ld..][..ld]`, the diagonal at row `kv`; the `kl` rows above the band take the fill-in
    let mut a = vec![0.0; ld * m];
    for r in 0..=kv {
        for (j, &v) in ab[r * m..(r + 1) * m].iter().enumerate() {
            a[j * ld + kl + r] = v;
        }
    }
    let mut piv = vec![0usize; m];
    let mut ju = 0usize;
    let mut singular = false;
    for j in 0..m {
        let km = kl.min(m - 1 - j);
        // `idamax`: the first of the largest magnitudes among the diagonal and the `km` entries below it
        let col = &a[j * ld + kv..j * ld + kv + km + 1];
        let mut jp = 0;
        let mut best = col[0].abs();
        for (i, v) in col.iter().enumerate().skip(1) {
            if v.abs() > best {
                best = v.abs();
                jp = i;
            }
        }
        piv[j] = j + jp;
        if col[jp] == 0.0 {
            singular = true;
            continue;
        }
        ju = ju.max((j + ku + jp).min(m - 1));
        if jp != 0 {
            // `dswap` of the row of the pivot with the row of the diagonal over the columns j..=ju
            for c in j..=ju {
                let top = c * ld + kv - (c - j);
                a.swap(top + jp, top);
            }
        }
        if km > 0 {
            let r = 1.0 / a[j * ld + kv];
            for v in &mut a[j * ld + kv + 1..j * ld + kv + 1 + km] {
                *v *= r;
            }
            // `dger`: the trailing columns lose the multiple of the pivot row
            let (head, tail) = a.split_at_mut((j + 1) * ld);
            let mult = &head[j * ld + kv + 1..j * ld + kv + 1 + km];
            for c in j + 1..=ju {
                let top = (c - j - 1) * ld + kv - (c - j);
                let y = tail[top];
                if y != 0.0 {
                    let temp = -y;
                    for (v, &x) in tail[top + 1..top + 1 + km].iter_mut().zip(mult) {
                        *v += x * temp;
                    }
                }
            }
        }
    }
    if singular {
        return true;
    }
    for x in rhs.iter_mut() {
        // `dgbtrs`: the row interchanges and the multipliers, then the back substitution (`dtbsv`)
        if kl > 0 {
            for j in 0..m - 1 {
                if piv[j] != j {
                    x.swap(piv[j], j);
                }
                let y = x[j];
                if y != 0.0 {
                    let temp = -y;
                    let lm = kl.min(m - 1 - j);
                    let mult = &a[j * ld + kv + 1..j * ld + kv + 1 + lm];
                    for (v, &l) in x[j + 1..j + 1 + lm].iter_mut().zip(mult) {
                        *v += l * temp;
                    }
                }
            }
        }
        for j in (0..m).rev() {
            if x[j] != 0.0 {
                x[j] /= a[j * ld + kv];
                let t = x[j];
                let lo = j.saturating_sub(kv);
                let col = &a[j * ld + kv - (j - lo)..j * ld + kv];
                for (v, &u) in x[lo..j].iter_mut().zip(col) {
                    *v -= t * u;
                }
            }
        }
    }
    false
}

/// `scipy.linalg.solve_banded((l, u), ab, b)`: `x` with `a x = b` for the banded `a`.
///
/// # Errors
/// `LinAlgError` for a singular matrix; `ValueError` for shapes that do not fit, or `l + u + 1` not equal to the rows of `ab`.
pub fn solve_banded(
    l_and_u: (usize, usize),
    ab: &NdArray<f64>,
    b: &NdArray<f64>,
) -> Result<NdArray<f64>> {
    solve_banded_with(l_and_u, ab, b, true)
}

/// [`solve_banded`], with the tridiagonal case done by `dgbsv` itself when `specialised` is false (to compare the two).
fn solve_banded_with(
    l_and_u: (usize, usize),
    ab: &NdArray<f64>,
    b: &NdArray<f64>,
    specialised: bool,
) -> Result<NdArray<f64>> {
    let (nl, nu) = l_and_u;
    let (bm, vector, rows, m) = rhs_for(ab, b)?;
    if nl + nu + 1 != rows {
        return Err(value_error(format!(
            "invalid values for the number of lower and upper diagonals: l+u+1 ({}) does not equal ab.shape[0] ({rows})",
            nl + nu + 1
        )));
    }
    let nrhs = bm.shape()[1];
    if m == 0 || nrhs == 0 {
        return back(bm, vector);
    }
    if m == 1 {
        let d = ab.to_vec()[nu];
        return back(bm.map(|&v| v / d), vector);
    }
    if specialised && nl == 1 && nu == 1 {
        // the tridiagonal case, by the operations `dgbsv` performs on it, without the calls
        let rows_major = bm.to_vec();
        let mut cols: Vec<Vec<f64>> = (0..nrhs)
            .map(|c| (0..m).map(|i| rows_major[i * nrhs + c]).collect())
            .collect();
        if tridiagonal_gbsv(&ab.to_vec(), m, &mut cols) {
            return Err(lin_alg("singular matrix"));
        }
        let mut out = vec![0.0; m * nrhs];
        for (c, col) in cols.iter().enumerate() {
            for (i, v) in col.iter().enumerate() {
                out[i * nrhs + c] = *v;
            }
        }
        return back(NdArray::from_vec(out, &[m, nrhs])?, vector);
    }
    if specialised && nl <= 32 {
        let rows_major = bm.to_vec();
        let mut cols: Vec<Vec<f64>> = (0..nrhs)
            .map(|c| (0..m).map(|i| rows_major[i * nrhs + c]).collect())
            .collect();
        if banded_gbsv(&ab.to_vec(), nl, nu, m, &mut cols) {
            return Err(lin_alg("singular matrix"));
        }
        let mut out = vec![0.0; m * nrhs];
        for (c, col) in cols.iter().enumerate() {
            for (i, v) in col.iter().enumerate() {
                out[i * nrhs + c] = *v;
            }
        }
        return back(NdArray::from_vec(out, &[m, nrhs])?, vector);
    }
    // the factorisation needs `l` more rows above the band
    let ldab = 2 * nl + nu + 1;
    let abd = ab.to_vec();
    let mut big = vec![0.0; ldab * m];
    for r in 0..rows {
        big[(nl + r) * m..(nl + r + 1) * m].copy_from_slice(&abd[r * m..(r + 1) * m]);
    }
    let mut fab = to_fortran(&NdArray::from_vec(big, &[ldab, m])?)?;
    let mut fb = to_fortran(&bm)?;
    let mut piv = ints(m);
    let info = lapack_rs::gbsv::dgbsv(
        dim(m),
        dim(nl),
        dim(nu),
        dim(nrhs),
        &mut fab,
        dim(ldab),
        &mut piv,
        &mut fb,
        dim(m),
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("singular matrix"));
    }
    back(from_fortran(&fb, m, m, nrhs)?, vector)
}

/// `scipy.linalg.solveh_banded(ab, b, lower)`: `x` with `a x = b` for the symmetric positive definite banded `a`.
///
/// # Errors
/// `LinAlgError` if `a` is not positive definite; `ValueError` for shapes that do not fit.
pub fn solveh_banded(ab: &NdArray<f64>, b: &NdArray<f64>, lower: bool) -> Result<NdArray<f64>> {
    let (bm, vector, rows, m) = rhs_for(ab, b)?;
    let nrhs = bm.shape()[1];
    if m == 0 || nrhs == 0 {
        return back(bm, vector);
    }
    let abd = ab.to_vec();
    let mut fb = to_fortran(&bm)?;
    let not_pd = |info: i32| lin_alg(format!("{info}th leading minor not positive definite"));
    if rows == 2 {
        // a tridiagonal matrix: the diagonal and one off-diagonal
        let (d, e): (Vec<f64>, Vec<f64>) = if lower {
            (abd[..m].to_vec(), abd[m..m + m - 1].to_vec())
        } else {
            (abd[m..2 * m].to_vec(), abd[1..m].to_vec())
        };
        let mut fd = work(m);
        fd.get_data_mut()[..m].copy_from_slice(&d);
        let mut fe = work(m.saturating_sub(1));
        fe.get_data_mut()[..m - 1].copy_from_slice(&e);
        let info = lapack_rs::ptsv::dptsv(dim(m), dim(nrhs), &mut fd, &mut fe, &mut fb, dim(m))
            .map_err(|e| from_lapack(&e))?;
        if info > 0 {
            return Err(not_pd(info));
        }
    } else {
        let mut fab = to_fortran(ab)?;
        let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
        let info = lapack_rs::pbsv::dpbsv(
            uplo,
            dim(m),
            dim(rows - 1),
            dim(nrhs),
            &mut fab,
            dim(rows),
            &mut fb,
            dim(m),
        )
        .map_err(|e| from_lapack(&e))?;
        if info > 0 {
            return Err(not_pd(info));
        }
    }
    back(from_fortran(&fb, m, m, nrhs)?, vector)
}

/// `scipy.linalg.cholesky_banded(ab, lower)`: the Cholesky factor of a symmetric positive definite banded matrix, in the same
/// banded storage (the corner of `ab` the factorisation does not touch keeps its input values).
///
/// # Errors
/// `LinAlgError` if the matrix is not positive definite; `ValueError` for infinities or NaNs.
pub fn cholesky_banded(ab: &NdArray<f64>, lower: bool) -> Result<NdArray<f64>> {
    finite(ab)?;
    let (rows, m) = dims(ab)?;
    if m == 0 {
        return Ok(ab.copy());
    }
    let mut fab = to_fortran(ab)?;
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    let info = lapack_rs::pbtrf::dpbtrf(uplo, dim(m), dim(rows - 1), &mut fab, dim(rows))
        .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg(format!(
            "{info}-th leading minor not positive definite"
        )));
    }
    from_fortran(&fab, rows, rows, m)
}

/// `scipy.linalg.cho_solve_banded((cb, lower), b)`: solves `a x = b` from the factor of [`cholesky_banded`].
///
/// # Errors
/// `ValueError` for shapes that do not fit, infinities or NaNs.
pub fn cho_solve_banded(factor: &(NdArray<f64>, bool), b: &NdArray<f64>) -> Result<NdArray<f64>> {
    let (cb, lower) = factor;
    let (bm, vector, rows, m) = rhs_for(cb, b)?;
    let nrhs = bm.shape()[1];
    if m == 0 || nrhs == 0 {
        return back(bm, vector);
    }
    let fc = to_fortran(cb)?;
    let mut fb = to_fortran(&bm)?;
    let uplo = if *lower { Uplo::Lower } else { Uplo::Upper };
    lapack_rs::pbtrs::dpbtrs(
        uplo,
        dim(m),
        dim(rows - 1),
        dim(nrhs),
        &fc,
        dim(rows),
        &mut fb,
        dim(m),
    )
    .map_err(|e| from_lapack(&e))?;
    back(from_fortran(&fb, m, m, nrhs)?, vector)
}

/// `scipy.linalg.eig_banded(a_band, lower)`: all eigenvalues (ascending) and, if asked, eigenvectors of a symmetric banded matrix,
/// by `sbevd`.
///
/// # Errors
/// `LinAlgError` if the algorithm does not converge; `ValueError` for a matrix that is not two-dimensional, or has infinities.
pub fn eig_banded(
    a_band: &NdArray<f64>,
    lower: bool,
    vectors: bool,
) -> Result<(NdArray<f64>, Option<NdArray<f64>>)> {
    finite(a_band)?;
    let (rows, n) = dims(a_band)?;
    if n == 0 {
        return Ok((
            NdArray::from_vec(Vec::new(), &[0])?,
            vectors.then(|| a_band.copy()),
        ));
    }
    let mut fab = to_fortran(a_band)?;
    let job = if vectors {
        EigJob::Vectors
    } else {
        EigJob::NoVectors
    };
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    let (lw, liw) = lapack_rs::sbev::dsbevd_work_size(job, dim(n));
    let mut w = work(n);
    let mut z = zeros2(n, n);
    let mut wk = work(usize::try_from(lw).unwrap_or(1));
    let mut iwk = ints(usize::try_from(liw).unwrap_or(1));
    let info = lapack_rs::sbev::dsbevd(
        job,
        uplo,
        dim(n),
        dim(rows - 1),
        &mut fab,
        dim(rows),
        &mut w,
        &mut z,
        dim(n),
        &mut wk,
        &mut iwk,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("sbevd did not converge"));
    }
    let values = NdArray::from_vec(w.get_data()[..n].to_vec(), &[n])?;
    Ok((
        values,
        if vectors {
            Some(from_fortran(&z, n, n, n)?)
        } else {
            None
        },
    ))
}

/// `scipy.linalg.eigvals_banded(a_band, lower)`: the eigenvalues of a symmetric banded matrix, ascending.
///
/// # Errors
/// As [`eig_banded`].
pub fn eigvals_banded(a_band: &NdArray<f64>, lower: bool) -> Result<NdArray<f64>> {
    Ok(eig_banded(a_band, lower, false)?.0)
}

/// Which eigenvalues of a tridiagonal matrix to find.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Select {
    /// `'a'`: all of them.
    All,
    /// `'v'`: those in the half-open interval `(vl, vu]`.
    Value(f64, f64),
    /// `'i'`: those with the indices `il` to `iu` (0-based, inclusive).
    Index(usize, usize),
}

/// `scipy.linalg.eigh_tridiagonal(d, e, select)`: the eigenvalues (ascending) and, if asked, the eigenvectors of the symmetric
/// tridiagonal matrix with diagonal `d` and off-diagonal `e`. All of them by `stevd`, a selection by `stebz` and `stein`.
///
/// # Errors
/// `LinAlgError` if the algorithm does not converge; `ValueError` for lengths that do not fit, infinities or NaNs.
pub fn eigh_tridiagonal(
    d: &NdArray<f64>,
    e: &NdArray<f64>,
    vectors: bool,
    select: Select,
    tol: f64,
) -> Result<(NdArray<f64>, Option<NdArray<f64>>)> {
    finite(d)?;
    finite(e)?;
    if d.ndim() != 1 || e.ndim() != 1 {
        return Err(value_error("expected a 1-D array"));
    }
    let n = d.size();
    if n != e.size() + 1 {
        return Err(value_error(format!(
            "d ({n}) must have one more element than e ({})",
            e.size()
        )));
    }
    if n == 1 {
        let x = d.to_vec()[0];
        let keep = match select {
            Select::Value(vl, vu) => vl < x && x <= vu,
            _ => true,
        };
        let w = if keep { vec![x] } else { Vec::new() };
        let cols = w.len();
        return Ok((
            NdArray::from_vec(w, &[cols])?,
            vectors
                .then(|| NdArray::from_vec(vec![1.0; cols], &[1, cols]))
                .transpose()?,
        ));
    }
    let (dv, ev) = (d.to_vec(), e.to_vec());
    if select == Select::All {
        let mut fd = work(n);
        fd.get_data_mut()[..n].copy_from_slice(&dv);
        let mut fe = work(n);
        fe.get_data_mut()[..n - 1].copy_from_slice(&ev);
        let job = if vectors {
            EigJob::Vectors
        } else {
            EigJob::NoVectors
        };
        let (lw, liw) = lapack_rs::stev::dstevd_work_size(job, dim(n));
        let mut z = zeros2(n, n);
        let mut wk = work(usize::try_from(lw).unwrap_or(1));
        let mut iwk = ints(usize::try_from(liw).unwrap_or(1));
        let info = lapack_rs::stev::dstevd(
            job,
            dim(n),
            &mut fd,
            &mut fe,
            &mut z,
            dim(n),
            &mut wk,
            &mut iwk,
        )
        .map_err(|e| from_lapack(&e))?;
        if info > 0 {
            return Err(lin_alg("stevd (eigh_tridiagonal) did not converge"));
        }
        let w = NdArray::from_vec(fd.get_data()[..n].to_vec(), &[n])?;
        return Ok((
            w,
            if vectors {
                Some(from_fortran(&z, n, n, n)?)
            } else {
                None
            },
        ));
    }
    let (range, vl, vu, il, iu) = match select {
        Select::Value(vl, vu) => (EigRange::Value, vl, vu, 0, 0),
        Select::Index(il, iu) => (EigRange::Index, 0.0, 0.0, dim(il + 1), dim(iu + 1)),
        Select::All => (EigRange::All, 0.0, 0.0, 0, 0),
    };
    let mut fd = work(n);
    fd.get_data_mut()[..n].copy_from_slice(&dv);
    let mut fe = work(n);
    fe.get_data_mut()[..n - 1].copy_from_slice(&ev);
    let (mut m, mut nsplit) = (0, 0);
    let mut w = work(n);
    let (mut iblock, mut isplit) = (ints(n), ints(n));
    let mut wk = work(4 * n);
    let mut iwk = ints(3 * n);
    let order = if vectors {
        EigOrder::Block
    } else {
        EigOrder::Entire
    };
    let info = lapack_rs::stebz::dstebz(
        range,
        order,
        dim(n),
        vl,
        vu,
        il,
        iu,
        tol,
        &fd,
        &fe,
        &mut m,
        &mut nsplit,
        &mut w,
        &mut iblock,
        &mut isplit,
        &mut wk,
        &mut iwk,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("stebz (eigh_tridiagonal) did not converge"));
    }
    let count = usize::try_from(m).unwrap_or(0);
    let wvals = w.get_data()[..count].to_vec();
    if !vectors {
        return Ok((NdArray::from_vec(wvals, &[count])?, None));
    }
    let mut z = zeros2(n, count);
    let (mut swk, mut siwk, mut ifail) = (work(5 * n), ints(n), ints(count));
    let info = lapack_rs::stein::dstein(
        dim(n),
        &fd,
        &fe,
        m,
        &w,
        &iblock,
        &isplit,
        &mut z,
        dim(n),
        &mut swk,
        &mut siwk,
        &mut ifail,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg(format!("{info} eigenvectors failed to converge")));
    }
    let zv = from_fortran(&z, n, n, count)?.to_vec();
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|&a, &b| {
        wvals[a]
            .partial_cmp(&wvals[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let sorted_w: Vec<f64> = order.iter().map(|&i| wvals[i]).collect();
    let mut sorted_z = vec![0.0; n * count];
    for (new, &old) in order.iter().enumerate() {
        for r in 0..n {
            sorted_z[r * count + new] = zv[r * count + old];
        }
    }
    Ok((
        NdArray::from_vec(sorted_w, &[count])?,
        Some(NdArray::from_vec(sorted_z, &[n, count])?),
    ))
}

/// `scipy.linalg.eigvalsh_tridiagonal(d, e, select)`: the eigenvalues of a symmetric tridiagonal matrix.
///
/// # Errors
/// As [`eigh_tridiagonal`].
pub fn eigvalsh_tridiagonal(
    d: &NdArray<f64>,
    e: &NdArray<f64>,
    select: Select,
    tol: f64,
) -> Result<NdArray<f64>> {
    Ok(eigh_tridiagonal(d, e, false, select, tol)?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 33) % 2001) as f64 / 500.0 - 2.0
    }

    #[test]
    fn tridiagonal_path_equals_dgbsv_to_the_bit() {
        let mut state = 4242;
        for &m in &[2usize, 3, 4, 5, 8, 33, 200] {
            for nrhs in [1usize, 3] {
                for round in 0..40 {
                    let mut ab: Vec<f64> = (0..3 * m).map(|_| lcg(&mut state)).collect();
                    // some exact zeros on the diagonal and below, which force interchanges (and now and then a singular matrix)
                    if round % 3 == 0 {
                        for j in (0..m).step_by(3) {
                            ab[m + j] = 0.0;
                        }
                    }
                    if round % 7 == 0 {
                        ab[m] = 0.0;
                        ab[2 * m] = 0.0;
                    }
                    let b: Vec<f64> = (0..m * nrhs).map(|_| lcg(&mut state)).collect();
                    let abm = NdArray::from_vec(ab, &[3, m]).expect("ab");
                    let bm = NdArray::from_vec(b, &[m, nrhs]).expect("b");
                    let fast = solve_banded_with((1, 1), &abm, &bm, true);
                    let slow = solve_banded_with((1, 1), &abm, &bm, false);
                    match (fast, slow) {
                        (Ok(x), Ok(y)) => {
                            assert_eq!(x.shape(), y.shape());
                            for (p, q) in x.to_vec().iter().zip(y.to_vec()) {
                                assert_eq!(
                                    p.to_bits(),
                                    q.to_bits(),
                                    "m={m} nrhs={nrhs} round={round}"
                                );
                            }
                        }
                        (Err(_), Err(_)) => {}
                        (a, b) => panic!("m={m} round={round}: {:?} vs {:?}", a.is_ok(), b.is_ok()),
                    }
                }
            }
        }
    }

    #[test]
    fn general_band_path_equals_dgbsv_to_the_bit() {
        let mut state = 99;
        for &(kl, ku) in &[
            (0usize, 1usize),
            (1, 0),
            (2, 1),
            (1, 3),
            (3, 3),
            (2, 5),
            (4, 2),
            (5, 5),
        ] {
            for &m in &[2usize, 3, 4, 7, 20, 101] {
                for nrhs in [1usize, 2] {
                    for round in 0..25 {
                        let rows = kl + ku + 1;
                        let mut ab: Vec<f64> = (0..rows * m).map(|_| lcg(&mut state)).collect();
                        if round % 3 == 0 {
                            for j in (0..m).step_by(3) {
                                ab[ku * m + j] = 0.0;
                            }
                        }
                        if round % 5 == 0 {
                            for v in ab.iter_mut().step_by(4) {
                                *v = 0.0;
                            }
                        }
                        if round % 11 == 0 {
                            ab[ku * m] = 0.0;
                        }
                        let b: Vec<f64> = (0..m * nrhs).map(|_| lcg(&mut state)).collect();
                        let abm = NdArray::from_vec(ab, &[rows, m]).expect("ab");
                        let bm = NdArray::from_vec(b, &[m, nrhs]).expect("b");
                        let fast = solve_banded_with((kl, ku), &abm, &bm, true);
                        let slow = solve_banded_with((kl, ku), &abm, &bm, false);
                        match (fast, slow) {
                            (Ok(x), Ok(y)) => {
                                for (p, q) in x.to_vec().iter().zip(y.to_vec()) {
                                    assert_eq!(
                                        p.to_bits(),
                                        q.to_bits(),
                                        "kl={kl} ku={ku} m={m} round={round}"
                                    );
                                }
                            }
                            (Err(_), Err(_)) => {}
                            (a, b) => panic!(
                                "kl={kl} ku={ku} m={m} round={round}: {:?} vs {:?}",
                                a.is_ok(),
                                b.is_ok()
                            ),
                        }
                    }
                }
            }
        }
    }
}
