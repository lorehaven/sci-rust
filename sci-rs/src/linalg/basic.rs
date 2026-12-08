//! `scipy.linalg`'s LU and Cholesky factorisations, linear solvers, inverse and determinant, on `lapack-rs`.
//!
//! The matrices are two-dimensional `f64` arrays; a right-hand side is a vector or a matrix. `check_finite` is always on
//! (SciPy's default): an infinity or a NaN is a `ValueError`. Warnings (`LinAlgWarning` for a singular matrix or an
//! ill-conditioned one) are not given; the singular case that SciPy raises for is `LinAlgError` here too.

use fortran_array::prelude::*;
use lapack_rs::options::{Diag, Trans, Uplo};
use num_rs::ndarray::NdArray;

use super::glue::{
    all_finite, as_matrix, back, dim, dims, finite, from_fortran, from_lapack, ints, lin_alg,
    square, to_fortran, value_error, work,
};
use crate::Result;

/// What `lu_factor` returns: the packed LU factors and the pivots (0-based, as SciPy gives them).
#[derive(Clone, Debug, PartialEq)]
pub struct LuFactor {
    /// `L` (unit lower, below the diagonal) and `U` (on and above it) in one matrix.
    pub lu: NdArray<f64>,
    /// Row `i` was swapped with row `piv[i]`.
    pub piv: Vec<usize>,
}

/// `scipy.linalg.lu_factor(a)`: the LU factorisation with partial pivoting, packed. A singular matrix is not an error (SciPy
/// only warns): `U` then has a zero on its diagonal.
///
/// # Errors
/// `ValueError` for a matrix with infinities or NaNs, or that is not two-dimensional.
pub fn lu_factor(a: &NdArray<f64>) -> Result<LuFactor> {
    finite(a)?;
    let (m, n) = dims(a)?;
    if m == 0 || n == 0 {
        return Ok(LuFactor {
            lu: a.copy(),
            piv: Vec::new(),
        });
    }
    let mut fa = to_fortran(a)?;
    let mut piv = ints(m.min(n));
    lapack_rs::getrf::dgetrf(dim(m), dim(n), &mut fa, dim(m), &mut piv)
        .map_err(|e| from_lapack(&e))?;
    let piv = piv
        .get_data()
        .iter()
        .take(m.min(n))
        .map(|&p| usize::try_from(p - 1).unwrap_or(0))
        .collect();
    Ok(LuFactor {
        lu: from_fortran(&fa, m, m, n)?,
        piv,
    })
}

/// `scipy.linalg.lu_solve((lu, piv), b, trans)`: solves `a x = b` (`trans` 0), `a^T x = b` (1) or `a^H x = b` (2) from the
/// factors of [`lu_factor`].
///
/// # Errors
/// `ValueError` if the shapes do not fit or `trans` is not 0, 1 or 2.
pub fn lu_solve(factors: &LuFactor, b: &NdArray<f64>, trans: u8) -> Result<NdArray<f64>> {
    finite(b)?;
    let n = square(&factors.lu)?;
    let (bm, vector) = as_matrix(b)?;
    if bm.shape()[0] != n {
        return Err(value_error(format!(
            "Shapes of lu {:?} and b {:?} are incompatible",
            factors.lu.shape(),
            b.shape()
        )));
    }
    let nrhs = bm.shape()[1];
    if n == 0 || nrhs == 0 {
        return back(bm, vector);
    }
    let trans = match trans {
        0 => Trans::NoTranspose,
        1 => Trans::Transpose,
        2 => Trans::ConjugateTranspose,
        _ => return Err(value_error("trans must be 0, 1 or 2")),
    };
    let fa = to_fortran(&factors.lu)?;
    let mut fb = to_fortran(&bm)?;
    let mut piv = ints(n);
    for (slot, &p) in piv.get_data_mut().iter_mut().zip(&factors.piv) {
        *slot = i32::try_from(p + 1).unwrap_or(0);
    }
    lapack_rs::getrs::dgetrs(trans, dim(n), dim(nrhs), &fa, dim(n), &piv, &mut fb, dim(n))
        .map_err(|e| from_lapack(&e))?;
    back(from_fortran(&fb, n, n, nrhs)?, vector)
}

/// What [`lu`] returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Lu {
    /// The permutation matrix, `a = p l u`.
    pub p: NdArray<f64>,
    /// Unit lower triangular (`m` by `min(m, n)`).
    pub l: NdArray<f64>,
    /// Upper triangular (`min(m, n)` by `n`).
    pub u: NdArray<f64>,
}

/// The row permutation of a factorisation: `lu[i]` is row `perm[i]` of `a`.
fn permutation(m: usize, piv: &[usize]) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..m).collect();
    for (i, &p) in piv.iter().enumerate() {
        perm.swap(i, p);
    }
    perm
}

fn split(lu: &NdArray<f64>) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let (m, n) = dims(lu)?;
    let k = m.min(n);
    let d = lu.to_vec();
    let mut l = vec![0.0; m * k];
    let mut u = vec![0.0; k * n];
    for i in 0..m {
        for j in 0..k {
            l[i * k + j] = match i.cmp(&j) {
                std::cmp::Ordering::Greater => d[i * n + j],
                std::cmp::Ordering::Equal => 1.0,
                std::cmp::Ordering::Less => 0.0,
            };
        }
    }
    for i in 0..k {
        for j in i..n {
            u[i * n + j] = d[i * n + j];
        }
    }
    Ok((
        NdArray::from_vec(l, &[m, k])?,
        NdArray::from_vec(u, &[k, n])?,
    ))
}

/// `scipy.linalg.lu(a)`: `a = p l u`, with `p` a permutation matrix.
///
/// # Errors
/// `ValueError` for infinities or NaNs, or a matrix that is not two-dimensional.
pub fn lu(a: &NdArray<f64>) -> Result<Lu> {
    let (m, _) = dims(a)?;
    let (perm, l, u) = lu_parts(a)?;
    // `a = p l u` where `(l u)[i] = a[perm[i]]`, so `p[perm[i], i] = 1`
    let mut p = vec![0.0; m * m];
    for (i, &r) in perm.iter().enumerate() {
        p[r * m + i] = 1.0;
    }
    Ok(Lu {
        p: NdArray::from_vec(p, &[m, m])?,
        l,
        u,
    })
}

/// `scipy.linalg.lu(a, p_indices=True)`: the permutation as indices, `a[p] = l u`... in SciPy's convention, `a = l u` with
/// the rows of `l` taken in the order `p`: `l[p]`'s product with `u` is `a`.
///
/// # Errors
/// As [`lu`].
pub fn lu_indices(a: &NdArray<f64>) -> Result<(Vec<usize>, NdArray<f64>, NdArray<f64>)> {
    let (perm, l, u) = lu_parts(a)?;
    let mut p = vec![0; perm.len()];
    for (i, &r) in perm.iter().enumerate() {
        p[r] = i;
    }
    Ok((p, l, u))
}

/// `scipy.linalg.lu(a, permute_l=True)`: `a = pl u`, the permutation applied to `l`.
///
/// # Errors
/// As [`lu`].
pub fn lu_permuted(a: &NdArray<f64>) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let (perm, l, u) = lu_parts(a)?;
    let (m, k) = dims(&l)?;
    let ld = l.to_vec();
    let mut pl = vec![0.0; m * k];
    for (i, &r) in perm.iter().enumerate() {
        pl[r * k..(r + 1) * k].copy_from_slice(&ld[i * k..(i + 1) * k]);
    }
    Ok((NdArray::from_vec(pl, &[m, k])?, u))
}

fn lu_parts(a: &NdArray<f64>) -> Result<(Vec<usize>, NdArray<f64>, NdArray<f64>)> {
    let (m, n) = dims(a)?;
    finite(a)?;
    if m == 0 || n == 0 {
        let k = m.min(n);
        return Ok((
            Vec::new(),
            NdArray::from_vec(Vec::new(), &[m, k])?,
            NdArray::from_vec(Vec::new(), &[k, n])?,
        ));
    }
    let f = lu_factor(a)?;
    let perm = permutation(m, &f.piv);
    let (l, u) = split(&f.lu)?;
    Ok((perm, l, u))
}

/// `scipy.linalg.det(a)`: the determinant of a square matrix.
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs.
pub fn det(a: &NdArray<f64>) -> Result<f64> {
    let n = square(a)?;
    if n == 0 {
        return Ok(1.0);
    }
    let f = lu_factor(a)?;
    let d = f.lu.to_vec();
    let mut det = 1.0;
    for i in 0..n {
        det *= d[i * n + i];
        if f.piv[i] != i {
            det = -det;
        }
    }
    Ok(det)
}

/// `scipy.linalg.inv(a)`: the inverse of a square matrix.
///
/// # Errors
/// `LinAlgError` for a singular matrix; `ValueError` for one that is not square, or has infinities or NaNs.
pub fn inv(a: &NdArray<f64>) -> Result<NdArray<f64>> {
    let n = square(a)?;
    finite(a)?;
    if n == 0 {
        return Ok(a.copy());
    }
    let mut fa = to_fortran(a)?;
    let mut piv = ints(n);
    let info = lapack_rs::getrf::dgetrf(dim(n), dim(n), &mut fa, dim(n), &mut piv)
        .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("singular matrix"));
    }
    let mut w = work(n * 64);
    let info = lapack_rs::getri::dgetri(dim(n), &mut fa, dim(n), &piv, &mut w)
        .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg("singular matrix"));
    }
    from_fortran(&fa, n, n, n)
}

/// What `solve` may assume about `a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssumeA {
    /// A general square matrix (LU).
    General,
    /// Symmetric (Bunch-Kaufman).
    Symmetric,
    /// Symmetric positive definite (Cholesky).
    PositiveDefinite,
}

impl AssumeA {
    /// Parses SciPy's `assume_a`.
    ///
    /// # Errors
    /// `ValueError` for a structure this crate does not solve with yet.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "general" | "gen" => Ok(Self::General),
            "symmetric" | "sym" => Ok(Self::Symmetric),
            "positive definite" | "pos" => Ok(Self::PositiveDefinite),
            other => Err(value_error(format!(
                "{other} is not a recognized matrix structure"
            ))),
        }
    }
}

/// `scipy.linalg.solve(a, b, assume_a, transposed, lower)`: `x` with `a x = b` (`a^T x = b` if `transposed`). For a symmetric or
/// positive definite `a` only the upper triangle is read (the lower one if `lower`). The structure is not
/// detected as SciPy's automatic mode does; the general method is the default.
///
/// # Errors
/// `LinAlgError` for a singular matrix (or one that is not positive definite for `PositiveDefinite`); `ValueError` for shapes
/// that do not fit, infinities or NaNs.
pub fn solve(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    assume_a: AssumeA,
    transposed: bool,
    lower: bool,
) -> Result<NdArray<f64>> {
    let n = square(a)?;
    finite(a)?;
    finite(b)?;
    let (bm, vector) = as_matrix(b)?;
    if bm.shape()[0] != n {
        return Err(value_error(format!(
            "Incompatible dimensions. The first dimension of `b` does not match the order of `a`: {} against {n}",
            bm.shape()[0]
        )));
    }
    let nrhs = bm.shape()[1];
    if n == 0 || nrhs == 0 {
        return back(bm, vector);
    }
    let a = if transposed { a.t().copy() } else { a.copy() };
    let mut fa = to_fortran(&a)?;
    let mut fb = to_fortran(&bm)?;
    let singular = || lin_alg("Matrix is singular.");
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    match assume_a {
        AssumeA::General => {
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
                return Err(singular());
            }
        }
        AssumeA::PositiveDefinite => {
            let info =
                lapack_rs::posv::dposv(uplo, dim(n), dim(nrhs), &mut fa, dim(n), &mut fb, dim(n))
                    .map_err(|e| from_lapack(&e))?;
            if info > 0 {
                return Err(lin_alg(format!(
                    "The leading minor of order {info} of 'a' is not positive definite."
                )));
            }
        }
        AssumeA::Symmetric => {
            let mut piv = ints(n);
            let mut w = work(lapack_rs::sysv::dsysv_work_size(uplo, dim(n)));
            let info = lapack_rs::sysv::dsysv(
                uplo,
                dim(n),
                dim(nrhs),
                &mut fa,
                dim(n),
                &mut piv,
                &mut fb,
                dim(n),
                &mut w,
            )
            .map_err(|e| from_lapack(&e))?;
            if info > 0 {
                return Err(singular());
            }
        }
    }
    back(from_fortran(&fb, n, n, nrhs)?, vector)
}

/// [`solve_triangular`] for `trans = 0` and a single right-hand side (a vector or an `n` by 1 matrix), on the row-major data without
/// the copy into column-major order. The substitution makes the subtractions of each unknown in the order `dtrsm` makes them (the
/// columns of the solved part in turn), so the result is the same to the bit; rows are taken in blocks so that their independent
/// chains of subtractions overlap.
fn solve_triangular_vector(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    lower: bool,
    unit_diagonal: bool,
) -> Result<NdArray<f64>> {
    let n = a.shape()[0];
    let av = a.to_vec();
    let mut x = b.to_vec();
    if !all_finite(&av) || !all_finite(&x) {
        return Err(value_error("array must not contain infs or NaNs"));
    }
    if !unit_diagonal && let Some(i) = (0..n).find(|&i| av[i * n + i] == 0.0) {
        return Err(lin_alg(format!(
            "singular matrix: resolution failed at diagonal {i}"
        )));
    }
    if lower {
        forward_substitution(&av, n, &mut x, unit_diagonal);
    } else {
        backward_substitution(&av, n, &mut x, unit_diagonal);
    }
    let out = NdArray::from_vec(x, b.shape())?;
    Ok(out)
}

/// The unknown `x_r = t / a_rr` of `dtrsm` (which divides and subtracts whatever the values, zeros included).
#[inline(always)]
fn finish(t: f64, d: f64, unit: bool) -> f64 {
    if unit { t } else { t / d }
}

/// Lower triangular, `a x = x` in place: eight rows at a time, each with the subtractions of the known unknowns in order.
fn forward_substitution(a: &[f64], n: usize, x: &mut [f64], unit: bool) {
    const B: usize = 8;
    let mut i0 = 0;
    while i0 + B <= n {
        let rows: [&[f64]; B] = std::array::from_fn(|r| &a[(i0 + r) * n..(i0 + r + 1) * n]);
        let mut t: [f64; B] = std::array::from_fn(|r| x[i0 + r]);
        update_block(&rows, &x[..i0], 0, &mut t);
        for r in 0..B {
            let mut v = t[r];
            for k in 0..r {
                v -= rows[r][i0 + k] * x[i0 + k];
            }
            x[i0 + r] = finish(v, rows[r][i0 + r], unit);
        }
        i0 += B;
    }
    for i in i0..n {
        let row = &a[i * n..(i + 1) * n];
        let mut v = x[i];
        for k in 0..i {
            v -= row[k] * x[k];
        }
        x[i] = finish(v, row[i], unit);
    }
}

/// Upper triangular, `a x = x` in place, from the last row up.
fn backward_substitution(a: &[f64], n: usize, x: &mut [f64], unit: bool) {
    const B: usize = 8;
    // the last `n % B` rows first, one at a time
    let mut end = n;
    while end > n - n % B {
        let i = end - 1;
        let row = &a[i * n..(i + 1) * n];
        let mut v = x[i];
        for k in (i + 1..n).rev() {
            v -= row[k] * x[k];
        }
        x[i] = finish(v, row[i], unit);
        end -= 1;
    }
    while end >= B {
        let i0 = end - B;
        let rows: [&[f64]; B] = std::array::from_fn(|r| &a[(i0 + r) * n..(i0 + r + 1) * n]);
        let mut t: [f64; B] = std::array::from_fn(|r| x[i0 + r]);
        // the unknowns of the solved part, from the last down to `end`
        let known = &x[end..];
        for (k, &xk) in known.iter().enumerate().rev() {
            for r in 0..B {
                t[r] -= rows[r][end + k] * xk;
            }
        }
        for r in (0..B).rev() {
            let mut v = t[r];
            for k in (r + 1..B).rev() {
                v -= rows[r][i0 + k] * x[i0 + k];
            }
            x[i0 + r] = finish(v, rows[r][i0 + r], unit);
        }
        end = i0;
    }
}

/// `t[r] -= rows[r][from + k] * known[k]` for each `k` in turn for the eight rows at once.
#[inline(never)]
fn update_block(rows: &[&[f64]; 8], known: &[f64], from: usize, t: &mut [f64; 8]) {
    let r: [&[f64]; 8] = std::array::from_fn(|i| &rows[i][from..from + known.len()]);
    for (k, &xk) in known.iter().enumerate() {
        for i in 0..8 {
            t[i] -= r[i][k] * xk;
        }
    }
}

/// `scipy.linalg.solve_triangular(a, b, trans, lower, unit_diagonal)`: `x` with `a x = b` for a triangular `a` (`trans` 0:
/// `a x = b`, 1: `a^T x = b`, 2: `a^H x = b`). Only the named triangle of `a` is read.
///
/// # Errors
/// `LinAlgError` if `a` has a zero on its diagonal; `ValueError` for shapes that do not fit, a bad `trans`, infinities or NaNs.
pub fn solve_triangular(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    trans: u8,
    lower: bool,
    unit_diagonal: bool,
) -> Result<NdArray<f64>> {
    let n = square(a)?;
    if trans == 0 && n > 0 && b.shape().first() == Some(&n) && b.size() == n && b.ndim() <= 2 {
        return solve_triangular_vector(a, b, lower, unit_diagonal);
    }
    finite(a)?;
    finite(b)?;
    let (bm, vector) = as_matrix(b)?;
    if bm.shape()[0] != n {
        return Err(value_error(format!(
            "shapes of a {:?} and b {:?} are incompatible",
            a.shape(),
            b.shape()
        )));
    }
    let nrhs = bm.shape()[1];
    if n == 0 || nrhs == 0 {
        return back(bm, vector);
    }
    let trans = match trans {
        0 => Trans::NoTranspose,
        1 => Trans::Transpose,
        2 => Trans::ConjugateTranspose,
        _ => return Err(value_error(format!("invalid trans argument {trans}"))),
    };
    let fa = to_fortran(a)?;
    let mut fb = to_fortran(&bm)?;
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    let diag = if unit_diagonal {
        Diag::Unit
    } else {
        Diag::NonUnit
    };
    let info = lapack_rs::trtrs::dtrtrs(
        uplo,
        trans,
        diag,
        dim(n),
        dim(nrhs),
        &fa,
        dim(n),
        &mut fb,
        dim(n),
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg(format!(
            "singular matrix: resolution failed at diagonal {}",
            info - 1
        )));
    }
    back(from_fortran(&fb, n, n, nrhs)?, vector)
}

/// `scipy.linalg.cholesky(a, lower)`: the Cholesky factor of a positive definite matrix, upper triangular unless `lower`; the
/// other triangle is zero.
///
/// # Errors
/// `LinAlgError` if the matrix is not positive definite; `ValueError` if it is not square, or has infinities or NaNs.
pub fn cholesky(a: &NdArray<f64>, lower: bool) -> Result<NdArray<f64>> {
    Ok(cho_factor(a, lower)?.0)
}

/// `scipy.linalg.cho_factor(a, lower)`: the Cholesky factor and whether it is the lower one (the other triangle is zero here,
/// as SciPy 1.18 gives it).
///
/// # Errors
/// As [`cholesky`].
pub fn cho_factor(a: &NdArray<f64>, lower: bool) -> Result<(NdArray<f64>, bool)> {
    let n = square(a)?;
    finite(a)?;
    if n == 0 {
        return Ok((a.copy(), lower));
    }
    let mut fa = to_fortran(a)?;
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    let info =
        lapack_rs::potrf::dpotrf(uplo, dim(n), &mut fa, dim(n)).map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg(format!(
            "{info}-th leading minor of the array is not positive definite"
        )));
    }
    let d = from_fortran(&fa, n, n, n)?.to_vec();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            if (lower && j <= i) || (!lower && j >= i) {
                out[i * n + j] = d[i * n + j];
            }
        }
    }
    Ok((NdArray::from_vec(out, &[n, n])?, lower))
}

/// `scipy.linalg.cho_solve((c, lower), b)`: solves `a x = b` from the factor of [`cho_factor`].
///
/// # Errors
/// `ValueError` if the shapes do not fit, or `b` has infinities or NaNs.
pub fn cho_solve(factor: &(NdArray<f64>, bool), b: &NdArray<f64>) -> Result<NdArray<f64>> {
    let (c, lower) = factor;
    let n = square(c)?;
    finite(b)?;
    let (bm, vector) = as_matrix(b)?;
    if bm.shape()[0] != n {
        return Err(value_error(format!(
            "incompatible dimensions: {:?} and {:?}",
            c.shape(),
            b.shape()
        )));
    }
    let nrhs = bm.shape()[1];
    if n == 0 || nrhs == 0 {
        return back(bm, vector);
    }
    let fc = to_fortran(c)?;
    let mut fb = to_fortran(&bm)?;
    let uplo = if *lower { Uplo::Lower } else { Uplo::Upper };
    lapack_rs::potrs::dpotrs(uplo, dim(n), dim(nrhs), &fc, dim(n), &mut fb, dim(n))
        .map_err(|e| from_lapack(&e))?;
    back(from_fortran(&fb, n, n, nrhs)?, vector)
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

    /// The vector path of `solve_triangular` against the general one (the same right-hand side as the first column of a two-column
    /// matrix, which takes the `dtrtrs` path), to the bit.
    #[test]
    fn triangular_vector_path_equals_dtrtrs_to_the_bit() {
        let mut state = 7;
        for &n in &[1usize, 2, 3, 7, 8, 9, 15, 16, 17, 33, 64, 100] {
            for round in 0..12 {
                let mut a: Vec<f64> = (0..n * n).map(|_| lcg(&mut state)).collect();
                if round % 3 == 1 {
                    for v in a.iter_mut().step_by(5) {
                        *v = 0.0;
                    }
                }
                if round % 4 == 2 {
                    a[0] = 0.0; // a singular matrix (when not unit)
                }
                let mut b: Vec<f64> = (0..n).map(|_| lcg(&mut state)).collect();
                if round % 2 == 1 {
                    for v in b.iter_mut().step_by(3) {
                        *v = 0.0;
                    }
                }
                let b2: Vec<f64> = (0..n).flat_map(|i| [b[i], 1.0]).collect();
                let am = NdArray::from_vec(a, &[n, n]).expect("a");
                let bv = NdArray::from_vec(b.clone(), &[n]).expect("b");
                let bc = NdArray::from_vec(b, &[n, 1]).expect("b");
                let bm = NdArray::from_vec(b2, &[n, 2]).expect("b");
                for lower in [false, true] {
                    for unit in [false, true] {
                        let slow = solve_triangular(&am, &bm, 0, lower, unit);
                        for fast in [
                            solve_triangular(&am, &bv, 0, lower, unit),
                            solve_triangular(&am, &bc, 0, lower, unit),
                        ] {
                            match (&fast, &slow) {
                                (Ok(x), Ok(y)) => {
                                    let (x, y) = (x.to_vec(), y.to_vec());
                                    for i in 0..n {
                                        assert_eq!(
                                            x[i].to_bits(),
                                            y[2 * i].to_bits(),
                                            "n={n} round={round} lower={lower} unit={unit} i={i}"
                                        );
                                    }
                                }
                                (Err(e), Err(f)) => assert_eq!(format!("{e}"), format!("{f}")),
                                _ => panic!("n={n} round={round}: one failed"),
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn triangular_vector_path_rejects_non_finite() {
        let a = NdArray::from_vec(vec![1.0, 0.0, f64::NAN, 1.0], &[2, 2]).expect("a");
        let b = NdArray::from_vec(vec![1.0, 2.0], &[2]).expect("b");
        assert!(solve_triangular(&a, &b, 0, true, false).is_err());
    }
}
