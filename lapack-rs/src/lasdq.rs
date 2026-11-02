//! Computes the SVD of a real (upper or lower) bidiagonal matrix with
//! diagonal `d` and off-diagonal `e`, accumulating the transformations.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasdq` computes the singular value decomposition (SVD) of a real
//! (upper or lower) bidiagonal matrix with diagonal `d` and off-diagonal
//! `e`, accumulating the transformations if desired. Letting `B` denote the
//! input bidiagonal matrix, the algorithm computes orthogonal matrices `Q`
//! and `P` such that `B = Q * S * P**T` (`P**T` denotes the transpose of
//! `P`). The singular values `S` are overwritten on `d`.
//!
//! The input matrix `U` is changed to `U * Q` if desired. The input matrix
//! `VT` is changed to `P**T * VT` if desired. The input matrix `C` is
//! changed to `Q**T * C` if desired.
//!
//! The bidiagonal matrix may be square (`sqre = 0`) or have one extra
//! column (`sqre = 1`) when upper, or one extra row when lower; in that case
//! it is first rotated to a square lower-bidiagonal one. The singular values
//! are finally sorted into increasing order.
//!
//! # Arguments
//! - `uplo`: Whether the matrix is upper or lower bidiagonal.
//! - `sqre`: `0` if the matrix is square, `1` if it has one extra column
//!   (upper) or row (lower).
//! - `n`: The number of rows and columns of the square part (`>= 0`).
//! - `ncvt`: The number of columns of `vt` (`>= 0`).
//! - `nru`: The number of rows of `u` (`>= 0`).
//! - `ncc`: The number of columns of `c` (`>= 0`).
//! - `d`: On entry the diagonal; on exit the singular values in increasing
//!   order.
//! - `e`: The off-diagonal elements.
//! - `vt`, `ldvt`: The matrix `VT`, with at least `n` (`n + 1` if rotated)
//!   rows.
//! - `u`, `ldu`: The matrix `U`, with `nru` rows.
//! - `c`, `ldc`: The matrix `C`.
//! - `work`: Workspace of dimension `4*n`.
//!
//! # Returns
//! `Ok(0)`, or `Ok(info)` with `info > 0` if [`crate::bdsqr`] failed to
//! converge (a numerical outcome).
//!
//! # Errors
//! Validates the arguments in the order of the reference (`sqre` (2) ...
//! `ldc` (14)); the `uplo` check cannot fail.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::bdsqr::{dbdsqr_m, sbdsqr_m};
use crate::error::{LapackError, Result};
use crate::lartg::{dlartg, slartg};
use crate::lasr::lasr_at;
use crate::options::{Direct, Pivot, Side, Uplo};

type BdsqrFn<R> = fn(
    Uplo,
    i32,
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut MatMut<'_, R>,
    i32,
    &mut MatMut<'_, R>,
    i32,
    &mut MatMut<'_, R>,
    i32,
    &mut FortranArray<R>,
) -> Result<i32>;

struct Kit<R: RealScalar> {
    lartg: fn(R, R, &mut R, &mut R, &mut R),
    bdsqr: BdsqrFn<R>,
}

macro_rules! lasdq_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lartg:ident, $bdsqr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            sqre: i32,
            n: i32,
            ncvt: i32,
            nru: i32,
            ncc: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            vt: &mut impl AsMatMut<$r>,
            ldvt: i32,
            u: &mut impl AsMatMut<$r>,
            ldu: i32,
            c: &mut impl AsMatMut<$r>,
            ldc: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                lartg: $lartg,
                bdsqr: $bdsqr,
            };
            lasdq(uplo, sqre, n, ncvt, nru, ncc, d, e, vt, ldvt, u, ldu, c, ldc, work, &kit)
        }
    };
}

fn slartg_t(f: f32, g: f32, c: &mut f32, s: &mut f32, r: &mut f32) {
    slartg(f, g, c, s, r);
}
fn dlartg_t(f: f64, g: f64, c: &mut f64, s: &mut f64, r: &mut f64) {
    dlartg(f, g, c, s, r);
}

lasdq_wrapper!(
    /// Real Single Precision implementation of `lasdq`
    slasdq,
    f32,
    slartg_t,
    sbdsqr_m
);
lasdq_wrapper!(
    /// Real Double Precision implementation of `lasdq`
    dlasdq,
    f64,
    dlartg_t,
    dbdsqr_m
);

#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn lasdq<R: RealScalar>(
    uplo: Uplo,
    sqre: i32,
    n: i32,
    ncvt: i32,
    nru: i32,
    ncc: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    vt: &mut impl AsMatMut<R>,
    ldvt: i32,
    u: &mut impl AsMatMut<R>,
    ldu: i32,
    c: &mut impl AsMatMut<R>,
    ldc: i32,
    work: &mut FortranArray<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    let (vt, u, c) = (
        &mut vt.as_mat_mut(),
        &mut u.as_mat_mut(),
        &mut c.as_mat_mut(),
    );
    let mut iuplo = if uplo == Uplo::Upper { 1 } else { 2 };
    if !(0..=1).contains(&sqre) {
        return Err(LapackError::invalid_argument(2, "SQRE must be 0 or 1"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if ncvt < 0 {
        return Err(LapackError::invalid_argument(
            4,
            "NCVT must be non-negative",
        ));
    }
    if nru < 0 {
        return Err(LapackError::invalid_argument(5, "NRU must be non-negative"));
    }
    if ncc < 0 {
        return Err(LapackError::invalid_argument(6, "NCC must be non-negative"));
    }
    if (ncvt == 0 && ldvt < 1) || (ncvt > 0 && ldvt < 1.max(n)) {
        return Err(LapackError::invalid_argument(10, "LDVT is too small"));
    }
    if ldu < 1.max(nru) {
        return Err(LapackError::invalid_argument(
            12,
            "LDU must be at least max(1, NRU)",
        ));
    }
    if (ncc == 0 && ldc < 1) || (ncc > 0 && ldc < 1.max(n)) {
        return Err(LapackError::invalid_argument(14, "LDC is too small"));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(0);
    }

    let zero = R::zero();
    let rotate = ncvt > 0 || nru > 0 || ncc > 0;
    let np1 = n + 1;
    let mut sqre1 = sqre;
    let (mut cs, mut sn, mut r) = (zero, zero, zero);

    // If matrix non-square upper bidiagonal, rotate to be lower bidiagonal.
    // The rotations are on the right.
    if iuplo == 1 && sqre1 == 1 {
        for i in 1..n {
            let (di, ei): (R, R) = (d[i], e[i]);
            (kit.lartg)(di, ei, &mut cs, &mut sn, &mut r);
            d[i] = r;
            let di1: R = d[i + 1];
            e[i] = sn * di1;
            d[i + 1] = cs * di1;
            if rotate {
                work[i] = cs;
                work[n + i] = sn;
            }
        }
        let (dn, en): (R, R) = (d[n], e[n]);
        (kit.lartg)(dn, en, &mut cs, &mut sn, &mut r);
        d[n] = r;
        e[n] = zero;
        if rotate {
            work[n] = cs;
            work[n + n] = sn;
        }
        iuplo = 2;
        sqre1 = 0;

        // Update singular vectors if desired.
        if ncvt > 0 {
            lasr_at(
                Side::Left,
                Pivot::Variable,
                Direct::Forward,
                np1,
                ncvt,
                |k| work[k],
                |k| work[n + k],
                vt,
                1,
                1,
            );
        }
    }

    // If matrix lower bidiagonal, update U by those Givens rotations which
    // rotate it to be upper bidiagonal.
    if iuplo == 2 {
        for i in 1..n {
            let (di, ei): (R, R) = (d[i], e[i]);
            (kit.lartg)(di, ei, &mut cs, &mut sn, &mut r);
            d[i] = r;
            let di1: R = d[i + 1];
            e[i] = sn * di1;
            d[i + 1] = cs * di1;
            if rotate {
                work[i] = cs;
                work[n + i] = sn;
            }
        }

        // If matrix (N+1)-by-N lower bidiagonal, one additional rotation is
        // needed.
        if sqre1 == 1 {
            let (dn, en): (R, R) = (d[n], e[n]);
            (kit.lartg)(dn, en, &mut cs, &mut sn, &mut r);
            d[n] = r;
            if rotate {
                work[n] = cs;
                work[n + n] = sn;
            }
        }

        // Update singular vectors if desired.
        if nru > 0 {
            let cols = if sqre1 == 0 { n } else { np1 };
            lasr_at(
                Side::Right,
                Pivot::Variable,
                Direct::Forward,
                nru,
                cols,
                |k| work[k],
                |k| work[n + k],
                u,
                1,
                1,
            );
        }
        if ncc > 0 {
            let rows = if sqre1 == 0 { n } else { np1 };
            lasr_at(
                Side::Left,
                Pivot::Variable,
                Direct::Forward,
                rows,
                ncc,
                |k| work[k],
                |k| work[n + k],
                c,
                1,
                1,
            );
        }
    }

    // Call DBDSQR to compute the SVD of the reduced real N-by-N upper
    // bidiagonal matrix.
    let info = (kit.bdsqr)(
        Uplo::Upper,
        n,
        ncvt,
        nru,
        ncc,
        d,
        e,
        vt,
        ldvt,
        u,
        ldu,
        c,
        ldc,
        work,
    )?;

    // Sort the singular values into ascending order (insertion sort on
    // singular values, but only one transposition per singular vector).
    for i in 1..=n {
        // Scan for smallest D(I).
        let mut isub = i;
        let mut smin: R = d[i];
        for j in (i + 1)..=n {
            let dj: R = d[j];
            if dj < smin {
                isub = j;
                smin = dj;
            }
        }
        if isub != i {
            // Swap singular values and vectors.
            let di: R = d[i];
            d[isub] = di;
            d[i] = smin;
            for j in 1..=ncvt {
                let (a, b): (R, R) = (vt[(isub, j)], vt[(i, j)]);
                vt[(isub, j)] = b;
                vt[(i, j)] = a;
            }
            for j in 1..=nru {
                let (a, b): (R, R) = (u[(j, isub)], u[(j, i)]);
                u[(j, isub)] = b;
                u[(j, i)] = a;
            }
            for j in 1..=ncc {
                let (a, b): (R, R) = (c[(isub, j)], c[(i, j)]);
                c[(isub, j)] = b;
                c[(i, j)] = a;
            }
        }
    }
    Ok(info)
}

/// [`slasdq`] on views of the singular-vector matrices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn slasdq_m(
    uplo: Uplo,
    sqre: i32,
    n: i32,
    ncvt: i32,
    nru: i32,
    ncc: i32,
    d: &mut FortranArray<f32>,
    e: &mut FortranArray<f32>,
    vt: &mut MatMut<'_, f32>,
    ldvt: i32,
    u: &mut MatMut<'_, f32>,
    ldu: i32,
    c: &mut MatMut<'_, f32>,
    ldc: i32,
    work: &mut FortranArray<f32>,
) -> Result<i32> {
    slasdq(
        uplo, sqre, n, ncvt, nru, ncc, d, e, vt, ldvt, u, ldu, c, ldc, work,
    )
}

/// [`dlasdq`] on views of the singular-vector matrices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlasdq_m(
    uplo: Uplo,
    sqre: i32,
    n: i32,
    ncvt: i32,
    nru: i32,
    ncc: i32,
    d: &mut FortranArray<f64>,
    e: &mut FortranArray<f64>,
    vt: &mut MatMut<'_, f64>,
    ldvt: i32,
    u: &mut MatMut<'_, f64>,
    ldu: i32,
    c: &mut MatMut<'_, f64>,
    ldc: i32,
    work: &mut FortranArray<f64>,
) -> Result<i32> {
    dlasdq(
        uplo, sqre, n, ncvt, nru, ncc, d, e, vt, ldvt, u, ldu, c, ldc, work,
    )
}
