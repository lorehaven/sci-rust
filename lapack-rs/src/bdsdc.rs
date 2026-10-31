//! Computes the singular value decomposition (SVD) of a real `n`-by-`n`
//! (upper or lower) bidiagonal matrix using divide and conquer.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `bdsdc` computes the singular value decomposition (SVD) of a real
//! `n`-by-`n` (upper or lower) bidiagonal matrix `B`: `B = U * S * VT`, using
//! a divide and conquer method, where `S` is a diagonal matrix with
//! non-negative diagonal elements (the singular values of `B`), and `U` and
//! `VT` are orthogonal matrices of left and right singular vectors,
//! respectively. `bdsdc` can be used to compute all singular values, and
//! optionally, singular vectors or singular vectors in compact form.
//!
//! The singular values are returned in decreasing order. If `n` is at most
//! `smlsiz` (from [`crate::ilaenv`]) the problem is solved by [`crate::lasdq`];
//! otherwise [`crate::lasd0`] is applied to each unreduced block.
//!
//! # Arguments
//! - `uplo`: Whether `B` is upper or lower bidiagonal.
//! - `compq`: [`Compz::NoVectors`] computes singular values only;
//!   [`Compz::Identity`] also computes the singular vectors, in `u` and
//!   `vt`. The reference's compact form (`'P'`) is not provided: it is not
//!   used by `gesdd`, the only caller in this crate.
//! - `n`: The order of the matrix, `>= 0`.
//! - `d`: On entry the diagonal; on exit the singular values in decreasing
//!   order.
//! - `e`: The `n - 1` off-diagonal elements; destroyed.
//! - `u`, `ldu`: `[out]` - the left singular vectors (`compq = Identity`).
//! - `vt`, `ldvt`: `[out]` - the transposed right singular vectors.
//! - `work`: Workspace; `4*n` for `NoVectors`, `3*n**2 + 4*n` for
//!   `Identity`.
//! - `iwork`: Integer workspace of dimension `8*n`.
//!
//! # Returns
//! `Ok(0)`, or `Ok(info)` with `info > 0` if the algorithm failed to
//! compute a singular value (a numerical outcome).
//!
//! # Errors
//! Validates `compq` (2), `n` (3), `ldu` (7) and `ldvt` (9). Passing
//! [`Compz::Update`] is rejected as an invalid `compq`.
//!
//! # Note
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::lartg::{dlartg, slartg};
use crate::lascl::scale_range;
use crate::lasd0::{dlasd0, slasd0};
use crate::lasdq::{dlasdq, slasdq};
use crate::lasr::lasr_at;
use crate::options::{Compz, Direct, Norm, Pivot, Side, Uplo};
use crate::sterf::sign;

type LasdqFn<R> = fn(
    Uplo,
    i32,
    i32,
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
) -> Result<i32>;

type Lasd0Fn<R> = fn(
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    i32,
    &mut FortranArray<i32>,
    &mut FortranArray<R>,
) -> Result<i32>;

struct Kit<R: RealScalar> {
    name: &'static str,
    eps: R,
    safmin: R,
    /// The factor in `EPS = factor * LAMCH('Epsilon')`: `0.9` in double
    /// precision but `1` in single, as in the reference sources.
    nine_tenths: R,
    lartg: fn(R, R, &mut R, &mut R, &mut R),
    lanst: fn(Norm, i32, &FortranArray<R>, &FortranArray<R>) -> R,
    lasdq: LasdqFn<R>,
    lasd0: Lasd0Fn<R>,
}

fn slartg_t(f: f32, g: f32, c: &mut f32, s: &mut f32, r: &mut f32) {
    slartg(f, g, c, s, r);
}
fn dlartg_t(f: f64, g: f64, c: &mut f64, s: &mut f64, r: &mut f64) {
    dlartg(f, g, c, s, r);
}

macro_rules! bdsdc_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $label:expr, $nine:expr, $lartg:ident, $lanst:ident, $lasdq:ident, $lasd0:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            compq: Compz,
            n: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            u: &mut FortranArray<$r>,
            ldu: i32,
            vt: &mut FortranArray<$r>,
            ldvt: i32,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit {
                name: $label,
                eps: $lam(MachineParam::Eps),
                safmin: $lam(MachineParam::SafeMin),
                nine_tenths: $nine,
                lartg: $lartg,
                lanst: $lanst,
                lasdq: $lasdq,
                lasd0: $lasd0,
            };
            bdsdc(uplo, compq, n, d, e, u, ldu, vt, ldvt, work, iwork, &kit)
        }
    };
}

bdsdc_wrapper!(
    /// Real Single Precision implementation of `bdsdc`
    sbdsdc,
    f32,
    slamch,
    "SBDSDC",
    1.0_f32,
    slartg_t,
    slanst,
    slasdq,
    slasd0
);
bdsdc_wrapper!(
    /// Real Double Precision implementation of `bdsdc`
    dbdsdc,
    f64,
    dlamch,
    "DBDSDC",
    0.9_f64,
    dlartg_t,
    dlanst,
    dlasdq,
    dlasd0
);

/// Copy of `len` entries of `x` from 0-based `start` as a vector (clipped to
/// the end of `x`, the tail is zero).
fn vwin<T: Number>(x: &[T], start: usize, len: usize) -> FortranArray<T> {
    let end = (start + len).min(x.len());
    let mut v = x[start..end].to_vec();
    v.resize(len.max(1), T::zero());
    FortranArray::new(&v, &[len.max(1)])
}

/// Writes `w` back into `x` from 0-based `start` (clipped).
fn put_vwin<T: Number>(x: &mut [T], start: usize, w: &FortranArray<T>) {
    let end = (start + w.get_data().len()).min(x.len());
    let n = end - start;
    x[start..end].copy_from_slice(&w.get_data()[..n]);
}

/// Sets the leading `n x n` part of `a` to the identity (`DLASET('A', ...)`).
fn laset_identity<R: RealScalar>(a: &mut FortranArray<R>, n: i32) {
    for j in 1..=n {
        for i in 1..=n {
            a[(i, j)] = if i == j { R::one() } else { R::zero() };
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn bdsdc<R: RealScalar>(
    uplo: Uplo,
    compq: Compz,
    n: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    u: &mut FortranArray<R>,
    ldu: i32,
    vt: &mut FortranArray<R>,
    ldvt: i32,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    kit: &Kit<R>,
) -> Result<i32> {
    let iuplo = if uplo == Uplo::Upper { 1 } else { 2 };
    let icompq = match compq {
        Compz::NoVectors => 0,
        Compz::Identity => 2,
        Compz::Update => {
            return Err(LapackError::invalid_argument(2, "COMPQ must be 'N' or 'I'"));
        }
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if ldu < 1 || (icompq == 2 && ldu < n) {
        return Err(LapackError::invalid_argument(7, "LDU is too small"));
    }
    if ldvt < 1 || (icompq == 2 && ldvt < n) {
        return Err(LapackError::invalid_argument(9, "LDVT is too small"));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    let smlsiz = ilaenv(9, kit.name, " ", 0, 0, 0, 0);
    let dummy = || FortranArray::new(&[zero], &[1, 1]);
    if n == 1 {
        if icompq == 2 {
            let d1: R = d[1_i32];
            u[(1_i32, 1_i32)] = sign(one, d1);
            vt[(1_i32, 1_i32)] = one;
        }
        let d1: R = d[1_i32];
        d[1_i32] = d1.abs();
        return Ok(0);
    }
    let nm1 = n - 1;

    // If matrix lower bidiagonal, rotate to be upper bidiagonal by applying
    // Givens rotations on the left.
    let mut wstart = 1;
    if iuplo == 2 {
        if icompq == 2 {
            wstart = 2 * n - 1;
        }
        let (mut cs, mut sn, mut r) = (zero, zero, zero);
        for i in 1..n {
            let (di, ei): (R, R) = (d[i], e[i]);
            (kit.lartg)(di, ei, &mut cs, &mut sn, &mut r);
            d[i] = r;
            let di1: R = d[i + 1];
            e[i] = sn * di1;
            d[i + 1] = cs * di1;
            if icompq == 2 {
                work[i] = cs;
                work[nm1 + i] = -sn;
            }
        }
    }

    // If ICOMPQ = 0, use DLASDQ to compute the singular values.
    let mut finished_early = false;
    let mut info = 0;
    if icompq == 0 {
        info = (kit.lasdq)(
            Uplo::Upper,
            0,
            n,
            0,
            0,
            0,
            d,
            e,
            vt,
            ldvt,
            u,
            ldu,
            &mut dummy(),
            1,
            work,
        )?;
        finished_early = true;
    } else if n <= smlsiz {
        // If N is smaller than the minimum divide size SMLSIZ, then solve the
        // problem with another solver.
        laset_identity(u, n);
        laset_identity(vt, n);
        let mut w = vwin(
            work.get_data(),
            (wstart - 1) as usize,
            work.get_data().len(),
        );
        info = (kit.lasdq)(
            Uplo::Upper,
            0,
            n,
            n,
            n,
            0,
            d,
            e,
            vt,
            ldvt,
            u,
            ldu,
            &mut dummy(),
            1,
            &mut w,
        )?;
        put_vwin(work.get_data_mut(), (wstart - 1) as usize, &w);
        finished_early = true;
    }

    if !finished_early {
        laset_identity(u, n);
        laset_identity(vt, n);

        // Scale.
        let orgnrm = (kit.lanst)(Norm::Max, n, d, e);
        if orgnrm == zero {
            return Ok(0);
        }
        scale_range(d, 1, n, orgnrm, one, kit.safmin);
        scale_range(e, 1, nm1, orgnrm, one, kit.safmin);
        let eps = kit.nine_tenths * kit.eps;

        // Flush tiny diagonal entries.
        for i in 1..=n {
            let di: R = d[i];
            if di.abs() < eps {
                d[i] = sign(eps, di);
            }
        }

        // Unreduced blocks.
        let mut start = 1;
        let sqre = 0;
        let (ldu_u, ldvt_u) = (ldu as usize, ldvt as usize);
        let off = |r: i32, c: i32, ld: usize| (r - 1) as usize + (c - 1) as usize * ld;
        for i in 1..=nm1 {
            let ei: R = e[i];
            if ei.abs() < eps || i == nm1 {
                // A subproblem with E(I) small for I < NM1.
                let nsize;
                if i < nm1 {
                    nsize = i - start + 1;
                } else if ei.abs() >= eps {
                    // A subproblem with E(NM1) not too small but I = NM1.
                    nsize = n - start + 1;
                } else {
                    // A subproblem with E(NM1) small. This implies an
                    // 1-by-1 subproblem at D(N). Solve this 1-by-1
                    // problem first.
                    nsize = i - start + 1;
                    let dn: R = d[n];
                    u[(n, n)] = sign(one, dn);
                    vt[(n, n)] = one;
                    d[n] = dn.abs();
                }
                // Solve the subproblem by divide and conquer on the blocks
                // D(START), E(START), U(START,START), VT(START,START).
                let nsu = nsize as usize;
                let so = (start - 1) as usize;
                let mut d_w = vwin(d.get_data(), so, nsu);
                let mut e_w = vwin(e.get_data(), so, nsu);
                let mut u_w = block_win(u.get_data(), off(start, start, ldu_u), ldu_u, nsu);
                let mut vt_w = block_win(vt.get_data(), off(start, start, ldvt_u), ldvt_u, nsu);
                let mut w = vwin(
                    work.get_data(),
                    (wstart - 1) as usize,
                    work.get_data().len(),
                );
                let ierr = (kit.lasd0)(
                    nsize,
                    sqre,
                    &mut d_w,
                    &mut e_w,
                    &mut u_w,
                    nsize.max(1),
                    &mut vt_w,
                    nsize.max(1),
                    smlsiz,
                    iwork,
                    &mut w,
                )?;
                put_vwin(d.get_data_mut(), so, &d_w);
                put_vwin(e.get_data_mut(), so, &e_w);
                put_block_win(u.get_data_mut(), off(start, start, ldu_u), ldu_u, nsu, &u_w);
                put_block_win(
                    vt.get_data_mut(),
                    off(start, start, ldvt_u),
                    ldvt_u,
                    nsu,
                    &vt_w,
                );
                put_vwin(work.get_data_mut(), (wstart - 1) as usize, &w);
                if ierr != 0 {
                    return Ok(ierr);
                }
                start = i + 1;
            }
        }

        // Unscale.
        scale_range(d, 1, n, one, orgnrm, kit.safmin);
        info = 0;
    }

    // Use Selection Sort to minimize swaps of singular vectors.
    for ii in 2..=n {
        let i = ii - 1;
        let mut kk = i;
        let mut p: R = d[i];
        for j in ii..=n {
            let dj: R = d[j];
            if dj > p {
                kk = j;
                p = dj;
            }
        }
        if kk != i {
            let di: R = d[i];
            d[kk] = di;
            d[i] = p;
            if icompq == 2 {
                for r in 1..=n {
                    let (a, b): (R, R) = (u[(r, i)], u[(r, kk)]);
                    u[(r, i)] = b;
                    u[(r, kk)] = a;
                }
                for c in 1..=n {
                    let (a, b): (R, R) = (vt[(i, c)], vt[(kk, c)]);
                    vt[(i, c)] = b;
                    vt[(kk, c)] = a;
                }
            }
        }
    }

    // If B is lower bidiagonal, update U by those Givens rotations which
    // rotated B to be upper bidiagonal.
    if iuplo == 2 && icompq == 2 {
        lasr_at(
            Side::Left,
            Pivot::Variable,
            Direct::Backward,
            n,
            n,
            |k| work[k],
            |k| work[nm1 + k],
            u,
            1,
            1,
        );
    }
    Ok(info)
}

/// Copy of the `n x n` block of `x` at 0-based `off` (leading dimension `ld`).
fn block_win<T: Number>(x: &[T], off: usize, ld: usize, n: usize) -> FortranArray<T> {
    let n = n.max(1);
    let mut v = vec![T::zero(); n * n];
    for j in 0..n {
        for i in 0..n {
            if let Some(&t) = x.get(off + i + j * ld) {
                v[i + j * n] = t;
            }
        }
    }
    FortranArray::new(&v, &[n, n])
}

/// Writes a block made by [`block_win`] back.
fn put_block_win<T: Number>(x: &mut [T], off: usize, ld: usize, n: usize, w: &FortranArray<T>) {
    let n = n.max(1);
    let src = w.get_data();
    for j in 0..n {
        for i in 0..n {
            if let Some(t) = x.get_mut(off + i + j * ld) {
                *t = src[i + j * n];
            }
        }
    }
}
