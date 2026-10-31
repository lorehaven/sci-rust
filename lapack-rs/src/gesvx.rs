//! Expert driver for general linear systems (`sgesvx`, `dgesvx`, `cgesvx`, `zgesvx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gesvx` solves `A·X = B` (or `Aᵀ·X = B`, `Aᴴ·X = B`): optionally
//! equilibrates `A` ([`crate::geequ`], [`crate::laqge`]), factors it
//! ([`crate::getrf`]), estimates its condition ([`crate::gecon`]), solves
//! ([`crate::getrs`]) and refines the solution with error bounds
//! ([`crate::gerfs`]).
//!
//! # Arguments
//! - `fact`: [`Fact`]; `trans`, `n`, `nrhs`, `a`, `lda`, `af`, `ldaf`,
//!   `ipiv`: As for the building blocks.
//! - `equed`: `[in,out]` the equilibration applied ([`Equed`]); `r`, `c`: the
//!   scale factors.
//! - `b`, `ldb`, `x`, `ldx`, `rcond`, `ferr`, `berr`: The right hand sides, the
//!   solution and the condition / error estimates.
//! - `work`, `iwork` (real) / `rwork` (complex): Workspace; the reciprocal
//!   pivot growth is returned in `work(1)` (real) / `rwork(1)` (complex).
//!
//! # Errors
//! Validates `n` (3), `nrhs` (4), `lda` (6), `ldaf` (8), `equed` (10), `r`
//! (11), `c` (12), `ldb` (14) and `ldx` (16).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i <= n` if `U(i,i)` is zero; `Ok(n + 1)`
//! if `A` is singular to working precision.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::unnecessary_cast,
    clippy::assign_op_pattern,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unnecessary_operation,
    clippy::redundant_closure_call,
    clippy::type_complexity,
    clippy::manual_memcpy,
    clippy::zero_prefixed_literal
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gecon::{cgecon, dgecon, sgecon, zgecon};
use crate::geequ::{cgeequ, dgeequ, sgeequ, zgeequ};
use crate::gerfs::{cgerfs, dgerfs, sgerfs, zgerfs};
use crate::getrf::{cgetrf, dgetrf, sgetrf, zgetrf};
use crate::getrs::{cgetrs, dgetrs, sgetrs, zgetrs};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lantr::{clantr, dlantr, slantr, zlantr};
use crate::laqge::{claqge, dlaqge, slaqge, zlaqge};
use crate::options::{Diag, Equed, Fact, Norm, Trans, Uplo};

/// `r * z` with `r` real, promoted as the reference does.
fn mulr<T: Scalar + Number>(r: T::Real, z: T) -> T {
    T::from_real(r) * z
}

/// Real Single Precision implementation of gesvx
///
/// # Errors
///
/// See the module docs.
pub fn sgesvx(
    fact: Fact,
    trans: Trans,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    af: &mut FortranArray<f32>,
    ldaf: i32,
    ipiv: &mut FortranArray<i32>,
    equed: &mut Equed,
    r: &mut FortranArray<f32>,
    c: &mut FortranArray<f32>,
    b: &mut FortranArray<f32>,
    ldb: i32,
    x: &mut FortranArray<f32>,
    ldx: i32,
    rcond: &mut f32,
    ferr: &mut FortranArray<f32>,
    berr: &mut FortranArray<f32>,
    work: &mut FortranArray<f32>,
    iwork: &mut FortranArray<i32>,
) -> Result<i32> {
    let nofact = fact == Fact::NotFactored;
    let equil = fact == Fact::Equilibrate;
    let notran = trans == Trans::NoTranspose;
    let (mut rowequ, mut colequ) = (false, false);
    let (mut smlnum, mut bignum) = (0.0 as f32, 0.0 as f32);
    let (mut rowcnd, mut colcnd, mut amax) = (0.0 as f32, 0.0 as f32, 0.0 as f32);
    if nofact || equil {
        *equed = Equed::None;
    } else {
        rowequ = matches!(*equed, Equed::Row | Equed::Both);
        colequ = matches!(*equed, Equed::Column | Equed::Both);
        smlnum = slamch(MachineParam::SafeMin);
        bignum = 1.0 / smlnum;
    }
    let (zero, one) = (0.0 as f32, 1.0 as f32);
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if n < 0 {
        return bad(3, "N must be non-negative");
    } else if nrhs < 0 {
        return bad(4, "NRHS must be non-negative");
    } else if lda < 1.max(n) {
        return bad(6, "LDA must be at least max(1, N)");
    } else if ldaf < 1.max(n) {
        return bad(8, "LDAF must be at least max(1, N)");
    }
    if fact == Fact::Factored && !(rowequ || colequ || *equed == Equed::None) {
        return bad(10, "EQUED is invalid");
    }
    if rowequ {
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {
            rcmin = rcmin.min(r[j]);
            rcmax = rcmax.max(r[j]);
        }
        if rcmin <= zero {
            return bad(11, "R must be positive");
        } else if n > 0 {
            rowcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        } else {
            rowcnd = one;
        }
    }
    if colequ {
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {
            rcmin = rcmin.min(c[j]);
            rcmax = rcmax.max(c[j]);
        }
        if rcmin <= zero {
            return bad(12, "C must be positive");
        } else if n > 0 {
            colcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        } else {
            colcnd = one;
        }
    }
    if ldb < 1.max(n) {
        return bad(14, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(16, "LDX must be at least max(1, N)");
    }
    if equil {
        let infequ = sgeequ(n, n, a, lda, r, c, &mut rowcnd, &mut colcnd, &mut amax)?;
        if infequ == 0 {
            *equed = slaqge(n, n, a, lda, r, c, rowcnd, colcnd, amax);
            rowequ = matches!(*equed, Equed::Row | Equed::Both);
            colequ = matches!(*equed, Equed::Column | Equed::Both);
        }
    }
    if notran {
        if rowequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    b[(i, j)] = mulr(r[i], b[(i, j)]);
                }
            }
        }
    } else if colequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[(i, j)] = mulr(c[i], b[(i, j)]);
            }
        }
    }
    let mut info = 0;
    if nofact || equil {
        slacpy(None, n, n, a, lda, af, ldaf);
        info = sgetrf(n, n, af, ldaf, ipiv)?;
        if info > 0 {
            let mut rpvgrw = slantr(
                Norm::Max,
                Uplo::Upper,
                Diag::NonUnit,
                info,
                info,
                af,
                ldaf,
                work,
            );
            if rpvgrw == zero {
                rpvgrw = one;
            } else {
                rpvgrw = slange(Norm::Max, n, info, a, lda, work) / rpvgrw;
            }
            work.get_data_mut()[0] = rpvgrw;
            *rcond = zero;
            return Ok(info);
        }
    }
    let norm = if notran { Norm::One } else { Norm::Inf };
    let anorm = slange(norm, n, n, a, lda, work);
    let mut rpvgrw = slantr(Norm::Max, Uplo::Upper, Diag::NonUnit, n, n, af, ldaf, work);
    if rpvgrw == zero {
        rpvgrw = one;
    } else {
        rpvgrw = slange(Norm::Max, n, n, a, lda, work) / rpvgrw;
    }
    let (rc, _gi) = sgecon(norm, n, af, ldaf, anorm, work, iwork)?;
    *rcond = rc;
    slacpy(None, n, nrhs, b, ldb, x, ldx);
    sgetrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
    sgerfs(
        trans, n, nrhs, a, lda, af, ldaf, ipiv, b, ldb, x, ldx, ferr, berr, work, iwork,
    )?;
    if notran {
        if colequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    x[(i, j)] = mulr(c[i], x[(i, j)]);
                }
            }
            for j in 1..=nrhs {
                ferr[j] = ferr[j] / colcnd;
            }
        }
    } else if rowequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[(i, j)] = mulr(r[i], x[(i, j)]);
            }
        }
        for j in 1..=nrhs {
            ferr[j] = ferr[j] / rowcnd;
        }
    }
    work.get_data_mut()[0] = rpvgrw;
    if *rcond < slamch(MachineParam::Eps) {
        info = n + 1;
    }
    Ok(info)
}

/// Real Double Precision implementation of gesvx
///
/// # Errors
///
/// See the module docs.
pub fn dgesvx(
    fact: Fact,
    trans: Trans,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    af: &mut FortranArray<f64>,
    ldaf: i32,
    ipiv: &mut FortranArray<i32>,
    equed: &mut Equed,
    r: &mut FortranArray<f64>,
    c: &mut FortranArray<f64>,
    b: &mut FortranArray<f64>,
    ldb: i32,
    x: &mut FortranArray<f64>,
    ldx: i32,
    rcond: &mut f64,
    ferr: &mut FortranArray<f64>,
    berr: &mut FortranArray<f64>,
    work: &mut FortranArray<f64>,
    iwork: &mut FortranArray<i32>,
) -> Result<i32> {
    let nofact = fact == Fact::NotFactored;
    let equil = fact == Fact::Equilibrate;
    let notran = trans == Trans::NoTranspose;
    let (mut rowequ, mut colequ) = (false, false);
    let (mut smlnum, mut bignum) = (0.0 as f64, 0.0 as f64);
    let (mut rowcnd, mut colcnd, mut amax) = (0.0 as f64, 0.0 as f64, 0.0 as f64);
    if nofact || equil {
        *equed = Equed::None;
    } else {
        rowequ = matches!(*equed, Equed::Row | Equed::Both);
        colequ = matches!(*equed, Equed::Column | Equed::Both);
        smlnum = dlamch(MachineParam::SafeMin);
        bignum = 1.0 / smlnum;
    }
    let (zero, one) = (0.0 as f64, 1.0 as f64);
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if n < 0 {
        return bad(3, "N must be non-negative");
    } else if nrhs < 0 {
        return bad(4, "NRHS must be non-negative");
    } else if lda < 1.max(n) {
        return bad(6, "LDA must be at least max(1, N)");
    } else if ldaf < 1.max(n) {
        return bad(8, "LDAF must be at least max(1, N)");
    }
    if fact == Fact::Factored && !(rowequ || colequ || *equed == Equed::None) {
        return bad(10, "EQUED is invalid");
    }
    if rowequ {
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {
            rcmin = rcmin.min(r[j]);
            rcmax = rcmax.max(r[j]);
        }
        if rcmin <= zero {
            return bad(11, "R must be positive");
        } else if n > 0 {
            rowcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        } else {
            rowcnd = one;
        }
    }
    if colequ {
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {
            rcmin = rcmin.min(c[j]);
            rcmax = rcmax.max(c[j]);
        }
        if rcmin <= zero {
            return bad(12, "C must be positive");
        } else if n > 0 {
            colcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        } else {
            colcnd = one;
        }
    }
    if ldb < 1.max(n) {
        return bad(14, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(16, "LDX must be at least max(1, N)");
    }
    if equil {
        let infequ = dgeequ(n, n, a, lda, r, c, &mut rowcnd, &mut colcnd, &mut amax)?;
        if infequ == 0 {
            *equed = dlaqge(n, n, a, lda, r, c, rowcnd, colcnd, amax);
            rowequ = matches!(*equed, Equed::Row | Equed::Both);
            colequ = matches!(*equed, Equed::Column | Equed::Both);
        }
    }
    if notran {
        if rowequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    b[(i, j)] = mulr(r[i], b[(i, j)]);
                }
            }
        }
    } else if colequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[(i, j)] = mulr(c[i], b[(i, j)]);
            }
        }
    }
    let mut info = 0;
    if nofact || equil {
        dlacpy(None, n, n, a, lda, af, ldaf);
        info = dgetrf(n, n, af, ldaf, ipiv)?;
        if info > 0 {
            let mut rpvgrw = dlantr(
                Norm::Max,
                Uplo::Upper,
                Diag::NonUnit,
                info,
                info,
                af,
                ldaf,
                work,
            );
            if rpvgrw == zero {
                rpvgrw = one;
            } else {
                rpvgrw = dlange(Norm::Max, n, info, a, lda, work) / rpvgrw;
            }
            work.get_data_mut()[0] = rpvgrw;
            *rcond = zero;
            return Ok(info);
        }
    }
    let norm = if notran { Norm::One } else { Norm::Inf };
    let anorm = dlange(norm, n, n, a, lda, work);
    let mut rpvgrw = dlantr(Norm::Max, Uplo::Upper, Diag::NonUnit, n, n, af, ldaf, work);
    if rpvgrw == zero {
        rpvgrw = one;
    } else {
        rpvgrw = dlange(Norm::Max, n, n, a, lda, work) / rpvgrw;
    }
    let (rc, _gi) = dgecon(norm, n, af, ldaf, anorm, work, iwork)?;
    *rcond = rc;
    dlacpy(None, n, nrhs, b, ldb, x, ldx);
    dgetrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
    dgerfs(
        trans, n, nrhs, a, lda, af, ldaf, ipiv, b, ldb, x, ldx, ferr, berr, work, iwork,
    )?;
    if notran {
        if colequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    x[(i, j)] = mulr(c[i], x[(i, j)]);
                }
            }
            for j in 1..=nrhs {
                ferr[j] = ferr[j] / colcnd;
            }
        }
    } else if rowequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[(i, j)] = mulr(r[i], x[(i, j)]);
            }
        }
        for j in 1..=nrhs {
            ferr[j] = ferr[j] / rowcnd;
        }
    }
    work.get_data_mut()[0] = rpvgrw;
    if *rcond < dlamch(MachineParam::Eps) {
        info = n + 1;
    }
    Ok(info)
}

/// Complex Single Precision implementation of gesvx
///
/// # Errors
///
/// See the module docs.
pub fn cgesvx(
    fact: Fact,
    trans: Trans,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<Complex<f32>>,
    lda: i32,
    af: &mut FortranArray<Complex<f32>>,
    ldaf: i32,
    ipiv: &mut FortranArray<i32>,
    equed: &mut Equed,
    r: &mut FortranArray<f32>,
    c: &mut FortranArray<f32>,
    b: &mut FortranArray<Complex<f32>>,
    ldb: i32,
    x: &mut FortranArray<Complex<f32>>,
    ldx: i32,
    rcond: &mut f32,
    ferr: &mut FortranArray<f32>,
    berr: &mut FortranArray<f32>,
    work: &mut FortranArray<Complex<f32>>,
    rwork: &mut FortranArray<f32>,
) -> Result<i32> {
    let nofact = fact == Fact::NotFactored;
    let equil = fact == Fact::Equilibrate;
    let notran = trans == Trans::NoTranspose;
    let (mut rowequ, mut colequ) = (false, false);
    let (mut smlnum, mut bignum) = (0.0 as f32, 0.0 as f32);
    let (mut rowcnd, mut colcnd, mut amax) = (0.0 as f32, 0.0 as f32, 0.0 as f32);
    if nofact || equil {
        *equed = Equed::None;
    } else {
        rowequ = matches!(*equed, Equed::Row | Equed::Both);
        colequ = matches!(*equed, Equed::Column | Equed::Both);
        smlnum = slamch(MachineParam::SafeMin);
        bignum = 1.0 / smlnum;
    }
    let (zero, one) = (0.0 as f32, 1.0 as f32);
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if n < 0 {
        return bad(3, "N must be non-negative");
    } else if nrhs < 0 {
        return bad(4, "NRHS must be non-negative");
    } else if lda < 1.max(n) {
        return bad(6, "LDA must be at least max(1, N)");
    } else if ldaf < 1.max(n) {
        return bad(8, "LDAF must be at least max(1, N)");
    }
    if fact == Fact::Factored && !(rowequ || colequ || *equed == Equed::None) {
        return bad(10, "EQUED is invalid");
    }
    if rowequ {
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {
            rcmin = rcmin.min(r[j]);
            rcmax = rcmax.max(r[j]);
        }
        if rcmin <= zero {
            return bad(11, "R must be positive");
        } else if n > 0 {
            rowcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        } else {
            rowcnd = one;
        }
    }
    if colequ {
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {
            rcmin = rcmin.min(c[j]);
            rcmax = rcmax.max(c[j]);
        }
        if rcmin <= zero {
            return bad(12, "C must be positive");
        } else if n > 0 {
            colcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        } else {
            colcnd = one;
        }
    }
    if ldb < 1.max(n) {
        return bad(14, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(16, "LDX must be at least max(1, N)");
    }
    if equil {
        let infequ = cgeequ(n, n, a, lda, r, c, &mut rowcnd, &mut colcnd, &mut amax)?;
        if infequ == 0 {
            *equed = claqge(n, n, a, lda, r, c, rowcnd, colcnd, amax);
            rowequ = matches!(*equed, Equed::Row | Equed::Both);
            colequ = matches!(*equed, Equed::Column | Equed::Both);
        }
    }
    if notran {
        if rowequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    b[(i, j)] = mulr(r[i], b[(i, j)]);
                }
            }
        }
    } else if colequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[(i, j)] = mulr(c[i], b[(i, j)]);
            }
        }
    }
    let mut info = 0;
    if nofact || equil {
        clacpy(None, n, n, a, lda, af, ldaf);
        info = cgetrf(n, n, af, ldaf, ipiv)?;
        if info > 0 {
            let mut rpvgrw = clantr(
                Norm::Max,
                Uplo::Upper,
                Diag::NonUnit,
                info,
                info,
                af,
                ldaf,
                rwork,
            );
            if rpvgrw == zero {
                rpvgrw = one;
            } else {
                rpvgrw = clange(Norm::Max, n, info, a, lda, rwork) / rpvgrw;
            }
            rwork.get_data_mut()[0] = rpvgrw;
            *rcond = zero;
            return Ok(info);
        }
    }
    let norm = if notran { Norm::One } else { Norm::Inf };
    let anorm = clange(norm, n, n, a, lda, rwork);
    let mut rpvgrw = clantr(Norm::Max, Uplo::Upper, Diag::NonUnit, n, n, af, ldaf, rwork);
    if rpvgrw == zero {
        rpvgrw = one;
    } else {
        rpvgrw = clange(Norm::Max, n, n, a, lda, rwork) / rpvgrw;
    }
    let (rc, _gi) = cgecon(norm, n, af, ldaf, anorm, work, rwork)?;
    *rcond = rc;
    clacpy(None, n, nrhs, b, ldb, x, ldx);
    cgetrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
    cgerfs(
        trans, n, nrhs, a, lda, af, ldaf, ipiv, b, ldb, x, ldx, ferr, berr, work, rwork,
    )?;
    if notran {
        if colequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    x[(i, j)] = mulr(c[i], x[(i, j)]);
                }
            }
            for j in 1..=nrhs {
                ferr[j] = ferr[j] / colcnd;
            }
        }
    } else if rowequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[(i, j)] = mulr(r[i], x[(i, j)]);
            }
        }
        for j in 1..=nrhs {
            ferr[j] = ferr[j] / rowcnd;
        }
    }
    rwork.get_data_mut()[0] = rpvgrw;
    if *rcond < slamch(MachineParam::Eps) {
        info = n + 1;
    }
    Ok(info)
}

/// Complex Double Precision implementation of gesvx
///
/// # Errors
///
/// See the module docs.
pub fn zgesvx(
    fact: Fact,
    trans: Trans,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<Complex<f64>>,
    lda: i32,
    af: &mut FortranArray<Complex<f64>>,
    ldaf: i32,
    ipiv: &mut FortranArray<i32>,
    equed: &mut Equed,
    r: &mut FortranArray<f64>,
    c: &mut FortranArray<f64>,
    b: &mut FortranArray<Complex<f64>>,
    ldb: i32,
    x: &mut FortranArray<Complex<f64>>,
    ldx: i32,
    rcond: &mut f64,
    ferr: &mut FortranArray<f64>,
    berr: &mut FortranArray<f64>,
    work: &mut FortranArray<Complex<f64>>,
    rwork: &mut FortranArray<f64>,
) -> Result<i32> {
    let nofact = fact == Fact::NotFactored;
    let equil = fact == Fact::Equilibrate;
    let notran = trans == Trans::NoTranspose;
    let (mut rowequ, mut colequ) = (false, false);
    let (mut smlnum, mut bignum) = (0.0 as f64, 0.0 as f64);
    let (mut rowcnd, mut colcnd, mut amax) = (0.0 as f64, 0.0 as f64, 0.0 as f64);
    if nofact || equil {
        *equed = Equed::None;
    } else {
        rowequ = matches!(*equed, Equed::Row | Equed::Both);
        colequ = matches!(*equed, Equed::Column | Equed::Both);
        smlnum = dlamch(MachineParam::SafeMin);
        bignum = 1.0 / smlnum;
    }
    let (zero, one) = (0.0 as f64, 1.0 as f64);
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if n < 0 {
        return bad(3, "N must be non-negative");
    } else if nrhs < 0 {
        return bad(4, "NRHS must be non-negative");
    } else if lda < 1.max(n) {
        return bad(6, "LDA must be at least max(1, N)");
    } else if ldaf < 1.max(n) {
        return bad(8, "LDAF must be at least max(1, N)");
    }
    if fact == Fact::Factored && !(rowequ || colequ || *equed == Equed::None) {
        return bad(10, "EQUED is invalid");
    }
    if rowequ {
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {
            rcmin = rcmin.min(r[j]);
            rcmax = rcmax.max(r[j]);
        }
        if rcmin <= zero {
            return bad(11, "R must be positive");
        } else if n > 0 {
            rowcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        } else {
            rowcnd = one;
        }
    }
    if colequ {
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {
            rcmin = rcmin.min(c[j]);
            rcmax = rcmax.max(c[j]);
        }
        if rcmin <= zero {
            return bad(12, "C must be positive");
        } else if n > 0 {
            colcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        } else {
            colcnd = one;
        }
    }
    if ldb < 1.max(n) {
        return bad(14, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(16, "LDX must be at least max(1, N)");
    }
    if equil {
        let infequ = zgeequ(n, n, a, lda, r, c, &mut rowcnd, &mut colcnd, &mut amax)?;
        if infequ == 0 {
            *equed = zlaqge(n, n, a, lda, r, c, rowcnd, colcnd, amax);
            rowequ = matches!(*equed, Equed::Row | Equed::Both);
            colequ = matches!(*equed, Equed::Column | Equed::Both);
        }
    }
    if notran {
        if rowequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    b[(i, j)] = mulr(r[i], b[(i, j)]);
                }
            }
        }
    } else if colequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[(i, j)] = mulr(c[i], b[(i, j)]);
            }
        }
    }
    let mut info = 0;
    if nofact || equil {
        zlacpy(None, n, n, a, lda, af, ldaf);
        info = zgetrf(n, n, af, ldaf, ipiv)?;
        if info > 0 {
            let mut rpvgrw = zlantr(
                Norm::Max,
                Uplo::Upper,
                Diag::NonUnit,
                info,
                info,
                af,
                ldaf,
                rwork,
            );
            if rpvgrw == zero {
                rpvgrw = one;
            } else {
                rpvgrw = zlange(Norm::Max, n, info, a, lda, rwork) / rpvgrw;
            }
            rwork.get_data_mut()[0] = rpvgrw;
            *rcond = zero;
            return Ok(info);
        }
    }
    let norm = if notran { Norm::One } else { Norm::Inf };
    let anorm = zlange(norm, n, n, a, lda, rwork);
    let mut rpvgrw = zlantr(Norm::Max, Uplo::Upper, Diag::NonUnit, n, n, af, ldaf, rwork);
    if rpvgrw == zero {
        rpvgrw = one;
    } else {
        rpvgrw = zlange(Norm::Max, n, n, a, lda, rwork) / rpvgrw;
    }
    let (rc, _gi) = zgecon(norm, n, af, ldaf, anorm, work, rwork)?;
    *rcond = rc;
    zlacpy(None, n, nrhs, b, ldb, x, ldx);
    zgetrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
    zgerfs(
        trans, n, nrhs, a, lda, af, ldaf, ipiv, b, ldb, x, ldx, ferr, berr, work, rwork,
    )?;
    if notran {
        if colequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    x[(i, j)] = mulr(c[i], x[(i, j)]);
                }
            }
            for j in 1..=nrhs {
                ferr[j] = ferr[j] / colcnd;
            }
        }
    } else if rowequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[(i, j)] = mulr(r[i], x[(i, j)]);
            }
        }
        for j in 1..=nrhs {
            ferr[j] = ferr[j] / rowcnd;
        }
    }
    rwork.get_data_mut()[0] = rpvgrw;
    if *rcond < dlamch(MachineParam::Eps) {
        info = n + 1;
    }
    Ok(info)
}
