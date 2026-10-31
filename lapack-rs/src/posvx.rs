//! Expert driver for positive definite systems (`sposvx`, `dposvx`, `cposvx`, `zposvx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `posvx` solves `A·X = B`: optionally equilibrates `A` ([`crate::poequ`],
//! [`crate::laqsy`]), factors it ([`crate::potrf`]), estimates its condition
//! ([`crate::pocon`]), solves ([`crate::potrs`]) and refines the solution with
//! error bounds ([`crate::porfs`]).
//!
//! # Arguments
//! - `fact`, `uplo`, `n`, `nrhs`, `a`, `lda`, `af`, `ldaf`: As for the
//!   building blocks.
//! - `equed`: `[in,out]` `true` if the matrix was equilibrated (`EQUED = 'Y'`);
//!   `s`: the scale factors.
//! - `b`, `ldb`, `x`, `ldx`, `rcond`, `ferr`, `berr`: The right hand sides, the
//!   solution and the condition / error estimates.
//! - `work`, `iwork` (real) / `rwork` (complex): Workspace.
//!
//! # Errors
//! Validates `n` (3), `nrhs` (4), `lda` (6), `ldaf` (8), `equed` (9), `s`
//! (10), `ldb` (12) and `ldx` (14).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i <= n` if the leading minor of order `i`
//! is not positive definite; `Ok(n + 1)` if `A` is singular to working
//! precision.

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
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhe::{clanhe, zlanhe};
use crate::lansy::{dlansy, slansy};
use crate::laqsy::{claqhe, dlaqsy, slaqsy, zlaqhe};
use crate::options::{Fact, Norm, Uplo};
use crate::pocon::{cpocon, dpocon, spocon, zpocon};
use crate::poequ::{cpoequ, dpoequ, spoequ, zpoequ};
use crate::porfs::{cporfs, dporfs, sporfs, zporfs};
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::potrs::{cpotrs, dpotrs, spotrs, zpotrs};

/// `s * z` with `s` real, promoted as the reference does.
fn mulr<T: Scalar + Number>(s: T::Real, z: T) -> T {
    T::from_real(s) * z
}

/// Real Single Precision implementation of posvx
///
/// # Errors
///
/// See the module docs.
pub fn sposvx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<f32>,
    lda: i32,
    af: &mut FortranArray<f32>,
    ldaf: i32,
    equed: &mut bool,
    s: &mut FortranArray<f32>,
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
    let mut rcequ = false;
    let (mut smlnum, mut bignum) = (0.0 as f32, 0.0 as f32);
    let (mut scond, mut amax) = (0.0 as f32, 0.0 as f32);
    if nofact || equil {
        *equed = false;
    } else {
        rcequ = *equed;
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
    if rcequ {
        let (mut smin, mut smax) = (bignum, zero);
        for j in 1..=n {
            smin = smin.min(s[j]);
            smax = smax.max(s[j]);
        }
        if smin <= zero {
            return bad(10, "S must be positive");
        } else if n > 0 {
            scond = smin.max(smlnum) / smax.min(bignum);
        } else {
            scond = one;
        }
    }
    if ldb < 1.max(n) {
        return bad(12, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(14, "LDX must be at least max(1, N)");
    }
    if equil {
        let infequ = spoequ(n, a, lda, s, &mut scond, &mut amax)?;
        if infequ == 0 {
            *equed = slaqsy(uplo, n, a, lda, s, scond, amax);
            rcequ = *equed;
        }
    }
    if rcequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[(i, j)] = mulr(s[i], b[(i, j)]);
            }
        }
    }
    let mut info = 0;
    if nofact || equil {
        slacpy(Some(uplo), n, n, a, lda, af, ldaf);
        info = spotrf(uplo, n, af, ldaf)?;
        if info > 0 {
            *rcond = zero;
            return Ok(info);
        }
    }
    let anorm = slansy(Norm::One, uplo, n, a, lda, work);
    *rcond = spocon(uplo, n, af, ldaf, anorm, work, iwork)?;
    slacpy(None, n, nrhs, b, ldb, x, ldx);
    spotrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
    sporfs(
        uplo, n, nrhs, a, lda, af, ldaf, b, ldb, x, ldx, ferr, berr, work, iwork,
    )?;
    if rcequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[(i, j)] = mulr(s[i], x[(i, j)]);
            }
        }
        for j in 1..=nrhs {
            ferr[j] = ferr[j] / scond;
        }
    }
    if *rcond < slamch(MachineParam::Eps) {
        info = n + 1;
    }
    Ok(info)
}

/// Real Double Precision implementation of posvx
///
/// # Errors
///
/// See the module docs.
pub fn dposvx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<f64>,
    lda: i32,
    af: &mut FortranArray<f64>,
    ldaf: i32,
    equed: &mut bool,
    s: &mut FortranArray<f64>,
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
    let mut rcequ = false;
    let (mut smlnum, mut bignum) = (0.0 as f64, 0.0 as f64);
    let (mut scond, mut amax) = (0.0 as f64, 0.0 as f64);
    if nofact || equil {
        *equed = false;
    } else {
        rcequ = *equed;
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
    if rcequ {
        let (mut smin, mut smax) = (bignum, zero);
        for j in 1..=n {
            smin = smin.min(s[j]);
            smax = smax.max(s[j]);
        }
        if smin <= zero {
            return bad(10, "S must be positive");
        } else if n > 0 {
            scond = smin.max(smlnum) / smax.min(bignum);
        } else {
            scond = one;
        }
    }
    if ldb < 1.max(n) {
        return bad(12, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(14, "LDX must be at least max(1, N)");
    }
    if equil {
        let infequ = dpoequ(n, a, lda, s, &mut scond, &mut amax)?;
        if infequ == 0 {
            *equed = dlaqsy(uplo, n, a, lda, s, scond, amax);
            rcequ = *equed;
        }
    }
    if rcequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[(i, j)] = mulr(s[i], b[(i, j)]);
            }
        }
    }
    let mut info = 0;
    if nofact || equil {
        dlacpy(Some(uplo), n, n, a, lda, af, ldaf);
        info = dpotrf(uplo, n, af, ldaf)?;
        if info > 0 {
            *rcond = zero;
            return Ok(info);
        }
    }
    let anorm = dlansy(Norm::One, uplo, n, a, lda, work);
    *rcond = dpocon(uplo, n, af, ldaf, anorm, work, iwork)?;
    dlacpy(None, n, nrhs, b, ldb, x, ldx);
    dpotrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
    dporfs(
        uplo, n, nrhs, a, lda, af, ldaf, b, ldb, x, ldx, ferr, berr, work, iwork,
    )?;
    if rcequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[(i, j)] = mulr(s[i], x[(i, j)]);
            }
        }
        for j in 1..=nrhs {
            ferr[j] = ferr[j] / scond;
        }
    }
    if *rcond < dlamch(MachineParam::Eps) {
        info = n + 1;
    }
    Ok(info)
}

/// Complex Single Precision implementation of posvx
///
/// # Errors
///
/// See the module docs.
pub fn cposvx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<Complex<f32>>,
    lda: i32,
    af: &mut FortranArray<Complex<f32>>,
    ldaf: i32,
    equed: &mut bool,
    s: &mut FortranArray<f32>,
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
    let mut rcequ = false;
    let (mut smlnum, mut bignum) = (0.0 as f32, 0.0 as f32);
    let (mut scond, mut amax) = (0.0 as f32, 0.0 as f32);
    if nofact || equil {
        *equed = false;
    } else {
        rcequ = *equed;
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
    if rcequ {
        let (mut smin, mut smax) = (bignum, zero);
        for j in 1..=n {
            smin = smin.min(s[j]);
            smax = smax.max(s[j]);
        }
        if smin <= zero {
            return bad(10, "S must be positive");
        } else if n > 0 {
            scond = smin.max(smlnum) / smax.min(bignum);
        } else {
            scond = one;
        }
    }
    if ldb < 1.max(n) {
        return bad(12, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(14, "LDX must be at least max(1, N)");
    }
    if equil {
        let infequ = cpoequ(n, a, lda, s, &mut scond, &mut amax)?;
        if infequ == 0 {
            *equed = claqhe(uplo, n, a, lda, s, scond, amax);
            rcequ = *equed;
        }
    }
    if rcequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[(i, j)] = mulr(s[i], b[(i, j)]);
            }
        }
    }
    let mut info = 0;
    if nofact || equil {
        clacpy(Some(uplo), n, n, a, lda, af, ldaf);
        info = cpotrf(uplo, n, af, ldaf)?;
        if info > 0 {
            *rcond = zero;
            return Ok(info);
        }
    }
    let anorm = clanhe(Norm::One, uplo, n, a, lda, rwork);
    *rcond = cpocon(uplo, n, af, ldaf, anorm, work, rwork)?;
    clacpy(None, n, nrhs, b, ldb, x, ldx);
    cpotrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
    cporfs(
        uplo, n, nrhs, a, lda, af, ldaf, b, ldb, x, ldx, ferr, berr, work, rwork,
    )?;
    if rcequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[(i, j)] = mulr(s[i], x[(i, j)]);
            }
        }
        for j in 1..=nrhs {
            ferr[j] = ferr[j] / scond;
        }
    }
    if *rcond < slamch(MachineParam::Eps) {
        info = n + 1;
    }
    Ok(info)
}

/// Complex Double Precision implementation of posvx
///
/// # Errors
///
/// See the module docs.
pub fn zposvx(
    fact: Fact,
    uplo: Uplo,
    n: i32,
    nrhs: i32,
    a: &mut FortranArray<Complex<f64>>,
    lda: i32,
    af: &mut FortranArray<Complex<f64>>,
    ldaf: i32,
    equed: &mut bool,
    s: &mut FortranArray<f64>,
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
    let mut rcequ = false;
    let (mut smlnum, mut bignum) = (0.0 as f64, 0.0 as f64);
    let (mut scond, mut amax) = (0.0 as f64, 0.0 as f64);
    if nofact || equil {
        *equed = false;
    } else {
        rcequ = *equed;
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
    if rcequ {
        let (mut smin, mut smax) = (bignum, zero);
        for j in 1..=n {
            smin = smin.min(s[j]);
            smax = smax.max(s[j]);
        }
        if smin <= zero {
            return bad(10, "S must be positive");
        } else if n > 0 {
            scond = smin.max(smlnum) / smax.min(bignum);
        } else {
            scond = one;
        }
    }
    if ldb < 1.max(n) {
        return bad(12, "LDB must be at least max(1, N)");
    } else if ldx < 1.max(n) {
        return bad(14, "LDX must be at least max(1, N)");
    }
    if equil {
        let infequ = zpoequ(n, a, lda, s, &mut scond, &mut amax)?;
        if infequ == 0 {
            *equed = zlaqhe(uplo, n, a, lda, s, scond, amax);
            rcequ = *equed;
        }
    }
    if rcequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[(i, j)] = mulr(s[i], b[(i, j)]);
            }
        }
    }
    let mut info = 0;
    if nofact || equil {
        zlacpy(Some(uplo), n, n, a, lda, af, ldaf);
        info = zpotrf(uplo, n, af, ldaf)?;
        if info > 0 {
            *rcond = zero;
            return Ok(info);
        }
    }
    let anorm = zlanhe(Norm::One, uplo, n, a, lda, rwork);
    *rcond = zpocon(uplo, n, af, ldaf, anorm, work, rwork)?;
    zlacpy(None, n, nrhs, b, ldb, x, ldx);
    zpotrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
    zporfs(
        uplo, n, nrhs, a, lda, af, ldaf, b, ldb, x, ldx, ferr, berr, work, rwork,
    )?;
    if rcequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[(i, j)] = mulr(s[i], x[(i, j)]);
            }
        }
        for j in 1..=nrhs {
            ferr[j] = ferr[j] / scond;
        }
    }
    if *rcond < dlamch(MachineParam::Eps) {
        info = n + 1;
    }
    Ok(info)
}
