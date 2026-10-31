import sys
HEADER_GE = '''//! Expert driver for a general system of linear equations with equilibration,
//! condition estimation and error bounds (`sgesvx`, `dgesvx`, `cgesvx`,
//! `zgesvx`).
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

#![allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::cast_sign_loss, clippy::float_cmp, clippy::needless_range_loop)]

use fortran_array::prelude::*;
use num::complex::Complex;

use crate::error::{LapackError, Result};
use crate::options::{Diag, Equed, Fact, Norm, Trans, Uplo};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::geequ::{cgeequ, dgeequ, sgeequ, zgeequ};
use crate::laqge::{claqge, dlaqge, slaqge, zlaqge};
use crate::getrf::{cgetrf, dgetrf, sgetrf, zgetrf};
use crate::getrs::{cgetrs, dgetrs, sgetrs, zgetrs};
use crate::gecon::{cgecon, dgecon, sgecon, zgecon};
use crate::gerfs::{cgerfs, dgerfs, sgerfs, zgerfs};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lantr::{clantr, dlantr, slantr, zlantr};

/// `r * z` with `r` real, promoted as the reference does.
fn mulr<T: Scalar + Number>(r: T::Real, z: T) -> T {
    T::from_real(r) * z
}
'''
def ge(p,cplx):
    R='f32' if p in 'sc' else 'f64'
    T=f'Complex<{R}>' if cplx else R
    t=f'''
/// {'Complex' if cplx else 'Real'} {'Single' if R=='f32' else 'Double'} Precision implementation of gesvx
///
/// # Errors
///
/// See the module docs.
pub fn {p}gesvx(
    fact: Fact, trans: Trans, n: i32, nrhs: i32, a: &mut FortranArray<{T}>, lda: i32,
    af: &mut FortranArray<{T}>, ldaf: i32, ipiv: &mut FortranArray<i32>, equed: &mut Equed,
    r: &mut FortranArray<{R}>, c: &mut FortranArray<{R}>, b: &mut FortranArray<{T}>, ldb: i32,
    x: &mut FortranArray<{T}>, ldx: i32, rcond: &mut {R}, ferr: &mut FortranArray<{R}>,
    berr: &mut FortranArray<{R}>, work: &mut FortranArray<{T}>, {'rwork: &mut FortranArray<%s>'%R if cplx else 'iwork: &mut FortranArray<i32>'},
) -> Result<i32> {{
    let nofact = fact == Fact::NotFactored;
    let equil = fact == Fact::Equilibrate;
    let notran = trans == Trans::NoTranspose;
    let (mut rowequ, mut colequ) = (false, false);
    let (mut smlnum, mut bignum) = (0.0 as {R}, 0.0 as {R});
    let (mut rowcnd, mut colcnd, mut amax) = (0.0 as {R}, 0.0 as {R}, 0.0 as {R});
    if nofact || equil {{
        *equed = Equed::None;
    }} else {{
        rowequ = matches!(*equed, Equed::Row | Equed::Both);
        colequ = matches!(*equed, Equed::Column | Equed::Both);
        smlnum = {p if p in 'sd' else ('s' if p=='c' else 'd')}lamch(MachineParam::SafeMin);
        bignum = 1.0 / smlnum;
    }}
    let (zero, one) = (0.0 as {R}, 1.0 as {R});
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if n < 0 {{
        return bad(3, "N must be non-negative");
    }} else if nrhs < 0 {{
        return bad(4, "NRHS must be non-negative");
    }} else if lda < 1.max(n) {{
        return bad(6, "LDA must be at least max(1, N)");
    }} else if ldaf < 1.max(n) {{
        return bad(8, "LDAF must be at least max(1, N)");
    }}
    if fact == Fact::Factored && !(rowequ || colequ || *equed == Equed::None) {{
        return bad(10, "EQUED is invalid");
    }}
    if rowequ {{
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {{
            rcmin = rcmin.min(r[j]);
            rcmax = rcmax.max(r[j]);
        }}
        if rcmin <= zero {{
            return bad(11, "R must be positive");
        }} else if n > 0 {{
            rowcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        }} else {{
            rowcnd = one;
        }}
    }}
    if colequ {{
        let (mut rcmin, mut rcmax) = (bignum, zero);
        for j in 1..=n {{
            rcmin = rcmin.min(c[j]);
            rcmax = rcmax.max(c[j]);
        }}
        if rcmin <= zero {{
            return bad(12, "C must be positive");
        }} else if n > 0 {{
            colcnd = rcmin.max(smlnum) / rcmax.min(bignum);
        }} else {{
            colcnd = one;
        }}
    }}
    if ldb < 1.max(n) {{
        return bad(14, "LDB must be at least max(1, N)");
    }} else if ldx < 1.max(n) {{
        return bad(16, "LDX must be at least max(1, N)");
    }}
    if equil {{
        let infequ = {p}geequ(n, n, a, lda, r, c, &mut rowcnd, &mut colcnd, &mut amax)?;
        if infequ == 0 {{
            *equed = {p}laqge(n, n, a, lda, r, c, rowcnd, colcnd, amax);
            rowequ = matches!(*equed, Equed::Row | Equed::Both);
            colequ = matches!(*equed, Equed::Column | Equed::Both);
        }}
    }}
    if notran {{
        if rowequ {{
            for j in 1..=nrhs {{
                for i in 1..=n {{
                    b[(i, j)] = mulr(r[i], b[(i, j)]);
                }}
            }}
        }}
    }} else if colequ {{
        for j in 1..=nrhs {{
            for i in 1..=n {{
                b[(i, j)] = mulr(c[i], b[(i, j)]);
            }}
        }}
    }}
    let mut info = 0;
    if nofact || equil {{
        {p}lacpy(None, n, n, a, lda, af, ldaf);
        info = {p}getrf(n, n, af, ldaf, ipiv)?;
        if info > 0 {{
            let mut rpvgrw = {p}lantr(Norm::Max, Uplo::Upper, Diag::NonUnit, info, info, af, ldaf, {'rwork' if cplx else 'work'});
            if rpvgrw == zero {{
                rpvgrw = one;
            }} else {{
                rpvgrw = {p}lange(Norm::Max, n, info, a, lda, {'rwork' if cplx else 'work'}) / rpvgrw;
            }}
            {'rwork' if cplx else 'work'}.get_data_mut()[0] = rpvgrw;
            *rcond = zero;
            return Ok(info);
        }}
    }}
    let norm = if notran {{ Norm::One }} else {{ Norm::Inf }};
    let anorm = {p}lange(norm, n, n, a, lda, {'rwork' if cplx else 'work'});
    let mut rpvgrw = {p}lantr(Norm::Max, Uplo::Upper, Diag::NonUnit, n, n, af, ldaf, {'rwork' if cplx else 'work'});
    if rpvgrw == zero {{
        rpvgrw = one;
    }} else {{
        rpvgrw = {p}lange(Norm::Max, n, n, a, lda, {'rwork' if cplx else 'work'}) / rpvgrw;
    }}
    let (rc, _gi) = {p}gecon(norm, n, af, ldaf, anorm, work, {'rwork' if cplx else 'iwork'})?;
    *rcond = rc;
    {p}lacpy(None, n, nrhs, b, ldb, x, ldx);
    {p}getrs(trans, n, nrhs, af, ldaf, ipiv, x, ldx)?;
    {p}gerfs(trans, n, nrhs, a, lda, af, ldaf, ipiv, b, ldb, x, ldx, ferr, berr, work, {'rwork' if cplx else 'iwork'})?;
    if notran {{
        if colequ {{
            for j in 1..=nrhs {{
                for i in 1..=n {{
                    x[(i, j)] = mulr(c[i], x[(i, j)]);
                }}
            }}
            for j in 1..=nrhs {{
                ferr[j] = ferr[j] / colcnd;
            }}
        }}
    }} else if rowequ {{
        for j in 1..=nrhs {{
            for i in 1..=n {{
                x[(i, j)] = mulr(r[i], x[(i, j)]);
            }}
        }}
        for j in 1..=nrhs {{
            ferr[j] = ferr[j] / rowcnd;
        }}
    }}
    {'rwork' if cplx else 'work'}.get_data_mut()[0] = rpvgrw;
    if *rcond < {p if p in 'sd' else ('s' if p=='c' else 'd')}lamch(MachineParam::Eps) {{
        info = n + 1;
    }}
    Ok(info)
}}
'''
    return t
out=HEADER_GE
for p,c in (('s',False),('d',False),('c',True),('z',True)):
    out+=ge(p,c)
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/gesvx.rs','w').write(out)
