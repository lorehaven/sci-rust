HEADER = '''//! Expert driver for a symmetric (Hermitian) positive definite system with
//! equilibration, condition estimation and error bounds (`sposvx`, `dposvx`,
//! `cposvx`, `zposvx`).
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

#![allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::cast_sign_loss, clippy::float_cmp, clippy::fn_params_excessive_bools)]

use fortran_array::prelude::*;
use num::complex::Complex;

use crate::error::{LapackError, Result};
use crate::options::{Fact, Norm, Uplo};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::poequ::{cpoequ, dpoequ, spoequ, zpoequ};
use crate::laqsy::{claqhe, dlaqsy, slaqsy, zlaqhe};
use crate::potrf::{cpotrf, dpotrf, spotrf, zpotrf};
use crate::potrs::{cpotrs, dpotrs, spotrs, zpotrs};
use crate::pocon::{cpocon, dpocon, spocon, zpocon};
use crate::porfs::{cporfs, dporfs, sporfs, zporfs};
use crate::lansy::{dlansy, slansy};
use crate::lanhe::{clanhe, zlanhe};

/// `s * z` with `s` real, promoted as the reference does.
fn mulr<T: Scalar + Number>(s: T::Real, z: T) -> T {
    T::from_real(s) * z
}
'''
def po(p,cplx):
    R='f32' if p in 'sc' else 'f64'
    T=f'Complex<{R}>' if cplx else R
    lam=('s' if p in 'sc' else 'd')+'lamch'
    laq=f'{p}laqhe' if cplx else f'{p}laqsy'
    lan=f'{p}lanhe' if cplx else f'{p}lansy'
    W2='rwork' if cplx else 'iwork'
    NW='rwork' if cplx else 'work'
    return f'''
/// {'Complex' if cplx else 'Real'} {'Single' if R=='f32' else 'Double'} Precision implementation of posvx
///
/// # Errors
///
/// See the module docs.
pub fn {p}posvx(
    fact: Fact, uplo: Uplo, n: i32, nrhs: i32, a: &mut FortranArray<{T}>, lda: i32,
    af: &mut FortranArray<{T}>, ldaf: i32, equed: &mut bool, s: &mut FortranArray<{R}>,
    b: &mut FortranArray<{T}>, ldb: i32, x: &mut FortranArray<{T}>, ldx: i32, rcond: &mut {R},
    ferr: &mut FortranArray<{R}>, berr: &mut FortranArray<{R}>, work: &mut FortranArray<{T}>,
    {W2}: &mut FortranArray<{R if cplx else 'i32'}>,
) -> Result<i32> {{
    let nofact = fact == Fact::NotFactored;
    let equil = fact == Fact::Equilibrate;
    let mut rcequ = false;
    let (mut smlnum, mut bignum) = (0.0 as {R}, 0.0 as {R});
    let (mut scond, mut amax) = (0.0 as {R}, 0.0 as {R});
    if nofact || equil {{
        *equed = false;
    }} else {{
        rcequ = *equed;
        smlnum = {lam}(MachineParam::SafeMin);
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
    if rcequ {{
        let (mut smin, mut smax) = (bignum, zero);
        for j in 1..=n {{
            smin = smin.min(s[j]);
            smax = smax.max(s[j]);
        }}
        if smin <= zero {{
            return bad(10, "S must be positive");
        }} else if n > 0 {{
            scond = smin.max(smlnum) / smax.min(bignum);
        }} else {{
            scond = one;
        }}
    }}
    if ldb < 1.max(n) {{
        return bad(12, "LDB must be at least max(1, N)");
    }} else if ldx < 1.max(n) {{
        return bad(14, "LDX must be at least max(1, N)");
    }}
    if equil {{
        let infequ = {p}poequ(n, a, lda, s, &mut scond, &mut amax)?;
        if infequ == 0 {{
            *equed = {laq}(uplo, n, a, lda, s, scond, amax);
            rcequ = *equed;
        }}
    }}
    if rcequ {{
        for j in 1..=nrhs {{
            for i in 1..=n {{
                b[(i, j)] = mulr(s[i], b[(i, j)]);
            }}
        }}
    }}
    let mut info = 0;
    if nofact || equil {{
        {p}lacpy(Some(uplo), n, n, a, lda, af, ldaf);
        info = {p}potrf(uplo, n, af, ldaf)?;
        if info > 0 {{
            *rcond = zero;
            return Ok(info);
        }}
    }}
    let anorm = {lan}(Norm::One, uplo, n, a, lda, {NW});
    *rcond = {p}pocon(uplo, n, af, ldaf, anorm, work, {W2})?;
    {p}lacpy(None, n, nrhs, b, ldb, x, ldx);
    {p}potrs(uplo, n, nrhs, af, ldaf, x, ldx)?;
    {p}porfs(uplo, n, nrhs, a, lda, af, ldaf, b, ldb, x, ldx, ferr, berr, work, {W2})?;
    if rcequ {{
        for j in 1..=nrhs {{
            for i in 1..=n {{
                x[(i, j)] = mulr(s[i], x[(i, j)]);
            }}
        }}
        for j in 1..=nrhs {{
            ferr[j] = ferr[j] / scond;
        }}
    }}
    if *rcond < {lam}(MachineParam::Eps) {{
        info = n + 1;
    }}
    Ok(info)
}}
'''
out=HEADER
for p,c in (('s',False),('d',False),('c',True),('z',True)):
    out+=po(p,c)
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/posvx.rs','w').write(out)
