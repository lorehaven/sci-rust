//! Expert driver for positive definite band systems (`pbsvx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pbsvx` optionally equilibrates the band matrix, factors it with
//! [`crate::pbtrf`], estimates its condition number, solves the system and
//! refines the solution with error bounds.
//!
//! # Arguments
//! - `fact`, `uplo`, `n`, `kd`, `nrhs`: What to do and the shape.
//! - `ab`, `ldab`, `afb`, `ldafb`: The band matrix and its factor.
//! - `equed`: `[in,out]` `true` if the matrix was equilibrated; `s`: the scale
//!   factors.
//! - `b`, `ldb`, `x`, `ldx`: The right hand sides and the solution.
//! - `rcond`, `ferr`, `berr`: `[out]` the condition estimate and the bounds.
//! - `work` (`3n` real / `2n` complex), `iwork` (`n`, real) / `rwork` (`n`,
//!   complex).
//!
//! # Errors
//! Validates `fact` (1), `n` (3), `kd` (4), `nrhs` (5), `ldab` (7), `ldafb` (9),
//! `equed` (10), `s` (11), `ldb` (13) and `ldx` (15).
//!
//! # Returns
//! `Ok(info)`: `i` if the leading minor of order `i` is not positive
//! definite, `n + 1` if `rcond` is below machine epsilon.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhb::{clanhb, zlanhb};
use crate::lansb::{dlansb, slansb};
use crate::laqsb::{claqhb, dlaqsb, slaqsb, zlaqhb};
use crate::options::{Fact, Norm, Uplo};
use crate::pbcon::{cpbcon, dpbcon, spbcon, zpbcon};
use crate::pbequ::{cpbequ, dpbequ, spbequ, zpbequ};
use crate::pbrfs::{cpbrfs, dpbrfs, spbrfs, zpbrfs};
use crate::pbtrf::{cpbtrf, dpbtrf, spbtrf, zpbtrf};
use crate::pbtrs::{cpbtrs, dpbtrs, spbtrs, zpbtrs};

macro_rules! pbsvx_impl {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $equ:ident, $laq:ident, $trf:ident, $trs:ident, $con:ident,
     $rfs:ident, $lan:ident, $lacpy:ident, $lamch:ident, $work:ident, ($ex:ident : $ext:ty), $rw:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            fact: Fact, uplo: Uplo, n: i32, kd: i32, nrhs: i32, ab: &mut FortranArray<$t>, ldab: i32,
            afb: &mut FortranArray<$t>, ldafb: i32, equed: &mut bool, s: &mut FortranArray<$r>,
            b: &mut FortranArray<$t>, ldb: i32, x: &mut FortranArray<$t>, ldx: i32, rcond: &mut $r,
            ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>, $work: &mut FortranArray<$t>,
            $ex: &mut FortranArray<$ext>,
        ) -> Result<i32> {
            let nofact = fact == Fact::NotFactored;
            let equil = fact == Fact::Equilibrate;
            let upper = uplo == Uplo::Upper;
            let (mut rcequ, mut smlnum, mut bignum) = (false, 0.0 as $r, 0.0 as $r);
            let mut scond = 0.0 as $r;
            let mut amax = 0.0 as $r;
            if nofact || equil {
                *equed = false;
            } else {
                rcequ = *equed;
                smlnum = $lamch(MachineParam::SafeMin);
                bignum = 1.0 / smlnum;
            }
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if kd < 0 {
                return bad(4, "KD must be non-negative");
            } else if nrhs < 0 {
                return bad(5, "NRHS must be non-negative");
            } else if ldab < kd + 1 {
                return bad(7, "LDAB must be at least KD + 1");
            } else if ldafb < kd + 1 {
                return bad(9, "LDAFB must be at least KD + 1");
            }
            if rcequ {
                let (mut smin, mut smax) = (bignum, zero);
                for j in 1..=n {
                    smin = smin.min(s[j]);
                    smax = smax.max(s[j]);
                }
                if smin <= zero {
                    return bad(11, "S must be positive");
                } else if n > 0 {
                    scond = smin.max(smlnum) / smax.min(bignum);
                } else {
                    scond = one;
                }
            }
            if ldb < 1.max(n) {
                return bad(13, "LDB must be at least max(1, N)");
            } else if ldx < 1.max(n) {
                return bad(15, "LDX must be at least max(1, N)");
            }
            if equil {
                let infequ = $equ(uplo, n, kd, ab, ldab, s, &mut scond, &mut amax)?;
                if infequ == 0 {
                    *equed = $laq(uplo, n, kd, ab, ldab, s, scond, amax);
                    rcequ = *equed;
                }
            }
            if rcequ {
                for j in 1..=nrhs {
                    for i in 1..=n {
                        b[(i, j)] = <$t as Scalar>::from_real(s[i]) * b[(i, j)];
                    }
                }
            }
            let (nu, kdu, ldabu, ldafbu) = (n as usize, kd as usize, ldab as usize, ldafb as usize);
            if nofact || equil {
                for j in 1..=nu {
                    let (src, dst, len) = if upper {
                        let j1 = 1.max(j.saturating_sub(kdu));
                        let o = kdu + j1 - j;
                        (o + (j - 1) * ldabu, o + (j - 1) * ldafbu, j - j1 + 1)
                    } else {
                        let j2 = nu.min(j + kdu);
                        ((j - 1) * ldabu, (j - 1) * ldafbu, j2 - j + 1)
                    };
                    let tmp: Vec<$t> = ab.get_data()[src..src + len].to_vec();
                    afb.get_data_mut()[dst..dst + len].copy_from_slice(&tmp);
                }
                let info = $trf(uplo, n, kd, afb, ldafb)?;
                if info > 0 {
                    *rcond = zero;
                    return Ok(info);
                }
            }
            let anorm = $lan(Norm::One, uplo, n, kd, ab, ldab, $rw);
            *rcond = $con(uplo, n, kd, afb, ldafb, anorm, $work, $ex)?;
            $lacpy(None, n, nrhs, b, ldb, x, ldx);
            $trs(uplo, n, kd, nrhs, afb, ldafb, x, ldx)?;
            $rfs(uplo, n, kd, nrhs, ab, ldab, afb, ldafb, b, ldb, x, ldx, ferr, berr, $work, $ex)?;
            if rcequ {
                for j in 1..=nrhs {
                    for i in 1..=n {
                        x[(i, j)] = <$t as Scalar>::from_real(s[i]) * x[(i, j)];
                    }
                }
                for j in 1..=nrhs {
                    ferr[j] = ferr[j] / scond;
                }
            }
            if *rcond < $lamch(MachineParam::Eps) {
                return Ok(n + 1);
            }
            Ok(0)
        }
    };
}

pbsvx_impl!(
    /// Real Single Precision implementation of pbsvx
    spbsvx, f32, f32, spbequ, slaqsb, spbtrf, spbtrs, spbcon, spbrfs, slansb, slacpy, slamch,
    work, (iwork: i32), work
);
pbsvx_impl!(
    /// Real Double Precision implementation of pbsvx
    dpbsvx, f64, f64, dpbequ, dlaqsb, dpbtrf, dpbtrs, dpbcon, dpbrfs, dlansb, dlacpy, dlamch,
    work, (iwork: i32), work
);
pbsvx_impl!(
    /// Complex Single Precision implementation of pbsvx
    cpbsvx, Complex<f32>, f32, cpbequ, claqhb, cpbtrf, cpbtrs, cpbcon, cpbrfs, clanhb, clacpy, slamch,
    work, (rwork: f32), rwork
);
pbsvx_impl!(
    /// Complex Double Precision implementation of pbsvx
    zpbsvx, Complex<f64>, f64, zpbequ, zlaqhb, zpbtrf, zpbtrs, zpbcon, zpbrfs, zlanhb, zlacpy, dlamch,
    work, (rwork: f64), rwork
);
