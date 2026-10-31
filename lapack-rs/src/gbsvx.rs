//! Expert driver for general band systems (`sgbsvx`, `dgbsvx`, `cgbsvx`, `zgbsvx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gbsvx` optionally equilibrates the band matrix, factors it with
//! [`crate::gbtrf`], estimates its condition number, solves the system and
//! refines the solution with error bounds.
//!
//! # Arguments
//! - `fact`, `trans`, `n`, `kl`, `ku`, `nrhs`: What to do and the shape.
//! - `ab`, `ldab`, `afb`, `ldafb`, `ipiv`: The band matrix and its factors.
//! - `equed`, `r`, `c`: The equilibration state and scale factors.
//! - `b`, `ldb`, `x`, `ldx`: The right hand sides and the solution.
//! - `rcond`, `ferr`, `berr`: `[out]` the condition estimate and the bounds.
//! - `work` (`3n` real / `2n` complex), `iwork` (`n`, real) / `rwork` (`n`,
//!   complex); the reciprocal pivot growth is returned in the first entry of
//!   the real work array.
//!
//! # Errors
//! Validates `fact` (1), `n` (3), `kl` (4), `ku` (5), `nrhs` (6), `ldab` (8),
//! `ldafb` (10), `equed` (12), `r` (13), `c` (14), `ldb` (16), `ldx` (18).
//!
//! # Returns
//! `Ok(info)`: `i` if `U(i,i)` is zero, `n + 1` if `rcond` is below machine
//! epsilon.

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
use crate::gbcon::{cgbcon, dgbcon, sgbcon, zgbcon};
use crate::gbequ::{cgbequ, dgbequ, sgbequ, zgbequ};
use crate::gbrfs::{cgbrfs, dgbrfs, sgbrfs, zgbrfs};
use crate::gbtrf::{cgbtrf, dgbtrf, sgbtrf, zgbtrf};
use crate::gbtrs::{cgbtrs, dgbtrs, sgbtrs, zgbtrs};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::langb::{clangb, dlangb, slangb, zlangb};
use crate::lantb::{clantb, dlantb, slantb, zlantb};
use crate::laqgb::{claqgb, dlaqgb, slaqgb, zlaqgb};
use crate::options::{Diag, Equed, Fact, Norm, Trans, Uplo};

/// A column-major copy of `data[off..]` with `cols` columns of height
/// `ld` (zero padded past the end), for passing a sub-array to a norm.
fn sub_array<T: Number>(data: &[T], off: usize, ld: usize, cols: usize) -> FortranArray<T> {
    let mut v = vec![T::zero(); ld * cols.max(1)];
    let end = data.len().min(off + v.len());
    v[..end - off].copy_from_slice(&data[off..end]);
    FortranArray::new(&v, &[ld, cols.max(1)])
}

macro_rules! gbsvx_impl {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $equ:ident, $laq:ident, $trf:ident, $trs:ident,
     $con:ident, $rfs:ident, $langb:ident, $lantb:ident, $lacpy:ident, $lamch:ident,
     $work:ident, ($ex:ident : $ext:ty), $rw:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            fact: Fact, trans: Trans, n: i32, kl: i32, ku: i32, nrhs: i32, ab: &mut FortranArray<$t>, ldab: i32,
            afb: &mut FortranArray<$t>, ldafb: i32, ipiv: &mut FortranArray<i32>, equed: &mut Equed,
            r: &mut FortranArray<$r>, c: &mut FortranArray<$r>, b: &mut FortranArray<$t>, ldb: i32,
            x: &mut FortranArray<$t>, ldx: i32, rcond: &mut $r, ferr: &mut FortranArray<$r>,
            berr: &mut FortranArray<$r>, $work: &mut FortranArray<$t>, $ex: &mut FortranArray<$ext>,
        ) -> Result<i32> {
            let nofact = fact == Fact::NotFactored;
            let equil = fact == Fact::Equilibrate;
            let notran = trans == Trans::NoTranspose;
            let (mut rowequ, mut colequ) = (false, false);
            let (mut smlnum, mut bignum) = (0.0 as $r, 0.0 as $r);
            let (mut rowcnd, mut colcnd, mut amax) = (0.0 as $r, 0.0 as $r, 0.0 as $r);
            if nofact || equil {
                *equed = Equed::None;
            } else {
                rowequ = matches!(*equed, Equed::Row | Equed::Both);
                colequ = matches!(*equed, Equed::Column | Equed::Both);
                smlnum = $lamch(MachineParam::SafeMin);
                bignum = 1.0 / smlnum;
            }
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if kl < 0 {
                return bad(4, "KL must be non-negative");
            } else if ku < 0 {
                return bad(5, "KU must be non-negative");
            } else if nrhs < 0 {
                return bad(6, "NRHS must be non-negative");
            } else if ldab < kl + ku + 1 {
                return bad(8, "LDAB must be at least KL + KU + 1");
            } else if ldafb < 2 * kl + ku + 1 {
                return bad(10, "LDAFB must be at least 2*KL + KU + 1");
            }
            if fact == Fact::Factored && !(rowequ || colequ || *equed == Equed::None) {
                return bad(12, "EQUED is invalid");
            }
            if rowequ {
                let (mut rcmin, mut rcmax) = (bignum, zero);
                for j in 1..=n {
                    rcmin = rcmin.min(r[j]);
                    rcmax = rcmax.max(r[j]);
                }
                if rcmin <= zero {
                    return bad(13, "R must be positive");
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
                    return bad(14, "C must be positive");
                } else if n > 0 {
                    colcnd = rcmin.max(smlnum) / rcmax.min(bignum);
                } else {
                    colcnd = one;
                }
            }
            if ldb < 1.max(n) {
                return bad(16, "LDB must be at least max(1, N)");
            } else if ldx < 1.max(n) {
                return bad(18, "LDX must be at least max(1, N)");
            }
            if equil {
                let infequ = $equ(n, n, kl, ku, ab, ldab, r, c, &mut rowcnd, &mut colcnd, &mut amax)?;
                if infequ == 0 {
                    *equed = $laq(n, n, kl, ku, ab, ldab, r, c, rowcnd, colcnd, amax);
                    rowequ = matches!(*equed, Equed::Row | Equed::Both);
                    colequ = matches!(*equed, Equed::Column | Equed::Both);
                }
            }
            if notran {
                if rowequ {
                    for j in 1..=nrhs {
                        for i in 1..=n {
                            b[(i, j)] = <$t as Scalar>::from_real(r[i]) * b[(i, j)];
                        }
                    }
                }
            } else if colequ {
                for j in 1..=nrhs {
                    for i in 1..=n {
                        b[(i, j)] = <$t as Scalar>::from_real(c[i]) * b[(i, j)];
                    }
                }
            }
            let (nu, klu, kuu, ldabu, ldafbu) = (n as usize, kl as usize, ku as usize, ldab as usize, ldafb as usize);
            let mut info = 0;
            if nofact || equil {
                for j in 1..=nu {
                    let j1 = 1.max(j.saturating_sub(kuu));
                    let j2 = nu.min(j + klu);
                    let src = (kuu + j1 - j) + (j - 1) * ldabu;
                    let dst = (klu + kuu + j1 - j) + (j - 1) * ldafbu;
                    let len = j2 - j1 + 1;
                    let tmp: Vec<$t> = ab.get_data()[src..src + len].to_vec();
                    afb.get_data_mut()[dst..dst + len].copy_from_slice(&tmp);
                }
                info = $trf(n, n, kl, ku, afb, ldafb, ipiv)?;
                if info > 0 {
                    let mut anorm = zero;
                    let iu = info as usize;
                    for j in 1..=iu {
                        let lo = (kuu + 2).saturating_sub(j).max(1);
                        for i in lo..=(nu + kuu + 1 - j).min(klu + kuu + 1) {
                            anorm = anorm.max(<$t as Scalar>::modulus(ab.get_data()[(i - 1) + (j - 1) * ldabu]));
                        }
                    }
                    let off = 1.max((klu + kuu + 2).saturating_sub(iu)) - 1;
                    let sub = sub_array(afb.get_data(), off, ldafbu, iu);
                    let mut rpvgrw = $lantb(
                        Norm::Max, Uplo::Upper, Diag::NonUnit, info, (info - 1).min(kl + ku), &sub, ldafb, $rw,
                    );
                    if rpvgrw == zero {
                        rpvgrw = one;
                    } else {
                        rpvgrw = anorm / rpvgrw;
                    }
                    $rw.get_data_mut()[0] = rpvgrw;
                    *rcond = zero;
                    return Ok(info);
                }
            }
            let norm = if notran { Norm::One } else { Norm::Inf };
            let anorm = $langb(norm, n, kl, ku, ab, ldab, $rw);
            let mut rpvgrw = $lantb(Norm::Max, Uplo::Upper, Diag::NonUnit, n, kl + ku, afb, ldafb, $rw);
            if rpvgrw == zero {
                rpvgrw = one;
            } else {
                rpvgrw = $langb(Norm::Max, n, kl, ku, ab, ldab, $rw) / rpvgrw;
            }
            *rcond = $con(norm, n, kl, ku, afb, ldafb, ipiv, anorm, $work, $ex)?;
            $lacpy(None, n, nrhs, b, ldb, x, ldx);
            $trs(trans, n, kl, ku, nrhs, afb, ldafb, ipiv, x, ldx)?;
            $rfs(trans, n, kl, ku, nrhs, ab, ldab, afb, ldafb, ipiv, b, ldb, x, ldx, ferr, berr, $work, $ex)?;
            if notran {
                if colequ {
                    for j in 1..=nrhs {
                        for i in 1..=n {
                            x[(i, j)] = <$t as Scalar>::from_real(c[i]) * x[(i, j)];
                        }
                    }
                    for j in 1..=nrhs {
                        ferr[j] = ferr[j] / colcnd;
                    }
                }
            } else if rowequ {
                for j in 1..=nrhs {
                    for i in 1..=n {
                        x[(i, j)] = <$t as Scalar>::from_real(r[i]) * x[(i, j)];
                    }
                }
                for j in 1..=nrhs {
                    ferr[j] = ferr[j] / rowcnd;
                }
            }
            if *rcond < $lamch(MachineParam::Eps) {
                info = n + 1;
            }
            $rw.get_data_mut()[0] = rpvgrw;
            Ok(info)
        }
    };
}

gbsvx_impl!(
    /// Real Single Precision implementation of gbsvx
    sgbsvx, f32, f32, sgbequ, slaqgb, sgbtrf, sgbtrs, sgbcon, sgbrfs, slangb, slantb, slacpy, slamch,
    work, (iwork: i32), work
);
gbsvx_impl!(
    /// Real Double Precision implementation of gbsvx
    dgbsvx, f64, f64, dgbequ, dlaqgb, dgbtrf, dgbtrs, dgbcon, dgbrfs, dlangb, dlantb, dlacpy, dlamch,
    work, (iwork: i32), work
);
gbsvx_impl!(
    /// Complex Single Precision implementation of gbsvx
    cgbsvx, Complex<f32>, f32, cgbequ, claqgb, cgbtrf, cgbtrs, cgbcon, cgbrfs, clangb, clantb, clacpy, slamch,
    work, (rwork: f32), rwork
);
gbsvx_impl!(
    /// Complex Double Precision implementation of gbsvx
    zgbsvx, Complex<f64>, f64, zgbequ, zlaqgb, zgbtrf, zgbtrs, zgbcon, zgbrfs, zlangb, zlantb, zlacpy, dlamch,
    work, (rwork: f64), rwork
);
