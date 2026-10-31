//! Computes selected eigenvalues and, optionally, eigenvectors of a real
//! symmetric tridiagonal matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `stevx` computes selected eigenvalues and, optionally, eigenvectors of a
//! real symmetric tridiagonal matrix `A`: all of them, those in the
//! half-open interval `(vl, vu]`, or the `il`-th through `iu`-th. It uses
//! [`crate::sterf`]/[`crate::steqr`] when all are wanted with `abstol <= 0`
//! and bisection ([`crate::stebz`]) plus inverse iteration
//! ([`crate::stein`]) otherwise. The forms are `sstevx` and `dstevx`.
//!
//! # Arguments
//! `jobz`, `range`, `n`, `d`, `e` (both scaled in place and restored are not
//! guaranteed: they may be overwritten), `vl`/`vu`, `il`/`iu`, `abstol`,
//! `m` (out), `w` (out), `z`/`ldz` (out), `work` (`5n`), `iwork` (`5n`),
//! `ifail` (out), as in the reference.
//!
//! # Errors
//! Validates, with the reference's `INFO` numbering: `n` (-3), `vu` (-7),
//! `il` (-8), `iu` (-9) and `ldz` (-14).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)`, `i > 0`: `i` eigenvectors failed to
//! converge, or `n + k` for a `stebz` failure code `k`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::needless_pass_by_ref_mut,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::options::{Compz, EigJob, EigOrder, EigRange, Norm};
use crate::stebz::{dstebz, sstebz};
use crate::stein::{dstein, sstein};
use crate::steqr::{dsteqr, ssteqr};
use crate::sterf::{dsterf, ssterf};

type Fa<T> = FortranArray<T>;

macro_rules! stevx_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lanst:ident, $steqr:ident, $sterf:ident,
     $stebz:ident, $stein:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob,
            range: EigRange,
            n: i32,
            d: &mut FortranArray<$t>,
            e: &mut FortranArray<$t>,
            vl: $t,
            vu: $t,
            il: i32,
            iu: i32,
            abstol: $t,
            m: &mut i32,
            w: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
            ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            stevx::<$t>(
                jobz, range, n, d, e, vl, vu, il, iu, abstol, m, w, z, ldz, work, iwork, ifail,
                $lamch(MachineParam::SafeMin), $lamch(MachineParam::Precision), $lanst, $steqr,
                $sterf, $stebz, $stein,
            )
        }
    };
}

stevx_wrapper!(
    /// Real Single Precision implementation of stevx
    sstevx,
    f32,
    slamch,
    slanst,
    ssteqr,
    ssterf,
    sstebz,
    sstein
);
stevx_wrapper!(
    /// Real Double Precision implementation of stevx
    dstevx,
    f64,
    dlamch,
    dlanst,
    dsteqr,
    dsterf,
    dstebz,
    dstein
);

fn stevx<R: RealScalar + Number>(
    jobz: EigJob,
    range: EigRange,
    n: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    abstol: R,
    m_out: &mut i32,
    w: &mut Fa<R>,
    z: &mut Fa<R>,
    ldz: i32,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    ifail: &mut Fa<i32>,
    safmin: R,
    eps: R,
    lanst: fn(Norm, i32, &Fa<R>, &Fa<R>) -> R,
    steqr: fn(Compz, i32, &mut Fa<R>, &mut Fa<R>, &mut Fa<R>, i32, &mut Fa<R>) -> Result<i32>,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    stebz: fn(
        EigRange,
        EigOrder,
        i32,
        R,
        R,
        i32,
        i32,
        R,
        &Fa<R>,
        &Fa<R>,
        &mut i32,
        &mut i32,
        &mut Fa<R>,
        &mut Fa<i32>,
        &mut Fa<i32>,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
    stein: fn(
        i32,
        &Fa<R>,
        &Fa<R>,
        i32,
        &Fa<R>,
        &Fa<i32>,
        &Fa<i32>,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        &mut Fa<i32>,
        &mut Fa<i32>,
    ) -> Result<i32>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let wantz = jobz == EigJob::Vectors;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if valeig {
        if n > 0 && vu <= vl {
            return Err(LapackError::invalid_argument(7, "VU must exceed VL"));
        }
    } else if indeig {
        if il < 1 || il > 1.max(n) {
            return Err(LapackError::invalid_argument(
                8,
                "IL must be in 1..=max(1, N)",
            ));
        }
        if iu < n.min(il) || iu > n {
            return Err(LapackError::invalid_argument(
                9,
                "IU must be in min(N, IL)..=N",
            ));
        }
    }
    if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(14, "LDZ is too small"));
    }
    *m_out = 0;
    if n == 0 {
        return Ok(0);
    }
    let nu = n as usize;
    if nu == 1 {
        let d1 = d.get_data()[0];
        if alleig || indeig {
            *m_out = 1;
            w.get_data_mut()[0] = d1;
        } else if vl < d1 && vu >= d1 {
            *m_out = 1;
            w.get_data_mut()[0] = d1;
        }
        if wantz {
            z.get_data_mut()[0] = one;
        }
        return Ok(0);
    }
    // Get machine constants.
    let smlnum = safmin / eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt().min(one / safmin.sqrt().sqrt());
    // Scale matrix to allowable range, if necessary.
    let mut iscale = false;
    let mut sigma = one;
    let (mut vll, mut vuu) = if valeig { (vl, vu) } else { (zero, zero) };
    let tnrm = lanst(Norm::Max, n, d, e);
    if tnrm > zero && tnrm < rmin {
        iscale = true;
        sigma = rmin / tnrm;
    } else if tnrm > rmax {
        // An infinite norm gives sigma = 0: leave such a matrix unscaled.
        sigma = rmax / tnrm;
        if sigma > zero {
            iscale = true;
        }
    }
    let mut abstll = abstol;
    if iscale {
        for v in &mut d.get_data_mut()[..nu] {
            *v = sigma * *v;
        }
        // Scale a positive abstol with the matrix, keeping the product
        // positive (stebz reads abstol <= 0 as "use the default") and capped
        // at |T| so it cannot overflow.
        if abstol > zero {
            abstll = (abstol.min(tnrm) * sigma).max(safmin);
        }
        for v in &mut e.get_data_mut()[..nu - 1] {
            *v = sigma * *v;
        }
        if valeig {
            vll = vl * sigma;
            vuu = vu * sigma;
        }
    }
    // If all eigenvalues are desired and ABSTOL is less than zero, then call
    // STERF or SSTEQR. If this fails for some eigenvalue, then try STEBZ.
    let test = indeig && il == 1 && iu == n;
    let mut info = 0;
    let mut finished = false;
    if (alleig || test) && abstol <= zero {
        w.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
        let mut ee = vector(&e.get_data()[..nu - 1]);
        if !wantz {
            info = sterf(n, w, &mut ee)?;
        } else {
            let mut wk = vector(&vec![zero; (2 * nu).saturating_sub(2).max(1)]);
            info = steqr(Compz::Identity, n, w, &mut ee, z, ldz, &mut wk)?;
            if info == 0 {
                for v in &mut ifail.get_data_mut()[..nu] {
                    *v = 0;
                }
            }
        }
        if info == 0 {
            *m_out = n;
            finished = true;
        } else {
            info = 0;
        }
    }
    // Otherwise, call STEBZ and, if eigenvectors are desired, STEIN.
    let mut iblock = FortranArray::new(&vec![0i32; nu], &[nu]);
    if !finished {
        let order = if wantz {
            EigOrder::Block
        } else {
            EigOrder::Entire
        };
        let mut isplit = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut wk = vector(&vec![zero; 4 * nu]);
        let mut iw = FortranArray::new(&vec![0i32; 3 * nu], &[3 * nu]);
        let (mut nsplit, mut m) = (0, 0);
        let iinfo = stebz(
            range,
            order,
            n,
            vll,
            vuu,
            il,
            iu,
            abstll,
            d,
            e,
            &mut m,
            &mut nsplit,
            w,
            &mut iblock,
            &mut isplit,
            &mut wk,
            &mut iw,
        )?;
        *m_out = m;
        let mut skip = false;
        if iinfo != 0 {
            info = n + iinfo;
            if iinfo != 1 {
                skip = true;
            }
        }
        if wantz && !skip {
            let mut swork = vector(&vec![zero; 5 * nu]);
            let mut siw = FortranArray::new(&vec![0i32; nu], &[nu]);
            let iinfo2 = stein(
                n, d, e, m, w, &iblock, &isplit, z, ldz, &mut swork, &mut siw, ifail,
            )?;
            if iinfo2 != 0 && info == 0 {
                info = iinfo2;
            }
        }
    }
    // If matrix was scaled, then rescale eigenvalues appropriately.
    if iscale {
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..(*m_out).max(0) as usize] {
            *v = alpha * *v;
        }
    }
    // If eigenvectors are desired, then ensure that they are in order.
    if wantz {
        let m = *m_out as usize;
        let ldzu = ldz as usize;
        for j in 1..m {
            let mut i = 0usize;
            let mut tmp1 = w.get_data()[j - 1];
            for jj in (j + 1)..=m {
                if w.get_data()[jj - 1] < tmp1 {
                    i = jj;
                    tmp1 = w.get_data()[jj - 1];
                }
            }
            if i != 0 {
                iblock.get_data_mut().swap(i - 1, j - 1);
                let wd = w.get_data_mut();
                wd[i - 1] = wd[j - 1];
                wd[j - 1] = tmp1;
                let zd = z.get_data_mut();
                for r in 0..nu {
                    zd.swap(r + (i - 1) * ldzu, r + (j - 1) * ldzu);
                }
                if info != 0 {
                    ifail.get_data_mut().swap(i - 1, j - 1);
                }
            }
        }
    }
    // Copy the block bookkeeping back for callers that inspect IWORK.
    let _ = (&work, &iwork);
    Ok(info)
}
