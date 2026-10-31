//! Eigenproblem of a symmetric tridiagonal matrix, MRRR: `stevr`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Selected eigenvalues and optionally eigenvectors of a real symmetric
//! tridiagonal matrix `T`. All eigenvalues (or the whole index range) are
//! found by `sterf`/`stemr` when IEEE arithmetic is trustworthy; otherwise,
//! or if that fails, `stebz` and `stein` run.
//!
//! # Arguments
//! - `jobz`, `range`, `n`, `d`, `e`, `vl`, `vu`, `il`, `iu`, `abstol`: As in
//!   the reference; `d` and `e` are destroyed.
//! - `m`, `w`, `z`, `ldz`: `[out]` the number of eigenvalues found, the
//!   eigenvalues and the eigenvectors.
//! - `isuppz`: `[out]` the support of the eigenvectors (2·m entries).
//! - `work`, `iwork`: At least `max(1, 20n)` and `max(1, 10n)`; `work(1)` and
//!   `iwork(1)` return those lengths.
//!
//! # Errors
//! `jobz` (1), `range` (2), `n` (3), `vu` (7), `il` (8), `iu` (9), `ldz`
//! (14), `work` (17), `iwork` (19).
//!
//! # Returns
//! `Ok(info)`: positive for convergence failures.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    clippy::missing_panics_doc,
    clippy::manual_midpoint,
    clippy::option_as_ref_deref
)]

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::options::{EigJob, EigOrder, EigRange, Norm};
use crate::stebz::{dstebz, sstebz};
use crate::stein::{dstein, sstein};
use crate::stemr::{dstemr, sstemr};
use crate::sterf::{dsterf, ssterf};

type Fa<T> = FortranArray<T>;

struct Kit<R: Number> {
    safmin: R,
    eps: R,
    name: &'static str,
    lanst: fn(Norm, i32, &Fa<R>, &Fa<R>) -> R,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    stemr: fn(
        EigJob,
        EigRange,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        R,
        R,
        i32,
        i32,
        &mut i32,
        &mut Fa<R>,
        &mut Fa<R>,
        i32,
        i32,
        &mut Fa<i32>,
        &mut bool,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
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
}

macro_rules! stevr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $nm:literal, $lanst:ident, $sterf:ident,
     $stemr:ident, $stebz:ident, $stein:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, range: EigRange, n: i32, d: &mut FortranArray<$t>,
            e: &mut FortranArray<$t>, vl: $t, vu: $t, il: i32, iu: i32, abstol: $t, m: &mut i32,
            w: &mut FortranArray<$t>, z: &mut FortranArray<$t>, ldz: i32,
            isuppz: &mut FortranArray<i32>, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t> {
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                name: $nm,
                lanst: $lanst,
                sterf: $sterf,
                stemr: $stemr,
                stebz: $stebz,
                stein: $stein,
            };
            stevr(&kit, jobz, range, n, d, e, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work, iwork)
        }
    };
}

stevr_wrapper!(
    /// Real Single Precision implementation of `stevr`
    sstevr,
    f32,
    slamch,
    "SSTEVR",
    slanst,
    ssterf,
    sstemr,
    sstebz,
    sstein
);
stevr_wrapper!(
    /// Real Double Precision implementation of `stevr`
    dstevr,
    f64,
    dlamch,
    "DSTEVR",
    dlanst,
    dsterf,
    dstemr,
    dstebz,
    dstein
);

/// `(lwork, liwork)` the routine requires.
#[must_use]
pub fn stevr_work_size(n: i32) -> (i32, i32) {
    (1.max(20 * n), 1.max(10 * n))
}

fn stevr<R: RealScalar + Number>(
    kit: &Kit<R>,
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
    isuppz: &mut Fa<i32>,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
) -> Result<i32> {
    let (zero, one, two) = (R::zero(), R::one(), R::one() + R::one());
    let ieeeok = ilaenv(10, kit.name, "N", 1, 2, 3, 4) == 1;
    let wantz = jobz == EigJob::Vectors;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    let (lwmin, liwmin) = stevr_work_size(n);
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
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = as_r(lwmin);
    iwork.get_data_mut()[0] = liwmin;
    if (work.get_data().len() as i32) < lwmin {
        return Err(LapackError::invalid_argument(17, "WORK is too short"));
    } else if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(19, "IWORK is too short"));
    }
    *m_out = 0;
    if n == 0 {
        return Ok(0);
    }
    let nu = n as usize;
    if nu == 1 {
        if alleig || indeig {
            *m_out = 1;
            w.get_data_mut()[0] = d.get_data()[0];
        } else if vl < d.get_data()[0] && vu >= d.get_data()[0] {
            *m_out = 1;
            w.get_data_mut()[0] = d.get_data()[0];
        }
        if wantz {
            z.get_data_mut()[0] = one;
        }
        return Ok(0);
    }
    let smlnum = kit.safmin / kit.eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt().min(one / kit.safmin.sqrt().sqrt());
    let (mut vll, mut vuu) = (zero, zero);
    if valeig {
        vll = vl;
        vuu = vu;
    }
    let tnrm = (kit.lanst)(Norm::Max, n, d, e);
    let mut sigma = None;
    if tnrm > zero && tnrm < rmin {
        sigma = Some(rmin / tnrm);
    } else if tnrm > rmax {
        // An infinite norm gives sigma = 0: leave such a matrix unscaled.
        let s = rmax / tnrm;
        if s > zero {
            sigma = Some(s);
        }
    }
    let mut abstll = abstol;
    if let Some(s) = sigma {
        // Scale a positive abstol with the matrix, keeping the product
        // positive and capped at |T| so it cannot overflow.
        if abstol > zero {
            abstll = (abstol.min(tnrm) * s).max(kit.safmin);
        }
        for v in &mut d.get_data_mut()[..nu] {
            *v = *v * s;
        }
        for v in &mut e.get_data_mut()[..nu - 1] {
            *v = *v * s;
        }
        if valeig {
            vll = vl * s;
            vuu = vu * s;
        }
    }
    let test = indeig && il == 1 && iu == n;
    let mut info = 0;
    let mut finished = false;
    let mut m = 0;
    let mut iblock = FortranArray::new(&vec![0i32; nu], &[nu]);
    if (alleig || test) && ieeeok {
        // WORK(1:N-1) holds E, WORK(N) is whatever the caller left there
        let mut ee_v: Vec<R> = e.get_data()[..nu - 1].to_vec();
        ee_v.push(work.get_data()[nu - 1]);
        let mut ee = vector(&ee_v);
        if !wantz {
            w.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
            let mut ework = vector(&ee_v[..nu - 1]);
            info = (kit.sterf)(n, w, &mut ework)?;
        } else {
            let mut dd = vector(&d.get_data()[..nu]);
            let mut tryrac = abstol <= two * as_r(n) * kit.eps;
            let mut swork = vector(&vec![zero; 18 * nu]);
            let mut siwork = FortranArray::new(&vec![0i32; 10 * nu], &[10 * nu]);
            info = (kit.stemr)(
                jobz,
                EigRange::All,
                n,
                &mut dd,
                &mut ee,
                vl,
                vu,
                il,
                iu,
                &mut m,
                w,
                z,
                ldz,
                n,
                isuppz,
                &mut tryrac,
                &mut swork,
                &mut siwork,
            )?;
        }
        if info == 0 {
            m = n;
            finished = true;
        } else {
            info = 0;
        }
    }
    if !finished {
        let order = if wantz {
            EigOrder::Block
        } else {
            EigOrder::Entire
        };
        let mut isplit = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut wk = vector(&vec![zero; 4 * nu]);
        let mut iw = FortranArray::new(&vec![0i32; 3 * nu], &[3 * nu]);
        let mut nsplit = 0;
        info = (kit.stebz)(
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
        if wantz {
            let mut swork = vector(&vec![zero; 5 * nu]);
            let mut siw = FortranArray::new(&vec![0i32; nu], &[nu]);
            let mut ifail = FortranArray::new(&vec![0i32; nu], &[nu]);
            info = (kit.stein)(
                n, d, e, m, w, &iblock, &isplit, z, ldz, &mut swork, &mut siw, &mut ifail,
            )?;
        }
    }
    *m_out = m;
    if let Some(s) = sigma {
        let alpha = one / s;
        for v in &mut w.get_data_mut()[..m.max(0) as usize] {
            *v = alpha * *v;
        }
    }
    if wantz {
        let mm = m as usize;
        let ldzu = ldz as usize;
        // the reference sorts through IWORK(1:M), which is the block array
        // only when the bisection path ran; on the MRRR path it is `iwork`
        let blocks_in_iwork = !finished;
        for j in 1..mm {
            let mut i = 0usize;
            let mut tmp1 = w.get_data()[j - 1];
            for jj in (j + 1)..=mm {
                if w.get_data()[jj - 1] < tmp1 {
                    i = jj;
                    tmp1 = w.get_data()[jj - 1];
                }
            }
            if i != 0 {
                if blocks_in_iwork {
                    iblock.get_data_mut().swap(i - 1, j - 1);
                } else {
                    iwork.get_data_mut().swap(i - 1, j - 1);
                }
                let wd = w.get_data_mut();
                wd[i - 1] = wd[j - 1];
                wd[j - 1] = tmp1;
                let zd = z.get_data_mut();
                for r in 0..nu {
                    zd.swap(r + (i - 1) * ldzu, r + (j - 1) * ldzu);
                }
            }
        }
    }
    work.get_data_mut()[0] = as_r(lwmin);
    iwork.get_data_mut()[0] = liwmin;
    Ok(info)
}
