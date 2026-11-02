//! Eigenproblem of a symmetric (Hermitian) packed matrix: `spev`, `spevd`, `spevx`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Eigenvalues and optionally eigenvectors of a real symmetric (complex
//! Hermitian, `hpev*`) matrix in packed storage: `spev` by QL/QR iteration,
//! `spevd` by divide and conquer, `spevx` for a selected range by bisection
//! and inverse iteration. All reduce with `sptrd` (`hptrd`).
//!
//! # Arguments
//! - `jobz`, `uplo`, `n`, `ap`: As in the reference; `ap` is destroyed.
//! - `w`: `[out]` the eigenvalues, ascending.
//! - `z`, `ldz`: `[out]` the eigenvectors when requested.
//! - `work`, `rwork`, `iwork` (`spevd` only): `work(1)` and friends return
//!   the optimal lengths; the `*_work_size` functions give them.
//! - `range`, `vl`, `vu`, `il`, `iu`, `abstol`, `m`, `ifail` (`spevx` only):
//!   as in the reference.
//!
//! # Errors
//! The reference's argument positions are kept (see each routine).
//!
//! # Returns
//! `Ok(info)`: positive for convergence failures, as in the reference.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::type_complexity,
    clippy::cognitive_complexity,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::assign_op_pattern,
    clippy::useless_let_if_seq,
    clippy::needless_late_init,
    clippy::if_same_then_else,
    clippy::range_minus_one,
    clippy::if_not_else,
    clippy::semicolon_if_nothing_returned
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhp::{clanhp, zlanhp};
use crate::lansp::{dlansp, slansp};
use crate::opgtr::{cupgtr, dopgtr, sopgtr, zupgtr};
use crate::opmtr::{cupmtr, dopmtr, sopmtr, zupmtr};
use crate::options::{Compz, EigJob, EigOrder, EigRange, Norm, Side, Trans, Uplo};
use crate::sptrd::{chptrd, dsptrd, ssptrd, zhptrd};
use crate::stebz::{dstebz, sstebz};
use crate::stedc::{cstedc, dstedc, sstedc, zstedc};
use crate::stein::{cstein, dstein, sstein, zstein};
use crate::steqr::{csteqr, dsteqr, ssteqr, zsteqr};
use crate::sterf::{dsterf, ssterf};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: Number> {
    safmin: R,
    eps: R,
    sptrd: fn(Uplo, i32, &mut Fa<T>, &mut Fa<R>, &mut Fa<R>, &mut Fa<T>) -> Result<()>,
    opgtr: fn(Uplo, i32, &Fa<T>, &Fa<T>, &mut Fa<T>, i32, &mut Fa<T>) -> Result<()>,
    opmtr: fn(
        Side,
        Uplo,
        Trans,
        i32,
        i32,
        &mut Fa<T>,
        &Fa<T>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<()>,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    steqr: fn(Compz, i32, &mut Fa<R>, &mut Fa<R>, &mut Fa<T>, i32, &mut Fa<R>) -> Result<i32>,
    lan: fn(Norm, Uplo, i32, &Fa<T>, &mut Fa<R>) -> R,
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
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
        &mut Fa<i32>,
        &mut Fa<i32>,
    ) -> Result<i32>,
}

/// Scaling decision shared by the three drivers: `Some(sigma)` if needed.
fn scaling<T: Scalar<Real = R> + Number, R: RealScalar>(
    kit: &Kit<T, R>,
    uplo: Uplo,
    n: i32,
    ap: &Fa<T>,
    wide: bool,
) -> Option<R> {
    let one = R::one();
    let smlnum = kit.safmin / kit.eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = if wide {
        bignum.sqrt().min(one / kit.safmin.sqrt().sqrt())
    } else {
        bignum.sqrt()
    };
    let mut dum = vector(&vec![R::zero(); n.max(1) as usize]);
    let anrm = (kit.lan)(Norm::Max, uplo, n, ap, &mut dum);
    if anrm > R::zero() && anrm < rmin {
        Some(rmin / anrm)
    } else if anrm > rmax {
        // The x drivers leave an infinite-norm matrix (sigma = 0) unscaled.
        let s = rmax / anrm;
        if wide && (s <= R::zero() || s.is_nan()) {
            None
        } else {
            Some(s)
        }
    } else {
        None
    }
}

fn scale_packed<T: Scalar<Real = R> + Number, R: RealScalar>(ap: &mut Fa<T>, n: usize, sigma: R) {
    for v in &mut ap.get_data_mut()[..n * (n + 1) / 2] {
        *v = v.scale_real(sigma);
    }
}

fn unscale_w<R: RealScalar + Number>(w: &mut Fa<R>, imax: i32, sigma: R) {
    let alpha = R::one() / sigma;
    for v in &mut w.get_data_mut()[..imax.max(0) as usize] {
        *v = alpha * *v;
    }
}

// ------------------------------------------------------------------ spev ---

macro_rules! spev_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $sptrd:ident, $opgtr:ident,
     $opmtr:ident, $sterf:ident, $steqr:ident, $lan:ident, $stebz:ident, $stein:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, ap: &mut FortranArray<$t>, w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>, ldz: i32,
        ) -> Result<i32> {
            let kit = Kit::<$t, $r> {
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                sptrd: $sptrd,
                opgtr: $opgtr,
                opmtr: $opmtr,
                sterf: $sterf,
                steqr: $steqr,
                lan: $lan,
                stebz: $stebz,
                stein: $stein,
            };
            spev(&kit, jobz, uplo, n, ap, w, z, ldz)
        }
    };
}

spev_wrapper!(
    /// Real Single Precision implementation of `spev`
    sspev,
    f32,
    f32,
    slamch,
    ssptrd,
    sopgtr,
    sopmtr,
    ssterf,
    ssteqr,
    slansp,
    sstebz,
    sstein
);
spev_wrapper!(
    /// Real Double Precision implementation of `spev`
    dspev,
    f64,
    f64,
    dlamch,
    dsptrd,
    dopgtr,
    dopmtr,
    dsterf,
    dsteqr,
    dlansp,
    dstebz,
    dstein
);
spev_wrapper!(
    /// Complex Single Precision implementation of `hpev`
    chpev,
    Complex<f32>,
    f32,
    slamch,
    chptrd,
    cupgtr,
    cupmtr,
    ssterf,
    csteqr,
    clanhp,
    sstebz,
    cstein
);
spev_wrapper!(
    /// Complex Double Precision implementation of `hpev`
    zhpev,
    Complex<f64>,
    f64,
    dlamch,
    zhptrd,
    zupgtr,
    zupmtr,
    dsterf,
    zsteqr,
    zlanhp,
    dstebz,
    zstein
);

fn spev<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    ap: &mut Fa<T>,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
) -> Result<i32> {
    let wantz = jobz == EigJob::Vectors;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(7, "LDZ is too small"));
    }
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        w.get_data_mut()[0] = ap.get_data()[0].real_part();
        if wantz {
            z.get_data_mut()[0] = T::one();
        }
        return Ok(0);
    }
    let nu = n as usize;
    let sigma = scaling(kit, uplo, n, ap, false);
    if let Some(s) = sigma {
        scale_packed(ap, nu, s);
    }
    let mut e = vector(&vec![R::zero(); nu]);
    let mut tau = vector(&vec![T::zero(); nu]);
    (kit.sptrd)(uplo, n, ap, w, &mut e, &mut tau)?;
    let info;
    if wantz {
        let mut wo = vector(&vec![T::zero(); nu]);
        (kit.opgtr)(uplo, n, ap, &tau, z, ldz, &mut wo)?;
        let mut ework = vector(&vec![R::zero(); (2 * nu).saturating_sub(2).max(1)]);
        info = (kit.steqr)(Compz::Update, n, w, &mut e, z, ldz, &mut ework)?;
    } else {
        info = (kit.sterf)(n, w, &mut e)?;
    }
    if let Some(s) = sigma {
        unscale_w(w, if info == 0 { n } else { info - 1 }, s);
    }
    Ok(info)
}

// ----------------------------------------------------------------- spevd ---

fn spevd_sizes(jobz: EigJob, n: i32, complex: bool) -> (i32, i32, i32) {
    // (lwmin, lrwmin, liwmin)
    let wantz = jobz == EigJob::Vectors;
    if n <= 1 {
        return (1, 1, 1);
    }
    if complex {
        if wantz {
            (2 * n, 1 + 5 * n + 2 * n * n, 3 + 5 * n)
        } else {
            (n, n, 1)
        }
    } else if wantz {
        (1 + 6 * n + n * n, 0, 3 + 5 * n)
    } else {
        (2 * n, 0, 1)
    }
}

macro_rules! spevd_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $lamch:ident, $sptrd:ident, $opgtr:ident,
     $opmtr:ident, $sterf:ident, $steqr:ident, $lan:ident, $stebz:ident, $stein:ident,
     $stedc:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, ap: &mut FortranArray<$t>, w: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>, ldz: i32, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $t> {
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                sptrd: $sptrd,
                opgtr: $opgtr,
                opmtr: $opmtr,
                sterf: $sterf,
                steqr: $steqr,
                lan: $lan,
                stebz: $stebz,
                stein: $stein,
            };
            spevd_real(&kit, jobz, uplo, n, ap, w, z, ldz, work, iwork, $stedc)
        }

        /// `(lwork, liwork)`: the minimum (and optimal) workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32) {
            let (lw, _, liw) = spevd_sizes(jobz, n, false);
            (lw, liw)
        }
    };
}

spevd_real!(
    /// Real Single Precision implementation of `spevd`
    sspevd,
    sspevd_work_size,
    f32,
    slamch,
    ssptrd,
    sopgtr,
    sopmtr,
    ssterf,
    ssteqr,
    slansp,
    sstebz,
    sstein,
    sstedc
);
spevd_real!(
    /// Real Double Precision implementation of `spevd`
    dspevd,
    dspevd_work_size,
    f64,
    dlamch,
    dsptrd,
    dopgtr,
    dopmtr,
    dsterf,
    dsteqr,
    dlansp,
    dstebz,
    dstein,
    dstedc
);

fn spevd_real<R: RealScalar + Number>(
    kit: &Kit<R, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    ap: &mut Fa<R>,
    w: &mut Fa<R>,
    z: &mut Fa<R>,
    ldz: i32,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    stedc: fn(
        Compz,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
) -> Result<i32> {
    let wantz = jobz == EigJob::Vectors;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(7, "LDZ is too small"));
    }
    let (lwmin, _, liwmin) = spevd_sizes(jobz, n, false);
    let as_r = |x: i32| R::from(x).expect("fits");
    iwork.get_data_mut()[0] = liwmin;
    work.get_data_mut()[0] = as_r(lwmin);
    let lwork = work.get_data().len() as i32;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(9, "WORK is too short"));
    } else if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(11, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        w.get_data_mut()[0] = ap.get_data()[0];
        if wantz {
            z.get_data_mut()[0] = R::one();
        }
        return Ok(0);
    }
    let nu = n as usize;
    let sigma = scaling(kit, uplo, n, ap, false);
    if let Some(s) = sigma {
        scale_packed(ap, nu, s);
    }
    let mut e = vector(&vec![R::zero(); nu]);
    let mut tau = vector(&vec![R::zero(); nu]);
    (kit.sptrd)(uplo, n, ap, w, &mut e, &mut tau)?;
    let info;
    if wantz {
        let indwrk = 2 * nu + 1;
        let llwork = (lwork.min(lwmin) as usize + 1)
            .saturating_sub(indwrk)
            .max(1);
        let mut wk = vector(&vec![R::zero(); llwork]);
        info = stedc(Compz::Identity, n, w, &mut e, z, ldz, &mut wk, iwork)?;
        let mut wo = vector(&vec![R::zero(); llwork.max(nu)]);
        (kit.opmtr)(
            Side::Left,
            uplo,
            Trans::NoTranspose,
            n,
            n,
            ap,
            &tau,
            z,
            ldz,
            &mut wo,
        )?;
    } else {
        info = (kit.sterf)(n, w, &mut e)?;
    }
    if let Some(s) = sigma {
        unscale_w(w, n, s);
    }
    work.get_data_mut()[0] = as_r(lwmin);
    iwork.get_data_mut()[0] = liwmin;
    Ok(info)
}

macro_rules! spevd_complex {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lamch:ident, $sptrd:ident,
     $opgtr:ident, $opmtr:ident, $sterf:ident, $steqr:ident, $lan:ident, $stebz:ident,
     $stein:ident, $stedc:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, ap: &mut FortranArray<$t>, w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>, ldz: i32, work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>, iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $r> {
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                sptrd: $sptrd,
                opgtr: $opgtr,
                opmtr: $opmtr,
                sterf: $sterf,
                steqr: $steqr,
                lan: $lan,
                stebz: $stebz,
                stein: $stein,
            };
            hpevd(&kit, jobz, uplo, n, ap, w, z, ldz, work, rwork, iwork, $stedc)
        }

        /// `(lwork, lrwork, liwork)`: the minimum (and optimal) workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32, i32) {
            spevd_sizes(jobz, n, true)
        }
    };
}

spevd_complex!(
    /// Complex Single Precision implementation of `hpevd`
    chpevd,
    chpevd_work_size,
    Complex<f32>,
    f32,
    slamch,
    chptrd,
    cupgtr,
    cupmtr,
    ssterf,
    csteqr,
    clanhp,
    sstebz,
    cstein,
    cstedc
);
spevd_complex!(
    /// Complex Double Precision implementation of `hpevd`
    zhpevd,
    zhpevd_work_size,
    Complex<f64>,
    f64,
    dlamch,
    zhptrd,
    zupgtr,
    zupmtr,
    dsterf,
    zsteqr,
    zlanhp,
    dstebz,
    zstein,
    zstedc
);

fn hpevd<R: RealScalar + Number, T: Scalar<Real = R> + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    ap: &mut Fa<T>,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    stedc: fn(
        Compz,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
) -> Result<i32> {
    let wantz = jobz == EigJob::Vectors;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(7, "LDZ is too small"));
    }
    let (lwmin, lrwmin, liwmin) = spevd_sizes(jobz, n, true);
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = T::from_real(as_r(lwmin));
    rwork.get_data_mut()[0] = as_r(lrwmin);
    iwork.get_data_mut()[0] = liwmin;
    let (lwork, lrwork) = (work.get_data().len() as i32, rwork.get_data().len() as i32);
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(9, "WORK is too short"));
    } else if lrwork < lrwmin {
        return Err(LapackError::invalid_argument(11, "RWORK is too short"));
    } else if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(13, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        w.get_data_mut()[0] = ap.get_data()[0].real_part();
        if wantz {
            z.get_data_mut()[0] = T::one();
        }
        return Ok(0);
    }
    let nu = n as usize;
    let sigma = scaling(kit, uplo, n, ap, false);
    if let Some(s) = sigma {
        scale_packed(ap, nu, s);
    }
    let mut e = vector(&vec![R::zero(); nu]);
    let mut tau = vector(&vec![T::zero(); nu]);
    (kit.sptrd)(uplo, n, ap, w, &mut e, &mut tau)?;
    let info;
    if wantz {
        let indwrk = nu + 1;
        let llwrk = (lwork.min(lwmin) as usize + 1)
            .saturating_sub(indwrk)
            .max(1);
        let indrwk = nu + 1;
        let llrwk = (lrwork.min(lrwmin) as usize + 1)
            .saturating_sub(indrwk)
            .max(1);
        let mut wk = vector(&vec![T::zero(); llwrk]);
        let mut rk = vector(&vec![R::zero(); llrwk]);
        info = stedc(
            Compz::Identity,
            n,
            w,
            &mut e,
            z,
            ldz,
            &mut wk,
            &mut rk,
            iwork,
        )?;
        let mut wo = vector(&vec![T::zero(); llwrk.max(nu)]);
        (kit.opmtr)(
            Side::Left,
            uplo,
            Trans::NoTranspose,
            n,
            n,
            ap,
            &tau,
            z,
            ldz,
            &mut wo,
        )?;
    } else {
        info = (kit.sterf)(n, w, &mut e)?;
    }
    if let Some(s) = sigma {
        unscale_w(w, if info == 0 { n } else { info - 1 }, s);
    }
    work.get_data_mut()[0] = T::from_real(as_r(lwmin));
    rwork.get_data_mut()[0] = as_r(lrwmin);
    iwork.get_data_mut()[0] = liwmin;
    Ok(info)
}

// ----------------------------------------------------------------- spevx ---

macro_rules! spevx_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $sptrd:ident, $opgtr:ident,
     $opmtr:ident, $sterf:ident, $steqr:ident, $lan:ident, $stebz:ident, $stein:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, range: EigRange, uplo: Uplo, n: i32, ap: &mut FortranArray<$t>, vl: $r,
            vu: $r, il: i32, iu: i32, abstol: $r, m: &mut i32, w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>, ldz: i32, ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = Kit::<$t, $r> {
                safmin: $lamch(MachineParam::SafeMin),
                eps: $lamch(MachineParam::Precision),
                sptrd: $sptrd,
                opgtr: $opgtr,
                opmtr: $opmtr,
                sterf: $sterf,
                steqr: $steqr,
                lan: $lan,
                stebz: $stebz,
                stein: $stein,
            };
            spevx(&kit, jobz, range, uplo, n, ap, vl, vu, il, iu, abstol, m, w, z, ldz, ifail)
        }
    };
}

spevx_wrapper!(
    /// Real Single Precision implementation of `spevx`
    sspevx,
    f32,
    f32,
    slamch,
    ssptrd,
    sopgtr,
    sopmtr,
    ssterf,
    ssteqr,
    slansp,
    sstebz,
    sstein
);
spevx_wrapper!(
    /// Real Double Precision implementation of `spevx`
    dspevx,
    f64,
    f64,
    dlamch,
    dsptrd,
    dopgtr,
    dopmtr,
    dsterf,
    dsteqr,
    dlansp,
    dstebz,
    dstein
);
spevx_wrapper!(
    /// Complex Single Precision implementation of `hpevx`
    chpevx,
    Complex<f32>,
    f32,
    slamch,
    chptrd,
    cupgtr,
    cupmtr,
    ssterf,
    csteqr,
    clanhp,
    sstebz,
    cstein
);
spevx_wrapper!(
    /// Complex Double Precision implementation of `hpevx`
    zhpevx,
    Complex<f64>,
    f64,
    dlamch,
    zhptrd,
    zupgtr,
    zupmtr,
    dsterf,
    zsteqr,
    zlanhp,
    dstebz,
    zstein
);

fn spevx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    range: EigRange,
    uplo: Uplo,
    n: i32,
    ap: &mut Fa<T>,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    abstol: R,
    m_out: &mut i32,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
    ifail: &mut Fa<i32>,
) -> Result<i32> {
    let zero = R::zero();
    let wantz = jobz == EigJob::Vectors;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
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
        let a11 = ap.get_data()[0].real_part();
        if alleig || indeig {
            *m_out = 1;
            w.get_data_mut()[0] = a11;
        } else if vl < a11 && vu >= a11 {
            *m_out = 1;
            w.get_data_mut()[0] = a11;
        }
        if wantz {
            z.get_data_mut()[0] = T::one();
        }
        return Ok(0);
    }
    let sigma = scaling(kit, uplo, n, ap, true);
    let mut abstll = abstol;
    let (mut vll, mut vuu) = (zero, zero);
    if valeig {
        vll = vl;
        vuu = vu;
    }
    if let Some(s) = sigma {
        scale_packed(ap, nu, s);
        if abstol > zero {
            abstll = abstol * s;
        }
        if valeig {
            vll = vl * s;
            vuu = vu * s;
        }
    }
    let mut d = vector(&vec![zero; nu]);
    let mut e = vector(&vec![zero; nu]);
    let mut tau = vector(&vec![T::zero(); nu]);
    (kit.sptrd)(uplo, n, ap, &mut d, &mut e, &mut tau)?;
    let test = indeig && il == 1 && iu == n;
    let mut info = 0;
    let mut finished = false;
    if (alleig || test) && abstol <= zero {
        w.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
        let mut ee = vector(&e.get_data()[..nu - 1]);
        if !wantz {
            info = (kit.sterf)(n, w, &mut ee)?;
        } else {
            let mut wo = vector(&vec![T::zero(); nu]);
            (kit.opgtr)(uplo, n, ap, &tau, z, ldz, &mut wo)?;
            let mut ework = vector(&vec![zero; (2 * nu).saturating_sub(2).max(1)]);
            info = (kit.steqr)(Compz::Update, n, w, &mut ee, z, ldz, &mut ework)?;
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
        let iinfo = (kit.stebz)(
            range,
            order,
            n,
            vll,
            vuu,
            il,
            iu,
            abstll,
            &d,
            &e,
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
            let iinfo2 = (kit.stein)(
                n, &d, &e, m, w, &iblock, &isplit, z, ldz, &mut swork, &mut siw, ifail,
            )?;
            if iinfo2 != 0 && info == 0 {
                info = iinfo2;
            }
            let mut wo = vector(&vec![T::zero(); nu]);
            (kit.opmtr)(
                Side::Left,
                uplo,
                Trans::NoTranspose,
                n,
                m,
                ap,
                &tau,
                z,
                ldz,
                &mut wo,
            )?;
        }
    }
    if let Some(s) = sigma {
        unscale_w(w, *m_out, s);
    }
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
    Ok(info)
}
