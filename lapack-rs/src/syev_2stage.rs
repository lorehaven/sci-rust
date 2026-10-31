//! Two-stage eigenvalue drivers: `syev_2stage` and its variants.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Compute eigenvalues of a symmetric (Hermitian) matrix by
//! [`crate::sytrd_2stage`] followed by `sterf` (all eigenvalues) or `stebz`
//! (selected ones). As in the reference only `jobz = NoVectors` is
//! supported; `Vectors` is rejected with `INFO = -1`.
//!
//! # Arguments
//! See the reference documentation. The workspace lengths are the lengths of
//! the arrays; `*_work_size` returns the minimal lengths. The building blocks
//! get the same workspace lengths the reference hands them, since those steer
//! their blocking. `z`, `isuppz`, `ifail` are accepted for signature
//! compatibility and not referenced.
//!
//! # Errors
//! Validates the arguments with the reference's `INFO` numbers.
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0` if `sterf` or `stebz` failed to
//! converge, as in the reference.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::if_not_else
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::ilaenv::ilaenv;
use crate::ilaenv2stage::ilaenv2stage;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhe::{clanhe, zlanhe};
use crate::lansy::{clansy, dlansy, slansy, zlansy};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{EigJob, EigOrder, EigRange, MatrixType, Norm, Uplo};
use crate::roundup_lwork::sroundup_lwork;
use crate::stebz::{dstebz, sstebz};
use crate::sterf::{dsterf, ssterf};
use crate::sytrd_2stage::{chetrd_2stage, dsytrd_2stage, ssytrd_2stage, zhetrd_2stage};

type Fa<T> = FortranArray<T>;
type Trd<T, R> = fn(
    EigJob,
    Uplo,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<T>,
    &mut Fa<T>,
    &mut Fa<T>,
) -> Result<()>;
type Lan<T, R> = fn(Norm, Uplo, i32, &Fa<T>, i32, &mut Fa<R>) -> R;
type Stebz<R> = fn(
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
) -> Result<i32>;

struct Kit<T: Number, R: RealScalar> {
    complex: bool,
    trd_name: &'static str,
    ev_name: &'static str,
    eps: R,
    safmin: R,
    roundup: fn(i32) -> R,
    trd: Trd<T, R>,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    stebz: Stebz<R>,
    /// Norm used by the `syev`/`syevd`/`syevx` drivers (`LANHE` for complex).
    lan: Lan<T, R>,
    /// Norm used by `syevr` (the reference calls `CLANSY` there).
    lan_r: Lan<T, R>,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>,
}

fn single_roundup(x: i32) -> f32 {
    sroundup_lwork(x)
}
fn double_roundup(x: i32) -> f64 {
    f64::from(x)
}

macro_rules! kit {
    ($t:ty, $r:ty, $complex:expr, $trdn:literal, $evn:literal, $lam:ident, $ru:ident, $trd:ident,
     $sterf:ident, $stebz:ident, $lan:ident, $lanr:ident, $lascl:ident) => {
        Kit::<$t, $r> {
            complex: $complex,
            trd_name: $trdn,
            ev_name: $evn,
            eps: $lam(MachineParam::Precision),
            safmin: $lam(MachineParam::SafeMin),
            roundup: $ru,
            trd: $trd,
            sterf: $sterf,
            stebz: $stebz,
            lan: $lan,
            lan_r: $lanr,
            lascl: $lascl,
        }
    };
}

/// `(lhtrd, lwtrd)`, the workspace needs of the tridiagonalization.
fn trd_sizes(name: &str, jobz: EigJob, n: i32) -> (i32, i32) {
    let j = if jobz == EigJob::Vectors { "V" } else { "N" };
    let kd = ilaenv2stage(1, name, j, n, -1, -1, -1);
    let ib = ilaenv2stage(2, name, j, n, kd, -1, -1);
    (
        ilaenv2stage(3, name, j, n, kd, ib, -1),
        ilaenv2stage(4, name, j, n, kd, ib, -1),
    )
}

fn scale_consts<R: RealScalar>(eps: R, safmin: R, fourth_root_cap: bool) -> (R, R) {
    let one = R::one();
    let smlnum = safmin / eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = if fourth_root_cap {
        bignum.sqrt().min(one / safmin.sqrt().sqrt())
    } else {
        bignum.sqrt()
    };
    (rmin, rmax)
}

fn vz<T: Number>(n: i32) -> Fa<T> {
    vector(&vec![T::zero(); n.max(1) as usize])
}

/// Runs the two-stage reduction with the reference's workspace partition.
fn run_trd<T: Scalar<Real = R> + Number, R: RealScalar>(
    kit: &Kit<T, R>,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    lhtrd: i32,
    llwork: i32,
) -> Result<()> {
    let mut tau = vz::<T>(n);
    let mut hous = vz::<T>(lhtrd);
    let mut wk = vz::<T>(llwork);
    (kit.trd)(
        EigJob::NoVectors,
        uplo,
        n,
        a,
        lda,
        d,
        e,
        &mut tau,
        &mut hous,
        &mut wk,
    )
}

// ------------------------------------------------------------------ syev ---

macro_rules! syev_2stage_fn {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $kit:expr, [$($rw:ident)?]) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables, unused_mut, unused_assignments)]
        pub fn $name(
            jobz: EigJob,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            w: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>,
            $($rw: &mut FortranArray<$r>,)?
        ) -> Result<i32> {
            let kit = $kit;
            let mut rw_dummy = vector(&[<$r as num_core::Zero>::zero()]);
            $(let _ = &$rw;)?
            syev_2stage(jobz, uplo, n, a, lda, w, work, &kit, &mut rw_dummy)
        }

        /// The minimal workspace length (`lwork`).
        #[must_use]
        pub fn $size(n: i32) -> i32 {
            let kit = $kit;
            let (lhtrd, lwtrd) = trd_sizes(kit.trd_name, EigJob::NoVectors, n);
            (if kit.complex { n } else { 2 * n }) + lhtrd + lwtrd
        }
    };
}

syev_2stage_fn!(
    /// Real Single Precision implementation of `syev_2stage`
    ssyev_2stage,
    ssyev_2stage_work_size,
    f32,
    f32,
    kit!(
        f32,
        f32,
        false,
        "SSYTRD_2STAGE",
        "SSYEVR",
        slamch,
        single_roundup,
        ssytrd_2stage,
        ssterf,
        sstebz,
        slansy,
        slansy,
        slascl
    ),
    []
);
syev_2stage_fn!(
    /// Real Double Precision implementation of `syev_2stage`
    dsyev_2stage,
    dsyev_2stage_work_size,
    f64,
    f64,
    kit!(
        f64,
        f64,
        false,
        "DSYTRD_2STAGE",
        "DSYEVR",
        dlamch,
        double_roundup,
        dsytrd_2stage,
        dsterf,
        dstebz,
        dlansy,
        dlansy,
        dlascl
    ),
    []
);
syev_2stage_fn!(
    /// Complex Single Precision implementation of `heev_2stage`
    cheev_2stage,
    cheev_2stage_work_size,
    Complex<f32>,
    f32,
    kit!(
        Complex<f32>,
        f32,
        true,
        "CHETRD_2STAGE",
        "CHEEVR",
        slamch,
        single_roundup,
        chetrd_2stage,
        ssterf,
        sstebz,
        clanhe,
        clansy,
        clascl
    ),
    [rwork]
);
syev_2stage_fn!(
    /// Complex Double Precision implementation of `heev_2stage`
    zheev_2stage,
    zheev_2stage_work_size,
    Complex<f64>,
    f64,
    kit!(
        Complex<f64>,
        f64,
        true,
        "ZHETRD_2STAGE",
        "ZHEEVR",
        dlamch,
        double_roundup,
        zhetrd_2stage,
        dsterf,
        dstebz,
        zlanhe,
        zlansy,
        zlascl
    ),
    [rwork]
);

fn syev_2stage<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    w: &mut Fa<R>,
    work: &mut Fa<T>,
    kit: &Kit<T, R>,
    _rwork: &mut Fa<R>,
) -> Result<i32> {
    let lwork = work.get_data().len() as i32;
    if jobz != EigJob::NoVectors {
        return Err(LapackError::invalid_argument(1, "JOBZ must be 'N'"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    let (lhtrd, lwtrd) = trd_sizes(kit.trd_name, jobz, n);
    let lwmin = (if kit.complex { n } else { 2 * n }) + lhtrd + lwtrd;
    let as_t = |x: i32| T::from_real((kit.roundup)(x));
    work.get_data_mut()[0] = as_t(lwmin);
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(8, "LWORK is too small"));
    }
    if n == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    if n == 1 {
        w[1_i32] = a.get_data()[0].real_part();
        work.get_data_mut()[0] = if kit.complex { T::one() } else { as_t(2) };
        return Ok(0);
    }
    let (rmin, rmax) = scale_consts(kit.eps, kit.safmin, false);
    let mut dum = vector(&vec![zero; n.max(1) as usize]);
    let anrm = (kit.lan)(Norm::Max, uplo, n, a, lda, &mut dum);
    let mut iscale = false;
    let mut sigma = one;
    if anrm > zero && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        iscale = true;
        sigma = rmax / anrm;
    }
    if iscale {
        let kind = if uplo == Uplo::Lower {
            MatrixType::LowerTriangular
        } else {
            MatrixType::UpperTriangular
        };
        (kit.lascl)(kind, 0, 0, one, sigma, n, n, a, lda)?;
    }
    let indwrk = (if kit.complex { n } else { 2 * n }) + lhtrd + 1;
    let llwork = lwork - indwrk + 1;
    let mut e = vz::<R>(n);
    run_trd(kit, uplo, n, a, lda, w, &mut e, lhtrd, llwork)?;
    let info = (kit.sterf)(n, w, &mut e)?;
    if iscale {
        let imax = if info == 0 { n } else { info - 1 };
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..imax.max(0) as usize] {
            *v = alpha * *v;
        }
    }
    work.get_data_mut()[0] = as_t(lwmin);
    Ok(info)
}

// ----------------------------------------------------------------- syevd ---

macro_rules! syevd_2stage_fn {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $kit:expr, [$($rw:ident)?]) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables, unused_mut, unused_assignments)]
        pub fn $name(
            jobz: EigJob,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            w: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>,
            $($rw: &mut FortranArray<$r>,)?
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = $kit;
            let mut rw_dummy = vector(&[<$r as num_core::Zero>::zero()]);
            let rw_ref: &mut FortranArray<$r> = &mut rw_dummy;
            $(let rw_ref: &mut FortranArray<$r> = &mut *$rw;)?
            syevd_2stage(jobz, uplo, n, a, lda, w, work, rw_ref, iwork, &kit)
        }

        /// The minimal `(lwork, lrwork, liwork)` (`lrwork` is 0 for real data).
        #[must_use]
        pub fn $size(n: i32) -> (i32, i32, i32) {
            let kit = $kit;
            syevd_sizes(&kit, n)
        }
    };
}

fn syevd_sizes<T: Number, R: RealScalar>(kit: &Kit<T, R>, n: i32) -> (i32, i32, i32) {
    if n <= 1 {
        return (1, i32::from(kit.complex), 1);
    }
    let (lhtrd, lwtrd) = trd_sizes(kit.trd_name, EigJob::NoVectors, n);
    if kit.complex {
        (n + 1 + lhtrd + lwtrd, n, 1)
    } else {
        (2 * n + 1 + lhtrd + lwtrd, 0, 1)
    }
}

syevd_2stage_fn!(
    /// Real Single Precision implementation of `syevd_2stage`
    ssyevd_2stage,
    ssyevd_2stage_work_size,
    f32,
    f32,
    kit!(
        f32,
        f32,
        false,
        "SSYTRD_2STAGE",
        "SSYEVR",
        slamch,
        single_roundup,
        ssytrd_2stage,
        ssterf,
        sstebz,
        slansy,
        slansy,
        slascl
    ),
    []
);
syevd_2stage_fn!(
    /// Real Double Precision implementation of `syevd_2stage`
    dsyevd_2stage,
    dsyevd_2stage_work_size,
    f64,
    f64,
    kit!(
        f64,
        f64,
        false,
        "DSYTRD_2STAGE",
        "DSYEVR",
        dlamch,
        double_roundup,
        dsytrd_2stage,
        dsterf,
        dstebz,
        dlansy,
        dlansy,
        dlascl
    ),
    []
);
syevd_2stage_fn!(
    /// Complex Single Precision implementation of `heevd_2stage`
    cheevd_2stage,
    cheevd_2stage_work_size,
    Complex<f32>,
    f32,
    kit!(
        Complex<f32>,
        f32,
        true,
        "CHETRD_2STAGE",
        "CHEEVR",
        slamch,
        single_roundup,
        chetrd_2stage,
        ssterf,
        sstebz,
        clanhe,
        clansy,
        clascl
    ),
    [rwork]
);
syevd_2stage_fn!(
    /// Complex Double Precision implementation of `heevd_2stage`
    zheevd_2stage,
    zheevd_2stage_work_size,
    Complex<f64>,
    f64,
    kit!(
        Complex<f64>,
        f64,
        true,
        "ZHETRD_2STAGE",
        "ZHEEVR",
        dlamch,
        double_roundup,
        zhetrd_2stage,
        dsterf,
        dstebz,
        zlanhe,
        zlansy,
        zlascl
    ),
    [rwork]
);

fn syevd_2stage<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    w: &mut Fa<R>,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<T, R>,
) -> Result<i32> {
    let lwork = work.get_data().len() as i32;
    let lrwork = rwork.get_data().len() as i32;
    let liwork = iwork.get_data().len() as i32;
    if jobz != EigJob::NoVectors {
        return Err(LapackError::invalid_argument(1, "JOBZ must be 'N'"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    } else if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    let (lwmin, lrwmin, liwmin) = syevd_sizes(kit, n);
    let (lhtrd, _) = if n > 1 {
        trd_sizes(kit.trd_name, jobz, n)
    } else {
        (0, 0)
    };
    let as_t = |x: i32| T::from_real((kit.roundup)(x));
    work.get_data_mut()[0] = as_t(lwmin);
    if kit.complex {
        rwork.get_data_mut()[0] = (kit.roundup)(lrwmin);
    }
    iwork.get_data_mut()[0] = liwmin;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(8, "LWORK is too small"));
    } else if kit.complex && lrwork < lrwmin {
        return Err(LapackError::invalid_argument(10, "LRWORK is too small"));
    } else if liwork < liwmin {
        return Err(LapackError::invalid_argument(
            if kit.complex { 12 } else { 10 },
            "LIWORK is too small",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let (zero, one) = (R::zero(), R::one());
    if n == 1 {
        w[1_i32] = a.get_data()[0].real_part();
        return Ok(0);
    }
    let (rmin, rmax) = scale_consts(kit.eps, kit.safmin, false);
    let mut dum = vector(&vec![zero; n.max(1) as usize]);
    let anrm = (kit.lan)(Norm::Max, uplo, n, a, lda, &mut dum);
    let mut iscale = false;
    let mut sigma = one;
    if anrm > zero && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        iscale = true;
        sigma = rmax / anrm;
    }
    if iscale {
        let kind = if uplo == Uplo::Lower {
            MatrixType::LowerTriangular
        } else {
            MatrixType::UpperTriangular
        };
        (kit.lascl)(kind, 0, 0, one, sigma, n, n, a, lda)?;
    }
    let indwrk = (if kit.complex { n } else { 2 * n }) + lhtrd + 1;
    let llwork = lwork - indwrk + 1;
    let mut e = vz::<R>(n);
    run_trd(kit, uplo, n, a, lda, w, &mut e, lhtrd, llwork)?;
    let info = (kit.sterf)(n, w, &mut e)?;
    if iscale {
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..n as usize] {
            *v = alpha * *v;
        }
    }
    work.get_data_mut()[0] = as_t(lwmin);
    if kit.complex {
        rwork.get_data_mut()[0] = (kit.roundup)(lrwmin);
    }
    iwork.get_data_mut()[0] = liwmin;
    Ok(info)
}

// ----------------------------------------------------- syevx and syevr ---

#[derive(Clone, Copy, PartialEq)]
enum Which {
    X,
    R,
}

macro_rules! syevxr_2stage_fn {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $kit:expr, $which:expr, [$($rw:ident)?],
     ($($extra:ident : $et:ty),*)) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables, unused_mut, unused_assignments)]
        pub fn $name(
            jobz: EigJob,
            range: EigRange,
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            vl: $r,
            vu: $r,
            il: i32,
            iu: i32,
            abstol: $r,
            m: &mut i32,
            w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            $($extra: &mut FortranArray<$et>,)*
            work: &mut FortranArray<$t>,
            $($rw: &mut FortranArray<$r>,)?
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = $kit;
            let mut rw_dummy = vector(&[<$r as num_core::Zero>::zero()]);
            let rw_ref: &mut FortranArray<$r> = &mut rw_dummy;
            $(let rw_ref: &mut FortranArray<$r> = &mut *$rw;)?
            $(let _ = &$extra;)*
            syevxr_2stage(
                $which, jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, ldz, work,
                rw_ref, iwork, &kit, z.get_data().len(),
            )
        }

        /// The minimal `(lwork, lrwork, liwork)` (`lrwork` is 0 for real data).
        #[must_use]
        pub fn $size(n: i32) -> (i32, i32, i32) {
            let kit = $kit;
            syevxr_sizes($which, &kit, n)
        }
    };
}

fn syevxr_sizes<T: Number, R: RealScalar>(
    which: Which,
    kit: &Kit<T, R>,
    n: i32,
) -> (i32, i32, i32) {
    if n <= 1 {
        return (1, 1, 1);
    }
    let (lhtrd, lwtrd) = trd_sizes(kit.trd_name, EigJob::NoVectors, n);
    match (which, kit.complex) {
        (Which::X, false) => ((8 * n).max(3 * n + lhtrd + lwtrd), 0, 5 * n),
        (Which::X, true) => (n + lhtrd + lwtrd, 7 * n, 5 * n),
        (Which::R, false) => ((26 * n).max(5 * n + lhtrd + lwtrd), 0, 10 * n),
        (Which::R, true) => (n + lhtrd + lwtrd, 24 * n, 10 * n),
    }
}

syevxr_2stage_fn!(
    /// Real Single Precision implementation of `syevx_2stage`
    ssyevx_2stage, ssyevx_2stage_work_size, f32, f32,
    kit!(f32, f32, false, "SSYTRD_2STAGE", "SSYEVR", slamch, single_roundup, ssytrd_2stage, ssterf, sstebz, slansy, slansy, slascl),
    Which::X, [], (ifail: i32)
);
syevxr_2stage_fn!(
    /// Real Double Precision implementation of `syevx_2stage`
    dsyevx_2stage, dsyevx_2stage_work_size, f64, f64,
    kit!(f64, f64, false, "DSYTRD_2STAGE", "DSYEVR", dlamch, double_roundup, dsytrd_2stage, dsterf, dstebz, dlansy, dlansy, dlascl),
    Which::X, [], (ifail: i32)
);
syevxr_2stage_fn!(
    /// Complex Single Precision implementation of `heevx_2stage`
    cheevx_2stage, cheevx_2stage_work_size, Complex<f32>, f32,
    kit!(Complex<f32>, f32, true, "CHETRD_2STAGE", "CHEEVR", slamch, single_roundup, chetrd_2stage, ssterf, sstebz, clanhe, clansy, clascl),
    Which::X, [rwork], (ifail: i32)
);
syevxr_2stage_fn!(
    /// Complex Double Precision implementation of `heevx_2stage`
    zheevx_2stage, zheevx_2stage_work_size, Complex<f64>, f64,
    kit!(Complex<f64>, f64, true, "ZHETRD_2STAGE", "ZHEEVR", dlamch, double_roundup, zhetrd_2stage, dsterf, dstebz, zlanhe, zlansy, zlascl),
    Which::X, [rwork], (ifail: i32)
);
syevxr_2stage_fn!(
    /// Real Single Precision implementation of `syevr_2stage`
    ssyevr_2stage, ssyevr_2stage_work_size, f32, f32,
    kit!(f32, f32, false, "SSYTRD_2STAGE", "SSYEVR", slamch, single_roundup, ssytrd_2stage, ssterf, sstebz, slansy, slansy, slascl),
    Which::R, [], (isuppz: i32)
);
syevxr_2stage_fn!(
    /// Real Double Precision implementation of `syevr_2stage`
    dsyevr_2stage, dsyevr_2stage_work_size, f64, f64,
    kit!(f64, f64, false, "DSYTRD_2STAGE", "DSYEVR", dlamch, double_roundup, dsytrd_2stage, dsterf, dstebz, dlansy, dlansy, dlascl),
    Which::R, [], (isuppz: i32)
);
syevxr_2stage_fn!(
    /// Complex Single Precision implementation of `heevr_2stage`
    cheevr_2stage, cheevr_2stage_work_size, Complex<f32>, f32,
    kit!(Complex<f32>, f32, true, "CHETRD_2STAGE", "CHEEVR", slamch, single_roundup, chetrd_2stage, ssterf, sstebz, clanhe, clansy, clascl),
    Which::R, [rwork], (isuppz: i32)
);
syevxr_2stage_fn!(
    /// Complex Double Precision implementation of `heevr_2stage`
    zheevr_2stage, zheevr_2stage_work_size, Complex<f64>, f64,
    kit!(Complex<f64>, f64, true, "ZHETRD_2STAGE", "ZHEEVR", dlamch, double_roundup, zhetrd_2stage, dsterf, dstebz, zlanhe, zlansy, zlascl),
    Which::R, [rwork], (isuppz: i32)
);

fn syevxr_2stage<T: Scalar<Real = R> + Number, R: RealScalar>(
    which: Which,
    jobz: EigJob,
    range: EigRange,
    uplo: Uplo,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    abstol: R,
    m_out: &mut i32,
    w: &mut Fa<R>,
    ldz: i32,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<T, R>,
    _zlen: usize,
) -> Result<i32> {
    let lwork = work.get_data().len() as i32;
    let lrwork = rwork.get_data().len() as i32;
    let liwork = iwork.get_data().len() as i32;
    let lower = uplo == Uplo::Lower;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    let is_x = which == Which::X;
    let (zero, one) = (R::zero(), R::one());
    // Argument positions differ between the two drivers.
    let (p_vu, p_il, p_iu, p_ldz, p_lw, p_lrw, p_liw) = match (is_x, kit.complex) {
        (true, _) => (8, 9, 10, 15, 17, 0, 0),
        (false, false) => (8, 9, 10, 15, 18, 0, 20),
        (false, true) => (8, 9, 10, 15, 18, 20, 22),
    };
    let lower_n = n;
    if jobz != EigJob::NoVectors {
        return Err(LapackError::invalid_argument(1, "JOBZ must be 'N'"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if lda < 1.max(lower_n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, N)",
        ));
    } else if valeig && n > 0 && vu <= vl {
        return Err(LapackError::invalid_argument(p_vu, "VU must exceed VL"));
    } else if indeig && (il < 1 || il > 1.max(n)) {
        return Err(LapackError::invalid_argument(
            p_il,
            "IL must be in 1..=max(1, N)",
        ));
    } else if indeig && (iu < n.min(il) || iu > n) {
        return Err(LapackError::invalid_argument(
            p_iu,
            "IU must be in min(N, IL)..=N",
        ));
    } else if ldz < 1 {
        return Err(LapackError::invalid_argument(p_ldz, "LDZ is too small"));
    }
    let (lwmin, lrwmin, liwmin) = syevxr_sizes(which, kit, n);
    let lhtrd = if n > 1 {
        trd_sizes(kit.trd_name, jobz, n).0
    } else {
        0
    };
    let as_t = |x: i32| T::from_real((kit.roundup)(x));
    work.get_data_mut()[0] = as_t(lwmin);
    if !is_x {
        if kit.complex {
            rwork.get_data_mut()[0] = (kit.roundup)(lrwmin);
        }
        iwork.get_data_mut()[0] = liwmin;
    }
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(p_lw, "LWORK is too small"));
    }
    if !is_x {
        if kit.complex && lrwork < lrwmin {
            return Err(LapackError::invalid_argument(p_lrw, "LRWORK is too small"));
        }
        if liwork < liwmin {
            return Err(LapackError::invalid_argument(p_liw, "LIWORK is too small"));
        }
    }
    *m_out = 0;
    if n == 0 {
        if !is_x {
            work.get_data_mut()[0] = T::one();
        }
        return Ok(0);
    }
    let nu = n as usize;
    if n == 1 {
        if !is_x {
            work.get_data_mut()[0] = T::one();
        }
        let a11 = a.get_data()[0].real_part();
        if alleig || indeig || (vl < a11 && vu >= a11) {
            *m_out = 1;
            w[1_i32] = a11;
        }
        return Ok(0);
    }
    let (rmin, rmax) = scale_consts(kit.eps, kit.safmin, true);
    let mut iscale = false;
    let mut sigma = one;
    let mut abstll = abstol;
    let (mut vll, mut vuu) = (zero, zero);
    if valeig {
        vll = vl;
        vuu = vu;
    }
    let mut dum = vector(&vec![zero; nu]);
    let lan = if is_x { kit.lan } else { kit.lan_r };
    let anrm = lan(Norm::Max, uplo, n, a, lda, &mut dum);
    if anrm > zero && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        // An infinite norm gives sigma = 0: leave such a matrix unscaled.
        sigma = rmax / anrm;
        if sigma > zero {
            iscale = true;
        }
    }
    if iscale {
        let ldau = lda as usize;
        let ad = a.get_data_mut();
        for j in 0..nu {
            let (lo, hi) = if lower { (j, nu) } else { (0, j + 1) };
            for i in lo..hi {
                ad[i + j * ldau] = ad[i + j * ldau].scale_real(sigma);
            }
        }
        if abstol > zero {
            abstll = abstol * sigma;
        }
        if valeig {
            vll = vl * sigma;
            vuu = vu * sigma;
        }
    }
    // Workspace partition of the reference.
    let indwk = match (is_x, kit.complex) {
        (true, false) => 3 * n + lhtrd + 1,
        (false, false) => 5 * n + lhtrd + 1,
        (_, true) => n + lhtrd + 1,
    };
    let llwork = lwork - indwk + 1;
    let mut d = vz::<R>(n);
    let mut e = vz::<R>(n);
    run_trd(kit, uplo, n, a, lda, &mut d, &mut e, lhtrd, llwork)?;

    let test = indeig && il == 1 && iu == n;
    let ieeeok = is_x || ilaenv(10, kit.ev_name, "N", 1, 2, 3, 4) == 1;
    let mut info = 0;
    let mut m = 0;
    let mut finished = false;
    let sterf_ok = if is_x {
        (alleig || test) && abstol <= zero
    } else {
        (alleig || test) && ieeeok
    };
    if sterf_ok {
        w.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
        let mut ee = vector(&e.get_data()[..nu - 1]);
        info = (kit.sterf)(n, w, &mut ee)?;
        if info == 0 {
            m = n;
            finished = true;
        } else {
            info = 0;
        }
    }
    if !finished {
        let mut iblock = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut isplit = FortranArray::new(&vec![0i32; nu], &[nu]);
        let mut wk = vz::<R>(4 * n);
        let mut iw = FortranArray::new(&vec![0i32; 3 * nu], &[3 * nu]);
        let mut nsplit = 0;
        let iinfo = (kit.stebz)(
            range,
            EigOrder::Entire,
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
        if is_x {
            if iinfo != 0 {
                info = n + iinfo;
            }
        } else {
            info = iinfo;
        }
    }
    if iscale {
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..m.max(0) as usize] {
            *v = alpha * *v;
        }
    }
    *m_out = m;
    work.get_data_mut()[0] = as_t(lwmin);
    if !is_x {
        if kit.complex {
            rwork.get_data_mut()[0] = (kit.roundup)(lrwmin);
        }
        iwork.get_data_mut()[0] = liwmin;
    }
    Ok(info)
}
