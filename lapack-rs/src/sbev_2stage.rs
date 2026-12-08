//! Band eigenvalue drivers, two-stage: `sbev_2stage` and variants.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sbev_2stage`, `sbevd_2stage`, `sbevx_2stage` (real) and `hbev_2stage`,
//! `hbevd_2stage`, `hbevx_2stage` (complex) compute eigenvalues of a
//! symmetric (Hermitian) band matrix with [`crate::sytrd_sb2st`] followed by
//! `sterf` (all eigenvalues) or `stebz` (selected). As in the reference only
//! `jobz = NoVectors` is supported; `Vectors` is rejected with `INFO = -1`.
//!
//! # Arguments
//! See the reference documentation. The workspace lengths are the lengths of
//! the arrays; `*_work_size` returns the minimal lengths. `z`, `q`, `ifail`
//! are accepted for signature compatibility and not referenced.
//!
//! # Errors
//! Validates the arguments with the reference's `INFO` numbers.
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0` if `sterf` or `stebz` failed.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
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
use crate::ilaenv2stage::ilaenv2stage;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhb::{clanhb, zlanhb};
use crate::lansb::{dlansb, slansb};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{EigJob, EigOrder, EigRange, MatrixType, Norm, Uplo};
use crate::roundup_lwork::sroundup_lwork;
use crate::stebz::{dstebz, sstebz};
use crate::sterf::{dsterf, ssterf};
use crate::sytrd_sb2st::{chetrd_hb2st, dsytrd_sb2st, ssytrd_sb2st, zhetrd_hb2st};

type Fa<T> = FortranArray<T>;
type Sb2st<T, R> = fn(
    bool,
    EigJob,
    Uplo,
    i32,
    i32,
    &mut Fa<T>,
    i32,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<T>,
    &mut Fa<T>,
) -> Result<()>;
type Lan<T, R> = fn(Norm, Uplo, i32, i32, &Fa<T>, i32, &mut Fa<R>) -> R;
type Lascl<T, R> = fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>;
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
    name: &'static str,
    eps: R,
    safmin: R,
    roundup: fn(i32) -> R,
    sb2st: Sb2st<T, R>,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    stebz: Stebz<R>,
    lan: Lan<T, R>,
    lascl: Lascl<T, R>,
}

fn single_roundup(x: i32) -> f32 {
    sroundup_lwork(x)
}
fn double_roundup(x: i32) -> f64 {
    f64::from(x)
}

macro_rules! kit {
    ($t:ty, $r:ty, $complex:expr, $nm:literal, $lam:ident, $ru:ident, $sb2st:ident, $sterf:ident,
     $stebz:ident, $lan:ident, $lascl:ident) => {
        Kit::<$t, $r> {
            complex: $complex,
            name: $nm,
            eps: $lam(MachineParam::Precision),
            safmin: $lam(MachineParam::SafeMin),
            roundup: $ru,
            sb2st: $sb2st,
            sterf: $sterf,
            stebz: $stebz,
            lan: $lan,
            lascl: $lascl,
        }
    };
}

#[derive(Clone, Copy, PartialEq)]
enum Which {
    V,
    D,
    X,
}

/// `(lhtrd, lwtrd)`.
fn trd_sizes<T: Number, R: RealScalar>(kit: &Kit<T, R>, n: i32, kd: i32) -> (i32, i32) {
    let ib = ilaenv2stage(2, kit.name, "N", n, kd, -1, -1);
    (
        ilaenv2stage(3, kit.name, "N", n, kd, ib, -1),
        ilaenv2stage(4, kit.name, "N", n, kd, ib, -1),
    )
}

/// `(lwmin, lrwmin, liwmin)`; the sizes depend on `kd`, which the work-size
/// functions therefore take.
fn sizes<T: Number, R: RealScalar>(
    which: Which,
    kit: &Kit<T, R>,
    n: i32,
    kd: i32,
) -> (i32, i32, i32) {
    if n <= 1 {
        return (1, 1, 1);
    }
    let (lh, lw) = trd_sizes(kit, n, kd);
    match (which, kit.complex) {
        (Which::V, false) => (n + lh + lw, 0, 0),
        (Which::V, true) => (lh + lw, 0, 0),
        (Which::D, false) => ((2 * n).max(n + lh + lw), 0, 1),
        (Which::D, true) => (n.max(lh + lw), n, 1),
        (Which::X, false) => (2 * n + lh + lw, 0, 5 * n),
        (Which::X, true) => (lh + lw, 7 * n, 5 * n),
    }
}

macro_rules! sbev_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $kit:expr, [$($rw:ident)?]) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables)] // wrapper macro: some arguments are unused for the real/complex variants
        pub fn $name(
            jobz: EigJob,
            uplo: Uplo,
            n: i32,
            kd: i32,
            ab: &mut FortranArray<$t>,
            ldab: i32,
            w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            $($rw: &mut FortranArray<$r>,)?
        ) -> Result<i32> {
            let kit = $kit;
            let mut dummy = vector(&[<$r as num_core::Zero>::zero()]);
            let rwork: &mut FortranArray<$r> = &mut dummy;
            $(let rwork: &mut FortranArray<$r> = &mut *$rw;)?
            let mut iw = FortranArray::new(&[0i32], &[1]);
            driver(Which::V, jobz, EigRange::All, uplo, n, kd, ab, ldab, (<$r as num_core::Zero>::zero(), <$r as num_core::Zero>::zero(), 1, n, <$r as num_core::Zero>::zero()), ldz, w, work, rwork, &mut iw, &kit).map(|(i, _)| i)
        }

        /// The minimal `lwork`.
        #[must_use]
        pub fn $size(n: i32, kd: i32) -> i32 {
            sizes(Which::V, &$kit, n, kd).0
        }
    };
}

macro_rules! sbevd_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $kit:expr, [$($rw:ident)?]) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables)] // wrapper macro: some arguments are unused for the real/complex variants
        pub fn $name(
            jobz: EigJob,
            uplo: Uplo,
            n: i32,
            kd: i32,
            ab: &mut FortranArray<$t>,
            ldab: i32,
            w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            $($rw: &mut FortranArray<$r>,)?
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = $kit;
            let mut dummy = vector(&[<$r as num_core::Zero>::zero()]);
            let rwork: &mut FortranArray<$r> = &mut dummy;
            $(let rwork: &mut FortranArray<$r> = &mut *$rw;)?
            driver(Which::D, jobz, EigRange::All, uplo, n, kd, ab, ldab, (<$r as num_core::Zero>::zero(), <$r as num_core::Zero>::zero(), 1, n, <$r as num_core::Zero>::zero()), ldz, w, work, rwork, iwork, &kit).map(|(i, _)| i)
        }

        /// The minimal `(lwork, lrwork, liwork)`.
        #[must_use]
        pub fn $size(n: i32, kd: i32) -> (i32, i32, i32) {
            sizes(Which::D, &$kit, n, kd)
        }
    };
}

macro_rules! sbevx_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $kit:expr, [$($rw:ident)?]) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables)] // wrapper macro: some arguments are unused for the real/complex variants
        pub fn $name(
            jobz: EigJob,
            range: EigRange,
            uplo: Uplo,
            n: i32,
            kd: i32,
            ab: &mut FortranArray<$t>,
            ldab: i32,
            q: &mut FortranArray<$t>,
            ldq: i32,
            vl: $r,
            vu: $r,
            il: i32,
            iu: i32,
            abstol: $r,
            m: &mut i32,
            w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            $($rw: &mut FortranArray<$r>,)?
            iwork: &mut FortranArray<i32>,
            ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = $kit;
            let mut dummy = vector(&[<$r as num_core::Zero>::zero()]);
            let rwork: &mut FortranArray<$r> = &mut dummy;
            $(let rwork: &mut FortranArray<$r> = &mut *$rw;)?
            let (info, mm) = driver(Which::X, jobz, range, uplo, n, kd, ab, ldab, (vl, vu, il, iu, abstol), ldz, w, work, rwork, iwork, &kit)?;
            *m = mm;
            Ok(info)
        }

        /// The minimal `(lwork, lrwork, liwork)`.
        #[must_use]
        pub fn $size(n: i32, kd: i32) -> (i32, i32, i32) {
            sizes(Which::X, &$kit, n, kd)
        }
    };
}

macro_rules! kits {
    (s) => {
        kit!(
            f32,
            f32,
            false,
            "SSYTRD_SB2ST",
            slamch,
            single_roundup,
            ssytrd_sb2st,
            ssterf,
            sstebz,
            slansb,
            slascl
        )
    };
    (d) => {
        kit!(
            f64,
            f64,
            false,
            "DSYTRD_SB2ST",
            dlamch,
            double_roundup,
            dsytrd_sb2st,
            dsterf,
            dstebz,
            dlansb,
            dlascl
        )
    };
    (c) => {
        kit!(
            Complex<f32>,
            f32,
            true,
            "CHETRD_HB2ST",
            slamch,
            single_roundup,
            chetrd_hb2st,
            ssterf,
            sstebz,
            clanhb,
            clascl
        )
    };
    (z) => {
        kit!(
            Complex<f64>,
            f64,
            true,
            "ZHETRD_HB2ST",
            dlamch,
            double_roundup,
            zhetrd_hb2st,
            dsterf,
            dstebz,
            zlanhb,
            zlascl
        )
    };
}

sbev_wrapper!(
    /// Real Single Precision implementation of `sbev_2stage`
    ssbev_2stage,
    ssbev_2stage_work_size,
    f32,
    f32,
    kits!(s),
    []
);
sbev_wrapper!(
    /// Real Double Precision implementation of `sbev_2stage`
    dsbev_2stage,
    dsbev_2stage_work_size,
    f64,
    f64,
    kits!(d),
    []
);
sbev_wrapper!(
    /// Complex Single Precision implementation of `hbev_2stage`
    chbev_2stage,
    chbev_2stage_work_size,
    Complex<f32>,
    f32,
    kits!(c),
    [rwork]
);
sbev_wrapper!(
    /// Complex Double Precision implementation of `hbev_2stage`
    zhbev_2stage,
    zhbev_2stage_work_size,
    Complex<f64>,
    f64,
    kits!(z),
    [rwork]
);
sbevd_wrapper!(
    /// Real Single Precision implementation of `sbevd_2stage`
    ssbevd_2stage,
    ssbevd_2stage_work_size,
    f32,
    f32,
    kits!(s),
    []
);
sbevd_wrapper!(
    /// Real Double Precision implementation of `sbevd_2stage`
    dsbevd_2stage,
    dsbevd_2stage_work_size,
    f64,
    f64,
    kits!(d),
    []
);
sbevd_wrapper!(
    /// Complex Single Precision implementation of `hbevd_2stage`
    chbevd_2stage,
    chbevd_2stage_work_size,
    Complex<f32>,
    f32,
    kits!(c),
    [rwork]
);
sbevd_wrapper!(
    /// Complex Double Precision implementation of `hbevd_2stage`
    zhbevd_2stage,
    zhbevd_2stage_work_size,
    Complex<f64>,
    f64,
    kits!(z),
    [rwork]
);
sbevx_wrapper!(
    /// Real Single Precision implementation of `sbevx_2stage`
    ssbevx_2stage,
    ssbevx_2stage_work_size,
    f32,
    f32,
    kits!(s),
    []
);
sbevx_wrapper!(
    /// Real Double Precision implementation of `sbevx_2stage`
    dsbevx_2stage,
    dsbevx_2stage_work_size,
    f64,
    f64,
    kits!(d),
    []
);
sbevx_wrapper!(
    /// Complex Single Precision implementation of `hbevx_2stage`
    chbevx_2stage,
    chbevx_2stage_work_size,
    Complex<f32>,
    f32,
    kits!(c),
    [rwork]
);
sbevx_wrapper!(
    /// Complex Double Precision implementation of `hbevx_2stage`
    zhbevx_2stage,
    zhbevx_2stage_work_size,
    Complex<f64>,
    f64,
    kits!(z),
    [rwork]
);

/// The shared driver. `sel = (vl, vu, il, iu, abstol)`; returns `(info, m)`.
fn driver<T: Scalar<Real = R> + Number, R: RealScalar>(
    which: Which,
    jobz: EigJob,
    range: EigRange,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    (vl, vu, il, iu, abstol): (R, R, i32, i32, R),
    ldz: i32,
    w: &mut Fa<R>,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    kit: &Kit<T, R>,
) -> Result<(i32, i32)> {
    let lwork = work.get_data().len() as i32;
    let lrwork = rwork.get_data().len() as i32;
    let liwork = iwork.get_data().len() as i32;
    let lower = uplo == Uplo::Lower;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    let (zero, one) = (R::zero(), R::one());
    let is_x = which == Which::X;
    // Positions of the arguments in the reference signatures.
    let (p_jobz, p_uplo, p_n, p_kd, p_ldab) = if is_x {
        (1, 3, 4, 5, 7)
    } else {
        (1, 2, 3, 4, 6)
    };
    let _ = p_uplo;
    if jobz != EigJob::NoVectors {
        return Err(LapackError::invalid_argument(p_jobz, "JOBZ must be 'N'"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(p_n, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(
            p_kd,
            "KD must be non-negative",
        ));
    } else if ldab < kd + 1 {
        return Err(LapackError::invalid_argument(
            p_ldab,
            "LDAB must be at least KD+1",
        ));
    }
    if is_x {
        if valeig && n > 0 && vu <= vl {
            return Err(LapackError::invalid_argument(11, "VU must exceed VL"));
        } else if indeig && (il < 1 || il > 1.max(n)) {
            return Err(LapackError::invalid_argument(
                12,
                "IL must be in 1..=max(1, N)",
            ));
        } else if indeig && (iu < n.min(il) || iu > n) {
            return Err(LapackError::invalid_argument(
                13,
                "IU must be in min(N, IL)..=N",
            ));
        } else if ldz < 1 {
            return Err(LapackError::invalid_argument(18, "LDZ is too small"));
        }
    } else if ldz < 1 {
        return Err(LapackError::invalid_argument(9, "LDZ is too small"));
    }
    let (lwmin, lrwmin, liwmin) = sizes(which, kit, n, kd);
    let (lhtrd, lwtrd) = if n > 1 { trd_sizes(kit, n, kd) } else { (0, 0) };
    let as_t = |x: i32| T::from_real((kit.roundup)(x));
    work.get_data_mut()[0] = as_t(lwmin);
    if which == Which::D {
        if kit.complex {
            rwork.get_data_mut()[0] = (kit.roundup)(lrwmin);
        }
        iwork.get_data_mut()[0] = liwmin;
    }
    match which {
        Which::V => {
            if lwork < lwmin {
                return Err(LapackError::invalid_argument(11, "LWORK is too small"));
            }
        }
        Which::D => {
            if lwork < lwmin {
                return Err(LapackError::invalid_argument(11, "LWORK is too small"));
            } else if kit.complex && lrwork < lrwmin {
                return Err(LapackError::invalid_argument(13, "LRWORK is too small"));
            } else if liwork < liwmin {
                return Err(LapackError::invalid_argument(
                    if kit.complex { 15 } else { 13 },
                    "LIWORK is too small",
                ));
            }
        }
        Which::X => {
            if lwork < lwmin {
                return Err(LapackError::invalid_argument(20, "LWORK is too small"));
            }
        }
    }
    let mut m = 0;
    if n == 0 {
        return Ok((0, 0));
    }
    let nu = n as usize;
    let abi = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldab as usize;
    if n == 1 {
        let diag = if which == Which::D || lower {
            ab.get_data()[abi(1, 1)]
        } else {
            ab.get_data()[abi(kd + 1, 1)]
        }
        .real_part();
        if is_x {
            m = 1;
            if valeig && !(vl < diag && vu >= diag) {
                m = 0;
            }
            if m == 1 {
                w[1_i32] = diag;
            }
            return Ok((0, m));
        }
        w[1_i32] = diag;
        return Ok((0, 0));
    }
    let smlnum = kit.safmin / kit.eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = if is_x {
        bignum.sqrt().min(one / kit.safmin.sqrt().sqrt())
    } else {
        bignum.sqrt()
    };
    let mut abstll = abstol;
    let (mut vll, mut vuu) = (zero, zero);
    if valeig {
        vll = vl;
        vuu = vu;
    }
    let mut dum = vector(&vec![zero; nu]);
    let anrm = (kit.lan)(Norm::Max, uplo, n, kd, ab, ldab, &mut dum);
    let mut iscale = false;
    let mut sigma = one;
    if anrm > zero && anrm < rmin {
        iscale = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        sigma = rmax / anrm;
        // The x driver leaves an infinite-norm matrix (sigma = 0) unscaled.
        if !is_x || sigma > zero {
            iscale = true;
        }
    }
    if iscale {
        let kind = if lower {
            MatrixType::SymmetricBandLower
        } else {
            MatrixType::SymmetricBandUpper
        };
        (kit.lascl)(kind, kd, kd, one, sigma, n, n, ab, ldab)?;
        if is_x {
            if abstol > zero {
                abstll = abstol * sigma;
            }
            if valeig {
                vll = vl * sigma;
                vuu = vu * sigma;
            }
        }
    }
    // Workspace partition of the reference.
    let indwrk = match (which, kit.complex) {
        (Which::V | Which::D, false) => n + lhtrd + 1,
        (Which::X, false) => 2 * n + lhtrd + 1,
        (_, true) => lhtrd + 1,
    };
    let llwork = lwork - indwrk + 1;
    let mut d = vector(&vec![zero; nu]);
    let mut e = vector(&vec![zero; nu]);
    let mut hous = vector(&vec![T::zero(); lhtrd.max(1) as usize]);
    // the band reduction needs `lwtrd` entries; the rest of a long caller workspace is left alone
    let mut wk = vector(&vec![T::zero(); llwork.min(lwtrd).max(1) as usize]);
    // `d` is `W` itself for the non-selective drivers.
    if is_x {
        (kit.sb2st)(
            false, jobz, uplo, n, kd, ab, ldab, &mut d, &mut e, &mut hous, &mut wk,
        )?;
    } else {
        (kit.sb2st)(
            false, jobz, uplo, n, kd, ab, ldab, w, &mut e, &mut hous, &mut wk,
        )?;
    }
    let mut info = 0;
    if !is_x {
        info = (kit.sterf)(n, w, &mut e)?;
        if iscale {
            let alpha = one / sigma;
            let imax = if (which == Which::D && !kit.complex) || info == 0 {
                n
            } else {
                info - 1
            };
            for v in &mut w.get_data_mut()[..imax.max(0) as usize] {
                *v = alpha * *v;
            }
        }
        work.get_data_mut()[0] = as_t(lwmin);
        if which == Which::D {
            if kit.complex {
                rwork.get_data_mut()[0] = (kit.roundup)(lrwmin);
            }
            iwork.get_data_mut()[0] = liwmin;
        }
        return Ok((info, 0));
    }
    let (il, iu) = (il, iu);
    let test = indeig && il == 1 && iu == n;
    let mut finished = false;
    if (alleig || test) && abstol <= zero {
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
        let mut sw = vector(&vec![zero; 4 * nu]);
        let mut siw = FortranArray::new(&vec![0i32; 3 * nu], &[3 * nu]);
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
            &mut sw,
            &mut siw,
        )?;
        if iinfo != 0 {
            info = n + iinfo;
        }
    }
    if iscale {
        let imax = if is_x || info == 0 { m } else { info - 1 };
        let alpha = one / sigma;
        for v in &mut w.get_data_mut()[..imax.max(0) as usize] {
            *v = alpha * *v;
        }
    }
    work.get_data_mut()[0] = as_t(lwmin);
    Ok((info, m))
}
