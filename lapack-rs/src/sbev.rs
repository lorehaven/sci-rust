//! Eigenproblem of a symmetric (Hermitian) band matrix: `sbev`, `sbevd`, `sbevx`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Eigenvalues and optionally eigenvectors of a real symmetric (complex
//! Hermitian, `hbev*`) band matrix: `sbev` by QL/QR iteration, `sbevd` by
//! divide and conquer, `sbevx` for a selected range by bisection and inverse
//! iteration. All reduce with `sbtrd` (`hbtrd`).
//!
//! # Arguments
//! - `jobz`, `uplo`, `n`, `kd`, `ab`, `ldab`: As in the reference; `ab` is
//!   destroyed.
//! - `w`: `[out]` the eigenvalues, ascending.
//! - `z`, `ldz`: `[out]` the eigenvectors when requested.
//! - `work`, `rwork`, `iwork` (`sbevd` only): `work(1)` and friends return
//!   the optimal lengths; the `*_work_size` functions give them.
//! - `range`, `q`, `ldq`, `vl`, `vu`, `il`, `iu`, `abstol`, `m`, `ifail`
//!   (`sbevx` only): as in the reference.
//!
//! # Errors
//! The reference's argument positions are kept.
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
    clippy::branches_sharing_code,
    clippy::missing_const_for_fn,
    clippy::range_minus_one,
    clippy::if_not_else,
    clippy::semicolon_if_nothing_returned
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemm::gemm;
use crate::blas::gemv::gemv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhb::{clanhb, zlanhb};
use crate::lansb::{dlansb, slansb};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{BandVect, Compz, EigJob, EigOrder, EigRange, MatrixType, Norm, Trans, Uplo};
use crate::sbtrd::{chbtrd, dsbtrd, ssbtrd, zhbtrd};
use crate::stebz::{dstebz, sstebz};
use crate::stedc::{cstedc, dstedc, sstedc, zstedc};
use crate::stein::{cstein, dstein, sstein, zstein};
use crate::steqr::{csteqr, dsteqr, ssteqr, zsteqr};
use crate::sterf::{dsterf, ssterf};

type Fa<T> = FortranArray<T>;

struct Kit<T: Number, R: Number> {
    safmin: R,
    eps: R,
    sbtrd: fn(
        BandVect,
        Uplo,
        i32,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<()>,
    sterf: fn(i32, &mut Fa<R>, &mut Fa<R>) -> Result<i32>,
    steqr: fn(Compz, i32, &mut Fa<R>, &mut Fa<R>, &mut Fa<T>, i32, &mut Fa<R>) -> Result<i32>,
    lan: fn(Norm, Uplo, i32, i32, &Fa<T>, i32, &mut Fa<R>) -> R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>,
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

fn band_kind(uplo: Uplo) -> MatrixType {
    if uplo == Uplo::Lower {
        MatrixType::SymmetricBandLower
    } else {
        MatrixType::SymmetricBandUpper
    }
}

fn vect_of(jobz: EigJob) -> BandVect {
    if jobz == EigJob::Vectors {
        BandVect::Form
    } else {
        BandVect::NoQ
    }
}

/// The scaling factor, if the matrix needs scaling (see `spev`).
fn scaling<T: Scalar<Real = R> + Number, R: RealScalar>(
    kit: &Kit<T, R>,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &Fa<T>,
    ldab: i32,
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
    let anrm = (kit.lan)(Norm::Max, uplo, n, kd, ab, ldab, &mut dum);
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

fn unscale_w<R: RealScalar + Number>(w: &mut Fa<R>, imax: i32, sigma: R) {
    let alpha = R::one() / sigma;
    for v in &mut w.get_data_mut()[..imax.max(0) as usize] {
        *v = alpha * *v;
    }
}

fn common_checks(
    jobz_ok: bool,
    n: i32,
    kd: i32,
    ldab: i32,
    ldz: i32,
    wantz: bool,
    pos: [i32; 4],
) -> Result<()> {
    let _ = jobz_ok;
    if n < 0 {
        return Err(LapackError::invalid_argument(
            pos[0],
            "N must be non-negative",
        ));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(
            pos[0] + 1,
            "KD must be non-negative",
        ));
    } else if ldab < kd + 1 {
        return Err(LapackError::invalid_argument(
            pos[1],
            "LDAB must be at least KD + 1",
        ));
    } else if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(pos[2], "LDZ is too small"));
    }
    let _ = pos[3];
    Ok(())
}

macro_rules! kit_of {
    ($t:ty, $r:ty, $lamch:ident, $sbtrd:ident, $sterf:ident, $steqr:ident, $lan:ident,
     $lascl:ident, $stebz:ident, $stein:ident) => {
        Kit::<$t, $r> {
            safmin: $lamch(MachineParam::SafeMin),
            eps: $lamch(MachineParam::Precision),
            sbtrd: $sbtrd,
            sterf: $sterf,
            steqr: $steqr,
            lan: $lan,
            lascl: $lascl,
            stebz: $stebz,
            stein: $stein,
        }
    };
}

// ------------------------------------------------------------------ sbev ---

macro_rules! sbev_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $sbtrd:ident, $sterf:ident,
     $steqr:ident, $lan:ident, $lascl:ident, $stebz:ident, $stein:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>, ldab: i32,
            w: &mut FortranArray<$r>, z: &mut FortranArray<$t>, ldz: i32,
        ) -> Result<i32> {
            let kit = kit_of!($t, $r, $lamch, $sbtrd, $sterf, $steqr, $lan, $lascl, $stebz, $stein);
            sbev(&kit, jobz, uplo, n, kd, ab, ldab, w, z, ldz)
        }
    };
}

sbev_wrapper!(
    /// Real Single Precision implementation of `sbev`
    ssbev,
    f32,
    f32,
    slamch,
    ssbtrd,
    ssterf,
    ssteqr,
    slansb,
    slascl,
    sstebz,
    sstein
);
sbev_wrapper!(
    /// Real Double Precision implementation of `sbev`
    dsbev,
    f64,
    f64,
    dlamch,
    dsbtrd,
    dsterf,
    dsteqr,
    dlansb,
    dlascl,
    dstebz,
    dstein
);
sbev_wrapper!(
    /// Complex Single Precision implementation of `hbev`
    chbev,
    Complex<f32>,
    f32,
    slamch,
    chbtrd,
    ssterf,
    csteqr,
    clanhb,
    clascl,
    sstebz,
    cstein
);
sbev_wrapper!(
    /// Complex Double Precision implementation of `hbev`
    zhbev,
    Complex<f64>,
    f64,
    dlamch,
    zhbtrd,
    dsterf,
    zsteqr,
    zlanhb,
    zlascl,
    dstebz,
    zstein
);

fn sbev<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    w: &mut Fa<R>,
    z: &mut Fa<T>,
    ldz: i32,
) -> Result<i32> {
    let wantz = jobz == EigJob::Vectors;
    common_checks(true, n, kd, ldab, ldz, wantz, [3, 6, 9, 0])?;
    if n == 0 {
        return Ok(0);
    }
    let lower = uplo == Uplo::Lower;
    if n == 1 {
        let p = if lower { 0 } else { kd as usize };
        w.get_data_mut()[0] = ab.get_data()[p].real_part();
        if wantz {
            z.get_data_mut()[0] = T::one();
        }
        return Ok(0);
    }
    let sigma = scaling(kit, uplo, n, kd, ab, ldab, false);
    if let Some(s) = sigma {
        (kit.lascl)(band_kind(uplo), kd, kd, R::one(), s, n, n, ab, ldab)?;
    }
    let nu = n as usize;
    let mut e = vector(&vec![R::zero(); nu]);
    let mut wk = vector(&vec![T::zero(); nu]);
    (kit.sbtrd)(
        vect_of(jobz),
        uplo,
        n,
        kd,
        ab,
        ldab,
        w,
        &mut e,
        z,
        ldz,
        &mut wk,
    )?;
    let info = if wantz {
        let mut ework = vector(&vec![R::zero(); (2 * nu).saturating_sub(2).max(1)]);
        (kit.steqr)(Compz::Update, n, w, &mut e, z, ldz, &mut ework)?
    } else {
        (kit.sterf)(n, w, &mut e)?
    };
    if let Some(s) = sigma {
        unscale_w(w, if info == 0 { n } else { info - 1 }, s);
    }
    Ok(info)
}

// ----------------------------------------------------------------- sbevd ---

fn sbevd_sizes(jobz: EigJob, n: i32, complex: bool) -> (i32, i32, i32) {
    let wantz = jobz == EigJob::Vectors;
    if n <= 1 {
        return (1, 1, 1);
    }
    if complex {
        if wantz {
            (2 * n * n, 1 + 5 * n + 2 * n * n, 3 + 5 * n)
        } else {
            (n, n, 1)
        }
    } else if wantz {
        (1 + 5 * n + 2 * n * n, 0, 3 + 5 * n)
    } else {
        (2 * n, 0, 1)
    }
}

macro_rules! sbevd_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $lamch:ident, $sbtrd:ident, $sterf:ident,
     $steqr:ident, $lan:ident, $lascl:ident, $stebz:ident, $stein:ident, $stedc:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>, ldab: i32,
            w: &mut FortranArray<$t>, z: &mut FortranArray<$t>, ldz: i32,
            work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = kit_of!($t, $t, $lamch, $sbtrd, $sterf, $steqr, $lan, $lascl, $stebz, $stein);
            sbevd_real(&kit, jobz, uplo, n, kd, ab, ldab, w, z, ldz, work, iwork, $stedc)
        }

        /// `(lwork, liwork)`: the minimum (and optimal) workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32) {
            let (lw, _, liw) = sbevd_sizes(jobz, n, false);
            (lw, liw)
        }
    };
}

sbevd_real!(
    /// Real Single Precision implementation of `sbevd`
    ssbevd,
    ssbevd_work_size,
    f32,
    slamch,
    ssbtrd,
    ssterf,
    ssteqr,
    slansb,
    slascl,
    sstebz,
    sstein,
    sstedc
);
sbevd_real!(
    /// Real Double Precision implementation of `sbevd`
    dsbevd,
    dsbevd_work_size,
    f64,
    dlamch,
    dsbtrd,
    dsterf,
    dsteqr,
    dlansb,
    dlascl,
    dstebz,
    dstein,
    dstedc
);

fn gemm_nn<T: Scalar + Number>(n: usize, z: &Fa<T>, ldz: usize, wmat: &[T]) -> Vec<T> {
    let a = {
        let mut v = Vec::with_capacity(n * n);
        for j in 0..n {
            v.extend_from_slice(&z.get_data()[j * ldz..j * ldz + n]);
        }
        FortranArray::new(&v, &[n, n])
    };
    let b = FortranArray::new(wmat, &[n, n]);
    let mut c = FortranArray::new(&vec![T::zero(); n * n], &[n, n]);
    let _ = gemm(
        Trans::NoTranspose,
        Trans::NoTranspose,
        n as i32,
        n as i32,
        n as i32,
        T::one(),
        &a,
        n as i32,
        &b,
        n as i32,
        T::zero(),
        &mut c,
        n as i32,
    );
    c.get_data().to_vec()
}

fn copy_to_z<T: Scalar + Number>(n: usize, src: &[T], z: &mut Fa<T>, ldz: usize) {
    for j in 0..n {
        z.get_data_mut()[j * ldz..j * ldz + n].copy_from_slice(&src[j * n..j * n + n]);
    }
}

fn sbevd_real<R: RealScalar + Number>(
    kit: &Kit<R, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut Fa<R>,
    ldab: i32,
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
    let (lwmin, _, liwmin) = sbevd_sizes(jobz, n, false);
    common_checks(true, n, kd, ldab, ldz, wantz, [3, 6, 9, 0])?;
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = as_r(lwmin);
    iwork.get_data_mut()[0] = liwmin;
    let lwork = work.get_data().len() as i32;
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(11, "WORK is too short"));
    } else if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(13, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        // as in the reference, element (1,1) whatever `uplo` is
        w.get_data_mut()[0] = ab.get_data()[0];
        if wantz {
            z.get_data_mut()[0] = R::one();
        }
        return Ok(0);
    }
    let sigma = scaling(kit, uplo, n, kd, ab, ldab, false);
    if let Some(s) = sigma {
        (kit.lascl)(band_kind(uplo), kd, kd, R::one(), s, n, n, ab, ldab)?;
    }
    let nu = n as usize;
    let mut e = vector(&vec![R::zero(); nu]);
    let mut wk = vector(&vec![R::zero(); nu]);
    (kit.sbtrd)(
        vect_of(jobz),
        uplo,
        n,
        kd,
        ab,
        ldab,
        w,
        &mut e,
        z,
        ldz,
        &mut wk,
    )?;
    let info;
    if wantz {
        // LLWRK2 = LWORK - INDWK2 + 1 with INDWK2 = (N + 1) + N*N
        let llwrk2 = (lwork.min(lwmin) as usize)
            .saturating_sub(nu + nu * nu)
            .max(1);
        let mut wmat = FortranArray::new(&vec![R::zero(); nu * nu], &[nu, nu]);
        let mut wk2 = vector(&vec![R::zero(); llwrk2]);
        info = stedc(Compz::Identity, n, w, &mut e, &mut wmat, n, &mut wk2, iwork)?;
        let prod = gemm_nn(nu, z, ldz as usize, wmat.get_data());
        copy_to_z(nu, &prod, z, ldz as usize);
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

macro_rules! sbevd_complex {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lamch:ident, $sbtrd:ident,
     $sterf:ident, $steqr:ident, $lan:ident, $lascl:ident, $stebz:ident, $stein:ident,
     $stedc:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>, ldab: i32,
            w: &mut FortranArray<$r>, z: &mut FortranArray<$t>, ldz: i32,
            work: &mut FortranArray<$t>, rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = kit_of!($t, $r, $lamch, $sbtrd, $sterf, $steqr, $lan, $lascl, $stebz, $stein);
            hbevd(&kit, jobz, uplo, n, kd, ab, ldab, w, z, ldz, work, rwork, iwork, $stedc)
        }

        /// `(lwork, lrwork, liwork)`: the minimum (and optimal) workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32, i32) {
            sbevd_sizes(jobz, n, true)
        }
    };
}

sbevd_complex!(
    /// Complex Single Precision implementation of `hbevd`
    chbevd,
    chbevd_work_size,
    Complex<f32>,
    f32,
    slamch,
    chbtrd,
    ssterf,
    csteqr,
    clanhb,
    clascl,
    sstebz,
    cstein,
    cstedc
);
sbevd_complex!(
    /// Complex Double Precision implementation of `hbevd`
    zhbevd,
    zhbevd_work_size,
    Complex<f64>,
    f64,
    dlamch,
    zhbtrd,
    dsterf,
    zsteqr,
    zlanhb,
    zlascl,
    dstebz,
    zstein,
    zstedc
);

fn hbevd<R: RealScalar + Number, T: Scalar<Real = R> + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut Fa<T>,
    ldab: i32,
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
    let (lwmin, lrwmin, liwmin) = sbevd_sizes(jobz, n, true);
    common_checks(true, n, kd, ldab, ldz, wantz, [3, 6, 9, 0])?;
    let as_r = |x: i32| R::from(x).expect("fits");
    work.get_data_mut()[0] = T::from_real(as_r(lwmin));
    rwork.get_data_mut()[0] = as_r(lrwmin);
    iwork.get_data_mut()[0] = liwmin;
    let (lwork, lrwork) = (work.get_data().len() as i32, rwork.get_data().len() as i32);
    if lwork < lwmin {
        return Err(LapackError::invalid_argument(11, "WORK is too short"));
    } else if lrwork < lrwmin {
        return Err(LapackError::invalid_argument(13, "RWORK is too short"));
    } else if (iwork.get_data().len() as i32) < liwmin {
        return Err(LapackError::invalid_argument(15, "IWORK is too short"));
    }
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        w.get_data_mut()[0] = ab.get_data()[0].real_part();
        if wantz {
            z.get_data_mut()[0] = T::one();
        }
        return Ok(0);
    }
    let sigma = scaling(kit, uplo, n, kd, ab, ldab, false);
    if let Some(s) = sigma {
        (kit.lascl)(band_kind(uplo), kd, kd, R::one(), s, n, n, ab, ldab)?;
    }
    let nu = n as usize;
    let mut e = vector(&vec![R::zero(); nu]);
    let mut wk = vector(&vec![T::zero(); nu]);
    (kit.sbtrd)(
        vect_of(jobz),
        uplo,
        n,
        kd,
        ab,
        ldab,
        w,
        &mut e,
        z,
        ldz,
        &mut wk,
    )?;
    let info;
    if wantz {
        // LLWK2 = LWORK - INDWK2 + 1 with INDWK2 = 1 + N*N; LLRWK = LRWORK - INDWRK + 1
        let llwk2 = (lwork.min(lwmin) as usize).saturating_sub(nu * nu).max(1);
        let llrwk = (lrwork.min(lrwmin) as usize).saturating_sub(nu).max(1);
        let mut wmat = FortranArray::new(&vec![T::zero(); nu * nu], &[nu, nu]);
        let mut wk2 = vector(&vec![T::zero(); llwk2.max(1)]);
        let mut rk = vector(&vec![R::zero(); llrwk]);
        info = stedc(
            Compz::Identity,
            n,
            w,
            &mut e,
            &mut wmat,
            n,
            &mut wk2,
            &mut rk,
            iwork,
        )?;
        let prod = gemm_nn(nu, z, ldz as usize, wmat.get_data());
        copy_to_z(nu, &prod, z, ldz as usize);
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

// ----------------------------------------------------------------- sbevx ---

macro_rules! sbevx_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $sbtrd:ident, $sterf:ident,
     $steqr:ident, $lan:ident, $lascl:ident, $stebz:ident, $stein:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, range: EigRange, uplo: Uplo, n: i32, kd: i32, ab: &mut FortranArray<$t>,
            ldab: i32, q: &mut FortranArray<$t>, ldq: i32, vl: $r, vu: $r, il: i32, iu: i32,
            abstol: $r, m: &mut i32, w: &mut FortranArray<$r>, z: &mut FortranArray<$t>, ldz: i32,
            ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let kit = kit_of!($t, $r, $lamch, $sbtrd, $sterf, $steqr, $lan, $lascl, $stebz, $stein);
            sbevx(&kit, jobz, range, uplo, n, kd, ab, ldab, q, ldq, vl, vu, il, iu, abstol, m, w, z, ldz, ifail)
        }
    };
}

sbevx_wrapper!(
    /// Real Single Precision implementation of `sbevx`
    ssbevx,
    f32,
    f32,
    slamch,
    ssbtrd,
    ssterf,
    ssteqr,
    slansb,
    slascl,
    sstebz,
    sstein
);
sbevx_wrapper!(
    /// Real Double Precision implementation of `sbevx`
    dsbevx,
    f64,
    f64,
    dlamch,
    dsbtrd,
    dsterf,
    dsteqr,
    dlansb,
    dlascl,
    dstebz,
    dstein
);
sbevx_wrapper!(
    /// Complex Single Precision implementation of `hbevx`
    chbevx,
    Complex<f32>,
    f32,
    slamch,
    chbtrd,
    ssterf,
    csteqr,
    clanhb,
    clascl,
    sstebz,
    cstein
);
sbevx_wrapper!(
    /// Complex Double Precision implementation of `hbevx`
    zhbevx,
    Complex<f64>,
    f64,
    dlamch,
    zhbtrd,
    dsterf,
    zsteqr,
    zlanhb,
    zlascl,
    dstebz,
    zstein
);

fn sbevx<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    kit: &Kit<T, R>,
    jobz: EigJob,
    range: EigRange,
    uplo: Uplo,
    n: i32,
    kd: i32,
    ab: &mut Fa<T>,
    ldab: i32,
    q: &mut Fa<T>,
    ldq: i32,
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
    let (zero, one) = (R::zero(), R::one());
    let wantz = jobz == EigJob::Vectors;
    let alleig = range == EigRange::All;
    let valeig = range == EigRange::Value;
    let indeig = range == EigRange::Index;
    let lower = uplo == Uplo::Lower;
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    } else if kd < 0 {
        return Err(LapackError::invalid_argument(5, "KD must be non-negative"));
    } else if ldab < kd + 1 {
        return Err(LapackError::invalid_argument(
            7,
            "LDAB must be at least KD + 1",
        ));
    } else if wantz && ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDQ must be at least max(1, N)",
        ));
    }
    if valeig {
        if n > 0 && vu <= vl {
            return Err(LapackError::invalid_argument(11, "VU must exceed VL"));
        }
    } else if indeig {
        if il < 1 || il > 1.max(n) {
            return Err(LapackError::invalid_argument(
                12,
                "IL must be in 1..=max(1, N)",
            ));
        }
        if iu < n.min(il) || iu > n {
            return Err(LapackError::invalid_argument(
                13,
                "IU must be in min(N, IL)..=N",
            ));
        }
    }
    if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(18, "LDZ is too small"));
    }
    *m_out = 0;
    if n == 0 {
        return Ok(0);
    }
    let nu = n as usize;
    if nu == 1 {
        *m_out = 1;
        let tmp1 = ab.get_data()[if lower { 0 } else { kd as usize }].real_part();
        if valeig && !(vl < tmp1 && vu >= tmp1) {
            *m_out = 0;
        }
        if *m_out == 1 {
            w.get_data_mut()[0] = tmp1;
            if wantz {
                z.get_data_mut()[0] = T::one();
            }
        }
        return Ok(0);
    }
    let sigma = scaling(kit, uplo, n, kd, ab, ldab, true);
    let mut abstll = abstol;
    let (mut vll, mut vuu) = (zero, zero);
    if valeig {
        vll = vl;
        vuu = vu;
    }
    if let Some(s) = sigma {
        (kit.lascl)(band_kind(uplo), kd, kd, one, s, n, n, ab, ldab)?;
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
    let mut wk = vector(&vec![T::zero(); nu]);
    (kit.sbtrd)(
        vect_of(jobz),
        uplo,
        n,
        kd,
        ab,
        ldab,
        &mut d,
        &mut e,
        q,
        ldq,
        &mut wk,
    )?;
    let test = indeig && il == 1 && iu == n;
    let mut info = 0;
    let mut finished = false;
    if (alleig || test) && abstol <= zero {
        w.get_data_mut()[..nu].copy_from_slice(&d.get_data()[..nu]);
        let mut ee = vector(&e.get_data()[..nu - 1]);
        if !wantz {
            info = (kit.sterf)(n, w, &mut ee)?;
        } else {
            let ldqu = ldq as usize;
            let ldzu = ldz as usize;
            for j in 0..nu {
                z.get_data_mut()[j * ldzu..j * ldzu + nu]
                    .copy_from_slice(&q.get_data()[j * ldqu..j * ldqu + nu]);
            }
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
        let mut wkr = vector(&vec![zero; 4 * nu]);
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
            &mut wkr,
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
            let (ldqu, ldzu) = (ldq as usize, ldz as usize);
            let qm = {
                let mut v = Vec::with_capacity(nu * nu);
                for j in 0..nu {
                    v.extend_from_slice(&q.get_data()[j * ldqu..j * ldqu + nu]);
                }
                FortranArray::new(&v, &[nu, nu])
            };
            for j in 0..m as usize {
                let col: Vec<T> = z.get_data()[j * ldzu..j * ldzu + nu].to_vec();
                let x = FortranArray::new(&col, &[nu]);
                let mut y = FortranArray::new(&vec![T::zero(); nu], &[nu]);
                gemv(
                    Trans::NoTranspose,
                    n,
                    n,
                    T::one(),
                    &qm,
                    n,
                    &x,
                    1,
                    T::zero(),
                    &mut y,
                    1,
                )?;
                z.get_data_mut()[j * ldzu..j * ldzu + nu].copy_from_slice(y.get_data());
            }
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
