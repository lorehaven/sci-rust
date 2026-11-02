//! Packed condition numbers, refinement and expert drivers (`ppcon`, `tpcon`, `ppsvx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! The packed-storage counterparts of `pocon`, `trcon`, `laqsy`, `lantr`,
//! `porfs`, `trrfs` and `posvx`. The condition estimators call [`crate::latps`]
//! (the packed scaled triangular solve); the refinement routines expand the
//! packed triangle and run the full-storage kernels, whose arithmetic is
//! identical to the packed one.
//!
//! # Errors
//! Argument positions follow the reference signatures.
//!
//! # Returns
//! The reciprocal condition number (`ppcon`, `tpcon`), the norm (`lantp`),
//! whether scaling was applied (`laqsp`, `laqhp`), or `info` (`ppsvx`).

#![allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::type_complexity,
    clippy::suboptimal_flops,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::assign_op_pattern,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::iamax::{icamax, idamax, isamax, izamax};
use crate::csrscl::{csrscl, zdrscl};
use crate::error::{LapackError, Result};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhp::{clanhp, zlanhp};
use crate::lansp::{dlansp, slansp};
use crate::lantr::lantr_at;
use crate::lassq::{classq, dlassq, slassq, zlassq};
use crate::latps::{clatps, dlatps, slatps, zlatps};
use crate::options::{Diag, Fact, Norm, Trans, Uplo};
use crate::porfs::porfs;
use crate::pptrf::{
    cppequ, cpptrf, cpptrs, dppequ, dpptrf, dpptrs, pptrs_kernel, sppequ, spptrf, spptrs, zppequ,
    zpptrf, zpptrs,
};
use crate::rscl::{drscl, srscl};
use crate::sptrf::unpack;
use crate::trrfs::{ctrrfs, dtrrfs, strrfs, ztrrfs};

const fn check_pp(n: i32, anorm_neg: bool) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if anorm_neg {
        return Err(LapackError::invalid_argument(
            4,
            "ANORM must be non-negative",
        ));
    }
    Ok(())
}

const fn check_tp(norm: Norm, n: i32) -> Result<bool> {
    let one = match norm {
        Norm::One => true,
        Norm::Inf => false,
        _ => return Err(LapackError::invalid_argument(1, "NORM must be One or Inf")),
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    Ok(one)
}

fn fa2<T: Number>(v: &[T], n: usize) -> FortranArray<T> {
    FortranArray::new(v, &[n.max(1), n.max(1)])
}

macro_rules! ppcon_real {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latrs:ident, $iamax:ident,
     $rscl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            a: &FortranArray<$r>,
            anorm: $r,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<$r> {
            check_pp(n, anorm < 0.0)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            } else if anorm == zero {
                return Ok(zero);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin);
            let mut xv = FortranArray::new(&work.get_data()[..nu], &[nu]);
            let mut vv = FortranArray::new(&work.get_data()[nu..2 * nu], &[nu]);
            let mut cn = FortranArray::new(&work.get_data()[2 * nu..3 * nu], &[nu]);
            let mut rcond = zero;
            let mut ainvnm = zero;
            let mut kase = 0;
            let mut isave = [0i32; 3];
            let mut normin = false;
            loop {
                $lacn2(n, &mut vv, &mut xv, iwork, &mut ainvnm, &mut kase, &mut isave);
                if kase == 0 {
                    if ainvnm != zero {
                        rcond = (one / ainvnm) / anorm;
                    }
                    break;
                }
                let (scalel, scaleu);
                if uplo == Uplo::Upper {
                    scalel = $latrs(Uplo::Upper, Trans::Transpose, Diag::NonUnit, normin, n, a, &mut xv, &mut cn)?;
                    normin = true;
                    scaleu = $latrs(Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, normin, n, a, &mut xv, &mut cn)?;
                } else {
                    scalel = $latrs(Uplo::Lower, Trans::NoTranspose, Diag::NonUnit, normin, n, a, &mut xv, &mut cn)?;
                    normin = true;
                    scaleu = $latrs(Uplo::Lower, Trans::Transpose, Diag::NonUnit, normin, n, a, &mut xv, &mut cn)?;
                }
                let scale = scalel * scaleu;
                if scale != one {
                    let ix = $iamax(n, &xv, 1) as usize;
                    if scale < xv.get_data()[ix - 1].abs() * smlnum || scale == zero {
                        break;
                    }
                    $rscl(n, scale, &mut xv, 1);
                }
            }
            let wd = work.get_data_mut();
            wd[..nu].copy_from_slice(&xv.get_data()[..nu]);
            wd[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
            wd[2 * nu..3 * nu].copy_from_slice(&cn.get_data()[..nu]);
            Ok(rcond)
        }
    };
}

macro_rules! ppcon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latrs:ident, $iamax:ident,
     $rscl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            a: &FortranArray<Complex<$r>>,
            anorm: $r,
            work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<$r> {
            check_pp(n, anorm < 0.0)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            } else if anorm == zero {
                return Ok(zero);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin);
            let mut xv = FortranArray::new(&work.get_data()[..nu], &[nu]);
            let mut vv = FortranArray::new(&work.get_data()[nu..2 * nu], &[nu]);
            let mut rw = FortranArray::new(&rwork.get_data()[..nu], &[nu]);
            let mut rcond = zero;
            let mut ainvnm = zero;
            let mut kase = 0;
            let mut isave = [0i32; 3];
            let mut normin = false;
            loop {
                $lacn2(n, &mut vv, &mut xv, &mut ainvnm, &mut kase, &mut isave);
                if kase == 0 {
                    if ainvnm != zero {
                        rcond = (one / ainvnm) / anorm;
                    }
                    break;
                }
                let (scalel, scaleu);
                if uplo == Uplo::Upper {
                    scalel = $latrs(Uplo::Upper, Trans::ConjugateTranspose, Diag::NonUnit, normin, n, a, &mut xv, &mut rw)?;
                    normin = true;
                    scaleu = $latrs(Uplo::Upper, Trans::NoTranspose, Diag::NonUnit, normin, n, a, &mut xv, &mut rw)?;
                } else {
                    scalel = $latrs(Uplo::Lower, Trans::NoTranspose, Diag::NonUnit, normin, n, a, &mut xv, &mut rw)?;
                    normin = true;
                    scaleu = $latrs(Uplo::Lower, Trans::ConjugateTranspose, Diag::NonUnit, normin, n, a, &mut xv, &mut rw)?;
                }
                let scale = scalel * scaleu;
                if scale != one {
                    let ix = $iamax(n, &xv, 1) as usize;
                    let z = xv.get_data()[ix - 1];
                    if scale < (z.re.abs() + z.im.abs()) * smlnum || scale == zero {
                        break;
                    }
                    $rscl(n, scale, &mut xv, 1);
                }
            }
            let wd = work.get_data_mut();
            wd[..nu].copy_from_slice(&xv.get_data()[..nu]);
            wd[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
            rwork.get_data_mut()[..nu].copy_from_slice(&rw.get_data()[..nu]);
            Ok(rcond)
        }
    };
}

macro_rules! tpcon_real {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latps:ident, $iamax:ident, $rscl:ident, $lantp:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, uplo: Uplo, diag: Diag, n: i32, a: &FortranArray<$r>,
            work: &mut FortranArray<$r>, iwork: &mut FortranArray<i32>,
        ) -> Result<$r> {
            let onenrm = check_tp(norm, n)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin) * (1.max(n) as $r);
            // DLANTR uses WORK(1:N) as scratch for the infinity norm.
            let mut scratch = FortranArray::new(&work.get_data()[..nu], &[nu]);
            let anorm = $lantp(norm, uplo, diag, n, a, &mut scratch);
            work.get_data_mut()[..nu].copy_from_slice(&scratch.get_data()[..nu]);
            let mut rcond = zero;
            if anorm > zero {
                let wd = work.get_data();
                let mut xv = FortranArray::new(&wd[..nu], &[nu]);
                let mut vv = FortranArray::new(&wd[nu..2 * nu], &[nu]);
                let mut cn = FortranArray::new(&wd[2 * nu..3 * nu], &[nu]);
                let mut ainvnm = zero;
                let mut normin = false;
                let kase1 = if onenrm { 1 } else { 2 };
                let mut kase = 0;
                let mut isave = [0i32; 3];
                'outer: {
                    loop {
                        $lacn2(n, &mut vv, &mut xv, iwork, &mut ainvnm, &mut kase, &mut isave);
                        if kase == 0 {
                            break;
                        }
                        let t = if kase == kase1 { Trans::NoTranspose } else { Trans::Transpose };
                        let scale = $latps(uplo, t, diag, normin, n, a, &mut xv, &mut cn)?;
                        normin = true;
                        if scale != one {
                            let ix = $iamax(n, &xv, 1) as usize;
                            let xnorm = xv.get_data()[ix - 1].abs();
                            if scale < xnorm * smlnum || scale == zero {
                                break 'outer;
                            }
                            $rscl(n, scale, &mut xv, 1);
                        }
                    }
                    if ainvnm != zero {
                        rcond = (one / anorm) / ainvnm;
                    }
                }
                let wm = work.get_data_mut();
                wm[..nu].copy_from_slice(&xv.get_data()[..nu]);
                wm[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
                wm[2 * nu..3 * nu].copy_from_slice(&cn.get_data()[..nu]);
            }
            Ok(rcond)
        }
    };
}

macro_rules! tpcon_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident, $lacn2:ident, $latps:ident, $iamax:ident, $rscl:ident, $lantp:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            norm: Norm, uplo: Uplo, diag: Diag, n: i32, a: &FortranArray<Complex<$r>>,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<$r> {
            let onenrm = check_tp(norm, n)?;
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            if n == 0 {
                return Ok(one);
            }
            let nu = n as usize;
            let smlnum = $lamch(MachineParam::SafeMin) * (1.max(n) as $r);
            let mut scratch = FortranArray::new(&rwork.get_data()[..nu], &[nu]);
            let anorm = $lantp(norm, uplo, diag, n, a, &mut scratch);
            rwork.get_data_mut()[..nu].copy_from_slice(&scratch.get_data()[..nu]);
            let mut rcond = zero;
            if anorm > zero {
                let wd = work.get_data();
                let mut xv = FortranArray::new(&wd[..nu], &[nu]);
                let mut vv = FortranArray::new(&wd[nu..2 * nu], &[nu]);
                let mut cn = FortranArray::new(&rwork.get_data()[..nu], &[nu]);
                let mut ainvnm = zero;
                let mut normin = false;
                let kase1 = if onenrm { 1 } else { 2 };
                let mut kase = 0;
                let mut isave = [0i32; 3];
                'outer: {
                    loop {
                        $lacn2(n, &mut vv, &mut xv, &mut ainvnm, &mut kase, &mut isave);
                        if kase == 0 {
                            break;
                        }
                        let t = if kase == kase1 { Trans::NoTranspose } else { Trans::ConjugateTranspose };
                        let scale = $latps(uplo, t, diag, normin, n, a, &mut xv, &mut cn)?;
                        normin = true;
                        if scale != one {
                            let ix = $iamax(n, &xv, 1) as usize;
                            let z = xv.get_data()[ix - 1];
                            let xnorm = z.re.abs() + z.im.abs();
                            if scale < xnorm * smlnum || scale == zero {
                                break 'outer;
                            }
                            $rscl(n, scale, &mut xv, 1);
                        }
                    }
                    if ainvnm != zero {
                        rcond = (one / anorm) / ainvnm;
                    }
                }
                let wm = work.get_data_mut();
                wm[..nu].copy_from_slice(&xv.get_data()[..nu]);
                wm[nu..2 * nu].copy_from_slice(&vv.get_data()[..nu]);
                rwork.get_data_mut()[..nu].copy_from_slice(&cn.get_data()[..nu]);
            }
            Ok(rcond)
        }
    };
}

ppcon_real!(
    /// Real Single Precision implementation of ppcon
    sppcon,
    f32,
    slamch,
    slacn2,
    slatps,
    isamax,
    srscl
);
ppcon_real!(
    /// Real Double Precision implementation of ppcon
    dppcon,
    f64,
    dlamch,
    dlacn2,
    dlatps,
    idamax,
    drscl
);
ppcon_complex!(
    /// Complex Single Precision implementation of ppcon
    cppcon,
    f32,
    slamch,
    clacn2,
    clatps,
    icamax,
    csrscl
);
ppcon_complex!(
    /// Complex Double Precision implementation of ppcon
    zppcon,
    f64,
    dlamch,
    zlacn2,
    zlatps,
    izamax,
    zdrscl
);

tpcon_real!(
    /// Real Single Precision implementation of tpcon
    stpcon,
    f32,
    slamch,
    slacn2,
    slatps,
    isamax,
    srscl,
    slantp
);
tpcon_real!(
    /// Real Double Precision implementation of tpcon
    dtpcon,
    f64,
    dlamch,
    dlacn2,
    dlatps,
    idamax,
    drscl,
    dlantp
);
tpcon_complex!(
    /// Complex Single Precision implementation of tpcon
    ctpcon,
    f32,
    slamch,
    clacn2,
    clatps,
    icamax,
    csrscl,
    clantp
);
tpcon_complex!(
    /// Complex Double Precision implementation of tpcon
    ztpcon,
    f64,
    dlamch,
    zlacn2,
    zlatps,
    izamax,
    zdrscl,
    zlantp
);

macro_rules! lantp_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lassq:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[must_use]
        pub fn $name(
            norm: Norm, uplo: Uplo, diag: Diag, n: i32, ap: &FortranArray<$t>, work: &mut FortranArray<$r>,
        ) -> $r {
            // the triangle is read where it lies: the column starts of a packed triangle
            let nu = n.max(0) as usize;
            let dg = move |j: usize| {
                if uplo == Uplo::Upper {
                    j * (j + 1) / 2 + j
                } else {
                    j * nu - j * j.saturating_sub(1) / 2
                }
            };
            lantr_at(norm, uplo, diag, n, n, ap.get_data(), dg, work, $lassq)
        }
    };
}
lantp_wrapper!(
    /// Real Single Precision implementation of lantp
    slantp,
    f32,
    f32,
    slassq
);
lantp_wrapper!(
    /// Real Double Precision implementation of lantp
    dlantp,
    f64,
    f64,
    dlassq
);
lantp_wrapper!(
    /// Complex Single Precision implementation of lantp
    clantp,
    Complex<f32>,
    f32,
    classq
);
lantp_wrapper!(
    /// Complex Double Precision implementation of lantp
    zlantp,
    Complex<f64>,
    f64,
    zlassq
);

/// `laqsp` / `laqhp` kernel; returns whether the scaling was applied.
fn laqsp_kernel<T: Scalar + Number>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    ap: &mut [T],
    s: &[T::Real],
    scond: T::Real,
    amax: T::Real,
    safmin: T::Real,
    prec: T::Real,
) -> bool {
    let thresh = <T::Real as num_core::NumCast>::from(0.1_f64).unwrap();
    if n == 0 {
        return false;
    }
    let small = safmin / prec;
    let large = <T::Real as num_core::One>::one() / small;
    if scond >= thresh && amax >= small && amax <= large {
        return false;
    }
    let mut jc = 0;
    for j in 0..n {
        let cj = s[j];
        let (lo, hi) = if uplo == Uplo::Upper {
            (0, j)
        } else {
            (j, n - 1)
        };
        for i in lo..=hi {
            let pos = if uplo == Uplo::Upper {
                jc + i
            } else {
                jc + i - j
            };
            if herm && i == j {
                ap[pos] = T::from_real(cj * cj * ap[pos].real_part());
            } else {
                ap[pos] = T::from_real(cj * s[i]) * ap[pos];
            }
        }
        jc += if uplo == Uplo::Upper { j + 1 } else { n - j };
    }
    true
}

macro_rules! laqsp_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $herm:expr, $lam:ident) => {
        $(#[$doc])*
        pub fn $name(
            uplo: Uplo, n: i32, ap: &mut FortranArray<$t>, s: &FortranArray<$r>, scond: $r, amax: $r,
        ) -> bool {
            laqsp_kernel::<$t>(
                $herm, uplo, n.max(0) as usize, ap.get_data_mut(), s.get_data(), scond, amax,
                $lam(MachineParam::SafeMin), $lam(MachineParam::Precision),
            )
        }
    };
}
laqsp_wrapper!(
    /// Real Single Precision implementation of laqsp
    slaqsp,
    f32,
    f32,
    false,
    slamch
);
laqsp_wrapper!(
    /// Real Double Precision implementation of laqsp
    dlaqsp,
    f64,
    f64,
    false,
    dlamch
);
laqsp_wrapper!(
    /// Complex Single Precision implementation of laqsp (symmetric)
    claqsp,
    Complex<f32>,
    f32,
    false,
    slamch
);
laqsp_wrapper!(
    /// Complex Double Precision implementation of laqsp (symmetric)
    zlaqsp,
    Complex<f64>,
    f64,
    false,
    dlamch
);
laqsp_wrapper!(
    /// Complex Single Precision implementation of laqhp (Hermitian)
    claqhp,
    Complex<f32>,
    f32,
    true,
    slamch
);
laqsp_wrapper!(
    /// Complex Double Precision implementation of laqhp (Hermitian)
    zlaqhp,
    Complex<f64>,
    f64,
    true,
    dlamch
);

macro_rules! pprfs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, ap: &FortranArray<$t>, afp: &FortranArray<$t>, b: &FortranArray<$t>,
            ldb: i32, x: &mut FortranArray<$t>, ldx: i32, ferr: &mut FortranArray<$t>, berr: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<()> {
            chk_rfs(n, nrhs, ldb, ldx, 7, 9)?;
            let nu = n as usize;
            let a = unpack(uplo, nu, ap.get_data());
            let af = unpack(uplo, nu, afp.get_data());
            let (mut res, mut v, mut bnd, mut isgn) =
                (vec![0.0 as $t; nu], vec![0.0 as $t; nu], vec![0.0 as $t; nu], iwork.get_data()[..nu].to_vec());
            if nu > 0 {
                let wd = work.get_data();
                bnd.copy_from_slice(&wd[..nu]);
                res.copy_from_slice(&wd[nu..2 * nu]);
                v.copy_from_slice(&wd[2 * nu..3 * nu]);
            }
            let solve = |r: &mut [$t]| pptrs_kernel::<$t>(false, uplo, nu, 1, afp.get_data(), r, nu.max(1));
            porfs(
                false, uplo, n, nrhs, &a, n.max(1), &af, n.max(1), b.get_data(), ldb, x.get_data_mut(), ldx,
                ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut v, &mut bnd, &mut isgn,
                |v, x, est, kase, isave, isgn| {
                    let mut va = FortranArray::new(&v[..], &[v.len().max(1)]);
                    let mut xa = FortranArray::new(&x[..], &[x.len().max(1)]);
                    let mut ia = FortranArray::new(&isgn[..], &[isgn.len().max(1)]);
                    $lacn2(v.len() as i32, &mut va, &mut xa, &mut ia, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..v.len()]);
                    x.copy_from_slice(&xa.get_data()[..x.len()]);
                    isgn.copy_from_slice(&ia.get_data()[..isgn.len()]);
                },
                Some(&solve),
            )?;
            if nu > 0 {
                let wm = work.get_data_mut();
                wm[..nu].copy_from_slice(&bnd);
                wm[nu..2 * nu].copy_from_slice(&res);
                wm[2 * nu..3 * nu].copy_from_slice(&v);
                iwork.get_data_mut()[..nu].copy_from_slice(&isgn);
            }
            Ok(())
        }
    };
}
macro_rules! pprfs_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lacn2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, ap: &FortranArray<Complex<$r>>, afp: &FortranArray<Complex<$r>>,
            b: &FortranArray<Complex<$r>>, ldb: i32, x: &mut FortranArray<Complex<$r>>, ldx: i32,
            ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            chk_rfs(n, nrhs, ldb, ldx, 7, 9)?;
            let nu = n as usize;
            let a = unpack(uplo, nu, ap.get_data());
            let af = unpack(uplo, nu, afp.get_data());
            let z = Complex::new(0.0 as $r, 0.0 as $r);
            let (mut res, mut v, mut bnd, mut isgn) = (vec![z; nu], vec![z; nu], vec![0.0 as $r; nu], Vec::<i32>::new());
            if nu > 0 {
                res.copy_from_slice(&work.get_data()[..nu]);
                v.copy_from_slice(&work.get_data()[nu..2 * nu]);
                bnd.copy_from_slice(&rwork.get_data()[..nu]);
            }
            let solve = |r: &mut [Complex<$r>]| pptrs_kernel::<Complex<$r>>(true, uplo, nu, 1, afp.get_data(), r, nu.max(1));
            porfs(
                true, uplo, n, nrhs, &a, n.max(1), &af, n.max(1), b.get_data(), ldb, x.get_data_mut(), ldx,
                ferr.get_data_mut(), berr.get_data_mut(), &mut res, &mut v, &mut bnd, &mut isgn,
                |v, x, est, kase, isave, _isgn| {
                    let mut va = FortranArray::new(&v[..], &[v.len().max(1)]);
                    let mut xa = FortranArray::new(&x[..], &[x.len().max(1)]);
                    $lacn2(v.len() as i32, &mut va, &mut xa, est, kase, isave);
                    v.copy_from_slice(&va.get_data()[..v.len()]);
                    x.copy_from_slice(&xa.get_data()[..x.len()]);
                },
                Some(&solve),
            )?;
            if nu > 0 {
                work.get_data_mut()[..nu].copy_from_slice(&res);
                work.get_data_mut()[nu..2 * nu].copy_from_slice(&v);
                rwork.get_data_mut()[..nu].copy_from_slice(&bnd);
            }
            Ok(())
        }
    };
}
fn chk_rfs(n: i32, nrhs: i32, ldb: i32, ldx: i32, ldb_pos: i32, ldx_pos: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            3,
            "NRHS must be non-negative",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            ldb_pos,
            "LDB must be at least max(1, N)",
        ));
    } else if ldx < 1.max(n) {
        return Err(LapackError::invalid_argument(
            ldx_pos,
            "LDX must be at least max(1, N)",
        ));
    }
    Ok(())
}
pprfs_real!(
    /// Real Single Precision implementation of pprfs
    spprfs,
    f32,
    slacn2
);
pprfs_real!(
    /// Real Double Precision implementation of pprfs
    dpprfs,
    f64,
    dlacn2
);
pprfs_cplx!(
    /// Complex Single Precision implementation of pprfs
    cpprfs,
    f32,
    clacn2
);
pprfs_cplx!(
    /// Complex Double Precision implementation of pprfs
    zpprfs,
    f64,
    zlacn2
);

macro_rules! tprfs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $rfs:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, nrhs: i32, ap: &FortranArray<$t>, b: &FortranArray<$t>,
            ldb: i32, x: &FortranArray<$t>, ldx: i32, ferr: &mut FortranArray<$t>, berr: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<()> {
            chk_rfs(n, nrhs, ldb, ldx, 8, 10)?;
            let nu = n as usize;
            let a = unpack(uplo, nu, ap.get_data());
            $rfs(uplo, trans, diag, n, nrhs, &fa2(&a, nu), n.max(1), b, ldb, x, ldx, ferr, berr, work, iwork)
        }
    };
}
macro_rules! tprfs_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $rfs:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, trans: Trans, diag: Diag, n: i32, nrhs: i32, ap: &FortranArray<Complex<$r>>,
            b: &FortranArray<Complex<$r>>, ldb: i32, x: &FortranArray<Complex<$r>>, ldx: i32,
            ferr: &mut FortranArray<$r>, berr: &mut FortranArray<$r>, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            chk_rfs(n, nrhs, ldb, ldx, 8, 10)?;
            let nu = n as usize;
            let a = unpack(uplo, nu, ap.get_data());
            $rfs(uplo, trans, diag, n, nrhs, &fa2(&a, nu), n.max(1), b, ldb, x, ldx, ferr, berr, work, rwork)
        }
    };
}
tprfs_real!(
    /// Real Single Precision implementation of tprfs
    stprfs,
    f32,
    strrfs
);
tprfs_real!(
    /// Real Double Precision implementation of tprfs
    dtprfs,
    f64,
    dtrrfs
);
tprfs_cplx!(
    /// Complex Single Precision implementation of tprfs
    ctprfs,
    f32,
    ctrrfs
);
tprfs_cplx!(
    /// Complex Double Precision implementation of tprfs
    ztprfs,
    f64,
    ztrrfs
);

macro_rules! ppsvx_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $trf:ident, $trs:ident, $equ:ident, $laq:ident, $lan:ident,
     $con:ident, $rfs:ident, $lacpy:ident, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            fact: Fact, uplo: Uplo, n: i32, nrhs: i32, ap: &mut FortranArray<$t>, afp: &mut FortranArray<$t>,
            equed: &mut bool, s: &mut FortranArray<$r>, b: &mut FortranArray<$t>, ldb: i32,
            x: &mut FortranArray<$t>, ldx: i32, rcond: &mut $r, ferr: &mut FortranArray<$r>,
            berr: &mut FortranArray<$r>, work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
        let nofact = fact == Fact::NotFactored;
        let equil = fact == Fact::Equilibrate;
        let mut rcequ = false;
        let (mut smlnum, mut bignum) = (0.0 as $r, 0.0 as $r);
        let (mut scond, mut amax) = (0.0 as $r, 0.0 as $r);
        if nofact || equil {
            *equed = false;
        } else {
            rcequ = *equed;
            smlnum = $lam(MachineParam::SafeMin);
            bignum = 1.0 / smlnum;
        }
        let (zero, one) = (0.0 as $r, 1.0 as $r);
        let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
        if n < 0 {
            return bad(3, "N must be non-negative");
        } else if nrhs < 0 {
            return bad(4, "NRHS must be non-negative");
        }
        if rcequ {
            let (mut smin, mut smax) = (bignum, zero);
            for j in 1..=n {
                smin = smin.min(s[j]);
                smax = smax.max(s[j]);
            }
            if smin <= zero {
                return bad(8, "S must be positive");
            } else if n > 0 {
                scond = smin.max(smlnum) / smax.min(bignum);
            } else {
                scond = one;
            }
        }
        if ldb < 1.max(n) {
            return bad(10, "LDB must be at least max(1, N)");
        } else if ldx < 1.max(n) {
            return bad(12, "LDX must be at least max(1, N)");
        }
        if equil {
            let infequ = $equ(uplo, n, ap, s, &mut scond, &mut amax)?;
            if infequ == 0 {
                *equed = $laq(uplo, n, ap, s, scond, amax);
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
        let nu = n as usize;
        if nofact || equil {
            let m = nu * (nu + 1) / 2;
            afp.get_data_mut()[..m].copy_from_slice(&ap.get_data()[..m]);
            let info = $trf(uplo, n, afp)?;
            if info > 0 {
                *rcond = zero;
                return Ok(info);
            }
        }
        let anorm = $lan(Norm::Inf, uplo, n, ap, work);
        *rcond = $con(uplo, n, afp, anorm, work, iwork)?;
        $lacpy(None, n, nrhs, b, ldb, x, ldx);
        $trs(uplo, n, nrhs, afp, x, ldx)?;
        $rfs(uplo, n, nrhs, ap, afp, b, ldb, x, ldx, ferr, berr, work, iwork)?;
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
        let mut info = 0;
        if *rcond < $lam(MachineParam::Eps) {
            info = n + 1;
        }
        Ok(info)
        }
    };
}
macro_rules! ppsvx_cplx {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $trf:ident, $trs:ident, $equ:ident, $laq:ident, $lan:ident,
     $con:ident, $rfs:ident, $lacpy:ident, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            fact: Fact, uplo: Uplo, n: i32, nrhs: i32, ap: &mut FortranArray<$t>, afp: &mut FortranArray<$t>,
            equed: &mut bool, s: &mut FortranArray<$r>, b: &mut FortranArray<$t>, ldb: i32,
            x: &mut FortranArray<$t>, ldx: i32, rcond: &mut $r, ferr: &mut FortranArray<$r>,
            berr: &mut FortranArray<$r>, work: &mut FortranArray<$t>, rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
        let nofact = fact == Fact::NotFactored;
        let equil = fact == Fact::Equilibrate;
        let mut rcequ = false;
        let (mut smlnum, mut bignum) = (0.0 as $r, 0.0 as $r);
        let (mut scond, mut amax) = (0.0 as $r, 0.0 as $r);
        if nofact || equil {
            *equed = false;
        } else {
            rcequ = *equed;
            smlnum = $lam(MachineParam::SafeMin);
            bignum = 1.0 / smlnum;
        }
        let (zero, one) = (0.0 as $r, 1.0 as $r);
        let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
        if n < 0 {
            return bad(3, "N must be non-negative");
        } else if nrhs < 0 {
            return bad(4, "NRHS must be non-negative");
        }
        if rcequ {
            let (mut smin, mut smax) = (bignum, zero);
            for j in 1..=n {
                smin = smin.min(s[j]);
                smax = smax.max(s[j]);
            }
            if smin <= zero {
                return bad(8, "S must be positive");
            } else if n > 0 {
                scond = smin.max(smlnum) / smax.min(bignum);
            } else {
                scond = one;
            }
        }
        if ldb < 1.max(n) {
            return bad(10, "LDB must be at least max(1, N)");
        } else if ldx < 1.max(n) {
            return bad(12, "LDX must be at least max(1, N)");
        }
        if equil {
            let infequ = $equ(uplo, n, ap, s, &mut scond, &mut amax)?;
            if infequ == 0 {
                *equed = $laq(uplo, n, ap, s, scond, amax);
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
        let nu = n as usize;
        if nofact || equil {
            let m = nu * (nu + 1) / 2;
            afp.get_data_mut()[..m].copy_from_slice(&ap.get_data()[..m]);
            let info = $trf(uplo, n, afp)?;
            if info > 0 {
                *rcond = zero;
                return Ok(info);
            }
        }
        let anorm = $lan(Norm::Inf, uplo, n, ap, rwork);
        *rcond = $con(uplo, n, afp, anorm, work, rwork)?;
        $lacpy(None, n, nrhs, b, ldb, x, ldx);
        $trs(uplo, n, nrhs, afp, x, ldx)?;
        $rfs(uplo, n, nrhs, ap, afp, b, ldb, x, ldx, ferr, berr, work, rwork)?;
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
        let mut info = 0;
        if *rcond < $lam(MachineParam::Eps) {
            info = n + 1;
        }
        Ok(info)
        }
    };
}

ppsvx_real!(
    /// Real Single Precision implementation of ppsvx
    sppsvx,
    f32,
    f32,
    spptrf,
    spptrs,
    sppequ,
    slaqsp,
    slansp,
    sppcon,
    spprfs,
    slacpy,
    slamch
);
ppsvx_real!(
    /// Real Double Precision implementation of ppsvx
    dppsvx,
    f64,
    f64,
    dpptrf,
    dpptrs,
    dppequ,
    dlaqsp,
    dlansp,
    dppcon,
    dpprfs,
    dlacpy,
    dlamch
);
ppsvx_cplx!(
    /// Complex Single Precision implementation of ppsvx
    cppsvx,
    Complex<f32>,
    f32,
    cpptrf,
    cpptrs,
    cppequ,
    claqhp,
    clanhp,
    cppcon,
    cpprfs,
    clacpy,
    slamch
);
ppsvx_cplx!(
    /// Complex Double Precision implementation of ppsvx
    zppsvx,
    Complex<f64>,
    f64,
    zpptrf,
    zpptrs,
    zppequ,
    zlaqhp,
    zlanhp,
    zppcon,
    zpprfs,
    zlacpy,
    dlamch
);
