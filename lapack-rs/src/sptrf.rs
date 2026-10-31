//! Packed symmetric / Hermitian indefinite routines (`sptrf`, `sptrs`,
//! `sptri`, `spsv`, `spcon`, `sprfs`, `spsvx` and the Hermitian `hp*`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! The packed-storage Bunch-Kaufman family. The reference's packed
//! algorithms perform exactly the arithmetic of the unblocked full-storage
//! ones (`sytf2`, `sytrs`, `sytri`), only addressed through the packed
//! triangle, so each routine here expands the packed triangle, runs the
//! shared kernel and packs the result back. As in the reference, the
//! factorization is the unblocked algorithm for every `n`.
//!
//! # Arguments
//! - `uplo`, `n`, `ap`: The packed triangle (by columns); `afp` holds the factor.
//! - `ipiv`: The pivot indices (negative entries mark 2-by-2 blocks).
//! - `nrhs`, `b`, `ldb`, `x`, `ldx`: Right hand sides and solutions.
//! - `ferr`, `berr`, `rcond`, `anorm`: Error bounds and condition estimates.
//!
//! # Errors
//! Argument positions follow the reference signatures (`n` is argument 2 of
//! the one-matrix routines; `ldb` is 7 for `sptrs`/`spsv`, 8 for `sprfs`
//! and 9 for `spsvx`).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0` if `D(i, i)` is exactly zero
//! (`sptrf`, `sptri`, `spsv`, `spsvx`); `spsvx` returns `n + 1` if `rcond`
//! is below machine precision.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::type_complexity,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::jsv::Jsv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhp::{clanhp, zlanhp};
use crate::lansp::{clansp, dlansp, slansp, zlansp};
use crate::options::{Fact, Norm, Uplo};
use crate::pttrf::PtElem;
use crate::sycon::{checon, csycon, dsycon, ssycon, zhecon, zsycon};
use crate::syrfs::{cherfs, csyrfs, dsyrfs, ssyrfs, zherfs, zsyrfs};
use crate::sytf2::sytf2;
use crate::sytri::sytri;
use crate::sytrs::sytrs;

/// Expands a packed triangle into a zero-filled `n`-by-`n` array.
pub(crate) fn unpack<T: Copy + num_core::Zero>(uplo: Uplo, n: usize, ap: &[T]) -> Vec<T> {
    let mut a = vec![T::zero(); (n * n).max(1)];
    let mut k = 0;
    for j in 0..n {
        if uplo == Uplo::Upper {
            for i in 0..=j {
                a[i + j * n] = ap[k];
                k += 1;
            }
        } else {
            for i in j..n {
                a[i + j * n] = ap[k];
                k += 1;
            }
        }
    }
    a
}

/// Packs the stored triangle of an `n`-by-`n` array.
pub(crate) fn pack<T: Copy>(uplo: Uplo, n: usize, a: &[T], ap: &mut [T]) {
    let mut k = 0;
    for j in 0..n {
        if uplo == Uplo::Upper {
            for i in 0..=j {
                ap[k] = a[i + j * n];
                k += 1;
            }
        } else {
            for i in j..n {
                ap[k] = a[i + j * n];
                k += 1;
            }
        }
    }
}

const fn bad<T>(pos: i32, reason: &'static str) -> Result<T> {
    Err(LapackError::invalid_argument(pos, reason))
}

const fn chk_n(n: i32) -> Result<()> {
    if n < 0 {
        bad(2, "N must be non-negative")
    } else {
        Ok(())
    }
}

fn chk_trs(n: i32, nrhs: i32, ldb: i32, ldb_pos: i32) -> Result<()> {
    chk_n(n)?;
    if nrhs < 0 {
        return bad(3, "NRHS must be non-negative");
    } else if ldb < 1.max(n) {
        return bad(ldb_pos, "LDB must be at least max(1, N)");
    }
    Ok(())
}

pub(crate) fn sptrf_kernel<T: PtElem + Jsv>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    ap: &mut [T],
    ipiv: &mut [i32],
) -> i32
where
    T::Real: num_core::Float,
{
    let mut a = unpack(uplo, n, ap);
    let info = sytf2::<T>(herm, uplo, n, &mut a, n.max(1), ipiv);
    pack(uplo, n, &a, ap);
    info
}

pub(crate) fn sptrs_kernel<T: PtElem>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    nrhs: usize,
    ap: &[T],
    ipiv: &[i32],
    b: &mut [T],
    ldb: usize,
) {
    let a = unpack(uplo, n, ap);
    sytrs::<T>(herm, uplo, n, nrhs, &a, n.max(1), ipiv, b, ldb);
}

pub(crate) fn sptri_kernel<T: PtElem>(
    herm: bool,
    uplo: Uplo,
    n: usize,
    ap: &mut [T],
    ipiv: &[i32],
    work: &mut [T],
) -> i32 {
    let mut a = unpack(uplo, n, ap);
    let info = sytri::<T>(false, herm, uplo, n, &mut a, n.max(1), ipiv, work);
    pack(uplo, n, &a, ap);
    info
}

fn fa<T: Number>(v: &[T], n: usize) -> FortranArray<T> {
    FortranArray::new(v, &[n.max(1), n.max(1)])
}

macro_rules! sp_common {
    ($t:ty, $herm:expr, $trf:ident, $trs:ident, $tri:ident, $sv:ident) => {
        /// Bunch-Kaufman factorization of a packed symmetric / Hermitian matrix.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $trf(
            uplo: Uplo,
            n: i32,
            ap: &mut FortranArray<$t>,
            ipiv: &mut FortranArray<i32>,
        ) -> Result<i32> {
            chk_n(n)?;
            Ok(sptrf_kernel::<$t>(
                $herm,
                uplo,
                n as usize,
                ap.get_data_mut(),
                ipiv.get_data_mut(),
            ))
        }

        /// Solves with the packed Bunch-Kaufman factors.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $trs(
            uplo: Uplo,
            n: i32,
            nrhs: i32,
            ap: &FortranArray<$t>,
            ipiv: &FortranArray<i32>,
            b: &mut FortranArray<$t>,
            ldb: i32,
        ) -> Result<()> {
            chk_trs(n, nrhs, ldb, 7)?;
            sptrs_kernel::<$t>(
                $herm,
                uplo,
                n as usize,
                nrhs as usize,
                ap.get_data(),
                ipiv.get_data(),
                b.get_data_mut(),
                ldb as usize,
            );
            Ok(())
        }

        /// Inverse of a packed symmetric / Hermitian matrix from its factors.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $tri(
            uplo: Uplo,
            n: i32,
            ap: &mut FortranArray<$t>,
            ipiv: &FortranArray<i32>,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            chk_n(n)?;
            Ok(sptri_kernel::<$t>(
                $herm,
                uplo,
                n as usize,
                ap.get_data_mut(),
                ipiv.get_data(),
                work.get_data_mut(),
            ))
        }

        /// Factors and solves a packed symmetric / Hermitian indefinite system.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $sv(
            uplo: Uplo,
            n: i32,
            nrhs: i32,
            ap: &mut FortranArray<$t>,
            ipiv: &mut FortranArray<i32>,
            b: &mut FortranArray<$t>,
            ldb: i32,
        ) -> Result<i32> {
            chk_trs(n, nrhs, ldb, 7)?;
            let info = sptrf_kernel::<$t>(
                $herm,
                uplo,
                n as usize,
                ap.get_data_mut(),
                ipiv.get_data_mut(),
            );
            if info == 0 {
                sptrs_kernel::<$t>(
                    $herm,
                    uplo,
                    n as usize,
                    nrhs as usize,
                    ap.get_data(),
                    ipiv.get_data(),
                    b.get_data_mut(),
                    ldb as usize,
                );
            }
            Ok(info)
        }
    };
}

macro_rules! sp_real {
    ($t:ty, $trf:ident, $trs:ident, $tri:ident, $sv:ident, $con_name:ident, $rfs_name:ident, $svx:ident,
     $con:ident, $rfs:ident, $lan:ident, $lacpy:ident, $lam:ident) => {
        sp_common!($t, false, $trf, $trs, $tri, $sv);

        /// Reciprocal condition number of a packed symmetric matrix from its factors.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $con_name(
            uplo: Uplo,
            n: i32,
            ap: &FortranArray<$t>,
            ipiv: &FortranArray<i32>,
            anorm: $t,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<$t> {
            chk_n(n)?;
            if anorm < 0.0 {
                return bad(5, "ANORM must be non-negative");
            }
            let a = unpack(uplo, n as usize, ap.get_data());
            $con(
                uplo,
                n,
                &fa(&a, n as usize),
                n.max(1),
                ipiv,
                anorm,
                work,
                iwork,
            )
        }

        /// Iterative refinement and error bounds for a packed symmetric system.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $rfs_name(
            uplo: Uplo,
            n: i32,
            nrhs: i32,
            ap: &FortranArray<$t>,
            afp: &FortranArray<$t>,
            ipiv: &FortranArray<i32>,
            b: &FortranArray<$t>,
            ldb: i32,
            x: &mut FortranArray<$t>,
            ldx: i32,
            ferr: &mut FortranArray<$t>,
            berr: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<()> {
            chk_trs(n, nrhs, ldb, 8)?;
            if ldx < 1.max(n) {
                return bad(10, "LDX must be at least max(1, N)");
            }
            let nu = n as usize;
            let a = unpack(uplo, nu, ap.get_data());
            let af = unpack(uplo, nu, afp.get_data());
            $rfs(
                uplo,
                n,
                nrhs,
                &fa(&a, nu),
                n.max(1),
                &fa(&af, nu),
                n.max(1),
                ipiv,
                b,
                ldb,
                x,
                ldx,
                ferr,
                berr,
                work,
                iwork,
            )
        }

        /// Expert driver for a packed symmetric indefinite system.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $svx(
            fact: Fact,
            uplo: Uplo,
            n: i32,
            nrhs: i32,
            ap: &FortranArray<$t>,
            afp: &mut FortranArray<$t>,
            ipiv: &mut FortranArray<i32>,
            b: &FortranArray<$t>,
            ldb: i32,
            x: &mut FortranArray<$t>,
            ldx: i32,
            rcond: &mut $t,
            ferr: &mut FortranArray<$t>,
            berr: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let nofact = match fact {
                Fact::NotFactored => true,
                Fact::Factored => false,
                Fact::Equilibrate => return bad(1, "FACT must be Factored or NotFactored"),
            };
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if nrhs < 0 {
                return bad(4, "NRHS must be non-negative");
            } else if ldb < 1.max(n) {
                return bad(9, "LDB must be at least max(1, N)");
            } else if ldx < 1.max(n) {
                return bad(11, "LDX must be at least max(1, N)");
            }
            let nu = n as usize;
            if nofact {
                let m = nu * (nu + 1) / 2;
                afp.get_data_mut()[..m].copy_from_slice(&ap.get_data()[..m]);
                let info =
                    sptrf_kernel::<$t>(false, uplo, nu, afp.get_data_mut(), ipiv.get_data_mut());
                if info > 0 {
                    *rcond = 0.0;
                    return Ok(info);
                }
            }
            let anorm = $lan(Norm::Inf, uplo, n, ap, work);
            *rcond = $con_name(uplo, n, afp, ipiv, anorm, work, iwork)?;
            $lacpy(None, n, nrhs, b, ldb, x, ldx);
            $trs(uplo, n, nrhs, afp, ipiv, x, ldx)?;
            $rfs_name(
                uplo, n, nrhs, ap, afp, ipiv, b, ldb, x, ldx, ferr, berr, work, iwork,
            )?;
            let mut info = 0;
            if *rcond < $lam(MachineParam::Eps) {
                info = n + 1;
            }
            Ok(info)
        }
    };
}

macro_rules! sp_cplx {
    ($r:ty, $herm:expr, $trf:ident, $trs:ident, $tri:ident, $sv:ident, $con_name:ident, $rfs_name:ident,
     $svx:ident, $con:ident, $rfs:ident, $lan:ident, $lacpy:ident, $lam:ident) => {
        sp_common!(Complex<$r>, $herm, $trf, $trs, $tri, $sv);

        /// Reciprocal condition number of a packed matrix from its factors.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $con_name(
            uplo: Uplo,
            n: i32,
            ap: &FortranArray<Complex<$r>>,
            ipiv: &FortranArray<i32>,
            anorm: $r,
            work: &mut FortranArray<Complex<$r>>,
        ) -> Result<$r> {
            chk_n(n)?;
            if anorm < 0.0 {
                return bad(5, "ANORM must be non-negative");
            }
            let a = unpack(uplo, n as usize, ap.get_data());
            $con(uplo, n, &fa(&a, n as usize), n.max(1), ipiv, anorm, work)
        }

        /// Iterative refinement and error bounds for a packed system.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $rfs_name(
            uplo: Uplo,
            n: i32,
            nrhs: i32,
            ap: &FortranArray<Complex<$r>>,
            afp: &FortranArray<Complex<$r>>,
            ipiv: &FortranArray<i32>,
            b: &FortranArray<Complex<$r>>,
            ldb: i32,
            x: &mut FortranArray<Complex<$r>>,
            ldx: i32,
            ferr: &mut FortranArray<$r>,
            berr: &mut FortranArray<$r>,
            work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            chk_trs(n, nrhs, ldb, 8)?;
            if ldx < 1.max(n) {
                return bad(10, "LDX must be at least max(1, N)");
            }
            let nu = n as usize;
            let a = unpack(uplo, nu, ap.get_data());
            let af = unpack(uplo, nu, afp.get_data());
            $rfs(
                uplo,
                n,
                nrhs,
                &fa(&a, nu),
                n.max(1),
                &fa(&af, nu),
                n.max(1),
                ipiv,
                b,
                ldb,
                x,
                ldx,
                ferr,
                berr,
                work,
                rwork,
            )
        }

        /// Expert driver for a packed indefinite system.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $svx(
            fact: Fact,
            uplo: Uplo,
            n: i32,
            nrhs: i32,
            ap: &FortranArray<Complex<$r>>,
            afp: &mut FortranArray<Complex<$r>>,
            ipiv: &mut FortranArray<i32>,
            b: &FortranArray<Complex<$r>>,
            ldb: i32,
            x: &mut FortranArray<Complex<$r>>,
            ldx: i32,
            rcond: &mut $r,
            ferr: &mut FortranArray<$r>,
            berr: &mut FortranArray<$r>,
            work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let nofact = match fact {
                Fact::NotFactored => true,
                Fact::Factored => false,
                Fact::Equilibrate => return bad(1, "FACT must be Factored or NotFactored"),
            };
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if nrhs < 0 {
                return bad(4, "NRHS must be non-negative");
            } else if ldb < 1.max(n) {
                return bad(9, "LDB must be at least max(1, N)");
            } else if ldx < 1.max(n) {
                return bad(11, "LDX must be at least max(1, N)");
            }
            let nu = n as usize;
            if nofact {
                let m = nu * (nu + 1) / 2;
                afp.get_data_mut()[..m].copy_from_slice(&ap.get_data()[..m]);
                let info = sptrf_kernel::<Complex<$r>>(
                    $herm,
                    uplo,
                    nu,
                    afp.get_data_mut(),
                    ipiv.get_data_mut(),
                );
                if info > 0 {
                    *rcond = 0.0;
                    return Ok(info);
                }
            }
            let anorm = $lan(Norm::Inf, uplo, n, ap, rwork);
            *rcond = $con_name(uplo, n, afp, ipiv, anorm, work)?;
            $lacpy(None, n, nrhs, b, ldb, x, ldx);
            $trs(uplo, n, nrhs, afp, ipiv, x, ldx)?;
            $rfs_name(
                uplo, n, nrhs, ap, afp, ipiv, b, ldb, x, ldx, ferr, berr, work, rwork,
            )?;
            let mut info = 0;
            if *rcond < $lam(MachineParam::Eps) {
                info = n + 1;
            }
            Ok(info)
        }
    };
}

sp_real!(
    f32, ssptrf, ssptrs, ssptri, sspsv, sspcon, ssprfs, sspsvx, ssycon, ssyrfs, slansp, slacpy,
    slamch
);
sp_real!(
    f64, dsptrf, dsptrs, dsptri, dspsv, dspcon, dsprfs, dspsvx, dsycon, dsyrfs, dlansp, dlacpy,
    dlamch
);
sp_cplx!(
    f32, false, csptrf, csptrs, csptri, cspsv, cspcon, csprfs, cspsvx, csycon, csyrfs, clansp,
    clacpy, slamch
);
sp_cplx!(
    f64, false, zsptrf, zsptrs, zsptri, zspsv, zspcon, zsprfs, zspsvx, zsycon, zsyrfs, zlansp,
    zlacpy, dlamch
);
sp_cplx!(
    f32, true, chptrf, chptrs, chptri, chpsv, chpcon, chprfs, chpsvx, checon, cherfs, clanhp,
    clacpy, slamch
);
sp_cplx!(
    f64, true, zhptrf, zhptrs, zhptri, zhpsv, zhpcon, zhprfs, zhpsvx, zhecon, zherfs, zlanhp,
    zlacpy, dlamch
);
