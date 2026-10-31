//! Generalized symmetric-definite packed eigenproblem: `spgv`, `spgvd`, `spgvx`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Eigenvalues and optionally eigenvectors of `A·x = λ·B·x`, `A·B·x = λ·x`
//! or `B·A·x = λ·x` with `A` symmetric (Hermitian, `hpgv*`) and `B` positive
//! definite, both in packed storage: `pptrf`, `spgst`, then `spev`
//! (`spgv`), `spevd` (`spgvd`) or `spevx` (`spgvx`), and the
//! back-transformation of the eigenvectors with `tpsv`/`tpmv`.
//!
//! # Arguments
//! As in the reference; `bp` is overwritten by its Cholesky factor and `ap`
//! is destroyed. `spgvd` takes the usual workspaces and `spgvd_work_size`
//! gives the minima.
//!
//! # Errors
//! `itype` (1), `jobz` (2), `n` (4), `ldz` (9); `spgvd` also `work` (11),
//! `iwork` (13) (complex `work` (11), `rwork` (13), `iwork` (15)); `spgvx`
//! `range` (3), `n` (5), `vu` (9), `il` (10), `iu` (11), `ldz` (16).
//!
//! # Returns
//! `Ok(0)`; `Ok(i)`, `0 < i <= n`: convergence failures; `Ok(n + i)`: the
//! leading minor of order `i` of `B` is not positive definite.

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
use num_core::complex::Complex;

use crate::blas::tpmv::tpmv;
use crate::blas::tpsv::tpsv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vget;
use crate::options::{Diag, EigJob, EigRange, Trans, Uplo};
use crate::pptrf::{cpptrf, dpptrf, spptrf, zpptrf};
use crate::spev::{
    chpev, chpevd, chpevx, dspev, dspevd, dspevx, sspev, sspevd, sspevx, zhpev, zhpevd, zhpevx,
};
use crate::spgst::{chpgst, dspgst, sspgst, zhpgst};

type Fa<T> = FortranArray<T>;

/// Back-transformation of the first `neig` eigenvectors.
fn back_transform<T: Scalar + Number>(
    itype: i32,
    uplo: Uplo,
    herm: bool,
    n: i32,
    bp: &Fa<T>,
    z: &mut Fa<T>,
    ldz: i32,
    neig: i32,
) -> Result<()> {
    let upper = uplo == Uplo::Upper;
    let tt = if herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let (nu, ldzu) = (n as usize, ldz as usize);
    let trans = if itype == 1 || itype == 2 {
        if upper { Trans::NoTranspose } else { tt }
    } else if upper {
        tt
    } else {
        Trans::NoTranspose
    };
    for j in 0..neig.max(0) as usize {
        let mut x = vget(z.get_data(), j * ldzu, 1, nu);
        if itype == 1 || itype == 2 {
            tpsv(uplo, trans, Diag::NonUnit, n, bp, &mut x, 1)?;
        } else {
            tpmv(uplo, trans, Diag::NonUnit, n, bp, &mut x, 1)?;
        }
        z.get_data_mut()[j * ldzu..j * ldzu + nu].copy_from_slice(x.get_data());
    }
    Ok(())
}

fn head_checks(itype: i32, n: i32, ldz: i32, wantz: bool, npos: i32, zpos: i32) -> Result<()> {
    if !(1..=3).contains(&itype) {
        return Err(LapackError::invalid_argument(1, "ITYPE must be 1, 2 or 3"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(
            npos,
            "N must be non-negative",
        ));
    } else if ldz < 1 || (wantz && ldz < n) {
        return Err(LapackError::invalid_argument(zpos, "LDZ is too small"));
    }
    Ok(())
}

// ------------------------------------------------------------------ spgv ---

macro_rules! spgv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $herm:expr, $pptrf:ident, $pgst:ident, $pev:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32, jobz: EigJob, uplo: Uplo, n: i32, ap: &mut FortranArray<$t>,
            bp: &mut FortranArray<$t>, w: &mut FortranArray<$r>, z: &mut FortranArray<$t>, ldz: i32,
        ) -> Result<i32> {
            let wantz = jobz == EigJob::Vectors;
            head_checks(itype, n, ldz, wantz, 4, 9)?;
            if n == 0 {
                return Ok(0);
            }
            let info = $pptrf(uplo, n, bp)?;
            if info != 0 {
                return Ok(n + info);
            }
            $pgst(itype, uplo, n, ap, bp)?;
            let info = $pev(jobz, uplo, n, ap, w, z, ldz)?;
            if wantz {
                let neig = if info > 0 { info - 1 } else { n };
                back_transform(itype, uplo, $herm, n, bp, z, ldz, neig)?;
            }
            Ok(info)
        }
    };
}

spgv_wrapper!(
    /// Real Single Precision implementation of `spgv`
    sspgv,
    f32,
    f32,
    false,
    spptrf,
    sspgst,
    sspev
);
spgv_wrapper!(
    /// Real Double Precision implementation of `spgv`
    dspgv,
    f64,
    f64,
    false,
    dpptrf,
    dspgst,
    dspev
);
spgv_wrapper!(
    /// Complex Single Precision implementation of `hpgv`
    chpgv,
    Complex<f32>,
    f32,
    true,
    cpptrf,
    chpgst,
    chpev
);
spgv_wrapper!(
    /// Complex Double Precision implementation of `hpgv`
    zhpgv,
    Complex<f64>,
    f64,
    true,
    zpptrf,
    zhpgst,
    zhpev
);

// ----------------------------------------------------------------- spgvd ---

fn spgvd_sizes(jobz: EigJob, n: i32, complex: bool) -> (i32, i32, i32) {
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
        (1 + 6 * n + 2 * n * n, 0, 3 + 5 * n)
    } else {
        (2 * n, 0, 1)
    }
}

macro_rules! spgvd_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $pptrf:ident, $pgst:ident, $pevd:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32, jobz: EigJob, uplo: Uplo, n: i32, ap: &mut FortranArray<$t>,
            bp: &mut FortranArray<$t>, w: &mut FortranArray<$t>, z: &mut FortranArray<$t>, ldz: i32,
            work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let wantz = jobz == EigJob::Vectors;
            head_checks(itype, n, ldz, wantz, 4, 9)?;
            let (lwmin, _, liwmin) = spgvd_sizes(jobz, n, false);
            work.get_data_mut()[0] = lwmin as $t;
            iwork.get_data_mut()[0] = liwmin;
            if (work.get_data().len() as i32) < lwmin {
                return Err(LapackError::invalid_argument(11, "WORK is too short"));
            } else if (iwork.get_data().len() as i32) < liwmin {
                return Err(LapackError::invalid_argument(13, "IWORK is too short"));
            }
            if n == 0 {
                return Ok(0);
            }
            let info = $pptrf(uplo, n, bp)?;
            if info != 0 {
                return Ok(n + info);
            }
            $pgst(itype, uplo, n, ap, bp)?;
            let info = $pevd(jobz, uplo, n, ap, w, z, ldz, work, iwork)?;
            let lwmin = lwmin.max(work.get_data()[0] as i32);
            let liwmin = liwmin.max(iwork.get_data()[0]);
            if wantz {
                let neig = if info > 0 { info - 1 } else { n };
                back_transform(itype, uplo, false, n, bp, z, ldz, neig)?;
            }
            work.get_data_mut()[0] = lwmin as $t;
            iwork.get_data_mut()[0] = liwmin;
            Ok(info)
        }

        /// `(lwork, liwork)`: the minimum workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32) {
            let (lw, _, liw) = spgvd_sizes(jobz, n, false);
            (lw, liw)
        }
    };
}

spgvd_real!(
    /// Real Single Precision implementation of `spgvd`
    sspgvd,
    sspgvd_work_size,
    f32,
    spptrf,
    sspgst,
    sspevd
);
spgvd_real!(
    /// Real Double Precision implementation of `spgvd`
    dspgvd,
    dspgvd_work_size,
    f64,
    dpptrf,
    dspgst,
    dspevd
);

macro_rules! hpgvd_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $pptrf:ident, $pgst:ident, $pevd:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32, jobz: EigJob, uplo: Uplo, n: i32, ap: &mut FortranArray<$t>,
            bp: &mut FortranArray<$t>, w: &mut FortranArray<$r>, z: &mut FortranArray<$t>, ldz: i32,
            work: &mut FortranArray<$t>, rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let wantz = jobz == EigJob::Vectors;
            head_checks(itype, n, ldz, wantz, 4, 9)?;
            let (lwmin, lrwmin, liwmin) = spgvd_sizes(jobz, n, true);
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as $r);
            rwork.get_data_mut()[0] = lrwmin as $r;
            iwork.get_data_mut()[0] = liwmin;
            if (work.get_data().len() as i32) < lwmin {
                return Err(LapackError::invalid_argument(11, "WORK is too short"));
            } else if (rwork.get_data().len() as i32) < lrwmin {
                return Err(LapackError::invalid_argument(13, "RWORK is too short"));
            } else if (iwork.get_data().len() as i32) < liwmin {
                return Err(LapackError::invalid_argument(15, "IWORK is too short"));
            }
            if n == 0 {
                return Ok(0);
            }
            let info = $pptrf(uplo, n, bp)?;
            if info != 0 {
                return Ok(n + info);
            }
            $pgst(itype, uplo, n, ap, bp)?;
            let info = $pevd(jobz, uplo, n, ap, w, z, ldz, work, rwork, iwork)?;
            let lwmin = lwmin.max(work.get_data()[0].real_part() as i32);
            let lrwmin = lrwmin.max(rwork.get_data()[0] as i32);
            let liwmin = liwmin.max(iwork.get_data()[0]);
            if wantz {
                let neig = if info > 0 { info - 1 } else { n };
                back_transform(itype, uplo, true, n, bp, z, ldz, neig)?;
            }
            work.get_data_mut()[0] = <$t as Scalar>::from_real(lwmin as $r);
            rwork.get_data_mut()[0] = lrwmin as $r;
            iwork.get_data_mut()[0] = liwmin;
            Ok(info)
        }

        /// `(lwork, lrwork, liwork)`: the minimum workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32, i32) {
            spgvd_sizes(jobz, n, true)
        }
    };
}

hpgvd_wrapper!(
    /// Complex Single Precision implementation of `hpgvd`
    chpgvd,
    chpgvd_work_size,
    Complex<f32>,
    f32,
    cpptrf,
    chpgst,
    chpevd
);
hpgvd_wrapper!(
    /// Complex Double Precision implementation of `hpgvd`
    zhpgvd,
    zhpgvd_work_size,
    Complex<f64>,
    f64,
    zpptrf,
    zhpgst,
    zhpevd
);

// ----------------------------------------------------------------- spgvx ---

macro_rules! spgvx_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $herm:expr, $sets_m:expr, $pptrf:ident, $pgst:ident,
     $pevx:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32, jobz: EigJob, range: EigRange, uplo: Uplo, n: i32,
            ap: &mut FortranArray<$t>, bp: &mut FortranArray<$t>, vl: $r, vu: $r, il: i32,
            iu: i32, abstol: $r, m: &mut i32, w: &mut FortranArray<$r>, z: &mut FortranArray<$t>,
            ldz: i32, ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let wantz = jobz == EigJob::Vectors;
            if !(1..=3).contains(&itype) {
                return Err(LapackError::invalid_argument(1, "ITYPE must be 1, 2 or 3"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(5, "N must be non-negative"));
            }
            if range == EigRange::Value {
                if n > 0 && vu <= vl {
                    return Err(LapackError::invalid_argument(9, "VU must exceed VL"));
                }
            } else if range == EigRange::Index {
                if il < 1 {
                    return Err(LapackError::invalid_argument(10, "IL must be at least 1"));
                } else if iu < n.min(il) || iu > n {
                    return Err(LapackError::invalid_argument(11, "IU must be in min(N, IL)..=N"));
                }
            }
            if ldz < 1 || (wantz && ldz < n) {
                return Err(LapackError::invalid_argument(16, "LDZ is too small"));
            }
            if $sets_m {
                *m = 0;
            }
            if n == 0 {
                return Ok(0);
            }
            let info = $pptrf(uplo, n, bp)?;
            if info != 0 {
                return Ok(n + info);
            }
            $pgst(itype, uplo, n, ap, bp)?;
            let info = $pevx(jobz, range, uplo, n, ap, vl, vu, il, iu, abstol, m, w, z, ldz, ifail)?;
            if wantz {
                if info > 0 {
                    *m = info - 1;
                }
                back_transform(itype, uplo, $herm, n, bp, z, ldz, *m)?;
            }
            Ok(info)
        }
    };
}

spgvx_wrapper!(
    /// Real Single Precision implementation of `spgvx`
    sspgvx,
    f32,
    f32,
    false,
    true,
    spptrf,
    sspgst,
    sspevx
);
spgvx_wrapper!(
    /// Real Double Precision implementation of `spgvx`
    dspgvx,
    f64,
    f64,
    false,
    true,
    dpptrf,
    dspgst,
    dspevx
);
spgvx_wrapper!(
    /// Complex Single Precision implementation of `hpgvx`
    chpgvx,
    Complex<f32>,
    f32,
    true,
    false,
    cpptrf,
    chpgst,
    chpevx
);
spgvx_wrapper!(
    /// Complex Double Precision implementation of `hpgvx`
    zhpgvx,
    Complex<f64>,
    f64,
    true,
    false,
    zpptrf,
    zhpgst,
    zhpevx
);
