//! Eigenproblem of a symmetric tridiagonal matrix: `stev`, `stevd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Eigenvalues and optionally eigenvectors of a real symmetric tridiagonal
//! matrix `T`: `stev` by QL/QR iteration, `stevd` by divide and conquer.
//!
//! # Arguments
//! - `jobz`, `n`, `d`, `e`: The matrix; `d` returns the eigenvalues in
//!   ascending order and `e` is destroyed.
//! - `z`, `ldz`: `[out]` the eigenvectors when requested.
//! - `work`, `iwork` (`stevd` only): `work(1)` and `iwork(1)` return the
//!   optimal lengths; `stevd_work_size` gives them.
//!
//! # Errors
//! `jobz` (1), `n` (2), `ldz` (6); `stevd` also `work` (8) and `iwork` (10).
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
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::options::{Compz, EigJob, Norm};
use crate::stedc::{dstedc, sstedc};
use crate::steqr::{dsteqr, ssteqr};
use crate::sterf::{dsterf, ssterf};

type Fa<T> = FortranArray<T>;

/// Scaling factor when the matrix norm is out of range.
fn tnorm_scaling<R: RealScalar>(safmin: R, eps: R, tnrm: R) -> Option<R> {
    let one = R::one();
    let smlnum = safmin / eps;
    let bignum = one / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt();
    if tnrm > R::zero() && tnrm < rmin {
        Some(rmin / tnrm)
    } else if tnrm > rmax {
        Some(rmax / tnrm)
    } else {
        None
    }
}

fn scale_de<R: RealScalar + Number>(n: usize, d: &mut Fa<R>, e: &mut Fa<R>, sigma: R) {
    for v in &mut d.get_data_mut()[..n] {
        *v = *v * sigma;
    }
    for v in &mut e.get_data_mut()[..n - 1] {
        *v = *v * sigma;
    }
}

macro_rules! stev_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lanst:ident, $steqr:ident, $sterf:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, n: i32, d: &mut FortranArray<$t>, e: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>, ldz: i32,
        ) -> Result<i32> {
            let wantz = jobz == EigJob::Vectors;
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if ldz < 1 || (wantz && ldz < n) {
                return Err(LapackError::invalid_argument(6, "LDZ is too small"));
            }
            if n == 0 {
                return Ok(0);
            }
            if n == 1 {
                if wantz {
                    z.get_data_mut()[0] = 1.0;
                }
                return Ok(0);
            }
            let nu = n as usize;
            let tnrm = $lanst(Norm::Max, n, d, e);
            let sigma = tnorm_scaling($lamch(MachineParam::SafeMin), $lamch(MachineParam::Precision), tnrm);
            if let Some(s) = sigma {
                scale_de(nu, d, e, s);
            }
            let info = if wantz {
                let mut wk = vector(&vec![0.0 as $t; (2 * nu).saturating_sub(2).max(1)]);
                $steqr(Compz::Identity, n, d, e, z, ldz, &mut wk)?
            } else {
                $sterf(n, d, e)?
            };
            if let Some(s) = sigma {
                let imax = if info == 0 { n } else { info - 1 };
                let alpha = 1.0 / s;
                for v in &mut d.get_data_mut()[..imax.max(0) as usize] {
                    *v = alpha * *v;
                }
            }
            Ok(info)
        }
    };
}

stev_wrapper!(
    /// Real Single Precision implementation of `stev`
    sstev,
    f32,
    slamch,
    slanst,
    ssteqr,
    ssterf
);
stev_wrapper!(
    /// Real Double Precision implementation of `stev`
    dstev,
    f64,
    dlamch,
    dlanst,
    dsteqr,
    dsterf
);

fn stevd_sizes(jobz: EigJob, n: i32) -> (i32, i32) {
    if n > 1 && jobz == EigJob::Vectors {
        (1 + 4 * n + n * n, 3 + 5 * n)
    } else {
        (1, 1)
    }
}

macro_rules! stevd_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $lamch:ident, $lanst:ident, $stedc:ident,
     $sterf:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob, n: i32, d: &mut FortranArray<$t>, e: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>, ldz: i32, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let wantz = jobz == EigJob::Vectors;
            let (lwmin, liwmin) = stevd_sizes(jobz, n);
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if ldz < 1 || (wantz && ldz < n) {
                return Err(LapackError::invalid_argument(6, "LDZ is too small"));
            }
            work.get_data_mut()[0] = lwmin as $t;
            iwork.get_data_mut()[0] = liwmin;
            if (work.get_data().len() as i32) < lwmin {
                return Err(LapackError::invalid_argument(8, "WORK is too short"));
            } else if (iwork.get_data().len() as i32) < liwmin {
                return Err(LapackError::invalid_argument(10, "IWORK is too short"));
            }
            if n == 0 {
                return Ok(0);
            }
            if n == 1 {
                if wantz {
                    z.get_data_mut()[0] = 1.0;
                }
                return Ok(0);
            }
            let nu = n as usize;
            let tnrm = $lanst(Norm::Max, n, d, e);
            let sigma = tnorm_scaling($lamch(MachineParam::SafeMin), $lamch(MachineParam::Precision), tnrm);
            if let Some(s) = sigma {
                scale_de(nu, d, e, s);
            }
            let info = if wantz {
                $stedc(Compz::Identity, n, d, e, z, ldz, work, iwork)?
            } else {
                $sterf(n, d, e)?
            };
            if let Some(s) = sigma {
                let alpha = 1.0 / s;
                for v in &mut d.get_data_mut()[..nu] {
                    *v = alpha * *v;
                }
            }
            work.get_data_mut()[0] = lwmin as $t;
            iwork.get_data_mut()[0] = liwmin;
            Ok(info)
        }

        /// `(lwork, liwork)`: the minimum (and optimal) workspace lengths.
        #[must_use]
        pub fn $size(jobz: EigJob, n: i32) -> (i32, i32) {
            stevd_sizes(jobz, n)
        }
    };
}

stevd_wrapper!(
    /// Real Single Precision implementation of `stevd`
    sstevd,
    sstevd_work_size,
    f32,
    slamch,
    slanst,
    sstedc,
    ssterf
);
stevd_wrapper!(
    /// Real Double Precision implementation of `stevd`
    dstevd,
    dstevd_work_size,
    f64,
    dlamch,
    dlanst,
    dstedc,
    dsterf
);
