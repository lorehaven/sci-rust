//! Computes the singular value decomposition (SVD) of a general matrix using
//! a divide-and-conquer method.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gesdd` computes the singular value decomposition of an `m` by `n` matrix
//! `A`, optionally computing the left and right singular vectors:
//!
//! ```text
//! A = U * SIGMA * Vᴴ
//! ```
//!
//! where `SIGMA` is an `m` by `n` matrix which is zero except for its
//! `min(m, n)` diagonal elements, `U` is an `m` by `m` orthogonal (unitary)
//! matrix, and `V` is an `n` by `n` orthogonal (unitary) matrix. The singular
//! values are real, non-negative, and returned in descending order. The
//! routine returns `Vᴴ`, not `V`.
//!
//! It differs from [`crate::gesvd`] by using divide and conquer
//! ([`crate::bdsdc`]) for the bidiagonal SVD, which is much faster for large
//! matrices when singular vectors are wanted.
//!
//! The real forms are `sgesdd`/`dgesdd`; the complex forms `cgesdd`/`zgesdd`
//! additionally take a real workspace `rwork`.
//!
//! # Arguments
//! - `jobz`: [`SvdJob::All`] returns all `m` columns of `U` and all `n` rows
//!   of `Vᴴ`; [`SvdJob::Leading`] the first `min(m, n)` of each;
//!   [`SvdJob::Overwrite`] returns the first `min(m, n)` columns of `U` in
//!   `a` and the rows of `Vᴴ` in `vt` when `m >= n` (or the reverse when
//!   `m < n`); [`SvdJob::NoVectors`] computes only the singular values.
//! - `m`, `n`: The dimensions of `A`.
//! - `a`: `[in,out]` - the `m` by `n` matrix; destroyed on exit (except for
//!   the vectors returned there by [`SvdJob::Overwrite`]).
//! - `lda`: Leading dimension of `A`, `>= max(1, m)`.
//! - `s`: The singular values in descending order, dimension `min(m, n)`.
//! - `u`, `ldu`: `m` by `m` ([`SvdJob::All`], or [`SvdJob::Overwrite`] with
//!   `m < n`) or `m` by `min(m, n)` ([`SvdJob::Leading`]); `ldu >= 1`, and
//!   `>= m` if `U` is returned.
//! - `vt`, `ldvt`: `n` by `n` ([`SvdJob::All`]) or `min(m, n)` by `n`
//!   ([`SvdJob::Leading`], or [`SvdJob::Overwrite`] with `m >= n`).
//! - `work`: Workspace; its *length* plays the reference's `LWORK`, which
//!   steers the algorithm path and block size. On exit `work(1)` holds the
//!   optimal length (see [`dgesdd_work_size`] and friends).
//! - `rwork` (complex only): Real workspace, see the reference for sizes
//!   (`5 * min(m, n)` with [`SvdJob::NoVectors`]).
//! - `iwork`: Integer workspace of at least `8 * min(m, n)` entries.
//!
//! # Errors
//! Validates `m` (2), `n` (3), `lda` (5), `ldu` (8), `ldvt` (10), the length
//! of `work` against the reference's minimum (11), and `iwork` (12; 13 for
//! the complex forms). A matrix containing a NaN is rejected as argument 4.
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `i > 0` means the divide-and-conquer
//! bidiagonal SVD failed to converge: the updating process failed.
//!
//! # Note
//! As for [`crate::gesvd`], the branch structure is generated from the
//! reference source (`tools/gen_gesdd.py`) on top of the run-time layer that
//! maps the reference's sub-array calls onto this crate's whole-array
//! routines, keeping the result bit-identical. The contents of `work` other
//! than `work(1)`, and of `rwork`/`iwork`, are scratch and are not
//! reproduced.

#![allow(
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::redundant_pub_crate
)]

mod complex_gen;
mod real_gen;
pub(crate) mod runtime;

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::gesvd::runtime::{Buf, CplxCtx, Fns, RealCtx, SvdCtx, at};
use crate::gesvd::scale_region;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{MatrixType, Norm, Side, SvdJob, Trans, Vect};
use crate::roundup_lwork::{droundup_lwork, sroundup_lwork};
use runtime::{BdsdcFn, CplxDd, CxFns, RealDd};

/// What the generated code needs to know about the call.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Jobs {
    pub wntqa: bool,
    pub wntqs: bool,
    pub wntqas: bool,
    pub wntqo: bool,
    pub wntqn: bool,
    pub m: i32,
    pub n: i32,
    pub minmn: i32,
    pub lda: i32,
    pub ldu: i32,
    pub ldvt: i32,
    pub lwork: i32,
    /// Single precision: the reference computes its thresholds in `REAL`.
    pub single: bool,
}

impl Jobs {
    #[allow(clippy::too_many_arguments)]
    fn new(
        jobz: SvdJob,
        m: i32,
        n: i32,
        lda: i32,
        ldu: i32,
        ldvt: i32,
        lwork: i32,
        single: bool,
    ) -> Self {
        let (wntqa, wntqs) = (jobz == SvdJob::All, jobz == SvdJob::Leading);
        Self {
            wntqa,
            wntqs,
            wntqas: wntqa || wntqs,
            wntqo: jobz == SvdJob::Overwrite,
            wntqn: jobz == SvdJob::NoVectors,
            m,
            n,
            minmn: m.min(n),
            lda,
            ldu,
            ldvt,
            lwork,
            single,
        }
    }

    /// `INT( MINMN * num / den )` evaluated in the working precision.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub(crate) fn mnthr(&self, num: f64, den: f64) -> i32 {
        if self.single {
            ((self.minmn as f32 * num as f32) / den as f32) as i32
        } else {
            ((f64::from(self.minmn) * num) / den) as i32
        }
    }
}

/// The work-space query routines of the building blocks (the reference calls
/// them with `LWORK = -1`).
pub(crate) struct WsFns {
    pub geqrf: fn(i32, i32) -> i32,
    pub gelqf: fn(i32, i32) -> i32,
    pub orgqr: fn(i32, i32, i32) -> i32,
    pub orglq: fn(i32, i32, i32) -> i32,
    pub gebrd: fn(i32, i32) -> i32,
    pub orgbr: fn(Vect, i32, i32, i32) -> i32,
    pub ormbr: fn(Vect, Side, Trans, i32, i32) -> i32,
}

/// The reference's `MINWRK`, `MAXWRK` and the thresholds derived with them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ws {
    pub minwrk: i32,
    pub maxwrk: i32,
    pub mnthr: i32,
    pub mnthr1: i32,
    pub mnthr2: i32,
    pub bdspac: i32,
    pub wrkbl: i32,
}

/// Argument checks in the reference's order; the first failing position
/// (our signature's numbering).
fn check_args(jobz: SvdJob, m: i32, n: i32, lda: i32, ldu: i32, ldvt: i32) -> Result<()> {
    let j = Jobs::new(jobz, m, n, lda, ldu, ldvt, 0, false);
    if m < 0 {
        return Err(LapackError::invalid_argument(2, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, M)",
        ));
    }
    if ldu < 1 || (j.wntqas && ldu < m) || (j.wntqo && m < n && ldu < m) {
        return Err(LapackError::invalid_argument(8, "LDU too small"));
    }
    if ldvt < 1
        || (j.wntqa && ldvt < n)
        || (j.wntqs && ldvt < j.minmn)
        || (j.wntqo && m >= n && ldvt < n)
    {
        return Err(LapackError::invalid_argument(10, "LDVT too small"));
    }
    Ok(())
}

/// Length of `RWORK` the complex reference documents.
fn rwork_len(j: &Jobs) -> usize {
    let (mn, mx) = (i64::from(j.minmn), i64::from(j.m.max(j.n)));
    let need = if j.wntqn {
        5 * mn
    } else {
        (5 * mn * mn + 5 * mn).max(2 * mx * mn + 2 * mn * mn + mn)
    };
    usize::try_from(need.max(1)).unwrap_or(1)
}

const SHORT_WORK: &str = "WORK is shorter than the minimum workspace";

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn gesdd_real<R: RealScalar>(
    jobz: SvdJob,
    m: i32,
    n: i32,
    a: &mut FortranArray<R>,
    lda: i32,
    s: &mut FortranArray<R>,
    u: &mut FortranArray<R>,
    ldu: i32,
    vt: &mut FortranArray<R>,
    ldvt: i32,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    fns: Fns<R, R>,
    bd: BdsdcFn<R>,
    wsf: &WsFns,
    single: bool,
    eps: R,
    safmin: R,
    roundup: fn(i32) -> R,
    lange: fn(Norm, i32, i32, &FortranArray<R>, i32, &mut FortranArray<R>) -> R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<R>, i32) -> Result<()>,
) -> Result<i32> {
    check_args(jobz, m, n, lda, ldu, ldvt)?;
    let lwork = i32::try_from(work.get_data().len()).unwrap_or(i32::MAX);
    let j = Jobs::new(jobz, m, n, lda, ldu, ldvt, lwork, single);
    let ws = real_gen::workspace(&j, wsf);
    if lwork >= 1 {
        work.get_data_mut()[0] = roundup(ws.maxwrk);
    }
    if lwork < ws.minwrk {
        return Err(LapackError::invalid_argument(11, SHORT_WORK));
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    if i64::try_from(iwork.get_data().len()).unwrap_or(i64::MAX) < 8 * i64::from(j.minmn) {
        return Err(LapackError::invalid_argument(
            12,
            "IWORK needs 8 * min(M, N) entries",
        ));
    }

    // Scale A if max element outside range [SMLNUM, BIGNUM].
    let smlnum = safmin.sqrt() / eps;
    let bignum = R::one() / smlnum;
    let zero = R::zero();
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = lange(Norm::Max, m, n, a, lda, &mut dum);
    if anrm.is_nan() {
        return Err(LapackError::invalid_argument(4, "A contains a NaN"));
    }
    let mut iscl = false;
    if anrm > zero && anrm < smlnum {
        iscl = true;
        lascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
    } else if anrm > bignum {
        iscl = true;
        lascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
    }

    let mut ctx = RealDd {
        base: RealCtx {
            a: a.get_data_mut(),
            u: u.get_data_mut(),
            vt: vt.get_data_mut(),
            w: work.get_data_mut(),
            s: s.get_data_mut(),
            fns,
        },
        iw: iwork,
        bd,
    };
    let (info, _ie) = real_gen::paths(&mut ctx, &j, &ws, R::zero(), R::one())?;

    let minmn = j.minmn;
    if iscl {
        if anrm > bignum {
            scale_region(ctx.rb(Buf::S), 0, minmn, minmn, bignum, anrm, lascl)?;
        }
        if anrm < smlnum {
            scale_region(ctx.rb(Buf::S), 0, minmn, minmn, smlnum, anrm, lascl)?;
        }
    }
    ctx.tb(Buf::W)[0] = roundup(ws.maxwrk);
    Ok(info)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn gesdd_complex<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobz: SvdJob,
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    s: &mut FortranArray<R>,
    u: &mut FortranArray<T>,
    ldu: i32,
    vt: &mut FortranArray<T>,
    ldvt: i32,
    work: &mut FortranArray<T>,
    rwork: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    fns: Fns<T, R>,
    bd: BdsdcFn<R>,
    cx: CxFns<T, R>,
    wsf: &WsFns,
    single: bool,
    eps: R,
    safmin: R,
    roundup: fn(i32) -> R,
    lange: fn(Norm, i32, i32, &FortranArray<T>, i32, &mut FortranArray<R>) -> R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<T>, i32) -> Result<()>,
    lascl_r: fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<R>, i32) -> Result<()>,
) -> Result<i32> {
    check_args(jobz, m, n, lda, ldu, ldvt)?;
    let lwork = i32::try_from(work.get_data().len()).unwrap_or(i32::MAX);
    let j = Jobs::new(jobz, m, n, lda, ldu, ldvt, lwork, single);
    let ws = complex_gen::workspace(&j, wsf);
    if lwork >= 1 {
        work.get_data_mut()[0] = T::from_real(roundup(ws.maxwrk));
    }
    if lwork < ws.minwrk {
        return Err(LapackError::invalid_argument(11, SHORT_WORK));
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    if i64::try_from(iwork.get_data().len()).unwrap_or(i64::MAX) < 8 * i64::from(j.minmn) {
        return Err(LapackError::invalid_argument(
            13,
            "IWORK needs 8 * min(M, N) entries",
        ));
    }

    let smlnum = safmin.sqrt() / eps;
    let bignum = R::one() / smlnum;
    let zero = R::zero();
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = lange(Norm::Max, m, n, a, lda, &mut dum);
    if anrm.is_nan() {
        return Err(LapackError::invalid_argument(4, "A contains a NaN"));
    }
    let mut iscl = false;
    if anrm > zero && anrm < smlnum {
        iscl = true;
        lascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
    } else if anrm > bignum {
        iscl = true;
        lascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
    }

    // The reference documents the size of RWORK per path; an undersized
    // buffer is grown here rather than indexed out of bounds.
    let user_len = rwork.get_data().len();
    let mut rw_buf = rwork.get_data().to_vec();
    if rw_buf.len() < rwork_len(&j) {
        rw_buf.resize(rwork_len(&j), zero);
    }
    let mut ctx = CplxDd {
        base: CplxCtx {
            a: a.get_data_mut(),
            u: u.get_data_mut(),
            vt: vt.get_data_mut(),
            w: work.get_data_mut(),
            s: s.get_data_mut(),
            rw: &mut rw_buf,
            fns,
        },
        iw: iwork,
        bd,
        cx,
    };
    let (info, ie) = complex_gen::paths(&mut ctx, &j, &ws, T::zero(), T::one())?;

    let minmn = j.minmn;
    if iscl {
        let e_off = at(ie);
        if anrm > bignum {
            scale_region(ctx.rb(Buf::S), 0, minmn, minmn, bignum, anrm, lascl_r)?;
            if info != 0 {
                scale_region(
                    ctx.rb(Buf::Rw),
                    e_off,
                    minmn - 1,
                    minmn,
                    bignum,
                    anrm,
                    lascl_r,
                )?;
            }
        }
        if anrm < smlnum {
            scale_region(ctx.rb(Buf::S), 0, minmn, minmn, smlnum, anrm, lascl_r)?;
            if info != 0 {
                scale_region(
                    ctx.rb(Buf::Rw),
                    e_off,
                    minmn - 1,
                    minmn,
                    smlnum,
                    anrm,
                    lascl_r,
                )?;
            }
        }
    }
    ctx.tb(Buf::W)[0] = T::from_real(roundup(ws.maxwrk));
    rwork.get_data_mut().copy_from_slice(&rw_buf[..user_len]);
    Ok(info)
}

// ------------------------------------------------------------ public API ---

macro_rules! ws_fns {
    ($geqrf:ident, $gelqf:ident, $orgqr:ident, $orglq:ident, $gebrd:ident, $orgbr:ident,
     $ormbr:ident) => {
        WsFns {
            geqrf: crate::geqrf::$geqrf,
            gelqf: crate::gelqf::$gelqf,
            orgqr: crate::orgqr::$orgqr,
            orglq: crate::orglq::$orglq,
            gebrd: crate::gebrd::$gebrd,
            orgbr: crate::orgbr::$orgbr,
            ormbr: crate::ormbr::$ormbr,
        }
    };
}

macro_rules! real_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $single:expr, $lam:ident, $ru:ident,
     $geqrf:ident, $gelqf:ident, $orgqr:ident, $orglq:ident, $gebrd:ident, $orgbr:ident,
     $ormbr:ident, $bdsqr_unused:ident, $lacpy:ident, $laset:ident, $gemm:ident, $lange:ident,
     $lascl:ident, $bdsdc:ident, $geqrf_ws:ident, $gelqf_ws:ident, $orgqr_ws:ident,
     $orglq_ws:ident, $gebrd_ws:ident, $orgbr_ws:ident, $ormbr_ws:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: SvdJob,
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            s: &mut FortranArray<$t>,
            u: &mut FortranArray<$t>,
            ldu: i32,
            vt: &mut FortranArray<$t>,
            ldvt: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let fns = Fns {
                geqrf: crate::geqrf::$geqrf,
                gelqf: crate::gelqf::$gelqf,
                orgqr: crate::orgqr::$orgqr,
                orglq: crate::orglq::$orglq,
                gebrd: crate::gebrd::$gebrd,
                orgbr: crate::orgbr::$orgbr,
                ormbr: crate::ormbr::$ormbr,
                bdsqr: crate::bdsqr::$bdsqr_unused,
                lacpy: crate::lacpy::$lacpy,
                laset: crate::laset::$laset,
                gemm: crate::blas::gemm::$gemm,
            };
            gesdd_real(
                jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, iwork, fns, crate::bdsdc::$bdsdc,
                &ws_fns!($geqrf_ws, $gelqf_ws, $orgqr_ws, $orglq_ws, $gebrd_ws, $orgbr_ws, $ormbr_ws),
                $single, $lam(MachineParam::Precision), $lam(MachineParam::SafeMin), $ru,
                $lange, $lascl,
            )
        }

        /// The workspace length (`LWORK`) this routine performs best with for
        /// the given job and shape: the reference's optimal `WORK( 1 )`.
        #[must_use]
        pub fn $size(jobz: SvdJob, m: i32, n: i32) -> i32 {
            let j = Jobs::new(jobz, m, n, m.max(1), 1, 1, 0, $single);
            real_gen::workspace(
                &j,
                &ws_fns!($geqrf_ws, $gelqf_ws, $orgqr_ws, $orglq_ws, $gebrd_ws, $orgbr_ws, $ormbr_ws),
            )
            .maxwrk
        }
    };
}

macro_rules! complex_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $single:expr, $lam:ident, $ru:ident,
     $geqrf:ident, $gelqf:ident, $orgqr:ident, $orglq:ident, $gebrd:ident, $orgbr:ident,
     $ormbr:ident, $bdsqr:ident, $lacpy:ident, $laset:ident, $gemm:ident, $lange:ident,
     $lascl:ident, $lascl_r:ident, $bdsdc:ident, $lacp2:ident, $lacrm:ident, $larcm:ident,
     $geqrf_ws:ident, $gelqf_ws:ident, $orgqr_ws:ident, $orglq_ws:ident, $gebrd_ws:ident,
     $orgbr_ws:ident, $ormbr_ws:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: SvdJob,
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            s: &mut FortranArray<$r>,
            u: &mut FortranArray<$t>,
            ldu: i32,
            vt: &mut FortranArray<$t>,
            ldvt: i32,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let fns = Fns {
                geqrf: crate::geqrf::$geqrf,
                gelqf: crate::gelqf::$gelqf,
                orgqr: crate::orgqr::$orgqr,
                orglq: crate::orglq::$orglq,
                gebrd: crate::gebrd::$gebrd,
                orgbr: crate::orgbr::$orgbr,
                ormbr: crate::ormbr::$ormbr,
                bdsqr: crate::bdsqr::$bdsqr,
                lacpy: crate::lacpy::$lacpy,
                laset: crate::laset::$laset,
                gemm: crate::blas::gemm::$gemm,
            };
            let cx = CxFns {
                lacp2: crate::lacp2::$lacp2,
                lacrm: crate::lacrm::$lacrm,
                larcm: crate::larcm::$larcm,
            };
            gesdd_complex(
                jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, rwork, iwork, fns,
                crate::bdsdc::$bdsdc, cx,
                &ws_fns!($geqrf_ws, $gelqf_ws, $orgqr_ws, $orglq_ws, $gebrd_ws, $orgbr_ws, $ormbr_ws),
                $single, $lam(MachineParam::Precision), $lam(MachineParam::SafeMin), $ru,
                $lange, $lascl, $lascl_r,
            )
        }

        /// The workspace length (`LWORK`) this routine performs best with for
        /// the given job and shape: the reference's optimal `WORK( 1 )`.
        #[must_use]
        pub fn $size(jobz: SvdJob, m: i32, n: i32) -> i32 {
            let j = Jobs::new(jobz, m, n, m.max(1), 1, 1, 0, $single);
            complex_gen::workspace(
                &j,
                &ws_fns!($geqrf_ws, $gelqf_ws, $orgqr_ws, $orglq_ws, $gebrd_ws, $orgbr_ws, $ormbr_ws),
            )
            .maxwrk
        }
    };
}

real_api!(
    /// Real Single Precision implementation of `gesdd`
    sgesdd,
    sgesdd_work_size,
    f32,
    true,
    slamch,
    sroundup_lwork,
    sgeqrf,
    sgelqf,
    sorgqr,
    sorglq,
    sgebrd,
    sorgbr,
    sormbr,
    sbdsqr,
    slacpy,
    slaset,
    sgemm,
    slange,
    slascl,
    sbdsdc,
    sgeqrf_work_size,
    sgelqf_work_size,
    sorgqr_work_size,
    sorglq_work_size,
    sgebrd_work_size,
    sorgbr_work_size,
    sormbr_work_size
);
real_api!(
    /// Real Double Precision implementation of `gesdd`
    dgesdd,
    dgesdd_work_size,
    f64,
    false,
    dlamch,
    droundup_lwork,
    dgeqrf,
    dgelqf,
    dorgqr,
    dorglq,
    dgebrd,
    dorgbr,
    dormbr,
    dbdsqr,
    dlacpy,
    dlaset,
    dgemm,
    dlange,
    dlascl,
    dbdsdc,
    dgeqrf_work_size,
    dgelqf_work_size,
    dorgqr_work_size,
    dorglq_work_size,
    dgebrd_work_size,
    dorgbr_work_size,
    dormbr_work_size
);
complex_api!(
    /// Complex Single Precision implementation of `gesdd`
    cgesdd,
    cgesdd_work_size,
    num_core::complex::Complex<f32>,
    f32,
    true,
    slamch,
    sroundup_lwork,
    cgeqrf,
    cgelqf,
    cungqr,
    cunglq,
    cgebrd,
    cungbr,
    cunmbr,
    cbdsqr,
    clacpy,
    claset,
    cgemm,
    clange,
    clascl,
    slascl,
    sbdsdc,
    clacp2,
    clacrm,
    clarcm,
    cgeqrf_work_size,
    cgelqf_work_size,
    cungqr_work_size,
    cunglq_work_size,
    cgebrd_work_size,
    cungbr_work_size,
    cunmbr_work_size
);
complex_api!(
    /// Complex Double Precision implementation of `gesdd`
    zgesdd,
    zgesdd_work_size,
    num_core::complex::Complex<f64>,
    f64,
    false,
    dlamch,
    droundup_lwork,
    zgeqrf,
    zgelqf,
    zungqr,
    zunglq,
    zgebrd,
    zungbr,
    zunmbr,
    zbdsqr,
    zlacpy,
    zlaset,
    zgemm,
    zlange,
    zlascl,
    dlascl,
    dbdsdc,
    zlacp2,
    zlacrm,
    zlarcm,
    zgeqrf_work_size,
    zgelqf_work_size,
    zungqr_work_size,
    zunglq_work_size,
    zgebrd_work_size,
    zungbr_work_size,
    zunmbr_work_size
);
