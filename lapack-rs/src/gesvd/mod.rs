//! Computes the singular value decomposition (SVD) of a general matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gesvd` computes the singular value decomposition of an `m` by `n` matrix
//! `A`, optionally computing the left and/or right singular vectors:
//!
//! ```text
//! A = U * SIGMA * Vᴴ
//! ```
//!
//! where `SIGMA` is an `m` by `n` matrix which is zero except for its
//! `min(m, n)` diagonal elements, `U` is an `m` by `m` orthogonal (unitary)
//! matrix, and `V` is an `n` by `n` orthogonal (unitary) matrix. The diagonal
//! elements of `SIGMA` are the singular values of `A`; they are real and
//! non-negative, and are returned in descending order. The first `min(m, n)`
//! columns of `U` and `V` are the left and right singular vectors of `A`.
//!
//! Note that the routine returns `Vᴴ`, not `V`.
//!
//! The real forms are `sgesvd`/`dgesvd`; the complex forms `cgesvd`/`zgesvd`
//! additionally take a real workspace `rwork`.
//!
//! # Arguments
//! - `jobu`: What to do with `U`: [`SvdJob::All`] returns all `m` columns in
//!   `u`; [`SvdJob::Leading`] the first `min(m, n)` columns in `u`;
//!   [`SvdJob::Overwrite`] overwrites `a` with them; [`SvdJob::NoVectors`]
//!   computes none.
//! - `jobvt`: The same for `Vᴴ` (rows instead of columns).
//!   [`SvdJob::Overwrite`] for both is not allowed.
//! - `m`, `n`: The dimensions of `A`.
//! - `a`: `[in,out]` - the `m` by `n` matrix. Destroyed on exit unless it
//!   receives `U` or `Vᴴ` through [`SvdJob::Overwrite`].
//! - `lda`: Leading dimension of `A`, `>= max(1, m)`.
//! - `s`: The singular values in descending order, dimension `min(m, n)`.
//! - `u`: `m` by `m` ([`SvdJob::All`]) or `m` by `min(m, n)`
//!   ([`SvdJob::Leading`]) left singular vectors.
//! - `ldu`: Leading dimension of `U`: `>= 1`, and `>= m` if `U` is returned.
//! - `vt`: `n` by `n` ([`SvdJob::All`]) or `min(m, n)` by `n`
//!   ([`SvdJob::Leading`]) `Vᴴ`.
//! - `ldvt`: Leading dimension of `Vᴴ`: `>= 1`, `>= n` for
//!   [`SvdJob::All`], `>= min(m, n)` for [`SvdJob::Leading`].
//! - `work`: Workspace; its *length* plays the reference's `LWORK`, which
//!   steers the choice of algorithm path and block size. On exit
//!   `work(1)` holds the optimal length (see
//!   [`dgesvd_work_size`] and friends) and, if the result is positive,
//!   `work(2..min(m, n))` the unconverged superdiagonal elements.
//! - `rwork` (complex only): Real workspace, dimension `5 * min(m, n)`.
//!
//! # Errors
//! Validates `jobvt` against `jobu` (2), `m` (3), `n` (4), `lda` (6), `ldu`
//! (9), `ldvt` (11), and the length of `work` (12) against the reference's
//! minimum.
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `i > 0` means [`crate::bdsqr`] did not
//! converge: `i` superdiagonals of an intermediate bidiagonal form did not
//! converge to zero.
//!
//! # Note
//! The reference chooses among ~17 algorithm paths (QR/LQ first when one
//! dimension is much larger, or direct bidiagonalisation; with or without
//! enough workspace for a faster variant) and addresses sub-blocks of `work`
//! throughout. The branch structure is generated from the reference source
//! (`tools/gen_gesvd.py`) rather than written by hand, on top of the
//! run-time layer in `runtime.rs` that maps those sub-array calls onto this
//! crate's whole-array routines, keeping the result bit-identical. The
//! contents of `work` other than `work(1)` and the superdiagonal on failure
//! are scratch and are not reproduced.

// The reference's argument lists are long and the routine table is wide;
// naming every fn-pointer type would only obscure the correspondence.
#![allow(clippy::type_complexity, clippy::too_many_arguments)]

mod complex_gen;
mod real_gen;
pub(crate) mod runtime;

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{MatrixType, Norm, SvdJob, Vect};
use runtime::{Buf, CplxCtx, Fns, RealCtx, SvdCtx, at};

/// What the generated code needs to know about the call.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Jobs {
    pub wntua: bool,
    pub wntus: bool,
    pub wntuas: bool,
    pub wntuo: bool,
    pub wntun: bool,
    pub wntva: bool,
    pub wntvs: bool,
    pub wntvas: bool,
    pub wntvo: bool,
    pub wntvn: bool,
    pub m: i32,
    pub n: i32,
    pub minmn: i32,
    pub lda: i32,
    pub ldu: i32,
    pub ldvt: i32,
    pub lwork: i32,
}

impl Jobs {
    #[allow(clippy::too_many_arguments)]
    fn new(
        jobu: SvdJob,
        jobvt: SvdJob,
        m: i32,
        n: i32,
        lda: i32,
        ldu: i32,
        ldvt: i32,
        lwork: i32,
    ) -> Self {
        let (wntua, wntus, wntuo, wntun) = (
            jobu == SvdJob::All,
            jobu == SvdJob::Leading,
            jobu == SvdJob::Overwrite,
            jobu == SvdJob::NoVectors,
        );
        let (wntva, wntvs, wntvo, wntvn) = (
            jobvt == SvdJob::All,
            jobvt == SvdJob::Leading,
            jobvt == SvdJob::Overwrite,
            jobvt == SvdJob::NoVectors,
        );
        Self {
            wntua,
            wntus,
            wntuas: wntua || wntus,
            wntuo,
            wntun,
            wntva,
            wntvs,
            wntvas: wntva || wntvs,
            wntvo,
            wntvn,
            m,
            n,
            minmn: m.min(n),
            lda,
            ldu,
            ldvt,
            lwork,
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
}

/// The reference's `MINWRK`, `MAXWRK` and the thresholds derived with them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ws {
    pub minwrk: i32,
    pub maxwrk: i32,
    pub mnthr: i32,
    pub bdspac: i32,
    pub wrkbl: i32,
}

/// Argument checks in the reference's order; returns the first failing
/// position (our signature's numbering).
fn check_args(
    jobu: SvdJob,
    jobvt: SvdJob,
    m: i32,
    n: i32,
    lda: i32,
    ldu: i32,
    ldvt: i32,
) -> Result<()> {
    let j = Jobs::new(jobu, jobvt, m, n, lda, ldu, ldvt, 0);
    if j.wntvo && j.wntuo {
        return Err(LapackError::invalid_argument(
            2,
            "JOBU and JOBVT cannot both be Overwrite",
        ));
    }
    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            6,
            "LDA must be at least max(1, M)",
        ));
    }
    if ldu < 1 || (j.wntuas && ldu < m) {
        return Err(LapackError::invalid_argument(9, "LDU too small"));
    }
    if ldvt < 1 || (j.wntva && ldvt < n) || (j.wntvs && ldvt < j.minmn) {
        return Err(LapackError::invalid_argument(11, "LDVT too small"));
    }
    Ok(())
}

/// Scales `len` entries starting at `off` of a real buffer by `to/from`
/// (the reference's `DLASCL( 'G', 0, 0, FROM, TO, LEN, 1, X, MINMN )`).
pub(crate) fn scale_region<R: RealScalar>(
    buf: &mut [R],
    off: usize,
    len: i32,
    ld: i32,
    from: R,
    to: R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<R>, i32) -> Result<()>,
) -> Result<()> {
    if len <= 0 {
        return Ok(());
    }
    let l = usize::try_from(len).unwrap_or(0);
    let mut v = FortranArray::new(&buf[off..off + l], &[l, 1]);
    lascl(MatrixType::General, 0, 0, from, to, len, 1, &mut v, ld)?;
    buf[off..off + l].copy_from_slice(v.get_data());
    Ok(())
}

pub(crate) fn real_from_i32<R: RealScalar>(x: i32) -> R {
    R::from(f64::from(x)).expect("an i32 fits every Float")
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn gesvd_real<R: RealScalar>(
    jobu: SvdJob,
    jobvt: SvdJob,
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
    fns: Fns<R, R>,
    wsf: &WsFns,
    name: &str,
    eps: R,
    safmin: R,
    lange: fn(Norm, i32, i32, &FortranArray<R>, i32, &mut FortranArray<R>) -> R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<R>, i32) -> Result<()>,
) -> Result<i32> {
    check_args(jobu, jobvt, m, n, lda, ldu, ldvt)?;
    let lwork = i32::try_from(work.get_data().len()).unwrap_or(i32::MAX);
    let j = Jobs::new(jobu, jobvt, m, n, lda, ldu, ldvt, lwork);
    let opts = format!("{}{}", jobu.to_char(), jobvt.to_char());
    let ws = real_gen::workspace(&j, wsf, name, &opts);
    work.get_data_mut()[0] = real_from_i32(ws.maxwrk);
    if lwork < ws.minwrk {
        return Err(LapackError::invalid_argument(
            12,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }

    // Scale A if max element outside range [SMLNUM, BIGNUM].
    let smlnum = safmin.sqrt() / eps;
    let bignum = R::one() / smlnum;
    let zero = R::zero();
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = lange(Norm::Max, m, n, a, lda, &mut dum);
    let mut iscl = false;
    if anrm > zero && anrm < smlnum {
        iscl = true;
        lascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
    } else if anrm > bignum {
        iscl = true;
        lascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
    }

    let mut ctx = RealCtx {
        a: a.get_data_mut(),
        u: u.get_data_mut(),
        vt: vt.get_data_mut(),
        w: work.get_data_mut(),
        s: s.get_data_mut(),
        fns,
    };
    let (info, ie) = real_gen::paths(&mut ctx, &j, &ws, R::zero(), R::one())?;

    let minmn = j.minmn;
    if info != 0 {
        // Unconverged superdiagonal goes to WORK( 2 .. MINMN ).
        let w = ctx.tb(Buf::W);
        if ie > 2 {
            for i in 1..minmn {
                w[at(i + 1)] = w[at(i + ie - 1)];
            }
        }
        if ie < 2 {
            for i in (1..minmn).rev() {
                w[at(i + 1)] = w[at(i + ie - 1)];
            }
        }
    }
    if iscl {
        if anrm > bignum {
            scale_region(ctx.rb(Buf::S), 0, minmn, minmn, bignum, anrm, lascl)?;
            if info != 0 {
                scale_region(ctx.rb(Buf::W), 1, minmn - 1, minmn, bignum, anrm, lascl)?;
            }
        }
        if anrm < smlnum {
            scale_region(ctx.rb(Buf::S), 0, minmn, minmn, smlnum, anrm, lascl)?;
            if info != 0 {
                scale_region(ctx.rb(Buf::W), 1, minmn - 1, minmn, smlnum, anrm, lascl)?;
            }
        }
    }
    ctx.tb(Buf::W)[0] = real_from_i32(ws.maxwrk);
    Ok(info)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn gesvd_complex<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobu: SvdJob,
    jobvt: SvdJob,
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
    fns: Fns<T, R>,
    wsf: &WsFns,
    name: &str,
    eps: R,
    safmin: R,
    lange: fn(Norm, i32, i32, &FortranArray<T>, i32, &mut FortranArray<R>) -> R,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<T>, i32) -> Result<()>,
    lascl_r: fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<R>, i32) -> Result<()>,
) -> Result<i32> {
    check_args(jobu, jobvt, m, n, lda, ldu, ldvt)?;
    let lwork = i32::try_from(work.get_data().len()).unwrap_or(i32::MAX);
    let j = Jobs::new(jobu, jobvt, m, n, lda, ldu, ldvt, lwork);
    let opts = format!("{}{}", jobu.to_char(), jobvt.to_char());
    let ws = complex_gen::workspace(&j, wsf, name, &opts);
    work.get_data_mut()[0] = T::from_real(real_from_i32(ws.maxwrk));
    if lwork < ws.minwrk {
        return Err(LapackError::invalid_argument(
            12,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }

    let smlnum = safmin.sqrt() / eps;
    let bignum = R::one() / smlnum;
    let zero = R::zero();
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = lange(Norm::Max, m, n, a, lda, &mut dum);
    let mut iscl = false;
    if anrm > zero && anrm < smlnum {
        iscl = true;
        lascl(MatrixType::General, 0, 0, anrm, smlnum, m, n, a, lda)?;
    } else if anrm > bignum {
        iscl = true;
        lascl(MatrixType::General, 0, 0, anrm, bignum, m, n, a, lda)?;
    }

    let mut ctx = CplxCtx {
        a: a.get_data_mut(),
        u: u.get_data_mut(),
        vt: vt.get_data_mut(),
        w: work.get_data_mut(),
        s: s.get_data_mut(),
        rw: rwork.get_data_mut(),
        fns,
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
    ctx.tb(Buf::W)[0] = T::from_real(real_from_i32(ws.maxwrk));
    Ok(info)
}

// ------------------------------------------------------------ public API ---

macro_rules! ws_fns {
    ($geqrf:ident, $gelqf:ident, $orgqr:ident, $orglq:ident, $gebrd:ident, $orgbr:ident) => {
        WsFns {
            geqrf: crate::geqrf::$geqrf,
            gelqf: crate::gelqf::$gelqf,
            orgqr: crate::orgqr::$orgqr,
            orglq: crate::orglq::$orglq,
            gebrd: crate::gebrd::$gebrd,
            orgbr: crate::orgbr::$orgbr,
        }
    };
}

macro_rules! real_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $nm:literal, $lam:ident,
     $geqrf:ident, $gelqf:ident, $orgqr:ident, $orglq:ident, $gebrd:ident, $orgbr:ident,
     $ormbr:ident, $bdsqr:ident, $lacpy:ident, $laset:ident, $gemm:ident, $lange:ident,
     $lascl:ident, $geqrf_ws:ident, $gelqf_ws:ident, $orgqr_ws:ident, $orglq_ws:ident,
     $gebrd_ws:ident, $orgbr_ws:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobu: SvdJob,
            jobvt: SvdJob,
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
            gesvd_real(
                jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, fns, &ws_fns!($geqrf_ws, $gelqf_ws, $orgqr_ws, $orglq_ws, $gebrd_ws, $orgbr_ws),
                $nm, $lam(MachineParam::Precision), $lam(MachineParam::SafeMin), $lange, $lascl,
            )
        }

        /// The workspace length (`LWORK`) this routine performs best with for
        /// the given job and shape: the reference's optimal `WORK( 1 )`.
        #[must_use]
        pub fn $size(jobu: SvdJob, jobvt: SvdJob, m: i32, n: i32) -> i32 {
            let j = Jobs::new(jobu, jobvt, m, n, m.max(1), 1, 1, 0);
            let opts = format!("{}{}", jobu.to_char(), jobvt.to_char());
            real_gen::workspace(&j, &ws_fns!($geqrf_ws, $gelqf_ws, $orgqr_ws, $orglq_ws, $gebrd_ws, $orgbr_ws), $nm, &opts).maxwrk
        }
    };
}

macro_rules! complex_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $lam:ident,
     $geqrf:ident, $gelqf:ident, $orgqr:ident, $orglq:ident, $gebrd:ident, $orgbr:ident,
     $ormbr:ident, $bdsqr:ident, $lacpy:ident, $laset:ident, $gemm:ident, $lange:ident,
     $lascl:ident, $lascl_r:ident, $geqrf_ws:ident, $gelqf_ws:ident, $orgqr_ws:ident,
     $orglq_ws:ident, $gebrd_ws:ident, $orgbr_ws:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobu: SvdJob,
            jobvt: SvdJob,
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
            gesvd_complex(
                jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, rwork, fns,
                &ws_fns!($geqrf_ws, $gelqf_ws, $orgqr_ws, $orglq_ws, $gebrd_ws, $orgbr_ws),
                $nm, $lam(MachineParam::Precision), $lam(MachineParam::SafeMin), $lange, $lascl, $lascl_r,
            )
        }

        /// The workspace length (`LWORK`) this routine performs best with for
        /// the given job and shape: the reference's optimal `WORK( 1 )`.
        #[must_use]
        pub fn $size(jobu: SvdJob, jobvt: SvdJob, m: i32, n: i32) -> i32 {
            let j = Jobs::new(jobu, jobvt, m, n, m.max(1), 1, 1, 0);
            let opts = format!("{}{}", jobu.to_char(), jobvt.to_char());
            complex_gen::workspace(&j, &ws_fns!($geqrf_ws, $gelqf_ws, $orgqr_ws, $orglq_ws, $gebrd_ws, $orgbr_ws), $nm, &opts).maxwrk
        }
    };
}

real_api!(
    /// Real Single Precision implementation of `gesvd`
    sgesvd,
    sgesvd_work_size,
    f32,
    "SGESVD",
    slamch,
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
    sgeqrf_work_size,
    sgelqf_work_size,
    sorgqr_work_size,
    sorglq_work_size,
    sgebrd_work_size,
    sorgbr_work_size
);
real_api!(
    /// Real Double Precision implementation of `gesvd`
    dgesvd,
    dgesvd_work_size,
    f64,
    "DGESVD",
    dlamch,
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
    dgeqrf_work_size,
    dgelqf_work_size,
    dorgqr_work_size,
    dorglq_work_size,
    dgebrd_work_size,
    dorgbr_work_size
);
complex_api!(
    /// Complex Single Precision implementation of `gesvd`
    cgesvd,
    cgesvd_work_size,
    num_core::complex::Complex<f32>,
    f32,
    "CGESVD",
    slamch,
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
    cgeqrf_work_size,
    cgelqf_work_size,
    cungqr_work_size,
    cunglq_work_size,
    cgebrd_work_size,
    cungbr_work_size
);
complex_api!(
    /// Complex Double Precision implementation of `gesvd`
    zgesvd,
    zgesvd_work_size,
    num_core::complex::Complex<f64>,
    f64,
    "ZGESVD",
    dlamch,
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
    zgeqrf_work_size,
    zgelqf_work_size,
    zungqr_work_size,
    zunglq_work_size,
    zgebrd_work_size,
    zungbr_work_size
);
