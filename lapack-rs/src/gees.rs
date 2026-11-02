//! Computes the real or complex Schur form of a general matrix, with
//! optional eigenvalue ordering (and, for `geesx`, condition numbers).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gees` computes the eigenvalues, the real (complex) Schur form `T`, and,
//! optionally, the matrix of Schur vectors `Z` of an `n` by `n` matrix `A`,
//! so that `A = Z*T*Zᴴ`. With `sort = Sorted`, the eigenvalues are ordered
//! on the diagonal of `T` so that those for which `select` is true come
//! first, and `sdim` counts them. `geesx` additionally estimates the
//! reciprocal condition numbers of the selected cluster's average
//! eigenvalue (`rconde`) and of its right invariant subspace (`rcondv`).
//!
//! The real forms are `sgees`/`dgees` and `sgeesx`/`dgeesx` (the selection
//! function receives the real and imaginary part of an eigenvalue); the
//! complex ones `cgees`/`zgees` and `cgeesx`/`zgeesx` (it receives the
//! eigenvalue).
//!
//! # Arguments
//! - `jobvs`: [`EigJob::NoVectors`] or [`EigJob::Vectors`] (Schur vectors).
//! - `sort`: [`SortEig::NotSorted`] or [`SortEig::Sorted`].
//! - `select`: The selection function (used only when sorting).
//! - `sense` (`geesx`): Which condition numbers to compute; must be
//!   [`Sense::None`] when not sorting.
//! - `n`, `a`, `lda`: The matrix, overwritten by its (real) Schur form.
//! - `sdim`: `[out]` the number of eigenvalues for which `select` is true.
//! - `wr`, `wi` (real) / `w` (complex): The eigenvalues.
//! - `vs`, `ldvs`: The Schur vectors (when requested).
//! - `rconde`, `rcondv` (`geesx`): `[out]` the reciprocal condition numbers.
//! - `work`: Workspace; its length is the reference's `LWORK` (at least `3n`
//!   real / `2n` complex; the `*_work_size` functions give the optimum).
//! - `iwork` (`geesx` real): integer workspace, its length is `LIWORK`
//!   (at least 1; `n*n/4` for `sense` `Subspace`/`Both`).
//! - `rwork` (complex): real workspace of dimension `n`.
//! - `bwork`: Logical workspace of dimension `n` (when sorting).
//!
//! # Errors
//! Validates the arguments as the reference does; see each function.
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `0 < i <= n`: the QR algorithm failed to
//! converge. `Ok(n+1)`: reordering failed (a swap was too ill-conditioned);
//! `Ok(n+2)`: after reordering, rounding changed some eigenvalues so that
//! `select` no longer holds for the leading ones.
//!
//! For `geesx`, a `work`/`iwork` too short for the condition-number
//! computation is reported the way the reference does it, as a *returned*
//! `INFO` of `-16` / `-18` (real) or `-15` (complex), after the Schur
//! decomposition itself has been completed.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::disallowed_names,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::ignored_unit_patterns,
    clippy::int_plus_one,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_to_owned,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gebak::{cgebak, dgebak, sgebak, zgebak};
use crate::gebal::{cgebal, dgebal, sgebal, zgebal};
use crate::gehrd::{cgehrd, dgehrd, sgehrd, zgehrd};
use crate::helpers::blocks::{vget, vput};
use crate::hseqr::{
    chseqr, chseqr_work_size, dhseqr, dhseqr_work_size, shseqr, shseqr_work_size, zhseqr,
    zhseqr_work_size,
};
use crate::ilaenv::ilaenv;
use crate::lacpy::{clacpy, dlacpy, slacpy, zlacpy};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{
    BalanceJob, Compz, EigJob, MatrixType, Norm, SchurJob, Sense, Side, SortEig, Uplo,
};
use crate::orghr::{cunghr, dorghr, sorghr, zunghr};
use crate::trsen::{ctrsen, dtrsen, strsen, ztrsen};

type Fa<T> = FortranArray<T>;

/// A `len x 1` copy (what `lascl` indexes) of a vector slice.
fn col2<T: Number>(d: &[T], off: usize, len: usize) -> Fa<T> {
    if len == 0 {
        return FortranArray::new(&[T::zero()], &[1, 1]);
    }
    FortranArray::new(&d[off..off + len], &[len, 1])
}

fn wget<T: Number>(w: &Fa<T>, off: usize, len: usize) -> Fa<T> {
    vget(w.get_data(), off, 1, len)
}
fn wput<T: Number>(w: &mut Fa<T>, off: usize, v: &Fa<T>, len: usize) {
    vput(w.get_data_mut(), off, 1, len, v);
}

/// Argument positions of a variant (1-based, our signature).
struct Pos {
    n: i32,
    lda: i32,
    ldvs: i32,
    work: i32,
    iwork: i32,
    bwork: i32,
    sense: i32,
}

// ------------------------------------------------------------------ real ---

struct RFns<R: RealScalar> {
    gebal: fn(BalanceJob, i32, &mut Fa<R>, i32, &mut Fa<R>) -> Result<(i32, i32)>,
    gehrd: fn(i32, i32, i32, &mut Fa<R>, i32, &mut Fa<R>, &mut Fa<R>) -> Result<()>,
    orghr: fn(i32, i32, i32, &mut Fa<R>, i32, &Fa<R>, &mut Fa<R>) -> Result<()>,
    hseqr: fn(
        SchurJob,
        Compz,
        i32,
        i32,
        i32,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
    ) -> Result<i32>,
    hseqr_ws: fn(SchurJob, Compz, i32, i32, i32) -> i32,
    trsen: fn(
        Sense,
        Compz,
        &[bool],
        i32,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        &mut i32,
        &mut R,
        &mut R,
        &mut Fa<R>,
        &mut Fa<i32>,
    ) -> Result<i32>,
    gebak: fn(BalanceJob, Side, i32, i32, i32, &Fa<R>, i32, &mut Fa<R>, i32) -> Result<()>,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<R>, i32) -> Result<()>,
    lange: fn(Norm, i32, i32, &Fa<R>, i32, &mut Fa<R>) -> R,
    lacpy: fn(Option<Uplo>, i32, i32, &Fa<R>, i32, &mut Fa<R>, i32),
    names: (&'static str, &'static str),
    /// `dgeesx` stores `MAX(1, SDIM*(N-SDIM))` in `IWORK(1)`; `sgeesx` omits the `MAX`.
    iwork_floor: bool,
    eps: R,
    safmin: R,
}

fn r_fns_s() -> RFns<f32> {
    RFns {
        gebal: sgebal,
        gehrd: sgehrd,
        orghr: sorghr,
        hseqr: shseqr,
        hseqr_ws: shseqr_work_size,
        trsen: strsen,
        gebak: sgebak,
        lascl: slascl,
        lange: slange,
        lacpy: slacpy,
        names: ("SGEHRD", "SORGHR"),
        iwork_floor: false,
        eps: slamch(MachineParam::Precision),
        safmin: slamch(MachineParam::SafeMin),
    }
}
fn r_fns_d() -> RFns<f64> {
    RFns {
        gebal: dgebal,
        gehrd: dgehrd,
        orghr: dorghr,
        hseqr: dhseqr,
        hseqr_ws: dhseqr_work_size,
        trsen: dtrsen,
        gebak: dgebak,
        lascl: dlascl,
        lange: dlange,
        lacpy: dlacpy,
        names: ("DGEHRD", "DORGHR"),
        iwork_floor: true,
        eps: dlamch(MachineParam::Precision),
        safmin: dlamch(MachineParam::SafeMin),
    }
}

macro_rules! gees_real_api {
    ($(#[$doc:meta])* $gees:ident, $gees_ws:ident, $geesx:ident, $geesx_ws:ident, $r:ty, $fns:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Validates `jobvs` (1), `sort` (2), `n` (4), `lda` (6), `ldvs` (11),
        /// the length of `work` (12) and of `bwork` (13).
        pub fn $gees<F: Fn($r, $r) -> bool>(
            jobvs: EigJob,
            sort: SortEig,
            select: F,
            n: i32,
            a: &mut FortranArray<$r>,
            lda: i32,
            sdim: &mut i32,
            wr: &mut FortranArray<$r>,
            wi: &mut FortranArray<$r>,
            vs: &mut FortranArray<$r>,
            ldvs: i32,
            work: &mut FortranArray<$r>,
            bwork: &mut [bool],
        ) -> Result<i32> {
            let pos = Pos { n: 4, lda: 6, ldvs: 11, work: 12, iwork: 0, bwork: 13, sense: 0 };
            let (mut rconde, mut rcondv) = (<$r>::default(), <$r>::default());
            let mut iwork = FortranArray::new(&[1i32], &[1]);
            gees_r(
                false, jobvs, sort, &select, Sense::None, n, a, lda, sdim, wr, wi, vs, ldvs,
                &mut rconde, &mut rcondv, work, &mut iwork, bwork, &pos, &$fns(),
            )
        }

        /// The workspace length (`LWORK`) the routine performs best with.
        #[must_use]
        pub fn $gees_ws(jobvs: EigJob, n: i32) -> i32 {
            gees_r_ws(jobvs, Sense::None, n, &$fns()).0
        }

        $(#[$doc])*
        ///
        /// The expert driver: also returns condition numbers.
        ///
        /// # Errors
        ///
        /// Validates `jobvs` (1), `sort` (2), `sense` (4), `n` (5), `lda` (7),
        /// `ldvs` (12), the length of `work` (15), of `iwork` (16) and of
        /// `bwork` (17).
        pub fn $geesx<F: Fn($r, $r) -> bool>(
            jobvs: EigJob,
            sort: SortEig,
            select: F,
            sense: Sense,
            n: i32,
            a: &mut FortranArray<$r>,
            lda: i32,
            sdim: &mut i32,
            wr: &mut FortranArray<$r>,
            wi: &mut FortranArray<$r>,
            vs: &mut FortranArray<$r>,
            ldvs: i32,
            rconde: &mut $r,
            rcondv: &mut $r,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
            bwork: &mut [bool],
        ) -> Result<i32> {
            let pos = Pos { n: 5, lda: 7, ldvs: 12, work: 15, iwork: 16, bwork: 17, sense: 4 };
            gees_r(
                true, jobvs, sort, &select, sense, n, a, lda, sdim, wr, wi, vs, ldvs, rconde,
                rcondv, work, iwork, bwork, &pos, &$fns(),
            )
        }

        /// `(lwork, liwork)` the expert driver performs best with.
        #[must_use]
        pub fn $geesx_ws(jobvs: EigJob, sense: Sense, n: i32) -> (i32, i32) {
            let (maxwrk, _, lwrk, liwrk) = gees_r_ws(jobvs, sense, n, &$fns());
            let _ = maxwrk;
            (lwrk, liwrk)
        }
    };
}

gees_real_api!(
    /// Real Single Precision implementation of `gees`
    sgees,
    sgees_work_size,
    sgeesx,
    sgeesx_work_size,
    f32,
    r_fns_s
);
gees_real_api!(
    /// Real Double Precision implementation of `gees`
    dgees,
    dgees_work_size,
    dgeesx,
    dgeesx_work_size,
    f64,
    r_fns_d
);

/// `(maxwrk, minwrk, lwrk, liwrk)`.
fn gees_r_ws<R: RealScalar>(
    jobvs: EigJob,
    sense: Sense,
    n: i32,
    f: &RFns<R>,
) -> (i32, i32, i32, i32) {
    if n == 0 {
        return (1, 1, 1, 1);
    }
    let wantvs = jobvs == EigJob::Vectors;
    let mut maxwrk = 2 * n + n * ilaenv(1, f.names.0, " ", n, 1, n, 0);
    let minwrk = 3 * n;
    let compz = if wantvs {
        Compz::Update
    } else {
        Compz::NoVectors
    };
    let hswork = (f.hseqr_ws)(SchurJob::Schur, compz, n, 1, n);
    if !wantvs {
        maxwrk = maxwrk.max(n + hswork);
    } else {
        maxwrk = maxwrk.max(2 * n + (n - 1) * ilaenv(1, f.names.1, " ", n, 1, n, -1));
        maxwrk = maxwrk.max(n + hswork);
    }
    let mut lwrk = maxwrk;
    if sense != Sense::None {
        lwrk = lwrk.max(n + (n * n) / 2);
    }
    let liwrk = if sense == Sense::Subspace || sense == Sense::Both {
        (n * n) / 4
    } else {
        1
    };
    (maxwrk, minwrk, lwrk, liwrk)
}

/// Scales the `len` entries of `d` starting at `off` with `lascl`.
fn scale_vec<R: RealScalar>(
    f: &RFns<R>,
    cfrom: R,
    cto: R,
    d: &mut Fa<R>,
    off: usize,
    len: usize,
) -> Result<()> {
    let mut v = col2(d.get_data(), off, len);
    (f.lascl)(
        MatrixType::General,
        0,
        0,
        cfrom,
        cto,
        len as i32,
        1,
        &mut v,
        (len as i32).max(1),
    )?;
    if len > 0 {
        d.get_data_mut()[off..off + len].copy_from_slice(&v.get_data()[..len]);
    }
    Ok(())
}

fn gees_r<R: RealScalar>(
    ex: bool,
    jobvs: EigJob,
    sort: SortEig,
    select: &dyn Fn(R, R) -> bool,
    sense: Sense,
    n: i32,
    a: &mut Fa<R>,
    lda: i32,
    sdim: &mut i32,
    wr: &mut Fa<R>,
    wi: &mut Fa<R>,
    vs: &mut Fa<R>,
    ldvs: i32,
    rconde: &mut R,
    rcondv: &mut R,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    bwork: &mut [bool],
    pos: &Pos,
    f: &RFns<R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let wantvs = jobvs == EigJob::Vectors;
    let wantst = sort == SortEig::Sorted;
    let wantsn = sense == Sense::None;
    let wantsv = sense == Sense::Subspace || sense == Sense::Both;
    let wantsb = sense == Sense::Both;
    let _ = wantsb;
    let lwork = work.get_data().len() as i32;
    let liwork = iwork.get_data().len() as i32;
    if ex && !wantst && !wantsn {
        return Err(LapackError::invalid_argument(
            pos.sense,
            "SENSE must be None when the eigenvalues are not sorted",
        ));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(
            pos.n,
            "N must be non-negative",
        ));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            pos.lda,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldvs < 1 || (wantvs && ldvs < n) {
        return Err(LapackError::invalid_argument(pos.ldvs, "LDVS is too small"));
    }
    let (maxwrk0, minwrk, lwrk, liwrk) = gees_r_ws(jobvs, sense, n, f);
    let as_r = |x: i32| R::from(f64::from(x)).expect("an i32 fits every Float");
    let mut maxwrk = maxwrk0;
    if ex {
        iwork.get_data_mut()[0] = liwrk.max(0);
        let _ = liwork;
        work.get_data_mut()[0] = as_r(lwrk);
    } else {
        work.get_data_mut()[0] = as_r(maxwrk);
    }
    if lwork < minwrk {
        return Err(LapackError::invalid_argument(
            pos.work,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if ex && liwork < 1 {
        return Err(LapackError::invalid_argument(
            pos.iwork,
            "IWORK must hold at least one element",
        ));
    }
    if wantst && bwork.len() < n.max(0) as usize {
        return Err(LapackError::invalid_argument(
            pos.bwork,
            "BWORK is too short",
        ));
    }
    if n == 0 {
        *sdim = 0;
        return Ok(0);
    }
    let nu = n as usize;

    // Get machine constants
    let eps = f.eps;
    let mut smlnum = f.safmin;
    smlnum = smlnum.sqrt() / eps;
    let bignum = one / smlnum;

    // Scale A if max element outside range [SMLNUM,BIGNUM]
    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = (f.lange)(Norm::Max, n, n, a, lda, &mut dum);
    let mut scalea = false;
    let mut cscale = zero;
    if anrm > zero && anrm < smlnum {
        scalea = true;
        cscale = smlnum;
    } else if anrm > bignum {
        scalea = true;
        cscale = bignum;
    }
    if scalea {
        (f.lascl)(MatrixType::General, 0, 0, anrm, cscale, n, n, a, lda)?;
    }

    // Permute the matrix to make it more nearly triangular
    let ibal = 0usize;
    let mut scale = wget(work, ibal, nu);
    let (ilo, ihi) = (f.gebal)(BalanceJob::Permute, n, a, lda, &mut scale)?;
    wput(work, ibal, &scale, nu);

    // Reduce to upper Hessenberg form
    let itau = ibal + nu;
    let mut iwrk = itau + nu;
    let ldwk = |iwrk: usize| (lwork as usize - iwrk).max(1).min(300 * nu + 4160);
    {
        let mut tau = wget(work, itau, nu);
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        (f.gehrd)(n, ilo, ihi, a, lda, &mut tau, &mut wk)?;
        wput(work, itau, &tau, nu);
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    if wantvs {
        // Copy Householder vectors to VS, then generate the orthogonal matrix
        (f.lacpy)(Some(Uplo::Lower), n, n, a, lda, vs, ldvs);
        let tau = wget(work, itau, nu);
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        (f.orghr)(n, ilo, ihi, vs, ldvs, &tau, &mut wk)?;
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    *sdim = 0;

    // Perform QR iteration, accumulating Schur vectors in VS if desired
    iwrk = itau;
    let compz = if wantvs {
        Compz::Update
    } else {
        Compz::NoVectors
    };
    let ieval;
    {
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        ieval = (f.hseqr)(
            SchurJob::Schur,
            compz,
            n,
            ilo,
            ihi,
            a,
            lda,
            wr,
            wi,
            vs,
            ldvs,
            &mut wk,
        )?;
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    let mut info = 0;
    if ieval > 0 {
        info = ieval;
    }

    // Sort eigenvalues if desired
    if wantst && info == 0 {
        if scalea {
            scale_vec(f, cscale, anrm, wr, 0, nu)?;
            scale_vec(f, cscale, anrm, wi, 0, nu)?;
        }
        for i in 0..nu {
            bwork[i] = select(wr.get_data()[i], wi.get_data()[i]);
        }
        // Reorder the eigenvalues and transform the Schur vectors.
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        let sense_arg = if ex { sense } else { Sense::None };
        let mut dummy_iwork = FortranArray::new(&[1i32], &[1]);
        let mut s = *rconde;
        let mut sep = *rcondv;
        let mut m = 0;
        let res = if ex {
            (f.trsen)(
                sense_arg,
                compz,
                &bwork[..nu],
                n,
                a,
                lda,
                vs,
                ldvs,
                wr,
                wi,
                &mut m,
                &mut s,
                &mut sep,
                &mut wk,
                iwork,
            )
        } else {
            (f.trsen)(
                sense_arg,
                compz,
                &bwork[..nu],
                n,
                a,
                lda,
                vs,
                ldvs,
                wr,
                wi,
                &mut m,
                &mut s,
                &mut sep,
                &mut wk,
                &mut dummy_iwork,
            )
        };
        *sdim = m;
        let icond = match res {
            Ok(i) => {
                *rconde = s;
                *rcondv = sep;
                i
            }
            Err(e) if ex && e.info() == -14 => -15,
            Err(e) if ex && e.info() == -15 => -17,
            Err(e) => return Err(e),
        };
        if icond >= 0 {
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        if ex && !wantsn {
            maxwrk = maxwrk.max(n + 2 * *sdim * (n - *sdim));
        }
        if ex && icond == -15 {
            info = -16;
        } else if ex && icond == -17 {
            info = -18;
        } else if icond > 0 {
            info = n + icond;
        }
    }

    if wantvs {
        // Undo balancing
        let scale = wget(work, ibal, nu);
        (f.gebak)(
            BalanceJob::Permute,
            Side::Right,
            n,
            ilo,
            ihi,
            &scale,
            n,
            vs,
            ldvs,
        )?;
    }

    if scalea {
        // Undo scaling for the Schur form of A
        (f.lascl)(
            MatrixType::UpperHessenberg,
            0,
            0,
            cscale,
            anrm,
            n,
            n,
            a,
            lda,
        )?;
        {
            let ad = a.get_data();
            let wrd = wr.get_data_mut();
            for i in 0..nu {
                wrd[i] = ad[i * (lda as usize + 1)];
            }
        }
        if ex && (wantsv || sense == Sense::Both) && info == 0 {
            let mut dm = FortranArray::new(&[*rcondv], &[1, 1]);
            (f.lascl)(MatrixType::General, 0, 0, cscale, anrm, 1, 1, &mut dm, 1)?;
            *rcondv = dm.get_data()[0];
        }
        if cscale == smlnum {
            // If scaling back towards underflow, adjust WI if an
            // offdiagonal element of a 2-by-2 block in the Schur form
            // underflows.
            let (i1, i2);
            if ieval > 0 {
                i1 = ieval + 1;
                i2 = ihi - 1;
                scale_vec(f, cscale, anrm, wi, 0, (ilo - 1) as usize)?;
            } else if wantst {
                i1 = 1;
                i2 = n - 1;
            } else {
                i1 = ilo;
                i2 = ihi - 1;
            }
            let mut inxt = i1 - 1;
            let ldau = lda as usize;
            for i in i1..=i2 {
                if i < inxt {
                    continue;
                }
                let iu = i as usize;
                if wi.get_data()[iu - 1] == zero {
                    inxt = i + 1;
                } else {
                    let a_i1_i = a.get_data()[iu + (iu - 1) * ldau];
                    let a_i_i1 = a.get_data()[(iu - 1) + iu * ldau];
                    if a_i1_i == zero {
                        wi.get_data_mut()[iu - 1] = zero;
                        wi.get_data_mut()[iu] = zero;
                    } else if a_i1_i != zero && a_i_i1 == zero {
                        wi.get_data_mut()[iu - 1] = zero;
                        wi.get_data_mut()[iu] = zero;
                        let ad = a.get_data_mut();
                        if i > 1 {
                            for r in 0..iu - 1 {
                                ad.swap(r + (iu - 1) * ldau, r + iu * ldau);
                            }
                        }
                        if n > i + 1 {
                            for c in (iu + 1)..nu {
                                ad.swap((iu - 1) + c * ldau, iu + c * ldau);
                            }
                        }
                        if wantvs {
                            let ldv = ldvs as usize;
                            let vd = vs.get_data_mut();
                            for r in 0..nu {
                                vd.swap(r + (iu - 1) * ldv, r + iu * ldv);
                            }
                        }
                        let ad = a.get_data_mut();
                        ad[(iu - 1) + iu * ldau] = ad[iu + (iu - 1) * ldau];
                        ad[iu + (iu - 1) * ldau] = zero;
                    }
                    inxt = i + 2;
                }
            }
        }
        // Undo scaling for the imaginary part of the eigenvalues
        let off = ieval as usize;
        scale_vec(f, cscale, anrm, wi, off, nu - off)?;
    }

    if wantst && info == 0 {
        // Check if reordering successful
        let mut lastsl = true;
        let mut lst2sl = true;
        *sdim = 0;
        let mut ip = 0;
        for i in 0..nu {
            let (wri, wii) = (wr.get_data()[i], wi.get_data()[i]);
            let mut cursl = select(wri, wii);
            if wii == zero {
                if cursl {
                    *sdim += 1;
                }
                ip = 0;
                if cursl && !lastsl {
                    info = n + 2;
                }
            } else if ip == 1 {
                // Last eigenvalue of conjugate pair
                cursl = cursl || lastsl;
                lastsl = cursl;
                if cursl {
                    *sdim += 2;
                }
                ip = -1;
                if cursl && !lst2sl {
                    info = n + 2;
                }
            } else {
                // First eigenvalue of conjugate pair
                ip = 1;
            }
            lst2sl = lastsl;
            lastsl = cursl;
        }
    }

    work.get_data_mut()[0] = as_r(maxwrk);
    if ex {
        iwork.get_data_mut()[0] = if wantsv || sense == Sense::Both {
            let v = *sdim * (n - *sdim);
            if f.iwork_floor { 1.max(v) } else { v }
        } else {
            1
        };
    }
    Ok(info)
}

// --------------------------------------------------------------- complex ---

struct CFns<T: Number, R: RealScalar> {
    gebal: fn(BalanceJob, i32, &mut Fa<T>, i32, &mut Fa<R>) -> Result<(i32, i32)>,
    gehrd: fn(i32, i32, i32, &mut Fa<T>, i32, &mut Fa<T>, &mut Fa<T>) -> Result<()>,
    unghr: fn(i32, i32, i32, &mut Fa<T>, i32, &Fa<T>, &mut Fa<T>) -> Result<()>,
    hseqr: fn(
        SchurJob,
        Compz,
        i32,
        i32,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
    ) -> Result<i32>,
    hseqr_ws: fn(SchurJob, Compz, i32, i32, i32) -> i32,
    trsen: fn(
        Sense,
        Compz,
        &[bool],
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        &mut i32,
        &mut R,
        &mut R,
        &mut Fa<T>,
    ) -> Result<i32>,
    gebak: fn(BalanceJob, Side, i32, i32, i32, &Fa<R>, i32, &mut Fa<T>, i32) -> Result<()>,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>,
    lascl_r: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<R>, i32) -> Result<()>,
    lange: fn(Norm, i32, i32, &Fa<T>, i32, &mut Fa<R>) -> R,
    lacpy: fn(Option<Uplo>, i32, i32, &Fa<T>, i32, &mut Fa<T>, i32),
    names: (&'static str, &'static str),
    eps: R,
    safmin: R,
}

fn c_fns_c() -> CFns<Complex<f32>, f32> {
    CFns {
        gebal: cgebal,
        gehrd: cgehrd,
        unghr: cunghr,
        hseqr: chseqr,
        hseqr_ws: chseqr_work_size,
        trsen: ctrsen,
        gebak: cgebak,
        lascl: clascl,
        lascl_r: slascl,
        lange: clange,
        lacpy: clacpy,
        names: ("CGEHRD", "CUNGHR"),
        eps: slamch(MachineParam::Precision),
        safmin: slamch(MachineParam::SafeMin),
    }
}
fn c_fns_z() -> CFns<Complex<f64>, f64> {
    CFns {
        gebal: zgebal,
        gehrd: zgehrd,
        unghr: zunghr,
        hseqr: zhseqr,
        hseqr_ws: zhseqr_work_size,
        trsen: ztrsen,
        gebak: zgebak,
        lascl: zlascl,
        lascl_r: dlascl,
        lange: zlange,
        lacpy: zlacpy,
        names: ("ZGEHRD", "ZUNGHR"),
        eps: dlamch(MachineParam::Precision),
        safmin: dlamch(MachineParam::SafeMin),
    }
}

macro_rules! gees_complex_api {
    ($(#[$doc:meta])* $gees:ident, $gees_ws:ident, $geesx:ident, $geesx_ws:ident, $t:ty, $r:ty,
     $fns:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Validates `jobvs` (1), `sort` (2), `n` (4), `lda` (6), `ldvs` (10),
        /// the length of `work` (11), `rwork` (12) and `bwork` (13).
        pub fn $gees<F: Fn($t) -> bool>(
            jobvs: EigJob,
            sort: SortEig,
            select: F,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            sdim: &mut i32,
            w: &mut FortranArray<$t>,
            vs: &mut FortranArray<$t>,
            ldvs: i32,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            bwork: &mut [bool],
        ) -> Result<i32> {
            let pos = Pos { n: 4, lda: 6, ldvs: 10, work: 11, iwork: 12, bwork: 13, sense: 0 };
            let (mut rconde, mut rcondv) = (<$r>::default(), <$r>::default());
            gees_c(
                false, jobvs, sort, &select, Sense::None, n, a, lda, sdim, w, vs, ldvs,
                &mut rconde, &mut rcondv, work, rwork, bwork, &pos, &$fns(),
            )
        }

        /// The workspace length (`LWORK`) the routine performs best with.
        #[must_use]
        pub fn $gees_ws(jobvs: EigJob, n: i32) -> i32 {
            gees_c_ws(jobvs, Sense::None, n, &$fns()).0
        }

        $(#[$doc])*
        ///
        /// The expert driver: also returns condition numbers.
        ///
        /// # Errors
        ///
        /// Validates `jobvs` (1), `sort` (2), `sense` (4), `n` (5), `lda` (7),
        /// `ldvs` (11), the length of `work` (14), `rwork` (15) and `bwork`
        /// (16).
        pub fn $geesx<F: Fn($t) -> bool>(
            jobvs: EigJob,
            sort: SortEig,
            select: F,
            sense: Sense,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            sdim: &mut i32,
            w: &mut FortranArray<$t>,
            vs: &mut FortranArray<$t>,
            ldvs: i32,
            rconde: &mut $r,
            rcondv: &mut $r,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
            bwork: &mut [bool],
        ) -> Result<i32> {
            let pos = Pos { n: 5, lda: 7, ldvs: 11, work: 14, iwork: 15, bwork: 16, sense: 4 };
            gees_c(
                true, jobvs, sort, &select, sense, n, a, lda, sdim, w, vs, ldvs, rconde, rcondv,
                work, rwork, bwork, &pos, &$fns(),
            )
        }

        /// The workspace length (`LWORK`) the expert driver performs best with.
        #[must_use]
        pub fn $geesx_ws(jobvs: EigJob, sense: Sense, n: i32) -> i32 {
            gees_c_ws(jobvs, sense, n, &$fns()).2
        }
    };
}

gees_complex_api!(
    /// Complex Single Precision implementation of `gees`
    cgees,
    cgees_work_size,
    cgeesx,
    cgeesx_work_size,
    Complex<f32>,
    f32,
    c_fns_c
);
gees_complex_api!(
    /// Complex Double Precision implementation of `gees`
    zgees,
    zgees_work_size,
    zgeesx,
    zgeesx_work_size,
    Complex<f64>,
    f64,
    c_fns_z
);

/// `(maxwrk, minwrk, lwrk)`.
fn gees_c_ws<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobvs: EigJob,
    sense: Sense,
    n: i32,
    f: &CFns<T, R>,
) -> (i32, i32, i32) {
    if n == 0 {
        return (1, 1, 1);
    }
    let wantvs = jobvs == EigJob::Vectors;
    let mut maxwrk = n + n * ilaenv(1, f.names.0, " ", n, 1, n, 0);
    let minwrk = 2 * n;
    let compz = if wantvs {
        Compz::Update
    } else {
        Compz::NoVectors
    };
    let hswork = (f.hseqr_ws)(SchurJob::Schur, compz, n, 1, n);
    if !wantvs {
        maxwrk = maxwrk.max(hswork);
    } else {
        maxwrk = maxwrk.max(n + (n - 1) * ilaenv(1, f.names.1, " ", n, 1, n, -1));
        maxwrk = maxwrk.max(hswork);
    }
    let mut lwrk = maxwrk;
    if sense != Sense::None {
        lwrk = lwrk.max((n * n) / 2);
    }
    (maxwrk, minwrk, lwrk)
}

fn gees_c<T, R>(
    ex: bool,
    jobvs: EigJob,
    sort: SortEig,
    select: &dyn Fn(T) -> bool,
    sense: Sense,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    sdim: &mut i32,
    w: &mut Fa<T>,
    vs: &mut Fa<T>,
    ldvs: i32,
    rconde: &mut R,
    rcondv: &mut R,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    bwork: &mut [bool],
    pos: &Pos,
    f: &CFns<T, R>,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (zero, one) = (R::zero(), R::one());
    let wantvs = jobvs == EigJob::Vectors;
    let wantst = sort == SortEig::Sorted;
    let wantsn = sense == Sense::None;
    let wantsv = sense == Sense::Subspace || sense == Sense::Both;
    let lwork = work.get_data().len() as i32;
    if ex && !wantst && !wantsn {
        return Err(LapackError::invalid_argument(
            pos.sense,
            "SENSE must be None when the eigenvalues are not sorted",
        ));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(
            pos.n,
            "N must be non-negative",
        ));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            pos.lda,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldvs < 1 || (wantvs && ldvs < n) {
        return Err(LapackError::invalid_argument(pos.ldvs, "LDVS is too small"));
    }
    let (maxwrk0, minwrk, lwrk) = gees_c_ws(jobvs, sense, n, f);
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    let mut maxwrk = maxwrk0;
    work.get_data_mut()[0] = as_t(if ex { lwrk } else { maxwrk });
    if lwork < minwrk {
        return Err(LapackError::invalid_argument(
            pos.work,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if rwork.get_data().len() < n.max(0) as usize {
        return Err(LapackError::invalid_argument(
            pos.iwork,
            "RWORK is too short",
        ));
    }
    if wantst && bwork.len() < n.max(0) as usize {
        return Err(LapackError::invalid_argument(
            pos.bwork,
            "BWORK is too short",
        ));
    }
    if n == 0 {
        *sdim = 0;
        return Ok(0);
    }
    let nu = n as usize;

    let eps = f.eps;
    let mut smlnum = f.safmin;
    smlnum = smlnum.sqrt() / eps;
    let bignum = one / smlnum;

    let mut dum = FortranArray::new(&[zero], &[1]);
    let anrm = (f.lange)(Norm::Max, n, n, a, lda, &mut dum);
    let mut scalea = false;
    let mut cscale = zero;
    if anrm > zero && anrm < smlnum {
        scalea = true;
        cscale = smlnum;
    } else if anrm > bignum {
        scalea = true;
        cscale = bignum;
    }
    if scalea {
        (f.lascl)(MatrixType::General, 0, 0, anrm, cscale, n, n, a, lda)?;
    }

    // Permute the matrix to make it more nearly triangular
    let (ilo, ihi) = (f.gebal)(BalanceJob::Permute, n, a, lda, rwork)?;

    // Reduce to upper Hessenberg form
    let itau = 0usize;
    let mut iwrk = nu + itau;
    let ldwk = |iwrk: usize| (lwork as usize - iwrk).max(1).min(300 * nu + 4160);
    {
        let mut tau = wget(work, itau, nu);
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        (f.gehrd)(n, ilo, ihi, a, lda, &mut tau, &mut wk)?;
        wput(work, itau, &tau, nu);
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    if wantvs {
        (f.lacpy)(Some(Uplo::Lower), n, n, a, lda, vs, ldvs);
        let tau = wget(work, itau, nu);
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        (f.unghr)(n, ilo, ihi, vs, ldvs, &tau, &mut wk)?;
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    *sdim = 0;

    // Perform QR iteration, accumulating Schur vectors in VS if desired
    iwrk = itau;
    let compz = if wantvs {
        Compz::Update
    } else {
        Compz::NoVectors
    };
    let ieval;
    {
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        ieval = (f.hseqr)(
            SchurJob::Schur,
            compz,
            n,
            ilo,
            ihi,
            a,
            lda,
            w,
            vs,
            ldvs,
            &mut wk,
        )?;
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    let mut info = 0;
    if ieval > 0 {
        info = ieval;
    }

    if wantst && info == 0 {
        if scalea {
            let mut v = col2(w.get_data(), 0, nu);
            (f.lascl)(MatrixType::General, 0, 0, cscale, anrm, n, 1, &mut v, n)?;
            w.get_data_mut()[..nu].copy_from_slice(&v.get_data()[..nu]);
        }
        for i in 0..nu {
            bwork[i] = select(w.get_data()[i]);
        }
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        let mut s = *rconde;
        let mut sep = *rcondv;
        let mut m = 0;
        let sense_arg = if ex { sense } else { Sense::None };
        let res = (f.trsen)(
            sense_arg,
            compz,
            &bwork[..nu],
            n,
            a,
            lda,
            vs,
            ldvs,
            w,
            &mut m,
            &mut s,
            &mut sep,
            &mut wk,
        );
        *sdim = m;
        let icond = match res {
            Ok(i) => {
                *rconde = s;
                *rcondv = sep;
                i
            }
            Err(e) if ex && e.info() == -13 => -14,
            Err(e) => return Err(e),
        };
        if icond >= 0 {
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        if ex && !wantsn {
            maxwrk = maxwrk.max(2 * *sdim * (n - *sdim));
        }
        if ex && icond == -14 {
            info = -15;
        }
    }

    if wantvs {
        let scale = rwork.clone();
        (f.gebak)(
            BalanceJob::Permute,
            Side::Right,
            n,
            ilo,
            ihi,
            &scale,
            n,
            vs,
            ldvs,
        )?;
    }

    if scalea {
        (f.lascl)(
            MatrixType::UpperTriangular,
            0,
            0,
            cscale,
            anrm,
            n,
            n,
            a,
            lda,
        )?;
        {
            let ad = a.get_data();
            let wd = w.get_data_mut();
            for i in 0..nu {
                wd[i] = ad[i * (lda as usize + 1)];
            }
        }
        if ex && wantsv && info == 0 {
            let mut dm = FortranArray::new(&[*rcondv], &[1, 1]);
            (f.lascl_r)(MatrixType::General, 0, 0, cscale, anrm, 1, 1, &mut dm, 1)?;
            *rcondv = dm.get_data()[0];
        }
    }

    work.get_data_mut()[0] = as_t(maxwrk);
    Ok(info)
}
