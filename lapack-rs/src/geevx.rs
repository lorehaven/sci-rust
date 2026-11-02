//! Computes the eigenvalues and, optionally, the left and/or right
//! eigenvectors of a general matrix, with balancing and condition numbers.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geevx` computes the eigenvalues and, optionally, the left and/or right
//! eigenvectors of a general `n` by `n` matrix `A`. Optionally it balances the
//! matrix first, and computes reciprocal condition numbers for the
//! eigenvalues (`rconde`) and right eigenvectors (`rcondv`). Each eigenvector
//! is scaled to have Euclidean norm 1 and (for the complex case, and for
//! complex pairs of a real matrix) largest component real.
//!
//! The real forms are `sgeevx`/`dgeevx`; the complex ones `cgeevx`/`zgeevx`.
//!
//! # Arguments
//! - `balanc`: How to balance `A` (see [`BalanceJob`]).
//! - `jobvl`, `jobvr`: Whether to compute left / right eigenvectors.
//! - `sense`: Which condition numbers to compute. `Eigenvalues` and `Both`
//!   require both `jobvl` and `jobvr`.
//! - `n`, `a`, `lda`: The matrix, overwritten (by its Schur form when
//!   `sense` is not `None`, or when vectors are wanted).
//! - `wr`, `wi` (real) / `w` (complex): The eigenvalues.
//! - `vl`, `ldvl`, `vr`, `ldvr`: The eigenvectors.
//! - `ilo`, `ihi`, `scale`: `[out]` the balancing information, as from
//!   [`crate::gebal`].
//! - `abnrm`: `[out]` the one-norm of the balanced matrix.
//! - `rconde`, `rcondv`: `[out]` reciprocal condition numbers.
//! - `work`: Workspace; its length is the reference's `LWORK`
//!   ([`dgeevx_work_size`] and friends give the optimum).
//! - `iwork` (real): integer workspace, dimension `2*n-2` (used when `sense`
//!   asks for `rcondv`).
//! - `rwork` (complex): real workspace, dimension `2*n`.
//!
//! # Errors
//! Validates `balanc` ... through the leading dimensions and workspace lengths
//! as the reference does (positions follow this crate's signature).
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `i > 0`: the QR algorithm failed to
//! compute all the eigenvalues; elements `i+1..n` of the eigenvalues contain
//! converged eigenvalues and no vectors or condition numbers were computed.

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

use crate::blas::iamax::{idamax, isamax};
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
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
use crate::lahqr::rot_in;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::lapy2::{dlapy2, slapy2};
use crate::lartg::{dlartg, slartg};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{
    BalanceJob, Compz, EigJob, EigSide, Howmny, MatrixType, Norm, SchurJob, Sense, Side, Uplo,
};
use crate::orghr::{cunghr, dorghr, sorghr, zunghr};
use crate::trevc3::{
    ctrevc3, ctrevc3_work_size, dtrevc3, dtrevc3_work_size, strevc3, strevc3_work_size, ztrevc3,
    ztrevc3_work_size,
};
use crate::trsna::{ctrsna, dtrsna, strsna, ztrsna};

type Fa<T> = FortranArray<T>;

fn wget<T: Number>(w: &Fa<T>, off: usize, len: usize) -> Fa<T> {
    vget(w.get_data(), off, 1, len)
}
fn wput<T: Number>(w: &mut Fa<T>, off: usize, v: &Fa<T>, len: usize) {
    vput(w.get_data_mut(), off, 1, len, v);
}
/// A `len x 1` copy (what `lascl` indexes) of a vector slice.
fn col2<T: Number>(d: &[T], off: usize, len: usize) -> Fa<T> {
    if len == 0 {
        return FortranArray::new(&[T::zero()], &[1, 1]);
    }
    FortranArray::new(&d[off..off + len], &[len, 1])
}

fn lascl_vec<T: Number, R: RealScalar>(
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>,
    cfrom: R,
    cto: R,
    d: &mut Fa<T>,
    off: usize,
    len: usize,
    ld: i32,
) -> Result<()> {
    let mut v = col2(d.get_data(), off, len);
    lascl(
        MatrixType::General,
        0,
        0,
        cfrom,
        cto,
        len as i32,
        1,
        &mut v,
        ld,
    )?;
    if len > 0 {
        d.get_data_mut()[off..off + len].copy_from_slice(&v.get_data()[..len]);
    }
    Ok(())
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
    trevc3: fn(
        EigSide,
        Howmny,
        &mut [bool],
        i32,
        &Fa<R>,
        i32,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        i32,
        i32,
        &mut Fa<R>,
    ) -> Result<i32>,
    trevc3_ws: fn(EigSide, Howmny, i32) -> i32,
    trsna: fn(
        Sense,
        Howmny,
        &[bool],
        i32,
        &Fa<R>,
        i32,
        &Fa<R>,
        i32,
        &Fa<R>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        i32,
        &mut Fa<i32>,
    ) -> Result<i32>,
    gebak: fn(BalanceJob, Side, i32, i32, i32, &Fa<R>, i32, &mut Fa<R>, i32) -> Result<()>,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<R>, i32) -> Result<()>,
    lange: fn(Norm, i32, i32, &Fa<R>, i32, &mut Fa<R>) -> R,
    lacpy: fn(Option<Uplo>, i32, i32, &Fa<R>, i32, &mut Fa<R>, i32),
    nrm2: fn(i32, &Fa<R>, i32) -> R,
    iamax: fn(i32, &Fa<R>, i32) -> i32,
    lapy2: fn(R, R) -> R,
    lartg: fn(R, R, &mut R, &mut R, &mut R),
    names: (&'static str, &'static str),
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
        trevc3: strevc3,
        trevc3_ws: strevc3_work_size,
        trsna: strsna,
        gebak: sgebak,
        lascl: slascl,
        lange: slange,
        lacpy: slacpy,
        nrm2: snrm2,
        iamax: isamax,
        lapy2: slapy2,
        lartg: slartg,
        names: ("SGEHRD", "SORGHR"),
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
        trevc3: dtrevc3,
        trevc3_ws: dtrevc3_work_size,
        trsna: dtrsna,
        gebak: dgebak,
        lascl: dlascl,
        lange: dlange,
        lacpy: dlacpy,
        nrm2: dnrm2,
        iamax: idamax,
        lapy2: dlapy2,
        lartg: dlartg,
        names: ("DGEHRD", "DORGHR"),
        eps: dlamch(MachineParam::Precision),
        safmin: dlamch(MachineParam::SafeMin),
    }
}

macro_rules! real_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $r:ty, $fns:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Validates `sense` (4), `n` (5), `lda` (7), `ldvl` (11), `ldvr` (13),
        /// the length of `work` (20) and of `iwork` (21).
        pub fn $name(
            balanc: BalanceJob,
            jobvl: EigJob,
            jobvr: EigJob,
            sense: Sense,
            n: i32,
            a: &mut FortranArray<$r>,
            lda: i32,
            wr: &mut FortranArray<$r>,
            wi: &mut FortranArray<$r>,
            vl: &mut FortranArray<$r>,
            ldvl: i32,
            vr: &mut FortranArray<$r>,
            ldvr: i32,
            ilo: &mut i32,
            ihi: &mut i32,
            scale: &mut FortranArray<$r>,
            abnrm: &mut $r,
            rconde: &mut FortranArray<$r>,
            rcondv: &mut FortranArray<$r>,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            geevx_r(
                balanc, jobvl, jobvr, sense, n, a, lda, wr, wi, vl, ldvl, vr, ldvr, ilo, ihi,
                scale, abnrm, rconde, rcondv, work, iwork, &$fns(),
            )
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(jobvl: EigJob, jobvr: EigJob, sense: Sense, n: i32) -> i32 {
            geevx_r_ws(jobvl, jobvr, sense, n, &$fns()).0
        }
    };
}

real_api!(
    /// Real Single Precision implementation of `geevx`
    sgeevx,
    sgeevx_work_size,
    f32,
    r_fns_s
);
real_api!(
    /// Real Double Precision implementation of `geevx`
    dgeevx,
    dgeevx_work_size,
    f64,
    r_fns_d
);

/// `(maxwrk, minwrk)`.
fn geevx_r_ws<R: RealScalar>(
    jobvl: EigJob,
    jobvr: EigJob,
    sense: Sense,
    n: i32,
    f: &RFns<R>,
) -> (i32, i32) {
    if n == 0 {
        return (1, 1);
    }
    let wantvl = jobvl == EigJob::Vectors;
    let wantvr = jobvr == EigJob::Vectors;
    let wntsnn = sense == Sense::None;
    let wntsne = sense == Sense::Eigenvalues;
    let mut maxwrk = n + n * ilaenv(1, f.names.0, " ", n, 1, n, 0);
    let hswork;
    if wantvl {
        maxwrk = maxwrk.max(n + (f.trevc3_ws)(EigSide::Left, Howmny::Backtransform, n));
        hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::Update, n, 1, n);
    } else if wantvr {
        maxwrk = maxwrk.max(n + (f.trevc3_ws)(EigSide::Right, Howmny::Backtransform, n));
        hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::Update, n, 1, n);
    } else if wntsnn {
        hswork = (f.hseqr_ws)(SchurJob::Eigenvalues, Compz::NoVectors, n, 1, n);
    } else {
        hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::NoVectors, n, 1, n);
    }
    let minwrk;
    if !wantvl && !wantvr {
        let mut mw = 2 * n;
        if !wntsnn {
            mw = mw.max(n * n + 6 * n);
        }
        minwrk = mw;
        maxwrk = maxwrk.max(hswork);
        if !wntsnn {
            maxwrk = maxwrk.max(n * n + 6 * n);
        }
    } else {
        let mut mw = 3 * n;
        if !wntsnn && !wntsne {
            mw = mw.max(n * n + 6 * n);
        }
        minwrk = mw;
        maxwrk = maxwrk.max(hswork);
        maxwrk = maxwrk.max(n + (n - 1) * ilaenv(1, f.names.1, " ", n, 1, n, -1));
        if !wntsnn && !wntsne {
            maxwrk = maxwrk.max(n * n + 6 * n);
        }
        maxwrk = maxwrk.max(3 * n);
    }
    (maxwrk.max(minwrk), minwrk)
}

fn check_sense(sense: Sense, wantvl: bool, wantvr: bool) -> Result<()> {
    if (sense == Sense::Eigenvalues || sense == Sense::Both) && !(wantvl && wantvr) {
        return Err(LapackError::invalid_argument(
            4,
            "SENSE requires both left and right eigenvectors for Eigenvalues / Both",
        ));
    }
    Ok(())
}

fn geevx_r<R: RealScalar>(
    balanc: BalanceJob,
    jobvl: EigJob,
    jobvr: EigJob,
    sense: Sense,
    n: i32,
    a: &mut Fa<R>,
    lda: i32,
    wr: &mut Fa<R>,
    wi: &mut Fa<R>,
    vl: &mut Fa<R>,
    ldvl: i32,
    vr: &mut Fa<R>,
    ldvr: i32,
    ilo_out: &mut i32,
    ihi_out: &mut i32,
    scale_out: &mut Fa<R>,
    abnrm: &mut R,
    rconde: &mut Fa<R>,
    rcondv: &mut Fa<R>,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    f: &RFns<R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let wantvl = jobvl == EigJob::Vectors;
    let wantvr = jobvr == EigJob::Vectors;
    let wntsnn = sense == Sense::None;
    let wntsnv = sense == Sense::Subspace;
    let wntsnb = sense == Sense::Both;
    let lwork = work.get_data().len() as i32;
    check_sense(sense, wantvl, wantvr)?;
    if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldvl < 1 || (wantvl && ldvl < n) {
        return Err(LapackError::invalid_argument(11, "LDVL is too small"));
    }
    if ldvr < 1 || (wantvr && ldvr < n) {
        return Err(LapackError::invalid_argument(13, "LDVR is too small"));
    }
    let (maxwrk, minwrk) = geevx_r_ws(jobvl, jobvr, sense, n, f);
    let as_r = |x: i32| R::from(f64::from(x)).expect("an i32 fits every Float");
    if lwork >= 1 {
        work.get_data_mut()[0] = as_r(maxwrk);
    }
    if lwork < minwrk {
        return Err(LapackError::invalid_argument(
            20,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let nu = n as usize;
    if (wntsnv || wntsnb) && iwork.get_data().len() < 2 * nu - 2 {
        return Err(LapackError::invalid_argument(
            21,
            "IWORK needs 2*N-2 elements",
        ));
    }

    // Get machine constants
    let eps = f.eps;
    let mut smlnum = f.safmin;
    smlnum = smlnum.sqrt() / eps;
    let bignum = one / smlnum;

    // Scale A if max element outside range [SMLNUM,BIGNUM]
    let icond = 0; // INFO of ?trsna, which cannot fail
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

    // Balance the matrix and compute ABNRM
    let (ilo, ihi) = (f.gebal)(balanc, n, a, lda, scale_out)?;
    *ilo_out = ilo;
    *ihi_out = ihi;
    *abnrm = (f.lange)(Norm::One, n, n, a, lda, &mut dum);
    if scalea {
        let mut d1 = FortranArray::new(&[*abnrm], &[1, 1]);
        (f.lascl)(MatrixType::General, 0, 0, cscale, anrm, 1, 1, &mut d1, 1)?;
        *abnrm = d1.get_data()[0];
    }

    // Reduce to upper Hessenberg form
    let itau = 0usize;
    let mut iwrk = itau + nu;
    let ldwk = |iwrk: usize| (lwork as usize - iwrk).max(1).min(300 * nu + 4160);
    {
        let mut tau = wget(work, itau, nu);
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        (f.gehrd)(n, ilo, ihi, a, lda, &mut tau, &mut wk)?;
        wput(work, itau, &tau, nu);
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    let side;
    let mut info;
    if wantvl {
        side = if wantvr { EigSide::Both } else { EigSide::Left };
        (f.lacpy)(Some(Uplo::Lower), n, n, a, lda, vl, ldvl);
        {
            let tau = wget(work, itau, nu);
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            (f.orghr)(n, ilo, ihi, vl, ldvl, &tau, &mut wk)?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        iwrk = itau;
        {
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            info = (f.hseqr)(
                SchurJob::Schur,
                Compz::Update,
                n,
                ilo,
                ihi,
                a,
                lda,
                wr,
                wi,
                vl,
                ldvl,
                &mut wk,
            )?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        if wantvr {
            (f.lacpy)(None, n, n, vl, ldvl, vr, ldvr);
        }
    } else if wantvr {
        side = EigSide::Right;
        (f.lacpy)(Some(Uplo::Lower), n, n, a, lda, vr, ldvr);
        {
            let tau = wget(work, itau, nu);
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            (f.orghr)(n, ilo, ihi, vr, ldvr, &tau, &mut wk)?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        iwrk = itau;
        {
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            info = (f.hseqr)(
                SchurJob::Schur,
                Compz::Update,
                n,
                ilo,
                ihi,
                a,
                lda,
                wr,
                wi,
                vr,
                ldvr,
                &mut wk,
            )?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
    } else {
        side = EigSide::Right;
        let job = if wntsnn {
            SchurJob::Eigenvalues
        } else {
            SchurJob::Schur
        };
        iwrk = itau;
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        info = (f.hseqr)(
            job,
            Compz::NoVectors,
            n,
            ilo,
            ihi,
            a,
            lda,
            wr,
            wi,
            vr,
            ldvr,
            &mut wk,
        )?;
        wput(work, iwrk, &wk, ldwk(iwrk));
    }

    // If INFO .NE. 0 from DHSEQR, then quit
    if info == 0 {
        if wantvl || wantvr {
            // Compute left and/or right eigenvectors
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            let mut select = [false; 1];
            (f.trevc3)(
                side,
                Howmny::Backtransform,
                &mut select,
                n,
                a,
                lda,
                vl,
                ldvl,
                vr,
                ldvr,
                n,
                &mut wk,
            )?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        // Compute condition numbers if desired
        if !wntsnn {
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            let _m = (f.trsna)(
                sense,
                Howmny::All,
                &[false],
                n,
                a,
                lda,
                vl,
                ldvl,
                vr,
                ldvr,
                rconde,
                rcondv,
                n,
                &mut wk,
                n,
                iwork,
            )?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        let normalize = |v: &mut Fa<R>, ldv: usize, work: &mut Fa<R>, left: bool| -> Result<()> {
            (f.gebak)(
                balanc,
                if left { Side::Left } else { Side::Right },
                n,
                ilo,
                ihi,
                scale_out,
                n,
                v,
                ldv as i32,
            )?;
            let col = |i: i32| (i - 1) as usize * ldv;
            let mut i = 1;
            while i <= n {
                let wii = wi.get_data()[(i - 1) as usize];
                if wii == zero {
                    let c = vget(v.get_data(), col(i), 1, nu);
                    let scl = one / (f.nrm2)(n, &c, 1);
                    for q in 0..nu {
                        v.get_data_mut()[col(i) + q] = scl * v.get_data()[col(i) + q];
                    }
                } else if wii > zero {
                    let c1 = vget(v.get_data(), col(i), 1, nu);
                    let c2 = vget(v.get_data(), col(i + 1), 1, nu);
                    let scl = one / (f.lapy2)((f.nrm2)(n, &c1, 1), (f.nrm2)(n, &c2, 1));
                    for q in 0..nu {
                        v.get_data_mut()[col(i) + q] = scl * v.get_data()[col(i) + q];
                        v.get_data_mut()[col(i + 1) + q] = scl * v.get_data()[col(i + 1) + q];
                    }
                    {
                        let wd = work.get_data_mut();
                        for k in 0..nu {
                            let (x, y) = (v.get_data()[col(i) + k], v.get_data()[col(i + 1) + k]);
                            wd[k] = x * x + y * y;
                        }
                    }
                    let wv = wget(work, 0, nu);
                    let k = (f.iamax)(n, &wv, 1);
                    let (mut cs, mut sn, mut r) = (zero, zero, zero);
                    (f.lartg)(
                        v.get_data()[col(i) + (k - 1) as usize],
                        v.get_data()[col(i + 1) + (k - 1) as usize],
                        &mut cs,
                        &mut sn,
                        &mut r,
                    );
                    rot_in(v.get_data_mut(), nu, (col(i), 1), (col(i + 1), 1), cs, sn);
                    v.get_data_mut()[col(i + 1) + (k - 1) as usize] = zero;
                }
                i += 1;
            }
            Ok(())
        };
        if wantvl {
            normalize(vl, ldvl as usize, work, true)?;
        }
        if wantvr {
            normalize(vr, ldvr as usize, work, false)?;
        }
    }

    // Undo scaling if necessary
    if scalea && info >= 0 {
        let off = (info as usize).min(nu);
        let len = (n - info).max(0) as usize;
        let m = (n - info).max(1);
        lascl_vec(f.lascl, cscale, anrm, wr, off, len, m)?;
        lascl_vec(f.lascl, cscale, anrm, wi, off, len, m)?;
        if info == 0 {
            if (wntsnv || wntsnb) && icond == 0 {
                lascl_vec(f.lascl, cscale, anrm, rcondv, 0, nu, n)?;
            }
        } else {
            let l = (ilo - 1).max(0) as usize;
            lascl_vec(f.lascl, cscale, anrm, wr, 0, l, n)?;
            lascl_vec(f.lascl, cscale, anrm, wi, 0, l, n)?;
        }
    }
    let _ = &mut info;
    work.get_data_mut()[0] = as_r(maxwrk);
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
    trevc3: fn(
        EigSide,
        Howmny,
        &[bool],
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<T>,
        i32,
        i32,
        &mut Fa<T>,
        &mut Fa<R>,
    ) -> Result<i32>,
    trevc3_ws: fn(EigSide, Howmny, i32) -> i32,
    trsna: fn(
        Sense,
        Howmny,
        &[bool],
        i32,
        &Fa<T>,
        i32,
        &Fa<T>,
        i32,
        &Fa<T>,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        i32,
        &mut Fa<T>,
        i32,
        &mut Fa<R>,
    ) -> Result<i32>,
    gebak: fn(BalanceJob, Side, i32, i32, i32, &Fa<R>, i32, &mut Fa<T>, i32) -> Result<()>,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>,
    lascl_r: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<R>, i32) -> Result<()>,
    lange: fn(Norm, i32, i32, &Fa<T>, i32, &mut Fa<R>) -> R,
    lacpy: fn(Option<Uplo>, i32, i32, &Fa<T>, i32, &mut Fa<T>, i32),
    nrm2: fn(i32, &Fa<T>, i32) -> R,
    iamax: fn(i32, &Fa<R>, i32) -> i32,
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
        trevc3: ctrevc3,
        trevc3_ws: ctrevc3_work_size,
        trsna: ctrsna,
        gebak: cgebak,
        lascl: clascl,
        lascl_r: slascl,
        lange: clange,
        lacpy: clacpy,
        nrm2: scnrm2,
        iamax: isamax,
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
        trevc3: ztrevc3,
        trevc3_ws: ztrevc3_work_size,
        trsna: ztrsna,
        gebak: zgebak,
        lascl: zlascl,
        lascl_r: dlascl,
        lange: zlange,
        lacpy: zlacpy,
        nrm2: dznrm2,
        iamax: idamax,
        names: ("ZGEHRD", "ZUNGHR"),
        eps: dlamch(MachineParam::Precision),
        safmin: dlamch(MachineParam::SafeMin),
    }
}

macro_rules! complex_api {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $fns:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// Validates `sense` (4), `n` (5), `lda` (7), `ldvl` (10), `ldvr` (12),
        /// the length of `work` (19) and of `rwork` (20).
        pub fn $name(
            balanc: BalanceJob,
            jobvl: EigJob,
            jobvr: EigJob,
            sense: Sense,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            w: &mut FortranArray<$t>,
            vl: &mut FortranArray<$t>,
            ldvl: i32,
            vr: &mut FortranArray<$t>,
            ldvr: i32,
            ilo: &mut i32,
            ihi: &mut i32,
            scale: &mut FortranArray<$r>,
            abnrm: &mut $r,
            rconde: &mut FortranArray<$r>,
            rcondv: &mut FortranArray<$r>,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            geevx_c(
                balanc, jobvl, jobvr, sense, n, a, lda, w, vl, ldvl, vr, ldvr, ilo, ihi, scale,
                abnrm, rconde, rcondv, work, rwork, &$fns(),
            )
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(jobvl: EigJob, jobvr: EigJob, sense: Sense, n: i32) -> i32 {
            geevx_c_ws(jobvl, jobvr, sense, n, &$fns()).0
        }
    };
}

complex_api!(
    /// Complex Single Precision implementation of `geevx`
    cgeevx,
    cgeevx_work_size,
    Complex<f32>,
    f32,
    c_fns_c
);
complex_api!(
    /// Complex Double Precision implementation of `geevx`
    zgeevx,
    zgeevx_work_size,
    Complex<f64>,
    f64,
    c_fns_z
);

/// `(maxwrk, minwrk)`.
fn geevx_c_ws<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobvl: EigJob,
    jobvr: EigJob,
    sense: Sense,
    n: i32,
    f: &CFns<T, R>,
) -> (i32, i32) {
    if n == 0 {
        return (1, 1);
    }
    let wantvl = jobvl == EigJob::Vectors;
    let wantvr = jobvr == EigJob::Vectors;
    let wntsnn = sense == Sense::None;
    let wntsne = sense == Sense::Eigenvalues;
    let mut maxwrk = n + n * ilaenv(1, f.names.0, " ", n, 1, n, 0);
    let hswork;
    if wantvl {
        maxwrk = maxwrk.max((f.trevc3_ws)(EigSide::Left, Howmny::Backtransform, n));
        hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::Update, n, 1, n);
    } else if wantvr {
        maxwrk = maxwrk.max((f.trevc3_ws)(EigSide::Right, Howmny::Backtransform, n));
        hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::Update, n, 1, n);
    } else if wntsnn {
        hswork = (f.hseqr_ws)(SchurJob::Eigenvalues, Compz::NoVectors, n, 1, n);
    } else {
        hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::NoVectors, n, 1, n);
    }
    let mut minwrk = 2 * n;
    if !(wntsnn || wntsne) {
        minwrk = minwrk.max(n * n + 2 * n);
    }
    maxwrk = maxwrk.max(hswork);
    if wantvl || wantvr {
        maxwrk = maxwrk.max(n + (n - 1) * ilaenv(1, f.names.1, " ", n, 1, n, -1));
    }
    if !(wntsnn || wntsne) {
        maxwrk = maxwrk.max(n * n + 2 * n);
    }
    if wantvl || wantvr {
        maxwrk = maxwrk.max(2 * n);
    }
    (maxwrk.max(minwrk), minwrk)
}

fn geevx_c<T, R>(
    balanc: BalanceJob,
    jobvl: EigJob,
    jobvr: EigJob,
    sense: Sense,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    w: &mut Fa<T>,
    vl: &mut Fa<T>,
    ldvl: i32,
    vr: &mut Fa<T>,
    ldvr: i32,
    ilo_out: &mut i32,
    ihi_out: &mut i32,
    scale_out: &mut Fa<R>,
    abnrm: &mut R,
    rconde: &mut Fa<R>,
    rcondv: &mut Fa<R>,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    f: &CFns<T, R>,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (zero, one) = (R::zero(), R::one());
    let wantvl = jobvl == EigJob::Vectors;
    let wantvr = jobvr == EigJob::Vectors;
    let wntsnn = sense == Sense::None;
    let wntsnv = sense == Sense::Subspace;
    let wntsnb = sense == Sense::Both;
    let lwork = work.get_data().len() as i32;
    check_sense(sense, wantvl, wantvr)?;
    if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldvl < 1 || (wantvl && ldvl < n) {
        return Err(LapackError::invalid_argument(10, "LDVL is too small"));
    }
    if ldvr < 1 || (wantvr && ldvr < n) {
        return Err(LapackError::invalid_argument(12, "LDVR is too small"));
    }
    let (maxwrk, minwrk) = geevx_c_ws(jobvl, jobvr, sense, n, f);
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    if lwork >= 1 {
        work.get_data_mut()[0] = as_t(maxwrk);
    }
    if lwork < minwrk {
        return Err(LapackError::invalid_argument(
            19,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let nu = n as usize;
    if rwork.get_data().len() < 2 * nu {
        return Err(LapackError::invalid_argument(
            20,
            "RWORK needs 2 * N elements",
        ));
    }

    let eps = f.eps;
    let mut smlnum = f.safmin;
    smlnum = smlnum.sqrt() / eps;
    let bignum = one / smlnum;

    let icond = 0; // INFO of ?trsna, which cannot fail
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

    let (ilo, ihi) = (f.gebal)(balanc, n, a, lda, scale_out)?;
    *ilo_out = ilo;
    *ihi_out = ihi;
    *abnrm = (f.lange)(Norm::One, n, n, a, lda, &mut dum);
    if scalea {
        let mut d1 = FortranArray::new(&[*abnrm], &[1, 1]);
        (f.lascl_r)(MatrixType::General, 0, 0, cscale, anrm, 1, 1, &mut d1, 1)?;
        *abnrm = d1.get_data()[0];
    }

    let itau = 0usize;
    let mut iwrk = itau + nu;
    let ldwk = |iwrk: usize| (lwork as usize - iwrk).max(1).min(300 * nu + 4160);
    {
        let mut tau = wget(work, itau, nu);
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        (f.gehrd)(n, ilo, ihi, a, lda, &mut tau, &mut wk)?;
        wput(work, itau, &tau, nu);
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    let side;
    let mut info;
    if wantvl {
        side = if wantvr { EigSide::Both } else { EigSide::Left };
        (f.lacpy)(Some(Uplo::Lower), n, n, a, lda, vl, ldvl);
        {
            let tau = wget(work, itau, nu);
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            (f.unghr)(n, ilo, ihi, vl, ldvl, &tau, &mut wk)?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        iwrk = itau;
        {
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            info = (f.hseqr)(
                SchurJob::Schur,
                Compz::Update,
                n,
                ilo,
                ihi,
                a,
                lda,
                w,
                vl,
                ldvl,
                &mut wk,
            )?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        if wantvr {
            (f.lacpy)(None, n, n, vl, ldvl, vr, ldvr);
        }
    } else if wantvr {
        side = EigSide::Right;
        (f.lacpy)(Some(Uplo::Lower), n, n, a, lda, vr, ldvr);
        {
            let tau = wget(work, itau, nu);
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            (f.unghr)(n, ilo, ihi, vr, ldvr, &tau, &mut wk)?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        iwrk = itau;
        {
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            info = (f.hseqr)(
                SchurJob::Schur,
                Compz::Update,
                n,
                ilo,
                ihi,
                a,
                lda,
                w,
                vr,
                ldvr,
                &mut wk,
            )?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
    } else {
        side = EigSide::Right;
        let job = if wntsnn {
            SchurJob::Eigenvalues
        } else {
            SchurJob::Schur
        };
        iwrk = itau;
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        info = (f.hseqr)(
            job,
            Compz::NoVectors,
            n,
            ilo,
            ihi,
            a,
            lda,
            w,
            vr,
            ldvr,
            &mut wk,
        )?;
        wput(work, iwrk, &wk, ldwk(iwrk));
    }

    if info == 0 {
        if wantvl || wantvr {
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            let mut rw = vget(rwork.get_data(), 0, 1, nu);
            (f.trevc3)(
                side,
                Howmny::Backtransform,
                &[false],
                n,
                a,
                lda,
                vl,
                ldvl,
                vr,
                ldvr,
                n,
                &mut wk,
                &mut rw,
            )?;
            wput(work, iwrk, &wk, ldwk(iwrk));
            vput(rwork.get_data_mut(), 0, 1, nu, &rw);
        }
        if !wntsnn {
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            let _m = (f.trsna)(
                sense,
                Howmny::All,
                &[false],
                n,
                a,
                lda,
                vl,
                ldvl,
                vr,
                ldvr,
                rconde,
                rcondv,
                n,
                &mut wk,
                n,
                rwork,
            )?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        let normalize = |v: &mut Fa<T>, ldv: usize, rwork: &mut Fa<R>, left: bool| -> Result<()> {
            (f.gebak)(
                balanc,
                if left { Side::Left } else { Side::Right },
                n,
                ilo,
                ihi,
                scale_out,
                n,
                v,
                ldv as i32,
            )?;
            let col = |i: i32| (i - 1) as usize * ldv;
            for i in 1..=n {
                let c = vget(v.get_data(), col(i), 1, nu);
                let scl = one / (f.nrm2)(n, &c, 1);
                for q in 0..nu {
                    let x = v.get_data()[col(i) + q];
                    v.get_data_mut()[col(i) + q] = x.scale_real(scl);
                }
                for k in 0..nu {
                    let x = v.get_data()[col(i) + k];
                    rwork.get_data_mut()[k] =
                        x.real_part() * x.real_part() + x.imag_part() * x.imag_part();
                }
                let rv = vget(rwork.get_data(), 0, 1, nu);
                let k = (f.iamax)(n, &rv, 1);
                let vk = v.get_data()[col(i) + (k - 1) as usize];
                let tmp = vk
                    .conjugate()
                    .fortran_div(T::from_real(rwork.get_data()[(k - 1) as usize].sqrt()));
                for q in 0..nu {
                    let x = v.get_data()[col(i) + q];
                    v.get_data_mut()[col(i) + q] = tmp * x;
                }
                let vk = v.get_data()[col(i) + (k - 1) as usize];
                v.get_data_mut()[col(i) + (k - 1) as usize] = T::from_real(vk.real_part());
            }
            Ok(())
        };
        if wantvl {
            normalize(vl, ldvl as usize, rwork, true)?;
        }
        if wantvr {
            normalize(vr, ldvr as usize, rwork, false)?;
        }
    }

    // Undo scaling if necessary
    if scalea && info >= 0 {
        let off = (info as usize).min(nu);
        let len = (n - info).max(0) as usize;
        let m = (n - info).max(1);
        lascl_vec(f.lascl, cscale, anrm, w, off, len, m)?;
        if info == 0 {
            if (wntsnv || wntsnb) && icond == 0 {
                lascl_vec(f.lascl_r, cscale, anrm, rcondv, 0, nu, n)?;
            }
        } else {
            let l = (ilo - 1).max(0) as usize;
            lascl_vec(f.lascl, cscale, anrm, w, 0, l, n)?;
        }
    }
    let _ = &mut info;
    work.get_data_mut()[0] = as_t(maxwrk);
    Ok(info)
}
