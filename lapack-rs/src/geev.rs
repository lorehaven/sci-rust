//! Computes the eigenvalues and, optionally, the left and/or right
//! eigenvectors of a general matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geev` computes for an `n` by `n` real (complex) nonsymmetric matrix `A`
//! the eigenvalues and, optionally, the left and/or right eigenvectors.
//! The right eigenvector `v(j)` satisfies `A * v(j) = lambda(j) * v(j)`, the
//! left eigenvector `u(j)` satisfies `u(j)ᴴ * A = lambda(j) * u(j)ᴴ`. The
//! computed eigenvectors are normalized to have Euclidean norm equal to 1 and
//! largest component real.
//!
//! The matrix is balanced ([`crate::gebal`]), reduced to Hessenberg form
//! ([`crate::gehrd`]), its Schur form computed with [`crate::hseqr`], and the
//! eigenvectors of the triangular factor obtained from [`crate::trevc3`]
//! and back-transformed.
//!
//! # Arguments
//! - `jobvl`, `jobvr`: [`EigJob::Vectors`] to compute the left / right
//!   eigenvectors.
//! - `n`: The order of `A`.
//! - `a`, `lda`: `[in,out]` the matrix; overwritten.
//! - `wr`, `wi` (real) / `w` (complex): The eigenvalues. Real case: complex
//!   conjugate pairs appear consecutively with the positive imaginary part
//!   first.
//! - `vl`, `ldvl`: The left eigenvectors as columns (real case: a complex
//!   pair is stored as real and imaginary parts in two consecutive columns).
//! - `vr`, `ldvr`: The right eigenvectors likewise.
//! - `work`: Workspace; its length plays the reference's `LWORK` (at least
//!   `4n` / `3n` real, `2n` complex; see [`dgeev_work_size`] and friends).
//! - `rwork` (complex only): dimension `2 * n`.
//!
//! # Errors
//! Validates `n` (3), `lda` (5), `ldvl` (9, or 8 complex), `ldvr` (11, or
//! 10), the length of `work` (12, or 11); a matrix containing a `NaN` is
//! rejected as argument 4.
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0`: the QR algorithm failed to
//! compute all the eigenvalues, and no eigenvectors have been computed;
//! elements `i+1:n` of the eigenvalues contain those that have converged.

#![allow(
    clippy::assign_op_pattern,
    clippy::unnecessary_to_owned,
    clippy::type_complexity,
    clippy::int_plus_one,
    clippy::useless_let_if_seq,
    clippy::branches_sharing_code,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_long_first_doc_paragraph,
    clippy::needless_range_loop,
    clippy::disallowed_names,
    clippy::needless_late_init,
    clippy::items_after_statements,
    clippy::range_minus_one,
    clippy::ignored_unit_patterns,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::unnecessary_wraps,
    clippy::mut_range_bound,
    clippy::suboptimal_flops,
    clippy::float_cmp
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
    BalanceJob, Compz, EigJob, EigSide, Howmny, MatrixType, Norm, SchurJob, Side, Uplo,
};
use crate::orghr::{cunghr, dorghr, sorghr, zunghr};
use crate::trevc3::{
    ctrevc3, ctrevc3_work_size, dtrevc3, dtrevc3_work_size, strevc3, strevc3_work_size, ztrevc3,
    ztrevc3_work_size,
};

type Fa<T> = FortranArray<T>;

fn wget<T: Number>(w: &Fa<T>, off: usize, len: usize) -> Fa<T> {
    vget(w.get_data(), off, 1, len)
}
/// A `len x 1` copy (what `lascl` indexes) of a vector slice.
fn col2<T: Number>(d: &[T], off: usize, len: usize) -> Fa<T> {
    let v: Vec<T> = d[off..off + len].to_vec();
    if v.is_empty() {
        return FortranArray::new(&[T::zero()], &[1, 1]);
    }
    FortranArray::new(&v, &[len, 1])
}

fn wput<T: Number>(w: &mut Fa<T>, off: usize, v: &Fa<T>, len: usize) {
    vput(w.get_data_mut(), off, 1, len, v);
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
        /// See the module docs.
        pub fn $name(
            jobvl: EigJob,
            jobvr: EigJob,
            n: i32,
            a: &mut FortranArray<$r>,
            lda: i32,
            wr: &mut FortranArray<$r>,
            wi: &mut FortranArray<$r>,
            vl: &mut FortranArray<$r>,
            ldvl: i32,
            vr: &mut FortranArray<$r>,
            ldvr: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            geev_r(jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr, ldvr, work, &$fns())
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(jobvl: EigJob, jobvr: EigJob, n: i32) -> i32 {
            geev_r_ws(jobvl, jobvr, n, &$fns()).0
        }
    };
}

real_api!(
    /// Real Single Precision implementation of `geev`
    sgeev,
    sgeev_work_size,
    f32,
    r_fns_s
);
real_api!(
    /// Real Double Precision implementation of `geev`
    dgeev,
    dgeev_work_size,
    f64,
    r_fns_d
);

/// `(maxwrk, minwrk)`.
fn geev_r_ws<R: RealScalar>(jobvl: EigJob, jobvr: EigJob, n: i32, f: &RFns<R>) -> (i32, i32) {
    let wantvl = jobvl == EigJob::Vectors;
    let wantvr = jobvr == EigJob::Vectors;
    if n == 0 {
        return (1, 1);
    }
    let mut maxwrk = 2 * n + n * ilaenv(1, f.names.0, " ", n, 1, n, 0);
    let minwrk;
    if wantvl {
        minwrk = 4 * n;
        maxwrk = maxwrk.max(2 * n + (n - 1) * ilaenv(1, f.names.1, " ", n, 1, n, -1));
        let hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::Update, n, 1, n);
        maxwrk = maxwrk.max(n + 1).max(n + hswork);
        let lwork_trevc = (f.trevc3_ws)(EigSide::Left, Howmny::Backtransform, n);
        maxwrk = maxwrk.max(n + lwork_trevc);
        maxwrk = maxwrk.max(4 * n);
    } else if wantvr {
        minwrk = 4 * n;
        maxwrk = maxwrk.max(2 * n + (n - 1) * ilaenv(1, f.names.1, " ", n, 1, n, -1));
        let hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::Update, n, 1, n);
        maxwrk = maxwrk.max(n + 1).max(n + hswork);
        let lwork_trevc = (f.trevc3_ws)(EigSide::Right, Howmny::Backtransform, n);
        maxwrk = maxwrk.max(n + lwork_trevc);
        maxwrk = maxwrk.max(4 * n);
    } else {
        minwrk = 3 * n;
        let hswork = (f.hseqr_ws)(SchurJob::Eigenvalues, Compz::NoVectors, n, 1, n);
        maxwrk = maxwrk.max(n + 1).max(n + hswork);
    }
    (maxwrk.max(minwrk), minwrk)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn geev_r<R: RealScalar>(
    jobvl: EigJob,
    jobvr: EigJob,
    n: i32,
    a: &mut Fa<R>,
    lda: i32,
    wr: &mut Fa<R>,
    wi: &mut Fa<R>,
    vl: &mut Fa<R>,
    ldvl: i32,
    vr: &mut Fa<R>,
    ldvr: i32,
    work: &mut Fa<R>,
    f: &RFns<R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let wantvl = jobvl == EigJob::Vectors;
    let wantvr = jobvr == EigJob::Vectors;
    let lwork = work.get_data().len() as i32;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldvl < 1 || (wantvl && ldvl < n) {
        return Err(LapackError::invalid_argument(9, "LDVL is too small"));
    }
    if ldvr < 1 || (wantvr && ldvr < n) {
        return Err(LapackError::invalid_argument(11, "LDVR is too small"));
    }
    let (maxwrk, minwrk) = geev_r_ws(jobvl, jobvr, n, f);
    let as_r = |x: i32| R::from(f64::from(x)).expect("an i32 fits every Float");
    if lwork >= 1 {
        work.get_data_mut()[0] = as_r(maxwrk);
    }
    if lwork < minwrk {
        return Err(LapackError::invalid_argument(
            12,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if n == 0 {
        return Ok(0);
    }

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
    } else if anrm.is_nan() {
        return Err(LapackError::invalid_argument(4, "A contains a NaN"));
    }
    if scalea {
        (f.lascl)(MatrixType::General, 0, 0, anrm, cscale, n, n, a, lda)?;
    }

    // Balance the matrix (Workspace: need N)
    let nu = n as usize;
    let ibal = 0usize;
    let mut scale = wget(work, ibal, nu);
    let (ilo, ihi) = (f.gebal)(BalanceJob::Both, n, a, lda, &mut scale)?;
    wput(work, ibal, &scale, nu);

    // Reduce to upper Hessenberg form (Workspace: need 3*N, prefer 2*N+N*NB)
    let itau = ibal + nu;
    let mut iwrk = itau + nu;
    // every callee's blocking stops depending on the workspace length well below 300 n + 4160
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
        // Want left eigenvectors. Copy Householder vectors to VL
        side = EigSide::Left;
        (f.lacpy)(Some(Uplo::Lower), n, n, a, lda, vl, ldvl);
        // Generate orthogonal matrix in VL
        {
            let tau = wget(work, itau, nu);
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            (f.orghr)(n, ilo, ihi, vl, ldvl, &tau, &mut wk)?;
            wput(work, iwrk, &wk, ldwk(iwrk));
        }
        // Perform QR iteration, accumulating Schur vectors in VL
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
            // Want left and right eigenvectors. Copy Schur vectors to VR
            (f.lacpy)(None, n, n, vl, ldvl, vr, ldvr);
        }
        let _ = side;
    } else if wantvr {
        // Want right eigenvectors. Copy Householder vectors to VR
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
        // Compute eigenvalues only
        iwrk = itau;
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        info = (f.hseqr)(
            SchurJob::Eigenvalues,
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
    let side = if wantvl && wantvr {
        EigSide::Both
    } else if wantvl {
        EigSide::Left
    } else {
        EigSide::Right
    };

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
        let normalize = |v: &mut Fa<R>, ldv: usize, work: &mut Fa<R>, left: bool| -> Result<()> {
            let scale = wget(work, ibal, nu);
            (f.gebak)(
                BalanceJob::Both,
                if left { Side::Left } else { Side::Right },
                n,
                ilo,
                ihi,
                &scale,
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
                            wd[iwrk + k] = x * x + y * y;
                        }
                    }
                    let wv = wget(work, iwrk, nu);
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
            // Undo balancing of left eigenvectors and normalize
            normalize(vl, ldvl as usize, work, true)?;
        }
        if wantvr {
            normalize(vr, ldvr as usize, work, false)?;
        }
    }

    // Undo scaling if necessary
    if scalea && info >= 0 {
        let m = (n - info).max(1);
        let off = info as usize;
        let len = (n - info).max(0) as usize;
        let mut w1 = col2(wr.get_data(), off.min(nu), len);
        (f.lascl)(
            MatrixType::General,
            0,
            0,
            cscale,
            anrm,
            n - info,
            1,
            &mut w1,
            m,
        )?;
        vput(wr.get_data_mut(), off.min(nu), 1, len, &w1);
        let mut w2 = col2(wi.get_data(), off.min(nu), len);
        (f.lascl)(
            MatrixType::General,
            0,
            0,
            cscale,
            anrm,
            n - info,
            1,
            &mut w2,
            m,
        )?;
        vput(wi.get_data_mut(), off.min(nu), 1, len, &w2);
        if info > 0 {
            let l = (ilo - 1).max(0) as usize;
            let mut w3 = col2(wr.get_data(), 0, l);
            (f.lascl)(
                MatrixType::General,
                0,
                0,
                cscale,
                anrm,
                ilo - 1,
                1,
                &mut w3,
                n,
            )?;
            vput(wr.get_data_mut(), 0, 1, l, &w3);
            let mut w4 = col2(wi.get_data(), 0, l);
            (f.lascl)(
                MatrixType::General,
                0,
                0,
                cscale,
                anrm,
                ilo - 1,
                1,
                &mut w4,
                n,
            )?;
            vput(wi.get_data_mut(), 0, 1, l, &w4);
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
    gebak: fn(BalanceJob, Side, i32, i32, i32, &Fa<R>, i32, &mut Fa<T>, i32) -> Result<()>,
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut Fa<T>, i32) -> Result<()>,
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
        gebak: cgebak,
        lascl: clascl,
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
        gebak: zgebak,
        lascl: zlascl,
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
        /// See the module docs.
        pub fn $name(
            jobvl: EigJob,
            jobvr: EigJob,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            w: &mut FortranArray<$t>,
            vl: &mut FortranArray<$t>,
            ldvl: i32,
            vr: &mut FortranArray<$t>,
            ldvr: i32,
            work: &mut FortranArray<$t>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            geev_c(jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr, work, rwork, &$fns())
        }

        /// The workspace length (`LWORK`) the routine performs best with:
        /// the reference's workspace query.
        #[must_use]
        pub fn $size(jobvl: EigJob, jobvr: EigJob, n: i32) -> i32 {
            geev_c_ws(jobvl, jobvr, n, &$fns()).0
        }
    };
}

complex_api!(
    /// Complex Single Precision implementation of `geev`
    cgeev,
    cgeev_work_size,
    Complex<f32>,
    f32,
    c_fns_c
);
complex_api!(
    /// Complex Double Precision implementation of `geev`
    zgeev,
    zgeev_work_size,
    Complex<f64>,
    f64,
    c_fns_z
);

/// `(maxwrk, minwrk)`.
fn geev_c_ws<T: Scalar<Real = R> + Number, R: RealScalar>(
    jobvl: EigJob,
    jobvr: EigJob,
    n: i32,
    f: &CFns<T, R>,
) -> (i32, i32) {
    let wantvl = jobvl == EigJob::Vectors;
    let wantvr = jobvr == EigJob::Vectors;
    if n == 0 {
        return (1, 1);
    }
    let mut maxwrk = n + n * ilaenv(1, f.names.0, " ", n, 1, n, 0);
    let minwrk = 2 * n;
    let hswork;
    if wantvl {
        maxwrk = maxwrk.max(n + (n - 1) * ilaenv(1, f.names.1, " ", n, 1, n, -1));
        let lwork_trevc = (f.trevc3_ws)(EigSide::Left, Howmny::Backtransform, n);
        maxwrk = maxwrk.max(n + lwork_trevc);
        hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::Update, n, 1, n);
    } else if wantvr {
        maxwrk = maxwrk.max(n + (n - 1) * ilaenv(1, f.names.1, " ", n, 1, n, -1));
        let lwork_trevc = (f.trevc3_ws)(EigSide::Right, Howmny::Backtransform, n);
        maxwrk = maxwrk.max(n + lwork_trevc);
        hswork = (f.hseqr_ws)(SchurJob::Schur, Compz::Update, n, 1, n);
    } else {
        hswork = (f.hseqr_ws)(SchurJob::Eigenvalues, Compz::NoVectors, n, 1, n);
    }
    (maxwrk.max(hswork).max(minwrk), minwrk)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn geev_c<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    jobvl: EigJob,
    jobvr: EigJob,
    n: i32,
    a: &mut Fa<T>,
    lda: i32,
    w: &mut Fa<T>,
    vl: &mut Fa<T>,
    ldvl: i32,
    vr: &mut Fa<T>,
    ldvr: i32,
    work: &mut Fa<T>,
    rwork: &mut Fa<R>,
    f: &CFns<T, R>,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let wantvl = jobvl == EigJob::Vectors;
    let wantvr = jobvr == EigJob::Vectors;
    let lwork = work.get_data().len() as i32;
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    if ldvl < 1 || (wantvl && ldvl < n) {
        return Err(LapackError::invalid_argument(8, "LDVL is too small"));
    }
    if ldvr < 1 || (wantvr && ldvr < n) {
        return Err(LapackError::invalid_argument(10, "LDVR is too small"));
    }
    let (maxwrk, minwrk) = geev_c_ws(jobvl, jobvr, n, f);
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    if lwork >= 1 {
        work.get_data_mut()[0] = as_t(maxwrk);
    }
    if lwork < minwrk {
        return Err(LapackError::invalid_argument(
            11,
            "WORK is shorter than the minimum workspace",
        ));
    }
    if n == 0 {
        return Ok(0);
    }
    let nu = n as usize;
    if rwork.get_data().len() < 2 * nu {
        return Err(LapackError::invalid_argument(
            12,
            "RWORK needs 2 * N elements",
        ));
    }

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
    } else if anrm.is_nan() {
        return Err(LapackError::invalid_argument(4, "A contains a NaN"));
    }
    if scalea {
        (f.lascl)(MatrixType::General, 0, 0, anrm, cscale, n, n, a, lda)?;
    }

    // Balance the matrix (CWorkspace: none; RWorkspace: need N)
    let ibal = 0usize;
    let mut scale = vget(rwork.get_data(), ibal, 1, nu);
    let (ilo, ihi) = (f.gebal)(BalanceJob::Both, n, a, lda, &mut scale)?;
    vput(rwork.get_data_mut(), ibal, 1, nu, &scale);

    // Reduce to upper Hessenberg form
    let itau = 0usize;
    let mut iwrk = itau + nu;
    // every callee's blocking stops depending on the workspace length well below 300 n + 4160
    let ldwk = |iwrk: usize| (lwork as usize - iwrk).max(1).min(300 * nu + 4160);
    {
        let mut tau = wget(work, itau, nu);
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        (f.gehrd)(n, ilo, ihi, a, lda, &mut tau, &mut wk)?;
        wput(work, itau, &tau, nu);
        wput(work, iwrk, &wk, ldwk(iwrk));
    }
    let mut info;
    if wantvl {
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
        iwrk = itau;
        let mut wk = wget(work, iwrk, ldwk(iwrk));
        info = (f.hseqr)(
            SchurJob::Eigenvalues,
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
    let side = if wantvl && wantvr {
        EigSide::Both
    } else if wantvl {
        EigSide::Left
    } else {
        EigSide::Right
    };

    // If INFO .NE. 0 from ZHSEQR, then quit
    let irwork = ibal + nu;
    if info == 0 {
        if wantvl || wantvr {
            // Compute left and/or right eigenvectors
            let mut wk = wget(work, iwrk, ldwk(iwrk));
            let mut rw = vget(rwork.get_data(), irwork, 1, nu);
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
            vput(rwork.get_data_mut(), irwork, 1, nu, &rw);
        }
        let normalize = |v: &mut Fa<T>, ldv: usize, rwork: &mut Fa<R>, left: bool| -> Result<()> {
            let scale = vget(rwork.get_data(), ibal, 1, nu);
            (f.gebak)(
                BalanceJob::Both,
                if left { Side::Left } else { Side::Right },
                n,
                ilo,
                ihi,
                &scale,
                n,
                v,
                ldv as i32,
            )?;
            let col = |i: i32| (i - 1) as usize * ldv;
            for i in 1..=n {
                let c = vget(v.get_data(), col(i), 1, nu);
                let scl = one / (f.nrm2)(n, &c, 1);
                // ZDSCAL: scale each component by the real factor.
                for q in 0..nu {
                    let x = v.get_data()[col(i) + q];
                    v.get_data_mut()[col(i) + q] = x.scale_real(scl);
                }
                for k in 0..nu {
                    let x = v.get_data()[col(i) + k];
                    rwork.get_data_mut()[irwork + k] =
                        x.real_part() * x.real_part() + x.imag_part() * x.imag_part();
                }
                let rv = vget(rwork.get_data(), irwork, 1, nu);
                let k = (f.iamax)(n, &rv, 1);
                let vk = v.get_data()[col(i) + (k - 1) as usize];
                let tmp = vk.conjugate().fortran_div(T::from_real(
                    rwork.get_data()[irwork + (k - 1) as usize].sqrt(),
                ));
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
        let m = (n - info).max(1);
        let off = (info as usize).min(nu);
        let len = (n - info).max(0) as usize;
        let mut w1 = col2(w.get_data(), off, len);
        (f.lascl)(
            MatrixType::General,
            0,
            0,
            cscale,
            anrm,
            n - info,
            1,
            &mut w1,
            m,
        )?;
        vput(w.get_data_mut(), off, 1, len, &w1);
        if info > 0 {
            let l = (ilo - 1).max(0) as usize;
            let mut w3 = col2(w.get_data(), 0, l);
            (f.lascl)(
                MatrixType::General,
                0,
                0,
                cscale,
                anrm,
                ilo - 1,
                1,
                &mut w3,
                n,
            )?;
            vput(w.get_data_mut(), 0, 1, l, &w3);
        }
    }
    let _ = &mut info;
    work.get_data_mut()[0] = as_t(maxwrk);
    Ok(info)
}
