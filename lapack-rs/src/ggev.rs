//! Generalized eigenvalues and eigenvectors of a matrix pair (`ggev`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ggev` computes the generalized eigenvalues `(alpha, beta)` and, optionally,
//! the left and/or right generalized eigenvectors of a real or complex
//! matrix pair `(A, B)` by balancing, QR-reducing `B`, reducing to
//! Hessenberg-triangular form (`gghrd`), the QZ iteration (`hgeqz`) and
//! `tgevc`, followed by back-transformation (`ggbak`).
//!
//! # Arguments
//! - `jobvl`, `jobvr`: Whether to compute left / right eigenvectors.
//! - `n`, `a`, `lda`, `b`, `ldb`: The pair, overwritten.
//! - `alphar`, `alphai`, `beta` (real) or `alpha`, `beta` (complex): The
//!   eigenvalues `alpha / beta`.
//! - `vl`, `ldvl`, `vr`, `ldvr`: The eigenvectors.
//! - `work`: Workspace; its length is `LWORK` (at least `8 * n` real,
//!   `2 * n` complex). `work(1)` returns the optimal size; `?ggev_work_size`
//!   gives it without running the routine.
//! - `rwork` (complex only): At least `8 * n` entries.
//!
//! # Errors
//! Validates `n` (3), `lda` (5), `ldb` (7), `ldvl` (12 real / 11 complex),
//! `ldvr` (14 / 13) and `work` (16 / 15).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `1 <= i <= n` if the QZ iteration failed
//! (`alpha(i+1..n)` and `beta(i+1..n)` are correct); `Ok(n + 1)` for other
//! QZ failures and `Ok(n + 2)` if `tgevc` failed.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    clippy::items_after_statements,
    clippy::useless_let_if_seq,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_late_init,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_pass_by_ref_mut,
    clippy::manual_swap,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::unnecessary_cast
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gels::lange_max;
use crate::ggbak::{cggbak, dggbak, sggbak, zggbak};
use crate::ggbal::{cggbal, dggbal, sggbal, zggbal};
use crate::gghrd::{cgghrd, dgghrd, sgghrd, zgghrd};
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jsv::{Jsv, laset};
use crate::hgeqz::{chgeqz, dhgeqz, shgeqz, zhgeqz};
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::{BalanceJob, Compz, EigJob, EigSide, Howmny, SchurJob, Side, Trans};
use crate::tgevc::{ctgevc, dtgevc, stgevc, ztgevc};

/// `ILAENV`-based optimal workspace common to both flavours.
pub(crate) fn nb_of(name: &str, n: i32, n4: i32) -> i32 {
    ilaenv(1, name, " ", n, 1, n, n4)
}

/// Overwrites the leading `n` entries of a work slice with an integer.
pub(crate) fn set_work<T: Scalar + Number>(w: &mut [T], v: i32)
where
    T::Real: num_core::NumCast,
{
    if !w.is_empty() {
        w[0] = T::from_real(<T::Real as num_core::NumCast>::from(v).unwrap());
    }
}

macro_rules! ggev_real {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $t:ty, $pfx:expr, $ggbal:ident, $gghrd:ident, $hgeqz:ident,
     $tgevc:ident, $ggbak:ident, $lam:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(n: i32, jobvl: EigJob) -> i32 {
            let q = |s: &str| format!("{}{s}", $pfx);
            let mut maxwrk = 1.max(n * (7 + nb_of(&q("GEQRF"), n, 0)));
            maxwrk = maxwrk.max(n * (7 + nb_of(&q("ORMQR"), n, 0)));
            if jobvl == EigJob::Vectors {
                maxwrk = maxwrk.max(n * (7 + nb_of(&q("ORGQR"), n, -1)));
            }
            maxwrk
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobvl: EigJob, jobvr: EigJob, n: i32, a: &mut FortranArray<$t>, lda: i32, b: &mut FortranArray<$t>,
            ldb: i32, alphar: &mut FortranArray<$t>, alphai: &mut FortranArray<$t>, beta: &mut FortranArray<$t>,
            vl: &mut FortranArray<$t>, ldvl: i32, vr: &mut FortranArray<$t>, ldvr: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            let ilvl = jobvl == EigJob::Vectors;
            let ilvr = jobvr == EigJob::Vectors;
            let ilv = ilvl || ilvr;
            let lwork = work.get_data().len() as i32;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(5, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(7, "LDB must be at least max(1, N)");
            } else if ldvl < 1 || (ilvl && ldvl < n) {
                return bad(12, "LDVL is too small");
            } else if ldvr < 1 || (ilvr && ldvr < n) {
                return bad(14, "LDVR is too small");
            }
            let minwrk = 1.max(8 * n);
            let maxwrk = $ws(n, jobvl);
            set_work(work.get_data_mut(), maxwrk);
            if lwork < minwrk {
                return bad(16, "WORK is too short");
            }
            if n == 0 {
                return Ok(0);
            }
            let (zero, one) = (<$t as num_core::Zero>::zero(), <$t as num_core::One>::one());
            let eps = $lam(MachineParam::Precision);
            let mut smlnum = $lam(MachineParam::SafeMin);
            smlnum = smlnum.sqrt() / eps;
            let bignum = one / smlnum;
            let (nu, ldau, ldbu, ldvlu, ldvru) = (n as usize, lda as usize, ldb as usize, ldvl as usize, ldvr as usize);
            let anrm = lange_max(nu, nu, a.get_data(), ldau);
            let (mut ilascl, mut anrmto) = (false, zero);
            if anrm > zero && anrm < smlnum {
                anrmto = smlnum;
                ilascl = true;
            } else if anrm > bignum {
                anrmto = bignum;
                ilascl = true;
            }
            if ilascl {
                <$t as Jsv>::lascl_general(anrm, anrmto, n, n, a.get_data_mut(), lda)?;
            }
            let bnrm = lange_max(nu, nu, b.get_data(), ldbu);
            let (mut ilbscl, mut bnrmto) = (false, zero);
            if bnrm > zero && bnrm < smlnum {
                bnrmto = smlnum;
                ilbscl = true;
            } else if bnrm > bignum {
                bnrmto = bignum;
                ilbscl = true;
            }
            if ilbscl {
                <$t as Jsv>::lascl_general(bnrm, bnrmto, n, n, b.get_data_mut(), ldb)?;
            }
            // WORK layout: [lscale (n) | rscale (n) | scratch ...]
            let mut ls = FortranArray::new(&vec![zero; nu], &[nu]);
            let mut rs = FortranArray::new(&vec![zero; nu], &[nu]);
            let mut wbal = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let (ilo, ihi) = $ggbal(BalanceJob::Permute, n, a, lda, b, ldb, &mut ls, &mut rs, &mut wbal)?;
            let irows = ihi + 1 - ilo;
            let icols = if ilv { n + 1 - ilo } else { irows };
            let iu = irows as usize;
            let offa = (ilo - 1) as usize * (ldau + 1);
            let offb = (ilo - 1) as usize * (ldbu + 1);
            // tau and the scratch for geqrf/ormqr/orgqr live in WORK after the scale vectors
            let itau = 2 * nu;
            let iwrk = itau + iu;
            {
                let w = work.get_data_mut();
                let (head, wk) = w.split_at_mut(iwrk);
                let tau = &mut head[itau..];
                <$t as Jsv>::geqrf(irows, icols, &mut b.get_data_mut()[offb..], ldb, tau, wk)?;
                <$t as Jsv>::ormqr(Side::Left, Trans::Transpose, irows, icols, irows, &b.get_data()[offb..], ldb, tau, &mut a.get_data_mut()[offa..], lda, wk)?;
                if ilvl {
                    laset('A', nu, nu, zero, one, vl.get_data_mut(), 0, ldvlu);
                    if irows > 1 {
                        let m1 = iu - 1;
                        for j in 0..m1 {
                            for i in j..m1 {
                                let src = (ilo as usize + i) + (ilo as usize - 1 + j) * ldbu;
                                let dst = (ilo as usize + i) + (ilo as usize - 1 + j) * ldvlu;
                                vl.get_data_mut()[dst] = b.get_data()[src];
                            }
                        }
                    }
                    let offvl = (ilo - 1) as usize * (ldvlu + 1);
                    <$t as Jsv>::orgqr(irows, irows, irows, &mut vl.get_data_mut()[offvl..], ldvl, tau, wk)?;
                }
            }
            if ilvr {
                laset('A', nu, nu, zero, one, vr.get_data_mut(), 0, ldvru);
            }
            let cq = if ilvl { Compz::Update } else { Compz::NoVectors };
            let cz = if ilvr { Compz::Update } else { Compz::NoVectors };
            if ilv {
                $gghrd(cq, cz, n, ilo, ihi, a, lda, b, ldb, vl, ldvl, vr, ldvr)?;
            } else {
                let mut ab = block(a.get_data(), offa, ldau, iu, iu);
                let mut bb = block(b.get_data(), offb, ldbu, iu, iu);
                let mut dq = FortranArray::new(&[zero], &[1, 1]);
                let mut dz = FortranArray::new(&[zero], &[1, 1]);
                $gghrd(Compz::NoVectors, Compz::NoVectors, irows, 1, irows, &mut ab, irows.max(1), &mut bb, irows.max(1), &mut dq, 1, &mut dz, 1)?;
                put_block(a.get_data_mut(), offa, ldau, iu, iu, &ab);
                put_block(b.get_data_mut(), offb, ldbu, iu, iu, &bb);
            }
            // WORK(ITAU:) is the scratch of hgeqz / tgevc
            let wlen = ((lwork as usize) - itau).min(300 * (n.max(0) as usize) + 4160);
            let mut wwin = FortranArray::new(&work.get_data()[itau..itau + wlen], &[wlen]);
            let job = if ilv { SchurJob::Schur } else { SchurJob::Eigenvalues };
            let ierr = $hgeqz(job, cq, cz, n, ilo, ihi, a, lda, b, ldb, alphar, alphai, beta, vl, ldvl, vr, ldvr, &mut wwin)?;
            let mut info = 0;
            let mut ok = true;
            if ierr != 0 {
                info = if ierr > 0 && ierr <= n {
                    ierr
                } else if ierr > n && ierr <= 2 * n {
                    ierr - n
                } else {
                    n + 1
                };
                ok = false;
            }
            if ok && ilv {
                let side = if ilvl {
                    if ilvr { EigSide::Both } else { EigSide::Left }
                } else {
                    EigSide::Right
                };
                let (_m, ierr) = $tgevc(side, Howmny::Backtransform, &[], n, a, lda, b, ldb, vl, ldvl, vr, ldvr, n, &mut wwin)?;
                if ierr != 0 {
                    info = n + 2;
                    ok = false;
                }
            }
            if ok && ilv {
                if ilvl {
                    $ggbak(BalanceJob::Permute, Side::Left, n, ilo, ihi, &ls, &rs, n, vl, ldvl)?;
                    normalise_real(vl.get_data_mut(), ldvlu, nu, alphai.get_data(), smlnum);
                }
                if ilvr {
                    $ggbak(BalanceJob::Permute, Side::Right, n, ilo, ihi, &ls, &rs, n, vr, ldvr)?;
                    normalise_real(vr.get_data_mut(), ldvru, nu, alphai.get_data(), smlnum);
                }
            }
            if ilascl {
                <$t as Jsv>::lascl_general(anrmto, anrm, n, 1, alphar.get_data_mut(), n)?;
                <$t as Jsv>::lascl_general(anrmto, anrm, n, 1, alphai.get_data_mut(), n)?;
            }
            if ilbscl {
                <$t as Jsv>::lascl_general(bnrmto, bnrm, n, 1, beta.get_data_mut(), n)?;
            }
            set_work(work.get_data_mut(), maxwrk);
            Ok(info)
        }
    };
}

/// Normalises each (pair of) eigenvector column(s) to unit max norm.
pub(crate) fn normalise_real<R: RealScalar>(
    v: &mut [R],
    ld: usize,
    n: usize,
    alphai: &[R],
    smlnum: R,
) {
    let (zero, one) = (R::zero(), R::one());
    for jc in 0..n {
        if alphai[jc] < zero {
            continue;
        }
        let mut temp = zero;
        if alphai[jc] == zero {
            for jr in 0..n {
                temp = temp.gmax(v[jr + jc * ld].abs());
            }
        } else {
            for jr in 0..n {
                temp = temp.gmax(v[jr + jc * ld].abs() + v[jr + (jc + 1) * ld].abs());
            }
        }
        if temp < smlnum {
            continue;
        }
        temp = one / temp;
        if alphai[jc] == zero {
            for jr in 0..n {
                v[jr + jc * ld] = v[jr + jc * ld] * temp;
            }
        } else {
            for jr in 0..n {
                v[jr + jc * ld] = v[jr + jc * ld] * temp;
                v[jr + (jc + 1) * ld] = v[jr + (jc + 1) * ld] * temp;
            }
        }
    }
}

ggev_real!(
    /// Real Single Precision implementation of ggev
    sggev,
    sggev_work_size,
    f32,
    "S",
    sggbal,
    sgghrd,
    shgeqz,
    stgevc,
    sggbak,
    slamch
);
ggev_real!(
    /// Real Double Precision implementation of ggev
    dggev,
    dggev_work_size,
    f64,
    "D",
    dggbal,
    dgghrd,
    dhgeqz,
    dtgevc,
    dggbak,
    dlamch
);

macro_rules! ggev_cplx {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $r:ty, $pfx:expr, $ggbal:ident, $gghrd:ident, $hgeqz:ident,
     $tgevc:ident, $ggbak:ident, $lam:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(n: i32, jobvl: EigJob) -> i32 {
            let q = |s: &str| format!("{}{s}", $pfx);
            let mut lwkopt = 1.max(n + n * nb_of(&q("GEQRF"), n, 0));
            lwkopt = lwkopt.max(n + n * nb_of(&q("UNMQR"), n, 0));
            if jobvl == EigJob::Vectors {
                lwkopt = lwkopt.max(n + n * nb_of(&q("UNGQR"), n, -1));
            }
            lwkopt
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobvl: EigJob, jobvr: EigJob, n: i32, a: &mut FortranArray<Complex<$r>>, lda: i32,
            b: &mut FortranArray<Complex<$r>>, ldb: i32, alpha: &mut FortranArray<Complex<$r>>,
            beta: &mut FortranArray<Complex<$r>>, vl: &mut FortranArray<Complex<$r>>, ldvl: i32,
            vr: &mut FortranArray<Complex<$r>>, ldvr: i32, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            type C = Complex<$r>;
            let ilvl = jobvl == EigJob::Vectors;
            let ilvr = jobvr == EigJob::Vectors;
            let ilv = ilvl || ilvr;
            let lwork = work.get_data().len() as i32;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(3, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(5, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(7, "LDB must be at least max(1, N)");
            } else if ldvl < 1 || (ilvl && ldvl < n) {
                return bad(11, "LDVL is too small");
            } else if ldvr < 1 || (ilvr && ldvr < n) {
                return bad(13, "LDVR is too small");
            }
            let lwkmin = 1.max(2 * n);
            let lwkopt = $ws(n, jobvl);
            set_work(work.get_data_mut(), lwkopt);
            if lwork < lwkmin {
                return bad(15, "WORK is too short");
            }
            if (rwork.get_data().len() as i32) < 8 * n {
                return bad(17, "RWORK must have at least 8*N entries");
            }
            if n == 0 {
                return Ok(0);
            }
            let (zero, one) = (<$r as num_core::Zero>::zero(), <$r as num_core::One>::one());
            let (czero, cone) = (C::new(zero, zero), C::new(one, zero));
            let eps = $lam(MachineParam::Eps) * $lam(MachineParam::Base);
            let mut smlnum = $lam(MachineParam::SafeMin);
            smlnum = smlnum.sqrt() / eps;
            let bignum = one / smlnum;
            let (nu, ldau, ldbu, ldvlu, ldvru) = (n as usize, lda as usize, ldb as usize, ldvl as usize, ldvr as usize);
            let anrm = lange_max(nu, nu, a.get_data(), ldau);
            let (mut ilascl, mut anrmto) = (false, zero);
            if anrm > zero && anrm < smlnum {
                anrmto = smlnum;
                ilascl = true;
            } else if anrm > bignum {
                anrmto = bignum;
                ilascl = true;
            }
            if ilascl {
                <C as Jsv>::lascl_general(anrm, anrmto, n, n, a.get_data_mut(), lda)?;
            }
            let bnrm = lange_max(nu, nu, b.get_data(), ldbu);
            let (mut ilbscl, mut bnrmto) = (false, zero);
            if bnrm > zero && bnrm < smlnum {
                bnrmto = smlnum;
                ilbscl = true;
            } else if bnrm > bignum {
                bnrmto = bignum;
                ilbscl = true;
            }
            if ilbscl {
                <C as Jsv>::lascl_general(bnrm, bnrmto, n, n, b.get_data_mut(), ldb)?;
            }
            // RWORK layout: [lscale (n) | rscale (n) | scratch]
            let mut ls = FortranArray::new(&vec![zero; nu], &[nu]);
            let mut rs = FortranArray::new(&vec![zero; nu], &[nu]);
            let mut wbal = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let (ilo, ihi) = $ggbal(BalanceJob::Permute, n, a, lda, b, ldb, &mut ls, &mut rs, &mut wbal)?;
            let irows = ihi + 1 - ilo;
            let icols = if ilv { n + 1 - ilo } else { irows };
            let (iu, _icu) = (irows as usize, icols as usize);
            let offa = (ilo - 1) as usize * (ldau + 1);
            let offb = (ilo - 1) as usize * (ldbu + 1);
            let itau = 0usize;
            let iwrk = itau + iu;
            {
                let w = work.get_data_mut();
                let (head, wk) = w.split_at_mut(iwrk);
                let tau = &mut head[itau..];
                <C as Jsv>::geqrf(irows, icols, &mut b.get_data_mut()[offb..], ldb, tau, wk)?;
                <C as Jsv>::ormqr(Side::Left, Trans::ConjugateTranspose, irows, icols, irows, &b.get_data()[offb..], ldb, tau, &mut a.get_data_mut()[offa..], lda, wk)?;
                if ilvl {
                    laset('A', nu, nu, czero, cone, vl.get_data_mut(), 0, ldvlu);
                    if irows > 1 {
                        let m1 = iu - 1;
                        for j in 0..m1 {
                            for i in j..m1 {
                                let src = (ilo as usize + i) + (ilo as usize - 1 + j) * ldbu;
                                let dst = (ilo as usize + i) + (ilo as usize - 1 + j) * ldvlu;
                                vl.get_data_mut()[dst] = b.get_data()[src];
                            }
                        }
                    }
                    let offvl = (ilo - 1) as usize * (ldvlu + 1);
                    <C as Jsv>::orgqr(irows, irows, irows, &mut vl.get_data_mut()[offvl..], ldvl, tau, wk)?;
                }
            }
            if ilvr {
                laset('A', nu, nu, czero, cone, vr.get_data_mut(), 0, ldvru);
            }
            let cq = if ilvl { Compz::Update } else { Compz::NoVectors };
            let cz = if ilvr { Compz::Update } else { Compz::NoVectors };
            if ilv {
                $gghrd(cq, cz, n, ilo, ihi, a, lda, b, ldb, vl, ldvl, vr, ldvr)?;
            } else {
                let mut ab = block(a.get_data(), offa, ldau, iu, iu);
                let mut bb = block(b.get_data(), offb, ldbu, iu, iu);
                let mut dq = FortranArray::new(&[czero], &[1, 1]);
                let mut dz = FortranArray::new(&[czero], &[1, 1]);
                $gghrd(Compz::NoVectors, Compz::NoVectors, irows, 1, irows, &mut ab, irows.max(1), &mut bb, irows.max(1), &mut dq, 1, &mut dz, 1)?;
                put_block(a.get_data_mut(), offa, ldau, iu, iu, &ab);
                put_block(b.get_data_mut(), offb, ldbu, iu, iu, &bb);
            }
            let wlen = (lwork as usize - itau).min(300 * (n.max(0) as usize) + 4160);
            let mut wwin = FortranArray::new(&work.get_data()[itau..itau + wlen], &[wlen]);
            let mut rwrk = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let job = if ilv { SchurJob::Schur } else { SchurJob::Eigenvalues };
            let ierr = $hgeqz(job, cq, cz, n, ilo, ihi, a, lda, b, ldb, alpha, beta, vl, ldvl, vr, ldvr, &mut wwin, &mut rwrk)?;
            let mut info = 0;
            let mut ok = true;
            if ierr != 0 {
                info = if ierr > 0 && ierr <= n {
                    ierr
                } else if ierr > n && ierr <= 2 * n {
                    ierr - n
                } else {
                    n + 1
                };
                ok = false;
            }
            if ok && ilv {
                let side = if ilvl {
                    if ilvr { EigSide::Both } else { EigSide::Left }
                } else {
                    EigSide::Right
                };
                $tgevc(side, Howmny::Backtransform, &[], n, a, lda, b, ldb, vl, ldvl, vr, ldvr, n, &mut wwin, &mut rwrk)?;
            }
            if ok && ilv {
                if ilvl {
                    $ggbak(BalanceJob::Permute, Side::Left, n, ilo, ihi, &ls, &rs, n, vl, ldvl)?;
                    normalise_cplx(vl.get_data_mut(), ldvlu, nu, smlnum);
                }
                if ilvr {
                    $ggbak(BalanceJob::Permute, Side::Right, n, ilo, ihi, &ls, &rs, n, vr, ldvr)?;
                    normalise_cplx(vr.get_data_mut(), ldvru, nu, smlnum);
                }
            }
            if ilascl {
                <C as Jsv>::lascl_general(anrmto, anrm, n, 1, alpha.get_data_mut(), n)?;
            }
            if ilbscl {
                <C as Jsv>::lascl_general(bnrmto, bnrm, n, 1, beta.get_data_mut(), n)?;
            }
            set_work(work.get_data_mut(), lwkopt);
            Ok(info)
        }
    };
}

/// Normalises each complex eigenvector column so its `CABS1` maximum is one.
pub(crate) fn normalise_cplx<R: RealScalar>(v: &mut [Complex<R>], ld: usize, n: usize, smlnum: R)
where
    Complex<R>: Scalar<Real = R> + Number,
{
    let (zero, one) = (R::zero(), R::one());
    for jc in 0..n {
        let mut temp = zero;
        for jr in 0..n {
            temp = temp.gmax(v[jr + jc * ld].abs1());
        }
        if temp < smlnum {
            continue;
        }
        temp = one / temp;
        for jr in 0..n {
            v[jr + jc * ld] = v[jr + jc * ld] * Complex::new(temp, zero);
        }
    }
}

ggev_cplx!(
    /// Complex Single Precision implementation of ggev
    cggev,
    cggev_work_size,
    f32,
    "C",
    cggbal,
    cgghrd,
    chgeqz,
    ctgevc,
    cggbak,
    slamch
);
ggev_cplx!(
    /// Complex Double Precision implementation of ggev
    zggev,
    zggev_work_size,
    f64,
    "Z",
    zggbal,
    zgghrd,
    zhgeqz,
    ztgevc,
    zggbak,
    dlamch
);
