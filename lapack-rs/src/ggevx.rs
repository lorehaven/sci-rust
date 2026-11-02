//! Generalized eigenvalue driver with balancing and condition numbers (`ggevx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ggevx` computes the generalized eigenvalues and optionally the left and/or
//! right eigenvectors of a pair `(A, B)`, with optional balancing and
//! reciprocal condition numbers for eigenvalues and eigenvectors.
//!
//! `lwork` is `work.len()`; [`sggevx_work_size`] and friends replace the
//! `LWORK = -1` query. Positive `info` values are returned in
//! [`Ggevx::info`].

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

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gels::lange_max;
use crate::ggbak::{cggbak, dggbak, sggbak, zggbak};
use crate::ggbal::{cggbal, dggbal, sggbal, zggbal};
use crate::ggev::{nb_of, normalise_cplx, normalise_real, set_work};
use crate::gghrd::{cgghrd, dgghrd, sgghrd, zgghrd};
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jsv::{Jsv, laset};
use crate::hgeqz::{chgeqz, dhgeqz, shgeqz, zhgeqz};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lange::{clange, dlange, slange, zlange};
use crate::options::{
    BalanceJob, Compz, EigJob, EigSide, Howmny, Norm, SchurJob, Sense, Side, Trans,
};
use crate::tgevc::{ctgevc, dtgevc, stgevc, ztgevc};
use crate::tgsna::{ctgsna, dtgsna, stgsna, ztgsna};

/// Scalar outputs of `ggevx`.
#[allow(clippy::derive_partial_eq_without_eq)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ggevx<R> {
    /// First row/column of the active window after balancing.
    pub ilo: i32,
    /// Last row/column of the active window after balancing.
    pub ihi: i32,
    /// One-norm of the balanced `A` (rescaled back).
    pub abnrm: R,
    /// One-norm of the balanced `B` (rescaled back).
    pub bbnrm: R,
    /// `0` on success, otherwise as for `ggev`.
    pub info: i32,
}

/// `MINWRK` of the reference.
const fn minwrk_of(real: bool, balanc: BalanceJob, ilv: bool, sense: Sense, n: i32) -> i32 {
    if n == 0 {
        return 1;
    }
    let wantse = matches!(sense, Sense::Eigenvalues);
    let wantsv = matches!(sense, Sense::Subspace);
    let wantsb = matches!(sense, Sense::Both);
    if real {
        let noscl = matches!(balanc, BalanceJob::None | BalanceJob::Permute);
        let mut m = if noscl && !ilv { 2 * n } else { 6 * n };
        if wantse || wantsb {
            m = 10 * n;
        }
        if wantsv || wantsb {
            let w = 2 * n * (n + 4) + 16;
            if w > m {
                m = w;
            }
        }
        m
    } else if wantse {
        4 * n
    } else if wantsv || wantsb {
        2 * n * (n + 1)
    } else {
        2 * n
    }
}

macro_rules! ggevx_real {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $t:ty, $pfx:expr, $ggbal:ident, $gghrd:ident, $hgeqz:ident,
     $tgevc:ident, $tgsna:ident, $ggbak:ident, $lange:ident, $lam:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(balanc: BalanceJob, jobvl: EigJob, jobvr: EigJob, sense: Sense, n: i32) -> i32 {
            if n == 0 {
                return 1;
            }
            let ilv = jobvl == EigJob::Vectors || jobvr == EigJob::Vectors;
            let q = |s: &str| format!("{}{s}", $pfx);
            let mut maxwrk = minwrk_of(true, balanc, ilv, sense, n);
            maxwrk = maxwrk.max(n + n * nb_of(&q("GEQRF"), n, 0));
            maxwrk = maxwrk.max(n + n * nb_of(&q("ORMQR"), n, 0));
            if jobvl == EigJob::Vectors {
                maxwrk = maxwrk.max(n + n * nb_of(&q("ORGQR"), n, 0));
            }
            maxwrk
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            balanc: BalanceJob, jobvl: EigJob, jobvr: EigJob, sense: Sense, n: i32, a: &mut FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32, alphar: &mut FortranArray<$t>, alphai: &mut FortranArray<$t>,
            beta: &mut FortranArray<$t>, vl: &mut FortranArray<$t>, ldvl: i32, vr: &mut FortranArray<$t>, ldvr: i32,
            lscale: &mut FortranArray<$t>, rscale: &mut FortranArray<$t>, rconde: &mut FortranArray<$t>,
            rcondv: &mut FortranArray<$t>, work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
            bwork: &mut [bool],
        ) -> Result<Ggevx<$t>> {
            let ilvl = jobvl == EigJob::Vectors;
            let ilvr = jobvr == EigJob::Vectors;
            let ilv = ilvl || ilvr;
            let wantsn = sense == Sense::None;
            let wantse = sense == Sense::Eigenvalues;
            let wantsb = sense == Sense::Both;
            let lwork = work.get_data().len() as i32;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(5, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(7, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(9, "LDB must be at least max(1, N)");
            } else if ldvl < 1 || (ilvl && ldvl < n) {
                return bad(14, "LDVL is too small");
            } else if ldvr < 1 || (ilvr && ldvr < n) {
                return bad(16, "LDVR is too small");
            }
            let minwrk = minwrk_of(true, balanc, ilv, sense, n);
            let maxwrk = $ws(balanc, jobvl, jobvr, sense, n);
            set_work(work.get_data_mut(), maxwrk);
            if lwork < minwrk {
                return bad(26, "WORK is too short");
            }
            let (zero, one) = (<$t as num_core::Zero>::zero(), <$t as num_core::One>::one());
            let mut out = Ggevx { ilo: 1, ihi: n, abnrm: zero, bbnrm: zero, info: 0 };
            if n == 0 {
                return Ok(out);
            }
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
            let mut wbal = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let (ilo, ihi) = $ggbal(balanc, n, a, lda, b, ldb, lscale, rscale, &mut wbal)?;
            let mut dwork = FortranArray::new(&vec![zero; nu], &[nu]);
            out.abnrm = $lange(Norm::One, n, n, a, lda, &mut dwork);
            if ilascl {
                let mut sc = [out.abnrm];
                <$t as Jsv>::lascl_general(anrmto, anrm, 1, 1, &mut sc, 1)?;
                out.abnrm = sc[0];
            }
            out.bbnrm = $lange(Norm::One, n, n, b, ldb, &mut dwork);
            if ilbscl {
                let mut sc = [out.bbnrm];
                <$t as Jsv>::lascl_general(bnrmto, bnrm, 1, 1, &mut sc, 1)?;
                out.bbnrm = sc[0];
            }
            out.ilo = ilo;
            out.ihi = ihi;
            let irows = ihi + 1 - ilo;
            let full = ilv || !wantsn;
            let icols = if full { n + 1 - ilo } else { irows };
            let iu = irows as usize;
            let offa = (ilo - 1) as usize * (ldau + 1);
            let offb = (ilo - 1) as usize * (ldbu + 1);
            let itau = 0usize;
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
            if full {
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
            // the reference hands hgeqz/tgevc the whole of WORK
            let wl_ = (lwork as usize).min(8 * (n.max(0) as usize) + 16).max(1);
            let mut wwin = FortranArray::new(&work.get_data()[..wl_], &[wl_]);
            let job = if full { SchurJob::Schur } else { SchurJob::Eigenvalues };
            let ierr = $hgeqz(job, cq, cz, n, ilo, ihi, a, lda, b, ldb, alphar, alphai, beta, vl, ldvl, vr, ldvr, &mut wwin)?;
            let mut ok = true;
            if ierr != 0 {
                out.info = if ierr > 0 && ierr <= n {
                    ierr
                } else if ierr > n && ierr <= 2 * n {
                    ierr - n
                } else {
                    n + 1
                };
                ok = false;
            }
            if ok && full {
                if ilv {
                    let side = if ilvl {
                        if ilvr { EigSide::Both } else { EigSide::Left }
                    } else {
                        EigSide::Right
                    };
                    let (_m, ierr) = $tgevc(side, Howmny::Backtransform, &[], n, a, lda, b, ldb, vl, ldvl, vr, ldvr, n, &mut wwin)?;
                    if ierr != 0 {
                        out.info = n + 2;
                        ok = false;
                    }
                }
                if ok && !wantsn {
                    let mut pair = false;
                    for i in 1..=nu {
                        if pair {
                            pair = false;
                            continue;
                        }
                        let mut mm = 1usize;
                        if i < nu && a.get_data()[i + (i - 1) * ldau] != zero {
                            pair = true;
                            mm = 2;
                        }
                        for flag in bwork.iter_mut().take(nu) {
                            *flag = false;
                        }
                        bwork[i - 1] = true;
                        if mm == 2 {
                            bwork[i] = true;
                        }
                        let iwrk = mm * nu + 1;
                        let iwrk1 = iwrk + mm * nu;
                        let w = work.get_data();
                        let mut vlw = FortranArray::new(&w[..mm * nu], &[nu, mm]);
                        let mut vrw = FortranArray::new(&w[iwrk - 1..iwrk - 1 + mm * nu], &[nu, mm]);
                        let tl = w.len() - (iwrk1 - 1);
                        let mut scratch = FortranArray::new(&w[iwrk1 - 1..], &[tl]);
                        if wantse || wantsb {
                            let (_m, ierr) = $tgevc(EigSide::Both, Howmny::Selected, &bwork[..nu], n, a, lda, b, ldb, &mut vlw, n, &mut vrw, n, mm as i32, &mut scratch)?;
                            if ierr != 0 {
                                out.info = n + 2;
                                ok = false;
                                break;
                            }
                        }
                        let mut s_w = FortranArray::new(&rconde.get_data()[i - 1..i - 1 + mm], &[mm]);
                        let mut d_w = FortranArray::new(&rcondv.get_data()[i - 1..i - 1 + mm], &[mm]);
                        let _m = $tgsna(sense, Howmny::Selected, &bwork[..nu], n, a, lda, b, ldb, &vlw, n, &vrw, n, &mut s_w, &mut d_w, mm as i32, &mut scratch, iwork)?;
                        rconde.get_data_mut()[i - 1..i - 1 + mm].copy_from_slice(s_w.get_data());
                        rcondv.get_data_mut()[i - 1..i - 1 + mm].copy_from_slice(d_w.get_data());
                    }
                }
            }
            if ok {
                if ilvl {
                    $ggbak(balanc, Side::Left, n, ilo, ihi, lscale, rscale, n, vl, ldvl)?;
                    normalise_real(vl.get_data_mut(), ldvlu, nu, alphai.get_data(), smlnum);
                }
                if ilvr {
                    $ggbak(balanc, Side::Right, n, ilo, ihi, lscale, rscale, n, vr, ldvr)?;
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
            Ok(out)
        }
    };
}

ggevx_real!(
    /// Real Single Precision implementation of ggevx
    sggevx,
    sggevx_work_size,
    f32,
    "S",
    sggbal,
    sgghrd,
    shgeqz,
    stgevc,
    stgsna,
    sggbak,
    slange,
    slamch
);
ggevx_real!(
    /// Real Double Precision implementation of ggevx
    dggevx,
    dggevx_work_size,
    f64,
    "D",
    dggbal,
    dgghrd,
    dhgeqz,
    dtgevc,
    dtgsna,
    dggbak,
    dlange,
    dlamch
);

macro_rules! ggevx_cplx {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $r:ty, $pfx:expr, $ggbal:ident, $gghrd:ident, $hgeqz:ident,
     $tgevc:ident, $tgsna:ident, $ggbak:ident, $lange:ident, $lam:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(balanc: BalanceJob, jobvl: EigJob, jobvr: EigJob, sense: Sense, n: i32) -> i32 {
            if n == 0 {
                return 1;
            }
            let ilv = jobvl == EigJob::Vectors || jobvr == EigJob::Vectors;
            let q = |s: &str| format!("{}{s}", $pfx);
            let mut maxwrk = minwrk_of(false, balanc, ilv, sense, n);
            maxwrk = maxwrk.max(n + n * nb_of(&q("GEQRF"), n, 0));
            maxwrk = maxwrk.max(n + n * nb_of(&q("UNMQR"), n, 0));
            if jobvl == EigJob::Vectors {
                maxwrk = maxwrk.max(n + n * nb_of(&q("UNGQR"), n, 0));
            }
            maxwrk
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            balanc: BalanceJob, jobvl: EigJob, jobvr: EigJob, sense: Sense, n: i32,
            a: &mut FortranArray<Complex<$r>>, lda: i32, b: &mut FortranArray<Complex<$r>>, ldb: i32,
            alpha: &mut FortranArray<Complex<$r>>, beta: &mut FortranArray<Complex<$r>>,
            vl: &mut FortranArray<Complex<$r>>, ldvl: i32, vr: &mut FortranArray<Complex<$r>>, ldvr: i32,
            lscale: &mut FortranArray<$r>, rscale: &mut FortranArray<$r>, rconde: &mut FortranArray<$r>,
            rcondv: &mut FortranArray<$r>, work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>, bwork: &mut [bool],
        ) -> Result<Ggevx<$r>> {
            type C = Complex<$r>;
            let ilvl = jobvl == EigJob::Vectors;
            let ilvr = jobvr == EigJob::Vectors;
            let ilv = ilvl || ilvr;
            let wantsn = sense == Sense::None;
            let wantse = sense == Sense::Eigenvalues;
            let wantsb = sense == Sense::Both;
            let lwork = work.get_data().len() as i32;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(5, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(7, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(9, "LDB must be at least max(1, N)");
            } else if ldvl < 1 || (ilvl && ldvl < n) {
                return bad(13, "LDVL is too small");
            } else if ldvr < 1 || (ilvr && ldvr < n) {
                return bad(15, "LDVR is too small");
            }
            let minwrk = minwrk_of(false, balanc, ilv, sense, n);
            let maxwrk = $ws(balanc, jobvl, jobvr, sense, n);
            set_work(work.get_data_mut(), maxwrk);
            if lwork < minwrk {
                return bad(25, "WORK is too short");
            }
            let (zero, one) = (<$r as num_core::Zero>::zero(), <$r as num_core::One>::one());
            let (czero, cone) = (C::new(zero, zero), C::new(one, zero));
            let mut out = Ggevx { ilo: 1, ihi: n, abnrm: zero, bbnrm: zero, info: 0 };
            if n == 0 {
                return Ok(out);
            }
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
            let mut wbal = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let (ilo, ihi) = $ggbal(balanc, n, a, lda, b, ldb, lscale, rscale, &mut wbal)?;
            let mut dwork = FortranArray::new(&vec![zero; nu], &[nu]);
            out.abnrm = $lange(Norm::One, n, n, a, lda, &mut dwork);
            if ilascl {
                let mut sc = [out.abnrm];
                <$r as Jsv>::lascl_general(anrmto, anrm, 1, 1, &mut sc, 1)?;
                out.abnrm = sc[0];
            }
            out.bbnrm = $lange(Norm::One, n, n, b, ldb, &mut dwork);
            if ilbscl {
                let mut sc = [out.bbnrm];
                <$r as Jsv>::lascl_general(bnrmto, bnrm, 1, 1, &mut sc, 1)?;
                out.bbnrm = sc[0];
            }
            out.ilo = ilo;
            out.ihi = ihi;
            let irows = ihi + 1 - ilo;
            let full = ilv || !wantsn;
            let icols = if full { n + 1 - ilo } else { irows };
            let iu = irows as usize;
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
            if full {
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
            let wl_ = (lwork as usize).min(8 * (n.max(0) as usize) + 16).max(1);
            let mut wwin = FortranArray::new(&work.get_data()[..wl_], &[wl_]);
            let mut rwrk = FortranArray::new(&vec![zero; rwork.get_data().len().max(6 * nu)], &[rwork.get_data().len().max(6 * nu)]);
            let job = if full { SchurJob::Schur } else { SchurJob::Eigenvalues };
            let ierr = $hgeqz(job, cq, cz, n, ilo, ihi, a, lda, b, ldb, alpha, beta, vl, ldvl, vr, ldvr, &mut wwin, &mut rwrk)?;
            let mut ok = true;
            if ierr != 0 {
                out.info = if ierr > 0 && ierr <= n {
                    ierr
                } else if ierr > n && ierr <= 2 * n {
                    ierr - n
                } else {
                    n + 1
                };
                ok = false;
            }
            if ok && full {
                if ilv {
                    let side = if ilvl {
                        if ilvr { EigSide::Both } else { EigSide::Left }
                    } else {
                        EigSide::Right
                    };
                    $tgevc(side, Howmny::Backtransform, &[], n, a, lda, b, ldb, vl, ldvl, vr, ldvr, n, &mut wwin, &mut rwrk)?;
                }
                if !wantsn {
                    for i in 1..=nu {
                        for flag in bwork.iter_mut().take(nu) {
                            *flag = false;
                        }
                        bwork[i - 1] = true;
                        let iwrk = nu + 1;
                        let iwrk1 = iwrk + nu;
                        let w = work.get_data();
                        let mut vlw = FortranArray::new(&w[..nu], &[nu, 1]);
                        let mut vrw = FortranArray::new(&w[iwrk - 1..iwrk - 1 + nu], &[nu, 1]);
                        let tl = w.len() - (iwrk1 - 1);
                        let mut scratch = FortranArray::new(&w[iwrk1 - 1..], &[tl]);
                        if wantse || wantsb {
                            $tgevc(EigSide::Both, Howmny::Selected, &bwork[..nu], n, a, lda, b, ldb, &mut vlw, n, &mut vrw, n, 1, &mut scratch, &mut rwrk)?;
                        }
                        let mut s_w = FortranArray::new(&rconde.get_data()[i - 1..i], &[1]);
                        let mut d_w = FortranArray::new(&rcondv.get_data()[i - 1..i], &[1]);
                        let _m = $tgsna(sense, Howmny::Selected, &bwork[..nu], n, a, lda, b, ldb, &vlw, n, &vrw, n, &mut s_w, &mut d_w, 1, &mut scratch, iwork)?;
                        rconde.get_data_mut()[i - 1] = s_w.get_data()[0];
                        rcondv.get_data_mut()[i - 1] = d_w.get_data()[0];
                    }
                }
            }
            if ok {
                if ilvl {
                    $ggbak(balanc, Side::Left, n, ilo, ihi, lscale, rscale, n, vl, ldvl)?;
                    normalise_cplx(vl.get_data_mut(), ldvlu, nu, smlnum);
                }
                if ilvr {
                    $ggbak(balanc, Side::Right, n, ilo, ihi, lscale, rscale, n, vr, ldvr)?;
                    normalise_cplx(vr.get_data_mut(), ldvru, nu, smlnum);
                }
            }
            if ilascl {
                <C as Jsv>::lascl_general(anrmto, anrm, n, 1, alpha.get_data_mut(), n)?;
            }
            if ilbscl {
                <C as Jsv>::lascl_general(bnrmto, bnrm, n, 1, beta.get_data_mut(), n)?;
            }
            set_work(work.get_data_mut(), maxwrk);
            Ok(out)
        }
    };
}

ggevx_cplx!(
    /// Complex Single Precision implementation of ggevx
    cggevx,
    cggevx_work_size,
    f32,
    "C",
    cggbal,
    cgghrd,
    chgeqz,
    ctgevc,
    ctgsna,
    cggbak,
    clange,
    slamch
);
ggevx_cplx!(
    /// Complex Double Precision implementation of ggevx
    zggevx,
    zggevx_work_size,
    f64,
    "Z",
    zggbal,
    zgghrd,
    zhgeqz,
    ztgevc,
    ztgsna,
    zggbak,
    zlange,
    dlamch
);
