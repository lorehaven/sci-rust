//! Generalized eigenvalues and eigenvectors of a matrix pair (`ggev3`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ggev3` computes the generalized eigenvalues `(alpha, beta)` and, optionally,
//! the left and/or right generalized eigenvectors of a real or complex
//! matrix pair `(A, B)` by balancing, QR-reducing `B`, reducing to
//! Hessenberg-triangular form (`gghd3`), the QZ iteration (`laqz0`) and
//! `tgevc`, followed by back-transformation (`ggbak`).
//!
//! # Arguments
//! - `jobvl`, `jobvr`: Whether to compute left / right eigenvectors.
//! - `n`, `a`, `lda`, `b`, `ldb`: The pair, overwritten.
//! - `alphar`, `alphai`, `beta` (real) or `alpha`, `beta` (complex): The
//!   eigenvalues `alpha / beta`.
//! - `vl`, `ldvl`, `vr`, `ldvr`: The eigenvectors.
//! - `work`: Workspace; its length is `LWORK` (at least `8 * n` real,
//!   `2 * n` complex). `work(1)` returns the optimal size; `?ggev3_work_size`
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

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::gels::lange_max;
use crate::geqrf::{cgeqrf_work_size, dgeqrf_work_size, sgeqrf_work_size, zgeqrf_work_size};
use crate::ggbak::{cggbak, dggbak, sggbak, zggbak};
use crate::ggbal::{cggbal, dggbal, sggbal, zggbal};
use crate::ggev::{nb_of, normalise_cplx, normalise_real, set_work};
use crate::gghd3::{
    cgghd3, cgghd3_work_size, dgghd3, dgghd3_work_size, sgghd3, sgghd3_work_size, zgghd3,
    zgghd3_work_size,
};
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jsv::{Jsv, laset};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::laqz::{dlaqz0, dlaqz0_work_size, slaqz0, slaqz0_work_size};
use crate::laqz_complex::{claqz0, claqz0_work_size, zlaqz0, zlaqz0_work_size};
use crate::options::{BalanceJob, Compz, EigJob, EigSide, Howmny, SchurJob, Side, Trans};
use crate::orgqr::{cungqr_work_size, dorgqr_work_size, sorgqr_work_size, zungqr_work_size};
use crate::tgevc::{ctgevc, dtgevc, stgevc, ztgevc};

/// `ORMQR` / `UNMQR` workspace query for `('L', 'T' / 'C', n, n, n)`.
fn ormqr_query(name: &str, n: i32) -> i32 {
    let nb = 64.min(nb_of(name, n, -1));
    n * nb + 65 * nb
}

macro_rules! ggev3_real {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $t:ty, $pfx:expr, $ggbal:ident, $gghd3:ident, $gws:ident, $laqz0:ident, $lws:ident,
     $tgevc:ident, $ggbak:ident, $lam:ident, $geqrf_ws:ident, $orgqr_ws:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(jobvl: EigJob, jobvr: EigJob, n: i32) -> i32 {
            if n == 0 {
                return 1;
            }
            let ilv = jobvl == EigJob::Vectors || jobvr == EigJob::Vectors;
            let lwkmin = 1.max(8 * n);
            let mut lwkopt = lwkmin.max(3 * n + $geqrf_ws(n, n));
            lwkopt = lwkopt.max(3 * n + ormqr_query(concat!($pfx, "ORMQR"), n));
            if jobvl == EigJob::Vectors {
                lwkopt = lwkopt.max(3 * n + $orgqr_ws(n, n, n));
            }
            let cq = if jobvl == EigJob::Vectors { Compz::Update } else { Compz::NoVectors };
            let cz = if jobvr == EigJob::Vectors { Compz::Update } else { Compz::NoVectors };
            lwkopt = lwkopt.max(3 * n + $gws(n, 1, n));
            let job = if ilv { SchurJob::Schur } else { SchurJob::Eigenvalues };
            lwkopt.max(2 * n + $lws(job, cq, cz, n, 1, n))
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
            let maxwrk = $ws(jobvl, jobvr, n);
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
            let iwrk_h = itau + iu;
            let wlen_h = (lwork as usize) - iwrk_h;
            let mut gw = FortranArray::new(&work.get_data()[iwrk_h..iwrk_h + wlen_h], &[wlen_h]);
            if ilv {
                $gghd3(cq, cz, n, ilo, ihi, a, lda, b, ldb, vl, ldvl, vr, ldvr, &mut gw)?;
            } else {
                let mut ab = block(a.get_data(), offa, ldau, iu, iu);
                let mut bb = block(b.get_data(), offb, ldbu, iu, iu);
                let mut dq = FortranArray::new(&[zero], &[1, 1]);
                let mut dz = FortranArray::new(&[zero], &[1, 1]);
                $gghd3(Compz::NoVectors, Compz::NoVectors, irows, 1, irows, &mut ab, irows.max(1), &mut bb, irows.max(1), &mut dq, 1, &mut dz, 1, &mut gw)?;
                put_block(a.get_data_mut(), offa, ldau, iu, iu, &ab);
                put_block(b.get_data_mut(), offb, ldbu, iu, iu, &bb);
            }
            work.get_data_mut()[iwrk_h..iwrk_h + wlen_h].copy_from_slice(gw.get_data());
            // WORK(ITAU:) is the scratch of laqz0 / tgevc
            let wlen = (lwork as usize) - itau;
            let mut wwin = FortranArray::new(&work.get_data()[itau..itau + wlen], &[wlen]);
            let job = if ilv { SchurJob::Schur } else { SchurJob::Eigenvalues };
            let ierr = $laqz0(job, cq, cz, n, ilo, ihi, a, lda, b, ldb, alphar, alphai, beta, vl, ldvl, vr, ldvr, &mut wwin, 0)?;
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

macro_rules! ggev3_cplx {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $r:ty, $pfx:expr, $ggbal:ident, $gghd3:ident, $gws:ident, $laqz0:ident, $lws:ident,
     $tgevc:ident, $ggbak:ident, $lam:ident, $geqrf_ws:ident, $orgqr_ws:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(jobvl: EigJob, jobvr: EigJob, n: i32) -> i32 {
            if n == 0 {
                return 1;
            }
            let ilv = jobvl == EigJob::Vectors || jobvr == EigJob::Vectors;
            let lwkmin = 1.max(2 * n);
            let mut lwkopt = lwkmin.max(n + $geqrf_ws(n, n));
            lwkopt = lwkopt.max(n + ormqr_query(concat!($pfx, "UNMQR"), n));
            if jobvl == EigJob::Vectors {
                lwkopt = lwkopt.max(n + $orgqr_ws(n, n, n));
            }
            let cq = if jobvl == EigJob::Vectors { Compz::Update } else { Compz::NoVectors };
            let cz = if jobvr == EigJob::Vectors { Compz::Update } else { Compz::NoVectors };
            lwkopt = lwkopt.max(n + $gws(n, 1, n));
            let job = if ilv { SchurJob::Schur } else { SchurJob::Eigenvalues };
            lwkopt.max(n + $lws(job, cq, cz, n, 1, n))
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
            let lwkopt = $ws(jobvl, jobvr, n);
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
            let iwrk_h = itau + iu;
            let wlen_h = (lwork as usize) - iwrk_h;
            let mut gw = FortranArray::new(&work.get_data()[iwrk_h..iwrk_h + wlen_h], &[wlen_h]);
            if ilv {
                $gghd3(cq, cz, n, ilo, ihi, a, lda, b, ldb, vl, ldvl, vr, ldvr, &mut gw)?;
            } else {
                let mut ab = block(a.get_data(), offa, ldau, iu, iu);
                let mut bb = block(b.get_data(), offb, ldbu, iu, iu);
                let mut dq = FortranArray::new(&[czero], &[1, 1]);
                let mut dz = FortranArray::new(&[czero], &[1, 1]);
                $gghd3(Compz::NoVectors, Compz::NoVectors, irows, 1, irows, &mut ab, irows.max(1), &mut bb, irows.max(1), &mut dq, 1, &mut dz, 1, &mut gw)?;
                put_block(a.get_data_mut(), offa, ldau, iu, iu, &ab);
                put_block(b.get_data_mut(), offb, ldbu, iu, iu, &bb);
            }
            work.get_data_mut()[iwrk_h..iwrk_h + wlen_h].copy_from_slice(gw.get_data());
            let wlen = lwork as usize - itau;
            let mut wwin = FortranArray::new(&work.get_data()[itau..itau + wlen], &[wlen]);
            let mut rwrk = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let job = if ilv { SchurJob::Schur } else { SchurJob::Eigenvalues };
            let ierr = $laqz0(job, cq, cz, n, ilo, ihi, a, lda, b, ldb, alpha, beta, vl, ldvl, vr, ldvr, &mut wwin, 0)?;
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

ggev3_real!(
    /// Real Single Precision implementation of ggev3
    sggev3,
    sggev3_work_size,
    f32,
    "S",
    sggbal,
    sgghd3,
    sgghd3_work_size,
    slaqz0,
    slaqz0_work_size,
    stgevc,
    sggbak,
    slamch,
    sgeqrf_work_size,
    sorgqr_work_size
);
ggev3_real!(
    /// Real Double Precision implementation of ggev3
    dggev3,
    dggev3_work_size,
    f64,
    "D",
    dggbal,
    dgghd3,
    dgghd3_work_size,
    dlaqz0,
    dlaqz0_work_size,
    dtgevc,
    dggbak,
    dlamch,
    dgeqrf_work_size,
    dorgqr_work_size
);
ggev3_cplx!(
    /// Complex Single Precision implementation of ggev3
    cggev3,
    cggev3_work_size,
    f32,
    "C",
    cggbal,
    cgghd3,
    cgghd3_work_size,
    claqz0,
    claqz0_work_size,
    ctgevc,
    cggbak,
    slamch,
    cgeqrf_work_size,
    cungqr_work_size
);
ggev3_cplx!(
    /// Complex Double Precision implementation of ggev3
    zggev3,
    zggev3_work_size,
    f64,
    "Z",
    zggbal,
    zgghd3,
    zgghd3_work_size,
    zlaqz0,
    zlaqz0_work_size,
    ztgevc,
    zggbak,
    dlamch,
    zgeqrf_work_size,
    zungqr_work_size
);
