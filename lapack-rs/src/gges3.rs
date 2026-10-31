//! Generalized Schur factorization of a matrix pair with optional eigenvalue
//! ordering (`gges3`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gges3` computes, for a pair `(A, B)`, the generalized eigenvalues, the
//! generalized (real / complex) Schur form `(S, T)` and, optionally, the left
//! and right Schur vectors `VSL`, `VSR`, so that `A = VSL·S·VSRᴴ`,
//! `B = VSL·T·VSRᴴ`. With `sort = Sorted` the eigenvalues for which `selctg`
//! is true are ordered to the top (via [`crate::tgsen`]).
//!
//! # Arguments
//! - `jobvsl`, `jobvsr`: Whether to compute the Schur vectors.
//! - `sort`, `selctg`: Ordering request and the selection function
//!   (`(alphar, alphai, beta)` for real, `(alpha, beta)` for complex).
//! - `n`, `a`, `lda`, `b`, `ldb`: The pair, overwritten by `(S, T)`.
//! - `alphar`, `alphai`, `beta` (real) / `alpha`, `beta` (complex): The
//!   eigenvalues.
//! - `vsl`, `ldvsl`, `vsr`, `ldvsr`: The Schur vectors.
//! - `work`: Workspace; its length is `LWORK` (at least `max(8n, 6n + 16)`
//!   real, `2n` complex); `?gges3_work_size` gives the optimal size.
//! - `rwork` (complex): At least `8 * n` entries. `bwork`: `n` flags.
//!
//! # Errors
//! Validates `n` (5), `lda` (7), `ldb` (9), `ldvsl`, `ldvsr`, `work`.
//!
//! # Returns
//! `(sdim, info)`: the number of selected eigenvalues, and `0`, `1..=n`
//! (QZ failure), `n + 1`, `n + 2` (selection not preserved by rounding) or
//! `n + 3` (reordering failed).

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
    clippy::needless_range_loop,
    clippy::manual_swap,
    clippy::float_cmp,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::manual_memcpy,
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
use crate::gges::scale_vec;
use crate::ggev::{nb_of, set_work};
use crate::gghd3::{
    cgghd3, cgghd3_work_size, dgghd3, dgghd3_work_size, sgghd3, sgghd3_work_size, zgghd3,
    zgghd3_work_size,
};
use crate::helpers::jsv::{Jsv, laset};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::laqz::{dlaqz0, dlaqz0_work_size, slaqz0, slaqz0_work_size};
use crate::laqz_complex::{claqz0, claqz0_work_size, zlaqz0, zlaqz0_work_size};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{BalanceJob, Compz, EigJob, MatrixType, SchurJob, Side, SortEig, Trans};
use crate::orgqr::{cungqr_work_size, dorgqr_work_size, sorgqr_work_size, zungqr_work_size};
use crate::tgsen::{ctgsen, dtgsen, stgsen, ztgsen};

/// `ORMQR` / `UNMQR` workspace query for `('L', 'T' / 'C', n, n, n)`.
fn ormqr_query(name: &str, n: i32) -> i32 {
    let nb = 64.min(nb_of(name, n, -1));
    n * nb + 65 * nb
}

macro_rules! gges3_real {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $t:ty, $pfx:expr, $ggbal:ident, $gghd3:ident, $gws:ident, $laqz0:ident, $lws:ident,
     $tgsen:ident, $ggbak:ident, $lascl:ident, $lam:ident, $geqrf_ws:ident, $orgqr_ws:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(jobvsl: EigJob, jobvsr: EigJob, sort: SortEig, n: i32) -> i32 {
            if n == 0 {
                return 1;
            }
            let lwkmin = 6 * n + 16;
            let mut lwkopt = lwkmin.max(3 * n + $geqrf_ws(n, n));
            lwkopt = lwkopt.max(3 * n + ormqr_query(concat!($pfx, "ORMQR"), n));
            if jobvsl == EigJob::Vectors {
                lwkopt = lwkopt.max(3 * n + $orgqr_ws(n, n, n));
            }
            let cq = if jobvsl == EigJob::Vectors { Compz::Update } else { Compz::NoVectors };
            let cz = if jobvsr == EigJob::Vectors { Compz::Update } else { Compz::NoVectors };
            lwkopt = lwkopt.max(3 * n + $gws(n, 1, n));
            lwkopt = lwkopt.max(2 * n + $lws(SchurJob::Schur, cq, cz, n, 1, n));
            if sort == SortEig::Sorted {
                lwkopt = lwkopt.max(2 * n + 4 * n + 16);
            }
            lwkopt
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobvsl: EigJob, jobvsr: EigJob, sort: SortEig, selctg: &mut dyn FnMut($t, $t, $t) -> bool, n: i32,
            a: &mut FortranArray<$t>, lda: i32, b: &mut FortranArray<$t>, ldb: i32, alphar: &mut FortranArray<$t>,
            alphai: &mut FortranArray<$t>, beta: &mut FortranArray<$t>, vsl: &mut FortranArray<$t>, ldvsl: i32,
            vsr: &mut FortranArray<$t>, ldvsr: i32, work: &mut FortranArray<$t>, bwork: &mut [bool],
        ) -> Result<(i32, i32)> {
            let ilvsl = jobvsl == EigJob::Vectors;
            let ilvsr = jobvsr == EigJob::Vectors;
            let wantst = sort == SortEig::Sorted;
            let lwork = work.get_data().len() as i32;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(5, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(7, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(9, "LDB must be at least max(1, N)");
            } else if ldvsl < 1 || (ilvsl && ldvsl < n) {
                return bad(15, "LDVSL is too small");
            } else if ldvsr < 1 || (ilvsr && ldvsr < n) {
                return bad(17, "LDVSR is too small");
            }
            let minwrk = if n > 0 { 6 * n + 16 } else { 1 };
            let maxwrk = $ws(jobvsl, jobvsr, sort, n);
            set_work(work.get_data_mut(), maxwrk);
            if lwork < minwrk {
                return bad(19, "WORK is too short");
            }
            if (bwork.len() as i32) < n {
                return bad(20, "BWORK is too short");
            }
            if n == 0 {
                return Ok((0, 0));
            }
            let (zero, one) = (<$t as num_core::Zero>::zero(), <$t as num_core::One>::one());
            let eps = $lam(MachineParam::Precision);
            let safmin = $lam(MachineParam::SafeMin);
            let safmax = one / safmin;
            let smlnum = safmin.sqrt() / eps;
            let bignum = one / smlnum;
            let (nu, ldau, ldbu, ldvlu, ldvru) = (n as usize, lda as usize, ldb as usize, ldvsl as usize, ldvsr as usize);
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
                $lascl(MatrixType::General, 0, 0, anrm, anrmto, n, n, a, lda)?;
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
                $lascl(MatrixType::General, 0, 0, bnrm, bnrmto, n, n, b, ldb)?;
            }
            let mut ls = FortranArray::new(&vec![zero; nu], &[nu]);
            let mut rs = FortranArray::new(&vec![zero; nu], &[nu]);
            let mut wbal = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let (ilo, ihi) = $ggbal(BalanceJob::Permute, n, a, lda, b, ldb, &mut ls, &mut rs, &mut wbal)?;
            let irows = ihi + 1 - ilo;
            let icols = n + 1 - ilo;
            let iu = irows as usize;
            let offa = (ilo - 1) as usize * (ldau + 1);
            let offb = (ilo - 1) as usize * (ldbu + 1);
            let itau = 2 * nu;
            let iwrk = itau + iu;
            {
                let w = work.get_data_mut();
                let (head, wk) = w.split_at_mut(iwrk);
                let tau = &mut head[itau..];
                <$t as Jsv>::geqrf(irows, icols, &mut b.get_data_mut()[offb..], ldb, tau, wk)?;
                <$t as Jsv>::ormqr(Side::Left, Trans::Transpose, irows, icols, irows, &b.get_data()[offb..], ldb, tau, &mut a.get_data_mut()[offa..], lda, wk)?;
                if ilvsl {
                    laset('A', nu, nu, zero, one, vsl.get_data_mut(), 0, ldvlu);
                    if irows > 1 {
                        let m1 = iu - 1;
                        for j in 0..m1 {
                            for i in j..m1 {
                                let src = (ilo as usize + i) + (ilo as usize - 1 + j) * ldbu;
                                let dst = (ilo as usize + i) + (ilo as usize - 1 + j) * ldvlu;
                                vsl.get_data_mut()[dst] = b.get_data()[src];
                            }
                        }
                    }
                    let offvl = (ilo - 1) as usize * (ldvlu + 1);
                    <$t as Jsv>::orgqr(irows, irows, irows, &mut vsl.get_data_mut()[offvl..], ldvsl, tau, wk)?;
                }
            }
            if ilvsr {
                laset('A', nu, nu, zero, one, vsr.get_data_mut(), 0, ldvru);
            }
            let cq = if ilvsl { Compz::Update } else { Compz::NoVectors };
            let cz = if ilvsr { Compz::Update } else { Compz::NoVectors };
            let iwrk_h = itau + iu;
            let wlen_h = (lwork as usize) - iwrk_h;
            let mut gw = FortranArray::new(&work.get_data()[iwrk_h..iwrk_h + wlen_h], &[wlen_h]);
            $gghd3(cq, cz, n, ilo, ihi, a, lda, b, ldb, vsl, ldvsl, vsr, ldvsr, &mut gw)?;
            work.get_data_mut()[iwrk_h..iwrk_h + wlen_h].copy_from_slice(gw.get_data());
            let wlen = (lwork as usize) - itau;
            let mut wwin = FortranArray::new(&work.get_data()[itau..itau + wlen], &[wlen]);
            let ierr = $laqz0(SchurJob::Schur, cq, cz, n, ilo, ihi, a, lda, b, ldb, alphar, alphai, beta, vsl, ldvsl, vsr, ldvsr, &mut wwin, 0)?;
            let mut info = 0;
            let mut sdim = 0;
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
            if ok {
                if wantst {
                    if ilascl {
                        scale_vec($lascl, anrmto, anrm, n, alphar)?;
                        scale_vec($lascl, anrmto, anrm, n, alphai)?;
                    }
                    if ilbscl {
                        scale_vec($lascl, bnrmto, bnrm, n, beta)?;
                    }
                    for i in 0..nu {
                        bwork[i] = selctg(alphar.get_data()[i], alphai.get_data()[i], beta.get_data()[i]);
                    }
                    let mut dif = FortranArray::new(&[zero, zero], &[2]);
                    let mut iw = FortranArray::new(&[0i32], &[1]);
                    let (mut pvsl, mut pvsr) = (zero, zero);
                    let tl = (lwork as usize) - itau;
                    let mut ts = FortranArray::new(&work.get_data()[itau..itau + tl], &[tl]);
                    let (m, ierr2) = $tgsen(0, ilvsl, ilvsr, &bwork[..nu], n, a, lda, b, ldb, alphar, alphai, beta, vsl, ldvsl, vsr, ldvsr, &mut pvsl, &mut pvsr, &mut dif, &mut ts, &mut iw)?;
                    sdim = m;
                    if ierr2 == 1 {
                        info = n + 3;
                    }
                }
                if ilvsl {
                    $ggbak(BalanceJob::Permute, Side::Left, n, ilo, ihi, &ls, &rs, n, vsl, ldvsl)?;
                }
                if ilvsr {
                    $ggbak(BalanceJob::Permute, Side::Right, n, ilo, ihi, &ls, &rs, n, vsr, ldvsr)?;
                }
                if ilascl {
                    for i in 1..=nu {
                        let ai = alphai.get_data()[i - 1];
                        if ai != zero {
                            let ar = alphar.get_data()[i - 1];
                            let aii = a.get_data()[(i - 1) + (i - 1) * ldau];
                            if (ar / safmax) > (anrmto / anrm) || (safmin / ar) > (anrm / anrmto) {
                                let w1 = (aii / ar).abs();
                                beta.get_data_mut()[i - 1] = beta.get_data()[i - 1] * w1;
                                alphar.get_data_mut()[i - 1] = alphar.get_data()[i - 1] * w1;
                                alphai.get_data_mut()[i - 1] = alphai.get_data()[i - 1] * w1;
                            } else if (ai / safmax) > (anrmto / anrm) || (safmin / ai) > (anrm / anrmto) {
                                let w1 = (a.get_data()[(i - 1) + i * ldau] / ai).abs();
                                beta.get_data_mut()[i - 1] = beta.get_data()[i - 1] * w1;
                                alphar.get_data_mut()[i - 1] = alphar.get_data()[i - 1] * w1;
                                alphai.get_data_mut()[i - 1] = alphai.get_data()[i - 1] * w1;
                            }
                        }
                    }
                }
                if ilbscl {
                    for i in 1..=nu {
                        if alphai.get_data()[i - 1] != zero {
                            let be = beta.get_data()[i - 1];
                            if (be / safmax) > (bnrmto / bnrm) || (safmin / be) > (bnrm / bnrmto) {
                                let w1 = (b.get_data()[(i - 1) + (i - 1) * ldbu] / be).abs();
                                beta.get_data_mut()[i - 1] = beta.get_data()[i - 1] * w1;
                                alphar.get_data_mut()[i - 1] = alphar.get_data()[i - 1] * w1;
                                alphai.get_data_mut()[i - 1] = alphai.get_data()[i - 1] * w1;
                            }
                        }
                    }
                }
                if ilascl {
                    $lascl(MatrixType::UpperHessenberg, 0, 0, anrmto, anrm, n, n, a, lda)?;
                    scale_vec($lascl, anrmto, anrm, n, alphar)?;
                    scale_vec($lascl, anrmto, anrm, n, alphai)?;
                }
                if ilbscl {
                    $lascl(MatrixType::UpperTriangular, 0, 0, bnrmto, bnrm, n, n, b, ldb)?;
                    scale_vec($lascl, bnrmto, bnrm, n, beta)?;
                }
                if wantst {
                    let (mut lastsl, mut lst2sl) = (true, true);
                    sdim = 0;
                    let mut ip = 0i32;
                    for i in 0..nu {
                        let mut cursl = selctg(alphar.get_data()[i], alphai.get_data()[i], beta.get_data()[i]);
                        if alphai.get_data()[i] == zero {
                            if cursl {
                                sdim += 1;
                            }
                            ip = 0;
                            if cursl && !lastsl {
                                info = n + 2;
                            }
                        } else if ip == 1 {
                            cursl = cursl || lastsl;
                            lastsl = cursl;
                            if cursl {
                                sdim += 2;
                            }
                            ip = -1;
                            if cursl && !lst2sl {
                                info = n + 2;
                            }
                        } else {
                            ip = 1;
                        }
                        lst2sl = lastsl;
                        lastsl = cursl;
                    }
                }
            }
            set_work(work.get_data_mut(), maxwrk);
            Ok((sdim, info))
        }
    };
}

macro_rules! gges3_cplx {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $r:ty, $pfx:expr, $ggbal:ident, $gghd3:ident, $gws:ident, $laqz0:ident, $lws:ident,
     $tgsen:ident, $ggbak:ident, $lascl:ident, $lam:ident, $geqrf_ws:ident, $orgqr_ws:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(jobvsl: EigJob, jobvsr: EigJob, sort: SortEig, n: i32) -> i32 {
            if n == 0 {
                return 1;
            }
            let lwkmin = 1.max(2 * n);
            let mut lwkopt = lwkmin.max(n + $geqrf_ws(n, n));
            lwkopt = lwkopt.max(n + ormqr_query(concat!($pfx, "UNMQR"), n));
            if jobvsl == EigJob::Vectors {
                lwkopt = lwkopt.max(n + $orgqr_ws(n, n, n));
            }
            let cq = if jobvsl == EigJob::Vectors { Compz::Update } else { Compz::NoVectors };
            let cz = if jobvsr == EigJob::Vectors { Compz::Update } else { Compz::NoVectors };
            lwkopt = lwkopt.max(n + $gws(n, 1, n));
            lwkopt = lwkopt.max($lws(SchurJob::Schur, cq, cz, n, 1, n));
            let _ = sort;
            lwkopt
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobvsl: EigJob, jobvsr: EigJob, sort: SortEig, selctg: &mut dyn FnMut(Complex<$r>, Complex<$r>) -> bool,
            n: i32, a: &mut FortranArray<Complex<$r>>, lda: i32, b: &mut FortranArray<Complex<$r>>, ldb: i32,
            alpha: &mut FortranArray<Complex<$r>>, beta: &mut FortranArray<Complex<$r>>,
            vsl: &mut FortranArray<Complex<$r>>, ldvsl: i32, vsr: &mut FortranArray<Complex<$r>>, ldvsr: i32,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>, bwork: &mut [bool],
        ) -> Result<(i32, i32)> {
            type C = Complex<$r>;
            let ilvsl = jobvsl == EigJob::Vectors;
            let ilvsr = jobvsr == EigJob::Vectors;
            let wantst = sort == SortEig::Sorted;
            let lwork = work.get_data().len() as i32;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if n < 0 {
                return bad(5, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(7, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(9, "LDB must be at least max(1, N)");
            } else if ldvsl < 1 || (ilvsl && ldvsl < n) {
                return bad(14, "LDVSL is too small");
            } else if ldvsr < 1 || (ilvsr && ldvsr < n) {
                return bad(16, "LDVSR is too small");
            }
            let lwkmin = 1.max(2 * n);
            let lwkopt = $ws(jobvsl, jobvsr, sort, n);
            set_work(work.get_data_mut(), lwkopt);
            if lwork < lwkmin {
                return bad(18, "WORK is too short");
            }
            if (rwork.get_data().len() as i32) < 8 * n {
                return bad(19, "RWORK must have at least 8*N entries");
            }
            if (bwork.len() as i32) < n {
                return bad(20, "BWORK is too short");
            }
            if n == 0 {
                return Ok((0, 0));
            }
            let (zero, one) = (<$r as num_core::Zero>::zero(), <$r as num_core::One>::one());
            let (czero, cone) = (C::new(zero, zero), C::new(one, zero));
            let eps = $lam(MachineParam::Precision);
            let mut smlnum = $lam(MachineParam::SafeMin);
            smlnum = smlnum.sqrt() / eps;
            let bignum = one / smlnum;
            let (nu, ldau, ldbu, ldvlu, ldvru) = (n as usize, lda as usize, ldb as usize, ldvsl as usize, ldvsr as usize);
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
                $lascl(MatrixType::General, 0, 0, anrm, anrmto, n, n, a, lda)?;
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
                $lascl(MatrixType::General, 0, 0, bnrm, bnrmto, n, n, b, ldb)?;
            }
            let mut ls = FortranArray::new(&vec![zero; nu], &[nu]);
            let mut rs = FortranArray::new(&vec![zero; nu], &[nu]);
            let mut wbal = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let (ilo, ihi) = $ggbal(BalanceJob::Permute, n, a, lda, b, ldb, &mut ls, &mut rs, &mut wbal)?;
            let irows = ihi + 1 - ilo;
            let icols = n + 1 - ilo;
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
                if ilvsl {
                    laset('A', nu, nu, czero, cone, vsl.get_data_mut(), 0, ldvlu);
                    if irows > 1 {
                        let m1 = iu - 1;
                        for j in 0..m1 {
                            for i in j..m1 {
                                let src = (ilo as usize + i) + (ilo as usize - 1 + j) * ldbu;
                                let dst = (ilo as usize + i) + (ilo as usize - 1 + j) * ldvlu;
                                vsl.get_data_mut()[dst] = b.get_data()[src];
                            }
                        }
                    }
                    let offvl = (ilo - 1) as usize * (ldvlu + 1);
                    <C as Jsv>::orgqr(irows, irows, irows, &mut vsl.get_data_mut()[offvl..], ldvsl, tau, wk)?;
                }
            }
            if ilvsr {
                laset('A', nu, nu, czero, cone, vsr.get_data_mut(), 0, ldvru);
            }
            let cq = if ilvsl { Compz::Update } else { Compz::NoVectors };
            let cz = if ilvsr { Compz::Update } else { Compz::NoVectors };
            let iwrk_h = itau + iu;
            let wlen_h = (lwork as usize) - iwrk_h;
            let mut gw = FortranArray::new(&work.get_data()[iwrk_h..iwrk_h + wlen_h], &[wlen_h]);
            $gghd3(cq, cz, n, ilo, ihi, a, lda, b, ldb, vsl, ldvsl, vsr, ldvsr, &mut gw)?;
            work.get_data_mut()[iwrk_h..iwrk_h + wlen_h].copy_from_slice(gw.get_data());
            let wlen = lwork as usize - itau;
            let mut wwin = FortranArray::new(&work.get_data()[itau..itau + wlen], &[wlen]);
            let ierr = $laqz0(SchurJob::Schur, cq, cz, n, ilo, ihi, a, lda, b, ldb, alpha, beta, vsl, ldvsl, vsr, ldvsr, &mut wwin, 0)?;
            let mut info = 0;
            let mut sdim = 0;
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
            if ok {
                if wantst {
                    if ilascl {
                        scale_vec($lascl, anrm, anrmto, n, alpha)?;
                    }
                    if ilbscl {
                        scale_vec($lascl, bnrm, bnrmto, n, beta)?;
                    }
                    for i in 0..nu {
                        bwork[i] = selctg(alpha.get_data()[i], beta.get_data()[i]);
                    }
                    let mut dif = FortranArray::new(&[zero, zero], &[2]);
                    let mut iw = FortranArray::new(&[0i32], &[1]);
                    let (mut pvsl, mut pvsr) = (zero, zero);
                    let tl = (lwork as usize) - itau;
                    let mut ts = FortranArray::new(&work.get_data()[itau..itau + tl], &[tl]);
                    let (m, ierr2) = $tgsen(0, ilvsl, ilvsr, &bwork[..nu], n, a, lda, b, ldb, alpha, beta, vsl, ldvsl, vsr, ldvsr, &mut pvsl, &mut pvsr, &mut dif, &mut ts, &mut iw)?;
                    sdim = m;
                    if ierr2 == 1 {
                        info = n + 3;
                    }
                }
                if ilvsl {
                    $ggbak(BalanceJob::Permute, Side::Left, n, ilo, ihi, &ls, &rs, n, vsl, ldvsl)?;
                }
                if ilvsr {
                    $ggbak(BalanceJob::Permute, Side::Right, n, ilo, ihi, &ls, &rs, n, vsr, ldvsr)?;
                }
                if ilascl {
                    $lascl(MatrixType::UpperTriangular, 0, 0, anrmto, anrm, n, n, a, lda)?;
                    scale_vec($lascl, anrmto, anrm, n, alpha)?;
                }
                if ilbscl {
                    $lascl(MatrixType::UpperTriangular, 0, 0, bnrmto, bnrm, n, n, b, ldb)?;
                    scale_vec($lascl, bnrmto, bnrm, n, beta)?;
                }
                if wantst {
                    let mut lastsl = true;
                    sdim = 0;
                    for i in 0..nu {
                        let cursl = selctg(alpha.get_data()[i], beta.get_data()[i]);
                        if cursl {
                            sdim += 1;
                        }
                        if cursl && !lastsl {
                            info = n + 2;
                        }
                        lastsl = cursl;
                    }
                }
            }
            set_work(work.get_data_mut(), lwkopt);
            Ok((sdim, info))
        }
    };
}

gges3_real!(
    /// Real Single Precision implementation of gges3
    sgges3,
    sgges3_work_size,
    f32,
    "S",
    sggbal,
    sgghd3,
    sgghd3_work_size,
    slaqz0,
    slaqz0_work_size,
    stgsen,
    sggbak,
    slascl,
    slamch,
    sgeqrf_work_size,
    sorgqr_work_size
);
gges3_real!(
    /// Real Double Precision implementation of gges3
    dgges3,
    dgges3_work_size,
    f64,
    "D",
    dggbal,
    dgghd3,
    dgghd3_work_size,
    dlaqz0,
    dlaqz0_work_size,
    dtgsen,
    dggbak,
    dlascl,
    dlamch,
    dgeqrf_work_size,
    dorgqr_work_size
);
gges3_cplx!(
    /// Complex Single Precision implementation of gges3
    cgges3,
    cgges3_work_size,
    f32,
    "C",
    cggbal,
    cgghd3,
    cgghd3_work_size,
    claqz0,
    claqz0_work_size,
    ctgsen,
    cggbak,
    clascl,
    slamch,
    cgeqrf_work_size,
    cungqr_work_size
);
gges3_cplx!(
    /// Complex Double Precision implementation of gges3
    zgges3,
    zgges3_work_size,
    f64,
    "Z",
    zggbal,
    zgghd3,
    zgghd3_work_size,
    zlaqz0,
    zlaqz0_work_size,
    ztgsen,
    zggbak,
    zlascl,
    dlamch,
    zgeqrf_work_size,
    zungqr_work_size
);
