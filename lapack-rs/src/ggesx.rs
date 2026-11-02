//! Generalized Schur factorization with ordering and condition numbers (`ggesx`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ggesx` is [`crate::gges`] with the reciprocal condition numbers of the
//! selected eigenvalue cluster (`rconde`) and of the deflating subspaces
//! (`rcondv`), selected by `sense` (any value other than `None` requires
//! `sort = Sorted`).
//!
//! `lwork` is `work.len()` and `liwork` is `iwork.len()`; `?ggesx_work_size`
//! gives the optimal `lwork`. `rconde` and `rcondv` hold two entries each.
//! Returns `(sdim, info)` as for `gges`.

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
use crate::ggbak::{cggbak, dggbak, sggbak, zggbak};
use crate::ggbal::{cggbal, dggbal, sggbal, zggbal};
use crate::ggev::{nb_of, set_work};
use crate::gghrd::{cgghrd, dgghrd, sgghrd, zgghrd};
use crate::helpers::jsv::{Jsv, laset};
use crate::hgeqz::{chgeqz, dhgeqz, shgeqz, zhgeqz};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lascl::{clascl, dlascl, slascl, zlascl};
use crate::options::{
    BalanceJob, Compz, EigJob, MatrixType, SchurJob, Sense, Side, SortEig, Trans,
};
use crate::tgsen::{ctgsen, dtgsen, stgsen, ztgsen};

/// `xLASCL('G', 0, 0, cfrom, cto, n, 1, v, n)` on a 1-D array (lascl wants a 2-D view).
fn scale_vec<T: Number, R: Copy>(
    lascl: fn(MatrixType, i32, i32, R, R, i32, i32, &mut FortranArray<T>, i32) -> Result<()>,
    cfrom: R,
    cto: R,
    n: i32,
    v: &mut FortranArray<T>,
) -> Result<()> {
    let nu = n as usize;
    let mut m = FortranArray::new(&v.get_data()[..nu], &[nu, 1]);
    lascl(MatrixType::General, 0, 0, cfrom, cto, n, 1, &mut m, n)?;
    v.get_data_mut()[..nu].copy_from_slice(m.get_data());
    Ok(())
}

macro_rules! ggesx_real {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $t:ty, $pfx:expr, $ggbal:ident, $gghrd:ident, $hgeqz:ident,
     $tgsen:ident, $ggbak:ident, $lascl:ident, $lam:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(sense: Sense, n: i32, jobvsl: EigJob) -> i32 {
            if n <= 0 {
                return 1;
            }
            let q = |s: &str| format!("{}{s}", $pfx);
            let minwrk = 1.max(8 * n).max(6 * n + 16);
            let mut maxwrk = minwrk - n + n * nb_of(&q("GEQRF"), n, 0);
            maxwrk = maxwrk.max(minwrk - n + n * nb_of(&q("ORMQR"), n, -1));
            if jobvsl == EigJob::Vectors {
                maxwrk = maxwrk.max(minwrk - n + n * nb_of(&q("ORGQR"), n, -1));
            }
            if sense != Sense::None {
                maxwrk = maxwrk.max(n * n / 2);
            }
            maxwrk
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobvsl: EigJob, jobvsr: EigJob, sort: SortEig, selctg: &mut dyn FnMut($t, $t, $t) -> bool, sense: Sense,
            n: i32, a: &mut FortranArray<$t>, lda: i32, b: &mut FortranArray<$t>, ldb: i32,
            alphar: &mut FortranArray<$t>, alphai: &mut FortranArray<$t>, beta: &mut FortranArray<$t>,
            vsl: &mut FortranArray<$t>, ldvsl: i32, vsr: &mut FortranArray<$t>, ldvsr: i32,
            rconde: &mut FortranArray<$t>, rcondv: &mut FortranArray<$t>, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>, bwork: &mut [bool],
        ) -> Result<(i32, i32)> {
            let ilvsl = jobvsl == EigJob::Vectors;
            let ilvsr = jobvsr == EigJob::Vectors;
            let wantst = sort == SortEig::Sorted;
            let lwork = work.get_data().len() as i32;
            let liwork = iwork.get_data().len() as i32;
            let ijob = match sense {
                Sense::None => 0,
                Sense::Eigenvalues => 1,
                Sense::Subspace => 2,
                Sense::Both => 4,
            };
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if !wantst && sense != Sense::None {
                return bad(5, "SENSE requires SORT = Sorted");
            } else if n < 0 {
                return bad(6, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(8, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(10, "LDB must be at least max(1, N)");
            } else if ldvsl < 1 || (ilvsl && ldvsl < n) {
                return bad(16, "LDVSL is too small");
            } else if ldvsr < 1 || (ilvsr && ldvsr < n) {
                return bad(18, "LDVSR is too small");
            }
            let minwrk = if n > 0 { 1.max(8 * n).max(6 * n + 16) } else { 1 };
            let mut maxwrk = if n > 0 { $ws(Sense::None, n, jobvsl) } else { 1 };
            let liwmin = if sense == Sense::None || n == 0 { 1 } else { n + 6 };
            set_work(work.get_data_mut(), $ws(sense, n, jobvsl));
            if liwork >= 1 {
                iwork.get_data_mut()[0] = liwmin;
            }
            if lwork < minwrk {
                return bad(22, "WORK is too short");
            }
            if liwork < liwmin {
                return bad(24, "IWORK is too short");
            }
            if (bwork.len() as i32) < n {
                return bad(25, "BWORK is too short");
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
            $gghrd(cq, cz, n, ilo, ihi, a, lda, b, ldb, vsl, ldvsl, vsr, ldvsr)?;
            let wlen = ((lwork as usize) - itau).min(300 * (n.max(0) as usize) + 4160);
            let mut wwin = FortranArray::new(&work.get_data()[itau..itau + wlen], &[wlen]);
            let ierr = $hgeqz(SchurJob::Schur, cq, cz, n, ilo, ihi, a, lda, b, ldb, alphar, alphai, beta, vsl, ldvsl, vsr, ldvsr, &mut wwin)?;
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
                    let (mut pvsl, mut pvsr) = (zero, zero);
                    let tl = (lwork as usize) - itau;
                    let mut ts = FortranArray::new(&work.get_data()[itau..itau + tl], &[tl]);
                    let (m, ierr2) = $tgsen(ijob, ilvsl, ilvsr, &bwork[..nu], n, a, lda, b, ldb, alphar, alphai, beta, vsl, ldvsl, vsr, ldvsr, &mut pvsl, &mut pvsr, &mut dif, &mut ts, iwork)?;
                    sdim = m;
                    if ijob >= 1 {
                        maxwrk = maxwrk.max(2 * sdim * (n - sdim));
                    }
                    if ijob == 1 || ijob == 4 {
                        rconde.get_data_mut()[0] = pvsl;
                        rconde.get_data_mut()[1] = pvsr;
                    }
                    if ijob == 2 || ijob == 4 {
                        rcondv.get_data_mut()[0] = dif.get_data()[0];
                        rcondv.get_data_mut()[1] = dif.get_data()[1];
                    }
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
            iwork.get_data_mut()[0] = liwmin;
            Ok((sdim, info))
        }
    };
}

ggesx_real!(
    /// Real Single Precision implementation of ggesx
    sggesx,
    sggesx_work_size,
    f32,
    "S",
    sggbal,
    sgghrd,
    shgeqz,
    stgsen,
    sggbak,
    slascl,
    slamch
);
ggesx_real!(
    /// Real Double Precision implementation of ggesx
    dggesx,
    dggesx_work_size,
    f64,
    "D",
    dggbal,
    dgghrd,
    dhgeqz,
    dtgsen,
    dggbak,
    dlascl,
    dlamch
);

macro_rules! ggesx_cplx {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $r:ty, $pfx:expr, $ggbal:ident, $gghrd:ident, $hgeqz:ident,
     $tgsen:ident, $ggbak:ident, $lascl:ident, $lam:ident) => {
        /// Optimal workspace (`WORK(1)` of the reference's `LWORK = -1` query).
        #[must_use]
        pub fn $ws(sense: Sense, n: i32, jobvsl: EigJob) -> i32 {
            if n <= 0 {
                return 1;
            }
            let q = |s: &str| format!("{}{s}", $pfx);
            let mut lwkopt = n * (1 + nb_of(&q("GEQRF"), n, 0));
            lwkopt = lwkopt.max(n * (1 + nb_of(&q("UNMQR"), n, -1)));
            if jobvsl == EigJob::Vectors {
                lwkopt = lwkopt.max(n * (1 + nb_of(&q("UNGQR"), n, -1)));
            }
            if sense != Sense::None {
                lwkopt = lwkopt.max(n * n / 2);
            }
            lwkopt
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobvsl: EigJob, jobvsr: EigJob, sort: SortEig, selctg: &mut dyn FnMut(Complex<$r>, Complex<$r>) -> bool,
            sense: Sense, n: i32, a: &mut FortranArray<Complex<$r>>, lda: i32, b: &mut FortranArray<Complex<$r>>,
            ldb: i32, alpha: &mut FortranArray<Complex<$r>>, beta: &mut FortranArray<Complex<$r>>,
            vsl: &mut FortranArray<Complex<$r>>, ldvsl: i32, vsr: &mut FortranArray<Complex<$r>>, ldvsr: i32,
            rconde: &mut FortranArray<$r>, rcondv: &mut FortranArray<$r>, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>, iwork: &mut FortranArray<i32>, bwork: &mut [bool],
        ) -> Result<(i32, i32)> {
            type C = Complex<$r>;
            let ilvsl = jobvsl == EigJob::Vectors;
            let ilvsr = jobvsr == EigJob::Vectors;
            let wantst = sort == SortEig::Sorted;
            let lwork = work.get_data().len() as i32;
            let liwork = iwork.get_data().len() as i32;
            let ijob = match sense {
                Sense::None => 0,
                Sense::Eigenvalues => 1,
                Sense::Subspace => 2,
                Sense::Both => 4,
            };
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if !wantst && sense != Sense::None {
                return bad(5, "SENSE requires SORT = Sorted");
            } else if n < 0 {
                return bad(6, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(8, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(10, "LDB must be at least max(1, N)");
            } else if ldvsl < 1 || (ilvsl && ldvsl < n) {
                return bad(15, "LDVSL is too small");
            } else if ldvsr < 1 || (ilvsr && ldvsr < n) {
                return bad(17, "LDVSR is too small");
            }
            let lwkmin = if n > 0 { 2 * n } else { 1 };
            let mut lwkopt = if n > 0 { $ws(Sense::None, n, jobvsl) } else { 1 };
            let liwmin = if sense == Sense::None || n == 0 { 1 } else { n + 2 };
            set_work(work.get_data_mut(), $ws(sense, n, jobvsl));
            if liwork >= 1 {
                iwork.get_data_mut()[0] = liwmin;
            }
            if lwork < lwkmin {
                return bad(21, "WORK is too short");
            }
            if (rwork.get_data().len() as i32) < 8 * n {
                return bad(22, "RWORK must have at least 8*N entries");
            }
            if liwork < liwmin {
                return bad(24, "IWORK is too short");
            }
            if (bwork.len() as i32) < n {
                return bad(25, "BWORK is too short");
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
            $gghrd(cq, cz, n, ilo, ihi, a, lda, b, ldb, vsl, ldvsl, vsr, ldvsr)?;
            let wlen = (lwork as usize - itau).min(300 * (n.max(0) as usize) + 4160);
            let mut wwin = FortranArray::new(&work.get_data()[itau..itau + wlen], &[wlen]);
            let mut rwrk = FortranArray::new(&vec![zero; 6 * nu], &[6 * nu]);
            let ierr = $hgeqz(SchurJob::Schur, cq, cz, n, ilo, ihi, a, lda, b, ldb, alpha, beta, vsl, ldvsl, vsr, ldvsr, &mut wwin, &mut rwrk)?;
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
                        scale_vec($lascl, anrmto, anrm, n, alpha)?;
                    }
                    if ilbscl {
                        scale_vec($lascl, bnrmto, bnrm, n, beta)?;
                    }
                    for i in 0..nu {
                        bwork[i] = selctg(alpha.get_data()[i], beta.get_data()[i]);
                    }
                    let mut dif = FortranArray::new(&[zero, zero], &[2]);
                    let (mut pvsl, mut pvsr) = (zero, zero);
                    let tl = (lwork as usize) - itau;
                    let mut ts = FortranArray::new(&work.get_data()[itau..itau + tl], &[tl]);
                    let (m, ierr2) = $tgsen(ijob, ilvsl, ilvsr, &bwork[..nu], n, a, lda, b, ldb, alpha, beta, vsl, ldvsl, vsr, ldvsr, &mut pvsl, &mut pvsr, &mut dif, &mut ts, iwork)?;
                    sdim = m;
                    if ijob >= 1 {
                        lwkopt = lwkopt.max(2 * sdim * (n - sdim));
                    }
                    if ijob == 1 || ijob == 4 {
                        rconde.get_data_mut()[0] = pvsl;
                        rconde.get_data_mut()[1] = pvsr;
                    }
                    if ijob == 2 || ijob == 4 {
                        rcondv.get_data_mut()[0] = dif.get_data()[0];
                        rcondv.get_data_mut()[1] = dif.get_data()[1];
                    }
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
            iwork.get_data_mut()[0] = liwmin;
            Ok((sdim, info))
        }
    };
}

ggesx_cplx!(
    /// Complex Single Precision implementation of ggesx
    cggesx,
    cggesx_work_size,
    f32,
    "C",
    cggbal,
    cgghrd,
    chgeqz,
    ctgsen,
    cggbak,
    clascl,
    slamch
);
ggesx_cplx!(
    /// Complex Double Precision implementation of ggesx
    zggesx,
    zggesx_work_size,
    f64,
    "Z",
    zggbal,
    zgghrd,
    zhgeqz,
    ztgsen,
    zggbak,
    zlascl,
    dlamch
);
