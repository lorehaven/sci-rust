//! Reciprocal condition numbers of generalized eigenvalues and eigenvectors
//! (`tgsna`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tgsna` estimates reciprocal condition numbers `s` for eigenvalues and
//! `dif` for eigenvectors of a matrix pair `(A, B)` in generalized
//! (real / complex) Schur form, given the left and right eigenvectors from
//! [`crate::tgevc`].
//!
//! # Arguments
//! - `job`: `Eigenvalues`, `Subspace` or `Both`.
//! - `howmny`, `select`: All eigenvalues, or those selected.
//! - `n`, `a`, `b`, `vl`, `vr` and their leading dimensions.
//! - `s`, `dif`: `[out]` the condition numbers (`mm` entries each).
//! - `mm`: Number of columns of `vl` / `vr`; the routine returns `m`, the
//!   number it used.
//! - `work`, `iwork`: Workspace (`2n(n+2)+16` real, `2n²` complex when `dif`
//!   is wanted, else `n`; `iwork` at least `n + 6` real, `n + 2` complex).
//!
//! # Errors
//! Validates `job` (1), `howmny` (2), `n` (4), `lda` (6), `ldb` (8), `ldvl`
//! (10), `ldvr` (12), `mm` (15), `work` (18) and `iwork` (19).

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
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::suboptimal_flops,
    clippy::collapsible_if,
    clippy::assign_op_pattern,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::ptr_arg,
    clippy::unnecessary_cast
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::block;
use crate::lag2::lag2;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::lapy2;
use crate::options::{Howmny, Sense, Trans};
use crate::tgexc::{ctgexc, dtgexc, stgexc, ztgexc};
use crate::tgsyl::{ctgsyl, dtgsyl, stgsyl, ztgsyl};

const DIFDRI: i32 = 3;

/// `y := A * x` for `x = col(ks)` of `v` (`GEMV('N', n, n, 1, A, lda, x, 1, 0, y, 1)`).
fn gemv<T: Scalar + Number>(n: usize, a: &[T], lda: usize, x: &[T], y: &mut [T]) {
    let one = T::one();
    for r in 0..n {
        y[r] = T::zero();
    }
    for j in 0..n {
        let temp = one * x[j];
        for r in 0..n {
            y[r] = y[r] + temp * a[r + j * lda];
        }
    }
}

macro_rules! tgsna_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lam:ident, $nrm2:ident, $tgexc:ident, $tgsyl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: Sense, howmny: Howmny, select: &[bool], n: i32, a: &FortranArray<$t>, lda: i32,
            b: &FortranArray<$t>, ldb: i32, vl: &FortranArray<$t>, ldvl: i32, vr: &FortranArray<$t>, ldvr: i32,
            s: &mut FortranArray<$t>, dif: &mut FortranArray<$t>, mm: i32, work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let wantbh = job == Sense::Both;
            let wants = job == Sense::Eigenvalues || wantbh;
            let wantdf = job == Sense::Subspace || wantbh;
            let somcon = howmny == Howmny::Selected;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if !wants && !wantdf {
                return bad(1, "JOB must be E, V or B");
            } else if howmny == Howmny::Backtransform {
                return bad(2, "HOWMNY must be A or S");
            } else if n < 0 {
                return bad(4, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(6, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(8, "LDB must be at least max(1, N)");
            } else if wants && ldvl < n {
                return bad(10, "LDVL must be at least N");
            } else if wants && ldvr < n {
                return bad(12, "LDVR must be at least N");
            }
            let (zero, one) = (<$t as num_core::Zero>::zero(), <$t as num_core::One>::one());
            let (nu, lda_u, ldb_u, ldvl_u, ldvr_u) = (n as usize, lda as usize, ldb as usize, ldvl as usize, ldvr as usize);
            let (ad, bd, vld, vrd) = (a.get_data(), b.get_data(), vl.get_data(), vr.get_data());
            let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
            let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
            let m = if somcon {
                let mut m = 0;
                let mut pair = false;
                for k in 1..=nu {
                    if pair {
                        pair = false;
                    } else if k < nu {
                        if ad[ia(k + 1, k)] == zero {
                            if select[k - 1] {
                                m += 1;
                            }
                        } else {
                            pair = true;
                            if select[k - 1] || select[k] {
                                m += 2;
                            }
                        }
                    } else if select[nu - 1] {
                        m += 1;
                    }
                }
                m
            } else {
                n
            };
            let lwmin = if n == 0 {
                1
            } else if job == Sense::Subspace || job == Sense::Both {
                2 * n * (n + 2) + 16
            } else {
                n
            };
            work.get_data_mut()[0] = lwmin as $t;
            let lwork = work.get_data().len() as i32;
            if mm < m {
                return bad(15, "MM is too small");
            } else if lwork < lwmin {
                return bad(18, "WORK is too short");
            } else if wantdf && (iwork.get_data().len() as i32) < n + 6 {
                return bad(19, "IWORK must have at least N + 6 entries");
            }
            if n == 0 {
                return Ok(m);
            }
            let eps = $lam(MachineParam::Precision);
            let smlnum = $lam(MachineParam::SafeMin) / eps;
            let n2sq = nu * nu;
            let mut ks = 0usize;
            let mut pair = false;
            for k in 1..=nu {
                if pair {
                    pair = false;
                    continue;
                } else if k < nu {
                    pair = ad[ia(k + 1, k)] != zero;
                }
                if somcon {
                    if pair {
                        if !select[k - 1] && !select[k] {
                            continue;
                        }
                    } else if !select[k - 1] {
                        continue;
                    }
                }
                ks += 1;
                if wants {
                    let vr_col = |c: usize| vrd[(c - 1) * ldvr_u..(c - 1) * ldvr_u + nu].to_vec();
                    let vl_col = |c: usize| vld[(c - 1) * ldvl_u..(c - 1) * ldvl_u + nu].to_vec();
                    let nrm = |v: &Vec<$t>| $nrm2(n, &FortranArray::new(v, &[nu]), 1);
                    let dotv = |x: &[$t], y: &[$t]| {
                        let mut t = zero;
                        for i in 0..nu {
                            t = t + x[i] * y[i];
                        }
                        t
                    };
                    let mut wk = vec![zero; nu];
                    if pair {
                        let (vr0, vr1, vl0, vl1) = (vr_col(ks), vr_col(ks + 1), vl_col(ks), vl_col(ks + 1));
                        let rnrm = lapy2(nrm(&vr0), nrm(&vr1));
                        let lnrm = lapy2(nrm(&vl0), nrm(&vl1));
                        gemv(nu, ad, lda_u, &vr0, &mut wk);
                        let mut tmprr = dotv(&wk, &vl0);
                        let mut tmpri = dotv(&wk, &vl1);
                        gemv(nu, ad, lda_u, &vr1, &mut wk);
                        let mut tmpii = dotv(&wk, &vl1);
                        let mut tmpir = dotv(&wk, &vl0);
                        let mut uhav = tmprr + tmpii;
                        let uhavi = tmpir - tmpri;
                        gemv(nu, bd, ldb_u, &vr0, &mut wk);
                        tmprr = dotv(&wk, &vl0);
                        tmpri = dotv(&wk, &vl1);
                        gemv(nu, bd, ldb_u, &vr1, &mut wk);
                        tmpii = dotv(&wk, &vl1);
                        tmpir = dotv(&wk, &vl0);
                        let mut uhbv = tmprr + tmpii;
                        let uhbvi = tmpir - tmpri;
                        uhav = lapy2(uhav, uhavi);
                        uhbv = lapy2(uhbv, uhbvi);
                        let cond = lapy2(uhav, uhbv);
                        s.get_data_mut()[ks - 1] = cond / (rnrm * lnrm);
                        s.get_data_mut()[ks] = s.get_data()[ks - 1];
                    } else {
                        let (vr0, vl0) = (vr_col(ks), vl_col(ks));
                        let rnrm = nrm(&vr0);
                        let lnrm = nrm(&vl0);
                        gemv(nu, ad, lda_u, &vr0, &mut wk);
                        let uhav = dotv(&wk, &vl0);
                        gemv(nu, bd, ldb_u, &vr0, &mut wk);
                        let uhbv = dotv(&wk, &vl0);
                        let cond = lapy2(uhav, uhbv);
                        s.get_data_mut()[ks - 1] = if cond == zero { -one } else { cond / (rnrm * lnrm) };
                    }
                }
                if wantdf {
                    if n == 1 {
                        dif.get_data_mut()[ks - 1] = lapy2(ad[ia(1, 1)], bd[ib(1, 1)]);
                        continue;
                    }
                    let mut cond = zero;
                    let mut alprqt = zero;
                    if pair {
                        let ab = FortranArray::new(&[ad[ia(k, k)], ad[ia(k + 1, k)], ad[ia(k, k + 1)], ad[ia(k + 1, k + 1)]], &[2, 2]);
                        let bb = FortranArray::new(&[bd[ib(k, k)], bd[ib(k + 1, k)], bd[ib(k, k + 1)], bd[ib(k + 1, k + 1)]], &[2, 2]);
                        let (sc1, _s2, alphar, _wr2, alphai) = lag2(&ab, 2, &bb, 2, smlnum * eps);
                        let beta = sc1;
                        alprqt = one;
                        let two = one + one;
                        let four = two + two;
                        let c1 = two * (alphar * alphar + alphai * alphai + beta * beta);
                        let c2 = four * beta * beta * alphai * alphai;
                        let mut root1 = c1 + (c1 * c1 - four * c2).sqrt();
                        root1 = root1 / two;
                        let root2 = c2 / root1;
                        cond = root1.sqrt().min(root2.sqrt());
                    }
                    // work holds copies of A (at 0) and B (at n*n)
                    {
                        let w = work.get_data_mut();
                        for j in 0..nu {
                            for i in 0..nu {
                                w[i + j * nu] = ad[i + j * lda_u];
                                w[n2sq + i + j * nu] = bd[i + j * ldb_u];
                            }
                        }
                    }
                    let mut ifst = k as i32;
                    let mut ilst = 1i32;
                    let ierr;
                    {
                        let w = work.get_data_mut();
                        let mut wa = FortranArray::new(&w[..n2sq], &[nu, nu]);
                        let mut wb = FortranArray::new(&w[n2sq..2 * n2sq], &[nu, nu]);
                        let mut dq = FortranArray::new(&[zero], &[1, 1]);
                        let mut dz = FortranArray::new(&[zero], &[1, 1]);
                        let tl = w.len() - 2 * n2sq;
                        let mut tw = FortranArray::new(&w[2 * n2sq..], &[tl]);
                        ierr = $tgexc(false, false, n, &mut wa, n, &mut wb, n, &mut dq, 1, &mut dz, 1, &mut ifst, &mut ilst, &mut tw)?;
                        w[..n2sq].copy_from_slice(wa.get_data());
                        w[n2sq..2 * n2sq].copy_from_slice(wb.get_data());
                    }
                    if ierr > 0 {
                        dif.get_data_mut()[ks - 1] = zero;
                    } else {
                        let w = work.get_data_mut();
                        let n1: usize = if w[1] != zero { 2 } else { 1 };
                        let n2 = nu - n1;
                        if n2 == 0 {
                            dif.get_data_mut()[ks - 1] = cond;
                        } else {
                            let (a22, a11) = (block(w, n1 * nu + n1, nu, n2, n2), block(w, 0, nu, n1, n1));
                            let mut c_ = block(w, n1, nu, n2, n1);
                            let (d22, e11) = (block(w, n2sq + n1 * nu + n1, nu, n2, n2), block(w, n2sq, nu, n1, n1));
                            let mut f_ = block(w, n2sq + n1, nu, n2, n1);
                            let tl = w.len() - 2 * n2sq - 1;
                            let mut tw = FortranArray::new(&w[2 * n2sq + 1..], &[tl.max(1)]);
                            let mut scale = zero;
                            let il_ = (n1 + n2 + 8).min(iwork.get_data().len()).max(1);
                            let mut iw = FortranArray::new(&iwork.get_data()[..il_], &[il_]);
                            let _ierr = $tgsyl(
                                Trans::NoTranspose, DIFDRI, n2 as i32, n1 as i32, &a22, n2.max(1) as i32, &a11, n1 as i32, &mut c_,
                                n2.max(1) as i32, &d22, n2.max(1) as i32, &e11, n1 as i32, &mut f_, n2.max(1) as i32, &mut scale,
                                &mut dif.get_data_mut()[ks - 1], &mut tw, &mut iw,
                            )?;
                            iwork.get_data_mut()[..il_].copy_from_slice(iw.get_data());
                            if pair {
                                let d0 = dif.get_data()[ks - 1];
                                dif.get_data_mut()[ks - 1] = (one.max(alprqt) * d0).min(cond);
                            }
                        }
                    }
                    if pair {
                        dif.get_data_mut()[ks] = dif.get_data()[ks - 1];
                    }
                }
                if pair {
                    ks += 1;
                }
            }
            work.get_data_mut()[0] = lwmin as $t;
            Ok(m)
        }
    };
}

tgsna_real!(
    /// Real Single Precision implementation of `tgsna`
    stgsna,
    f32,
    slamch,
    snrm2,
    stgexc,
    stgsyl
);
tgsna_real!(
    /// Real Double Precision implementation of `tgsna`
    dtgsna,
    f64,
    dlamch,
    dnrm2,
    dtgexc,
    dtgsyl
);

macro_rules! tgsna_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $nrm2:ident, $tgexc:ident, $tgsyl:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables)] // wrapper macro: some arguments are unused for the real/complex variants
        pub fn $name(
            job: Sense, howmny: Howmny, select: &[bool], n: i32, a: &FortranArray<Complex<$r>>, lda: i32,
            b: &FortranArray<Complex<$r>>, ldb: i32, vl: &FortranArray<Complex<$r>>, ldvl: i32,
            vr: &FortranArray<Complex<$r>>, ldvr: i32, s: &mut FortranArray<$r>, dif: &mut FortranArray<$r>, mm: i32,
            work: &mut FortranArray<Complex<$r>>, iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            type C = Complex<$r>;
            let wantbh = job == Sense::Both;
            let wants = job == Sense::Eigenvalues || wantbh;
            let wantdf = job == Sense::Subspace || wantbh;
            let somcon = howmny == Howmny::Selected;
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if !wants && !wantdf {
                return bad(1, "JOB must be E, V or B");
            } else if howmny == Howmny::Backtransform {
                return bad(2, "HOWMNY must be A or S");
            } else if n < 0 {
                return bad(4, "N must be non-negative");
            } else if lda < 1.max(n) {
                return bad(6, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(n) {
                return bad(8, "LDB must be at least max(1, N)");
            } else if wants && ldvl < n {
                return bad(10, "LDVL must be at least N");
            } else if wants && ldvr < n {
                return bad(12, "LDVR must be at least N");
            }
            let (zero, one) = (<$r as num_core::Zero>::zero(), <$r as num_core::One>::one());
            let (czero, cone) = (C::new(zero, zero), C::new(one, zero));
            let (nu, lda_u, ldb_u, ldvl_u, ldvr_u) = (n as usize, lda as usize, ldb as usize, ldvl as usize, ldvr as usize);
            let (ad, bd, vld, vrd) = (a.get_data(), b.get_data(), vl.get_data(), vr.get_data());
            let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda_u;
            let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb_u;
            let m = if somcon { select.iter().take(nu).filter(|&&x| x).count() as i32 } else { n };
            let lwmin = if n == 0 { 1 } else if job == Sense::Subspace || job == Sense::Both { 2 * n * n } else { n };
            work.get_data_mut()[0] = C::new(lwmin as $r, zero);
            let lwork = work.get_data().len() as i32;
            if mm < m {
                return bad(15, "MM is too small");
            } else if lwork < lwmin {
                return bad(18, "WORK is too short");
            } else if wantdf && (iwork.get_data().len() as i32) < n + 2 {
                return bad(19, "IWORK must have at least N + 2 entries");
            }
            if n == 0 {
                return Ok(m);
            }
            let n2sq = nu * nu;
            let mut ks = 0usize;
            for k in 1..=nu {
                if somcon && !select[k - 1] {
                    continue;
                }
                ks += 1;
                if wants {
                    let vr0: Vec<C> = vrd[(ks - 1) * ldvr_u..(ks - 1) * ldvr_u + nu].to_vec();
                    let vl0: Vec<C> = vld[(ks - 1) * ldvl_u..(ks - 1) * ldvl_u + nu].to_vec();
                    let rnrm = $nrm2(n, &FortranArray::new(&vr0, &[nu]), 1);
                    let lnrm = $nrm2(n, &FortranArray::new(&vl0, &[nu]), 1);
                    let mut wk = vec![czero; nu];
                    // ZDOTC(n, work, 1, vl, 1) = sum conj(work) * vl
                    let dotc = |x: &[C], y: &[C]| {
                        let mut t = czero;
                        for i in 0..nu {
                            t = t + x[i].conjugate() * y[i];
                        }
                        t
                    };
                    gemv(nu, ad, lda_u, &vr0, &mut wk);
                    let yhax = dotc(&wk, &vl0);
                    gemv(nu, bd, ldb_u, &vr0, &mut wk);
                    let yhbx = dotc(&wk, &vl0);
                    let cond = lapy2(yhax.modulus(), yhbx.modulus());
                    s.get_data_mut()[ks - 1] = if cond == zero { -one } else { cond / (rnrm * lnrm) };
                }
                if wantdf {
                    if n == 1 {
                        dif.get_data_mut()[ks - 1] = lapy2(ad[ia(1, 1)].modulus(), bd[ib(1, 1)].modulus());
                    } else {
                        {
                            let w = work.get_data_mut();
                            for j in 0..nu {
                                for i in 0..nu {
                                    w[i + j * nu] = ad[i + j * lda_u];
                                    w[n2sq + i + j * nu] = bd[i + j * ldb_u];
                                }
                            }
                        }
                        let ifst = k as i32;
                        let mut ilst = 1i32;
                        let ierr;
                        {
                            let w = work.get_data_mut();
                            let mut wa = FortranArray::new(&w[..n2sq], &[nu, nu]);
                            let mut wb = FortranArray::new(&w[n2sq..2 * n2sq], &[nu, nu]);
                            let mut dq = FortranArray::new(&[czero], &[1, 1]);
                            let mut dz = FortranArray::new(&[czero], &[1, 1]);
                            ierr = $tgexc(false, false, n, &mut wa, n, &mut wb, n, &mut dq, 1, &mut dz, 1, ifst, &mut ilst)?;
                            w[..n2sq].copy_from_slice(wa.get_data());
                            w[n2sq..2 * n2sq].copy_from_slice(wb.get_data());
                        }
                        if ierr > 0 {
                            dif.get_data_mut()[ks - 1] = zero;
                        } else {
                            let w = work.get_data_mut();
                            let n1 = 1usize;
                            let n2 = nu - n1;
                            let (a22, a11) = (block(w, n1 * nu + n1, nu, n2, n2), block(w, 0, nu, n1, n1));
                            let mut c_ = block(w, n1, nu, n2, n1);
                            let (d22, e11) = (block(w, n2sq + n1 * nu + n1, nu, n2, n2), block(w, n2sq, nu, n1, n1));
                            let mut f_ = block(w, n2sq + n1, nu, n2, n1);
                            let mut tw = FortranArray::new(&[czero], &[1]);
                            let mut scale = zero;
                            let il_ = (n1 + n2 + 8).min(iwork.get_data().len()).max(1);
                            let mut iw = FortranArray::new(&iwork.get_data()[..il_], &[il_]);
                            let _ierr = $tgsyl(
                                Trans::NoTranspose, 3, n2 as i32, n1 as i32, &a22, n2.max(1) as i32, &a11, n1 as i32, &mut c_,
                                n2.max(1) as i32, &d22, n2.max(1) as i32, &e11, n1 as i32, &mut f_, n2.max(1) as i32, &mut scale,
                                &mut dif.get_data_mut()[ks - 1], &mut tw, &mut iw,
                            )?;
                            iwork.get_data_mut()[..il_].copy_from_slice(iw.get_data());
                        }
                    }
                }
            }
            work.get_data_mut()[0] = C::new(lwmin as $r, zero);
            Ok(m)
        }
    };
}

tgsna_cplx!(
    /// Complex Single Precision implementation of `tgsna`
    ctgsna,
    f32,
    scnrm2,
    ctgexc,
    ctgsyl
);
tgsna_cplx!(
    /// Complex Double Precision implementation of `tgsna`
    ztgsna,
    f64,
    dznrm2,
    ztgexc,
    ztgsyl
);
