//! Estimates reciprocal condition numbers for specified eigenvalues and/or
//! right eigenvectors of an upper quasi-triangular matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trsna` estimates reciprocal condition numbers for specified eigenvalues
//! and/or right eigenvectors of an upper quasi-triangular matrix `T` (in
//! canonical Schur form, real) or upper triangular matrix (complex). The
//! associated left and right eigenvectors are supplied in `VL` and `VR`, as
//! returned by [`crate::trevc3`] (or [`crate::geev`] / `geevx`).
//!
//! The real forms are `strsna`/`dtrsna`; the complex ones `ctrsna`/`ztrsna`.
//!
//! # Arguments
//! - `job`: [`Sense::Eigenvalues`] (`s` only), [`Sense::Subspace`] (`sep`
//!   only) or [`Sense::Both`]; [`Sense::None`] is rejected.
//! - `howmny`: [`Howmny::All`] or [`Howmny::Selected`] (use `select`).
//! - `select`: Which eigenpairs to process (`Selected` only). For a complex
//!   conjugate pair of a real `T`, either flag selects both.
//! - `n`, `t`, `ldt`: The matrix `T`.
//! - `vl`, `ldvl`, `vr`, `ldvr`: The left and right eigenvectors (when `s` is
//!   wanted), columns in the order of the selected eigenvalues.
//! - `s`: `[out]` reciprocal condition numbers of the eigenvalues.
//! - `sep`: `[out]` estimated reciprocal condition numbers of the
//!   eigenvectors.
//! - `mm`: The number of columns available in `s`, `sep`, `vl`, `vr`.
//! - `work`, `ldwork`: Workspace matrix with `ldwork >= n` (when `sep` is
//!   wanted) and at least `n+6` columns (real) / `n+1` columns (complex).
//! - `iwork` (real): integer workspace, dimension `2*(n-1)`.
//! - `rwork` (complex): real workspace, dimension `n`.
//!
//! # Errors
//! Validates `job` (1), `howmny` (2), `n` (4), `ldt` (6), `ldvl` (8), `ldvr`
//! (10), `mm` (13), `ldwork` (15) and the sizes of `work`, `iwork`/`rwork`.
//!
//! # Returns
//! `Ok(m)`, the number of columns used by the selected eigenpairs.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::dot::{cdotc, zdotc};
use crate::blas::iamax::{icamax, izamax};
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::csrscl::{csrscl, zdrscl};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vector};
use crate::lacn2::{clacn2, dlacn2, slacn2, zlacn2};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::{dlapy2, slapy2};
use crate::laqtr::{dlaqtr, slaqtr};
use crate::latrs::{clatrs, zlatrs};
use crate::options::{Compz, Diag, Howmny, Sense, Trans, Uplo};
use crate::trexc::{ctrexc, dtrexc, strexc, ztrexc};
use crate::trsyl::dotp;

type Lacn2R<R> = fn(
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<i32>,
    &mut R,
    &mut i32,
    &mut [i32; 3],
);
type Lacn2C<T, R> =
    fn(i32, &mut FortranArray<T>, &mut FortranArray<T>, &mut R, &mut i32, &mut [i32; 3]);
type Laqtr<R> = fn(
    bool,
    bool,
    i32,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    R,
    &mut R,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
) -> i32;
type TrexcR<R> = fn(
    Compz,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut i32,
    &mut i32,
    &mut FortranArray<R>,
) -> Result<i32>;
type TrexcC<T> =
    fn(Compz, i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, i32, i32) -> Result<()>;

macro_rules! trsna_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $lapy2:ident, $trexc:ident,
     $lacn2:ident, $laqtr:ident, $nrm2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: Sense,
            howmny: Howmny,
            select: &[bool],
            n: i32,
            t: &FortranArray<$t>,
            ldt: i32,
            vl: &FortranArray<$t>,
            ldvl: i32,
            vr: &FortranArray<$t>,
            ldvr: i32,
            s: &mut FortranArray<$t>,
            sep: &mut FortranArray<$t>,
            mm: i32,
            work: &mut FortranArray<$t>,
            ldwork: i32,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            trsna_r::<$t>(
                job, howmny, select, n, t, ldt, vl, ldvl, vr, ldvr, s, sep, mm, work, ldwork,
                iwork,
                ($lamch(MachineParam::Precision), $lamch(MachineParam::SafeMin)),
                $lapy2, $trexc, $lacn2, $laqtr, $nrm2,
            )
        }
    };
}
macro_rules! trsna_complex {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lamch:ident, $trexc:ident, $lacn2:ident,
     $latrs:ident, $drscl:ident, $izamax:ident, $dotc:ident, $nrm2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: Sense,
            howmny: Howmny,
            select: &[bool],
            n: i32,
            t: &FortranArray<$t>,
            ldt: i32,
            vl: &FortranArray<$t>,
            ldvl: i32,
            vr: &FortranArray<$t>,
            ldvr: i32,
            s: &mut FortranArray<$r>,
            sep: &mut FortranArray<$r>,
            mm: i32,
            work: &mut FortranArray<$t>,
            ldwork: i32,
            rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            trsna_c::<$t, $r>(
                job, howmny, select, n, t, ldt, vl, ldvl, vr, ldvr, s, sep, mm, work, ldwork,
                rwork,
                ($lamch(MachineParam::Precision), $lamch(MachineParam::SafeMin)),
                $trexc, $lacn2, $latrs, $drscl, $izamax, $dotc, $nrm2,
            )
        }
    };
}

trsna_real!(
    /// Real Single Precision implementation of trsna
    strsna,
    f32,
    slamch,
    slapy2,
    strexc,
    slacn2,
    slaqtr,
    snrm2
);
trsna_real!(
    /// Real Double Precision implementation of trsna
    dtrsna,
    f64,
    dlamch,
    dlapy2,
    dtrexc,
    dlacn2,
    dlaqtr,
    dnrm2
);
trsna_complex!(
    /// Complex Single Precision implementation of trsna
    ctrsna,
    Complex<f32>,
    f32,
    slamch,
    ctrexc,
    clacn2,
    clatrs,
    csrscl,
    icamax,
    cdotc,
    scnrm2
);
trsna_complex!(
    /// Complex Double Precision implementation of trsna
    ztrsna,
    Complex<f64>,
    f64,
    dlamch,
    ztrexc,
    zlacn2,
    zlatrs,
    zdrscl,
    izamax,
    zdotc,
    dznrm2
);

struct Spec {
    wants: bool,
    wantsp: bool,
}

/// Checks the arguments that precede the selection count (`INFO = -1 ... -10`).
fn validate_head(
    job: Sense,
    howmny: Howmny,
    n: i32,
    ldt: i32,
    ldvl: i32,
    ldvr: i32,
) -> Result<Spec> {
    let wantbh = job == Sense::Both;
    let wants = job == Sense::Eigenvalues || wantbh;
    let wantsp = job == Sense::Subspace || wantbh;
    if !wants && !wantsp {
        return Err(LapackError::invalid_argument(
            1,
            "JOB must be Eigenvalues, Subspace or Both",
        ));
    }
    if howmny != Howmny::All && howmny != Howmny::Selected {
        return Err(LapackError::invalid_argument(
            2,
            "HOWMNY must be All or Selected",
        ));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if ldt < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDT must be at least max(1, N)",
        ));
    }
    if ldvl < 1 || (wants && ldvl < n) {
        return Err(LapackError::invalid_argument(
            8,
            "LDVL must be at least 1, and N if eigenvalue condition numbers are wanted",
        ));
    }
    if ldvr < 1 || (wants && ldvr < n) {
        return Err(LapackError::invalid_argument(
            10,
            "LDVR must be at least 1, and N if eigenvalue condition numbers are wanted",
        ));
    }
    Ok(Spec { wants, wantsp })
}

/// Checks `MM` and `LDWORK` (`INFO = -13`, `-16`).
fn validate_tail(sp: &Spec, n: i32, mm: i32, m: i32, ldwork: i32) -> Result<()> {
    if mm < m {
        return Err(LapackError::invalid_argument(13, "MM must be at least M"));
    }
    if ldwork < 1 || (sp.wantsp && ldwork < n) {
        return Err(LapackError::invalid_argument(
            15,
            "LDWORK must be at least 1, and N if sep is wanted",
        ));
    }
    Ok(())
}

fn trsna_r<R: RealScalar + Number>(
    job: Sense,
    howmny: Howmny,
    select: &[bool],
    n: i32,
    t: &FortranArray<R>,
    ldt: i32,
    vl: &FortranArray<R>,
    ldvl: i32,
    vr: &FortranArray<R>,
    ldvr: i32,
    s: &mut FortranArray<R>,
    sep: &mut FortranArray<R>,
    mm: i32,
    work: &mut FortranArray<R>,
    ldwork: i32,
    iwork: &mut FortranArray<i32>,
    (eps, safmin): (R, R),
    lapy2: fn(R, R) -> R,
    trexc: TrexcR<R>,
    lacn2: Lacn2R<R>,
    laqtr: Laqtr<R>,
    nrm2: fn(i32, &FortranArray<R>, i32) -> R,
) -> Result<i32> {
    let sp = validate_head(job, howmny, n, ldt, ldvl, ldvr)?;
    let somcon = howmny == Howmny::Selected;
    let nu = n.max(0) as usize;
    let tu = ldt.max(1) as usize;
    let td = t.get_data();
    let sub = |k: usize| td[(k - 1) * tu + k]; // T(k+1, k)
    // Number of columns the selection needs.
    let m = if somcon {
        let mut m = 0;
        let mut pair = false;
        for k in 1..=nu {
            if pair {
                pair = false;
            } else if k < nu {
                if sub(k) == R::zero() {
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
    validate_tail(&sp, n, mm, m, ldwork)?;
    let (wants, wantsp) = (sp.wants, sp.wantsp);
    if nu == 0 {
        return Ok(m);
    }
    let (zero, one, two) = (R::zero(), R::one(), R::one() + R::one());
    if nu == 1 {
        if somcon && !select[0] {
            return Ok(m);
        }
        if wants {
            s.get_data_mut()[0] = one;
        }
        if wantsp {
            sep.get_data_mut()[0] = td[0].abs();
        }
        return Ok(m);
    }
    let ldw = ldwork as usize;
    if wantsp {
        if work.get_data().len() < ldw * (nu + 6) {
            return Err(LapackError::invalid_argument(
                14,
                "WORK must have at least N+6 columns",
            ));
        }
        if iwork.get_data().len() < 2 * (nu - 1) {
            return Err(LapackError::invalid_argument(
                16,
                "IWORK must hold at least 2*(N-1) elements",
            ));
        }
    }
    let smlnum = safmin / eps;
    let bignum = one / smlnum;
    let (ldvlu, ldvru) = (ldvl as usize, ldvr as usize);
    let vld = vl.get_data();
    let vrd = vr.get_data();

    let mut ks = 0usize;
    let mut pair = false;
    let mut scale = one;
    for k in 1..=nu {
        if pair {
            pair = false;
            continue;
        } else if k < nu {
            pair = sub(k) != zero;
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
            let col = |d: &[R], ld: usize, c: usize| d[(c - 1) * ld..(c - 1) * ld + nu].to_vec();
            let nrm = |v: Vec<R>| nrm2(n, &vector(&v), 1);
            let s_d = s.get_data_mut();
            if !pair {
                let prod = dotp(n, vrd, (ks - 1) * ldvru, 1, vld, (ks - 1) * ldvlu, 1);
                let rnrm = nrm(col(vrd, ldvru, ks));
                let lnrm = nrm(col(vld, ldvlu, ks));
                s_d[ks - 1] = prod.abs() / (rnrm * lnrm);
            } else {
                let mut prod1 = dotp(n, vrd, (ks - 1) * ldvru, 1, vld, (ks - 1) * ldvlu, 1);
                prod1 = prod1 + dotp(n, vrd, ks * ldvru, 1, vld, ks * ldvlu, 1);
                let mut prod2 = dotp(n, vld, (ks - 1) * ldvlu, 1, vrd, ks * ldvru, 1);
                prod2 = prod2 - dotp(n, vld, ks * ldvlu, 1, vrd, (ks - 1) * ldvru, 1);
                let rnrm = lapy2(nrm(col(vrd, ldvru, ks)), nrm(col(vrd, ldvru, ks + 1)));
                let lnrm = lapy2(nrm(col(vld, ldvlu, ks)), nrm(col(vld, ldvlu, ks + 1)));
                let cond = lapy2(prod1, prod2) / (rnrm * lnrm);
                s_d[ks - 1] = cond;
                s_d[ks] = cond;
            }
        }
        if wantsp {
            let w = work.get_data_mut();
            // WORK(1:n,1:n) = T (full copy, leading dimension ldwork).
            for j in 0..nu {
                for i in 0..nu {
                    w[i + j * ldw] = td[i + j * tu];
                }
            }
            let mut ifst = k as i32;
            let mut ilst = 1;
            let mut tm = block(w, 0, ldw, nu, nu);
            let mut dummy = FortranArray::new(&[zero], &[1, 1]);
            let mut wcol = vector(&w[nu * ldw..nu * ldw + nu]);
            let ierr = trexc(
                Compz::NoVectors,
                n,
                &mut tm,
                n,
                &mut dummy,
                1,
                &mut ifst,
                &mut ilst,
                &mut wcol,
            )?;
            put_block(w, 0, ldw, nu, nu, &tm);
            w[nu * ldw..nu * ldw + nu].copy_from_slice(wcol.get_data());
            let est;
            if ierr == 1 || ierr == 2 {
                scale = one;
                est = bignum;
            } else {
                let (n2, nn);
                let mut mu = zero;
                if w[1] == zero {
                    for i in 2..=nu {
                        w[(i - 1) + (i - 1) * ldw] = w[(i - 1) + (i - 1) * ldw] - w[0];
                    }
                    n2 = 1;
                    nn = nu - 1;
                } else {
                    mu = w[ldw].abs().sqrt() * w[1].abs().sqrt();
                    let delta = lapy2(mu, w[1]);
                    let cs = mu / delta;
                    let sn = -w[1] / delta;
                    for j in 3..=nu {
                        w[1 + (j - 1) * ldw] = cs * w[1 + (j - 1) * ldw];
                        w[(j - 1) + (j - 1) * ldw] = w[(j - 1) + (j - 1) * ldw] - w[0];
                    }
                    w[1 + ldw] = zero;
                    w[nu * ldw] = two * mu;
                    for i in 2..nu {
                        w[(i - 1) + nu * ldw] = sn * w[i * ldw];
                    }
                    n2 = 2;
                    nn = 2 * (nu - 1);
                }
                // T(2:n, 2:n) of the work matrix, as a compact block.
                let tb = block(w, 1 + ldw, ldw, nu - 1, nu - 1);
                let bcol = vector(&w[nu * ldw..nu * ldw + nu - 1]);
                let mut est_v = zero;
                let mut kase = 0;
                let mut isave = [0i32; 3];
                let (voff, xoff, soff) = ((nu + 1) * ldw, (nu + 3) * ldw, (nu + 5) * ldw);
                loop {
                    let mut v = vector(&w[voff..voff + nn]);
                    let mut x = vector(&w[xoff..xoff + 2 * (nu - 1)]);
                    lacn2(
                        nn as i32, &mut v, &mut x, iwork, &mut est_v, &mut kase, &mut isave,
                    );
                    w[voff..voff + nn].copy_from_slice(&v.get_data()[..nn]);
                    w[xoff..xoff + 2 * (nu - 1)].copy_from_slice(x.get_data());
                    if kase == 0 {
                        break;
                    }
                    let mut x = vector(&w[xoff..xoff + 2 * (nu - 1)]);
                    let mut sc = vector(&w[soff..soff + nu - 1]);
                    let (ltran, lreal) = (kase == 1, n2 == 1);
                    let _ierr = laqtr(
                        ltran,
                        lreal,
                        n - 1,
                        &tb,
                        n - 1,
                        &bcol,
                        mu,
                        &mut scale,
                        &mut x,
                        &mut sc,
                    );
                    w[xoff..xoff + 2 * (nu - 1)].copy_from_slice(x.get_data());
                    w[soff..soff + nu - 1].copy_from_slice(sc.get_data());
                }
                est = est_v;
            }
            let sd = sep.get_data_mut();
            sd[ks - 1] = scale / est.max(smlnum);
            if pair {
                sd[ks] = sd[ks - 1];
            }
        }
        if pair {
            ks += 1;
        }
    }
    Ok(m)
}

fn trsna_c<T, R>(
    job: Sense,
    howmny: Howmny,
    select: &[bool],
    n: i32,
    t: &FortranArray<T>,
    ldt: i32,
    vl: &FortranArray<T>,
    ldvl: i32,
    vr: &FortranArray<T>,
    ldvr: i32,
    s: &mut FortranArray<R>,
    sep: &mut FortranArray<R>,
    mm: i32,
    work: &mut FortranArray<T>,
    ldwork: i32,
    rwork: &mut FortranArray<R>,
    (eps, safmin): (R, R),
    trexc: TrexcC<T>,
    lacn2: Lacn2C<T, R>,
    latrs: fn(
        Uplo,
        Trans,
        Diag,
        bool,
        i32,
        &FortranArray<T>,
        i32,
        &mut FortranArray<T>,
        &mut FortranArray<R>,
    ) -> Result<R>,
    drscl: fn(i32, R, &mut FortranArray<T>, i32),
    izamax: fn(i32, &FortranArray<T>, i32) -> i32,
    dotc: fn(i32, &FortranArray<T>, i32, &FortranArray<T>, i32) -> T,
    nrm2: fn(i32, &FortranArray<T>, i32) -> R,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let sp = validate_head(job, howmny, n, ldt, ldvl, ldvr)?;
    let somcon = howmny == Howmny::Selected;
    let nu = n.max(0) as usize;
    let m = if somcon {
        select[..nu].iter().filter(|&&b| b).count() as i32
    } else {
        n
    };
    validate_tail(&sp, n, mm, m, ldwork)?;
    let (wants, wantsp) = (sp.wants, sp.wantsp);
    if nu == 0 {
        return Ok(m);
    }
    let (zero, one) = (R::zero(), R::one());
    let td = t.get_data();
    let tu = ldt as usize;
    if nu == 1 {
        if somcon && !select[0] {
            return Ok(m);
        }
        if wants {
            s.get_data_mut()[0] = one;
        }
        if wantsp {
            sep.get_data_mut()[0] = td[0].modulus();
        }
        return Ok(m);
    }
    let ldw = ldwork as usize;
    if wantsp && work.get_data().len() < ldw * (nu + 1) {
        return Err(LapackError::invalid_argument(
            14,
            "WORK must have at least N+1 columns",
        ));
    }
    let smlnum = safmin / eps;
    let (ldvlu, ldvru) = (ldvl as usize, ldvr as usize);
    let vld = vl.get_data();
    let vrd = vr.get_data();

    let mut ks = 1usize;
    for k in 1..=nu {
        if somcon && !select[k - 1] {
            continue;
        }
        if wants {
            let colv = |d: &[T], ld: usize, c: usize| vector(&d[(c - 1) * ld..(c - 1) * ld + nu]);
            let (vrc, vlc) = (colv(vrd, ldvru, ks), colv(vld, ldvlu, ks));
            let prod = dotc(n, &vrc, 1, &vlc, 1);
            let rnrm = nrm2(n, &vrc, 1);
            let lnrm = nrm2(n, &vlc, 1);
            s.get_data_mut()[ks - 1] = prod.modulus() / (rnrm * lnrm);
        }
        let mut skip = false;
        if wantsp {
            let w = work.get_data_mut();
            for j in 0..nu {
                for i in 0..nu {
                    w[i + j * ldw] = td[i + j * tu];
                }
            }
            let mut tm = block(w, 0, ldw, nu, nu);
            let mut dummy = FortranArray::new(&[T::zero()], &[1, 1]);
            trexc(Compz::NoVectors, n, &mut tm, n, &mut dummy, 1, k as i32, 1)?;
            put_block(w, 0, ldw, nu, nu, &tm);
            for i in 2..=nu {
                w[(i - 1) + (i - 1) * ldw] = w[(i - 1) + (i - 1) * ldw] - w[0];
            }
            sep.get_data_mut()[ks - 1] = zero;
            let mut est = zero;
            let mut kase = 0;
            let mut isave = [0i32; 3];
            let mut normin = false;
            let tb = block(w, 1 + ldw, ldw, nu - 1, nu - 1);
            let voff = nu * ldw;
            loop {
                let mut v = vector(&w[voff..voff + nu - 1]);
                let mut x = vector(&w[..nu]);
                lacn2(n - 1, &mut v, &mut x, &mut est, &mut kase, &mut isave);
                w[voff..voff + nu - 1].copy_from_slice(&v.get_data()[..nu - 1]);
                w[..nu].copy_from_slice(x.get_data());
                if kase == 0 {
                    break;
                }
                let mut x = vector(&w[..nu]);
                let trans = if kase == 1 {
                    Trans::ConjugateTranspose
                } else {
                    Trans::NoTranspose
                };
                let scale = latrs(
                    Uplo::Upper,
                    trans,
                    Diag::NonUnit,
                    normin,
                    n - 1,
                    &tb,
                    n - 1,
                    &mut x,
                    rwork,
                )?;
                normin = true;
                if scale != one {
                    let ix = izamax(n - 1, &x, 1) as usize;
                    let xnorm = x.get_data()[ix - 1].abs1();
                    if scale < xnorm * smlnum || scale == zero {
                        w[..nu].copy_from_slice(x.get_data());
                        skip = true;
                        break;
                    }
                    drscl(n, scale, &mut x, 1);
                }
                w[..nu].copy_from_slice(x.get_data());
            }
            if !skip {
                sep.get_data_mut()[ks - 1] = one / est.max(smlnum);
            }
        }
        ks += 1;
    }
    Ok(m)
}
