//! Truncated QR with column pivoting and stopping criteria: `geqp3rk`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes a truncated Householder QR factorization with column pivoting
//! of the leading block of an `m` by `n+nrhs` matrix, `A·P = Q·R`, stopping
//! after `kmax` columns or when the largest remaining column norm falls
//! below `abstol` (absolute) or `reltol` times the largest initial norm; the
//! `nrhs` extra columns are updated along (they receive `Qᴴ`). It uses
//! [`crate::laqp3rk`] for blocks and [`crate::laqp2rk`] for the rest.
//!
//! # Arguments
//! - `m`, `n`, `nrhs`, `kmax`: The shape and the column limit.
//! - `abstol`, `reltol`: `[in,out]` the tolerances; negative values disable
//!   the test, non-negative ones are raised to `2·safmin` and `eps`.
//! - `a`, `lda`: The matrix; overwritten by the factorization.
//! - `k`, `maxc2nrmk`, `relmaxc2nrmk`: `[out]` the number of columns
//!   factorized, the largest remaining column norm and its ratio to the
//!   initial one (left untouched on the paths where the reference leaves
//!   them unassigned).
//! - `jpiv`, `tau`: `[out]` the column permutation and reflector scalars.
//! - `work`: Real routines `max(1, 3n + nrhs - 1)` entries at least (the
//!   preferred size is from `geqp3rk_work_size`); the first `2n` hold the
//!   column norms. Complex routines take `n + nrhs - 1` entries plus a real
//!   `rwork` of `2n`. `work(1)` returns the optimal length.
//! - `iwork`: `n - 1` integers.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `nrhs` (3), `kmax` (4), `abstol` (5, NaN),
//! `reltol` (6, NaN), `lda` (8) and `work` (15 real, 16 complex).
//!
//! # Returns
//! `Ok(info)`: `0`, or the position of a NaN or overflow as in the
//! reference.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::cognitive_complexity
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::iamax::{idamax, isamax};
use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::laqp2rk::{claqp2rk, dlaqp2rk, slaqp2rk, zlaqp2rk};
use crate::laqp3rk::{claqp3rk, dlaqp3rk, slaqp3rk, zlaqp3rk};

type Fa<T> = FortranArray<T>;

type Qp2<T, R> = fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    R,
    R,
    i32,
    R,
    &mut Fa<T>,
    i32,
    &mut i32,
    &mut R,
    &mut R,
    &mut Fa<i32>,
    &mut Fa<T>,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<T>,
) -> i32;
type Qp3<T, R> = fn(
    i32,
    i32,
    i32,
    i32,
    &mut i32,
    R,
    R,
    i32,
    R,
    &mut Fa<T>,
    i32,
    &mut bool,
    &mut i32,
    &mut R,
    &mut R,
    &mut Fa<i32>,
    &mut Fa<T>,
    &mut Fa<R>,
    &mut Fa<R>,
    &mut Fa<T>,
    &mut Fa<T>,
    i32,
    &mut Fa<i32>,
) -> i32;

/// Everything that differs between the four precisions.
struct Kit<T: Number, R: Number> {
    eps: R,
    safmin: R,
    overflow: R,
    nrm2: fn(i32, &Fa<T>, i32) -> R,
    iamax: fn(i32, &Fa<R>, i32) -> i32,
    qp2: Qp2<T, R>,
    qp3: Qp3<T, R>,
    name: &'static str,
    cplx: bool,
}

/// The factorization proper. `vnb` holds the partial column norms in
/// `vnb[..n]` and the exact ones in `vnb[n..2n]`; `cw` is the scratch for the
/// panel (`auxv`, then `F`). Returns `Ok(info)`; the caller sets `work(1)`.
fn geqp3rk_core<T, R>(
    kit: &Kit<T, R>,
    m: i32,
    n: i32,
    nrhs: i32,
    kmax: i32,
    abstol: &mut R,
    reltol: &mut R,
    a: &mut Fa<T>,
    lda: i32,
    k: &mut i32,
    maxc2nrmk: &mut R,
    relmaxc2nrmk: &mut R,
    jpiv: &mut Fa<i32>,
    tau: &mut Fa<T>,
    vnb: &mut [R],
    cw: &mut [T],
    iwork: &mut Fa<i32>,
    lwork: i32,
    lwkopt: i32,
    mut nb: i32,
) -> i32
where
    T: Scalar<Real = R> + Number,
    R: RealScalar + Number + num_core::Float,
{
    let (zero, one, two) = (R::zero(), R::one(), R::one() + R::one());
    let czero = T::from_real(zero);
    let mut info = 0i32;
    let minmn = m.min(n);
    let (nu, ldu) = (n as usize, lda as usize);
    let ia = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldu;
    {
        let jp = jpiv.get_data_mut();
        for j in 1..=nu {
            jp[j - 1] = j as i32;
        }
    }
    for j in 1..=n {
        let col = vget(a.get_data(), ia(1, j), 1, m as usize);
        vnb[(j - 1) as usize] = (kit.nrm2)(m, &col, 1);
        vnb[(n + j - 1) as usize] = vnb[(j - 1) as usize];
    }
    let kp1 = {
        let v = vget(vnb, 0, 1, nu);
        (kit.iamax)(n, &v, 1)
    };
    let maxc2nrm = vnb[(kp1 - 1) as usize];
    let tau_d = tau.get_data_mut();
    let zero_tau = |tau_d: &mut [T]| {
        for j in 1..=minmn {
            tau_d[(j - 1) as usize] = czero;
        }
    };
    if maxc2nrm.is_nan() {
        *k = 0;
        *maxc2nrmk = maxc2nrm;
        *relmaxc2nrmk = maxc2nrm;
        return kp1;
    }
    if maxc2nrm == zero {
        *k = 0;
        *maxc2nrmk = zero;
        *relmaxc2nrmk = zero;
        zero_tau(tau_d);
        return info;
    }
    if maxc2nrm > kit.overflow {
        info = n + kp1;
    }
    if kmax == 0 {
        *k = 0;
        *maxc2nrmk = maxc2nrm;
        *relmaxc2nrmk = one;
        zero_tau(tau_d);
        return info;
    }
    if *abstol >= zero {
        let t2 = two * kit.safmin;
        *abstol = if t2 > *abstol { t2 } else { *abstol };
    }
    if *reltol >= zero {
        *reltol = if kit.eps > *reltol { kit.eps } else { *reltol };
    }
    let jmax = kmax.min(minmn);
    if maxc2nrm <= *abstol || one <= *reltol {
        *k = 0;
        *maxc2nrmk = maxc2nrm;
        *relmaxc2nrmk = one;
        zero_tau(tau_d);
        return info;
    }
    let mut nbmin = 2;
    let mut nx = 0;
    if nb > 1 && nb < minmn {
        nx = 0.max(ilaenv(3, kit.name, " ", m, n, -1, -1));
        if nx < minmn && lwork < lwkopt {
            nb = (lwork - 2 * n) / (n + 1);
            nbmin = 2.max(ilaenv(2, kit.name, " ", m, n, -1, -1));
        }
    }
    let mut done = false;
    let mut j = 1i32;
    let jmaxb = kmax.min(minmn - nx);
    if nb >= nbmin && nb < jmax && jmaxb > 0 {
        while j <= jmaxb {
            let mut jb = nb.min(jmaxb - j + 1);
            let n_sub = n - j + 1;
            let ioffset = j - 1;
            let ncols = (n_sub + nrhs) as usize;
            let mut a_sub = block(a.get_data(), ia(1, j), ldu, ldu, ncols);
            let mut jp_sub = vget(jpiv.get_data(), (j - 1) as usize, 1, n_sub as usize);
            let tl = (minmn - j + 1) as usize;
            let mut tau_sub = vget(tau_d, (j - 1) as usize, 1, tl);
            let mut v1 = vget(vnb, (j - 1) as usize, 1, n_sub as usize);
            let mut v2 = vget(vnb, (n + j - 1) as usize, 1, n_sub as usize);
            let ldf = (n + nrhs - j + 1) as usize;
            let mut auxv = vget(cw, 0, 1, jb as usize);
            let mut f_sub = block(cw, jb as usize, ldf, ldf, jb as usize);
            let mut iw_sub = vget(iwork.get_data(), 0, 1, (n_sub as usize).max(1));
            let mut jbf = 0i32;
            let (mut mx, mut rl) = (*maxc2nrmk, *relmaxc2nrmk);
            let iinfo = (kit.qp3)(
                m,
                n_sub,
                nrhs,
                ioffset,
                &mut jb,
                *abstol,
                *reltol,
                kp1,
                maxc2nrm,
                &mut a_sub,
                lda,
                &mut done,
                &mut jbf,
                &mut mx,
                &mut rl,
                &mut jp_sub,
                &mut tau_sub,
                &mut v1,
                &mut v2,
                &mut auxv,
                &mut f_sub,
                ldf as i32,
                &mut iw_sub,
            );
            *maxc2nrmk = mx;
            *relmaxc2nrmk = rl;
            put_block(a.get_data_mut(), ia(1, j), ldu, ldu, ncols, &a_sub);
            vput(
                jpiv.get_data_mut(),
                (j - 1) as usize,
                1,
                n_sub as usize,
                &jp_sub,
            );
            vput(tau_d, (j - 1) as usize, 1, tl, &tau_sub);
            vput(vnb, (j - 1) as usize, 1, n_sub as usize, &v1);
            vput(vnb, (n + j - 1) as usize, 1, n_sub as usize, &v2);
            vput(cw, 0, 1, jb as usize, &auxv);
            put_block(cw, jb as usize, ldf, ldf, jb as usize, &f_sub);
            vput(iwork.get_data_mut(), 0, 1, (n_sub as usize).max(1), &iw_sub);
            if iinfo > n_sub && info == 0 {
                info = 2 * ioffset + iinfo;
            }
            if done {
                *k = ioffset + jbf;
                if iinfo <= n_sub && iinfo > 0 {
                    info = ioffset + iinfo;
                }
                return info;
            }
            j += jbf;
        }
    }
    if j <= jmax {
        let n_sub = n - j + 1;
        let ioffset = j - 1;
        let ncols = (n_sub + nrhs) as usize;
        let mut a_sub = block(a.get_data(), ia(1, j), ldu, ldu, ncols);
        let mut jp_sub = vget(jpiv.get_data(), (j - 1) as usize, 1, n_sub as usize);
        let tl = (minmn - j + 1) as usize;
        let mut tau_sub = vget(tau_d, (j - 1) as usize, 1, tl);
        let mut v1 = vget(vnb, (j - 1) as usize, 1, n_sub as usize);
        let mut v2 = vget(vnb, (n + j - 1) as usize, 1, n_sub as usize);
        let wl = cw.len();
        let mut w2 = vget(cw, 0, 1, wl);
        let mut kf = 0i32;
        let (mut mx, mut rl) = (*maxc2nrmk, *relmaxc2nrmk);
        let iinfo = (kit.qp2)(
            m,
            n_sub,
            nrhs,
            ioffset,
            jmax - j + 1,
            *abstol,
            *reltol,
            kp1,
            maxc2nrm,
            &mut a_sub,
            lda,
            &mut kf,
            &mut mx,
            &mut rl,
            &mut jp_sub,
            &mut tau_sub,
            &mut v1,
            &mut v2,
            &mut w2,
        );
        *maxc2nrmk = mx;
        *relmaxc2nrmk = rl;
        put_block(a.get_data_mut(), ia(1, j), ldu, ldu, ncols, &a_sub);
        vput(
            jpiv.get_data_mut(),
            (j - 1) as usize,
            1,
            n_sub as usize,
            &jp_sub,
        );
        vput(tau_d, (j - 1) as usize, 1, tl, &tau_sub);
        vput(vnb, (j - 1) as usize, 1, n_sub as usize, &v1);
        vput(vnb, (n + j - 1) as usize, 1, n_sub as usize, &v2);
        vput(cw, 0, 1, wl, &w2);
        *k = j - 1 + kf;
        if iinfo > n_sub && info == 0 {
            info = 2 * ioffset + iinfo;
        } else if iinfo <= n_sub && iinfo > 0 {
            info = ioffset + iinfo;
        }
    } else {
        *k = jmax;
        if *k < minmn {
            let sub = vget(vnb, *k as usize, 1, (n - *k) as usize);
            let jmaxc2nrm = *k + (kit.iamax)(n - *k, &sub, 1);
            *maxc2nrmk = vnb[(jmaxc2nrm - 1) as usize];
            *relmaxc2nrmk = if *k == 0 { one } else { *maxc2nrmk / maxc2nrm };
            for jj in *k + 1..=minmn {
                tau_d[(jj - 1) as usize] = czero;
            }
        } else if kit.cplx {
            *maxc2nrmk = zero;
            *relmaxc2nrmk = zero;
        }
    }
    info
}

/// Argument checks shared by the wrappers; returns `(minmn, nb, lwkopt)`.
fn geqp3rk_check<R: num_core::Float>(
    kit_name: &str,
    cplx: bool,
    m: i32,
    n: i32,
    nrhs: i32,
    kmax: i32,
    abstol: R,
    reltol: R,
    lda: i32,
    lwork: i32,
) -> Result<(i32, i32)> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            3,
            "NRHS must be non-negative",
        ));
    } else if kmax < 0 {
        return Err(LapackError::invalid_argument(
            4,
            "KMAX must be non-negative",
        ));
    } else if abstol.is_nan() {
        return Err(LapackError::invalid_argument(5, "ABSTOL must not be NaN"));
    } else if reltol.is_nan() {
        return Err(LapackError::invalid_argument(6, "RELTOL must not be NaN"));
    } else if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            8,
            "LDA must be at least max(1, M)",
        ));
    }
    let (iws, nb, lwkopt);
    if m.min(n) == 0 {
        iws = 1;
        nb = 0;
        lwkopt = 1;
    } else {
        iws = if cplx { n + nrhs - 1 } else { 3 * n + nrhs - 1 };
        nb = ilaenv(1, kit_name, " ", m, n, -1, -1);
        lwkopt = 2 * n + nb * (n + nrhs + 1);
    }
    if lwork < iws {
        return Err(LapackError::invalid_argument(
            if cplx { 16 } else { 15 },
            "LWORK is too small",
        ));
    }
    Ok((nb, lwkopt))
}

macro_rules! geqp3rk_real {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $lamch:ident, $nrm2:ident, $iamax:ident,
     $qp2:ident, $qp3:ident, $ilaname:literal) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, nrhs: i32, kmax: i32, abstol: &mut $t, reltol: &mut $t,
            a: &mut FortranArray<$t>, lda: i32, k: &mut i32, maxc2nrmk: &mut $t,
            relmaxc2nrmk: &mut $t, jpiv: &mut FortranArray<i32>, tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>, iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let lwork = work.get_data().len() as i32;
            let (nb, lwkopt) = match geqp3rk_check($ilaname, false, m, n, nrhs, kmax, *abstol, *reltol, lda, lwork) {
                Ok(v) => v,
                Err(e) => {
                    // the reference stores LWKOPT in WORK(1) before testing LWORK
                    return Err(e);
                }
            };
            let cl = lwkopt as $t;
            work.get_data_mut()[0] = cl;
            if m.min(n) == 0 {
                *k = 0;
                *maxc2nrmk = 0.0;
                *relmaxc2nrmk = 0.0;
                return Ok(0);
            }
            let kit = Kit::<$t, $t> {
                eps: $lamch(MachineParam::Eps),
                safmin: $lamch(MachineParam::SafeMin),
                overflow: $lamch(MachineParam::OverflowThreshold),
                nrm2: $nrm2,
                iamax: $iamax,
                qp2: $qp2,
                qp3: $qp3,
                name: $ilaname,
                cplx: false,
            };
            let (vnb, cw) = work.get_data_mut().split_at_mut(2 * n as usize);
            let info = geqp3rk_core(
                &kit, m, n, nrhs, kmax, abstol, reltol, a, lda, k, maxc2nrmk, relmaxc2nrmk, jpiv,
                tau, vnb, cw, iwork, lwork, lwkopt, nb,
            );
            work.get_data_mut()[0] = cl;
            Ok(info)
        }

        /// The `work` length the routine needs for the preferred block size.
        #[must_use]
        pub fn $size(m: i32, n: i32, nrhs: i32) -> usize {
            if m.min(n) == 0 {
                return 1;
            }
            let nb = ilaenv(1, $ilaname, " ", m, n, -1, -1);
            (2 * n + nb * (n + nrhs + 1)).max(1) as usize
        }
    };
}

macro_rules! geqp3rk_complex {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $lamch:ident, $nrm2:ident,
     $iamax:ident, $qp2:ident, $qp3:ident, $ilaname:literal) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, nrhs: i32, kmax: i32, abstol: &mut $r, reltol: &mut $r,
            a: &mut FortranArray<$t>, lda: i32, k: &mut i32, maxc2nrmk: &mut $r,
            relmaxc2nrmk: &mut $r, jpiv: &mut FortranArray<i32>, tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>, rwork: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let lwork = work.get_data().len() as i32;
            let (nb, lwkopt) = geqp3rk_check($ilaname, true, m, n, nrhs, kmax, *abstol, *reltol, lda, lwork)?;
            let cl = <$t as Scalar>::from_real(lwkopt as $r);
            work.get_data_mut()[0] = cl;
            if m.min(n) == 0 {
                *k = 0;
                *maxc2nrmk = 0.0;
                *relmaxc2nrmk = 0.0;
                return Ok(0);
            }
            let kit = Kit::<$t, $r> {
                eps: $lamch(MachineParam::Eps),
                safmin: $lamch(MachineParam::SafeMin),
                overflow: $lamch(MachineParam::OverflowThreshold),
                nrm2: $nrm2,
                iamax: $iamax,
                qp2: $qp2,
                qp3: $qp3,
                name: $ilaname,
                cplx: true,
            };
            let info = geqp3rk_core(
                &kit, m, n, nrhs, kmax, abstol, reltol, a, lda, k, maxc2nrmk, relmaxc2nrmk, jpiv,
                tau, rwork.get_data_mut(), work.get_data_mut(), iwork, lwork, lwkopt, nb,
            );
            work.get_data_mut()[0] = cl;
            Ok(info)
        }

        /// The `work` length the routine needs for the preferred block size.
        #[must_use]
        pub fn $size(m: i32, n: i32, nrhs: i32) -> usize {
            if m.min(n) == 0 {
                return 1;
            }
            let nb = ilaenv(1, $ilaname, " ", m, n, -1, -1);
            (2 * n + nb * (n + nrhs + 1)).max(1) as usize
        }
    };
}

geqp3rk_real!(
    /// Real Single Precision implementation of `geqp3rk`
    sgeqp3rk,
    sgeqp3rk_work_size,
    f32,
    slamch,
    snrm2,
    isamax,
    slaqp2rk,
    slaqp3rk,
    "SGEQP3RK"
);
geqp3rk_real!(
    /// Real Double Precision implementation of `geqp3rk`
    dgeqp3rk,
    dgeqp3rk_work_size,
    f64,
    dlamch,
    dnrm2,
    idamax,
    dlaqp2rk,
    dlaqp3rk,
    "DGEQP3RK"
);
geqp3rk_complex!(
    /// Complex Single Precision implementation of `geqp3rk`
    cgeqp3rk,
    cgeqp3rk_work_size,
    Complex<f32>,
    f32,
    slamch,
    scnrm2,
    isamax,
    claqp2rk,
    claqp3rk,
    "CGEQP3RK"
);
geqp3rk_complex!(
    /// Complex Double Precision implementation of `geqp3rk`
    zgeqp3rk,
    zgeqp3rk_work_size,
    Complex<f64>,
    f64,
    dlamch,
    dznrm2,
    idamax,
    zlaqp2rk,
    zlaqp3rk,
    "ZGEQP3RK"
);
