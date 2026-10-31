//! QZ iteration for a generalized eigenvalue problem (`hgeqz`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `hgeqz` reduces a matrix pair `(H, T)` (upper Hessenberg, upper
//! triangular) to generalized Schur form with the QZ algorithm, returning the
//! generalized eigenvalues `(alpha, beta)`.
//!
//! # Arguments
//! - `job`: `Eigenvalues` or `Schur`.
//! - `compq`, `compz`: `NoVectors`, `Update` or `Identity`.
//! - `n`, `ilo`, `ihi`, `h`, `ldh`, `t`, `ldt`: The pair and its active window.
//! - `alphar`, `alphai`, `beta`: `[out]` the eigenvalues (real case; the
//!   complex routines return `alpha` and `beta` directly).
//! - `q`, `ldq`, `z`, `ldz`: The accumulated transformations.
//! - `work`: Scratch of at least `max(1, n)` entries.
//!
//! # Errors
//! Validates `n` (4), `ilo` (5), `ihi` (6), `ldh` (8), `ldt` (10), `ldq`
//! (15), `ldz` (17) and `work` (19).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `1 <= i <= n` if the QZ iteration did not
//! converge (eigenvalues `i+1..n` are correct), `Ok(n + 1)` on a failure
//! other than non-convergence.

#![allow(
    clippy::branches_sharing_code,
    clippy::range_minus_one,
    clippy::manual_swap,
    unused_assignments,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    clippy::items_after_statements,
    clippy::useless_let_if_seq,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::while_let_loop,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::suboptimal_flops,
    clippy::int_plus_one,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::rot::{crot, zrot};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, vget, vput};
use crate::helpers::complex_math::csqrt;
use crate::helpers::jacobi::Ops;
use crate::ladiv::{cladiv, zladiv};
use crate::lag2::lag2;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanhs::{clanhs, zlanhs};
use crate::lanhs::{dlanhs, slanhs};
use crate::lapy2::lapy2;
use crate::lapy3::lapy3;
use crate::larfg::{dlarfg, slarfg};
use crate::lartg::lartg;
use crate::lartg::{clartg, zlartg};
use crate::lasv2::lasv2;
use crate::options::{Compz, Norm, SchurJob};

type Lanhs<R> = fn(Norm, i32, &FortranArray<R>, i32, &mut FortranArray<R>) -> R;
type Larfg<R> = fn(i32, &mut R, &mut FortranArray<R>, i32, &mut R);

macro_rules! hgeqz_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lanhs:ident, $larfg:ident, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: SchurJob, compq: Compz, compz: Compz, n: i32, ilo: i32, ihi: i32, h: &mut FortranArray<$r>,
            ldh: i32, t: &mut FortranArray<$r>, ldt: i32, alphar: &mut FortranArray<$r>,
            alphai: &mut FortranArray<$r>, beta: &mut FortranArray<$r>, q: &mut FortranArray<$r>, ldq: i32,
            z: &mut FortranArray<$r>, ldz: i32, work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let (safmin, eps, base) = ($lam(MachineParam::SafeMin), $lam(MachineParam::Eps), $lam(MachineParam::Base));
            hgeqz_real::<$r>(
                job, compq, compz, n, ilo, ihi, h, ldh, t, ldt, alphar, alphai, beta, q, ldq, z, ldz, work,
                safmin, eps * base, $lanhs, $larfg,
            )
        }
    };
}

hgeqz_wrapper!(
    /// Real Single Precision implementation of hgeqz
    shgeqz,
    f32,
    slanhs,
    slarfg,
    slamch
);
hgeqz_wrapper!(
    /// Real Double Precision implementation of hgeqz
    dhgeqz,
    f64,
    dlanhs,
    dlarfg,
    dlamch
);

/// `DROT` on two strided vectors of one array.
fn rot_s<R: RealScalar>(
    d: &mut [R],
    len: i32,
    xo: usize,
    incx: usize,
    yo: usize,
    incy: usize,
    c: R,
    s: R,
) {
    for k in 0..len.max(0) as usize {
        let (xi, yi) = (xo + k * incx, yo + k * incy);
        let temp = c * d[xi] + s * d[yi];
        d[yi] = c * d[yi] - s * d[xi];
        d[xi] = temp;
    }
}

#[derive(Clone, Copy)]
enum St {
    Top,
    L70,
    L80,
    L110,
    L200,
    End,
}

enum Outcome {
    /// Label 380: all eigenvalues found.
    Done,
    /// Label 420 with the given `INFO`.
    Stop(i32),
}

#[allow(clippy::too_many_arguments)]
fn hgeqz_real<R: RealScalar + Ops>(
    job: SchurJob,
    compq: Compz,
    compz: Compz,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: &mut FortranArray<R>,
    ldh: i32,
    t: &mut FortranArray<R>,
    ldt: i32,
    alphar: &mut FortranArray<R>,
    alphai: &mut FortranArray<R>,
    beta: &mut FortranArray<R>,
    q: &mut FortranArray<R>,
    ldq: i32,
    z: &mut FortranArray<R>,
    ldz: i32,
    work: &mut FortranArray<R>,
    safmin: R,
    ulp: R,
    lanhs: Lanhs<R>,
    larfg: Larfg<R>,
) -> Result<i32> {
    let ilschr = job == SchurJob::Schur;
    let ilq = compq != Compz::NoVectors;
    let ilz = compz != Compz::NoVectors;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    let lwork = work.get_data().len() as i32;
    if n < 0 {
        return bad(4, "N must be non-negative");
    } else if ilo < 1 {
        return bad(5, "ILO must be at least 1");
    } else if ihi > n || ihi < ilo - 1 {
        return bad(6, "IHI must be in ILO-1..=N");
    } else if ldh < n {
        return bad(8, "LDH must be at least N");
    } else if ldt < n {
        return bad(10, "LDT must be at least N");
    } else if ldq < 1 || (ilq && ldq < n) {
        return bad(15, "LDQ is too small");
    } else if ldz < 1 || (ilz && ldz < n) {
        return bad(17, "LDZ is too small");
    } else if lwork < 1.max(n) {
        return bad(19, "WORK is too short");
    }
    let rr = |v: i32| R::from(v).unwrap();
    work.get_data_mut()[0] = rr(1.max(n));
    if n <= 0 {
        work.get_data_mut()[0] = rr(1);
        return Ok(0);
    }
    let (zero, one, half) = (R::zero(), R::one(), R::from(0.5).unwrap());
    let (ldh_u, ldt_u, ldq_u, ldz_u) = (ldh as usize, ldt as usize, ldq as usize, ldz as usize);
    if compq == Compz::Identity {
        for j in 0..n as usize {
            for i in 0..n as usize {
                q.get_data_mut()[i + j * ldq_u] = if i == j { one } else { zero };
            }
        }
    }
    if compz == Compz::Identity {
        for j in 0..n as usize {
            for i in 0..n as usize {
                z.get_data_mut()[i + j * ldz_u] = if i == j { one } else { zero };
            }
        }
    }
    let inn = ihi + 1 - ilo;
    let safmax = one / safmin;
    let (anorm, bnorm) = {
        let hb = block(
            h.get_data(),
            (ilo - 1).max(0) as usize * (ldh_u + 1),
            ldh_u,
            inn.max(0) as usize,
            inn.max(0) as usize,
        );
        let tb = block(
            t.get_data(),
            (ilo - 1).max(0) as usize * (ldt_u + 1),
            ldt_u,
            inn.max(0) as usize,
            inn.max(0) as usize,
        );
        let mut w = FortranArray::new(&vec![zero; n as usize + 1], &[n as usize + 1]);
        (
            lanhs(Norm::Frobenius, inn, &hb, inn.max(1), &mut w),
            lanhs(Norm::Frobenius, inn, &tb, inn.max(1), &mut w),
        )
    };
    let atol = safmin.max(ulp * anorm);
    let btol = safmin.max(ulp * bnorm);
    let ascale = one / safmin.max(anorm);
    let bscale = one / safmin.max(bnorm);
    let (hd, td, qd, zd) = (
        h.get_data_mut(),
        t.get_data_mut(),
        q.get_data_mut(),
        z.get_data_mut(),
    );
    let (ar, ai, be) = (
        alphar.get_data_mut(),
        alphai.get_data_mut(),
        beta.get_data_mut(),
    );
    let ih = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldh_u;
    let it = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldt_u;
    let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldq_u;
    let iz = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldz_u;
    let ix = |j: i32| (j - 1) as usize;
    let safety = R::from(100.0).unwrap();
    // sign normalisation of T(j, j) < 0 (also used at label 380)
    macro_rules! flip_tail {
        ($j:expr) => {{
            let j: i32 = $j;
            if td[it(j, j)] < zero {
                if ilschr {
                    for jr in 1..=j {
                        hd[ih(jr, j)] = -hd[ih(jr, j)];
                        td[it(jr, j)] = -td[it(jr, j)];
                    }
                } else {
                    hd[ih(j, j)] = -hd[ih(j, j)];
                    td[it(j, j)] = -td[it(j, j)];
                }
                if ilz {
                    for jr in 1..=n {
                        zd[iz(jr, j)] = -zd[iz(jr, j)];
                    }
                }
            }
            ar[ix(j)] = hd[ih(j, j)];
            ai[ix(j)] = zero;
            be[ix(j)] = td[it(j, j)];
        }};
    }
    for j in ihi + 1..=n {
        flip_tail!(j);
    }
    let mut outcome = Outcome::Done;
    if ihi >= ilo {
        let mut ilast = ihi;
        let (mut ifrstm, mut ilastm) = if ilschr { (1, n) } else { (ilo, ihi) };
        let mut iiter = 0i32;
        let mut eshift = zero;
        let maxit = 30 * (ihi - ilo + 1);
        let mut ifirst = 0i32;
        let mut jiter = 1;
        outcome = Outcome::Stop(0);
        let mut finished = false;
        'jit: while jiter <= maxit {
            jiter += 1;
            let mut st = St::Top;
            loop {
                match st {
                    St::Top => {
                        if ilast == ilo {
                            st = St::L80;
                            continue;
                        }
                        if hd[ih(ilast, ilast - 1)].abs()
                            <= safmin.max(
                                ulp * (hd[ih(ilast, ilast)].abs()
                                    + hd[ih(ilast - 1, ilast - 1)].abs()),
                            )
                        {
                            hd[ih(ilast, ilast - 1)] = zero;
                            st = St::L80;
                            continue;
                        }
                        if td[it(ilast, ilast)].abs() <= btol {
                            td[it(ilast, ilast)] = zero;
                            st = St::L70;
                            continue;
                        }
                        let mut decided = false;
                        let mut j = ilast - 1;
                        while j >= ilo {
                            let ilazro = if j == ilo {
                                true
                            } else if hd[ih(j, j - 1)].abs()
                                <= safmin
                                    .max(ulp * (hd[ih(j, j)].abs() + hd[ih(j - 1, j - 1)].abs()))
                            {
                                hd[ih(j, j - 1)] = zero;
                                true
                            } else {
                                false
                            };
                            if td[it(j, j)].abs() < btol {
                                td[it(j, j)] = zero;
                                let mut ilazr2 = false;
                                if !ilazro {
                                    let mut temp = hd[ih(j, j - 1)].abs();
                                    let mut temp2 = hd[ih(j, j)].abs();
                                    let tempr = temp.gmax(temp2);
                                    if tempr < one && tempr != zero {
                                        temp = temp / tempr;
                                        temp2 = temp2 / tempr;
                                    }
                                    if temp * (ascale * hd[ih(j + 1, j)].abs())
                                        <= temp2 * (ascale * atol)
                                    {
                                        ilazr2 = true;
                                    }
                                }
                                if ilazro || ilazr2 {
                                    let mut jch = j;
                                    let mut jumped = false;
                                    while jch <= ilast - 1 {
                                        let temp = hd[ih(jch, jch)];
                                        let (mut c, mut s, mut r) = (zero, zero, zero);
                                        lartg(temp, hd[ih(jch + 1, jch)], &mut c, &mut s, &mut r);
                                        hd[ih(jch, jch)] = r;
                                        hd[ih(jch + 1, jch)] = zero;
                                        rot_s(
                                            hd,
                                            ilastm - jch,
                                            ih(jch, jch + 1),
                                            ldh_u,
                                            ih(jch + 1, jch + 1),
                                            ldh_u,
                                            c,
                                            s,
                                        );
                                        rot_s(
                                            td,
                                            ilastm - jch,
                                            it(jch, jch + 1),
                                            ldt_u,
                                            it(jch + 1, jch + 1),
                                            ldt_u,
                                            c,
                                            s,
                                        );
                                        if ilq {
                                            rot_s(qd, n, iq(1, jch), 1, iq(1, jch + 1), 1, c, s);
                                        }
                                        if ilazr2 {
                                            hd[ih(jch, jch - 1)] = hd[ih(jch, jch - 1)] * c;
                                        }
                                        ilazr2 = false;
                                        if td[it(jch + 1, jch + 1)].abs() >= btol {
                                            if jch + 1 >= ilast {
                                                st = St::L80;
                                            } else {
                                                ifirst = jch + 1;
                                                st = St::L110;
                                            }
                                            jumped = true;
                                            break;
                                        }
                                        td[it(jch + 1, jch + 1)] = zero;
                                        jch += 1;
                                    }
                                    if !jumped {
                                        st = St::L70;
                                    }
                                } else {
                                    for jch in j..=ilast - 1 {
                                        let temp = td[it(jch, jch + 1)];
                                        let (mut c, mut s, mut r) = (zero, zero, zero);
                                        lartg(
                                            temp,
                                            td[it(jch + 1, jch + 1)],
                                            &mut c,
                                            &mut s,
                                            &mut r,
                                        );
                                        td[it(jch, jch + 1)] = r;
                                        td[it(jch + 1, jch + 1)] = zero;
                                        if jch < ilastm - 1 {
                                            rot_s(
                                                td,
                                                ilastm - jch - 1,
                                                it(jch, jch + 2),
                                                ldt_u,
                                                it(jch + 1, jch + 2),
                                                ldt_u,
                                                c,
                                                s,
                                            );
                                        }
                                        rot_s(
                                            hd,
                                            ilastm - jch + 2,
                                            ih(jch, jch - 1),
                                            ldh_u,
                                            ih(jch + 1, jch - 1),
                                            ldh_u,
                                            c,
                                            s,
                                        );
                                        if ilq {
                                            rot_s(qd, n, iq(1, jch), 1, iq(1, jch + 1), 1, c, s);
                                        }
                                        let temp = hd[ih(jch + 1, jch)];
                                        lartg(
                                            temp,
                                            hd[ih(jch + 1, jch - 1)],
                                            &mut c,
                                            &mut s,
                                            &mut r,
                                        );
                                        hd[ih(jch + 1, jch)] = r;
                                        hd[ih(jch + 1, jch - 1)] = zero;
                                        rot_s(
                                            hd,
                                            jch + 1 - ifrstm,
                                            ih(ifrstm, jch),
                                            1,
                                            ih(ifrstm, jch - 1),
                                            1,
                                            c,
                                            s,
                                        );
                                        rot_s(
                                            td,
                                            jch - ifrstm,
                                            it(ifrstm, jch),
                                            1,
                                            it(ifrstm, jch - 1),
                                            1,
                                            c,
                                            s,
                                        );
                                        if ilz {
                                            rot_s(zd, n, iz(1, jch), 1, iz(1, jch - 1), 1, c, s);
                                        }
                                    }
                                    st = St::L70;
                                }
                                decided = true;
                                break;
                            } else if ilazro {
                                ifirst = j;
                                st = St::L110;
                                decided = true;
                                break;
                            }
                            j -= 1;
                        }
                        if !decided {
                            outcome = Outcome::Stop(n + 1);
                            finished = true;
                            break 'jit;
                        }
                    }
                    St::L70 => {
                        let temp = hd[ih(ilast, ilast)];
                        let (mut c, mut s, mut r) = (zero, zero, zero);
                        lartg(temp, hd[ih(ilast, ilast - 1)], &mut c, &mut s, &mut r);
                        hd[ih(ilast, ilast)] = r;
                        hd[ih(ilast, ilast - 1)] = zero;
                        rot_s(
                            hd,
                            ilast - ifrstm,
                            ih(ifrstm, ilast),
                            1,
                            ih(ifrstm, ilast - 1),
                            1,
                            c,
                            s,
                        );
                        rot_s(
                            td,
                            ilast - ifrstm,
                            it(ifrstm, ilast),
                            1,
                            it(ifrstm, ilast - 1),
                            1,
                            c,
                            s,
                        );
                        if ilz {
                            rot_s(zd, n, iz(1, ilast), 1, iz(1, ilast - 1), 1, c, s);
                        }
                        st = St::L80;
                    }
                    St::L80 => {
                        if td[it(ilast, ilast)] < zero {
                            if ilschr {
                                for j in ifrstm..=ilast {
                                    hd[ih(j, ilast)] = -hd[ih(j, ilast)];
                                    td[it(j, ilast)] = -td[it(j, ilast)];
                                }
                            } else {
                                hd[ih(ilast, ilast)] = -hd[ih(ilast, ilast)];
                                td[it(ilast, ilast)] = -td[it(ilast, ilast)];
                            }
                            if ilz {
                                for j in 1..=n {
                                    zd[iz(j, ilast)] = -zd[iz(j, ilast)];
                                }
                            }
                        }
                        ar[ix(ilast)] = hd[ih(ilast, ilast)];
                        ai[ix(ilast)] = zero;
                        be[ix(ilast)] = td[it(ilast, ilast)];
                        ilast -= 1;
                        if ilast < ilo {
                            outcome = Outcome::Done;
                            finished = true;
                            break 'jit;
                        }
                        iiter = 0;
                        eshift = zero;
                        if !ilschr {
                            ilastm = ilast;
                            if ifrstm > ilast {
                                ifrstm = ilo;
                            }
                        }
                        st = St::End;
                    }
                    St::L110 => {
                        iiter += 1;
                        if !ilschr {
                            ifrstm = ifirst;
                        }
                        let (mut s1, mut s2, mut wr, mut wr2, wi);
                        let mut double_shift = false;
                        if (iiter / 10) * 10 == iiter {
                            if (rr(maxit) * safmin) * hd[ih(ilast, ilast - 1)].abs()
                                < td[it(ilast - 1, ilast - 1)].abs()
                            {
                                eshift = hd[ih(ilast, ilast - 1)] / td[it(ilast - 1, ilast - 1)];
                            } else {
                                eshift = eshift + one / (safmin * rr(maxit));
                            }
                            s1 = one;
                            wr = eshift;
                            s2 = zero;
                            wr2 = zero;
                            wi = zero;
                        } else {
                            let ha = FortranArray::new(
                                &[
                                    hd[ih(ilast - 1, ilast - 1)],
                                    hd[ih(ilast, ilast - 1)],
                                    hd[ih(ilast - 1, ilast)],
                                    hd[ih(ilast, ilast)],
                                ],
                                &[2, 2],
                            );
                            let tb = FortranArray::new(
                                &[
                                    td[it(ilast - 1, ilast - 1)],
                                    td[it(ilast, ilast - 1)],
                                    td[it(ilast - 1, ilast)],
                                    td[it(ilast, ilast)],
                                ],
                                &[2, 2],
                            );
                            (s1, s2, wr, wr2, wi) = lag2(&ha, 2, &tb, 2, safmin * safety);
                            if ((wr / s1) * td[it(ilast, ilast)] - hd[ih(ilast, ilast)]).abs()
                                > ((wr2 / s2) * td[it(ilast, ilast)] - hd[ih(ilast, ilast)]).abs()
                            {
                                let temp = wr;
                                wr = wr2;
                                wr2 = temp;
                                let temp = s1;
                                s1 = s2;
                                s2 = temp;
                            }
                            if wi != zero {
                                double_shift = true;
                            }
                        }
                        let _ = (s2, wr2);
                        if double_shift {
                            st = St::L200;
                            continue;
                        }
                        // single shift
                        let mut temp = ascale.gmin(one) * (half * safmax);
                        let mut scale = if s1 > temp { temp / s1 } else { one };
                        temp = bscale.gmin(one) * (half * safmax);
                        if wr.abs() > temp {
                            scale = scale.gmin(temp / wr.abs());
                        }
                        s1 = scale * s1;
                        wr = scale * wr;
                        let mut istart = ifirst;
                        let mut j = ilast - 1;
                        let mut found = false;
                        while j >= ifirst + 1 {
                            istart = j;
                            let mut temp = (s1 * hd[ih(j, j - 1)]).abs();
                            let mut temp2 = (s1 * hd[ih(j, j)] - wr * td[it(j, j)]).abs();
                            let tempr = temp.gmax(temp2);
                            if tempr < one && tempr != zero {
                                temp = temp / tempr;
                                temp2 = temp2 / tempr;
                            }
                            if ((ascale * hd[ih(j + 1, j)]) * temp).abs() <= (ascale * atol) * temp2
                            {
                                found = true;
                                break;
                            }
                            j -= 1;
                        }
                        if !found {
                            istart = ifirst;
                        }
                        let temp = s1 * hd[ih(istart, istart)] - wr * td[it(istart, istart)];
                        let temp2 = s1 * hd[ih(istart + 1, istart)];
                        let (mut c, mut s, mut tempr) = (zero, zero, zero);
                        lartg(temp, temp2, &mut c, &mut s, &mut tempr);
                        for j in istart..=ilast - 1 {
                            if j > istart {
                                let temp = hd[ih(j, j - 1)];
                                let mut r = zero;
                                lartg(temp, hd[ih(j + 1, j - 1)], &mut c, &mut s, &mut r);
                                hd[ih(j, j - 1)] = r;
                                hd[ih(j + 1, j - 1)] = zero;
                            }
                            for jc in j..=ilastm {
                                let temp = c * hd[ih(j, jc)] + s * hd[ih(j + 1, jc)];
                                hd[ih(j + 1, jc)] = -s * hd[ih(j, jc)] + c * hd[ih(j + 1, jc)];
                                hd[ih(j, jc)] = temp;
                                let temp2 = c * td[it(j, jc)] + s * td[it(j + 1, jc)];
                                td[it(j + 1, jc)] = -s * td[it(j, jc)] + c * td[it(j + 1, jc)];
                                td[it(j, jc)] = temp2;
                            }
                            if ilq {
                                for jr in 1..=n {
                                    let temp = c * qd[iq(jr, j)] + s * qd[iq(jr, j + 1)];
                                    qd[iq(jr, j + 1)] = -s * qd[iq(jr, j)] + c * qd[iq(jr, j + 1)];
                                    qd[iq(jr, j)] = temp;
                                }
                            }
                            let temp = td[it(j + 1, j + 1)];
                            let mut r = zero;
                            lartg(temp, td[it(j + 1, j)], &mut c, &mut s, &mut r);
                            td[it(j + 1, j + 1)] = r;
                            td[it(j + 1, j)] = zero;
                            for jr in ifrstm..=(j + 2).min(ilast) {
                                let temp = c * hd[ih(jr, j + 1)] + s * hd[ih(jr, j)];
                                hd[ih(jr, j)] = -s * hd[ih(jr, j + 1)] + c * hd[ih(jr, j)];
                                hd[ih(jr, j + 1)] = temp;
                            }
                            for jr in ifrstm..=j {
                                let temp = c * td[it(jr, j + 1)] + s * td[it(jr, j)];
                                td[it(jr, j)] = -s * td[it(jr, j + 1)] + c * td[it(jr, j)];
                                td[it(jr, j + 1)] = temp;
                            }
                            if ilz {
                                for jr in 1..=n {
                                    let temp = c * zd[iz(jr, j + 1)] + s * zd[iz(jr, j)];
                                    zd[iz(jr, j)] = -s * zd[iz(jr, j + 1)] + c * zd[iz(jr, j)];
                                    zd[iz(jr, j + 1)] = temp;
                                }
                            }
                        }
                        st = St::End;
                    }
                    St::L200 => {
                        if ifirst + 1 == ilast {
                            // 2x2 block: standardise T and compute the eigenvalue pair
                            let (b22_, b11_, sr_, cr_, sl_, cl_) = lasv2(
                                td[it(ilast - 1, ilast - 1)],
                                td[it(ilast - 1, ilast)],
                                td[it(ilast, ilast)],
                            );
                            let (mut b22, mut b11, mut sr, mut cr, sl, cl) =
                                (b22_, b11_, sr_, cr_, sl_, cl_);
                            if b11 < zero {
                                cr = -cr;
                                sr = -sr;
                                b11 = -b11;
                                b22 = -b22;
                            }
                            rot_s(
                                hd,
                                ilastm + 1 - ifirst,
                                ih(ilast - 1, ilast - 1),
                                ldh_u,
                                ih(ilast, ilast - 1),
                                ldh_u,
                                cl,
                                sl,
                            );
                            rot_s(
                                hd,
                                ilast + 1 - ifrstm,
                                ih(ifrstm, ilast - 1),
                                1,
                                ih(ifrstm, ilast),
                                1,
                                cr,
                                sr,
                            );
                            if ilast < ilastm {
                                rot_s(
                                    td,
                                    ilastm - ilast,
                                    it(ilast - 1, ilast + 1),
                                    ldt_u,
                                    it(ilast, ilast + 1),
                                    ldt_u,
                                    cl,
                                    sl,
                                );
                            }
                            if ifrstm < ilast - 1 {
                                rot_s(
                                    td,
                                    ifirst - ifrstm,
                                    it(ifrstm, ilast - 1),
                                    1,
                                    it(ifrstm, ilast),
                                    1,
                                    cr,
                                    sr,
                                );
                            }
                            if ilq {
                                rot_s(qd, n, iq(1, ilast - 1), 1, iq(1, ilast), 1, cl, sl);
                            }
                            if ilz {
                                rot_s(zd, n, iz(1, ilast - 1), 1, iz(1, ilast), 1, cr, sr);
                            }
                            td[it(ilast - 1, ilast - 1)] = b11;
                            td[it(ilast - 1, ilast)] = zero;
                            td[it(ilast, ilast - 1)] = zero;
                            td[it(ilast, ilast)] = b22;
                            if b22 < zero {
                                for j in ifrstm..=ilast {
                                    hd[ih(j, ilast)] = -hd[ih(j, ilast)];
                                    td[it(j, ilast)] = -td[it(j, ilast)];
                                }
                                if ilz {
                                    for j in 1..=n {
                                        zd[iz(j, ilast)] = -zd[iz(j, ilast)];
                                    }
                                }
                                b22 = -b22;
                            }
                            let ha = FortranArray::new(
                                &[
                                    hd[ih(ilast - 1, ilast - 1)],
                                    hd[ih(ilast, ilast - 1)],
                                    hd[ih(ilast - 1, ilast)],
                                    hd[ih(ilast, ilast)],
                                ],
                                &[2, 2],
                            );
                            let tb = FortranArray::new(
                                &[
                                    td[it(ilast - 1, ilast - 1)],
                                    td[it(ilast, ilast - 1)],
                                    td[it(ilast - 1, ilast)],
                                    td[it(ilast, ilast)],
                                ],
                                &[2, 2],
                            );
                            let (s1, _temp, wr, _temp2, wi) = lag2(&ha, 2, &tb, 2, safmin * safety);
                            if wi == zero {
                                st = St::End;
                                continue;
                            }
                            let s1inv = one / s1;
                            let a11 = hd[ih(ilast - 1, ilast - 1)];
                            let a21 = hd[ih(ilast, ilast - 1)];
                            let a12 = hd[ih(ilast - 1, ilast)];
                            let a22 = hd[ih(ilast, ilast)];
                            let c11r = s1 * a11 - wr * b11;
                            let c11i = -wi * b11;
                            let c12 = s1 * a12;
                            let c21 = s1 * a21;
                            let c22r = s1 * a22 - wr * b22;
                            let c22i = -wi * b22;
                            let (cz, szr, szi);
                            if c11r.abs() + c11i.abs() + c12.abs()
                                > c21.abs() + c22r.abs() + c22i.abs()
                            {
                                let t1 = lapy3(c12, c11r, c11i);
                                cz = c12 / t1;
                                szr = -c11r / t1;
                                szi = -c11i / t1;
                            } else {
                                let cz0 = lapy2(c22r, c22i);
                                if cz0 <= safmin {
                                    cz = zero;
                                    szr = one;
                                    szi = zero;
                                } else {
                                    let tempr = c22r / cz0;
                                    let tempi = c22i / cz0;
                                    let t1 = lapy2(cz0, c21);
                                    cz = cz0 / t1;
                                    szr = -c21 * tempr / t1;
                                    szi = c21 * tempi / t1;
                                }
                            }
                            let an = a11.abs() + a12.abs() + a21.abs() + a22.abs();
                            let bn = b11.abs() + b22.abs();
                            let wabs = wr.abs() + wi.abs();
                            let (mut cq, mut sqr, mut sqi);
                            if s1 * an > wabs * bn {
                                cq = cz * b11;
                                sqr = szr * b22;
                                sqi = -szi * b22;
                            } else {
                                let a1r = cz * a11 + szr * a12;
                                let a1i = szi * a12;
                                let a2r = cz * a21 + szr * a22;
                                let a2i = szi * a22;
                                cq = lapy2(a1r, a1i);
                                if cq <= safmin {
                                    cq = zero;
                                    sqr = one;
                                    sqi = zero;
                                } else {
                                    let tempr = a1r / cq;
                                    let tempi = a1i / cq;
                                    sqr = tempr * a2r + tempi * a2i;
                                    sqi = tempi * a2r - tempr * a2i;
                                }
                            }
                            let t1 = lapy3(cq, sqr, sqi);
                            cq = cq / t1;
                            sqr = sqr / t1;
                            sqi = sqi / t1;
                            let tempr = sqr * szr - sqi * szi;
                            let tempi = sqr * szi + sqi * szr;
                            let b1r = cq * cz * b11 + tempr * b22;
                            let b1i = tempi * b22;
                            let b1a = lapy2(b1r, b1i);
                            let b2r = cq * cz * b22 + tempr * b11;
                            let b2i = -tempi * b11;
                            let b2a = lapy2(b2r, b2i);
                            be[ix(ilast - 1)] = b1a;
                            be[ix(ilast)] = b2a;
                            ar[ix(ilast - 1)] = (wr * b1a) * s1inv;
                            ai[ix(ilast - 1)] = (wi * b1a) * s1inv;
                            ar[ix(ilast)] = (wr * b2a) * s1inv;
                            ai[ix(ilast)] = -(wi * b2a) * s1inv;
                            ilast = ifirst - 1;
                            if ilast < ilo {
                                outcome = Outcome::Done;
                                finished = true;
                                break 'jit;
                            }
                            iiter = 0;
                            eshift = zero;
                            if !ilschr {
                                ilastm = ilast;
                                if ifrstm > ilast {
                                    ifrstm = ilo;
                                }
                            }
                            st = St::End;
                        } else {
                            // Francis double-shift step
                            let ad11 = (ascale * hd[ih(ilast - 1, ilast - 1)])
                                / (bscale * td[it(ilast - 1, ilast - 1)]);
                            let ad21 = (ascale * hd[ih(ilast, ilast - 1)])
                                / (bscale * td[it(ilast - 1, ilast - 1)]);
                            let ad12 = (ascale * hd[ih(ilast - 1, ilast)])
                                / (bscale * td[it(ilast, ilast)]);
                            let ad22 =
                                (ascale * hd[ih(ilast, ilast)]) / (bscale * td[it(ilast, ilast)]);
                            let u12 = td[it(ilast - 1, ilast)] / td[it(ilast, ilast)];
                            let ad11l = (ascale * hd[ih(ifirst, ifirst)])
                                / (bscale * td[it(ifirst, ifirst)]);
                            let ad21l = (ascale * hd[ih(ifirst + 1, ifirst)])
                                / (bscale * td[it(ifirst, ifirst)]);
                            let ad12l = (ascale * hd[ih(ifirst, ifirst + 1)])
                                / (bscale * td[it(ifirst + 1, ifirst + 1)]);
                            let ad22l = (ascale * hd[ih(ifirst + 1, ifirst + 1)])
                                / (bscale * td[it(ifirst + 1, ifirst + 1)]);
                            let ad32l = (ascale * hd[ih(ifirst + 2, ifirst + 1)])
                                / (bscale * td[it(ifirst + 1, ifirst + 1)]);
                            let u12l = td[it(ifirst, ifirst + 1)] / td[it(ifirst + 1, ifirst + 1)];
                            let mut v1 = (ad11 - ad11l) * (ad22 - ad11l) - ad12 * ad21
                                + ad21 * u12 * ad11l
                                + (ad12l - ad11l * u12l) * ad21l;
                            let v2 =
                                ((ad22l - ad11l) - ad21l * u12l - (ad11 - ad11l) - (ad22 - ad11l)
                                    + ad21 * u12)
                                    * ad21l;
                            let v3 = ad32l * ad21l;
                            let istart = ifirst;
                            let mut tau = zero;
                            let mut vx = FortranArray::new(&[v2, v3], &[2]);
                            larfg(3, &mut v1, &mut vx, 1, &mut tau);
                            let mut v = [one, vx.get_data()[0], vx.get_data()[1]];
                            for j in istart..=ilast - 2 {
                                if j > istart {
                                    let mut alpha = hd[ih(j, j - 1)];
                                    let mut vx = FortranArray::new(
                                        &[hd[ih(j + 1, j - 1)], hd[ih(j + 2, j - 1)]],
                                        &[2],
                                    );
                                    larfg(3, &mut alpha, &mut vx, 1, &mut tau);
                                    hd[ih(j, j - 1)] = alpha;
                                    v = [one, vx.get_data()[0], vx.get_data()[1]];
                                    hd[ih(j + 1, j - 1)] = zero;
                                    hd[ih(j + 2, j - 1)] = zero;
                                }
                                let mut t2 = tau * v[1];
                                let mut t3 = tau * v[2];
                                for jc in j..=ilastm {
                                    let temp = hd[ih(j, jc)]
                                        + v[1] * hd[ih(j + 1, jc)]
                                        + v[2] * hd[ih(j + 2, jc)];
                                    hd[ih(j, jc)] = hd[ih(j, jc)] - temp * tau;
                                    hd[ih(j + 1, jc)] = hd[ih(j + 1, jc)] - temp * t2;
                                    hd[ih(j + 2, jc)] = hd[ih(j + 2, jc)] - temp * t3;
                                    let temp2 = td[it(j, jc)]
                                        + v[1] * td[it(j + 1, jc)]
                                        + v[2] * td[it(j + 2, jc)];
                                    td[it(j, jc)] = td[it(j, jc)] - temp2 * tau;
                                    td[it(j + 1, jc)] = td[it(j + 1, jc)] - temp2 * t2;
                                    td[it(j + 2, jc)] = td[it(j + 2, jc)] - temp2 * t3;
                                }
                                if ilq {
                                    for jr in 1..=n {
                                        let temp = qd[iq(jr, j)]
                                            + v[1] * qd[iq(jr, j + 1)]
                                            + v[2] * qd[iq(jr, j + 2)];
                                        qd[iq(jr, j)] = qd[iq(jr, j)] - temp * tau;
                                        qd[iq(jr, j + 1)] = qd[iq(jr, j + 1)] - temp * t2;
                                        qd[iq(jr, j + 2)] = qd[iq(jr, j + 2)] - temp * t3;
                                    }
                                }
                                let mut ilpivt = false;
                                let mut temp =
                                    td[it(j + 1, j + 1)].abs().gmax(td[it(j + 1, j + 2)].abs());
                                let mut temp2 =
                                    td[it(j + 2, j + 1)].abs().gmax(td[it(j + 2, j + 2)].abs());
                                let (mut scale, mut u1, mut u2);
                                let (mut w11, mut w12, mut w21, mut w22);
                                'l250: {
                                    if temp.gmax(temp2) < safmin {
                                        scale = zero;
                                        u1 = one;
                                        u2 = zero;
                                        break 'l250;
                                    } else if temp >= temp2 {
                                        w11 = td[it(j + 1, j + 1)];
                                        w21 = td[it(j + 2, j + 1)];
                                        w12 = td[it(j + 1, j + 2)];
                                        w22 = td[it(j + 2, j + 2)];
                                        u1 = td[it(j + 1, j)];
                                        u2 = td[it(j + 2, j)];
                                    } else {
                                        w21 = td[it(j + 1, j + 1)];
                                        w11 = td[it(j + 2, j + 1)];
                                        w22 = td[it(j + 1, j + 2)];
                                        w12 = td[it(j + 2, j + 2)];
                                        u2 = td[it(j + 1, j)];
                                        u1 = td[it(j + 2, j)];
                                    }
                                    if w12.abs() > w11.abs() {
                                        ilpivt = true;
                                        temp = w12;
                                        temp2 = w22;
                                        w12 = w11;
                                        w22 = w21;
                                        w11 = temp;
                                        w21 = temp2;
                                    }
                                    temp = w21 / w11;
                                    u2 = u2 - temp * u1;
                                    w22 = w22 - temp * w12;
                                    w21 = zero;
                                    let _ = w21;
                                    scale = one;
                                    if w22.abs() < safmin {
                                        scale = zero;
                                        u2 = one;
                                        u1 = -w12 / w11;
                                        break 'l250;
                                    }
                                    if w22.abs() < u2.abs() {
                                        scale = (w22 / u2).abs();
                                    }
                                    if w11.abs() < u1.abs() {
                                        scale = scale.gmin((w11 / u1).abs());
                                    }
                                    u2 = (scale * u2) / w22;
                                    u1 = (scale * u1 - w12 * u2) / w11;
                                }
                                if ilpivt {
                                    let temp = u2;
                                    u2 = u1;
                                    u1 = temp;
                                }
                                let t1 = (scale * scale + u1 * u1 + u2 * u2).sqrt();
                                tau = one + scale / t1;
                                let vs = -one / (scale + t1);
                                v = [one, vs * u1, vs * u2];
                                t2 = tau * v[1];
                                t3 = tau * v[2];
                                for jr in ifrstm..=(j + 3).min(ilast) {
                                    let temp = hd[ih(jr, j)]
                                        + v[1] * hd[ih(jr, j + 1)]
                                        + v[2] * hd[ih(jr, j + 2)];
                                    hd[ih(jr, j)] = hd[ih(jr, j)] - temp * tau;
                                    hd[ih(jr, j + 1)] = hd[ih(jr, j + 1)] - temp * t2;
                                    hd[ih(jr, j + 2)] = hd[ih(jr, j + 2)] - temp * t3;
                                }
                                for jr in ifrstm..=j + 2 {
                                    let temp = td[it(jr, j)]
                                        + v[1] * td[it(jr, j + 1)]
                                        + v[2] * td[it(jr, j + 2)];
                                    td[it(jr, j)] = td[it(jr, j)] - temp * tau;
                                    td[it(jr, j + 1)] = td[it(jr, j + 1)] - temp * t2;
                                    td[it(jr, j + 2)] = td[it(jr, j + 2)] - temp * t3;
                                }
                                if ilz {
                                    for jr in 1..=n {
                                        let temp = zd[iz(jr, j)]
                                            + v[1] * zd[iz(jr, j + 1)]
                                            + v[2] * zd[iz(jr, j + 2)];
                                        zd[iz(jr, j)] = zd[iz(jr, j)] - temp * tau;
                                        zd[iz(jr, j + 1)] = zd[iz(jr, j + 1)] - temp * t2;
                                        zd[iz(jr, j + 2)] = zd[iz(jr, j + 2)] - temp * t3;
                                    }
                                }
                                td[it(j + 1, j)] = zero;
                                td[it(j + 2, j)] = zero;
                            }
                            let j = ilast - 1;
                            let temp = hd[ih(j, j - 1)];
                            let (mut c, mut s, mut r) = (zero, zero, zero);
                            lartg(temp, hd[ih(j + 1, j - 1)], &mut c, &mut s, &mut r);
                            hd[ih(j, j - 1)] = r;
                            hd[ih(j + 1, j - 1)] = zero;
                            for jc in j..=ilastm {
                                let temp = c * hd[ih(j, jc)] + s * hd[ih(j + 1, jc)];
                                hd[ih(j + 1, jc)] = -s * hd[ih(j, jc)] + c * hd[ih(j + 1, jc)];
                                hd[ih(j, jc)] = temp;
                                let temp2 = c * td[it(j, jc)] + s * td[it(j + 1, jc)];
                                td[it(j + 1, jc)] = -s * td[it(j, jc)] + c * td[it(j + 1, jc)];
                                td[it(j, jc)] = temp2;
                            }
                            if ilq {
                                for jr in 1..=n {
                                    let temp = c * qd[iq(jr, j)] + s * qd[iq(jr, j + 1)];
                                    qd[iq(jr, j + 1)] = -s * qd[iq(jr, j)] + c * qd[iq(jr, j + 1)];
                                    qd[iq(jr, j)] = temp;
                                }
                            }
                            let temp = td[it(j + 1, j + 1)];
                            lartg(temp, td[it(j + 1, j)], &mut c, &mut s, &mut r);
                            td[it(j + 1, j + 1)] = r;
                            td[it(j + 1, j)] = zero;
                            for jr in ifrstm..=ilast {
                                let temp = c * hd[ih(jr, j + 1)] + s * hd[ih(jr, j)];
                                hd[ih(jr, j)] = -s * hd[ih(jr, j + 1)] + c * hd[ih(jr, j)];
                                hd[ih(jr, j + 1)] = temp;
                            }
                            for jr in ifrstm..=ilast - 1 {
                                let temp = c * td[it(jr, j + 1)] + s * td[it(jr, j)];
                                td[it(jr, j)] = -s * td[it(jr, j + 1)] + c * td[it(jr, j)];
                                td[it(jr, j + 1)] = temp;
                            }
                            if ilz {
                                for jr in 1..=n {
                                    let temp = c * zd[iz(jr, j + 1)] + s * zd[iz(jr, j)];
                                    zd[iz(jr, j)] = -s * zd[iz(jr, j + 1)] + c * zd[iz(jr, j)];
                                    zd[iz(jr, j + 1)] = temp;
                                }
                            }
                            st = St::End;
                        }
                    }
                    St::End => break,
                }
            }
        }
        if !finished {
            outcome = Outcome::Stop(ilast);
        }
    }
    let info = match outcome {
        Outcome::Done => {
            for j in 1..ilo {
                flip_tail!(j);
            }
            0
        }
        Outcome::Stop(i) => i,
    };
    work.get_data_mut()[0] = rr(n);
    Ok(info)
}

type CLanhs<R> = fn(Norm, i32, &FortranArray<Complex<R>>, i32, &mut FortranArray<R>) -> R;
type CLartg<R> = fn(Complex<R>, Complex<R>, &mut R, &mut Complex<R>, &mut Complex<R>);
type CRot<R> =
    fn(i32, &mut FortranArray<Complex<R>>, i32, &mut FortranArray<Complex<R>>, i32, R, Complex<R>);
type CLadiv<R> = fn(Complex<R>, Complex<R>) -> Complex<R>;

macro_rules! hgeqz_complex_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lanhs:ident, $lartg:ident, $rot:ident, $ladiv:ident, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: SchurJob, compq: Compz, compz: Compz, n: i32, ilo: i32, ihi: i32,
            h: &mut FortranArray<Complex<$r>>, ldh: i32, t: &mut FortranArray<Complex<$r>>, ldt: i32,
            alpha: &mut FortranArray<Complex<$r>>, beta: &mut FortranArray<Complex<$r>>,
            q: &mut FortranArray<Complex<$r>>, ldq: i32, z: &mut FortranArray<Complex<$r>>, ldz: i32,
            work: &mut FortranArray<Complex<$r>>, rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let (safmin, eps, base) = ($lam(MachineParam::SafeMin), $lam(MachineParam::Eps), $lam(MachineParam::Base));
            hgeqz_cplx::<$r>(
                job, compq, compz, n, ilo, ihi, h, ldh, t, ldt, alpha, beta, q, ldq, z, ldz, work, rwork,
                safmin, eps * base, $lanhs, $lartg, $rot, $ladiv,
            )
        }
    };
}

hgeqz_complex_wrapper!(
    /// Complex Single Precision implementation of hgeqz
    chgeqz,
    f32,
    clanhs,
    clartg,
    crot,
    cladiv,
    slamch
);
hgeqz_complex_wrapper!(
    /// Complex Double Precision implementation of hgeqz
    zhgeqz,
    f64,
    zlanhs,
    zlartg,
    zrot,
    zladiv,
    dlamch
);

/// `ZSCAL(n, a, x, 1)` on a contiguous window.
fn zscal_w<R: RealScalar>(d: &mut [Complex<R>], len: i32, off: usize, a: Complex<R>)
where
    Complex<R>: Scalar<Real = R> + Number,
{
    for k in 0..len.max(0) as usize {
        d[off + k] = a * d[off + k];
    }
}

/// `ZROT` on two strided vectors of one array.
fn zrot_s<R: RealScalar>(
    d: &mut [Complex<R>],
    rot: CRot<R>,
    len: i32,
    xo: usize,
    incx: usize,
    yo: usize,
    incy: usize,
    c: R,
    s: Complex<R>,
) where
    Complex<R>: Scalar<Real = R> + Number,
{
    if len <= 0 {
        return;
    }
    let mut xv = vget(d, xo, incx, len as usize);
    let mut yv = vget(d, yo, incy, len as usize);
    rot(len, &mut xv, 1, &mut yv, 1, c, s);
    vput(d, xo, incx, len as usize, &xv);
    vput(d, yo, incy, len as usize, &yv);
}

#[derive(Clone, Copy)]
enum CSt {
    Top,
    L50,
    L60,
    L70,
    End,
}

#[allow(clippy::too_many_arguments)]
fn hgeqz_cplx<R: RealScalar + Ops>(
    job: SchurJob,
    compq: Compz,
    compz: Compz,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: &mut FortranArray<Complex<R>>,
    ldh: i32,
    t: &mut FortranArray<Complex<R>>,
    ldt: i32,
    alpha: &mut FortranArray<Complex<R>>,
    beta: &mut FortranArray<Complex<R>>,
    q: &mut FortranArray<Complex<R>>,
    ldq: i32,
    z: &mut FortranArray<Complex<R>>,
    ldz: i32,
    work: &mut FortranArray<Complex<R>>,
    rwork: &mut FortranArray<R>,
    safmin: R,
    ulp: R,
    lanhs: CLanhs<R>,
    lartg: CLartg<R>,
    rot: CRot<R>,
    ladiv: CLadiv<R>,
) -> Result<i32>
where
    Complex<R>: Scalar<Real = R> + Number,
{
    type C<R> = Complex<R>;
    let ilschr = job == SchurJob::Schur;
    let ilq = compq != Compz::NoVectors;
    let ilz = compz != Compz::NoVectors;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    let lwork = work.get_data().len() as i32;
    if n < 0 {
        return bad(4, "N must be non-negative");
    } else if ilo < 1 {
        return bad(5, "ILO must be at least 1");
    } else if ihi > n || ihi < ilo - 1 {
        return bad(6, "IHI must be in ILO-1..=N");
    } else if ldh < n {
        return bad(8, "LDH must be at least N");
    } else if ldt < n {
        return bad(10, "LDT must be at least N");
    } else if ldq < 1 || (ilq && ldq < n) {
        return bad(14, "LDQ is too small");
    } else if ldz < 1 || (ilz && ldz < n) {
        return bad(16, "LDZ is too small");
    } else if lwork < 1.max(n) {
        return bad(18, "WORK is too short");
    }
    let cr = |v: R| C::<R>::from_real(v);
    let rn = |v: i32| R::from(v).unwrap();
    work.get_data_mut()[0] = cr(rn(1.max(n)));
    if n <= 0 {
        work.get_data_mut()[0] = cr(rn(1));
        return Ok(0);
    }
    let (zero, one, half) = (R::zero(), R::one(), R::from(0.5).unwrap());
    let (czero, cone) = (C::<R>::new(zero, zero), C::<R>::new(one, zero));
    let (ldh_u, ldt_u, ldq_u, ldz_u) = (ldh as usize, ldt as usize, ldq as usize, ldz as usize);
    if compq == Compz::Identity {
        for j in 0..n as usize {
            for i in 0..n as usize {
                q.get_data_mut()[i + j * ldq_u] = if i == j { cone } else { czero };
            }
        }
    }
    if compz == Compz::Identity {
        for j in 0..n as usize {
            for i in 0..n as usize {
                z.get_data_mut()[i + j * ldz_u] = if i == j { cone } else { czero };
            }
        }
    }
    let inn = ihi + 1 - ilo;
    let (anorm, bnorm) = {
        let nn = inn.max(0) as usize;
        let off = (ilo - 1).max(0) as usize;
        let hb = block(h.get_data(), off * (ldh_u + 1), ldh_u, nn, nn);
        let tb = block(t.get_data(), off * (ldt_u + 1), ldt_u, nn, nn);
        (
            lanhs(Norm::Frobenius, inn, &hb, inn.max(1), rwork),
            lanhs(Norm::Frobenius, inn, &tb, inn.max(1), rwork),
        )
    };
    let atol = safmin.max(ulp * anorm);
    let btol = safmin.max(ulp * bnorm);
    let ascale = one / safmin.max(anorm);
    let bscale = one / safmin.max(bnorm);
    let (hd, td, qd, zd) = (
        h.get_data_mut(),
        t.get_data_mut(),
        q.get_data_mut(),
        z.get_data_mut(),
    );
    let (al, be) = (alpha.get_data_mut(), beta.get_data_mut());
    let ih = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldh_u;
    let it = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldt_u;
    let iq = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldq_u;
    let iz = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldz_u;
    let ix = |j: i32| (j - 1) as usize;
    let cabs1 = |x: C<R>| x.abs1();
    // `T(j,j)/ABSB` is complex / real: componentwise
    let signbc_of = |x: C<R>, absb: R| C::<R>::new(x.re / absb, x.im / absb).conjugate();
    macro_rules! normalise_diag {
        ($j:expr, $first:expr) => {{
            let j: i32 = $j;
            let absb = td[it(j, j)].modulus();
            if absb > safmin {
                let signbc = signbc_of(td[it(j, j)], absb);
                td[it(j, j)] = cr(absb);
                if ilschr {
                    zscal_w(td, j - $first, it($first, j), signbc);
                    zscal_w(hd, j + 1 - $first, ih($first, j), signbc);
                } else {
                    zscal_w(hd, 1, ih(j, j), signbc);
                }
                if ilz {
                    zscal_w(zd, n, iz(1, j), signbc);
                }
            } else {
                td[it(j, j)] = czero;
            }
            al[ix(j)] = hd[ih(j, j)];
            be[ix(j)] = td[it(j, j)];
        }};
    }
    for j in ihi + 1..=n {
        normalise_diag!(j, 1);
    }
    let mut done = ihi < ilo;
    let mut info = 0;
    let mut finished = done;
    if ihi >= ilo {
        let mut ilast = ihi;
        let (mut ifrstm, mut ilastm) = if ilschr { (1, n) } else { (ilo, ihi) };
        let mut iiter = 0i32;
        let mut eshift = czero;
        let maxit = 30 * (ihi - ilo + 1);
        let mut ifirst = 0i32;
        let mut jiter = 1;
        info = 0;
        'jit: while jiter <= maxit {
            jiter += 1;
            let mut st = CSt::Top;
            loop {
                match st {
                    CSt::Top => {
                        if ilast == ilo {
                            st = CSt::L60;
                            continue;
                        }
                        if cabs1(hd[ih(ilast, ilast - 1)])
                            <= safmin.max(
                                ulp * (cabs1(hd[ih(ilast, ilast)])
                                    + cabs1(hd[ih(ilast - 1, ilast - 1)])),
                            )
                        {
                            hd[ih(ilast, ilast - 1)] = czero;
                            st = CSt::L60;
                            continue;
                        }
                        if td[it(ilast, ilast)].modulus() <= btol {
                            td[it(ilast, ilast)] = czero;
                            st = CSt::L50;
                            continue;
                        }
                        let mut decided = false;
                        let mut j = ilast - 1;
                        while j >= ilo {
                            let ilazro = if j == ilo {
                                true
                            } else if cabs1(hd[ih(j, j - 1)])
                                <= safmin
                                    .max(ulp * (cabs1(hd[ih(j, j)]) + cabs1(hd[ih(j - 1, j - 1)])))
                            {
                                hd[ih(j, j - 1)] = czero;
                                true
                            } else {
                                false
                            };
                            if td[it(j, j)].modulus() < btol {
                                td[it(j, j)] = czero;
                                let mut ilazr2 = false;
                                if !ilazro
                                    && cabs1(hd[ih(j, j - 1)]) * (ascale * cabs1(hd[ih(j + 1, j)]))
                                        <= cabs1(hd[ih(j, j)]) * (ascale * atol)
                                {
                                    ilazr2 = true;
                                }
                                if ilazro || ilazr2 {
                                    let mut jch = j;
                                    let mut jumped = false;
                                    while jch <= ilast - 1 {
                                        let ctemp = hd[ih(jch, jch)];
                                        let (mut c, mut s, mut r) = (zero, czero, czero);
                                        lartg(ctemp, hd[ih(jch + 1, jch)], &mut c, &mut s, &mut r);
                                        hd[ih(jch, jch)] = r;
                                        hd[ih(jch + 1, jch)] = czero;
                                        zrot_s(
                                            hd,
                                            rot,
                                            ilastm - jch,
                                            ih(jch, jch + 1),
                                            ldh_u,
                                            ih(jch + 1, jch + 1),
                                            ldh_u,
                                            c,
                                            s,
                                        );
                                        zrot_s(
                                            td,
                                            rot,
                                            ilastm - jch,
                                            it(jch, jch + 1),
                                            ldt_u,
                                            it(jch + 1, jch + 1),
                                            ldt_u,
                                            c,
                                            s,
                                        );
                                        if ilq {
                                            zrot_s(
                                                qd,
                                                rot,
                                                n,
                                                iq(1, jch),
                                                1,
                                                iq(1, jch + 1),
                                                1,
                                                c,
                                                s.conjugate(),
                                            );
                                        }
                                        if ilazr2 {
                                            hd[ih(jch, jch - 1)] = hd[ih(jch, jch - 1)] * cr(c);
                                        }
                                        ilazr2 = false;
                                        if cabs1(td[it(jch + 1, jch + 1)]) >= btol {
                                            if jch + 1 >= ilast {
                                                st = CSt::L60;
                                            } else {
                                                ifirst = jch + 1;
                                                st = CSt::L70;
                                            }
                                            jumped = true;
                                            break;
                                        }
                                        td[it(jch + 1, jch + 1)] = czero;
                                        jch += 1;
                                    }
                                    if !jumped {
                                        st = CSt::L50;
                                    }
                                } else {
                                    for jch in j..=ilast - 1 {
                                        let ctemp = td[it(jch, jch + 1)];
                                        let (mut c, mut s, mut r) = (zero, czero, czero);
                                        lartg(
                                            ctemp,
                                            td[it(jch + 1, jch + 1)],
                                            &mut c,
                                            &mut s,
                                            &mut r,
                                        );
                                        td[it(jch, jch + 1)] = r;
                                        td[it(jch + 1, jch + 1)] = czero;
                                        if jch < ilastm - 1 {
                                            zrot_s(
                                                td,
                                                rot,
                                                ilastm - jch - 1,
                                                it(jch, jch + 2),
                                                ldt_u,
                                                it(jch + 1, jch + 2),
                                                ldt_u,
                                                c,
                                                s,
                                            );
                                        }
                                        zrot_s(
                                            hd,
                                            rot,
                                            ilastm - jch + 2,
                                            ih(jch, jch - 1),
                                            ldh_u,
                                            ih(jch + 1, jch - 1),
                                            ldh_u,
                                            c,
                                            s,
                                        );
                                        if ilq {
                                            zrot_s(
                                                qd,
                                                rot,
                                                n,
                                                iq(1, jch),
                                                1,
                                                iq(1, jch + 1),
                                                1,
                                                c,
                                                s.conjugate(),
                                            );
                                        }
                                        let ctemp = hd[ih(jch + 1, jch)];
                                        lartg(
                                            ctemp,
                                            hd[ih(jch + 1, jch - 1)],
                                            &mut c,
                                            &mut s,
                                            &mut r,
                                        );
                                        hd[ih(jch + 1, jch)] = r;
                                        hd[ih(jch + 1, jch - 1)] = czero;
                                        zrot_s(
                                            hd,
                                            rot,
                                            jch + 1 - ifrstm,
                                            ih(ifrstm, jch),
                                            1,
                                            ih(ifrstm, jch - 1),
                                            1,
                                            c,
                                            s,
                                        );
                                        zrot_s(
                                            td,
                                            rot,
                                            jch - ifrstm,
                                            it(ifrstm, jch),
                                            1,
                                            it(ifrstm, jch - 1),
                                            1,
                                            c,
                                            s,
                                        );
                                        if ilz {
                                            zrot_s(
                                                zd,
                                                rot,
                                                n,
                                                iz(1, jch),
                                                1,
                                                iz(1, jch - 1),
                                                1,
                                                c,
                                                s,
                                            );
                                        }
                                    }
                                    st = CSt::L50;
                                }
                                decided = true;
                                break;
                            } else if ilazro {
                                ifirst = j;
                                st = CSt::L70;
                                decided = true;
                                break;
                            }
                            j -= 1;
                        }
                        if !decided {
                            info = 2 * n + 1;
                            finished = true;
                            break 'jit;
                        }
                    }
                    CSt::L50 => {
                        let ctemp = hd[ih(ilast, ilast)];
                        let (mut c, mut s, mut r) = (zero, czero, czero);
                        lartg(ctemp, hd[ih(ilast, ilast - 1)], &mut c, &mut s, &mut r);
                        hd[ih(ilast, ilast)] = r;
                        hd[ih(ilast, ilast - 1)] = czero;
                        zrot_s(
                            hd,
                            rot,
                            ilast - ifrstm,
                            ih(ifrstm, ilast),
                            1,
                            ih(ifrstm, ilast - 1),
                            1,
                            c,
                            s,
                        );
                        zrot_s(
                            td,
                            rot,
                            ilast - ifrstm,
                            it(ifrstm, ilast),
                            1,
                            it(ifrstm, ilast - 1),
                            1,
                            c,
                            s,
                        );
                        if ilz {
                            zrot_s(zd, rot, n, iz(1, ilast), 1, iz(1, ilast - 1), 1, c, s);
                        }
                        st = CSt::L60;
                    }
                    CSt::L60 => {
                        let absb = td[it(ilast, ilast)].modulus();
                        if absb > safmin {
                            let signbc = signbc_of(td[it(ilast, ilast)], absb);
                            td[it(ilast, ilast)] = cr(absb);
                            if ilschr {
                                zscal_w(td, ilast - ifrstm, it(ifrstm, ilast), signbc);
                                zscal_w(hd, ilast + 1 - ifrstm, ih(ifrstm, ilast), signbc);
                            } else {
                                zscal_w(hd, 1, ih(ilast, ilast), signbc);
                            }
                            if ilz {
                                zscal_w(zd, n, iz(1, ilast), signbc);
                            }
                        } else {
                            td[it(ilast, ilast)] = czero;
                        }
                        al[ix(ilast)] = hd[ih(ilast, ilast)];
                        be[ix(ilast)] = td[it(ilast, ilast)];
                        ilast -= 1;
                        if ilast < ilo {
                            done = true;
                            finished = true;
                            break 'jit;
                        }
                        iiter = 0;
                        eshift = czero;
                        if !ilschr {
                            ilastm = ilast;
                            if ifrstm > ilast {
                                ifrstm = ilo;
                            }
                        }
                        st = CSt::End;
                    }
                    CSt::L70 => {
                        iiter += 1;
                        if !ilschr {
                            ifrstm = ifirst;
                        }
                        let shift;
                        if (iiter / 10) * 10 != iiter {
                            let u12 = (cr(bscale) * td[it(ilast - 1, ilast)])
                                .fortran_div(cr(bscale) * td[it(ilast, ilast)]);
                            let ad11 = (cr(ascale) * hd[ih(ilast - 1, ilast - 1)])
                                .fortran_div(cr(bscale) * td[it(ilast - 1, ilast - 1)]);
                            let ad21 = (cr(ascale) * hd[ih(ilast, ilast - 1)])
                                .fortran_div(cr(bscale) * td[it(ilast - 1, ilast - 1)]);
                            let ad12 = (cr(ascale) * hd[ih(ilast - 1, ilast)])
                                .fortran_div(cr(bscale) * td[it(ilast, ilast)]);
                            let ad22 = (cr(ascale) * hd[ih(ilast, ilast)])
                                .fortran_div(cr(bscale) * td[it(ilast, ilast)]);
                            let abi22 = ad22 - u12 * ad21;
                            let abi12 = ad12 - u12 * ad11;
                            let mut sh = abi22;
                            let ctemp = csqrt(abi12) * csqrt(ad21);
                            let mut temp = cabs1(ctemp);
                            if ctemp != czero {
                                let x = cr(half) * (ad11 - sh);
                                let temp2 = cabs1(x);
                                temp = temp.gmax(cabs1(x));
                                let xt = C::<R>::new(x.re / temp, x.im / temp);
                                let ct = C::<R>::new(ctemp.re / temp, ctemp.im / temp);
                                let mut y = cr(temp) * csqrt(xt * xt + ct * ct);
                                if temp2 > zero {
                                    let xd = C::<R>::new(x.re / temp2, x.im / temp2);
                                    if xd.re * y.re + xd.im * y.im < zero {
                                        y = -y;
                                    }
                                }
                                sh = sh - ctemp * ladiv(ctemp, x + y);
                            }
                            shift = sh;
                        } else {
                            if (iiter / 20) * 20 == iiter
                                && bscale * cabs1(td[it(ilast, ilast)]) > safmin
                            {
                                eshift = eshift
                                    + (cr(ascale) * hd[ih(ilast, ilast)])
                                        .fortran_div(cr(bscale) * td[it(ilast, ilast)]);
                            } else {
                                eshift = eshift
                                    + (cr(ascale) * hd[ih(ilast, ilast - 1)])
                                        .fortran_div(cr(bscale) * td[it(ilast - 1, ilast - 1)]);
                            }
                            shift = eshift;
                        }
                        let mut istart = ifirst;
                        let mut ctemp = czero;
                        let mut found = false;
                        let mut j = ilast - 1;
                        while j >= ifirst + 1 {
                            istart = j;
                            ctemp = cr(ascale) * hd[ih(j, j)] - shift * (cr(bscale) * td[it(j, j)]);
                            let mut temp = cabs1(ctemp);
                            let mut temp2 = ascale * cabs1(hd[ih(j + 1, j)]);
                            let tempr = temp.gmax(temp2);
                            if tempr < one && tempr != zero {
                                temp = temp / tempr;
                                temp2 = temp2 / tempr;
                            }
                            if cabs1(hd[ih(j, j - 1)]) * temp2 <= temp * atol {
                                found = true;
                                break;
                            }
                            j -= 1;
                        }
                        if !found {
                            istart = ifirst;
                            ctemp = cr(ascale) * hd[ih(ifirst, ifirst)]
                                - shift * (cr(bscale) * td[it(ifirst, ifirst)]);
                        }
                        let ctemp2 = cr(ascale) * hd[ih(istart + 1, istart)];
                        let (mut c, mut s, mut ctemp3) = (zero, czero, czero);
                        lartg(ctemp, ctemp2, &mut c, &mut s, &mut ctemp3);
                        for j in istart..=ilast - 1 {
                            if j > istart {
                                let ctemp = hd[ih(j, j - 1)];
                                let mut r = czero;
                                lartg(ctemp, hd[ih(j + 1, j - 1)], &mut c, &mut s, &mut r);
                                hd[ih(j, j - 1)] = r;
                                hd[ih(j + 1, j - 1)] = czero;
                            }
                            let sc = s.conjugate();
                            for jc in j..=ilastm {
                                let ctemp = cr(c) * hd[ih(j, jc)] + s * hd[ih(j + 1, jc)];
                                hd[ih(j + 1, jc)] =
                                    -(sc * hd[ih(j, jc)]) + cr(c) * hd[ih(j + 1, jc)];
                                hd[ih(j, jc)] = ctemp;
                                let ctemp2 = cr(c) * td[it(j, jc)] + s * td[it(j + 1, jc)];
                                td[it(j + 1, jc)] =
                                    -(sc * td[it(j, jc)]) + cr(c) * td[it(j + 1, jc)];
                                td[it(j, jc)] = ctemp2;
                            }
                            if ilq {
                                for jr in 1..=n {
                                    let ctemp = cr(c) * qd[iq(jr, j)] + sc * qd[iq(jr, j + 1)];
                                    qd[iq(jr, j + 1)] =
                                        -(s * qd[iq(jr, j)]) + cr(c) * qd[iq(jr, j + 1)];
                                    qd[iq(jr, j)] = ctemp;
                                }
                            }
                            let ctemp = td[it(j + 1, j + 1)];
                            let mut r = czero;
                            lartg(ctemp, td[it(j + 1, j)], &mut c, &mut s, &mut r);
                            td[it(j + 1, j + 1)] = r;
                            td[it(j + 1, j)] = czero;
                            let sc = s.conjugate();
                            for jr in ifrstm..=(j + 2).min(ilast) {
                                let ctemp = cr(c) * hd[ih(jr, j + 1)] + s * hd[ih(jr, j)];
                                hd[ih(jr, j)] = -(sc * hd[ih(jr, j + 1)]) + cr(c) * hd[ih(jr, j)];
                                hd[ih(jr, j + 1)] = ctemp;
                            }
                            for jr in ifrstm..=j {
                                let ctemp = cr(c) * td[it(jr, j + 1)] + s * td[it(jr, j)];
                                td[it(jr, j)] = -(sc * td[it(jr, j + 1)]) + cr(c) * td[it(jr, j)];
                                td[it(jr, j + 1)] = ctemp;
                            }
                            if ilz {
                                for jr in 1..=n {
                                    let ctemp = cr(c) * zd[iz(jr, j + 1)] + s * zd[iz(jr, j)];
                                    zd[iz(jr, j)] =
                                        -(sc * zd[iz(jr, j + 1)]) + cr(c) * zd[iz(jr, j)];
                                    zd[iz(jr, j + 1)] = ctemp;
                                }
                            }
                        }
                        st = CSt::End;
                    }
                    CSt::End => break,
                }
            }
        }
        if !finished {
            info = ilast;
        }
    }
    if done {
        for j in 1..ilo {
            normalise_diag!(j, 1);
        }
        info = 0;
    }
    work.get_data_mut()[0] = cr(rn(n));
    Ok(info)
}
