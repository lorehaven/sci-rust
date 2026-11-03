//! Eigenvectors of a generalized quasi-triangular pair (`tgevc`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tgevc` computes some or all of the right and/or left generalized
//! eigenvectors of a pair `(S, P)` in generalized real Schur form (`S` block
//! upper triangular with 1-by-1 and 2-by-2 diagonal blocks, `P` upper
//! triangular), optionally back-transforming them with `VL` / `VR`.
//!
//! # Arguments
//! - `side`, `howmny`, `select`: Which eigenvectors to compute.
//! - `n`, `s`, `lds`, `p`, `ldp`: The pair.
//! - `vl`, `ldvl`, `vr`, `ldvr`: The (back-transformed) eigenvector matrices.
//! - `mm`: Number of columns available in `vl` / `vr`.
//! - `work`: Scratch of at least `6 * n` entries.
//!
//! # Errors
//! Validates `n` (4), `s` (5), `lds` (6), `p` (7), `ldp` (8), `ldvl` (10),
//! `ldvr` (12) and `mm` (13).
//!
//! # Returns
//! `(m, info)`: the number of columns used, and `0` or the index of a 2-by-2
//! block with a real eigenvalue pair.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    clippy::items_after_statements,
    clippy::useless_let_if_seq,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::suboptimal_flops,
    clippy::int_plus_one,
    clippy::range_minus_one,
    clippy::branches_sharing_code,
    clippy::manual_swap,
    clippy::unused_unit,
    clippy::while_let_loop,
    clippy::cognitive_complexity,
    unused_assignments,
    unused_mut,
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

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::ladiv::{cladiv, zladiv};
use crate::lag2::lag2;
use crate::laln2::{dlaln2_v, slaln2_v};
use crate::options::{EigSide, Howmny};

type Laln2<R> = fn(
    bool,
    i32,
    i32,
    R,
    R,
    &MatRef<'_, R>,
    i32,
    R,
    R,
    &MatRef<'_, R>,
    i32,
    R,
    R,
    &mut MatMut<'_, R>,
    i32,
    &mut R,
    &mut R,
    &mut i32,
);

macro_rules! tgevc_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $laln2:ident, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: EigSide, howmny: Howmny, select: &[bool], n: i32, s: &FortranArray<$r>, lds: i32,
            p: &FortranArray<$r>, ldp: i32, vl: &mut FortranArray<$r>, ldvl: i32, vr: &mut FortranArray<$r>,
            ldvr: i32, mm: i32, work: &mut FortranArray<$r>,
        ) -> Result<(i32, i32)> {
            let (safmin, eps, base) = (
                crate::lamch::$lam(crate::lamch::MachineParam::SafeMin),
                crate::lamch::$lam(crate::lamch::MachineParam::Eps),
                crate::lamch::$lam(crate::lamch::MachineParam::Base),
            );
            tgevc_real::<$r>(side, howmny, select, n, s, lds, p, ldp, vl, ldvl, vr, ldvr, mm, work, safmin, eps * base, $laln2)
        }
    };
}

tgevc_wrapper!(
    /// Real Single Precision implementation of tgevc
    stgevc,
    f32,
    slaln2_v,
    slamch
);
tgevc_wrapper!(
    /// Real Double Precision implementation of tgevc
    dtgevc,
    f64,
    dlaln2_v,
    dlamch
);

#[allow(clippy::too_many_arguments)]
fn tgevc_real<R: RealScalar + Ops>(
    side: EigSide,
    howmny: Howmny,
    select: &[bool],
    n: i32,
    s: &FortranArray<R>,
    lds: i32,
    p: &FortranArray<R>,
    ldp: i32,
    vl: &mut FortranArray<R>,
    ldvl: i32,
    vr: &mut FortranArray<R>,
    ldvr: i32,
    mm: i32,
    work: &mut FortranArray<R>,
    safmin: R,
    ulp: R,
    laln2: Laln2<R>,
) -> Result<(i32, i32)> {
    let compl = side != EigSide::Right;
    let compr = side != EigSide::Left;
    let ilall = howmny != Howmny::Selected;
    let ilback = howmny == Howmny::Backtransform;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if n < 0 {
        return bad(4, "N must be non-negative");
    } else if lds < 1.max(n) {
        return bad(6, "LDS must be at least max(1, N)");
    } else if ldp < 1.max(n) {
        return bad(8, "LDP must be at least max(1, N)");
    }
    let (zero, one) = (R::zero(), R::one());
    let (lds_u, ldp_u, ldvl_u, ldvr_u) = (lds as usize, ldp as usize, ldvl as usize, ldvr as usize);
    let sd = s.get_data();
    let pd = p.get_data();
    let is = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lds_u;
    let ip = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldp_u;
    let ivl = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldvl_u;
    let ivr = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldvr_u;
    let sel = |j: i32| select[(j - 1) as usize];
    // number of columns needed
    let im = if ilall {
        n
    } else {
        let mut im = 0;
        let mut ilcplx = false;
        for j in 1..=n {
            if ilcplx {
                ilcplx = false;
                continue;
            }
            if j < n && sd[is(j + 1, j)] != zero {
                ilcplx = true;
            }
            if ilcplx {
                if sel(j) || sel(j + 1) {
                    im += 2;
                }
            } else if sel(j) {
                im += 1;
            }
        }
        im
    };
    let (mut ilabad, mut ilbbad) = (false, false);
    for j in 1..n {
        if sd[is(j + 1, j)] != zero {
            if pd[ip(j, j)] == zero || pd[ip(j + 1, j + 1)] == zero || pd[ip(j, j + 1)] != zero {
                ilbbad = true;
            }
            if j < n - 1 && sd[is(j + 2, j + 1)] != zero {
                ilabad = true;
            }
        }
    }
    if ilabad {
        return bad(5, "S has consecutive 2-by-2 blocks");
    } else if ilbbad {
        return bad(7, "P is not compatible with the 2-by-2 blocks of S");
    } else if (compl && ldvl < n) || ldvl < 1 {
        return bad(10, "LDVL is too small");
    } else if (compr && ldvr < n) || ldvr < 1 {
        return bad(12, "LDVR is too small");
    } else if mm < im {
        return bad(13, "MM is too small");
    }
    let m = im;
    if n == 0 {
        return Ok((m, 0));
    }
    let w = work.get_data_mut();
    let wi = |k: i32| (k - 1) as usize;
    let nn = n;
    let vld = vl.get_data_mut();
    let vrd = vr.get_data_mut();
    let rn = |v: i32| R::from(v).unwrap();
    let safety = R::from(100.0).unwrap();
    let small = safmin * rn(n) / ulp;
    let big = one / small;
    let bignum = one / (safmin * rn(n));
    // norms of the strictly upper part of the columns
    let mut anorm = sd[is(1, 1)].abs();
    if n > 1 {
        anorm = anorm + sd[is(2, 1)].abs();
    }
    let mut bnorm = pd[ip(1, 1)].abs();
    w[wi(1)] = zero;
    w[wi(nn + 1)] = zero;
    for j in 2..=n {
        let mut temp = zero;
        let mut temp2 = zero;
        let iend = if sd[is(j, j - 1)] == zero {
            j - 1
        } else {
            j - 2
        };
        for i in 1..=iend {
            temp = temp + sd[is(i, j)].abs();
            temp2 = temp2 + pd[ip(i, j)].abs();
        }
        w[wi(j)] = temp;
        w[wi(nn + j)] = temp2;
        for i in iend + 1..=(j + 1).min(n) {
            temp = temp + sd[is(i, j)].abs();
            temp2 = temp2 + pd[ip(i, j)].abs();
        }
        anorm = anorm.max(temp);
        bnorm = bnorm.max(temp2);
    }
    let ascale = one / anorm.max(safmin);
    let bscale = one / bnorm.max(safmin);
    let mut info = 0;

    // 2x2 window of S at (j, j) in LAPACK column order
    let win_s_arr = |j: i32, na: i32| {
        let mut v = [zero; 4];
        v[0] = sd[is(j, j)];
        if na == 2 {
            v[1] = sd[is(j + 1, j)];
            v[2] = sd[is(j, j + 1)];
            v[3] = sd[is(j + 1, j + 1)];
        }
        v
    };
    let win_s = |j: i32, na: i32| FortranArray::new(&win_s_arr(j, na), &[2, 2]);

    if compl {
        let mut ieig = 0i32;
        let mut ilcplx = false;
        for je in 1..=n {
            if ilcplx {
                ilcplx = false;
                continue;
            }
            let mut nw = 1;
            if je < n && sd[is(je + 1, je)] != zero {
                ilcplx = true;
                nw = 2;
            }
            let ilcomp = if ilall {
                true
            } else if ilcplx {
                sel(je) || sel(je + 1)
            } else {
                sel(je)
            };
            if !ilcomp {
                continue;
            }
            if !ilcplx && sd[is(je, je)].abs() <= safmin && pd[ip(je, je)].abs() <= safmin {
                ieig += 1;
                for jr in 1..=n {
                    vld[ivl(jr, ieig)] = zero;
                }
                vld[ivl(ieig, ieig)] = one;
                continue;
            }
            for jr in 1..=nw * n {
                w[wi(2 * nn + jr)] = zero;
            }
            let (mut acoef, mut acoefa, mut bcoefr, mut bcoefi, mut bcoefa, mut xmax);
            let mut scale;
            if !ilcplx {
                let temp = one
                    / (sd[is(je, je)].abs() * ascale)
                        .max(pd[ip(je, je)].abs() * bscale)
                        .max(safmin);
                let salfar = (temp * sd[is(je, je)]) * ascale;
                let sbeta = (temp * pd[ip(je, je)]) * bscale;
                acoef = sbeta * ascale;
                bcoefr = salfar * bscale;
                bcoefi = zero;
                scale = one;
                let lsa = sbeta.abs() >= safmin && acoef.abs() < small;
                let lsb = salfar.abs() >= safmin && bcoefr.abs() < small;
                if lsa {
                    scale = (small / sbeta.abs()) * anorm.min(big);
                }
                if lsb {
                    scale = scale.gmax((small / salfar.abs()) * bnorm.gmin(big));
                }
                if lsa || lsb {
                    scale = scale.gmin(one / (safmin * one.gmax(acoef.abs()).gmax(bcoefr.abs())));
                    acoef = if lsa {
                        ascale * (scale * sbeta)
                    } else {
                        scale * acoef
                    };
                    bcoefr = if lsb {
                        bscale * (scale * salfar)
                    } else {
                        scale * bcoefr
                    };
                }
                acoefa = acoef.abs();
                bcoefa = bcoefr.abs();
                w[wi(2 * nn + je)] = one;
                xmax = one;
            } else {
                let (a0, t0, b0, t1, bi0) = lag2(
                    &win_s(je, 2),
                    2,
                    &FortranArray::new(
                        &[
                            pd[ip(je, je)],
                            pd[ip(je + 1, je)],
                            pd[ip(je, je + 1)],
                            pd[ip(je + 1, je + 1)],
                        ],
                        &[2, 2],
                    ),
                    2,
                    safmin * safety,
                );
                let _ = (t0, t1);
                acoef = a0;
                bcoefr = b0;
                bcoefi = -bi0;
                if bcoefi == zero {
                    return Ok((m, je));
                }
                acoefa = acoef.abs();
                bcoefa = bcoefr.abs() + bcoefi.abs();
                scale = one;
                if acoefa * ulp < safmin && acoefa >= safmin {
                    scale = (safmin / ulp) / acoefa;
                }
                if bcoefa * ulp < safmin && bcoefa >= safmin {
                    scale = scale.gmax((safmin / ulp) / bcoefa);
                }
                if safmin * acoefa > ascale {
                    scale = ascale / (safmin * acoefa);
                }
                if safmin * bcoefa > bscale {
                    scale = scale.gmin(bscale / (safmin * bcoefa));
                }
                if scale != one {
                    acoef = scale * acoef;
                    acoefa = acoef.abs();
                    bcoefr = scale * bcoefr;
                    bcoefi = scale * bcoefi;
                    bcoefa = bcoefr.abs() + bcoefi.abs();
                }
                let mut temp = acoef * sd[is(je + 1, je)];
                let temp2r = acoef * sd[is(je, je)] - bcoefr * pd[ip(je, je)];
                let temp2i = -bcoefi * pd[ip(je, je)];
                if temp.abs() > temp2r.abs() + temp2i.abs() {
                    w[wi(2 * nn + je)] = one;
                    w[wi(3 * nn + je)] = zero;
                    w[wi(2 * nn + je + 1)] = -temp2r / temp;
                    w[wi(3 * nn + je + 1)] = -temp2i / temp;
                } else {
                    w[wi(2 * nn + je + 1)] = one;
                    w[wi(3 * nn + je + 1)] = zero;
                    temp = acoef * sd[is(je, je + 1)];
                    w[wi(2 * nn + je)] =
                        (bcoefr * pd[ip(je + 1, je + 1)] - acoef * sd[is(je + 1, je + 1)]) / temp;
                    w[wi(3 * nn + je)] = bcoefi * pd[ip(je + 1, je + 1)] / temp;
                }
                xmax = (w[wi(2 * nn + je)].abs() + w[wi(3 * nn + je)].abs())
                    .max(w[wi(2 * nn + je + 1)].abs() + w[wi(3 * nn + je + 1)].abs());
            }
            let dmin = (ulp * acoefa * anorm).max(ulp * bcoefa * bnorm).max(safmin);
            let mut il2by2 = false;
            let mut j = je + nw;
            while j <= n {
                if il2by2 {
                    il2by2 = false;
                    j += 1;
                    continue;
                }
                let mut na = 1;
                let mut bdiag = [pd[ip(j, j)], zero];
                if j < n && sd[is(j + 1, j)] != zero {
                    il2by2 = true;
                    bdiag[1] = pd[ip(j + 1, j + 1)];
                    na = 2;
                }
                let xscale = one / one.max(xmax);
                let mut temp = w[wi(j)]
                    .max(w[wi(nn + j)])
                    .max(acoefa * w[wi(j)] + bcoefa * w[wi(nn + j)]);
                if il2by2 {
                    temp = temp
                        .max(w[wi(j + 1)])
                        .max(w[wi(nn + j + 1)])
                        .max(acoefa * w[wi(j + 1)] + bcoefa * w[wi(nn + j + 1)]);
                }
                if temp > bignum * xscale {
                    for jw in 0..nw {
                        for jr in je..=j - 1 {
                            w[wi((jw + 2) * nn + jr)] = xscale * w[wi((jw + 2) * nn + jr)];
                        }
                    }
                    xmax = xmax * xscale;
                }
                let mut sums = [[zero; 2]; 2];
                let mut sump = [[zero; 2]; 2];
                for jw in 1..=nw {
                    for ja in 1..=na {
                        let (mut acc_s, mut acc_p) = (zero, zero);
                        let len = (j - je).max(0) as usize;
                        let (s0, p0, w0) = (
                            is(je, j + ja - 1),
                            ip(je, j + ja - 1),
                            wi((jw + 1) * nn + je),
                        );
                        for ((sv, pv), wv) in sd[s0..s0 + len]
                            .iter()
                            .zip(&pd[p0..p0 + len])
                            .zip(&w[w0..w0 + len])
                        {
                            acc_s = acc_s + *sv * *wv;
                            acc_p = acc_p + *pv * *wv;
                        }
                        sums[(ja - 1) as usize][(jw - 1) as usize] = acc_s;
                        sump[(ja - 1) as usize][(jw - 1) as usize] = acc_p;
                    }
                }
                let mut sum = [zero; 4]; // column-major 2x2
                for ja in 0..na as usize {
                    if ilcplx {
                        sum[ja] =
                            -acoef * sums[ja][0] + bcoefr * sump[ja][0] - bcoefi * sump[ja][1];
                        sum[ja + 2] =
                            -acoef * sums[ja][1] + bcoefr * sump[ja][1] + bcoefi * sump[ja][0];
                    } else {
                        sum[ja] = -acoef * sums[ja][0] + bcoefr * sump[ja][0];
                    }
                }
                let mut xw_arr = [zero; 4];
                let (mut sc, mut xn, mut iinfo) = (zero, zero, 0);
                laln2(
                    true,
                    na,
                    nw,
                    dmin,
                    acoef,
                    &MatRef::new(&win_s_arr(j, na), 2, 2, 2),
                    2,
                    bdiag[0],
                    bdiag[1],
                    &MatRef::new(&sum, 2, 2, 2),
                    2,
                    bcoefr,
                    bcoefi,
                    &mut MatMut::new(&mut xw_arr, 2, 2, 2),
                    2,
                    &mut sc,
                    &mut xn,
                    &mut iinfo,
                );
                let _ = iinfo;
                scale = sc;
                temp = xn;
                for jw in 0..nw {
                    for ja in 0..na {
                        w[wi((jw + 2) * nn + j + ja)] = xw_arr[(ja + 2 * jw) as usize];
                    }
                }
                if scale < one {
                    for jw in 0..nw {
                        for jr in je..=j - 1 {
                            w[wi((jw + 2) * nn + jr)] = scale * w[wi((jw + 2) * nn + jr)];
                        }
                    }
                    xmax = scale * xmax;
                }
                xmax = xmax.gmax(temp);
                j += 1;
            }
            ieig += 1;
            let ibeg;
            if ilback {
                for jw in 0..nw {
                    // DGEMV('N', n, n+1-je, 1, VL(1,je), ldvl, WORK((jw+2)n+je), 1, 0, WORK((jw+4)n+1), 1)
                    for jr in 1..=n {
                        w[wi((jw + 4) * nn + jr)] = zero;
                    }
                    let nu = n as usize;
                    for jc in je..=n {
                        let temp = one * w[wi((jw + 2) * nn + jc)];
                        let y = &mut w[wi((jw + 4) * nn + 1)..][..nu];
                        for (yi, &vi) in y.iter_mut().zip(&vld[ivl(1, jc)..][..nu]) {
                            *yi = *yi + temp * vi;
                        }
                    }
                }
                for jw in 0..nw {
                    for jr in 1..=n {
                        vld[ivl(jr, je + jw)] = w[wi(4 * nn + 1 + jw * nn + jr - 1)];
                    }
                }
                ibeg = 1;
            } else {
                for jw in 0..nw {
                    for jr in 1..=n {
                        vld[ivl(jr, ieig + jw)] = w[wi(2 * nn + 1 + jw * nn + jr - 1)];
                    }
                }
                ibeg = je;
            }
            xmax = zero;
            if ilcplx {
                for j in ibeg..=n {
                    xmax = xmax.gmax(vld[ivl(j, ieig)].abs() + vld[ivl(j, ieig + 1)].abs());
                }
            } else {
                for j in ibeg..=n {
                    xmax = xmax.gmax(vld[ivl(j, ieig)].abs());
                }
            }
            if xmax > safmin {
                let xscale = one / xmax;
                for jw in 0..nw {
                    for jr in ibeg..=n {
                        vld[ivl(jr, ieig + jw)] = xscale * vld[ivl(jr, ieig + jw)];
                    }
                }
            }
            ieig += nw - 1;
        }
    }
    if compr {
        let mut ieig = im + 1;
        let mut ilcplx = false;
        let mut je = n;
        while je >= 1 {
            let cur = je;
            je -= 1;
            let je = cur;
            if ilcplx {
                ilcplx = false;
                continue;
            }
            let mut nw = 1;
            if je > 1 && sd[is(je, je - 1)] != zero {
                ilcplx = true;
                nw = 2;
            }
            let ilcomp = if ilall {
                true
            } else if ilcplx {
                sel(je) || sel(je - 1)
            } else {
                sel(je)
            };
            if !ilcomp {
                continue;
            }
            if !ilcplx && sd[is(je, je)].abs() <= safmin && pd[ip(je, je)].abs() <= safmin {
                ieig -= 1;
                for jr in 1..=n {
                    vrd[ivr(jr, ieig)] = zero;
                }
                vrd[ivr(ieig, ieig)] = one;
                continue;
            }
            for jw in 0..nw {
                for jr in 1..=n {
                    w[wi((jw + 2) * nn + jr)] = zero;
                }
            }
            let (mut acoef, mut acoefa, mut bcoefr, mut bcoefi, mut bcoefa, mut xmax);
            let mut scale;
            if !ilcplx {
                let temp = one
                    / (sd[is(je, je)].abs() * ascale)
                        .max(pd[ip(je, je)].abs() * bscale)
                        .max(safmin);
                let salfar = (temp * sd[is(je, je)]) * ascale;
                let sbeta = (temp * pd[ip(je, je)]) * bscale;
                acoef = sbeta * ascale;
                bcoefr = salfar * bscale;
                bcoefi = zero;
                scale = one;
                let lsa = sbeta.abs() >= safmin && acoef.abs() < small;
                let lsb = salfar.abs() >= safmin && bcoefr.abs() < small;
                if lsa {
                    scale = (small / sbeta.abs()) * anorm.min(big);
                }
                if lsb {
                    scale = scale.gmax((small / salfar.abs()) * bnorm.gmin(big));
                }
                if lsa || lsb {
                    scale = scale.gmin(one / (safmin * one.gmax(acoef.abs()).gmax(bcoefr.abs())));
                    acoef = if lsa {
                        ascale * (scale * sbeta)
                    } else {
                        scale * acoef
                    };
                    bcoefr = if lsb {
                        bscale * (scale * salfar)
                    } else {
                        scale * bcoefr
                    };
                }
                acoefa = acoef.abs();
                bcoefa = bcoefr.abs();
                w[wi(2 * nn + je)] = one;
                xmax = one;
                for jr in 1..=je - 1 {
                    w[wi(2 * nn + jr)] = bcoefr * pd[ip(jr, je)] - acoef * sd[is(jr, je)];
                }
            } else {
                let (a0, t0, b0, t1, bi0) = lag2(
                    &win_s(je - 1, 2),
                    2,
                    &FortranArray::new(
                        &[
                            pd[ip(je - 1, je - 1)],
                            pd[ip(je, je - 1)],
                            pd[ip(je - 1, je)],
                            pd[ip(je, je)],
                        ],
                        &[2, 2],
                    ),
                    2,
                    safmin * safety,
                );
                let _ = (t0, t1);
                acoef = a0;
                bcoefr = b0;
                bcoefi = bi0;
                if bcoefi == zero {
                    return Ok((m, je - 1));
                }
                acoefa = acoef.abs();
                bcoefa = bcoefr.abs() + bcoefi.abs();
                scale = one;
                if acoefa * ulp < safmin && acoefa >= safmin {
                    scale = (safmin / ulp) / acoefa;
                }
                if bcoefa * ulp < safmin && bcoefa >= safmin {
                    scale = scale.gmax((safmin / ulp) / bcoefa);
                }
                if safmin * acoefa > ascale {
                    scale = ascale / (safmin * acoefa);
                }
                if safmin * bcoefa > bscale {
                    scale = scale.gmin(bscale / (safmin * bcoefa));
                }
                if scale != one {
                    acoef = scale * acoef;
                    acoefa = acoef.abs();
                    bcoefr = scale * bcoefr;
                    bcoefi = scale * bcoefi;
                    bcoefa = bcoefr.abs() + bcoefi.abs();
                }
                let mut temp = acoef * sd[is(je, je - 1)];
                let temp2r = acoef * sd[is(je, je)] - bcoefr * pd[ip(je, je)];
                let temp2i = -bcoefi * pd[ip(je, je)];
                if temp.abs() >= temp2r.abs() + temp2i.abs() {
                    w[wi(2 * nn + je)] = one;
                    w[wi(3 * nn + je)] = zero;
                    w[wi(2 * nn + je - 1)] = -temp2r / temp;
                    w[wi(3 * nn + je - 1)] = -temp2i / temp;
                } else {
                    w[wi(2 * nn + je - 1)] = one;
                    w[wi(3 * nn + je - 1)] = zero;
                    temp = acoef * sd[is(je - 1, je)];
                    w[wi(2 * nn + je)] =
                        (bcoefr * pd[ip(je - 1, je - 1)] - acoef * sd[is(je - 1, je - 1)]) / temp;
                    w[wi(3 * nn + je)] = bcoefi * pd[ip(je - 1, je - 1)] / temp;
                }
                xmax = (w[wi(2 * nn + je)].abs() + w[wi(3 * nn + je)].abs())
                    .max(w[wi(2 * nn + je - 1)].abs() + w[wi(3 * nn + je - 1)].abs());
                let creala = acoef * w[wi(2 * nn + je - 1)];
                let cimaga = acoef * w[wi(3 * nn + je - 1)];
                let crealb = bcoefr * w[wi(2 * nn + je - 1)] - bcoefi * w[wi(3 * nn + je - 1)];
                let cimagb = bcoefi * w[wi(2 * nn + je - 1)] + bcoefr * w[wi(3 * nn + je - 1)];
                let cre2a = acoef * w[wi(2 * nn + je)];
                let cim2a = acoef * w[wi(3 * nn + je)];
                let cre2b = bcoefr * w[wi(2 * nn + je)] - bcoefi * w[wi(3 * nn + je)];
                let cim2b = bcoefi * w[wi(2 * nn + je)] + bcoefr * w[wi(3 * nn + je)];
                for jr in 1..=je - 2 {
                    w[wi(2 * nn + jr)] = -creala * sd[is(jr, je - 1)] + crealb * pd[ip(jr, je - 1)]
                        - cre2a * sd[is(jr, je)]
                        + cre2b * pd[ip(jr, je)];
                    w[wi(3 * nn + jr)] = -cimaga * sd[is(jr, je - 1)] + cimagb * pd[ip(jr, je - 1)]
                        - cim2a * sd[is(jr, je)]
                        + cim2b * pd[ip(jr, je)];
                }
            }
            let dmin = (ulp * acoefa * anorm).max(ulp * bcoefa * bnorm).max(safmin);
            let mut il2by2 = false;
            let mut j = je - nw;
            while j >= 1 {
                let cur = j;
                j -= 1;
                let j = cur;
                if !il2by2 && j > 1 && sd[is(j, j - 1)] != zero {
                    il2by2 = true;
                    continue;
                }
                let mut bdiag = [pd[ip(j, j)], zero];
                let na;
                if il2by2 {
                    na = 2;
                    bdiag[1] = pd[ip(j + 1, j + 1)];
                } else {
                    na = 1;
                }
                // B = WORK(2N+J) with ldb = N (na rows, nw columns)
                let mut bv = [zero; 4];
                for jw in 0..nw {
                    for ja in 0..na {
                        bv[(ja + 2 * jw) as usize] = w[wi((jw + 2) * nn + j + ja)];
                    }
                }
                let mut sumv_arr = [zero; 4];
                let (mut sc, mut xn, mut iinfo) = (zero, zero, 0);
                laln2(
                    false,
                    na,
                    nw,
                    dmin,
                    acoef,
                    &MatRef::new(&win_s_arr(j, na), 2, 2, 2),
                    2,
                    bdiag[0],
                    bdiag[1],
                    &MatRef::new(&bv, 2, 2, 2),
                    2,
                    bcoefr,
                    bcoefi,
                    &mut MatMut::new(&mut sumv_arr, 2, 2, 2),
                    2,
                    &mut sc,
                    &mut xn,
                    &mut iinfo,
                );
                let _ = iinfo;
                scale = sc;
                let temp = xn;
                if scale < one {
                    for jw in 0..nw {
                        for jr in 1..=je {
                            w[wi((jw + 2) * nn + jr)] = scale * w[wi((jw + 2) * nn + jr)];
                        }
                    }
                }
                xmax = (scale * xmax).max(temp);
                for jw in 1..=nw {
                    for ja in 1..=na {
                        w[wi((jw + 1) * nn + j + ja - 1)] =
                            sumv_arr[((ja - 1) + 2 * (jw - 1)) as usize];
                    }
                }
                if j > 1 {
                    let xscale = one / one.max(xmax);
                    let mut temp = acoefa * w[wi(j)] + bcoefa * w[wi(nn + j)];
                    if il2by2 {
                        temp = temp.gmax(acoefa * w[wi(j + 1)] + bcoefa * w[wi(nn + j + 1)]);
                    }
                    temp = temp.gmax(acoefa).gmax(bcoefa);
                    if temp > bignum * xscale {
                        for jw in 0..nw {
                            for jr in 1..=je {
                                w[wi((jw + 2) * nn + jr)] = xscale * w[wi((jw + 2) * nn + jr)];
                            }
                        }
                        xmax = xmax * xscale;
                    }
                    for ja in 1..=na {
                        if ilcplx {
                            let creala = acoef * w[wi(2 * nn + j + ja - 1)];
                            let cimaga = acoef * w[wi(3 * nn + j + ja - 1)];
                            let crealb = bcoefr * w[wi(2 * nn + j + ja - 1)]
                                - bcoefi * w[wi(3 * nn + j + ja - 1)];
                            let cimagb = bcoefi * w[wi(2 * nn + j + ja - 1)]
                                + bcoefr * w[wi(3 * nn + j + ja - 1)];
                            let len = (j - 1).max(0) as usize;
                            let (s0, p0) = (is(1, j + ja - 1), ip(1, j + ja - 1));
                            let (lo, hi) = w.split_at_mut(wi(3 * nn + 1));
                            let w2 = &mut lo[wi(2 * nn + 1)..][..len];
                            let w3 = &mut hi[..len];
                            for (((x2, x3), sv), pv) in w2
                                .iter_mut()
                                .zip(w3.iter_mut())
                                .zip(&sd[s0..s0 + len])
                                .zip(&pd[p0..p0 + len])
                            {
                                *x2 = *x2 - creala * *sv + crealb * *pv;
                                *x3 = *x3 - cimaga * *sv + cimagb * *pv;
                            }
                        } else {
                            let creala = acoef * w[wi(2 * nn + j + ja - 1)];
                            let crealb = bcoefr * w[wi(2 * nn + j + ja - 1)];
                            let len = (j - 1).max(0) as usize;
                            let (s0, p0, w0) =
                                (is(1, j + ja - 1), ip(1, j + ja - 1), wi(2 * nn + 1));
                            for ((x2, sv), pv) in w[w0..w0 + len]
                                .iter_mut()
                                .zip(&sd[s0..s0 + len])
                                .zip(&pd[p0..p0 + len])
                            {
                                *x2 = *x2 - creala * *sv + crealb * *pv;
                            }
                        }
                    }
                }
                il2by2 = false;
            }
            ieig -= nw;
            let iend;
            if ilback {
                for jw in 0..nw {
                    let nu = n as usize;
                    let t1 = w[wi((jw + 2) * nn + 1)];
                    for (yi, &vi) in w[wi((jw + 4) * nn + 1)..][..nu]
                        .iter_mut()
                        .zip(&vrd[ivr(1, 1)..][..nu])
                    {
                        *yi = t1 * vi;
                    }
                    for jc in 2..=je {
                        let temp = w[wi((jw + 2) * nn + jc)];
                        let y = &mut w[wi((jw + 4) * nn + 1)..][..nu];
                        for (yi, &vi) in y.iter_mut().zip(&vrd[ivr(1, jc)..][..nu]) {
                            *yi = *yi + temp * vi;
                        }
                    }
                }
                for jw in 0..nw {
                    for jr in 1..=n {
                        vrd[ivr(jr, ieig + jw)] = w[wi((jw + 4) * nn + jr)];
                    }
                }
                iend = n;
            } else {
                for jw in 0..nw {
                    for jr in 1..=n {
                        vrd[ivr(jr, ieig + jw)] = w[wi((jw + 2) * nn + jr)];
                    }
                }
                iend = je;
            }
            xmax = zero;
            if ilcplx {
                for j in 1..=iend {
                    xmax = xmax.gmax(vrd[ivr(j, ieig)].abs() + vrd[ivr(j, ieig + 1)].abs());
                }
            } else {
                for j in 1..=iend {
                    xmax = xmax.gmax(vrd[ivr(j, ieig)].abs());
                }
            }
            if xmax > safmin {
                let xscale = one / xmax;
                for jw in 0..nw {
                    for jr in 1..=iend {
                        vrd[ivr(jr, ieig + jw)] = xscale * vrd[ivr(jr, ieig + jw)];
                    }
                }
            }
        }
    }
    let _ = &mut info;
    Ok((m, info))
}

type CLadiv<R> = fn(Complex<R>, Complex<R>) -> Complex<R>;

macro_rules! tgevc_complex_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $ladiv:ident, $lam:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: EigSide, howmny: Howmny, select: &[bool], n: i32, s: &FortranArray<Complex<$r>>, lds: i32,
            p: &FortranArray<Complex<$r>>, ldp: i32, vl: &mut FortranArray<Complex<$r>>, ldvl: i32,
            vr: &mut FortranArray<Complex<$r>>, ldvr: i32, mm: i32, work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let (safmin, eps, base) = (
                crate::lamch::$lam(crate::lamch::MachineParam::SafeMin),
                crate::lamch::$lam(crate::lamch::MachineParam::Eps),
                crate::lamch::$lam(crate::lamch::MachineParam::Base),
            );
            tgevc_cplx::<$r>(side, howmny, select, n, s, lds, p, ldp, vl, ldvl, vr, ldvr, mm, work, rwork, safmin, eps * base, $ladiv)
        }
    };
}

tgevc_complex_wrapper!(
    /// Complex Single Precision implementation of tgevc
    ctgevc,
    f32,
    cladiv,
    slamch
);
tgevc_complex_wrapper!(
    /// Complex Double Precision implementation of tgevc
    ztgevc,
    f64,
    zladiv,
    dlamch
);

#[allow(clippy::too_many_arguments)]
fn tgevc_cplx<R: RealScalar + Ops>(
    side: EigSide,
    howmny: Howmny,
    select: &[bool],
    n: i32,
    s: &FortranArray<Complex<R>>,
    lds: i32,
    p: &FortranArray<Complex<R>>,
    ldp: i32,
    vl: &mut FortranArray<Complex<R>>,
    ldvl: i32,
    vr: &mut FortranArray<Complex<R>>,
    ldvr: i32,
    mm: i32,
    work: &mut FortranArray<Complex<R>>,
    rwork: &mut FortranArray<R>,
    safmin: R,
    ulp: R,
    ladiv: CLadiv<R>,
) -> Result<i32>
where
    Complex<R>: Scalar<Real = R> + Number,
{
    type C<R> = Complex<R>;
    let compl = side != EigSide::Right;
    let compr = side != EigSide::Left;
    let ilall = howmny != Howmny::Selected;
    let ilback = howmny == Howmny::Backtransform;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if n < 0 {
        return bad(4, "N must be non-negative");
    } else if lds < 1.max(n) {
        return bad(6, "LDS must be at least max(1, N)");
    } else if ldp < 1.max(n) {
        return bad(8, "LDP must be at least max(1, N)");
    }
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (C::<R>::new(zero, zero), C::<R>::new(one, zero));
    let cr = |v: R| C::<R>::from_real(v);
    let (lds_u, ldp_u, ldvl_u, ldvr_u) = (lds as usize, ldp as usize, ldvl as usize, ldvr as usize);
    let sd = s.get_data();
    let pd = p.get_data();
    let is = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * lds_u;
    let ip = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldp_u;
    let ivl = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldvl_u;
    let ivr = |i: i32, j: i32| (i - 1) as usize + (j - 1) as usize * ldvr_u;
    let im = if ilall {
        n
    } else {
        select.iter().take(n as usize).filter(|&&b| b).count() as i32
    };
    let ilbbad = (1..=n).any(|j| pd[ip(j, j)].im != zero);
    if ilbbad {
        return bad(7, "the diagonal of P must be real");
    } else if (compl && ldvl < n) || ldvl < 1 {
        return bad(10, "LDVL is too small");
    } else if (compr && ldvr < n) || ldvr < 1 {
        return bad(12, "LDVR is too small");
    } else if mm < im {
        return bad(13, "MM is too small");
    }
    if n == 0 {
        return Ok(im);
    }
    let nn = n;
    let nu = n as usize;
    let rn = |v: i32| R::from(v).unwrap();
    let cabs1 = |x: C<R>| x.abs1();
    let sel = |j: i32| select[(j - 1) as usize];
    let small = safmin * rn(n) / ulp;
    let big = one / small;
    let bignum = one / (safmin * rn(n));
    let rw = rwork.get_data_mut();
    let w = work.get_data_mut();
    let vld = vl.get_data_mut();
    let vrd = vr.get_data_mut();
    let wi = |k: i32| (k - 1) as usize;
    let mut anorm = cabs1(sd[is(1, 1)]);
    let mut bnorm = cabs1(pd[ip(1, 1)]);
    rw[wi(1)] = zero;
    rw[wi(nn + 1)] = zero;
    for j in 2..=n {
        rw[wi(j)] = zero;
        rw[wi(nn + j)] = zero;
        for i in 1..j {
            rw[wi(j)] = rw[wi(j)] + cabs1(sd[is(i, j)]);
            rw[wi(nn + j)] = rw[wi(nn + j)] + cabs1(pd[ip(i, j)]);
        }
        anorm = anorm.max(rw[wi(j)] + cabs1(sd[is(j, j)]));
        bnorm = bnorm.max(rw[wi(nn + j)] + cabs1(pd[ip(j, j)]));
    }
    let ascale = one / anorm.max(safmin);
    let bscale = one / bnorm.max(safmin);
    let _ = nu;
    // shared start: scaled coefficients of the eigenvalue (acoeff, bcoeff)
    let coeffs = |sjj: C<R>, pjj: C<R>| -> (R, C<R>) {
        let temp = one / (cabs1(sjj) * ascale).max(pjj.re.abs() * bscale).max(safmin);
        let salpha = cr(temp) * sjj * cr(ascale);
        let sbeta = (temp * pjj.re) * bscale;
        let mut acoeff = sbeta * ascale;
        let mut bcoeff = salpha * cr(bscale);
        let lsa = sbeta.abs() >= safmin && acoeff.abs() < small;
        let lsb = cabs1(salpha) >= safmin && cabs1(bcoeff) < small;
        let mut scale = one;
        if lsa {
            scale = (small / sbeta.abs()) * anorm.min(big);
        }
        if lsb {
            scale = scale.gmax((small / cabs1(salpha)) * bnorm.gmin(big));
        }
        if lsa || lsb {
            scale = scale.gmin(one / (safmin * one.gmax(acoeff.abs()).gmax(cabs1(bcoeff))));
            acoeff = if lsa {
                ascale * (scale * sbeta)
            } else {
                scale * acoeff
            };
            bcoeff = if lsb {
                cr(bscale) * (cr(scale) * salpha)
            } else {
                cr(scale) * bcoeff
            };
        }
        (acoeff, bcoeff)
    };
    // ZGEMV('N', rows, cols, CONE, A(1,c0), lda, x, 1, CZERO, y, 1) on windows of one slice
    let zgemv = |a: &[C<R>], ld: usize, c0: i32, cols: i32, x: &[C<R>], y: &mut [C<R>]| {
        for r in 0..nu {
            y[r] = czero;
        }
        for jc in 0..cols as usize {
            let temp = cone * x[jc];
            for r in 0..nu {
                y[r] = y[r] + temp * a[r + (c0 as usize - 1 + jc) * ld];
            }
        }
    };
    if compl {
        let mut ieig = 0i32;
        for je in 1..=n {
            let ilcomp = if ilall { true } else { sel(je) };
            if !ilcomp {
                continue;
            }
            ieig += 1;
            if cabs1(sd[is(je, je)]) <= safmin && pd[ip(je, je)].re.abs() <= safmin {
                for jr in 1..=n {
                    vld[ivl(jr, ieig)] = czero;
                }
                vld[ivl(ieig, ieig)] = cone;
                continue;
            }
            let (acoeff, bcoeff) = coeffs(sd[is(je, je)], pd[ip(je, je)]);
            let acoefa = acoeff.abs();
            let bcoefa = cabs1(bcoeff);
            let mut xmax = one;
            for jr in 1..=n {
                w[wi(jr)] = czero;
            }
            w[wi(je)] = cone;
            let dmin = (ulp * acoefa * anorm).max(ulp * bcoefa * bnorm).max(safmin);
            for j in je + 1..=n {
                let mut temp = one / xmax;
                if acoefa * rw[wi(j)] + bcoefa * rw[wi(nn + j)] > bignum * temp {
                    for jr in je..=j - 1 {
                        w[wi(jr)] = cr(temp) * w[wi(jr)];
                    }
                    xmax = one;
                }
                let mut suma = czero;
                let mut sumb = czero;
                for jr in je..=j - 1 {
                    suma = suma + sd[is(jr, j)].conjugate() * w[wi(jr)];
                    sumb = sumb + pd[ip(jr, j)].conjugate() * w[wi(jr)];
                }
                let mut sum = cr(acoeff) * suma - bcoeff.conjugate() * sumb;
                let mut d = (cr(acoeff) * sd[is(j, j)] - bcoeff * pd[ip(j, j)]).conjugate();
                if cabs1(d) <= dmin {
                    d = cr(dmin);
                }
                if cabs1(d) < one && cabs1(sum) >= bignum * cabs1(d) {
                    temp = one / cabs1(sum);
                    for jr in je..=j - 1 {
                        w[wi(jr)] = cr(temp) * w[wi(jr)];
                    }
                    xmax = temp * xmax;
                    sum = cr(temp) * sum;
                }
                w[wi(j)] = ladiv(-sum, d);
                xmax = xmax.gmax(cabs1(w[wi(j)]));
            }
            let (isrc, mut ibeg);
            if ilback {
                let x: Vec<C<R>> = (je..=n).map(|k| w[wi(k)]).collect();
                let mut y = vec![czero; nu];
                zgemv(vld, ldvl_u, je, n + 1 - je, &x, &mut y);
                for r in 0..nu {
                    w[wi(nn + 1) + r] = y[r];
                }
                isrc = 2;
                ibeg = 1;
            } else {
                isrc = 1;
                ibeg = je;
            }
            xmax = zero;
            for jr in ibeg..=n {
                xmax = xmax.gmax(cabs1(w[wi((isrc - 1) * nn + jr)]));
            }
            if xmax > safmin {
                let temp = one / xmax;
                for jr in ibeg..=n {
                    vld[ivl(jr, ieig)] = cr(temp) * w[wi((isrc - 1) * nn + jr)];
                }
            } else {
                ibeg = n + 1;
            }
            for jr in 1..ibeg {
                vld[ivl(jr, ieig)] = czero;
            }
        }
    }
    if compr {
        let mut ieig = im + 1;
        for je in (1..=n).rev() {
            let ilcomp = if ilall { true } else { sel(je) };
            if !ilcomp {
                continue;
            }
            ieig -= 1;
            if cabs1(sd[is(je, je)]) <= safmin && pd[ip(je, je)].re.abs() <= safmin {
                for jr in 1..=n {
                    vrd[ivr(jr, ieig)] = czero;
                }
                vrd[ivr(ieig, ieig)] = cone;
                continue;
            }
            let (acoeff, bcoeff) = coeffs(sd[is(je, je)], pd[ip(je, je)]);
            let acoefa = acoeff.abs();
            let bcoefa = cabs1(bcoeff);
            let mut xmax = one;
            for jr in 1..=n {
                w[wi(jr)] = czero;
            }
            w[wi(je)] = cone;
            let dmin = (ulp * acoefa * anorm).max(ulp * bcoefa * bnorm).max(safmin);
            for jr in 1..=je - 1 {
                w[wi(jr)] = cr(acoeff) * sd[is(jr, je)] - bcoeff * pd[ip(jr, je)];
            }
            w[wi(je)] = cone;
            for j in (1..=je - 1).rev() {
                let mut d = cr(acoeff) * sd[is(j, j)] - bcoeff * pd[ip(j, j)];
                if cabs1(d) <= dmin {
                    d = cr(dmin);
                }
                if cabs1(d) < one && cabs1(w[wi(j)]) >= bignum * cabs1(d) {
                    let temp = one / cabs1(w[wi(j)]);
                    for jr in 1..=je {
                        w[wi(jr)] = cr(temp) * w[wi(jr)];
                    }
                }
                w[wi(j)] = ladiv(-w[wi(j)], d);
                if j > 1 {
                    if cabs1(w[wi(j)]) > one {
                        let temp = one / cabs1(w[wi(j)]);
                        if acoefa * rw[wi(j)] + bcoefa * rw[wi(nn + j)] >= bignum * temp {
                            for jr in 1..=je {
                                w[wi(jr)] = cr(temp) * w[wi(jr)];
                            }
                        }
                    }
                    let ca = cr(acoeff) * w[wi(j)];
                    let cb = bcoeff * w[wi(j)];
                    for jr in 1..=j - 1 {
                        w[wi(jr)] = w[wi(jr)] + ca * sd[is(jr, j)] - cb * pd[ip(jr, j)];
                    }
                }
            }
            let (isrc, mut iend);
            if ilback {
                let x: Vec<C<R>> = (1..=je).map(|k| w[wi(k)]).collect();
                let mut y = vec![czero; nu];
                zgemv(vrd, ldvr_u, 1, je, &x, &mut y);
                for r in 0..nu {
                    w[wi(nn + 1) + r] = y[r];
                }
                isrc = 2;
                iend = n;
            } else {
                isrc = 1;
                iend = je;
            }
            xmax = zero;
            for jr in 1..=iend {
                xmax = xmax.gmax(cabs1(w[wi((isrc - 1) * nn + jr)]));
            }
            if xmax > safmin {
                let temp = one / xmax;
                for jr in 1..=iend {
                    vrd[ivr(jr, ieig)] = cr(temp) * w[wi((isrc - 1) * nn + jr)];
                }
            } else {
                iend = 0;
            }
            for jr in iend + 1..=n {
                vrd[ivr(jr, ieig)] = czero;
            }
        }
    }
    Ok(im)
}
