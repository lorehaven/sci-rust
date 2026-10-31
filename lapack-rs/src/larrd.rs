//! MRRR eigenvalue bisection: `larrd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larrd` computes the eigenvalues of a symmetric tridiagonal matrix `T` to
//! suitable accuracy by bisection, using Gerschgorin bounds `gers` and the
//! block structure given by `nsplit`/`isplit`. Called from `stemr`.
//!
//! # Arguments
//! See the reference documentation. `work` has `4*n` and `iwork` `3*n`
//! elements.
//!
//! # Errors
//! No arguments are rejected with an error (as in the reference, `info` is
//! set instead).
//!
//! # Returns
//! `info`: `0` on success; `1`/`2`/`3` if some intervals did not converge /
//! too few eigenvalues were found / both; `-k` for an invalid argument `k`;
//! `4` if the index interval could not be located; otherwise the `info` of
//! `laebz`.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    unused_assignments
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::Result;
use crate::ilaenv::ilaenv;
use crate::laebz::laebz;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::{EigOrder, EigRange};

macro_rules! larrd_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $nm:literal) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            range: EigRange,
            order: EigOrder,
            n: i32,
            vl: $t,
            vu: $t,
            il: i32,
            iu: i32,
            gers: &FortranArray<$t>,
            reltol: $t,
            d: &FortranArray<$t>,
            e2: &FortranArray<$t>,
            pivmin: $t,
            nsplit: i32,
            isplit: &FortranArray<i32>,
            m: &mut i32,
            w: &mut FortranArray<$t>,
            werr: &mut FortranArray<$t>,
            wl: &mut $t,
            wu: &mut $t,
            iblock: &mut FortranArray<i32>,
            indexw: &mut FortranArray<i32>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            Ok(larrd(
                range, order, n, vl, vu, il, iu, gers, reltol, d, e2, pivmin, nsplit, isplit, m,
                w, werr, wl, wu, iblock, indexw, work, iwork,
                $lamch(MachineParam::Precision), $lamch(MachineParam::UnderflowThreshold), $nm,
            ))
        }
    };
}

larrd_wrapper!(
    /// Real Single Precision implementation of larrd
    slarrd,
    f32,
    slamch,
    "SSTEBZ"
);
larrd_wrapper!(
    /// Real Double Precision implementation of larrd
    dlarrd,
    f64,
    dlamch,
    "DSTEBZ"
);

pub(crate) fn larrd<R: RealScalar>(
    range: EigRange,
    order: EigOrder,
    n: i32,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    gers: &FortranArray<R>,
    reltol: R,
    d: &FortranArray<R>,
    e2: &FortranArray<R>,
    pivmin: R,
    nsplit: i32,
    isplit: &FortranArray<i32>,
    m_out: &mut i32,
    w: &mut FortranArray<R>,
    werr: &mut FortranArray<R>,
    wl_out: &mut R,
    wu_out: &mut R,
    iblock: &mut FortranArray<i32>,
    indexw: &mut FortranArray<i32>,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    eps: R,
    uflow: R,
    name: &str,
) -> i32 {
    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let half = one / two;
    let fudge = two;
    const ALLRNG: i32 = 1;
    const VALRNG: i32 = 2;
    const INDRNG: i32 = 3;
    let mut irange = match range {
        EigRange::All => ALLRNG,
        EigRange::Value => VALRNG,
        EigRange::Index => INDRNG,
    };
    *m_out = 0;
    if n <= 0 {
        return 0;
    }
    if irange == VALRNG {
        if vl >= vu {
            return -5;
        }
    } else if irange == INDRNG && (il < 1 || il > 1.max(n)) {
        return -6;
    } else if irange == INDRNG && (iu < n.min(il) || iu > n) {
        return -7;
    }
    let mut ncnvrg = false;
    let mut toofew = false;
    if irange == INDRNG && il == 1 && iu == n {
        irange = 1;
    }
    let nu = n as usize;
    let d = d.get_data();
    let e2 = e2.get_data();
    let gers = gers.get_data();
    let isp = isplit.get_data();
    let wv = w.get_data_mut();
    let wer = werr.get_data_mut();
    let ib = iblock.get_data_mut();
    let ix = indexw.get_data_mut();
    let wk = work.get_data_mut();
    let iw = iwork.get_data_mut();

    if nu == 1 {
        if irange == ALLRNG
            || (irange == VALRNG && d[0] > vl && d[0] <= vu)
            || (irange == INDRNG && il == 1 && iu == 1)
        {
            *m_out = 1;
            wv[0] = d[0];
            wer[0] = zero;
            ib[0] = 1;
            ix[0] = 1;
        }
        return 0;
    }

    let mut nb = ilaenv(1, name, " ", n, -1, -1, -1);
    if nb <= 1 {
        nb = 0;
    }
    let nf = R::from(n).expect("fits");
    let mut gl = d[0];
    let mut gu = d[0];
    for i in 1..=nu {
        gl = gl.min(gers[2 * i - 2]);
        gu = gu.max(gers[2 * i - 1]);
    }
    let tnorm = gl.abs().gmax(gu.abs());
    gl = gl - fudge * tnorm * eps * nf - fudge * two * pivmin;
    gu = gu + fudge * tnorm * eps * nf + fudge * two * pivmin;
    let rtoli = reltol;
    let atoli = fudge * two * uflow + fudge * two * pivmin;
    let (mut wl, mut wu, mut wlu, mut wul) = (zero, zero, zero, zero);
    if irange == INDRNG {
        let itmax = ((((tnorm + pivmin).ln() - pivmin.ln()) / two.ln())
            .to_i32()
            .unwrap_or(0))
            + 2;
        wk[nu] = gl;
        wk[nu + 1] = gl;
        wk[nu + 2] = gu;
        wk[nu + 3] = gu;
        wk[nu + 4] = gl;
        wk[nu + 5] = gu;
        iw[0] = -1;
        iw[1] = -1;
        iw[2] = n + 1;
        iw[3] = n + 1;
        iw[4] = il - 1;
        iw[5] = iu;
        let iinfo;
        {
            let (_, rest) = wk.split_at_mut(nu);
            let (ab, c) = rest.split_at_mut(4);
            let (nab, nval) = iw.split_at_mut(4);
            let (_, inf) = laebz(
                3,
                itmax,
                n,
                2,
                2,
                nb,
                atoli,
                rtoli,
                pivmin,
                d,
                e2,
                nval,
                ab,
                &mut c[..2],
                nab,
                wv,
                ib,
            );
            iinfo = inf;
        }
        if iinfo != 0 {
            return iinfo;
        }
        let (nwl, nwu);
        if iw[5] == iu {
            wl = wk[nu];
            wlu = wk[nu + 2];
            nwl = iw[0];
            wu = wk[nu + 3];
            wul = wk[nu + 1];
            nwu = iw[3];
        } else {
            wl = wk[nu + 1];
            wlu = wk[nu + 3];
            nwl = iw[1];
            wu = wk[nu + 2];
            wul = wk[nu];
            nwu = iw[2];
        }
        *wl_out = wl;
        *wu_out = wu;
        if nwl < 0 || nwl >= n || nwu < 1 || nwu > n {
            return 4;
        }
    } else if irange == VALRNG {
        wl = vl;
        wu = vu;
    } else if irange == ALLRNG {
        wl = gl;
        wu = gu;
    }
    *wl_out = wl;
    *wu_out = wu;

    let mut m = 0usize;
    let mut iend = 0usize;
    let mut nwl = 0i32;
    let mut nwu = 0i32;
    for jblk in 1..=nsplit as usize {
        let ioff = iend;
        let ibegin = ioff + 1;
        iend = isp[jblk - 1] as usize;
        let inn = iend - ioff;
        if inn == 1 {
            if wl >= d[ibegin - 1] - pivmin {
                nwl += 1;
            }
            if wu >= d[ibegin - 1] - pivmin {
                nwu += 1;
            }
            if irange == ALLRNG || (wl < d[ibegin - 1] - pivmin && wu >= d[ibegin - 1] - pivmin) {
                m += 1;
                wv[m - 1] = d[ibegin - 1];
                wer[m - 1] = zero;
                ib[m - 1] = jblk as i32;
                ix[m - 1] = 1;
            }
        } else {
            gu = d[ibegin - 1];
            gl = d[ibegin - 1];
            let inf = R::from(inn).expect("fits");
            for j in ibegin..=iend {
                gl = gl.min(gers[2 * j - 2]);
                gu = gu.max(gers[2 * j - 1]);
            }
            gl = gl - fudge * tnorm * eps * inf - fudge * pivmin;
            gu = gu + fudge * tnorm * eps * inf + fudge * pivmin;
            if irange > 1 {
                if gu < wl {
                    nwl += inn as i32;
                    nwu += inn as i32;
                    continue;
                }
                gl = gl.max(wl);
                gu = gu.min(wu);
                if gl >= gu {
                    continue;
                }
            }
            wk[nu] = gl;
            wk[nu + inn] = gu;
            let mut idumma = [0i32; 1];
            let im;
            {
                let (_, rest) = wk.split_at_mut(nu);
                let (ab, c) = rest.split_at_mut(2 * inn);
                let (mo, inf1) = laebz(
                    1,
                    0,
                    inn as i32,
                    inn as i32,
                    1,
                    nb,
                    atoli,
                    rtoli,
                    pivmin,
                    &d[ibegin - 1..],
                    &e2[ibegin - 1..],
                    &mut idumma,
                    ab,
                    &mut c[..inn],
                    &mut iw[..2 * inn],
                    &mut wv[m..],
                    &mut ib[m..],
                );
                if inf1 != 0 {
                    return inf1;
                }
                im = mo.unwrap_or(0);
            }
            nwl += iw[0];
            nwu += iw[inn];
            let iwoff = m as i32 - iw[0];
            let itmax = ((((gu - gl + pivmin).ln() - pivmin.ln()) / two.ln())
                .to_i32()
                .unwrap_or(0))
                + 2;
            let (iout, iinfo);
            {
                let (_, rest) = wk.split_at_mut(nu);
                let (ab, c) = rest.split_at_mut(2 * inn);
                let (mo, inf2) = laebz(
                    2,
                    itmax,
                    inn as i32,
                    inn as i32,
                    1,
                    nb,
                    atoli,
                    rtoli,
                    pivmin,
                    &d[ibegin - 1..],
                    &e2[ibegin - 1..],
                    &mut idumma,
                    ab,
                    &mut c[..inn],
                    &mut iw[..2 * inn],
                    &mut wv[m..],
                    &mut ib[m..],
                );
                iout = mo.unwrap_or(0);
                iinfo = inf2;
            }
            if iinfo != 0 {
                return iinfo;
            }
            for j in 1..=iout as usize {
                let tmp1 = half * (wk[j + nu - 1] + wk[j + inn + nu - 1]);
                let tmp2 = half * (wk[j + nu - 1] - wk[j + inn + nu - 1]).abs();
                let ibv;
                if (j as i32) > iout - iinfo {
                    ncnvrg = true;
                    ibv = -(jblk as i32);
                } else {
                    ibv = jblk as i32;
                }
                let lo = iw[j - 1] + 1 + iwoff;
                let hi = iw[j + inn - 1] + iwoff;
                for je in lo..=hi {
                    let jeu = je as usize;
                    wv[jeu - 1] = tmp1;
                    wer[jeu - 1] = tmp2;
                    ix[jeu - 1] = je - iwoff;
                    ib[jeu - 1] = ibv;
                }
            }
            m = (m as i32 + im) as usize;
        }
    }

    if irange == INDRNG {
        let mut idiscl = il - 1 - nwl;
        let mut idiscu = nwu - iu;
        if idiscl > 0 {
            let mut im = 0usize;
            for je in 1..=m {
                if wv[je - 1] <= wlu && idiscl > 0 {
                    idiscl -= 1;
                } else {
                    im += 1;
                    wv[im - 1] = wv[je - 1];
                    wer[im - 1] = wer[je - 1];
                    ix[im - 1] = ix[je - 1];
                    ib[im - 1] = ib[je - 1];
                }
            }
            m = im;
        }
        if idiscu > 0 {
            let mut im = m + 1;
            for je in (1..=m).rev() {
                if wv[je - 1] >= wul && idiscu > 0 {
                    idiscu -= 1;
                } else {
                    im -= 1;
                    wv[im - 1] = wv[je - 1];
                    wer[im - 1] = wer[je - 1];
                    ix[im - 1] = ix[je - 1];
                    ib[im - 1] = ib[je - 1];
                }
            }
            let mut jee = 0usize;
            for je in im..=m {
                jee += 1;
                wv[jee - 1] = wv[je - 1];
                wer[jee - 1] = wer[je - 1];
                ix[jee - 1] = ix[je - 1];
                ib[jee - 1] = ib[je - 1];
            }
            m = m + 1 - im;
        }
        if idiscl > 0 || idiscu > 0 {
            if idiscl > 0 {
                let mut wkill = wu;
                for _ in 1..=idiscl {
                    let mut iwv = 0usize;
                    for je in 1..=m {
                        if ib[je - 1] != 0 && (wv[je - 1] < wkill || iwv == 0) {
                            iwv = je;
                            wkill = wv[je - 1];
                        }
                    }
                    ib[iwv - 1] = 0;
                }
            }
            if idiscu > 0 {
                let mut wkill = wl;
                for _ in 1..=idiscu {
                    let mut iwv = 0usize;
                    for je in 1..=m {
                        if ib[je - 1] != 0 && (wv[je - 1] >= wkill || iwv == 0) {
                            iwv = je;
                            wkill = wv[je - 1];
                        }
                    }
                    ib[iwv - 1] = 0;
                }
            }
            let mut im = 0usize;
            for je in 1..=m {
                if ib[je - 1] != 0 {
                    im += 1;
                    wv[im - 1] = wv[je - 1];
                    wer[im - 1] = wer[je - 1];
                    ix[im - 1] = ix[je - 1];
                    ib[im - 1] = ib[je - 1];
                }
            }
            m = im;
        }
        if idiscl < 0 || idiscu < 0 {
            toofew = true;
        }
    }
    if (irange == ALLRNG && m as i32 != n) || (irange == INDRNG && m as i32 != iu - il + 1) {
        toofew = true;
    }
    if order == EigOrder::Entire && nsplit > 1 {
        for je in 1..m {
            let mut ie = 0usize;
            let mut tmp1 = wv[je - 1];
            for j in je + 1..=m {
                if wv[j - 1] < tmp1 {
                    ie = j;
                    tmp1 = wv[j - 1];
                }
            }
            if ie != 0 {
                let tmp2 = wer[ie - 1];
                let itmp1 = ib[ie - 1];
                let itmp2 = ix[ie - 1];
                wv[ie - 1] = wv[je - 1];
                wer[ie - 1] = wer[je - 1];
                ib[ie - 1] = ib[je - 1];
                ix[ie - 1] = ix[je - 1];
                wv[je - 1] = tmp1;
                wer[je - 1] = tmp2;
                ib[je - 1] = itmp1;
                ix[je - 1] = itmp2;
            }
        }
    }
    *m_out = m as i32;
    *wl_out = wl;
    *wu_out = wu;
    let mut info = 0;
    if ncnvrg {
        info += 1;
    }
    if toofew {
        info += 2;
    }
    info
}
