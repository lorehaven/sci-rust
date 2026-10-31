//! Computes the eigenvalues of a symmetric tridiagonal matrix by bisection.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `stebz` computes the eigenvalues of a symmetric tridiagonal matrix `T`.
//! The user may ask for all eigenvalues, all eigenvalues in the half-open
//! interval `(vl, vu]`, or the `il`-th through `iu`-th eigenvalues. It uses
//! bisection on the Sturm sequence (through [`crate::laebz`]). The forms are
//! `sstebz` and `dstebz`.
//!
//! # Arguments
//! - `range`: [`EigRange`] — all, a value interval, or an index range.
//! - `order`: [`EigOrder::Block`] or [`EigOrder::Entire`].
//! - `n`: The order of `T`.
//! - `vl`, `vu`: The interval bounds (`range = Value`).
//! - `il`, `iu`: The index bounds (`range = Index`).
//! - `abstol`: The absolute tolerance; `<= 0` selects `ulp * |T|`.
//! - `d`, `e`: The diagonal and off-diagonal of `T`.
//! - `m`: `[out]` the number of eigenvalues found.
//! - `nsplit`: `[out]` the number of diagonal blocks `T` splits into.
//! - `w`: `[out]` the eigenvalues, `w[..m]`.
//! - `iblock`: `[out]` the block each eigenvalue belongs to (negative if it
//!   did not converge).
//! - `isplit`: `[out]` the split points.
//! - `work` (4n), `iwork` (3n): Workspace.
//!
//! # Errors
//! Validates `n` (3), `vu` (5, when `vl >= vu`), `il` (6) and `iu` (7).
//!
//! # Returns
//! `Ok(0)` on success; the sum of `1` (some eigenvalue failed to converge),
//! `2` (fewer eigenvalues than requested were found) and `3`... as in the
//! reference: `Ok(1)`, `Ok(2)`, `Ok(3)`, or `Ok(4)` (internal Sturm count
//! inconsistency).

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
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    unused_assignments
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::ilaenv::ilaenv;
use crate::laebz::laebz;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::{EigOrder, EigRange};

macro_rules! stebz_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $nm:literal, $fudge:literal) => {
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
            abstol: $t,
            d: &FortranArray<$t>,
            e: &FortranArray<$t>,
            m: &mut i32,
            nsplit: &mut i32,
            w: &mut FortranArray<$t>,
            iblock: &mut FortranArray<i32>,
            isplit: &mut FortranArray<i32>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            stebz(
                range, order, n, vl, vu, il, iu, abstol, d, e, m, nsplit, w, iblock, isplit, work,
                iwork, $lamch(MachineParam::SafeMin), $lamch(MachineParam::Precision), $nm, $fudge,
            )
        }
    };
}

stebz_wrapper!(
    /// Real Single Precision implementation of stebz
    sstebz,
    f32,
    slamch,
    "SSTEBZ",
    2.3
);
stebz_wrapper!(
    /// Real Double Precision implementation of stebz
    dstebz,
    f64,
    dlamch,
    "DSTEBZ",
    2.1
);

fn stebz<R: RealScalar>(
    range: EigRange,
    order: EigOrder,
    n: i32,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    abstol: R,
    d: &FortranArray<R>,
    e: &FortranArray<R>,
    m_out: &mut i32,
    nsplit_out: &mut i32,
    w: &mut FortranArray<R>,
    iblock: &mut FortranArray<i32>,
    isplit: &mut FortranArray<i32>,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    safemn: R,
    ulp: R,
    name: &str,
    fudge: f64,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let half = one / two;
    let fudge = R::from(fudge).expect("representable");
    let relfac = two;
    let mut irange = match range {
        EigRange::All => 1,
        EigRange::Value => 2,
        EigRange::Index => 3,
    };
    let iorder = if order == EigOrder::Block { 2 } else { 1 };
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if irange == 2 {
        if vl >= vu {
            return Err(LapackError::invalid_argument(5, "VL must be less than VU"));
        }
    } else if irange == 3 && (il < 1 || il > 1.max(n)) {
        return Err(LapackError::invalid_argument(
            6,
            "IL must be in 1..=max(1, N)",
        ));
    } else if irange == 3 && (iu < n.min(il) || iu > n) {
        return Err(LapackError::invalid_argument(
            7,
            "IU must be in min(N, IL)..=N",
        ));
    }
    let mut ncnvrg = false;
    let mut toofew = false;
    *m_out = 0;
    if n == 0 {
        return Ok(0);
    }
    if irange == 3 && il == 1 && iu == n {
        irange = 1;
    }
    let nu = n as usize;
    let rtoli = ulp * relfac;
    let mut nb = ilaenv(1, name, " ", n, -1, -1, -1);
    if nb <= 1 {
        nb = 0;
    }
    let d = d.get_data();
    let e = e.get_data();
    let wv = w.get_data_mut();
    let ib_all = iblock.get_data_mut();
    let isp = isplit.get_data_mut();
    let wk = work.get_data_mut();
    let iw = iwork.get_data_mut();

    if nu == 1 {
        *nsplit_out = 1;
        isp[0] = 1;
        if irange == 2 && (vl >= d[0] || vu < d[0]) {
            *m_out = 0;
        } else {
            wv[0] = d[0];
            ib_all[0] = 1;
            *m_out = 1;
        }
        return Ok(0);
    }

    // Simplifications: initialize NSPLIT/PIVMIN and split T into blocks.
    let mut nsplit = 1usize;
    wk[nu - 1] = zero;
    let mut pivmin = one;
    for j in 2..=nu {
        let tmp1 = e[j - 2] * e[j - 2];
        // Kahan's relative criterion as in xLARRA, with no absolute floor; the
        // threshold is a product of scaled factors so it cannot overflow first.
        let tmp2 = (d[j - 1].abs() * ulp) * (d[j - 2].abs() * ulp);
        if tmp1 < tmp2 || tmp1 == zero {
            isp[nsplit - 1] = (j - 1) as i32;
            nsplit += 1;
            wk[j - 2] = zero;
        } else {
            wk[j - 2] = tmp1;
            pivmin = pivmin.max(tmp1);
        }
    }
    isp[nsplit - 1] = n;
    pivmin = pivmin * safemn;

    let (mut wl, mut wu, mut wlu, mut wul) = (zero, zero, zero, zero);
    let (mut nwl, mut nwu);
    let mut atoli;
    let tnorm;
    let nf = R::from(n).expect("fits");
    if irange == 3 {
        // RANGE='I': Compute an interval containing eigenvalues IL through IU.
        let mut gu = d[0];
        let mut gl = d[0];
        let mut tmp1 = zero;
        for j in 1..nu {
            let tmp2 = wk[j - 1].sqrt();
            gu = gu.max(d[j - 1] + tmp1 + tmp2);
            gl = gl.min(d[j - 1] - tmp1 - tmp2);
            tmp1 = tmp2;
        }
        gu = gu.max(d[nu - 1] + tmp1);
        gl = gl.min(d[nu - 1] - tmp1);
        tnorm = gl.abs().gmax(gu.abs());
        gl = gl - fudge * tnorm * ulp * nf - fudge * two * pivmin;
        gu = gu + fudge * tnorm * ulp * nf + fudge * pivmin;
        let itmax = ((((tnorm + pivmin).ln() - pivmin.ln()) / two.ln())
            .to_i32()
            .unwrap_or(0))
            + 2;
        atoli = if abstol <= zero { ulp * tnorm } else { abstol };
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
        {
            // DLAEBZ(3, ITMAX, N, 2, 2, NB, ATOLI, RTOLI, PIVMIN, D, E, WORK,
            //        IWORK(5), WORK(N+1), WORK(N+5), IOUT, IWORK, W, IBLOCK, IINFO)
            let (e2, rest) = wk.split_at_mut(nu);
            let (ab, c) = rest.split_at_mut(4);
            let (nab, nval) = iw.split_at_mut(4);
            laebz(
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
                ib_all,
            );
        }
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
        if nwl < 0 || nwl >= n || nwu < 1 || nwu > n {
            return Ok(4);
        }
    } else {
        // RANGE='A' or 'V' -- Set ATOLI
        let mut tn = (d[0].abs() + e[0].abs()).max(d[nu - 1].abs() + e[nu - 2].abs());
        for j in 2..nu {
            tn = tn.max(d[j - 1].abs() + e[j - 2].abs() + e[j - 1].abs());
        }
        tnorm = tn;
        atoli = if abstol <= zero { ulp * tnorm } else { abstol };
        if irange == 2 {
            wl = vl;
            wu = vu;
        } else {
            wl = zero;
            wu = zero;
        }
    }
    let _ = tnorm;

    // Find Eigenvalues -- Loop Over blocks and recompute NWL and NWU.
    // NWL accumulates the number of eigenvalues .le. WL, NWU the number .le. WU
    let mut m = 0usize;
    let mut iend = 0usize;
    nwl = 0;
    nwu = 0;
    for jb in 1..=nsplit {
        let ioff = iend;
        let ibegin = ioff + 1;
        iend = isp[jb - 1] as usize;
        let inn = iend - ioff;
        if inn == 1 {
            // Special Case -- IN=1
            let dd = d[ibegin - 1];
            if irange == 1 || wl >= dd - pivmin {
                nwl += 1;
            }
            if irange == 1 || wu >= dd - pivmin {
                nwu += 1;
            }
            if irange == 1 || (wl < dd - pivmin && wu >= dd - pivmin) {
                m += 1;
                wv[m - 1] = dd;
                ib_all[m - 1] = jb as i32;
            }
        } else {
            // General Case -- IN > 1: Compute Gershgorin interval for the block.
            let mut gu = d[ibegin - 1];
            let mut gl = d[ibegin - 1];
            let mut tmp1 = zero;
            for j in ibegin..iend {
                let tmp2 = e[j - 1].abs();
                gu = gu.max(d[j - 1] + tmp1 + tmp2);
                gl = gl.min(d[j - 1] - tmp1 - tmp2);
                tmp1 = tmp2;
            }
            gu = gu.max(d[iend - 1] + tmp1);
            gl = gl.min(d[iend - 1] - tmp1);
            let bnorm = gl.abs().gmax(gu.abs());
            let inf = R::from(inn as i32).expect("fits");
            gl = gl - fudge * bnorm * ulp * inf - fudge * pivmin;
            gu = gu + fudge * bnorm * ulp * inf + fudge * pivmin;
            // Compute ATOLI for the current submatrix
            atoli = if abstol <= zero {
                ulp * gl.abs().gmax(gu.abs())
            } else {
                abstol
            };
            if irange > 1 {
                if gu <= wl {
                    // Block is entirely below the interval.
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
            // Set up initial interval
            wk[nu] = gl;
            wk[nu + inn] = gu;
            let mut idumma = [0i32; 1];
            let mut im;
            {
                // DLAEBZ(1, 0, IN, IN, 1, NB, ATOLI, RTOLI, PIVMIN, D(IBEGIN),
                //        E(IBEGIN), WORK(IBEGIN), IDUMMA, WORK(N+1), WORK(N+2*IN+1),
                //        IM, IWORK, W(M+1), IBLOCK(M+1), IINFO)
                let (e2_part, rest) = wk.split_at_mut(nu);
                let (ab, c) = rest.split_at_mut(2 * inn);
                let (mo, _) = laebz(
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
                    &e2_part[ibegin - 1..],
                    &mut idumma,
                    ab,
                    &mut c[..inn],
                    &mut iw[..2 * inn],
                    &mut wv[m..],
                    &mut ib_all[m..],
                );
                im = mo.unwrap_or(0);
            }
            nwl += iw[0];
            nwu += iw[inn];
            let iwoff = m as i32 - iw[0];
            // Compute Eigenvalues
            let itmax = ((((gu - gl + pivmin).ln() - pivmin.ln()) / two.ln())
                .to_i32()
                .unwrap_or(0))
                + 2;
            let (iout, iinfo);
            {
                let (e2_part, rest) = wk.split_at_mut(nu);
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
                    &e2_part[ibegin - 1..],
                    &mut idumma,
                    ab,
                    &mut c[..inn],
                    &mut iw[..2 * inn],
                    &mut wv[m..],
                    &mut ib_all[m..],
                );
                iout = mo.unwrap_or(0);
                iinfo = inf2;
            }
            // Copy Eigenvalues Into W and IBLOCK. Use -JB for block number
            // for unconverged eigenvalues.
            for j in 1..=iout as usize {
                let tmp1 = half * (wk[j - 1 + nu] + wk[j + inn - 1 + nu]);
                let ib = if j as i32 > iout - iinfo {
                    ncnvrg = true;
                    -(jb as i32)
                } else {
                    jb as i32
                };
                let lo = iw[j - 1] + 1 + iwoff;
                let hi = iw[j + inn - 1] + iwoff;
                for je in lo..=hi {
                    wv[je as usize - 1] = tmp1;
                    ib_all[je as usize - 1] = ib;
                }
            }
            m += im as usize;
            let _ = &mut im;
        }
    }

    // If RANGE='I', then (WL,WU) contains eigenvalues NWL+1,...,NWU
    // If NWL+1 < IL or NWU > IU, discard extra eigenvalues.
    if irange == 3 {
        let mut im = 0usize;
        let mut idiscl = il - 1 - nwl;
        let mut idiscu = nwu - iu;
        if idiscl > 0 || idiscu > 0 {
            for je in 1..=m {
                if wv[je - 1] <= wlu && idiscl > 0 {
                    idiscl -= 1;
                } else if wv[je - 1] >= wul && idiscu > 0 {
                    idiscu -= 1;
                } else {
                    im += 1;
                    wv[im - 1] = wv[je - 1];
                    ib_all[im - 1] = ib_all[je - 1];
                }
            }
            m = im;
        }
        if idiscl > 0 || idiscu > 0 {
            // Code to deal with effects of bad arithmetic: some eigenvalues
            // are missing; remove the extremes.
            if idiscl > 0 {
                let mut wkill = wu;
                for _ in 1..=idiscl {
                    let mut iwq = 0usize;
                    for je in 1..=m {
                        if ib_all[je - 1] != 0 && (wv[je - 1] < wkill || iwq == 0) {
                            iwq = je;
                            wkill = wv[je - 1];
                        }
                    }
                    if iwq != 0 {
                        ib_all[iwq - 1] = 0;
                    }
                }
            }
            if idiscu > 0 {
                let mut wkill = wl;
                for _ in 1..=idiscu {
                    let mut iwq = 0usize;
                    for je in 1..=m {
                        if ib_all[je - 1] != 0 && (wv[je - 1] > wkill || iwq == 0) {
                            iwq = je;
                            wkill = wv[je - 1];
                        }
                    }
                    if iwq != 0 {
                        ib_all[iwq - 1] = 0;
                    }
                }
            }
            let mut im = 0usize;
            for je in 1..=m {
                if ib_all[je - 1] != 0 {
                    im += 1;
                    wv[im - 1] = wv[je - 1];
                    ib_all[im - 1] = ib_all[je - 1];
                }
            }
            m = im;
        }
        if idiscl < 0 || idiscu < 0 {
            toofew = true;
        }
    }

    // If ORDER='B', do nothing -- the eigenvalues are already sorted by
    // block. If ORDER='E', sort the eigenvalues from smallest to largest.
    if iorder == 1 && nsplit > 1 {
        for je in 1..m {
            let mut ie = 0usize;
            let mut tmp1 = wv[je - 1];
            for j in (je + 1)..=m {
                if wv[j - 1] < tmp1 {
                    ie = j;
                    tmp1 = wv[j - 1];
                }
            }
            if ie != 0 {
                let itmp1 = ib_all[ie - 1];
                wv[ie - 1] = wv[je - 1];
                ib_all[ie - 1] = ib_all[je - 1];
                wv[je - 1] = tmp1;
                ib_all[je - 1] = itmp1;
            }
        }
    }
    *m_out = m as i32;
    *nsplit_out = nsplit as i32;
    let mut info = 0;
    if ncnvrg {
        info += 1;
    }
    if toofew {
        info += 2;
    }
    Ok(info)
}
