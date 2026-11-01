//! MRRR building blocks: `larra`..`larrr` and `lar1v`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! - `larra`: splits a symmetric tridiagonal matrix at negligible off-diagonals.
//! - `larrb`, `larrj`: bisection refinement of eigenvalue intervals for a
//!   representation `L·D·Lᵀ` (`larrb`) or the tridiagonal `T` (`larrj`).
//! - `larrc`: counts the eigenvalues in `(vl, vu]` of `T` or `L·D·Lᵀ`.
//! - `larrk`: one eigenvalue of `T` to high relative accuracy.
//! - `larrr`: tests whether `T` warrants high relative accuracy.
//! - `larrf`: finds a new shifted `L·D·Lᵀ` representation for a cluster.
//! - `lar1v`: computes a scaled eigenvector from a twisted factorization.
//!
//! All array arguments are 1-based `FortranArray`s, as in the reference.
//!
//! # Errors
//! These routines validate no arguments (as in the reference); the returned
//! `info` is `0` on success.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::cognitive_complexity,
    clippy::needless_late_init,
    clippy::useless_let_if_seq,
    clippy::collapsible_if,
    clippy::collapsible_else_if,
    clippy::manual_swap,
    clippy::branches_sharing_code,
    clippy::assign_op_pattern,
    clippy::items_after_statements,
    clippy::int_plus_one,
    clippy::cast_precision_loss,
    unused_assignments
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::lamch::{MachineParam, dlamch, slamch};
use crate::laneg::{dlaneg, slaneg};

macro_rules! larr_real {
    ($t:ty, $lam:ident, $laneg:ident, $larra:ident, $larrb:ident, $larrc:ident, $larrj:ident, $larrk:ident,
     $larrr:ident, $larrf:ident, $epsfac:expr) => {
        /// Splits `T` into blocks at negligible off-diagonal entries; returns `(info)`.
        pub fn $larra(
            n: i32,
            d: &FortranArray<$t>,
            e: &mut FortranArray<$t>,
            e2: &mut FortranArray<$t>,
            spltol: $t,
            tnrm: $t,
            nsplit: &mut i32,
            isplit: &mut FortranArray<i32>,
        ) -> i32 {
            let zero = 0.0 as $t;
            *nsplit = 1;
            if n <= 0 {
                return 0;
            }
            if spltol < zero {
                let tmp1 = spltol.abs() * tnrm;
                for i in 1..n {
                    let eabs = e[i].abs();
                    if eabs <= tmp1 {
                        e[i] = zero;
                        e2[i] = zero;
                        isplit[*nsplit] = i;
                        *nsplit += 1;
                    }
                }
            } else {
                for i in 1..n {
                    let eabs = e[i].abs();
                    if eabs <= spltol * d[i].abs().sqrt() * d[i + 1].abs().sqrt() {
                        e[i] = zero;
                        e2[i] = zero;
                        isplit[*nsplit] = i;
                        *nsplit += 1;
                    }
                }
            }
            isplit[*nsplit] = n;
            0
        }

        /// Counts the eigenvalues of `T` (`jobt = 'T'`) or `L·D·Lᵀ` in `(vl, vu]`; returns `info`.
        pub fn $larrc(
            jobt: char,
            n: i32,
            vl: $t,
            vu: $t,
            d: &FortranArray<$t>,
            e: &FortranArray<$t>,
            pivmin: $t,
            eigcnt: &mut i32,
            lcnt: &mut i32,
            rcnt: &mut i32,
        ) -> i32 {
            let _ = pivmin;
            let zero = 0.0 as $t;
            *lcnt = 0;
            *rcnt = 0;
            *eigcnt = 0;
            if n <= 0 {
                return 0;
            }
            if jobt.eq_ignore_ascii_case(&'T') {
                let mut lpivot = d[1_i32] - vl;
                let mut rpivot = d[1_i32] - vu;
                if lpivot <= zero {
                    *lcnt += 1;
                }
                if rpivot <= zero {
                    *rcnt += 1;
                }
                for i in 1..n {
                    let tmp = e[i] * e[i];
                    lpivot = (d[i + 1] - vl) - tmp / lpivot;
                    rpivot = (d[i + 1] - vu) - tmp / rpivot;
                    if lpivot <= zero {
                        *lcnt += 1;
                    }
                    if rpivot <= zero {
                        *rcnt += 1;
                    }
                }
            } else {
                let mut sl = -vl;
                let mut su = -vu;
                for i in 1..n {
                    let lpivot = d[i] + sl;
                    let rpivot = d[i] + su;
                    if lpivot <= zero {
                        *lcnt += 1;
                    }
                    if rpivot <= zero {
                        *rcnt += 1;
                    }
                    let tmp = e[i] * d[i] * e[i];
                    let mut tmp2 = tmp / lpivot;
                    if tmp2 == zero {
                        sl = tmp - vl;
                    } else {
                        sl = sl * tmp2 - vl;
                    }
                    tmp2 = tmp / rpivot;
                    if tmp2 == zero {
                        su = tmp - vu;
                    } else {
                        su = su * tmp2 - vu;
                    }
                }
                let lpivot = d[n] + sl;
                let rpivot = d[n] + su;
                if lpivot <= zero {
                    *lcnt += 1;
                }
                if rpivot <= zero {
                    *rcnt += 1;
                }
            }
            *eigcnt = *rcnt - *lcnt;
            0
        }

        /// Computes one eigenvalue of `T` by bisection; returns `info`.
        pub fn $larrk(
            n: i32,
            iw: i32,
            gl: $t,
            gu: $t,
            d: &FortranArray<$t>,
            e2: &FortranArray<$t>,
            pivmin: $t,
            reltol: $t,
            w: &mut $t,
            werr: &mut $t,
        ) -> i32 {
            let (half, two, zero) = (0.5 as $t, 2.0 as $t, 0.0 as $t);
            let fudge = two;
            if n <= 0 {
                return 0;
            }
            let eps = $lam(MachineParam::Precision);
            let tnorm = gl.abs().gmax(gu.abs());
            let rtoli = reltol;
            let atoli = fudge * two * pivmin;
            let itmax = (((tnorm + pivmin).ln() - pivmin.ln()) / two.ln()) as i32 + 2;
            let mut info = -1;
            let mut left = gl - fudge * tnorm * eps * (n as $t) - fudge * two * pivmin;
            let mut right = gu + fudge * tnorm * eps * (n as $t) + fudge * two * pivmin;
            let mut it = 0;
            loop {
                let mut tmp1 = (right - left).abs();
                let tmp2 = right.abs().gmax(left.abs());
                if tmp1 < atoli.max(pivmin).max(rtoli * tmp2) {
                    info = 0;
                    break;
                }
                if it > itmax {
                    break;
                }
                it += 1;
                let mid = half * (left + right);
                let mut negcnt = 0;
                tmp1 = d[1_i32] - mid;
                if tmp1.abs() < pivmin {
                    tmp1 = -pivmin;
                }
                if tmp1 <= zero {
                    negcnt += 1;
                }
                for i in 2..=n {
                    tmp1 = d[i] - e2[i - 1] / tmp1 - mid;
                    if tmp1.abs() < pivmin {
                        tmp1 = -pivmin;
                    }
                    if tmp1 <= zero {
                        negcnt += 1;
                    }
                }
                if negcnt >= iw {
                    right = mid;
                } else {
                    left = mid;
                }
            }
            *w = half * (left + right);
            *werr = half * (right - left).abs();
            info
        }

        /// Tests whether `T` defines its small eigenvalues to high relative accuracy; returns `info`.
        pub fn $larrr(n: i32, d: &FortranArray<$t>, e: &FortranArray<$t>) -> i32 {
            let (zero, relcond) = (0.0 as $t, 0.999 as $t);
            if n <= 0 {
                return 0;
            }
            let safmin = $lam(MachineParam::SafeMin);
            let eps = $lam(MachineParam::Precision);
            let smlnum = safmin / eps;
            let rmin = smlnum.sqrt();
            let mut tmp = d[1_i32].abs().sqrt();
            if tmp < rmin {
                return 1;
            }
            let mut offdig = zero;
            for i in 2..=n {
                let tmp2 = d[i].abs().sqrt();
                if tmp2 < rmin {
                    return 1;
                }
                let offdig2 = e[i - 1].abs() / (tmp * tmp2);
                if offdig + offdig2 >= relcond {
                    return 1;
                }
                tmp = tmp2;
                offdig = offdig2;
            }
            0
        }

        /// Bisection refinement of eigenvalues of `L·D·Lᵀ`; returns `info`.
        pub fn $larrb(
            n: i32,
            d: &FortranArray<$t>,
            lld: &FortranArray<$t>,
            ifirst: i32,
            ilast: i32,
            rtol1: $t,
            rtol2: $t,
            offset: i32,
            w: &mut FortranArray<$t>,
            wgap: &mut FortranArray<$t>,
            werr: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
            pivmin: $t,
            spdiam: $t,
            twist: i32,
        ) -> i32 {
            let (zero, two, half) = (0.0 as $t, 2.0 as $t, 0.5 as $t);
            if n <= 0 {
                return 0;
            }
            let maxitr = (((spdiam + pivmin).ln() - pivmin.ln()) / two.ln()) as i32 + 2;
            let mnwdth = two * pivmin;
            let mut r = twist;
            if r < 1 || r > n {
                r = n;
            }
            let mut i1 = ifirst;
            let mut nint = 0;
            let mut prev = 0;
            let mut rgap = wgap[i1 - offset];
            for i in i1..=ilast {
                let k = 2 * i;
                let ii = i - offset;
                let mut left = w[ii] - werr[ii];
                let mut right = w[ii] + werr[ii];
                let lgap = rgap;
                rgap = wgap[ii];
                let gap = lgap.min(rgap);
                let mut back = werr[ii];
                let mut negcnt;
                loop {
                    negcnt = $laneg(n, d, lld, left, pivmin, r);
                    if negcnt > i - 1 {
                        left = left - back;
                        back = two * back;
                    } else {
                        break;
                    }
                }
                back = werr[ii];
                loop {
                    negcnt = $laneg(n, d, lld, right, pivmin, r);
                    if negcnt < i {
                        right = right + back;
                        back = two * back;
                    } else {
                        break;
                    }
                }
                let width = half * (left - right).abs();
                let tmp = left.abs().gmax(right.abs());
                let cvrgd = (rtol1 * gap).max(rtol2 * tmp);
                if width <= cvrgd || width <= mnwdth {
                    iwork[k - 1] = -1;
                    if i == i1 && i < ilast {
                        i1 = i + 1;
                    }
                    if prev >= i1 && i <= ilast {
                        iwork[2 * prev - 1] = i + 1;
                    }
                } else {
                    prev = i;
                    nint += 1;
                    iwork[k - 1] = i + 1;
                    iwork[k] = negcnt;
                }
                work[k - 1] = left;
                work[k] = right;
            }
            let mut iter = 0;
            loop {
                prev = i1 - 1;
                let mut i = i1;
                let olnint = nint;
                for _ip in 1..=olnint {
                    let k = 2 * i;
                    let ii = i - offset;
                    rgap = wgap[ii];
                    let mut lgap = rgap;
                    if ii > 1 {
                        lgap = wgap[ii - 1];
                    }
                    let gap = lgap.min(rgap);
                    let next = iwork[k - 1];
                    let left = work[k - 1];
                    let right = work[k];
                    let mid = half * (left + right);
                    let width = right - mid;
                    let tmp = left.abs().gmax(right.abs());
                    let cvrgd = (rtol1 * gap).max(rtol2 * tmp);
                    if width <= cvrgd || width <= mnwdth || iter == maxitr {
                        nint -= 1;
                        iwork[k - 1] = 0;
                        if i1 == i {
                            i1 = next;
                        } else if prev >= i1 {
                            iwork[2 * prev - 1] = next;
                        }
                        i = next;
                        continue;
                    }
                    prev = i;
                    let negcnt = $laneg(n, d, lld, mid, pivmin, r);
                    if negcnt <= i - 1 {
                        work[k - 1] = mid;
                    } else {
                        work[k] = mid;
                    }
                    i = next;
                }
                iter += 1;
                if !(nint > 0 && iter <= maxitr) {
                    break;
                }
            }
            for i in ifirst..=ilast {
                let k = 2 * i;
                let ii = i - offset;
                if iwork[k - 1] == 0 {
                    w[ii] = half * (work[k - 1] + work[k]);
                    werr[ii] = work[k] - w[ii];
                }
            }
            for i in (ifirst + 1)..=ilast {
                let ii = i - offset;
                wgap[ii - 1] = zero.max(w[ii] - werr[ii] - w[ii - 1] - werr[ii - 1]);
            }
            0
        }

        /// Bisection refinement of eigenvalues of `T`; returns `info`.
        pub fn $larrj(
            n: i32,
            d: &FortranArray<$t>,
            e2: &FortranArray<$t>,
            ifirst: i32,
            ilast: i32,
            rtol: $t,
            offset: i32,
            w: &mut FortranArray<$t>,
            werr: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
            pivmin: $t,
            spdiam: $t,
        ) -> i32 {
            let (zero, one, two, half) = (0.0 as $t, 1.0 as $t, 2.0 as $t, 0.5 as $t);
            if n <= 0 {
                return 0;
            }
            let maxitr = (((spdiam + pivmin).ln() - pivmin.ln()) / two.ln()) as i32 + 2;
            let mut i1 = ifirst;
            let i2 = ilast;
            let mut nint = 0;
            let mut prev = 0;
            let count = |s: $t, d: &FortranArray<$t>, e2: &FortranArray<$t>| -> i32 {
                let mut cnt = 0;
                let mut dplus = d[1_i32] - s;
                if dplus < zero {
                    cnt += 1;
                }
                for j in 2..=n {
                    dplus = d[j] - s - e2[j - 1] / dplus;
                    if dplus < zero {
                        cnt += 1;
                    }
                }
                cnt
            };
            for i in i1..=i2 {
                let k = 2 * i;
                let ii = i - offset;
                let mut left = w[ii] - werr[ii];
                let mid = w[ii];
                let mut right = w[ii] + werr[ii];
                let width = right - mid;
                let tmp = left.abs().gmax(right.abs());
                if width < rtol * tmp {
                    iwork[k - 1] = -1;
                    if i == i1 && i < i2 {
                        i1 = i + 1;
                    }
                    if prev >= i1 && i <= i2 {
                        iwork[2 * prev - 1] = i + 1;
                    }
                } else {
                    prev = i;
                    let mut fac = one;
                    loop {
                        let cnt = count(left, d, e2);
                        if cnt > i - 1 {
                            left = left - werr[ii] * fac;
                            fac = two * fac;
                        } else {
                            break;
                        }
                    }
                    fac = one;
                    let mut cnt;
                    loop {
                        cnt = count(right, d, e2);
                        if cnt < i {
                            right = right + werr[ii] * fac;
                            fac = two * fac;
                        } else {
                            break;
                        }
                    }
                    nint += 1;
                    iwork[k - 1] = i + 1;
                    iwork[k] = cnt;
                }
                work[k - 1] = left;
                work[k] = right;
            }
            let savi1 = i1;
            let mut iter = 0;
            loop {
                prev = i1 - 1;
                let mut i = i1;
                let olnint = nint;
                for _p in 1..=olnint {
                    let k = 2 * i;
                    let next = iwork[k - 1];
                    let left = work[k - 1];
                    let right = work[k];
                    let mid = half * (left + right);
                    let width = right - mid;
                    let tmp = left.abs().gmax(right.abs());
                    if width < rtol * tmp || iter == maxitr {
                        nint -= 1;
                        iwork[k - 1] = 0;
                        if i1 == i {
                            i1 = next;
                        } else if prev >= i1 {
                            iwork[2 * prev - 1] = next;
                        }
                        i = next;
                        continue;
                    }
                    prev = i;
                    let cnt = count(mid, d, e2);
                    if cnt <= i - 1 {
                        work[k - 1] = mid;
                    } else {
                        work[k] = mid;
                    }
                    i = next;
                }
                iter += 1;
                if !(nint > 0 && iter <= maxitr) {
                    break;
                }
            }
            for i in savi1..=ilast {
                let k = 2 * i;
                let ii = i - offset;
                if iwork[k - 1] == 0 {
                    w[ii] = half * (work[k - 1] + work[k]);
                    werr[ii] = work[k] - w[ii];
                }
            }
            0
        }

        /// Finds a new `L·D·Lᵀ` representation (shift `sigma`) for a cluster; returns `info`.
        pub fn $larrf(
            n: i32,
            d: &FortranArray<$t>,
            l: &FortranArray<$t>,
            ld: &FortranArray<$t>,
            clstrt: i32,
            clend: i32,
            w: &FortranArray<$t>,
            wgap: &mut FortranArray<$t>,
            werr: &FortranArray<$t>,
            spdiam: $t,
            clgapl: $t,
            clgapr: $t,
            pivmin: $t,
            sigma: &mut $t,
            dplus: &mut FortranArray<$t>,
            lplus: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> i32 {
            let (one, two, quart) = (1.0 as $t, 2.0 as $t, 0.25 as $t);
            let (maxgrowth1, maxgrowth2) = (8.0 as $t, 8.0 as $t);
            const KTRYMAX: i32 = 1;
            const SLEFT: i32 = 1;
            const SRIGHT: i32 = 2;
            if n <= 0 {
                return 0;
            }
            let fact = 2.0 as $t;
            let eps = $lam(MachineParam::Precision);
            let mut shift = 0;
            let mut forcer = false;
            let nofail = false;
            let clwdth = (w[clend] - w[clstrt]).abs() + werr[clend] + werr[clstrt];
            let avgap = clwdth / ((clend - clstrt) as $t);
            let mingap = clgapl.min(clgapr);
            let mut lsigma = w[clstrt].min(w[clend]) - werr[clstrt];
            let mut rsigma = w[clstrt].max(w[clend]) + werr[clend];
            lsigma = lsigma - lsigma.abs() * ($epsfac as $t) * eps;
            rsigma = rsigma + rsigma.abs() * ($epsfac as $t) * eps;
            let ldmax = quart * mingap + two * pivmin;
            let rdmax = quart * mingap + two * pivmin;
            let mut ldelta = avgap.max(wgap[clstrt]) / fact;
            let mut rdelta = avgap.max(wgap[clend - 1]) / fact;
            let s0 = $lam(MachineParam::SafeMin);
            let mut smlgrowth = one / s0;
            let fail = ((n - 1) as $t) * mingap / (spdiam * eps);
            let fail2 = ((n - 1) as $t) * mingap / (spdiam * eps.sqrt());
            let mut bestshift = lsigma;
            let mut ktry = 0;
            let growthbound = maxgrowth1 * spdiam;
            let mut indx = 0;
            'retry: loop {
                let mut sawnan1 = false;
                let mut sawnan2 = false;
                ldelta = ldmax.gmin(ldelta);
                rdelta = rdmax.gmin(rdelta);
                let mut s = -lsigma;
                dplus[1_i32] = d[1_i32] + s;
                if dplus[1_i32].abs() < pivmin {
                    dplus[1_i32] = -pivmin;
                    sawnan1 = true;
                }
                let mut max1 = dplus[1_i32].abs();
                for i in 1..n {
                    lplus[i] = ld[i] / dplus[i];
                    s = s * lplus[i] * l[i] - lsigma;
                    dplus[i + 1] = d[i + 1] + s;
                    if dplus[i + 1].abs() < pivmin {
                        dplus[i + 1] = -pivmin;
                        sawnan1 = true;
                    }
                    max1 = max1.max(dplus[i + 1].abs());
                }
                sawnan1 = sawnan1 || max1.is_nan();
                if forcer || (max1 <= growthbound && !sawnan1) {
                    *sigma = lsigma;
                    shift = SLEFT;
                    break 'retry;
                }
                s = -rsigma;
                work[1_i32] = d[1_i32] + s;
                if work[1_i32].abs() < pivmin {
                    work[1_i32] = -pivmin;
                    sawnan2 = true;
                }
                let mut max2 = work[1_i32].abs();
                for i in 1..n {
                    work[n + i] = ld[i] / work[i];
                    s = s * work[n + i] * l[i] - rsigma;
                    work[i + 1] = d[i + 1] + s;
                    if work[i + 1].abs() < pivmin {
                        work[i + 1] = -pivmin;
                        sawnan2 = true;
                    }
                    max2 = max2.max(work[i + 1].abs());
                }
                sawnan2 = sawnan2 || max2.is_nan();
                if forcer || (max2 <= growthbound && !sawnan2) {
                    *sigma = rsigma;
                    shift = SRIGHT;
                    break 'retry;
                }
                if !(sawnan1 && sawnan2) {
                    if !sawnan1 {
                        indx = 1;
                        if max1 <= smlgrowth {
                            smlgrowth = max1;
                            bestshift = lsigma;
                        }
                    }
                    if !sawnan2 {
                        if sawnan1 || max2 <= max1 {
                            indx = 2;
                        }
                        if max2 <= smlgrowth {
                            smlgrowth = max2;
                            bestshift = rsigma;
                        }
                    }
                    let dorrr1 = clwdth < mingap / (128.0 as $t)
                        && max1.min(max2) < fail2
                        && !sawnan1
                        && !sawnan2;
                    if dorrr1 {
                        if indx == 1 {
                            let mut tmp = dplus[n].abs();
                            let mut znm2 = one;
                            let mut prod = one;
                            let mut oldp = one;
                            let mut i = n - 1;
                            while i >= 1 {
                                if prod <= eps {
                                    prod = ((dplus[i + 1] * work[n + i + 1])
                                        / (dplus[i] * work[n + i]))
                                        * oldp;
                                } else {
                                    prod = prod * work[n + i].abs();
                                }
                                oldp = prod;
                                znm2 = znm2 + prod * prod;
                                tmp = tmp.gmax((dplus[i] * prod).abs());
                                i -= 1;
                            }
                            let rrr1 = tmp / (spdiam * znm2.sqrt());
                            if rrr1 <= maxgrowth2 {
                                *sigma = lsigma;
                                shift = SLEFT;
                                break 'retry;
                            }
                        } else if indx == 2 {
                            let mut tmp = work[n].abs();
                            let mut znm2 = one;
                            let mut prod = one;
                            let mut oldp = one;
                            let mut i = n - 1;
                            while i >= 1 {
                                if prod <= eps {
                                    prod = ((work[i + 1] * lplus[i + 1]) / (work[i] * lplus[i]))
                                        * oldp;
                                } else {
                                    prod = prod * lplus[i].abs();
                                }
                                oldp = prod;
                                znm2 = znm2 + prod * prod;
                                tmp = tmp.gmax((work[i] * prod).abs());
                                i -= 1;
                            }
                            let rrr2 = tmp / (spdiam * znm2.sqrt());
                            if rrr2 <= maxgrowth2 {
                                *sigma = rsigma;
                                shift = SRIGHT;
                                break 'retry;
                            }
                        }
                    }
                }
                if ktry < KTRYMAX {
                    lsigma = (lsigma - ldelta).max(lsigma - ldmax);
                    rsigma = (rsigma + rdelta).min(rsigma + rdmax);
                    ldelta = two * ldelta;
                    rdelta = two * rdelta;
                    ktry += 1;
                } else if smlgrowth < fail * spdiam || nofail {
                    lsigma = bestshift;
                    rsigma = bestshift;
                    forcer = true;
                } else {
                    return 1;
                }
            }
            if shift == SRIGHT {
                for i in 1..=n {
                    dplus[i] = work[i];
                }
                for i in 1..n {
                    lplus[i] = work[n + i];
                }
            }
            0
        }
    };
}
larr_real!(
    f32, slamch, slaneg, slarra, slarrb, slarrc, slarrj, slarrk, slarrr, slarrf, 2.0
);
larr_real!(
    f64, dlamch, dlaneg, dlarra, dlarrb, dlarrc, dlarrj, dlarrk, dlarrr, dlarrf, 4.0
);

macro_rules! lar1v_impl {
    ($(#[$doc:meta])* $name:ident, $zt:ty, $r:ty, $lam:ident, $one:expr, $ztzadd:expr) => {
        $(#[$doc])*
        ///
        /// Outputs: `negcnt`, `ztz`, `mingma`, `r` (in/out), `isuppz`, `nrminv`, `resid`, `rqcorr`.
        pub fn $name(
            n: i32, b1: i32, bn: i32, lambda: $r, d: &impl AsMat<$r>, l: &impl AsMat<$r>,
            ld: &impl AsMat<$r>, lld: &impl AsMat<$r>, pivmin: $r, gaptol: $r, z: &mut impl AsMatMut<$zt>,
            wantnc: bool, negcnt: &mut i32, ztz: &mut $r, mingma: &mut $r, r: &mut i32,
            isuppz: &mut impl AsMatMut<i32>, nrminv: &mut $r, resid: &mut $r, rqcorr: &mut $r,
            work: &mut impl AsMatMut<$r>,
        ) {
            let (d, l, ld, lld) = (&d.as_mat(), &l.as_mat(), &ld.as_mat(), &lld.as_mat());
            let (z, isuppz, work) = (&mut z.as_mat_mut(), &mut isuppz.as_mat_mut(), &mut work.as_mat_mut());
            let (zero, one) = (0.0 as $r, 1.0 as $r);
            let eps = $lam(MachineParam::Precision);
            let (r1, r2);
            if *r == 0 {
                r1 = b1;
                r2 = bn;
            } else {
                r1 = *r;
                r2 = *r;
            }
            let indlpl = 0;
            let indumn = n;
            let inds = 2 * n + 1;
            let indp = 3 * n + 1;
            if b1 == 1 {
                work[inds] = zero;
            } else {
                work[inds + b1 - 1] = lld[b1 - 1];
            }
            let mut sawnan1;
            let mut neg1 = 0;
            let mut s = work[inds + b1 - 1] - lambda;
            for i in b1..r1 {
                let dplus = d[i] + s;
                work[indlpl + i] = ld[i] / dplus;
                if dplus < zero {
                    neg1 += 1;
                }
                work[inds + i] = s * work[indlpl + i] * l[i];
                s = work[inds + i] - lambda;
            }
            sawnan1 = s.is_nan();
            if !sawnan1 {
                for i in r1..r2 {
                    let dplus = d[i] + s;
                    work[indlpl + i] = ld[i] / dplus;
                    work[inds + i] = s * work[indlpl + i] * l[i];
                    s = work[inds + i] - lambda;
                }
                sawnan1 = s.is_nan();
            }
            if sawnan1 {
                neg1 = 0;
                s = work[inds + b1 - 1] - lambda;
                for i in b1..r1 {
                    let mut dplus = d[i] + s;
                    if dplus.abs() < pivmin {
                        dplus = -pivmin;
                    }
                    work[indlpl + i] = ld[i] / dplus;
                    if dplus < zero {
                        neg1 += 1;
                    }
                    work[inds + i] = s * work[indlpl + i] * l[i];
                    if work[indlpl + i] == zero {
                        work[inds + i] = lld[i];
                    }
                    s = work[inds + i] - lambda;
                }
                for i in r1..r2 {
                    let mut dplus = d[i] + s;
                    if dplus.abs() < pivmin {
                        dplus = -pivmin;
                    }
                    work[indlpl + i] = ld[i] / dplus;
                    work[inds + i] = s * work[indlpl + i] * l[i];
                    if work[indlpl + i] == zero {
                        work[inds + i] = lld[i];
                    }
                    s = work[inds + i] - lambda;
                }
            }
            let mut neg2 = 0;
            work[indp + bn - 1] = d[bn] - lambda;
            let mut i = bn - 1;
            while i >= r1 {
                let dminus = lld[i] + work[indp + i];
                let tmp = d[i] / dminus;
                if dminus < zero {
                    neg2 += 1;
                }
                work[indumn + i] = l[i] * tmp;
                work[indp + i - 1] = work[indp + i] * tmp - lambda;
                i -= 1;
            }
            let mut tmp = work[indp + r1 - 1];
            let sawnan2 = tmp.is_nan();
            if sawnan2 {
                neg2 = 0;
                let mut i = bn - 1;
                while i >= r1 {
                    let mut dminus = lld[i] + work[indp + i];
                    if dminus.abs() < pivmin {
                        dminus = -pivmin;
                    }
                    tmp = d[i] / dminus;
                    if dminus < zero {
                        neg2 += 1;
                    }
                    work[indumn + i] = l[i] * tmp;
                    work[indp + i - 1] = work[indp + i] * tmp - lambda;
                    if tmp == zero {
                        work[indp + i - 1] = d[i] - lambda;
                    }
                    i -= 1;
                }
            }
            *mingma = work[inds + r1 - 1] + work[indp + r1 - 1];
            if *mingma < zero {
                neg1 += 1;
            }
            if wantnc {
                *negcnt = neg1 + neg2;
            } else {
                *negcnt = -1;
            }
            if mingma.abs() == zero {
                *mingma = eps * work[inds + r1 - 1];
            }
            *r = r1;
            for i in r1..r2 {
                let mut tmp = work[inds + i] + work[indp + i];
                if tmp == zero {
                    tmp = eps * work[inds + i];
                }
                if tmp.abs() <= mingma.abs() {
                    *mingma = tmp;
                    *r = i + 1;
                }
            }
            isuppz[1_i32] = b1;
            isuppz[2_i32] = bn;
            z[*r] = $one;
            *ztz = one;
            let zc = |v: $r| -> $zt { <$zt as Scalar>::from_real(v) };
            let _ = zc;
            if !sawnan1 && !sawnan2 {
                let mut i = *r - 1;
                while i >= b1 {
                    z[i] = neg_t(<$zt as Scalar>::from_real(work[indlpl + i]) * z[i + 1]);
                    if (abs1r(z[i]) + abs1r(z[i + 1])) * ld[i].abs() < gaptol {
                        z[i] = <$zt as num_core::Zero>::zero();
                        isuppz[1_i32] = i + 1;
                        break;
                    }
                    *ztz = *ztz + $ztzadd(z[i]);
                    i -= 1;
                }
            } else {
                let mut i = *r - 1;
                while i >= b1 {
                    if z[i + 1] == <$zt as num_core::Zero>::zero() {
                        z[i] = neg_t(<$zt as Scalar>::from_real(ld[i + 1] / ld[i]) * z[i + 2]);
                    } else {
                        z[i] = neg_t(<$zt as Scalar>::from_real(work[indlpl + i]) * z[i + 1]);
                    }
                    if (abs1r(z[i]) + abs1r(z[i + 1])) * ld[i].abs() < gaptol {
                        z[i] = <$zt as num_core::Zero>::zero();
                        isuppz[1_i32] = i + 1;
                        break;
                    }
                    *ztz = *ztz + $ztzadd(z[i]);
                    i -= 1;
                }
            }
            if !sawnan1 && !sawnan2 {
                let mut i = *r;
                while i <= bn - 1 {
                    z[i + 1] = neg_t(<$zt as Scalar>::from_real(work[indumn + i]) * z[i]);
                    if (abs1r(z[i]) + abs1r(z[i + 1])) * ld[i].abs() < gaptol {
                        z[i + 1] = <$zt as num_core::Zero>::zero();
                        isuppz[2_i32] = i;
                        break;
                    }
                    *ztz = *ztz + $ztzadd(z[i + 1]);
                    i += 1;
                }
            } else {
                let mut i = *r;
                while i <= bn - 1 {
                    if z[i] == <$zt as num_core::Zero>::zero() {
                        z[i + 1] = neg_t(<$zt as Scalar>::from_real(ld[i - 1] / ld[i]) * z[i - 1]);
                    } else {
                        z[i + 1] = neg_t(<$zt as Scalar>::from_real(work[indumn + i]) * z[i]);
                    }
                    if (abs1r(z[i]) + abs1r(z[i + 1])) * ld[i].abs() < gaptol {
                        z[i + 1] = <$zt as num_core::Zero>::zero();
                        isuppz[2_i32] = i;
                        break;
                    }
                    *ztz = *ztz + $ztzadd(z[i + 1]);
                    i += 1;
                }
            }
            let tmp = one / *ztz;
            *nrminv = tmp.sqrt();
            *resid = mingma.abs() * *nrminv;
            *rqcorr = *mingma * tmp;
        }
    };
}

fn neg_t<T: Scalar + Number>(x: T) -> T {
    x.scale_real(-<T::Real as num_core::One>::one())
}

/// `ABS(z)` for a real `z`, and the modulus of a complex one (`ABS` of the Fortran complex `Z`).
fn abs1r<T: Scalar + Number>(z: T) -> T::Real {
    z.modulus()
}

lar1v_impl!(
    /// Real Single Precision implementation of lar1v
    slar1v,
    f32,
    f32,
    slamch,
    1.0_f32,
    |z: f32| z * z
);
lar1v_impl!(
    /// Real Double Precision implementation of lar1v
    dlar1v,
    f64,
    f64,
    dlamch,
    1.0_f64,
    |z: f64| z * z
);
lar1v_impl!(
    /// Complex Single Precision implementation of lar1v
    clar1v,
    Complex<f32>,
    f32,
    slamch,
    Complex::new(1.0_f32, 0.0),
    |z: Complex<f32>| (z * z).re
);
lar1v_impl!(
    /// Complex Double Precision implementation of lar1v
    zlar1v,
    Complex<f64>,
    f64,
    dlamch,
    Complex::new(1.0_f64, 0.0),
    |z: Complex<f64>| (z * z).re
);
