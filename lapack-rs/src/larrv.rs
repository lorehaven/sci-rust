//! MRRR eigenvectors: `larrv` (s/d real, c/z complex `Z`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larrv` computes the eigenvectors of the tridiagonal matrix
//! `T = L·D·Lᵀ` given by the root representations from `larre`, with the
//! eigenvalues in `w`, by the MRRR algorithm (cluster refinement with
//! `larrb`/`larrf` and twisted factorizations with `lar1v`).
//!
//! # Arguments
//! See the reference documentation. `work` has `12*n` and `iwork` `7*n`
//! elements; `z` is `ldz` by `m`.
//!
//! # Errors
//! No arguments are rejected with an error (as in the reference).
//!
//! # Returns
//! `info`: `0` on success; `-1`, `-2`, `-3` for failures in `larrb`, `larrf`
//! or too deep a cluster tree; `5` if the eigenvector iteration did not
//! converge.

#![allow(
    clippy::assign_op_pattern,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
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
use num_core::complex::Complex;

use crate::error::Result;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::larr::{clar1v, dlar1v, dlarrb, dlarrf, slar1v, slarrb, slarrf, zlar1v};
use crate::larre::{put, sub};

type Larrb<R> = fn(
    i32,
    &FortranArray<R>,
    &FortranArray<R>,
    i32,
    i32,
    R,
    R,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<i32>,
    R,
    R,
    i32,
) -> i32;
type Larrf<R> = fn(
    i32,
    &FortranArray<R>,
    &FortranArray<R>,
    &FortranArray<R>,
    i32,
    i32,
    &FortranArray<R>,
    &mut FortranArray<R>,
    &FortranArray<R>,
    R,
    R,
    R,
    R,
    &mut R,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
) -> i32;
type Lar1v<T, R> = fn(
    i32,
    i32,
    i32,
    R,
    &MatRef<'_, R>,
    &MatRef<'_, R>,
    &MatRef<'_, R>,
    &MatRef<'_, R>,
    R,
    R,
    &mut MatMut<'_, T>,
    bool,
    &mut i32,
    &mut R,
    &mut R,
    &mut i32,
    &mut MatMut<'_, i32>,
    &mut R,
    &mut R,
    &mut R,
    &mut MatMut<'_, R>,
) -> ();

/// Non-generic forms of the `lar1v` routines, so they coerce to the higher-ranked [`Lar1v`].
macro_rules! lar1v_view {
    ($name:ident, $inner:ident, $t:ty, $r:ty) => {
        fn $name(
            n: i32,
            b1: i32,
            bn: i32,
            lambda: $r,
            d: &MatRef<'_, $r>,
            l: &MatRef<'_, $r>,
            ld: &MatRef<'_, $r>,
            lld: &MatRef<'_, $r>,
            pivmin: $r,
            gaptol: $r,
            z: &mut MatMut<'_, $t>,
            wantnc: bool,
            negcnt: &mut i32,
            ztz: &mut $r,
            mingma: &mut $r,
            r: &mut i32,
            isuppz: &mut MatMut<'_, i32>,
            nrminv: &mut $r,
            resid: &mut $r,
            rqcorr: &mut $r,
            work: &mut MatMut<'_, $r>,
        ) {
            $inner(
                n, b1, bn, lambda, d, l, ld, lld, pivmin, gaptol, z, wantnc, negcnt, ztz, mingma, r,
                isuppz, nrminv, resid, rqcorr, work,
            );
        }
    };
}
lar1v_view!(slar1v_m, slar1v, f32, f32);
lar1v_view!(dlar1v_m, dlar1v, f64, f64);
lar1v_view!(clar1v_m, clar1v, Complex<f32>, f32);
lar1v_view!(zlar1v_m, zlar1v, Complex<f64>, f64);

macro_rules! larrv_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lam:ident, $larrb:ident, $larrf:ident,
     $lar1v:ident, $cplx:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            vl: $r,
            vu: $r,
            d: &mut FortranArray<$r>,
            l: &mut FortranArray<$r>,
            pivmin: $r,
            isplit: &FortranArray<i32>,
            m: i32,
            dol: i32,
            dou: i32,
            minrgp: $r,
            rtol1: &mut $r,
            rtol2: &mut $r,
            w: &mut FortranArray<$r>,
            werr: &mut FortranArray<$r>,
            wgap: &mut FortranArray<$r>,
            iblock: &FortranArray<i32>,
            indexw: &FortranArray<i32>,
            gers: &FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            isuppz: &mut FortranArray<i32>,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            Ok(larrv(
                n, vl, vu, d, l, pivmin, isplit, m, dol, dou, minrgp, rtol1, rtol2, w, werr, wgap,
                iblock, indexw, gers, z, ldz, isuppz, work, iwork,
                $lam(MachineParam::Precision), $larrb, $larrf, $lar1v, $cplx,
            ))
        }
    };
}

larrv_wrapper!(
    /// Real Single Precision implementation of larrv
    slarrv,
    f32,
    f32,
    slamch,
    slarrb,
    slarrf,
    slar1v_m,
    false
);
larrv_wrapper!(
    /// Real Double Precision implementation of larrv
    dlarrv,
    f64,
    f64,
    dlamch,
    dlarrb,
    dlarrf,
    dlar1v_m,
    false
);
larrv_wrapper!(
    /// Complex Single Precision implementation of larrv
    clarrv,
    Complex<f32>,
    f32,
    slamch,
    slarrb,
    slarrf,
    clar1v_m,
    true
);
larrv_wrapper!(
    /// Complex Double Precision implementation of larrv
    zlarrv,
    Complex<f64>,
    f64,
    dlamch,
    dlarrb,
    dlarrf,
    zlar1v_m,
    true
);

fn larrv<T: Scalar<Real = R> + Number, R: RealScalar>(
    n: i32,
    vl: R,
    _vu: R,
    d: &mut FortranArray<R>,
    l: &mut FortranArray<R>,
    pivmin: R,
    isplit: &FortranArray<i32>,
    m: i32,
    dol: i32,
    dou: i32,
    minrgp: R,
    rtol1_io: &mut R,
    rtol2_io: &mut R,
    w: &mut FortranArray<R>,
    werr: &mut FortranArray<R>,
    wgap: &mut FortranArray<R>,
    iblock: &FortranArray<i32>,
    indexw: &FortranArray<i32>,
    gers: &FortranArray<R>,
    z: &mut FortranArray<T>,
    ldz: i32,
    isuppz: &mut FortranArray<i32>,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    eps: R,
    larrb: Larrb<R>,
    larrf: Larrf<R>,
    lar1v: Lar1v<T, R>,
    cplx: bool,
) -> i32 {
    let (zero, one) = (R::zero(), R::one());
    let (two, three, four, half) = (
        R::from(2.0).expect("c"),
        R::from(3.0).expect("c"),
        R::from(4.0).expect("c"),
        R::from(0.5).expect("c"),
    );
    const MAXITR: i32 = 10;
    if n <= 0 || m <= 0 {
        return 0;
    }
    let zi = |i: i32, j: i32| ((i - 1) + (j - 1) * ldz) as usize;
    let indld = n + 1;
    let indlld = 2 * n + 1;
    let (indin1, indin2, indwrk) = if cplx {
        (3 * n + 1, 4 * n + 1, 5 * n + 1)
    } else {
        (0, 0, 3 * n + 1)
    };
    for i in 1..=12 * n {
        work[i] = zero;
    }
    let iindr = 0;
    let iindc1 = n;
    let iindc2 = 2 * n;
    let iindwk = 3 * n + 1;
    for i in 1..=7 * n {
        iwork[i] = 0;
    }
    let mut zusedl = 1;
    if dol > 1 {
        zusedl = dol - 1;
    }
    let mut zusedu = m;
    if dou < m {
        zusedu = dou + 1;
    }
    for j in zusedl..=zusedu {
        for i in 1..=n {
            z.get_data_mut()[zi(i, j)] = T::zero();
        }
    }
    let rqtol = two * eps;
    let tryrqc = true;
    let (mut rtol1, mut rtol2) = (*rtol1_io, *rtol2_io);
    if !(dol == 1 && dou == m) {
        rtol1 = four * eps;
        rtol2 = four * eps;
        *rtol1_io = rtol1;
        *rtol2_io = rtol2;
    }
    let mut ibegin = 1;
    let mut wbegin = 1;
    let (mut done, mut idone);
    done = 0;
    let (mut sigma, mut tau) = (zero, zero);
    for jblk in 1..=iblock[m] {
        let iend = isplit[jblk];
        sigma = l[iend];
        let mut wend = wbegin - 1;
        while wend < m && iblock[wend + 1] == jblk {
            wend += 1;
        }
        if wend < wbegin {
            ibegin = iend + 1;
            continue;
        } else if wend < dol || wbegin > dou {
            ibegin = iend + 1;
            wbegin = wend + 1;
            continue;
        }
        let mut gl = gers[2 * ibegin - 1];
        let mut gu = gers[2 * ibegin];
        for i in ibegin + 1..=iend {
            gl = gers[2 * i - 1].min(gl);
            gu = gers[2 * i].max(gu);
        }
        let spdiam = gu - gl;
        let oldien = ibegin - 1;
        let inn = iend - ibegin + 1;
        let im = wend - wbegin + 1;
        if ibegin == iend {
            done += 1;
            z.get_data_mut()[zi(ibegin, wbegin)] = T::from_real(one);
            isuppz[2 * wbegin - 1] = ibegin;
            isuppz[2 * wbegin] = ibegin;
            w[wbegin] = w[wbegin] + sigma;
            work[wbegin] = w[wbegin];
            ibegin = iend + 1;
            wbegin += 1;
            continue;
        }
        for i in 0..im {
            work[wbegin + i] = w[wbegin + i];
        }
        for i in 1..=im {
            w[wbegin + i - 1] = w[wbegin + i - 1] + sigma;
        }
        let mut ndepth = 0;
        let mut parity = 1;
        let mut nclus = 1;
        iwork[iindc1 + 1] = 1;
        iwork[iindc1 + 2] = im;
        idone = 0;
        while idone < im {
            if ndepth > m {
                return -2;
            }
            let oldncl = nclus;
            nclus = 0;
            parity = 1 - parity;
            let (oldcls, newcls) = if parity == 0 {
                (iindc1, iindc2)
            } else {
                (iindc2, iindc1)
            };
            for i in 1..=oldncl {
                let mut j = oldcls + 2 * i;
                let oldfst = iwork[j - 1];
                let oldlst = iwork[j];
                if ndepth > 0 {
                    if dol == 1 && dou == m {
                        j = wbegin + oldfst - 1;
                    } else if wbegin + oldfst - 1 < dol {
                        j = dol - 1;
                    } else if wbegin + oldfst - 1 > dou {
                        j = dou;
                    } else {
                        j = wbegin + oldfst - 1;
                    }
                    for k in 1..=inn {
                        d[ibegin + k - 1] = z.get_data()[zi(ibegin + k - 1, j)].real_part();
                    }
                    for k in 1..inn {
                        l[ibegin + k - 1] = z.get_data()[zi(ibegin + k - 1, j + 1)].real_part();
                    }
                    sigma = z.get_data()[zi(iend, j + 1)].real_part();
                    for c in 0..2 {
                        for k in 1..=inn {
                            z.get_data_mut()[zi(ibegin + k - 1, j + c)] = T::zero();
                        }
                    }
                }
                for jj in ibegin..iend {
                    let tmp = d[jj] * l[jj];
                    work[indld - 1 + jj] = tmp;
                    work[indlld - 1 + jj] = tmp * l[jj];
                }
                if ndepth > 0 {
                    let p = indexw[wbegin - 1 + oldfst];
                    let q = indexw[wbegin - 1 + oldlst];
                    let offset = indexw[wbegin] - 1;
                    let iinfo = call_larrb(
                        larrb, d, work, wgap, werr, iwork, ibegin, inn, indlld, indwrk, iindwk, p,
                        q, rtol1, rtol2, offset, pivmin, spdiam, inn, wbegin, im,
                    );
                    if iinfo != 0 {
                        return -1;
                    }
                    if oldfst > 1 {
                        wgap[wbegin + oldfst - 2] = wgap[wbegin + oldfst - 2].max(
                            w[wbegin + oldfst - 1]
                                - werr[wbegin + oldfst - 1]
                                - w[wbegin + oldfst - 2]
                                - werr[wbegin + oldfst - 2],
                        );
                    }
                    if wbegin + oldlst - 1 < wend {
                        wgap[wbegin + oldlst - 1] = wgap[wbegin + oldlst - 1].max(
                            w[wbegin + oldlst]
                                - werr[wbegin + oldlst]
                                - w[wbegin + oldlst - 1]
                                - werr[wbegin + oldlst - 1],
                        );
                    }
                    for jj in oldfst..=oldlst {
                        w[wbegin + jj - 1] = work[wbegin + jj - 1] + sigma;
                    }
                }
                let mut newfst = oldfst;
                for jj in oldfst..=oldlst {
                    if jj != oldlst
                        && !(wgap[wbegin + jj - 1] >= minrgp * work[wbegin + jj - 1].abs())
                    {
                        continue;
                    }
                    let newlst = jj;
                    let newsiz = newlst - newfst + 1;
                    let newftt = if dol == 1 && dou == m {
                        wbegin + newfst - 1
                    } else if wbegin + newfst - 1 < dol {
                        dol - 1
                    } else if wbegin + newfst - 1 > dou {
                        dou
                    } else {
                        wbegin + newfst - 1
                    };
                    'cluster: {
                        if newsiz > 1 {
                            let lgap = if newfst == 1 {
                                zero.max(w[wbegin] - werr[wbegin] - vl)
                            } else {
                                wgap[wbegin + newfst - 2]
                            };
                            let rgap = wgap[wbegin + newlst - 1];
                            for k in 1..=2 {
                                let p = if k == 1 {
                                    indexw[wbegin - 1 + newfst]
                                } else {
                                    indexw[wbegin - 1 + newlst]
                                };
                                let offset = indexw[wbegin] - 1;
                                let _ = call_larrb(
                                    larrb, d, work, wgap, werr, iwork, ibegin, inn, indlld, indwrk,
                                    iindwk, p, p, rqtol, rqtol, offset, pivmin, spdiam, inn,
                                    wbegin, im,
                                );
                            }
                            if wbegin + newlst - 1 < dol || wbegin + newfst - 1 > dou {
                                idone += newlst - newfst + 1;
                                break 'cluster;
                            }
                            // DLARRF(IN, D(IBEGIN), L(IBEGIN), WORK(INDLD+IBEGIN-1), ...)
                            let d_s = sub(d, ibegin, inn);
                            let l_s = sub(l, ibegin, inn);
                            let ld_s = sub(work, indld + ibegin - 1, inn);
                            let w_s = sub(work, wbegin, im);
                            let mut wgap_s = sub(wgap, wbegin, im);
                            let werr_s = sub(werr, wbegin, im);
                            let mut wk_s = sub(work, indwrk, 2 * inn);
                            let mut dplus;
                            let mut lplus;
                            if cplx {
                                dplus = sub(work, indin1, inn);
                                lplus = sub(work, indin2, inn);
                            } else {
                                dplus = zcol(z, &zi, ibegin, inn, newftt);
                                lplus = zcol(z, &zi, ibegin, inn, newftt + 1);
                            }
                            let iinfo = larrf(
                                inn,
                                &d_s,
                                &l_s,
                                &ld_s,
                                newfst,
                                newlst,
                                &w_s,
                                &mut wgap_s,
                                &werr_s,
                                spdiam,
                                lgap,
                                rgap,
                                pivmin,
                                &mut tau,
                                &mut dplus,
                                &mut lplus,
                                &mut wk_s,
                            );
                            put(wgap, wbegin, &wgap_s);
                            put(work, indwrk, &wk_s);
                            if cplx {
                                put(work, indin1, &dplus);
                                put(work, indin2, &lplus);
                                for k in 1..inn {
                                    z.get_data_mut()[zi(ibegin + k - 1, newftt)] =
                                        T::from_real(work[indin1 + k - 1]);
                                    z.get_data_mut()[zi(ibegin + k - 1, newftt + 1)] =
                                        T::from_real(work[indin2 + k - 1]);
                                }
                                z.get_data_mut()[zi(iend, newftt)] =
                                    T::from_real(work[indin1 + inn - 1]);
                            } else {
                                zput(z, &zi, ibegin, newftt, &dplus);
                                zput(z, &zi, ibegin, newftt + 1, &lplus);
                            }
                            if iinfo == 0 {
                                let ssigma = sigma + tau;
                                z.get_data_mut()[zi(iend, newftt + 1)] = T::from_real(ssigma);
                                for k in newfst..=newlst {
                                    let mut fudge = three * eps * work[wbegin + k - 1].abs();
                                    work[wbegin + k - 1] = work[wbegin + k - 1] - tau;
                                    fudge = fudge + four * eps * work[wbegin + k - 1].abs();
                                    werr[wbegin + k - 1] = werr[wbegin + k - 1] + fudge;
                                }
                                nclus += 1;
                                let k = newcls + 2 * nclus;
                                iwork[k - 1] = newfst;
                                iwork[k] = newlst;
                            } else {
                                return -2;
                            }
                        } else {
                            let mut iter = 0;
                            let tol = four * R::from(inn).expect("fits").ln() * eps;
                            let k = newfst;
                            let windex = wbegin + k - 1;
                            let windmn = (windex - 1).max(1);
                            let windpl = (windex + 1).min(m);
                            let mut lambda = work[windex];
                            done += 1;
                            let eskip = windex < dol || windex > dou;
                            let mut savgap = zero;
                            'vec: {
                                if eskip {
                                    break 'vec;
                                }
                                let mut left = work[windex] - werr[windex];
                                let mut right = work[windex] + werr[windex];
                                let indeig = indexw[windex];
                                let lgap = if k == 1 {
                                    eps * left.abs().gmax(right.abs())
                                } else {
                                    wgap[windmn]
                                };
                                let rgap = if k == im {
                                    eps * left.abs().gmax(right.abs())
                                } else {
                                    wgap[windex]
                                };
                                let gap = lgap.min(rgap);
                                let gaptol = if k == 1 || k == im { zero } else { gap * eps };
                                let mut isupmn = inn;
                                let mut isupmx = 1;
                                savgap = wgap[windex];
                                wgap[windex] = gap;
                                let mut usedbs = false;
                                let mut usedrq = false;
                                let mut needbs = !tryrqc;
                                let (mut bstres, mut bstw) = (zero, zero);
                                let (
                                    mut negcnt,
                                    mut ztz,
                                    mut mingma,
                                    mut nrminv,
                                    mut resid,
                                    mut rqcorr,
                                ) = (0i32, zero, zero, zero, zero, zero);
                                loop {
                                    if needbs {
                                        usedbs = true;
                                        let itmp1 = iwork[iindr + windex];
                                        let offset = indexw[wbegin] - 1;
                                        let iinfo = call_larrb(
                                            larrb,
                                            d,
                                            work,
                                            wgap,
                                            werr,
                                            iwork,
                                            ibegin,
                                            inn,
                                            indlld,
                                            indwrk,
                                            iindwk,
                                            indeig,
                                            indeig,
                                            zero,
                                            two * eps,
                                            offset,
                                            pivmin,
                                            spdiam,
                                            itmp1,
                                            wbegin,
                                            im,
                                        );
                                        if iinfo != 0 {
                                            return -3;
                                        }
                                        lambda = work[windex];
                                        iwork[iindr + windex] = 0;
                                    }
                                    call_lar1v(
                                        lar1v,
                                        inn,
                                        lambda,
                                        d,
                                        l,
                                        work,
                                        ibegin,
                                        indld,
                                        indlld,
                                        pivmin,
                                        gaptol,
                                        z,
                                        &zi,
                                        windex,
                                        !usedbs,
                                        &mut negcnt,
                                        &mut ztz,
                                        &mut mingma,
                                        iwork,
                                        iindr,
                                        isuppz,
                                        &mut nrminv,
                                        &mut resid,
                                        &mut rqcorr,
                                        indwrk,
                                    );
                                    if iter == 0 || resid < bstres {
                                        bstres = resid;
                                        bstw = lambda;
                                    }
                                    isupmn = isupmn.min(isuppz[2 * windex - 1]);
                                    isupmx = isupmx.max(isuppz[2 * windex]);
                                    iter += 1;
                                    if resid > tol * gap
                                        && rqcorr.abs() > rqtol * lambda.abs()
                                        && !usedbs
                                    {
                                        let sgndef = if indeig <= negcnt { -one } else { one };
                                        if rqcorr * sgndef >= zero
                                            && lambda + rqcorr <= right
                                            && lambda + rqcorr >= left
                                        {
                                            usedrq = true;
                                            if sgndef == one {
                                                left = lambda;
                                            } else {
                                                right = lambda;
                                            }
                                            work[windex] = half * (right + left);
                                            lambda = lambda + rqcorr;
                                            werr[windex] = half * (right - left);
                                        } else {
                                            needbs = true;
                                        }
                                        if right - left < rqtol * lambda.abs() {
                                            usedbs = true;
                                            continue;
                                        } else if iter < MAXITR {
                                            continue;
                                        } else if iter == MAXITR {
                                            needbs = true;
                                            continue;
                                        }
                                        return 5;
                                    }
                                    let mut stp2ii = false;
                                    if usedrq && usedbs && bstres <= resid {
                                        lambda = bstw;
                                        stp2ii = true;
                                    }
                                    if stp2ii {
                                        call_lar1v(
                                            lar1v,
                                            inn,
                                            lambda,
                                            d,
                                            l,
                                            work,
                                            ibegin,
                                            indld,
                                            indlld,
                                            pivmin,
                                            gaptol,
                                            z,
                                            &zi,
                                            windex,
                                            !usedbs,
                                            &mut negcnt,
                                            &mut ztz,
                                            &mut mingma,
                                            iwork,
                                            iindr,
                                            isuppz,
                                            &mut nrminv,
                                            &mut resid,
                                            &mut rqcorr,
                                            indwrk,
                                        );
                                    }
                                    work[windex] = lambda;
                                    break;
                                }
                                isuppz[2 * windex - 1] += oldien;
                                isuppz[2 * windex] += oldien;
                                let zfrom = isuppz[2 * windex - 1];
                                let zto = isuppz[2 * windex];
                                isupmn += oldien;
                                isupmx += oldien;
                                if isupmn < zfrom {
                                    for ii in isupmn..zfrom {
                                        z.get_data_mut()[zi(ii, windex)] = T::zero();
                                    }
                                }
                                if isupmx > zto {
                                    for ii in zto + 1..=isupmx {
                                        z.get_data_mut()[zi(ii, windex)] = T::zero();
                                    }
                                }
                                for ii in zfrom..=zto {
                                    let p = zi(ii, windex);
                                    z.get_data_mut()[p] = z.get_data()[p].scale_real(nrminv);
                                }
                            }
                            w[windex] = lambda + sigma;
                            if !eskip {
                                if k > 1 {
                                    wgap[windmn] = wgap[windmn]
                                        .max(w[windex] - werr[windex] - w[windmn] - werr[windmn]);
                                }
                                if windex < wend {
                                    wgap[windex] = savgap
                                        .max(w[windpl] - werr[windpl] - w[windex] - werr[windex]);
                                }
                            }
                            idone += 1;
                        }
                    }
                    newfst = jj + 1;
                }
            }
            ndepth += 1;
        }
        ibegin = iend + 1;
        wbegin = wend + 1;
    }
    let _ = (done, indld);
    0
}

/// Copies column `col` rows `ibegin..ibegin+len` of `z` into a real array.
fn zcol<T: Scalar + Number>(
    z: &FortranArray<T>,
    zi: &dyn Fn(i32, i32) -> usize,
    ibegin: i32,
    len: i32,
    col: i32,
) -> FortranArray<T::Real> {
    let v: Vec<T::Real> = (0..len)
        .map(|k| z.get_data()[zi(ibegin + k, col)].real_part())
        .collect();
    FortranArray::new(&v, &[len.max(1) as usize])
}

/// Writes a real array back over column `col` of `z`, starting at row `ibegin`.
fn zput<T: Scalar + Number>(
    z: &mut FortranArray<T>,
    zi: &dyn Fn(i32, i32) -> usize,
    ibegin: i32,
    col: i32,
    src: &FortranArray<T::Real>,
) {
    for (k, v) in src.get_data().iter().enumerate() {
        z.get_data_mut()[zi(ibegin + k as i32, col)] = T::from_real(*v);
    }
}

/// `larrb(IN, D(IBEGIN), WORK(INDLLD+IBEGIN-1), P, Q, RTOL1, RTOL2, OFFSET,
/// WORK(WBEGIN), WGAP(WBEGIN), WERR(WBEGIN), WORK(INDWRK), IWORK(IINDWK), PIVMIN,
/// SPDIAM, TWIST, INFO)` on windows.
fn call_larrb<R: RealScalar>(
    larrb: Larrb<R>,
    d: &FortranArray<R>,
    work: &mut FortranArray<R>,
    wgap: &mut FortranArray<R>,
    werr: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    ibegin: i32,
    inn: i32,
    indlld: i32,
    indwrk: i32,
    iindwk: i32,
    p: i32,
    q: i32,
    rtol1: R,
    rtol2: R,
    offset: i32,
    pivmin: R,
    spdiam: R,
    twist: i32,
    wbegin: i32,
    im: i32,
) -> i32 {
    let d_s = sub(d, ibegin, inn);
    let lld_s = sub(work, indlld + ibegin - 1, inn);
    let mut w_s = sub(work, wbegin, im);
    let mut wgap_s = sub(wgap, wbegin, im);
    let mut werr_s = sub(werr, wbegin, im);
    let mut wk_s = sub(work, indwrk, 2 * inn);
    let mut iw_s = sub(iwork, iindwk, 2 * inn);
    let info = larrb(
        inn,
        &d_s,
        &lld_s,
        p,
        q,
        rtol1,
        rtol2,
        offset,
        &mut w_s,
        &mut wgap_s,
        &mut werr_s,
        &mut wk_s,
        &mut iw_s,
        pivmin,
        spdiam,
        twist,
    );
    put(work, wbegin, &w_s);
    put(wgap, wbegin, &wgap_s);
    put(werr, wbegin, &werr_s);
    put(work, indwrk, &wk_s);
    put(iwork, iindwk, &iw_s);
    info
}

/// `lar1v(IN, 1, IN, LAMBDA, D(IBEGIN), L(IBEGIN), WORK(INDLD+IBEGIN-1),
/// WORK(INDLLD+IBEGIN-1), PIVMIN, GAPTOL, Z(IBEGIN,WINDEX), WANTNC, NEGCNT,
/// ZTZ, MINGMA, IWORK(IINDR+WINDEX), ISUPPZ(2*WINDEX-1), NRMINV, RESID,
/// RQCORR, WORK(INDWRK))` on windows.
fn call_lar1v<T: Scalar<Real = R> + Number, R: RealScalar>(
    lar1v: Lar1v<T, R>,
    inn: i32,
    lambda: R,
    d: &FortranArray<R>,
    l: &FortranArray<R>,
    work: &mut FortranArray<R>,
    ibegin: i32,
    indld: i32,
    indlld: i32,
    pivmin: R,
    gaptol: R,
    z: &mut FortranArray<T>,
    zi: &dyn Fn(i32, i32) -> usize,
    windex: i32,
    wantnc: bool,
    negcnt: &mut i32,
    ztz: &mut R,
    mingma: &mut R,
    iwork: &mut FortranArray<i32>,
    iindr: i32,
    isuppz: &mut FortranArray<i32>,
    nrminv: &mut R,
    resid: &mut R,
    rqcorr: &mut R,
    indwrk: i32,
) {
    let inu = inn.max(0) as usize;
    let at = |start: i32| (start - 1) as usize;
    let d_s = MatRef::new(&d.get_data()[at(ibegin)..], inu, inu, 1);
    let l_s = MatRef::new(&l.get_data()[at(ibegin)..], inu, inu, 1);
    // `ld` and `lld` precede the scratch space in `work`, so one split gives both reads and the write.
    let (head, tail) = work.get_data_mut().split_at_mut(at(indwrk));
    let ld_s = MatRef::new(&head[at(indld + ibegin - 1)..], inu, inu, 1);
    let lld_s = MatRef::new(&head[at(indlld + ibegin - 1)..], inu, inu, 1);
    let mut wk_s = MatMut::new(&mut tail[..4 * inu], 4 * inu, 4 * inu, 1);
    let zo = zi(ibegin, windex);
    let mut z_s = MatMut::new(&mut z.get_data_mut()[zo..zo + inu], inu, inu, 1);
    let io = at(2 * windex - 1);
    let mut isup_s = MatMut::new(&mut isuppz.get_data_mut()[io..io + 2], 2, 2, 1);
    let mut r = iwork[iindr + windex];
    lar1v(
        inn,
        1,
        inn,
        lambda,
        &d_s,
        &l_s,
        &ld_s,
        &lld_s,
        pivmin,
        gaptol,
        &mut z_s,
        wantnc,
        negcnt,
        ztz,
        mingma,
        &mut r,
        &mut isup_s,
        nrminv,
        resid,
        rqcorr,
        &mut wk_s,
    );
    iwork[iindr + windex] = r;
}
