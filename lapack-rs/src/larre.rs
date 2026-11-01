//! MRRR root representations: `larre`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larre` splits `T` into blocks, finds the eigenvalue approximations
//! and a root representation `L·D·Lᵀ = T - σI` for each block (by `dqds`
//! when all eigenvalues are wanted, bisection otherwise). Called from `stemr`.
//!
//! # Arguments
//! See the reference documentation. `work` has `6*n` and `iwork` `5*n`
//! elements.
//!
//! # Errors
//! No arguments are rejected with an error (as in the reference).
//!
//! # Returns
//! `info`: `0` on success; `-1`, `-4`, `-5`, `-6` for failures in `larrd`,
//! `larrk`, `larrb` and `lasq2` respectively; `2` if no root representation
//! with acceptable element growth was found.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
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
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::larnv::{dlarnv, slarnv};
use crate::larr::{dlarra, dlarrb, dlarrc, dlarrk, slarra, slarrb, slarrc, slarrk};
use crate::larrd::larrd;
use crate::lasq2::{dlasq2, slasq2};
use crate::options::EigRange;

/// Copies `len` elements starting at the 1-based `start` into a new array.
pub(crate) fn sub<T: Number>(a: &FortranArray<T>, start: i32, len: i32) -> FortranArray<T> {
    let mut v = a.get_data()[(start - 1) as usize..][..len as usize].to_vec();
    v.resize(len.max(1) as usize, T::zero());
    FortranArray::from_vec(v, &[len.max(1) as usize])
}

/// Writes `src` back over the part of `a` it was copied from.
pub(crate) fn put<T: Number>(a: &mut FortranArray<T>, start: i32, src: &FortranArray<T>) {
    let n = src.get_data().len();
    a.get_data_mut()[(start - 1) as usize..][..n].copy_from_slice(src.get_data());
}

macro_rules! larre_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lam:ident, $larra:ident, $larrb:ident, $larrc:ident,
     $larrk:ident, $larnv:ident, $lasq2:ident, $pert:expr, $rtl:expr, $bsrtol:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            range: EigRange,
            n: i32,
            vl: &mut $t,
            vu: &mut $t,
            il: i32,
            iu: i32,
            d: &mut FortranArray<$t>,
            e: &mut FortranArray<$t>,
            e2: &mut FortranArray<$t>,
            rtol1: $t,
            rtol2: $t,
            spltol: $t,
            nsplit: &mut i32,
            isplit: &mut FortranArray<i32>,
            m: &mut i32,
            w: &mut FortranArray<$t>,
            werr: &mut FortranArray<$t>,
            wgap: &mut FortranArray<$t>,
            iblock: &mut FortranArray<i32>,
            indexw: &mut FortranArray<i32>,
            gers: &mut FortranArray<$t>,
            pivmin: &mut $t,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            #[allow(clippy::excessive_precision)]
            let eps = $lam(MachineParam::Precision);
            let safmin = $lam(MachineParam::SafeMin);
            let uflow = $lam(MachineParam::UnderflowThreshold);
            let (rtl, bsrtol): ($t, $t) = ($rtl(eps), $bsrtol(eps));
            let pert: $t = $pert;
            let name = if std::mem::size_of::<$t>() == 4 { "SSTEBZ" } else { "DSTEBZ" };
            Ok(larre_impl!(
                $t, range, n, vl, vu, il, iu, d, e, e2, rtol1, rtol2, spltol, nsplit, isplit, m,
                w, werr, wgap, iblock, indexw, gers, pivmin, work, iwork, eps, safmin, uflow,
                rtl, bsrtol, pert, name, $larra, $larrb, $larrc, $larrk, $larnv, $lasq2
            ))
        }
    };
}

macro_rules! larre_impl {
    ($t:ty, $range:ident, $n:ident, $vl:ident, $vu:ident, $il:ident, $iu:ident, $d:ident, $e:ident,
     $e2:ident, $rtol1:ident, $rtol2:ident, $spltol:ident, $nsplit:ident, $isplit:ident, $m:ident,
     $w:ident, $werr:ident, $wgap:ident, $iblock:ident, $indexw:ident, $gers:ident, $pivmin:ident,
     $work:ident, $iwork:ident, $eps:ident, $safmin:ident, $uflow:ident, $rtl:ident, $bsrtol:ident,
     $pert:ident, $name:ident, $larra:ident, $larrb:ident, $larrc:ident, $larrk:ident,
     $larnv:ident, $lasq2:ident) => {{
        type R = $t;
        let (n, il, iu, eps, rtl, bsrtol, pert) = ($n, $il, $iu, $eps, $rtl, $bsrtol, $pert);
        let (d, e, e2, w, werr, wgap) = ($d, $e, $e2, $w, $werr, $wgap);
        let (iblock, indexw, gers, work, iwork) = ($iblock, $indexw, $gers, $work, $iwork);
        let (zero, one) = (0.0 as R, 1.0 as R);
        let (two, four, half, fourth) = (2.0 as R, 4.0 as R, 0.5 as R, 0.25 as R);
        let (hndrd, maxgrowth, fudge, fac) = (100.0 as R, 64.0 as R, 2.0 as R, 0.5 as R);
        const MAXTRY: i32 = 6;
        const ALLRNG: i32 = 1;
        const INDRNG: i32 = 2;
        const VALRNG: i32 = 3;
        *$nsplit = 0;
        *$m = 0;
        let mut info = 0;
        'main: {
            if n <= 0 {
                break 'main;
            }
            let irange = match $range {
                EigRange::All => ALLRNG,
                EigRange::Value => VALRNG,
                EigRange::Index => INDRNG,
            };
            if n == 1 {
                if irange == ALLRNG
                    || (irange == VALRNG && d[1_i32] > *$vl && d[1_i32] <= *$vu)
                    || (irange == INDRNG && il == 1 && iu == 1)
                {
                    *$m = 1;
                    w[1_i32] = d[1_i32];
                    werr[1_i32] = zero;
                    wgap[1_i32] = zero;
                    iblock[1_i32] = 1;
                    indexw[1_i32] = 1;
                    gers[1_i32] = d[1_i32];
                    gers[2_i32] = d[1_i32];
                }
                e[1_i32] = zero;
                break 'main;
            }
            let nf = n as R;
            let mut gl = d[1_i32];
            let mut gu = d[1_i32];
            let mut eold = zero;
            let mut emax = zero;
            e[n] = zero;
            for i in 1..=n {
                werr[i] = zero;
                wgap[i] = zero;
                let eabs = e[i].abs();
                if eabs >= emax {
                    emax = eabs;
                }
                let tmp1 = eabs + eold;
                gers[2 * i - 1] = d[i] - tmp1;
                gl = gl.min(gers[2 * i - 1]);
                gers[2 * i] = d[i] + tmp1;
                gu = gu.max(gers[2 * i]);
                eold = eabs;
            }
            *$pivmin = $safmin * one.max(emax * emax);
            let pivmin = *$pivmin;
            let mut spdiam = gu - gl;
            let _ = $larra(n, d, e, e2, $spltol, spdiam, $nsplit, $isplit);
            let nsplit = *$nsplit;
            let forceb = false;
            let mut usedqd = irange == ALLRNG && !forceb;
            let mut mm = 0i32;
            if irange == ALLRNG && !forceb {
                *$vl = gl;
                *$vu = gu;
            } else {
                let (mut wl, mut wu) = (*$vl, *$vu);
                let mut mmv = 0i32;
                let rng = $range;
                let iinfo = larrd(
                    rng,
                    crate::options::EigOrder::Block,
                    n,
                    *$vl,
                    *$vu,
                    il,
                    iu,
                    gers,
                    bsrtol,
                    d,
                    e2,
                    pivmin,
                    nsplit,
                    $isplit,
                    &mut mmv,
                    w,
                    werr,
                    &mut wl,
                    &mut wu,
                    iblock,
                    indexw,
                    work,
                    iwork,
                    $eps,
                    $uflow,
                    $name,
                );
                *$vl = wl;
                *$vu = wu;
                mm = mmv;
                if iinfo != 0 {
                    info = -1;
                    break 'main;
                }
                for i in mm + 1..=n {
                    w[i] = zero;
                    werr[i] = zero;
                    iblock[i] = 0;
                    indexw[i] = 0;
                }
            }
            let (vl, vu) = (*$vl, *$vu);
            let mut ibegin = 1i32;
            let mut wbegin = 1i32;
            let mut mb;
            let (mut wend, mut indl, mut indu) = (0i32, 0i32, 0i32);
            let (mut sigma, mut sgndef, mut tau);
            let (mut isleft, mut isrght);
            for jblk in 1..=nsplit {
                let iend = $isplit[jblk];
                let inn = iend - ibegin + 1;
                if inn == 1 {
                    if irange == ALLRNG
                        || (irange == VALRNG && d[ibegin] > vl && d[ibegin] <= vu)
                        || (irange == INDRNG && iblock[wbegin] == jblk)
                    {
                        *$m += 1;
                        let mm_ = *$m;
                        w[mm_] = d[ibegin];
                        werr[mm_] = zero;
                        wgap[mm_] = zero;
                        iblock[mm_] = jblk;
                        indexw[mm_] = 1;
                        wbegin += 1;
                    }
                    e[iend] = zero;
                    ibegin = iend + 1;
                    continue;
                }
                e[iend] = zero;
                gl = d[ibegin];
                gu = d[ibegin];
                for i in ibegin..=iend {
                    gl = gers[2 * i - 1].min(gl);
                    gu = gers[2 * i].max(gu);
                }
                spdiam = gu - gl;
                mb = 0;
                if !(irange == ALLRNG && !forceb) {
                    for i in wbegin..=mm {
                        if iblock[i] == jblk {
                            mb += 1;
                        } else {
                            break;
                        }
                    }
                    if mb == 0 {
                        e[iend] = zero;
                        ibegin = iend + 1;
                        continue;
                    }
                    usedqd = (mb as R) > fac * (inn as R) && !forceb;
                    wend = wbegin + mb - 1;
                    sigma = zero;
                    for i in wbegin..wend {
                        wgap[i] = zero.max(w[i + 1] - werr[i + 1] - (w[i] + werr[i]));
                    }
                    wgap[wend] = zero.max(vu - sigma - (w[wend] + werr[wend]));
                    indl = indexw[wbegin];
                    indu = indexw[wend];
                }
                let (mut tmp, mut tmp1) = (zero, zero);
                if (irange == ALLRNG && !forceb) || usedqd {
                    let d_s = sub(d, ibegin, inn);
                    let e2_s = sub(e2, ibegin, inn);
                    let iinfo = $larrk(inn, 1, gl, gu, &d_s, &e2_s, pivmin, rtl, &mut tmp, &mut tmp1);
                    if iinfo != 0 {
                        info = -1;
                        break 'main;
                    }
                    isleft = gl.max(tmp - tmp1 - hndrd * eps * (tmp - tmp1).abs());
                    let iinfo = $larrk(inn, inn, gl, gu, &d_s, &e2_s, pivmin, rtl, &mut tmp, &mut tmp1);
                    if iinfo != 0 {
                        info = -1;
                        break 'main;
                    }
                    isrght = gu.min(tmp + tmp1 + hndrd * eps * (tmp + tmp1).abs());
                    spdiam = isrght - isleft;
                } else {
                    isleft = gl.max(
                        w[wbegin] - werr[wbegin] - hndrd * eps * (w[wbegin] - werr[wbegin]).abs(),
                    );
                    isrght =
                        gu.min(w[wend] + werr[wend] + hndrd * eps * (w[wend] + werr[wend]).abs());
                }
                let (s1, s2);
                if irange == ALLRNG && !forceb {
                    usedqd = true;
                    indl = 1;
                    indu = inn;
                    mb = inn;
                    wend = wbegin + mb - 1;
                    s1 = isleft + fourth * spdiam;
                    s2 = isrght - fourth * spdiam;
                } else if usedqd {
                    s1 = isleft + fourth * spdiam;
                    s2 = isrght - fourth * spdiam;
                } else {
                    let tmp = isrght.min(vu) - isleft.max(vl);
                    s1 = isleft.max(vl) + fourth * tmp;
                    s2 = isrght.min(vu) - fourth * tmp;
                }
                let (mut cnt, mut cnt1, mut cnt2) = (0i32, 0i32, 0i32);
                if mb > 1 {
                    let d_s = sub(d, ibegin, inn);
                    let e_s = sub(e, ibegin, inn);
                    let _ = $larrc('T', inn, s1, s2, &d_s, &e_s, pivmin, &mut cnt, &mut cnt1, &mut cnt2);
                }
                if mb == 1 {
                    sigma = gl;
                    sgndef = one;
                } else if cnt1 - indl >= indu - cnt2 {
                    if irange == ALLRNG && !forceb {
                        sigma = isleft.max(gl);
                    } else if usedqd {
                        sigma = isleft;
                    } else {
                        sigma = isleft.max(vl);
                    }
                    sgndef = one;
                } else {
                    if irange == ALLRNG && !forceb {
                        sigma = isrght.min(gu);
                    } else if usedqd {
                        sigma = isrght;
                    } else {
                        sigma = isrght.min(vu);
                    }
                    sgndef = -one;
                }
                if usedqd {
                    tau = spdiam * eps * nf + two * pivmin;
                    tau = tau.max(two * eps * sigma.abs());
                } else if mb > 1 {
                    let clwdth = w[wend] + werr[wend] - w[wbegin] - werr[wbegin];
                    let avgap = (clwdth / ((wend - wbegin) as R)).abs();
                    if sgndef == one {
                        tau = half * wgap[wbegin].max(avgap);
                        tau = tau.max(werr[wbegin]);
                    } else {
                        tau = half * wgap[wend - 1].max(avgap);
                        tau = tau.max(werr[wend]);
                    }
                } else {
                    tau = werr[wbegin];
                }
                let mut found = false;
                for idum in 1..=MAXTRY {
                    let mut dpivot = d[ibegin] - sigma;
                    work[1_i32] = dpivot;
                    let mut dmax = work[1_i32].abs();
                    let mut j = ibegin;
                    for i in 1..inn {
                        work[2 * inn + i] = one / work[i];
                        let tmp = e[j] * work[2 * inn + i];
                        work[inn + i] = tmp;
                        dpivot = (d[j + 1] - sigma) - tmp * e[j];
                        work[i + 1] = dpivot;
                        dmax = dmax.gmax(dpivot.abs());
                        j += 1;
                    }
                    let mut norep = dmax > maxgrowth * spdiam;
                    if usedqd && !norep {
                        for i in 1..=inn {
                            let tmp = sgndef * work[i];
                            if tmp < zero {
                                norep = true;
                            }
                        }
                    }
                    if norep {
                        if idum == MAXTRY - 1 {
                            if sgndef == one {
                                sigma = gl - fudge * spdiam * eps * nf - fudge * two * pivmin;
                            } else {
                                sigma = gu + fudge * spdiam * eps * nf + fudge * two * pivmin;
                            }
                        } else {
                            sigma = sigma - sgndef * tau;
                            tau = two * tau;
                        }
                    } else {
                        found = true;
                        break;
                    }
                }
                if !found {
                    info = 2;
                    break 'main;
                }
                e[iend] = sigma;
                for i in 0..inn {
                    d[ibegin + i] = work[1 + i];
                }
                for i in 0..inn - 1 {
                    e[ibegin + i] = work[inn + 1 + i];
                }
                if mb > 1 {
                    let mut iseed = [1i32; 4];
                    let mut wv = sub(work, 1, 2 * inn - 1);
                    $larnv(2, &mut iseed, 2 * inn - 1, &mut wv);
                    put(work, 1, &wv);
                    for i in 1..inn {
                        d[ibegin + i - 1] = d[ibegin + i - 1] * (one + eps * pert * work[i]);
                        e[ibegin + i - 1] = e[ibegin + i - 1] * (one + eps * pert * work[inn + i]);
                    }
                    d[iend] = d[iend] * (one + eps * four * work[inn]);
                }
                if !usedqd {
                    for j in wbegin..=wend {
                        w[j] = w[j] - sigma;
                        werr[j] = werr[j] + w[j].abs() * eps;
                    }
                    for i in ibegin..iend {
                        work[i] = d[i] * (e[i] * e[i]);
                    }
                    let d_s = sub(d, ibegin, inn);
                    let lld_s = sub(work, ibegin, inn);
                    let wlen = n - wbegin + 1;
                    let mut w_s = sub(w, wbegin, wlen);
                    let mut wgap_s = sub(wgap, wbegin, wlen);
                    let mut werr_s = sub(werr, wbegin, wlen);
                    let wklen = work.get_data().len() as i32 - 2 * n;
                    let mut wk_s = sub(work, 2 * n + 1, wklen);
                    let mut iw_s = sub(iwork, 1, iwork.get_data().len() as i32);
                    let iinfo = $larrb(
                        inn, &d_s, &lld_s, indl, indu, $rtol1, $rtol2, indl - 1, &mut w_s,
                        &mut wgap_s, &mut werr_s, &mut wk_s, &mut iw_s, pivmin, spdiam, inn,
                    );
                    put(w, wbegin, &w_s);
                    put(wgap, wbegin, &wgap_s);
                    put(werr, wbegin, &werr_s);
                    put(work, 2 * n + 1, &wk_s);
                    put(iwork, 1, &iw_s);
                    if iinfo != 0 {
                        info = -4;
                        break 'main;
                    }
                    wgap[wend] = zero.max((vu - sigma) - (w[wend] + werr[wend]));
                    for i in indl..=indu {
                        *$m += 1;
                        let mm_ = *$m;
                        iblock[mm_] = jblk;
                        indexw[mm_] = i;
                    }
                } else {
                    let rtol = (inn as R).ln() * four * eps;
                    let mut j = ibegin;
                    for i in 1..inn {
                        work[2 * i - 1] = d[j].abs();
                        work[2 * i] = (e[j] * e[j]) * work[2 * i - 1];
                        j += 1;
                    }
                    work[2 * inn - 1] = d[iend].abs();
                    work[2 * inn] = zero;
                    let mut z_s = sub(work, 1, 4 * inn);
                    let iinfo = $lasq2(inn, &mut z_s).unwrap_or(-1);
                    put(work, 1, &z_s);
                    if iinfo != 0 {
                        info = -5;
                        break 'main;
                    }
                    for i in 1..=inn {
                        if work[i] < zero {
                            info = -6;
                            break 'main;
                        }
                    }
                    if sgndef > zero {
                        for i in indl..=indu {
                            *$m += 1;
                            let mm_ = *$m;
                            w[mm_] = work[inn - i + 1];
                            iblock[mm_] = jblk;
                            indexw[mm_] = i;
                        }
                    } else {
                        for i in indl..=indu {
                            *$m += 1;
                            let mm_ = *$m;
                            w[mm_] = -work[i];
                            iblock[mm_] = jblk;
                            indexw[mm_] = i;
                        }
                    }
                    let mcur = *$m;
                    for i in mcur - mb + 1..=mcur {
                        werr[i] = rtol * w[i].abs();
                    }
                    for i in mcur - mb + 1..mcur {
                        wgap[i] = zero.max(w[i + 1] - werr[i + 1] - (w[i] + werr[i]));
                    }
                    wgap[mcur] = zero.max((vu - sigma) - (w[mcur] + werr[mcur]));
                }
                ibegin = iend + 1;
                wbegin = wend + 1;
            }
        }
        info
    }};
}

larre_wrapper!(
    /// Real Single Precision implementation of larre
    slarre,
    f32,
    slamch,
    slarra,
    slarrb,
    slarrc,
    slarrk,
    slarnv,
    slasq2,
    4.0,
    |eps: f32| 100.0 * eps,
    |eps: f32| eps.sqrt() * 5.0e-4
);
larre_wrapper!(
    /// Real Double Precision implementation of larre
    dlarre,
    f64,
    dlamch,
    dlarra,
    dlarrb,
    dlarrc,
    dlarrk,
    dlarnv,
    dlasq2,
    8.0,
    |eps: f64| eps.sqrt(),
    |eps: f64| eps.sqrt()
);
