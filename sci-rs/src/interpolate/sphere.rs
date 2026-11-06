//! FITPACK's `sphere` (smoothing and least-squares spline surfaces on the sphere), ported routine by routine from the C
//! source of SciPy 1.18.1 (`fpsphe`, `fprpsp`), with `SmoothSphereBivariateSpline` and `LSQSphereBivariateSpline`.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::many_single_char_names)]
#![allow(unused_assignments)]
#![allow(clippy::explicit_counter_loop)]
#![allow(clippy::manual_memcpy)]

use std::f64::consts::PI;

use super::bivariate::bisplev;
use super::surfit::{fpback, fpbspl, fpdisc, fpgivs, fporde, fprank, fprati, fprota};
use crate::{ErrorKind, NumError, Result};

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

/// Converts the spherical spline representation (constant at the poles) to the standard B-spline coefficients.
fn fprpsp(
    nt: usize,
    np: usize,
    co: &[f64],
    si: &[f64],
    c: &mut [f64],
    f: &mut [f64],
    ncoff: usize,
) {
    let nt4 = nt - 4;
    let np4 = np - 4;
    let npp = np4 - 3;
    let ncof = 6 + npp * (nt4 - 4);
    let mut c1 = c[0];
    let cn = c[ncof - 1];
    let mut j = ncoff;
    for i in 1..=np4 {
        f[i - 1] = c1;
        f[j - 1] = cn;
        j -= 1;
    }
    let mut i = np4;
    let mut j = 1usize;
    for l in 3..=nt4 {
        let mut ii = i;
        if l == 3 || l == nt4 {
            if l == nt4 {
                c1 = cn;
            }
            let c2 = c[j];
            let c3 = c[j + 1];
            j += 2;
            for k in 1..=npp {
                i += 1;
                f[i - 1] = c1 + c2 * co[k - 1] + c3 * si[k - 1];
            }
        } else {
            for _ in 1..=npp {
                i += 1;
                j += 1;
                f[i - 1] = c[j - 1];
            }
        }
        for _ in 1..=3 {
            ii += 1;
            i += 1;
            f[i - 1] = f[ii - 1];
        }
    }
    c[..ncoff].copy_from_slice(&f[..ncoff]);
}

/// The outcome of a `sphere` call.
#[derive(Clone, Debug)]
pub(crate) struct SphereOutput {
    pub tt: Vec<f64>,
    pub tp: Vec<f64>,
    pub c: Vec<f64>,
    pub fp: f64,
    pub ier: i32,
}

/// `sphere`: `iopt = 0` computes a smoothing spherical spline (`s` the smoothing factor), `iopt = -1` the
/// least-squares one for the knots `tt_in`, `tp_in` (full vectors, boundary knots included).
pub(crate) fn sphere(
    iopt: i32,
    teta: &[f64],
    phi: &[f64],
    r: &[f64],
    w: &[f64],
    s: f64,
    ntest: usize,
    npest: usize,
    eps: f64,
    tt_in: &[f64],
    tp_in: &[f64],
) -> SphereOutput {
    let m = teta.len();
    let mut out = SphereOutput {
        tt: Vec::new(),
        tp: Vec::new(),
        c: Vec::new(),
        fp: 0.0,
        ier: 10,
    };
    let maxit = 20;
    let tol = 0.001;
    if eps <= 0.0 || eps >= 1.0 || !(-1..=1).contains(&iopt) || m < 2 || ntest < 8 || npest < 8 {
        return out;
    }
    let ncest = (ntest - 4) * (npest - 4);
    let ntt_e = ntest - 7;
    let npp_e = npest - 7;
    let ncc = 6 + npp_e * (ntt_e - 1);
    let nrint_e = ntt_e + npp_e;
    let nreg_e = ntt_e * npp_e;
    let ncof_e = 6 + 3 * npp_e;
    let mut ib1 = 4 * npp_e;
    let mut ib3 = ib1 + 3;
    ib1 = ib1.max(ncof_e);
    ib3 = ib3.max(ncof_e);
    let pi2 = PI + PI;
    let mut nt = ntest;
    let mut np = npest;
    let mut tt = vec![0.0_f64; ntest + 1];
    let mut tp = vec![0.0_f64; npest + 1];
    if iopt <= 0 {
        for i in 0..m {
            if w[i] <= 0.0 || teta[i] < 0.0 || teta[i] > PI || phi[i] < 0.0 || phi[i] > pi2 {
                return out;
            }
        }
        if iopt == 0 {
            if s < 0.0 {
                return out;
            }
        } else {
            let ntt = tt_in.len() as i64 - 8;
            nt = tt_in.len();
            if ntt < 0 || nt > ntest {
                return out;
            }
            tt[..nt].copy_from_slice(tt_in);
            if ntt != 0 {
                tt[3] = 0.0;
                for i in 1..=ntt as usize {
                    let j = i + 4;
                    if tt[j - 1] <= tt[j - 2] || tt[j - 1] >= PI {
                        return out;
                    }
                }
            }
            let npp = tp_in.len() as i64 - 8;
            np = tp_in.len();
            if npp < 1 || np > npest {
                return out;
            }
            tp[..np].copy_from_slice(tp_in);
            tp[3] = 0.0;
            for i in 1..=npp as usize {
                let j = i + 4;
                if tp[j - 1] <= tp[j - 2] || tp[j - 1] >= pi2 {
                    return out;
                }
            }
        }
    } else if s < 0.0 {
        return out;
    }
    let mut ier = 0i32;
    let mut c = vec![0.0_f64; ncest.max(ncc)];
    let mut fp = 0.0_f64;
    let mut sup = 0.0_f64;

    // ---- fpsphe ----
    let eps = eps.sqrt();
    let cols = ib1.max(ib3) + 4;
    let mut fpint = vec![0.0_f64; nrint_e];
    let mut coord = vec![0.0_f64; nrint_e];
    let mut f = vec![0.0_f64; ncc.max(ncest)];
    let mut ff = vec![0.0_f64; ncc.max(ncest)];
    let mut row = vec![0.0_f64; npest + 1];
    let mut coco = vec![0.0_f64; npest + 1];
    let mut cosi = vec![0.0_f64; npest + 1];
    let mut a = vec![0.0_f64; ncc * cols];
    let mut q = vec![0.0_f64; ncc * cols];
    let mut bt = vec![0.0_f64; 5 * ntest];
    let mut bp = vec![0.0_f64; 5 * npest];
    let mut spt = vec![0.0_f64; m * 4];
    let mut spp = vec![0.0_f64; m * 4];
    let mut h = vec![0.0_f64; cols + 2];
    let mut index = vec![0usize; nreg_e];
    let mut nummer = vec![0usize; m];
    let mut ht = [0.0_f64; 4];
    let mut hp = [0.0_f64; 4];

    let mut acc = 0.0_f64;
    let mut fpms = 0.0_f64;
    let (mut facc, mut facs) = (0.0_f64, 0.0_f64);
    let (mut ncof, mut ncoff, mut npp, mut np4, mut nt4, mut ntt, mut nreg) = (0, 0, 0, 0, 0, 0, 0);
    let (mut iband, mut iband1) = (0usize, 0usize);
    let mut rank = 0usize;

    // 0: part 1 directly (L70), otherwise start with the polynomial / initial knots
    let mut skip_to_l70 = iopt < 0;
    let mut skip_poly = false;
    if iopt >= 0 {
        acc = tol * s;
        if s < sup {
            if np < 11 {
                skip_poly = true;
            } else {
                skip_to_l70 = true;
            }
        }
    }
    'body: {
        if !skip_to_l70 {
            if !skip_poly {
                sup = 0.0;
                let mut d1 = 0.0_f64;
                let mut d2 = 0.0_f64;
                let mut c1 = 0.0_f64;
                let mut cn = 0.0_f64;
                let fac1 = PI * (1.0 + 0.5);
                let fac2 = (1.0 + 1.0) / (PI * PI * PI);
                let mut aa = 0.0_f64;
                for i in 1..=m {
                    let wi = w[i - 1];
                    let mut ri = r[i - 1] * wi;
                    let arg = teta[i - 1];
                    let mut fnn = fac2 * arg * arg * (fac1 - arg);
                    let mut f1 = (1.0 - fnn) * wi;
                    fnn *= wi;
                    if fnn != 0.0 {
                        let (co, si) = fpgivs(fnn, &mut d1);
                        fprota(co, si, &mut f1, &mut aa);
                        fprota(co, si, &mut ri, &mut cn);
                    }
                    if f1 != 0.0 {
                        let (co, si) = fpgivs(f1, &mut d2);
                        fprota(co, si, &mut ri, &mut c1);
                    }
                    sup += ri * ri;
                }
                if d2 != 0.0 {
                    c1 /= d2;
                }
                if d1 != 0.0 {
                    cn = (cn - aa * c1) / d1;
                }
                nt = 8;
                np = 8;
                for i in 0..4 {
                    c[i] = c1;
                    c[i + 4] = c1;
                    c[i + 8] = cn;
                    c[i + 12] = cn;
                    tt[i] = 0.0;
                    tt[i + 4] = PI;
                    tp[i] = 0.0;
                    tp[i + 4] = pi2;
                }
                fp = sup;
                fpms = sup - s;
                if fpms < acc {
                    ier = -2;
                    break 'body;
                }
            }
            // L60
            if npest < 11 || ntest < 9 {
                ier = 1;
                break 'body;
            }
            np = 11;
            tp[4] = PI * 0.5;
            tp[5] = PI;
            tp[6] = tp[4] + PI;
            nt = 9;
            tt[4] = tp[4];
        }

        // part 1
        for _iter in 1..=m {
            let mut l1 = 4usize;
            let mut l2 = l1;
            let mut l3 = np - 3;
            let mut l4 = l3;
            tp[l2 - 1] = 0.0;
            tp[l3 - 1] = pi2;
            for _ in 1..=3 {
                l1 += 1;
                l2 -= 1;
                l3 += 1;
                l4 -= 1;
                tp[l2 - 1] = tp[l4 - 1] - pi2;
                tp[l3 - 1] = tp[l1 - 1] + pi2;
            }
            // knots at the ends of the theta range
            let mut l = nt;
            for i in 1..=4 {
                tt[i - 1] = 0.0;
                tt[l - 1] = PI;
                l -= 1;
            }
            ntt = nt - 7;
            npp = np - 7;
            let mut nrr = npp / 2;
            let nrint = ntt + npp;
            nreg = ntt * npp;

            fporde(
                teta,
                phi,
                m,
                3,
                3,
                &tt,
                nt,
                &tp,
                np,
                &mut nummer,
                &mut index,
                nreg,
            );

            // coefficients of the cubic periodic splines approximating cos and sin
            for i in 1..=npp {
                coco[i - 1] = 0.0;
                cosi[i - 1] = 0.0;
                for j in 1..=npp {
                    a[(i - 1) + (j - 1) * ncc] = 0.0;
                }
            }
            for i in 1..=npp {
                let l2 = i + 3;
                let arg = tp[l2 - 1];
                fpbspl(&tp, 3, arg, l2, &mut hp);
                for j in 1..=npp {
                    row[j - 1] = 0.0;
                }
                let mut ll = i;
                for j in 1..=3 {
                    if ll > npp {
                        ll = 1;
                    }
                    row[ll - 1] += hp[j - 1];
                    ll += 1;
                }
                facc = arg.cos();
                facs = arg.sin();
                for j in 1..=npp {
                    let piv = row[j - 1];
                    if piv == 0.0 {
                        continue;
                    }
                    let (co, si) = fpgivs(piv, &mut a[j - 1]);
                    fprota(co, si, &mut facc, &mut coco[j - 1]);
                    fprota(co, si, &mut facs, &mut cosi[j - 1]);
                    if j == npp {
                        break;
                    }
                    let mut i2 = 1usize;
                    for l in (j + 1)..=npp {
                        i2 += 1;
                        fprota(co, si, &mut row[l - 1], &mut a[(j - 1) + (i2 - 1) * ncc]);
                    }
                }
            }
            let z = coco.clone();
            fpback(&a, &z, npp, npp, &mut coco, ncc);
            let z = cosi.clone();
            fpback(&a, &z, npp, npp, &mut cosi, ncc);

            nt4 = nt - 4;
            np4 = np - 4;
            ncoff = nt4 * np4;
            ncof = 6 + npp * (ntt - 1);
            iband = 4 * npp;
            if ntt == 4 {
                iband = 3 * (npp + 1);
            }
            if ntt < 4 {
                iband = ncof;
            }
            iband1 = iband - 1;

            for i in 1..=ncof {
                f[i - 1] = 0.0;
                for j in 1..=iband {
                    a[(i - 1) + (j - 1) * ncc] = 0.0;
                }
            }
            fp = 0.0;
            for num in 1..=nreg {
                let num1 = num - 1;
                let mut lt = num1 / npp;
                let l1 = lt + 4;
                let lp = num1 - lt * npp + 1;
                let l2 = lp + 3;
                lt += 1;
                let mut jrot = 0usize;
                if lt > 2 {
                    jrot = 3 + (lt - 3) * npp;
                }
                let mut inn = index[num - 1];
                while inn != 0 {
                    let wi = w[inn - 1];
                    let mut ri = r[inn - 1] * wi;
                    fpbspl(&tt, 3, teta[inn - 1], l1, &mut ht);
                    fpbspl(&tp, 3, phi[inn - 1], l2, &mut hp);
                    for i in 1..=4 {
                        spp[(inn - 1) + (i - 1) * m] = hp[i - 1];
                        spt[(inn - 1) + (i - 1) * m] = ht[i - 1];
                    }
                    for i in 1..=iband {
                        h[i - 1] = 0.0;
                    }
                    for i in 1..=npp {
                        row[i - 1] = 0.0;
                    }
                    let mut ll = lp;
                    for i in 1..=4 {
                        if ll > npp {
                            ll = 1;
                        }
                        row[ll - 1] += hp[i - 1];
                        ll += 1;
                    }
                    if lt <= 2 || lt + 1 >= ntt {
                        facc = 0.0;
                        facs = 0.0;
                        for i in 1..=npp {
                            facc += row[i - 1] * coco[i - 1];
                            facs += row[i - 1] * cosi[i - 1];
                        }
                    }
                    let mut j1 = 0usize;
                    for j in 1..=4 {
                        let jlt = j + lt;
                        let htj = ht[j - 1];
                        if !(jlt > 2 && jlt <= nt4) {
                            j1 += 1;
                            h[j1 - 1] += htj;
                            continue;
                        }
                        if jlt == 3 || jlt == nt4 {
                            if jlt != 3 {
                                h[j1] = facc * htj;
                                h[j1 + 1] = facs * htj;
                                h[j1 + 2] = htj;
                                j1 += 2;
                            } else {
                                h[0] += htj;
                                h[1] = facc * htj;
                                h[2] = facs * htj;
                                j1 = 3;
                            }
                        } else {
                            for i in 1..=npp {
                                j1 += 1;
                                h[j1 - 1] = row[i - 1] * htj;
                            }
                        }
                    }
                    for i in 1..=iband {
                        h[i - 1] *= wi;
                    }
                    let mut irot = jrot;
                    for i in 1..=iband {
                        irot += 1;
                        let piv = h[i - 1];
                        if piv == 0.0 {
                            continue;
                        }
                        let (co, si) = fpgivs(piv, &mut a[irot - 1]);
                        fprota(co, si, &mut ri, &mut f[irot - 1]);
                        if i == iband {
                            break;
                        }
                        let mut i2 = 1usize;
                        for j in (i + 1)..=iband {
                            i2 += 1;
                            fprota(co, si, &mut h[j - 1], &mut a[(irot - 1) + (i2 - 1) * ncc]);
                        }
                    }
                    fp += ri * ri;
                    inn = nummer[inn - 1];
                }
            }

            let mut dmax = 0.0_f64;
            for i in 1..=ncof {
                if a[i - 1] > dmax {
                    dmax = a[i - 1];
                }
            }
            let sigma = eps * dmax;
            let rank_deficient = (1..=ncof).any(|i| a[i - 1] <= sigma);
            if rank_deficient {
                for i in 0..ncof {
                    ff[i] = f[i];
                    for j in 0..iband {
                        q[i + j * ncc] = a[i + j * ncc];
                    }
                }
                let (sq, rk) = fprank(&mut q, &mut ff, ncof, iband, ncc, sigma, &mut c);
                rank = rk;
                for i in 0..ncof {
                    q[i] /= dmax;
                }
                fp += sq;
            } else {
                fpback(&a, &f, ncof, iband, &mut c, ncc);
                rank = ncof;
                for i in 0..ncof {
                    q[i] = a[i] / dmax;
                }
            }
            fprpsp(nt, np, &coco, &cosi, &mut c, &mut ff, ncoff);
            if iopt < 0 {
                if fp <= 0.0 {
                    ier = -1;
                    fp = 0.0;
                }
                if ncof != rank {
                    ier = -(rank as i32);
                }
                break 'body;
            }
            fpms = fp - s;
            if fpms.abs() <= acc {
                if fp <= 0.0 {
                    ier = -1;
                    fp = 0.0;
                }
                if ncof != rank {
                    ier = -(rank as i32);
                }
                break 'body;
            }
            if fpms < 0.0 {
                break;
            }
            if ncof > m {
                ier = 4;
                break 'body;
            }
            for i in 1..=nrint {
                fpint[i - 1] = 0.0;
                coord[i - 1] = 0.0;
            }
            for num in 1..=nreg {
                let num1 = num - 1;
                let lt = num1 / npp;
                let l1 = lt + 1;
                let lp = num1 - lt * npp;
                let l2 = lp + 1 + ntt;
                let jrot = lt * np4 + lp;
                let mut inn = index[num - 1];
                while inn != 0 {
                    let mut store = 0.0_f64;
                    let mut i1 = jrot;
                    for i in 1..=4 {
                        let hti = spt[(inn - 1) + (i - 1) * m];
                        let mut j1 = i1;
                        for j in 1..=4 {
                            j1 += 1;
                            store += hti * spp[(inn - 1) + (j - 1) * m] * c[j1 - 1];
                        }
                        i1 += np4;
                    }
                    store = (w[inn - 1] * (r[inn - 1] - store)).powi(2);
                    fpint[l1 - 1] += store;
                    coord[l1 - 1] += store * teta[inn - 1];
                    fpint[l2 - 1] += store;
                    coord[l2 - 1] += store * phi[inn - 1];
                    inn = nummer[inn - 1];
                }
            }
            let mut l1 = 1usize;
            let mut l2 = nrint;
            if ntest < nt + 1 {
                l1 = ntt + 1;
            }
            if npest < np + 2 {
                l2 = ntt;
            }
            if l1 > l2 {
                ier = 1;
                break 'body;
            }
            loop {
                let mut fpmax = 0.0_f64;
                let mut lbest = 0usize;
                for i in l1..=l2 {
                    if fpmax >= fpint[i - 1] {
                        continue;
                    }
                    lbest = i;
                    fpmax = fpint[i - 1];
                }
                if lbest == 0 {
                    ier = 5;
                    break 'body;
                }
                let mut arg = coord[lbest - 1] / fpint[lbest - 1];
                if lbest > ntt {
                    let mut l4 = lbest + 4 - ntt;
                    if arg >= PI {
                        arg -= PI;
                        l4 -= nrr;
                    }
                    fpint[lbest - 1] = 0.0;
                    let fac1 = tp[l4 - 1] - arg;
                    let fac2 = arg - tp[l4 - 2];
                    if fac1 > 10.0 * fac2 || fac2 > 10.0 * fac1 {
                        continue;
                    }
                    let ll = nrr + 4;
                    let mut j = ll;
                    for _ in l4..=ll {
                        tp[j] = tp[j - 1];
                        j -= 1;
                    }
                    tp[l4 - 1] = arg;
                    np += 2;
                    nrr += 1;
                    for i in 5..=ll {
                        let j = i + nrr;
                        tp[j - 1] = tp[i - 1] + PI;
                    }
                    break;
                }
                let l4 = lbest + 4;
                fpint[lbest - 1] = 0.0;
                let fac1 = tt[l4 - 1] - arg;
                let fac2 = arg - tt[l4 - 2];
                if fac1 > 10.0 * fac2 || fac2 > 10.0 * fac1 {
                    continue;
                }
                let mut j = nt;
                for _ in l4..=nt {
                    tt[j] = tt[j - 1];
                    j -= 1;
                }
                tt[l4 - 1] = arg;
                nt += 1;
                break;
            }
        }

        // part 2: the smoothing spherical spline
        fpdisc(&tt, nt, 5, &mut bt, ntest);
        fpdisc(&tp, np, 5, &mut bp, npest);
        let mut p1 = 0.0_f64;
        let mut f1 = sup - s;
        let mut p3 = -1.0_f64;
        let mut f3 = fpms;
        let mut p = 0.0_f64;
        for i in 1..=ncof {
            p += a[i - 1];
        }
        p = ncof as f64 / p;
        let mut iband4 = iband + 3;
        if ntt <= 4 {
            iband4 = ncof;
        }
        let iband3 = iband4 - 1;
        let mut ich1 = 0;
        let mut ich3 = 0;
        for iter in 1..=maxit {
            let pinv = 1.0 / p;
            for i in 1..=ncof {
                ff[i - 1] = f[i - 1];
                for j in 1..=iband4 {
                    q[(i - 1) + (j - 1) * ncc] = 0.0;
                }
                for j in 1..=iband {
                    q[(i - 1) + (j - 1) * ncc] = a[(i - 1) + (j - 1) * ncc];
                }
            }
            let nt6 = nt - 6;
            for i in 5..=np4 {
                let ii = i - 4;
                for l in 1..=npp {
                    row[l - 1] = 0.0;
                }
                let mut ll = ii;
                for l in 1..=5 {
                    if ll > npp {
                        ll = 1;
                    }
                    row[ll - 1] += bp[(ii - 1) + (l - 1) * npest];
                    ll += 1;
                }
                facc = 0.0;
                facs = 0.0;
                for l in 1..=npp {
                    facc += row[l - 1] * coco[l - 1];
                    facs += row[l - 1] * cosi[l - 1];
                }
                for j in 1..=nt6 {
                    for l in 1..=iband {
                        h[l - 1] = 0.0;
                    }
                    let mut jrot = 4 + (j as i64 - 2) * npp as i64;
                    if j > 1 && j < nt6 {
                        h[..npp].copy_from_slice(&row[..npp]);
                    } else {
                        h[0] = facc;
                        h[1] = facs;
                        if j == 1 {
                            jrot = 2;
                        }
                    }
                    for l in 1..=iband {
                        h[l - 1] *= pinv;
                    }
                    let mut ri = 0.0_f64;
                    for irot in (jrot as usize)..=ncof {
                        let piv = h[0];
                        let i2 = iband1.min(ncof - irot);
                        if piv == 0.0 {
                            if i2 == 0 {
                                break;
                            }
                        } else {
                            let (co, si) = fpgivs(piv, &mut q[irot - 1]);
                            fprota(co, si, &mut ri, &mut ff[irot - 1]);
                            for l in 1..=i2 {
                                fprota(co, si, &mut h[l], &mut q[(irot - 1) + l * ncc]);
                            }
                        }
                        for l in 1..=i2 {
                            h[l - 1] = h[l];
                        }
                        h[i2] = 0.0;
                    }
                }
            }
            for i in 5..=nt4 {
                let ii = i - 4;
                for j in 1..=npp {
                    for l in 1..=iband4 {
                        h[l - 1] = 0.0;
                    }
                    let mut j1: i64 = 1;
                    for l in 1..=5 {
                        let il = ii + l;
                        let mut ij = npp as i64;
                        if il == 3 || il == nt4 {
                            j1 = j1 + 3 - j as i64;
                            let mut j2 = j1 - 2;
                            ij = 0;
                            if il == 3 {
                                j1 = 1;
                                j2 = 2;
                                ij = j as i64 + 2;
                            }
                            h[(j2 - 1) as usize] = bt[(ii - 1) + (l - 1) * ntest] * coco[j - 1];
                            h[j2 as usize] = bt[(ii - 1) + (l - 1) * ntest] * cosi[j - 1];
                        }
                        h[(j1 - 1) as usize] += bt[(ii - 1) + (l - 1) * ntest];
                        j1 += ij;
                    }
                    for l in 1..=iband4 {
                        h[l - 1] *= pinv;
                    }
                    let mut ri = 0.0_f64;
                    let mut jrot = 1usize;
                    if ii > 2 {
                        jrot = 3 + j + (ii - 3) * npp;
                    }
                    for irot in jrot..=ncof {
                        let piv = h[0];
                        let i2 = iband3.min(ncof - irot);
                        if piv == 0.0 {
                            if i2 == 0 {
                                break;
                            }
                        } else {
                            let (co, si) = fpgivs(piv, &mut q[irot - 1]);
                            fprota(co, si, &mut ri, &mut ff[irot - 1]);
                            for l in 1..=i2 {
                                fprota(co, si, &mut h[l], &mut q[(irot - 1) + l * ncc]);
                            }
                        }
                        for l in 1..=i2 {
                            h[l - 1] = h[l];
                        }
                        h[i2] = 0.0;
                    }
                }
            }
            let mut dmax = 0.0_f64;
            for i in 1..=ncof {
                if q[i - 1] > dmax {
                    dmax = q[i - 1];
                }
            }
            let sigma = eps * dmax;
            let rank_deficient = (1..=ncof).any(|i| q[i - 1] <= sigma);
            if rank_deficient {
                let (_sq, rk) = fprank(&mut q, &mut ff, ncof, iband4, ncc, sigma, &mut c);
                rank = rk;
            } else {
                fpback(&q, &ff, ncof, iband4, &mut c, ncc);
                rank = ncof;
            }
            for i in 1..=ncof {
                q[i - 1] /= dmax;
            }
            fprpsp(nt, np, &coco, &cosi, &mut c, &mut ff, ncoff);
            fp = 0.0;
            for num in 1..=nreg {
                let num1 = num - 1;
                let lt = num1 / npp;
                let lp = num1 - lt * npp;
                let jrot = lt * np4 + lp;
                let mut inn = index[num - 1];
                while inn != 0 {
                    let mut store = 0.0_f64;
                    let mut i1 = jrot;
                    for i in 1..=4 {
                        let hti = spt[(inn - 1) + (i - 1) * m];
                        let mut j1 = i1;
                        for j in 1..=4 {
                            j1 += 1;
                            store += hti * spp[(inn - 1) + (j - 1) * m] * c[j1 - 1];
                        }
                        i1 += np4;
                    }
                    fp += (w[inn - 1] * (r[inn - 1] - store)).powi(2);
                    inn = nummer[inn - 1];
                }
            }
            fpms = fp - s;
            if fpms.abs() <= acc {
                if ncof != rank {
                    ier = -(rank as i32);
                }
                break 'body;
            }
            if iter == maxit {
                ier = 3;
                break 'body;
            }
            let p2 = p;
            let f2 = fpms;
            if ich3 == 0 {
                if (f2 - f3) > acc {
                    if f2 < 0.0 {
                        ich3 = 1;
                    }
                } else {
                    p3 = p2;
                    f3 = f2;
                    p *= 0.04;
                    if p <= p1 {
                        p = p1 * 0.9 + p2 * 0.1;
                    }
                    continue;
                }
            }
            if ich1 == 0 {
                if (f1 - f2) > acc {
                    if f2 > 0.0 {
                        ich1 = 1;
                    }
                } else {
                    p1 = p2;
                    f1 = f2;
                    p /= 0.04;
                    if p3 >= 0.0 && p >= p3 {
                        p = p2 * 0.1 + p3 * 0.9;
                    }
                    continue;
                }
            }
            if f2 >= f1 || f2 <= f3 {
                ier = 2;
                break 'body;
            }
            p = fprati(&mut p1, &mut f1, p2, f2, &mut p3, &mut f3);
        }
    }

    out.tt = tt[..nt].to_vec();
    out.tp = tp[..np].to_vec();
    out.c = c[..(nt - 4) * (np - 4)].to_vec();
    out.fp = fp;
    out.ier = ier;
    out
}

/// `scipy.interpolate.SphereBivariateSpline` and its fitted subclasses `SmoothSphereBivariateSpline` and
/// `LSQSphereBivariateSpline`: a cubic spline surface on the sphere, `theta` the colatitude in `[0, pi]` and `phi` the
/// longitude in `[0, 2 pi]`.
#[derive(Clone, Debug, PartialEq)]
pub struct SphereBivariateSpline {
    tt: Vec<f64>,
    tp: Vec<f64>,
    c: Vec<f64>,
    fp: f64,
    ier: i32,
}

/// `scipy.interpolate.SmoothSphereBivariateSpline`: see [`SphereBivariateSpline::smooth`].
pub type SmoothSphereBivariateSpline = SphereBivariateSpline;
/// `scipy.interpolate.LSQSphereBivariateSpline`: see [`SphereBivariateSpline::lsq`].
pub type LsqSphereBivariateSpline = SphereBivariateSpline;

fn check_angles(theta: &[f64], phi: &[f64], r: &[f64], w: Option<&[f64]>, eps: f64) -> Result<()> {
    if phi.len() != theta.len()
        || r.len() != theta.len()
        || w.is_some_and(|w| w.len() != theta.len())
    {
        return Err(value_error(
            "theta, phi, r and w must have the same length.",
        ));
    }
    if !theta.iter().all(|&v| (0.0..=PI).contains(&v)) {
        return Err(value_error("theta should be between [0, pi]"));
    }
    if !phi.iter().all(|&v| (0.0..=2.0 * PI).contains(&v)) {
        return Err(value_error("phi should be between [0, 2pi]"));
    }
    if w.is_some_and(|w| !w.iter().all(|&v| v >= 0.0)) {
        return Err(value_error("w should be positive"));
    }
    if !(eps > 0.0 && eps < 1.0) {
        return Err(value_error("eps should be between (0, 1)"));
    }
    Ok(())
}

impl SphereBivariateSpline {
    /// `SmoothSphereBivariateSpline(theta, phi, r, w=w, s=s, eps=eps)`: a smoothing spline of degree 3 through the
    /// scattered values `r` on the sphere (SciPy's default is `s = 0`, `eps = 1e-16`).
    ///
    /// # Errors
    /// `ValueError` for out-of-range angles, negative weights or `s`, `eps` outside `(0, 1)`, or a FITPACK failure
    /// (`ier` not in `{0, -1, -2}`).
    pub fn smooth(
        theta: &[f64],
        phi: &[f64],
        r: &[f64],
        w: Option<&[f64]>,
        s: f64,
        eps: f64,
    ) -> Result<Self> {
        check_angles(theta, phi, r, w, eps)?;
        if s.is_nan() || s < 0.0 {
            return Err(value_error("s should be positive"));
        }
        let m = theta.len();
        let weights = w.map_or_else(|| vec![1.0; m], <[f64]>::to_vec);
        let nest = 8 + ((m as f64) / 2.0).sqrt() as usize;
        let out = sphere(0, theta, phi, r, &weights, s, nest, nest, eps, &[], &[]);
        if ![0, -1, -2].contains(&out.ier) {
            return Err(value_error(format!(
                "the spherical spline fit failed (ier = {})",
                out.ier
            )));
        }
        Ok(Self {
            tt: out.tt,
            tp: out.tp,
            c: out.c,
            fp: out.fp,
            ier: out.ier,
        })
    }

    /// `LSQSphereBivariateSpline(theta, phi, r, tt, tp, w=w, eps=eps)`: the weighted least-squares spline with the
    /// interior knots `tt` (in `(0, pi)`) and `tp` (in `(0, 2 pi)`).
    ///
    /// # Errors
    /// `ValueError` for out-of-range angles or knots, negative weights, `eps` outside `(0, 1)`, or a FITPACK entry
    /// error.
    pub fn lsq(
        theta: &[f64],
        phi: &[f64],
        r: &[f64],
        tt: &[f64],
        tp: &[f64],
        w: Option<&[f64]>,
        eps: f64,
    ) -> Result<Self> {
        check_angles(theta, phi, r, w, eps)?;
        if !tt.iter().all(|&v| v > 0.0 && v < PI) {
            return Err(value_error("tt should be between (0, pi)"));
        }
        if !tp.iter().all(|&v| v > 0.0 && v < 2.0 * PI) {
            return Err(value_error("tp should be between (0, 2pi)"));
        }
        let m = theta.len();
        let weights = w.map_or_else(|| vec![1.0; m], <[f64]>::to_vec);
        let (nt, np) = (8 + tt.len(), 8 + tp.len());
        let mut full_t = vec![0.0; nt];
        let mut full_p = vec![0.0; np];
        full_t[4..nt - 4].copy_from_slice(tt);
        full_p[4..np - 4].copy_from_slice(tp);
        for i in 0..4 {
            full_t[nt - 4 + i] = PI;
            full_p[np - 4 + i] = 2.0 * PI;
        }
        let out = sphere(
            -1, theta, phi, r, &weights, 0.0, nt, np, eps, &full_t, &full_p,
        );
        if out.ier > 0 {
            return Err(value_error(format!(
                "the spherical spline fit failed (ier = {})",
                out.ier
            )));
        }
        Ok(Self {
            tt: out.tt,
            tp: out.tp,
            c: out.c,
            fp: out.fp,
            ier: out.ier,
        })
    }

    /// The knots in `theta` and `phi` (`get_knots`).
    #[must_use]
    pub fn get_knots(&self) -> (Vec<f64>, Vec<f64>) {
        (self.tt.clone(), self.tp.clone())
    }

    /// The coefficients (`get_coeffs`).
    #[must_use]
    pub fn get_coeffs(&self) -> Vec<f64> {
        self.c.clone()
    }

    /// The weighted sum of squared residuals (`get_residual`).
    #[must_use]
    pub fn get_residual(&self) -> f64 {
        self.fp
    }

    /// FITPACK's return code.
    #[must_use]
    pub fn ier(&self) -> i32 {
        self.ier
    }

    /// The spline (or its `dtheta`, `dphi` partial derivative) at a point (`ev`).
    ///
    /// # Errors
    /// `ValueError` for `theta` outside `[0, pi]`, `phi` outside `[0, 2 pi]` or derivative orders above 2.
    pub fn ev(&self, theta: f64, phi: f64, dtheta: usize, dphi: usize) -> Result<f64> {
        if !(0.0..=PI).contains(&theta) {
            return Err(value_error("requested theta out of bounds."));
        }
        if !(0.0..=2.0 * PI).contains(&phi) {
            return Err(value_error("requested phi out of bounds."));
        }
        bisplev(theta, phi, &self.tt, &self.tp, &self.c, 3, 3, dtheta, dphi)
    }
}
